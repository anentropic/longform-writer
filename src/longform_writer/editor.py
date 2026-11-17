"""The chapter editor: an agent that returns targeted find/replace edits, applied by us."""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from longform_writer.deslop import Scan, model_family, regressions, report, scan
from longform_writer.domain import StepEdit
from longform_writer.lore import terms_in
from longform_writer.prompts import glossary_block

if TYPE_CHECKING:
    from collections.abc import Coroutine, Iterable, Sequence
    from typing import Any

    from pydantic_ai.agent import AgentRunResult
    from pydantic_ai.models import Model
    from pydantic_ai.settings import ModelSettings

    from longform_writer.deslop import Family
    from longform_writer.domain import EditorSettings, GlossaryTerm, StepRecord


class Edit(BaseModel):
    find: str = Field(
        min_length=1,
        description="A passage copied verbatim from the chapter, long enough to occur only once",
    )
    replace: str = Field(description="The text to put in its place")
    reason: str = Field(description="Briefly, why this edit improves the chapter")


class EditorReply(BaseModel):
    edits: list[Edit] = Field(
        description="Targeted edits, each to a different passage; empty if nothing needs fixing"
    )


# deps: the chapter being edited, which the validator checks each `find` against
editor_agent = Agent(output_type=EditorReply, deps_type=str, name="longform-editor", retries=2)


@editor_agent.output_validator
def _check_edits(ctx: RunContext[str], reply: EditorReply) -> EditorReply:
    problems = check_edits(ctx.deps, reply.edits)
    if problems:
        raise ModelRetry(
            retry_message(f"edit {i + 1} {problem}" for i, problem in problems.items())
        )
    return reply


@dataclass
class DeslopCheck:
    """
    The deslop editor's deps: the chapter, and whose tells to look for in its edits.

    `rechecked` is set once its edits' regressions have been sent back, so they're sent once.
    `scanned` is the chapter's scan, made once, when the first edits are checked.
    """

    chapter: str
    families: tuple[Family | None, ...]
    rechecked: bool = False
    scanned: Scan | None = field(default=None, repr=False)

    def regressions(self, edited: str) -> list[str]:
        """What `edited` (the chapter with edits applied) flags anew (CPU-bound: off the loop)."""
        if self.scanned is None:
            self.scanned = scan(self.chapter)
        return regressions(self.scanned, edited, self.families)


# the deslop style's editor: the same edits, whose regressions are sent back once
deslop_editor_agent = Agent(
    output_type=EditorReply, deps_type=DeslopCheck, name="longform-editor-deslop", retries=3
)


@deslop_editor_agent.output_validator
async def _check_deslop_edits(ctx: RunContext[DeslopCheck], reply: EditorReply) -> EditorReply:
    check = ctx.deps
    problems = check_edits(check.chapter, reply.edits)
    if problems:
        raise ModelRetry(
            retry_message(f"edit {i + 1} {problem}" for i, problem in problems.items())
        )
    if not check.rechecked and reply.edits:
        edited = apply_edits(check.chapter, step_edits(reply))
        # the scans take a while on a long chapter: not on the event loop other runs share
        if found := await asyncio.to_thread(check.regressions, edited):
            check.rechecked = True
            raise ModelRetry(regression_message(found))
    return reply


def regression_message(problems: Iterable[str]) -> str:
    return (
        "The scanner, run again on the chapter with your edits applied, finds these new "
        "problems (sentences quoted as the scanner normalises them):\n"
        + "\n".join(f"- {p}" for p in problems)
        + "\n\nRevise the edits that caused them, then send the full list of edits again. If "
        "a flagged change is right for this chapter, keep it: send it again unchanged."
    )


def run_editor(
    editor: EditorSettings,
    message: str,
    chapter: str,
    *,
    writer_model: str,
    model: Model,
    model_settings: ModelSettings,
) -> Coroutine[Any, Any, AgentRunResult[EditorReply]]:
    """The editor's run on `chapter`, as its style has it (`writer_model` wrote the chapter)."""
    if editor.style == "deslop":
        families = (model_family(writer_model), model_family(editor.model_id))
        return deslop_editor_agent.run(
            message,
            model=model,
            deps=DeslopCheck(chapter, families),
            instructions=editor.instructions,
            model_settings=model_settings,
        )
    return editor_agent.run(
        message,
        model=model,
        deps=chapter,
        instructions=editor.instructions,
        model_settings=model_settings,
    )


def text_author(record: StepRecord) -> str:
    """
    The model that wrote a chapter's text: its latest writer or feedback version's.

    Not the step's model, which Step settings may have switched since. A restore with no
    origin in the lineage (Cancel review's, Restore to before a round's) puts back an earlier
    text, so it's credited to whoever wrote that, not to the drafts it undid. Else (text from
    before versions, or only edits and restores) the step's.
    """
    lineage = record.lineage
    i = len(lineage) - 1
    while i >= 0:
        version = lineage[i]
        if version.source in ("writer", "feedback"):
            return version.model_id
        if version.source == "restore" and version.output is not None:
            # the latest earlier version with the text it put back
            origin = next(
                (j for j in range(i - 1, -1, -1) if lineage[j].output == version.output), None
            )
            if origin is not None:
                i = origin
                continue
        i -= 1
    return record.step.model_id


def retry_message(problems: Iterable[str]) -> str:
    return (
        "Some edits can't be applied. Each `find` must be copied exactly from the chapter, "
        "occur in it only once, and not overlap another edit's. Fix these and send the "
        "full list of edits again:\n" + "\n".join(f"- {p}" for p in problems)
    )


def check_edits(
    text: str, edits: Sequence[Edit | StepEdit], *, where: str = "the chapter"
) -> dict[int, str]:
    """
    Edits that can't be applied to `text` (`where` names it), by index: why not, with a snippet.

    A `find` must occur exactly once, and mustn't overlap an earlier usable edit: checking
    against all of those, in order, means the edits left over never overlap each other.
    """
    problems: dict[int, str] = {}
    usable: list[tuple[int, int, int]] = []  # (start, end, index)
    for index, edit in enumerate(edits):
        count = text.count(edit.find)
        if count != 1:
            why = f"not found in {where}" if count == 0 else f"occurs {count} times"
            problems[index] = f"({_snippet(edit.find)}): {why}"
            continue
        start = text.index(edit.find)
        end = start + len(edit.find)
        clash = next((other for s, e, other in usable if start < e and s < end), None)
        if clash is not None:
            problems[index] = f"({_snippet(edit.find)}): overlaps edit {clash + 1}"
            continue
        usable.append((start, end, index))
    return problems


def apply_edits(text: str, edits: Sequence[StepEdit]) -> str:
    """Apply edits that `check_edits` accepted, working back from the end of the text."""
    spans = sorted(((text.index(edit.find), edit) for edit in edits), key=lambda s: s[0])
    for start, edit in reversed(spans):
        text = text[:start] + edit.replace + text[start + len(edit.find) :]
    return text


def step_edits(reply: EditorReply) -> list[StepEdit]:
    return [StepEdit(find=e.find, replace=e.replace, reason=e.reason) for e in reply.edits]


def editor_message(
    steps: Sequence[StepRecord],
    record: StepRecord,
    chapter: str,
    editor: EditorSettings,
    redo: str | None = None,
    note: str | None = None,
    glossary: Sequence[GlossaryTerm] = (),
    writer_model: str = "",
) -> str:
    """
    The editor's user turn: the context steps' outputs, recent chapters, then the chapter.

    Planning comes first, so consecutive chapters' messages share a cacheable prefix. The
    entries of a setting's `glossary` for the terms the chapter uses come just before it.
    `redo` (a `redo_request`) asks for some of its edits again, and for no others. `note` is
    the author's, on what to look for. A deslop editor gets the scanner's report on the
    chapter after it (but for a redo), with the tells of `writer_model`'s family: from async
    code, call it with `asyncio.to_thread`, as the scan takes a while on a long chapter.
    """
    parts = [
        f"## {r.step.label}\n\n{r.output}"
        for r in steps
        if r.step.name in editor.context_steps and r.output
    ]
    earlier = [
        r
        for r in steps
        if r.step.kind == "chapter" and r.step.index < record.step.index and r.output
    ]
    if editor.recent_chapters:
        parts.extend(
            f"## {r.step.label} (already edited, for context)\n\n{r.output}"
            for r in earlier[-editor.recent_chapters :]
        )
    if used := terms_in(chapter, glossary):
        parts.append(glossary_block(used))
    parts.append(f"# {record.step.label}: edit this chapter\n\n{chapter}")
    if editor.style == "deslop" and redo is None:
        scan = report(chapter, model_family(writer_model))
        parts.append(f"# {SCAN_HEADING}\n\n```text\n{scan}\n```")
    if note:
        parts.append(f"# {NOTE_HEADING}\n\n{note.strip()}")
    if redo is not None:
        parts.append(f"# Edits to redo\n\n{redo}\n\n{REDO_ONLY}")
    return "\n\n".join(parts)


# heads deslop's scan of the chapter (keep prompts/editor_deslop.md's mention of it in sync)
SCAN_HEADING = "The scanner's report"

# heads the author's note on an editor pass (keep prompts/editor.md's mention of it in sync)
NOTE_HEADING = "The author's note"

# after the edits an editor pass is asked to redo: it's not a fresh pass over the chapter
REDO_ONLY = "Propose only these: leave the rest of the chapter as it is."


def redo_request(edits: Sequence[tuple[str, StepEdit, str | None]]) -> str:
    """
    The request asking for edits again, as (label, edit, comment), sent as the author's.

    Each edit gets a heading, then the author's comment (only if they wrote one: nothing is
    put in their words), then its passage and replacement quoted, so each is clearly bounded.
    """
    items: list[str] = []
    for i, (label, edit, comment) in enumerate(edits, 1):
        parts = [f"### {i}. {label}: {edit.reason}"]
        if comment:
            parts.append(f"My comment: {comment}")
        parts += [
            f"Passage:\n{_quoted(edit.find)}",
            f"Proposed:\n{_quoted(edit.replace) if edit.replace else '(cut)'}",
        ]
        items.append("\n\n".join(parts))
    return (
        "Please redo these proposed edits. Each quotes the passage it changed and the "
        "replacement proposed, with my comment where I have one; where I don't, try another "
        "way. Propose a new edit in place of each, against the text as it is now.\n\n"
        + "\n\n".join(items)
    )


def _quoted(text: str) -> str:
    """Text as a markdown quote, blank lines included, so it reads as one block."""
    return "\n".join(f"> {line}" if line else ">" for line in text.split("\n"))


def _snippet(text: str, limit: int = 60) -> str:
    flat = " ".join(text.split())
    return repr(flat if len(flat) <= limit else flat[: limit - 1] + "…")
