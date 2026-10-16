"""The chapter editor: an agent that returns targeted find/replace edits, applied by us."""

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from longform_writer.domain import StepEdit
from longform_writer.lore import terms_in
from longform_writer.prompts import glossary_block

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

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
) -> str:
    """
    The editor's user turn: the context steps' outputs, recent chapters, then the chapter.

    Planning comes first, so consecutive chapters' messages share a cacheable prefix. The
    entries of a setting's `glossary` for the terms the chapter uses come just before it.
    `redo` (a `redo_request`) asks for some of its edits again, and for no others. `note` is
    the author's, on what to look for.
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
    if note:
        parts.append(f"# {NOTE_HEADING}\n\n{note.strip()}")
    if redo is not None:
        parts.append(f"# Edits to redo\n\n{redo}\n\n{REDO_ONLY}")
    return "\n\n".join(parts)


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
