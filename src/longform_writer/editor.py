"""The chapter editor: an agent that returns targeted find/replace edits, applied by us."""

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from longform_writer.domain import StepEdit

if TYPE_CHECKING:
    from collections.abc import Sequence

    from longform_writer.domain import EditorSettings, StepRecord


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
    if problems := edit_problems(ctx.deps, reply.edits):
        raise ModelRetry(
            "Some edits can't be applied. Each `find` must be copied exactly from the chapter, "
            "occur in it only once, and not overlap another edit's. Fix these and send the "
            "full list of edits again:\n" + "\n".join(f"- {p}" for p in problems)
        )
    return reply


def edit_problems(text: str, edits: Sequence[Edit | StepEdit]) -> list[str]:
    """Why each unusable edit can't be applied: not found, ambiguous, or overlapping."""
    problems: list[str] = []
    spans: list[tuple[int, int, int]] = []
    for number, edit in enumerate(edits, 1):
        count = text.count(edit.find)
        if count != 1:
            where = "not found in the chapter" if count == 0 else f"occurs {count} times"
            problems.append(f"edit {number} ({_snippet(edit.find)}): {where}")
            continue
        start = text.index(edit.find)
        spans.append((start, start + len(edit.find), number))
    spans.sort()
    for (_, end, first), (start, _, second) in zip(spans, spans[1:], strict=False):
        if start < end:
            problems.append(f"edits {first} and {second} overlap")
    return problems


def apply_edits(text: str, edits: Sequence[StepEdit]) -> str:
    """Apply edits that `edit_problems` accepted, working back from the end of the text."""
    spans = sorted(((text.index(edit.find), edit) for edit in edits), key=lambda s: s[0])
    for start, edit in reversed(spans):
        text = text[:start] + edit.replace + text[start + len(edit.find) :]
    return text


def step_edits(reply: EditorReply) -> list[StepEdit]:
    return [StepEdit(find=e.find, replace=e.replace, reason=e.reason) for e in reply.edits]


def editor_message(
    steps: Sequence[StepRecord], record: StepRecord, chapter: str, editor: EditorSettings
) -> str:
    """
    The editor's user turn: the context steps' outputs, recent chapters, then the chapter.

    Planning comes first, so consecutive chapters' messages share a cacheable prefix.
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
    parts.append(f"# {record.step.label}: edit this chapter\n\n{chapter}")
    return "\n\n".join(parts)


def _snippet(text: str, limit: int = 60) -> str:
    flat = " ".join(text.split())
    return repr(flat if len(flat) <= limit else flat[: limit - 1] + "…")
