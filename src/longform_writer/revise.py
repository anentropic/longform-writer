"""
Revising a finished story: the Revise chat and editor passes.

Both propose edits in rounds. Nothing changes until the user decides which to apply; the
applied ones become new chapter versions.
"""

import asyncio
import logging
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field
from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    RunContext,
    TextPart,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai.exceptions import UnexpectedModelBehavior

from longform_writer.domain import Finalise, StepEdit, StepSettings, Usage
from longform_writer.editor import (
    Edit,
    apply_edits,
    check_edits,
    editor_agent,
    editor_message,
    retry_message,
    step_edits,
)
from longform_writer.llm import make_model_settings
from longform_writer.pipeline import (
    Sleep,
    call_with_http_retries,
    describe_model_failure,
    format_finalise,
    parse_finalise,
    plan_editor,
    render_run_prompt,
    usage_of,
)
from longform_writer.prompts import REVISE_STORY_PROMPT

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
    from datetime import datetime

    from longform_writer.config import Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import (
        EditStatus,
        RevisionEdit,
        RevisionRound,
        RoundStatus,
        RunRecord,
        StepRecord,
    )
    from longform_writer.llm import ModelFactory

logger = logging.getLogger(__name__)

# The Revise chat's least max_tokens (the run's own is for writing one chapter): a reply may
# reason over the whole story and edit many chapters. Only tokens used are charged.
REVISE_MAX_TOKENS = 32_000

# added to the title of a story saved as a copy
COPY_MARK = "(copy)"
# an old title-and-teaser Finalise reply's title line, up to the title itself
_TITLE_LINE = re.compile(r"^([\s#*_>-]*title[\s*_]*:[ \t*_]*).*$", re.IGNORECASE | re.MULTILINE)


class RevisionError(Exception):
    """A round failed for a reason that reads well as it is (no exception type needed)."""


class ChapterEdit(Edit):
    chapter: int = Field(description="The number of the chapter this edit changes")


class ReviseReply(BaseModel):
    message: str = Field(description="What you say to the author")
    edits: list[ChapterEdit] = Field(
        description="Edits you propose; empty when you're only discussing the story"
    )


# deps: each chapter's current text by chapter number, which the validator checks edits against
revise_agent = Agent(
    output_type=ReviseReply, deps_type=dict[int, str], name="longform-reviser", retries=2
)


@revise_agent.output_validator
def _check_reply(ctx: RunContext[dict[int, str]], reply: ReviseReply) -> ReviseReply:
    if problems := reply_problems(ctx.deps, reply.edits):
        raise ModelRetry(retry_message(problems))
    return reply


def reply_problems(chapters: Mapping[int, str], edits: Sequence[ChapterEdit]) -> list[str]:
    """Why each of a reply's edits can't be applied, numbered by its place in the reply."""
    problems: dict[int, str] = {}
    by_chapter: dict[int, list[int]] = {}
    for index, edit in enumerate(edits):
        if edit.chapter in chapters:
            by_chapter.setdefault(edit.chapter, []).append(index)
        else:
            problems[index] = f"there is no chapter {edit.chapter}"
    for chapter, indices in by_chapter.items():
        found = check_edits(chapters[chapter], [edits[i] for i in indices])
        problems.update({indices[i]: f"in chapter {chapter} {p}" for i, p in found.items()})
    return [f"edit {index + 1} {problems[index]}" for index in sorted(problems)]


def chapters_of(steps: Sequence[StepRecord]) -> dict[int, StepRecord]:
    """The written chapters by number."""
    return {
        r.step.chapter_number: r
        for r in steps
        if r.step.kind == "chapter" and r.step.chapter_number is not None and r.output
    }


def story_context(steps: Sequence[StepRecord], context_steps: Collection[str]) -> str:
    """The planning steps the reviser sees, then every chapter's current text."""
    plan = [f"## {r.step.label}\n\n{r.output}" for r in steps if r.step.name in context_steps]
    chapters = [f"## {r.step.label}\n\n{r.output}" for r in chapters_of(steps).values()]
    parts = [*(["# The plan", *plan] if plan else []), "# The story", *chapters]
    return "\n\n".join(parts)


def chat_history(
    rounds: Sequence[RevisionRound], steps: Sequence[StepRecord]
) -> tuple[list[ModelMessage], str]:
    """
    Earlier chat rounds as turns, and a note of what became of the last one's edits.

    The note starts the next user turn, so the model knows which edits were applied. Edits
    reopened (`reopen_round`) and decided on again update it: by number if they came from the
    last reply, else as reconsidered earlier edits.
    """
    labels = {r.step.index: r.step.label for r in steps}
    origins = _reopened_origins(rounds)
    history: list[ModelMessage] = []
    last: dict[int, RevisionEdit] = {}  # the last reply's edits, by number, as decided
    last_round: int | None = None
    reconsidered: list[RevisionEdit] = []
    for done in rounds:
        if done.kind != "chat" or done.status != "done":
            continue
        if done.reply:
            proposed = "".join(
                f"\n{e.number}. {labels.get(e.step_index, '?')}: {e.edit.reason}"
                for e in done.edits
            )
            reply = done.reply + (f"\n\nProposed edits:{proposed}" if proposed else "")
            note = decision_note(list(last.values()), reconsidered, labels)
            history.append(
                ModelRequest(parts=[UserPromptPart(content=note + (done.request or ""))])
            )
            history.append(ModelResponse(parts=[TextPart(content=reply)]))
            last, last_round, reconsidered = {e.number: e for e in done.edits}, done.round, []
        elif done.reopened_from is not None:
            for e in done.edits:
                origin_round, number = origins.get((done.round, e.number), (done.round, e.number))
                if origin_round == last_round and number in last:
                    last[number] = replace(last[number], status=e.status)
                else:
                    reconsidered.append(e)
    return history, decision_note(list(last.values()), reconsidered, labels)


def _reopened_origins(rounds: Sequence[RevisionRound]) -> dict[tuple[int, int], tuple[int, int]]:
    """Each reopened edit, as (round, number): the round and number it was first proposed as."""
    by_round = {r.round: r for r in rounds}
    origins: dict[tuple[int, int], tuple[int, int]] = {}
    for r in rounds:  # in order, so a reopened round's source is already resolved
        source = by_round.get(r.reopened_from) if r.reopened_from is not None else None
        if source is None:
            continue
        # as reopen_round copies them: the source's unapplied edits, in order
        unapplied = [e for e in source.edits if e.status != "applied"]
        for e, was in zip(r.edits, unapplied, strict=False):
            origins[r.round, e.number] = origins.get(
                (source.round, was.number), (source.round, was.number)
            )
    return origins


def decision_note(
    edits: Sequence[RevisionEdit],
    reconsidered: Sequence[RevisionEdit] = (),
    labels: Mapping[int, str] | None = None,
) -> str:
    """
    E.g. '(Of your last edits: applied 1, 3; rejected 2.)', or '' if there were none.

    `reconsidered` are earlier replies' edits, reopened and decided on again since.
    """
    groups = {"applied": "applied", "rejected": "rejected", "stale": "no longer matched the text"}
    parts = [
        f"{label} {', '.join(str(e.number) for e in edits if e.status == status)}"
        for status, label in groups.items()
        if any(e.status == status for e in edits)
    ]
    notes = [f"(Of your last edits: {'; '.join(parts)}.)"] if parts else []
    if named := [
        f"{(labels or {}).get(e.step_index, '?')}: {e.edit.reason} ({groups[e.status]})"
        for e in reconsidered
        if e.status in groups
    ]:
        notes.append(f"(Earlier edits, reconsidered: {'; '.join(named)}.)")
    return "\n".join(notes) + "\n\n" if notes else ""


@dataclass
class _Spent:
    usage: Usage = Usage()

    def add(self, more: Usage) -> None:
        self.usage = Usage(*(a + b for a, b in zip(self.usage, more, strict=True)))


async def revise_story(
    repo: Repository,
    workspace: Workspace,
    run_id: str,
    round_number: int,
    model_factory: ModelFactory,
    *,
    sleep: Sleep = asyncio.sleep,
) -> None:
    """Get the model's reply to a chat round's request, with any edits it proposes."""

    async def work(run: RunRecord, current: RevisionRound, spent: _Spent) -> RoundStatus:
        steps = repo.get_steps(run_id)
        chapters = chapters_of(steps)
        instructions = (
            _run_prompt(workspace, run, REVISE_STORY_PROMPT)
            + "\n\n"
            + story_context(steps, workspace.config.editor.context_steps)
        )
        history, note = chat_history(
            [r for r in repo.get_rounds(run_id) if r.round < round_number], steps
        )
        model = model_factory(current.model_id)
        step_settings = _settings(workspace, run, current.model_id)
        settings = make_model_settings(step_settings)
        with capture_run_messages() as messages:
            try:
                result = await call_with_http_retries(
                    lambda: revise_agent.run(
                        note + (current.request or ""),
                        model=model,
                        message_history=history,
                        instructions=instructions,
                        deps={number: r.output or "" for number, r in chapters.items()},
                        model_settings=settings,
                    ),
                    run.settings,
                    sleep,
                )
            except UnexpectedModelBehavior as e:
                problem, out_of_tokens = describe_model_failure(e, step_settings.max_tokens)
                if not out_of_tokens:
                    raise
                raise RevisionError(
                    f"{problem}. Reasoning tokens count towards max_tokens: lower the "
                    f"reasoning effort for {current.model_id} in config.yaml"
                ) from e
            finally:
                spent.add(usage_of(messages))
        reply = result.output
        repo.add_round_edits(
            run_id,
            round_number,
            [
                (chapters[e.chapter].step.index, StepEdit(e.find, e.replace, e.reason))
                for e in reply.edits
            ],
        )
        status: RoundStatus = "ready" if reply.edits else "done"
        repo.finish_round(
            run_id, round_number, status=status, reply=reply.message, usage=spent.usage
        )
        return status

    await _round_job(repo, run_id, round_number, work)


async def editor_pass(
    repo: Repository,
    workspace: Workspace,
    run_id: str,
    round_number: int,
    model_factory: ModelFactory,
    *,
    sleep: Sleep = asyncio.sleep,
) -> None:
    """Run the editor over every chapter, proposing its edits rather than applying them."""

    async def work(run: RunRecord, current: RevisionRound, spent: _Spent) -> RoundStatus:
        editor = plan_editor(
            workspace,
            model_id=current.model_id,
            genre_name=run.genre_name,
            story_prompt=run.story_prompt,
            settings=run.settings,
            genre_guidance=run.genre_guidance,
            background=run.background,
        )
        model = model_factory(editor.model_id)
        settings = make_model_settings(editor.settings)
        steps = repo.get_steps(run_id)
        errors: list[str] = []
        proposed = 0

        async def edit(record: StepRecord, chapter: str) -> None:
            message = editor_message(steps, record, chapter, editor)
            with capture_run_messages() as messages:
                try:
                    result = await call_with_http_retries(
                        lambda: editor_agent.run(
                            message,
                            model=model,
                            deps=chapter,
                            instructions=editor.instructions,
                            model_settings=settings,
                        ),
                        run.settings,
                        sleep,
                    )
                finally:
                    spent.add(usage_of(messages))
            edits = step_edits(result.output)
            repo.add_round_edits(run_id, round_number, [(record.step.index, e) for e in edits])
            nonlocal proposed
            proposed += len(edits)

        for record in chapters_of(steps).values():
            try:
                await edit(record, record.output or "")
            except Exception as e:  # one chapter failing shouldn't lose the others' edits
                logger.warning("Editor pass on %s failed: %s", record.step.label, e)
                errors.append(f"{record.step.label}: {type(e).__name__}: {e}")
        status: RoundStatus = "ready" if proposed else ("failed" if errors else "done")
        error = "; ".join(errors) or None
        repo.finish_round(run_id, round_number, status=status, usage=spent.usage, error=error)
        return status

    await _round_job(repo, run_id, round_number, work)


async def _round_job(
    repo: Repository,
    run_id: str,
    round_number: int,
    work: Callable[[RunRecord, RevisionRound, _Spent], Awaitable[RoundStatus]],
) -> None:
    """Run a round's work, marking the round failed if it raises or is cancelled."""
    run = repo.get_run(run_id)
    current = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if run is None or current is None:
        raise KeyError(f"{run_id} round {round_number}")
    spent = _Spent()
    try:
        await work(run, current, spent)
    except asyncio.CancelledError:
        repo.finish_round(
            run_id, round_number, status="failed", usage=spent.usage, error="cancelled"
        )
        raise
    except Exception as e:
        logger.exception("Revision round %d of run %s failed", round_number, run_id)
        repo.finish_round(
            run_id,
            round_number,
            status="failed",
            usage=spent.usage,
            error=str(e) if isinstance(e, RevisionError) else f"{type(e).__name__}: {e}",
        )


def apply_decisions(
    repo: Repository, run_id: str, round_number: int, ticked: Collection[int]
) -> dict[int, EditStatus]:
    """
    Apply a ready round's ticked edits and reject the rest; returns each edit's outcome.

    Ticked edits are checked against each chapter's current text first: one that no longer
    matches it exactly once, or overlaps another ticked edit, is marked stale instead.
    """
    current = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if current is None or current.status != "ready":
        raise ValueError(f"Round {round_number} has no edits waiting for a decision")
    outputs = {r.step.index: r.output or "" for r in repo.get_steps(run_id)}
    statuses: dict[int, EditStatus] = {}
    by_step: dict[int, list[RevisionEdit]] = {}
    for proposed in current.edits:
        if proposed.number in ticked:
            by_step.setdefault(proposed.step_index, []).append(proposed)
        else:
            statuses[proposed.number] = "rejected"
    updates: list[tuple[int, str, list[StepEdit]]] = []
    for step_index, proposals in by_step.items():
        text = outputs.get(step_index, "")
        problems = check_edits(text, [p.edit for p in proposals])
        good = [p.edit for i, p in enumerate(proposals) if i not in problems]
        for i, proposal in enumerate(proposals):
            statuses[proposal.number] = "stale" if i in problems else "applied"
        if good:
            updates.append((step_index, apply_edits(text, good), good))
    statuses = dict(sorted(statuses.items()))
    repo.apply_round(
        run_id,
        round_number,
        source="revision" if current.kind == "chat" else "editor",
        model_id=current.model_id,
        statuses=statuses,
        updates=updates,
    )
    return statuses


def apply_to_copy(
    repo: Repository, run_id: str, round_number: int, ticked: Collection[int], copy_id: str
) -> dict[int, EditStatus]:
    """
    Save the story as a copy (`copy_id`) with a ready round's ticked edits applied to it.

    The original is left as it was, its round still waiting for a decision. Returns each
    edit's outcome in the copy, as `apply_decisions` does.
    """
    current = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if current is None or current.status != "ready":
        raise ValueError(f"Round {round_number} has no edits waiting for a decision")
    if not ticked:
        raise ValueError("Tick the edits to apply to the copy")
    repo.copy_run(run_id, copy_id)
    _mark_copy_title(repo, copy_id)
    return apply_decisions(repo, copy_id, round_number, ticked)


def _mark_copy_title(repo: Repository, copy_id: str) -> None:
    """
    Title a copy 'Original title (copy)', as if the user had edited it: renaming drops it.

    A Finalise in the old title-and-teaser format gets only its title line changed, and keeps
    no synopsis or author's notes (Complete still redoes it). Left alone if it has no title.
    """
    run = repo.get_run(copy_id)
    title = next(
        (r for r in repo.get_steps(copy_id) if r.step.kind == "title" and r.status == "done"),
        None,
    )
    if run is None or title is None or title.output is None:
        return
    finalise = parse_finalise(title.output)
    if isinstance(finalise, Finalise):
        marked = replace(finalise, title=f"{finalise.title} {COPY_MARK}")
        output = format_finalise(marked)
    elif run.title:
        # empty, like the synopsis and notes it never had, as far as anything reads them
        marked = Finalise(f"{run.title} {COPY_MARK}", run.teaser or "", "", "")
        output = _TITLE_LINE.sub(lambda m: m.group(1) + marked.title, title.output, count=1)
    else:
        return
    repo.edit_step(copy_id, title.step.index, output=output, finalise=marked)


def edit_fit(current: RevisionRound, steps: Sequence[StepRecord]) -> dict[int, str | None]:
    """
    Each of a round's edits (by number): why it no longer fits the current text, or None.

    Checked per chapter in proposal order, like `apply_decisions` will.
    """
    outputs = {r.step.index: r.output or "" for r in steps}
    by_step: dict[int, list[RevisionEdit]] = {}
    for proposed in current.edits:
        by_step.setdefault(proposed.step_index, []).append(proposed)
    fit: dict[int, str | None] = {}
    for step_index, proposals in by_step.items():
        problems = check_edits(outputs.get(step_index, ""), [p.edit for p in proposals])
        fit.update({p.number: problems.get(i) for i, p in enumerate(proposals)})
    return dict(sorted(fit.items()))


def text_as_of(record: StepRecord, when: datetime, *, before: bool = False) -> str | None:
    """
    A step's text at `when` (just before it, with `before`): its latest version by then.

    A step with no versions predates them and hasn't changed since: its current output. One
    whose versions all came later gives None: it was revised before the text it replaced
    was kept (schema 6), so its text from then is lost.
    """
    kept = [v for v in record.versions if v.output is not None]
    earlier = [
        v.output for v in kept if v.created_at < when or (not before and v.created_at == when)
    ]
    if earlier:
        return earlier[-1]
    return None if kept else record.output or ""


def reopen_round(repo: Repository, run_id: str, round_number: int) -> int:
    """
    Offer a decided round's unapplied edits again, as a new round; returns its number.

    They're checked against the chapters as they are now when applied, as usual.
    """
    source = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if source is None or source.status not in ("done", "failed"):
        raise ValueError(f"Round {round_number} hasn't been decided on")
    unapplied = [e for e in source.edits if e.status != "applied"]
    if not unapplied:
        raise ValueError(f"Round {round_number} has no unapplied edits")
    number = repo.start_round(run_id, source.kind, source.model_id, reopened_from=round_number)
    repo.add_round_edits(run_id, number, [(e.step_index, e.edit) for e in unapplied])
    repo.finish_round(run_id, number, status="ready")
    return number


def restore_before_round(repo: Repository, run_id: str, round_number: int) -> int:
    """
    Put every chapter back to its text from just before a round was applied.

    Later changes are undone too: it's the story as it was then. Saved as new versions, so
    nothing is lost. Returns how many chapters changed. Changes nothing if any chapter's text
    from then is lost (see `text_as_of`).
    """
    source = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if (
        source is None
        or source.applied_at is None
        or not any(e.status == "applied" for e in source.edits)
    ):
        raise ValueError(f"Round {round_number} wasn't applied")
    applied_at = source.applied_at
    # every written chapter, including any an edit cut to nothing
    chapters = [
        r for r in repo.get_steps(run_id) if r.step.kind == "chapter" and r.output is not None
    ]
    then = {r.step.index: text_as_of(r, applied_at, before=True) for r in chapters}
    if lost := [r.step.label for r in chapters if then[r.step.index] is None]:
        raise ValueError(
            f"Can't restore: the text of {', '.join(lost)} from before round {round_number} "
            "wasn't kept (it was revised before version history kept original text)"
        )
    updates = [
        (r.step.index, text)
        for r in chapters
        if (text := then[r.step.index]) is not None and text != r.output
    ]
    repo.restore_chapters(run_id, round_number, updates)
    return len(updates)


def finalise_is_stale(steps: Sequence[StepRecord]) -> bool:
    """Whether a chapter has changed since the run's title step was last done."""
    title = next((r for r in steps if r.step.kind == "title" and r.status == "done"), None)
    if title is None or title.finished_at is None:
        return False
    finished = title.finished_at
    return any(
        v.created_at > finished for r in steps if r.step.kind == "chapter" for v in r.versions
    )


def _run_prompt(workspace: Workspace, run: RunRecord, prompt_name: str) -> str:
    return render_run_prompt(
        workspace,
        prompt_name,
        genre_name=run.genre_name,
        story_prompt=run.story_prompt,
        settings=run.settings,
        genre_guidance=run.genre_guidance,
        background=run.background,
    )


def _settings(workspace: Workspace, run: RunRecord, model_id: str) -> StepSettings:
    return StepSettings(
        temperature=run.settings.temperature,
        min_p=run.settings.min_p,
        max_tokens=max(run.settings.max_tokens, REVISE_MAX_TOKENS),
        min_response_chars=0,
        extras=dict(workspace.config.models.get(model_id, {})),
    )
