"""
Revising a story: the Revise chat and editor passes.

Both propose edits in rounds. Nothing changes until the user decides which to apply; the
applied ones become new versions of the steps they edit. A story can be revised once it's
finished, or while it's paused for review: then edits to its plan shape the chapters to come.
"""

import asyncio
import logging
from dataclasses import dataclass, field, replace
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

from longform_writer.domain import StepEdit, StepSettings, Usage
from longform_writer.editor import (
    Edit,
    apply_edits,
    check_edits,
    editor_agent,
    editor_message,
    step_edits,
)
from longform_writer.editor import redo_request as editor_redo_request
from longform_writer.export import COPY_MARK, marked_title
from longform_writer.llm import make_model_settings, provider_of, session_id
from longform_writer.pipeline import (
    Sleep,
    call_with_http_retries,
    describe_model_failure,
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
        PlannedStep,
        RevisionEdit,
        RevisionRound,
        RoundStatus,
        RunRecord,
        RunStatus,
        StepRecord,
    )
    from longform_writer.llm import ModelFactory

logger = logging.getLogger(__name__)

# The Revise chat's least max_tokens, if the run has one (it's for writing one chapter): a
# reply may reason over the whole story and edit many chapters. Only tokens used are charged.
REVISE_MAX_TOKENS = 32_000

# the run statuses a story can be revised in (while no job is running for it): finished, or
# paused, for review or stopped (cancelled, interrupted, failed)
REVISABLE_STATUSES: frozenset[RunStatus] = frozenset(
    {"completed", "awaiting_review", "cancelled", "interrupted", "failed"}
)


class RevisionError(Exception):
    """A round failed for a reason that reads well as it is (no exception type needed)."""


class PartEdit(Edit):
    part: str = Field(
        description="The heading of the part this edit changes, e.g. `Chapter 3` or `Final plan`"
    )


class ReviseReply(BaseModel):
    message: str = Field(description="What you say to the author")
    edits: list[PartEdit] = Field(
        description="Edits you propose; empty when you're only discussing the story"
    )


# deps: the current text of each part the reply may edit, by its heading (the step's label),
# which the validator checks edits against
revise_agent = Agent(
    output_type=ReviseReply, deps_type=dict[str, str], name="longform-reviser", retries=2
)


@revise_agent.output_validator
def _check_reply(ctx: RunContext[dict[str, str]], reply: ReviseReply) -> ReviseReply:
    if problems := reply_problems(ctx.deps, reply.edits):
        raise ModelRetry(
            "Some edits can't be applied. Each edit must name a part you may edit, and its "
            "`find` must be copied exactly from that part, occur in it only once, and not "
            "overlap another edit's. Fix these and send your full reply again:\n"
            + "\n".join(f"- {p}" for p in problems)
        )
    return reply


def resolve_part(parts: Collection[str], name: str) -> str | None:
    """
    The part (a step's label) an edit's `part` names, if one of `parts`.

    Case, spacing and markdown decoration don't matter, and a bare number is a chapter's.
    """

    def key(text: str) -> str:
        flat = " ".join(text.strip().strip("#*_").split()).casefold()
        return f"chapter {flat}" if flat.isdigit() else flat

    wanted = key(name)
    return next((part for part in parts if key(part) == wanted), None)


def reply_problems(parts: Mapping[str, str], edits: Sequence[PartEdit]) -> list[str]:
    """Why each of a reply's edits can't be applied, numbered by its place in the reply."""
    problems: dict[int, str] = {}
    by_part: dict[str, list[int]] = {}
    for index, edit in enumerate(edits):
        part = resolve_part(parts, edit.part)
        if part is None:
            allowed = ", ".join(parts) or "nothing"
            problems[index] = f"changes {edit.part!r}, which you may not edit (you may: {allowed})"
        else:
            by_part.setdefault(part, []).append(index)
    for part, indices in by_part.items():
        found = check_edits(parts[part], [edits[i] for i in indices], where=part)
        problems.update({indices[i]: f"in {part} {p}" for i, p in found.items()})
    return [f"edit {index + 1} {problems[index]}" for index in sorted(problems)]


def chapters_of(steps: Sequence[StepRecord]) -> dict[int, StepRecord]:
    """The written chapters by number (not one in review: that's a draft)."""
    return {
        r.step.chapter_number: r
        for r in steps
        if r.step.kind == "chapter"
        and r.step.chapter_number is not None
        and r.status == "done"
        and r.output
    }


def target_choices(steps: Sequence[StepRecord]) -> list[tuple[str, int]]:
    """The steps a Revise chat round can be given to edit, as (label, index)."""
    return [(r.step.label, r.step.index) for r in steps if _editable(r)]


def _editable(record: StepRecord) -> bool:
    """
    Whether a round can edit the step: it's written (if only to nothing, by an edit).

    Not Finalise, whose text is parsed into the run's title and summary: Redo Finalise.
    """
    return record.status == "done" and record.output is not None and record.step.kind != "title"


def default_targets(
    run: RunRecord, steps: Sequence[StepRecord], plan_steps: Collection[str]
) -> list[int]:
    """
    What the Revise chat edits unless told otherwise: a finished story's chapters.

    An unfinished one (paused for review, or stopped) gets its plan (`plan_steps`, the editor's
    context steps) instead, to change where the chapters still to come go.
    """
    written = [r for r in steps if _editable(r)]
    if run.status == "completed":
        return [r.step.index for r in written if r.step.kind == "chapter"]
    return [r.step.index for r in written if r.step.name in plan_steps]


def round_targets(current: RevisionRound, steps: Sequence[StepRecord]) -> list[StepRecord]:
    """The written steps a chat round may edit: its targets, or every chapter (older rounds)."""
    written = [r for r in steps if _editable(r)]
    if current.targets is None:
        return [r for r in written if r.step.kind == "chapter"]
    return [r for r in written if r.step.index in current.targets]


def parts_label(steps: Sequence[PlannedStep]) -> str:
    """E.g. 'Final plan, Characters, Chapters 1–3, 5': chapters by number, in runs."""
    names = [s.label for s in steps if s.kind != "chapter" or s.chapter_number is None]
    numbers = sorted(
        s.chapter_number for s in steps if s.kind == "chapter" and s.chapter_number is not None
    )
    if numbers:
        spans: list[list[int]] = []
        for number in numbers:
            if spans and number == spans[-1][-1] + 1:
                spans[-1].append(number)
            else:
                spans.append([number])
        listed = ", ".join(str(s[0]) if len(s) == 1 else f"{s[0]}–{s[-1]}" for s in spans)
        names.append(f"{'Chapter' if len(numbers) == 1 else 'Chapters'} {listed}")
    return ", ".join(names)


def targets_note(current: RevisionRound, steps: Sequence[StepRecord]) -> str:
    """
    E.g. '(You may edit: Final plan.)', starting a chat round's user turn; '' for older rounds.

    From the round's stored targets, so a replayed turn reads as it was sent.
    """
    if current.targets is None:
        return ""
    by_index = {r.step.index: r.step for r in steps}
    named = [by_index[i] for i in sorted(current.targets) if i in by_index]
    return f"(You may edit: {parts_label(named) or 'nothing'}.)\n\n"


def story_context(
    steps: Sequence[StepRecord], context_steps: Collection[str], targets: Collection[int] = ()
) -> str:
    """
    The planning steps the reviser sees (with any it may edit), then every chapter's text.

    In a story still being written, a line says which chapters are still to come.
    """
    plan = [
        f"## {r.step.label}\n\n{r.output}"
        for r in steps
        if r.step.kind != "chapter"
        and r.status == "done"
        and r.output
        and (r.step.name in context_steps or r.step.index in targets)
    ]
    chapters = [f"## {r.step.label}\n\n{r.output}" for r in chapters_of(steps).values()]
    to_come = [r.step for r in steps if r.step.kind == "chapter" and r.status != "done"]
    if to_come:
        chapters.insert(
            0, f"(Not written yet: {parts_label(to_come)}. They'll be written from the plan.)"
        )
    parts = [*(["# The plan", *plan] if plan else []), "# The story", *chapters]
    return "\n\n".join(parts)


def chat_history(
    rounds: Sequence[RevisionRound], steps: Sequence[StepRecord]
) -> tuple[list[ModelMessage], str]:
    """
    Earlier chat rounds as turns, and a note of what became of the last one's edits.

    The note starts the next user turn, so the model knows which edits were applied (then
    comes the `targets_note` of what it may edit, as in each replayed turn). Edits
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
            request = note + targets_note(done, steps) + (done.request or "")
            history.append(ModelRequest(parts=[UserPromptPart(content=request)]))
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
    groups = {
        "applied": "applied",
        "rejected": "rejected",
        "stale": "no longer matched the text",
        "redo": "sent back to redo",
    }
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
    """A round's usage so far, and the providers OpenRouter routed its requests to."""

    usage: Usage = Usage()
    providers: list[str] = field(default_factory=list[str])

    def add(self, messages: Sequence[ModelMessage]) -> None:
        """Count a call's responses (failed attempts cost tokens too)."""
        more = usage_of(messages)
        self.usage = Usage(*(a + b for a, b in zip(self.usage, more, strict=True)))
        for message in messages:
            if isinstance(message, ModelResponse) and (provider := provider_of(message)):
                self.providers.append(provider)

    @property
    def provider(self) -> str | None:
        return ", ".join(dict.fromkeys(self.providers)) or None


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
        editable = {r.step.label: r for r in round_targets(current, steps)}
        instructions = (
            _run_prompt(workspace, run, REVISE_STORY_PROMPT)
            + "\n\n"
            + story_context(
                steps,
                workspace.config.editor.context_steps,
                {r.step.index for r in editable.values()},
            )
        )
        history, note = chat_history(
            [r for r in repo.get_rounds(run_id) if r.round < round_number], steps
        )
        model = model_factory(current.model_id)
        step_settings = _settings(workspace, run, current)
        settings = make_model_settings(
            step_settings, session_id=session_id(run_id, "revise", current.model_id)
        )
        logger.info("Run %s round %d: Revise chat on %s", run_id, round_number, current.model_id)
        with capture_run_messages() as messages:
            try:
                result = await call_with_http_retries(
                    lambda: revise_agent.run(
                        note + targets_note(current, steps) + (current.request or ""),
                        model=model,
                        message_history=history,
                        instructions=instructions,
                        deps={label: r.output or "" for label, r in editable.items()},
                        model_settings=settings,
                    ),
                    run.settings,
                    sleep,
                )
            except UnexpectedModelBehavior as e:
                problem, out_of_tokens = describe_model_failure(e, step_settings.max_tokens)
                if not out_of_tokens:
                    raise
                limit = (
                    "max_tokens"
                    if step_settings.max_tokens is not None
                    else "the model's output limit"
                )
                raise RevisionError(
                    f"{problem}. Reasoning tokens count towards {limit}: lower the "
                    f"reasoning effort for {current.model_id}, or raise max tokens"
                ) from e
            finally:
                spent.add(messages)
        reply = result.output
        edits: list[tuple[int, StepEdit]] = []
        for e in reply.edits:
            part = resolve_part(editable, e.part)
            assert part is not None  # the validator saw to it
            edits.append((editable[part].step.index, StepEdit(e.find, e.replace, e.reason)))
        repo.add_round_edits(run_id, round_number, edits)
        status: RoundStatus = "ready" if reply.edits else "done"
        repo.finish_round(
            run_id,
            round_number,
            status=status,
            reply=reply.message,
            usage=spent.usage,
            provider=spent.provider,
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
            reasoning=current.reasoning,
            max_tokens=_editor_max_tokens(workspace, run, current),
        )
        model = model_factory(editor.model_id)
        settings = make_model_settings(
            editor.settings, session_id=session_id(run_id, "editor", editor.model_id)
        )
        steps = repo.get_steps(run_id)
        errors: list[str] = []
        proposed = 0

        async def edit(record: StepRecord, chapter: str) -> None:
            message = editor_message(steps, record, chapter, editor)
            logger.info(
                "Run %s round %d: editor pass, %s on %s",
                run_id,
                round_number,
                record.step.label,
                editor.model_id,
            )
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
                    spent.add(messages)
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
        repo.finish_round(
            run_id,
            round_number,
            status=status,
            usage=spent.usage,
            error=error,
            provider=spent.provider,
        )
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
            run_id,
            round_number,
            status="failed",
            usage=spent.usage,
            error="cancelled",
            provider=spent.provider,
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
            provider=spent.provider,
        )


def apply_decisions(
    repo: Repository,
    run_id: str,
    round_number: int,
    ticked: Collection[int],
    redo: Mapping[int, str] | None = None,
) -> dict[int, EditStatus]:
    """
    Apply a ready round's ticked edits and reject the rest; returns each edit's outcome.

    Ticked edits are checked against each chapter's current text first: one that no longer
    matches it exactly once, or overlaps another ticked edit, is marked stale instead. Edits
    in `redo` (by number, with the author's comment, maybe empty) are marked to be proposed
    again: `start_redo` then asks for them.
    """
    current = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if current is None or current.status != "ready":
        raise ValueError(f"Round {round_number} has no edits waiting for a decision")
    redo = redo or {}
    _check_exclusive(ticked, redo)
    outputs = {r.step.index: r.output or "" for r in repo.get_steps(run_id)}
    statuses: dict[int, EditStatus] = {}
    by_step: dict[int, list[RevisionEdit]] = {}
    for proposed in current.edits:
        if proposed.number in ticked:
            by_step.setdefault(proposed.step_index, []).append(proposed)
        elif proposed.number in redo:
            statuses[proposed.number] = "redo"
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
        comments={n: c.strip() for n, c in redo.items() if c.strip()},
    )
    return statuses


def _check_exclusive(ticked: Collection[int], redo: Mapping[int, str]) -> None:
    if both := sorted(set(ticked) & set(redo)):
        raise ValueError(f"Edits can't be both applied and redone: {', '.join(map(str, both))}")


def start_redo(repo: Repository, run_id: str, round_number: int) -> int | None:
    """
    Open a chat round asking again for a decided round's edits sent back to redo.

    Returns its number (for `revise_story` to run), or None if none were sent back. It's
    asked of the round's model, with its reasoning (and a chat round's max_tokens); it may
    edit the parts the round could (a chat round with no stored targets, every chapter), and
    those its redone edits change.
    """
    rounds = repo.get_rounds(run_id)
    source = next((r for r in rounds if r.round == round_number), None)
    if source is None:
        raise KeyError(f"{run_id} round {round_number}")
    redo = [e for e in source.edits if e.status == "redo"]
    if not redo:
        return None
    steps = repo.get_steps(run_id)
    allowed = {e.step_index for e in redo}
    if source.kind == "chat":
        allowed |= {r.step.index for r in round_targets(source, steps)}
    targets = [r.step.index for r in steps if _editable(r) and r.step.index in allowed]
    labels = {r.step.index: r.step.label for r in steps}
    return repo.start_round(
        run_id,
        "chat",
        source.model_id,
        request=redo_request(redo, labels),
        targets=targets,
        reasoning=source.reasoning,
        # an editor pass's max_tokens is for editing one chapter
        max_tokens=source.max_tokens if source.kind == "chat" else None,
    )


def redo_request(edits: Sequence[RevisionEdit], labels: Mapping[int, str]) -> str:
    """The chat request asking for `edits` again, sent as the author's message."""
    return editor_redo_request([(labels.get(e.step_index, "?"), e.edit, e.comment) for e in edits])


def apply_to_copy(
    repo: Repository,
    run_id: str,
    round_number: int,
    ticked: Collection[int],
    copy_id: str,
    redo: Mapping[int, str] | None = None,
) -> dict[int, EditStatus]:
    """
    Save the story as a copy (`copy_id`) with a ready round's ticked edits applied to it.

    The original is left as it was, its round still waiting for a decision. Returns each
    edit's outcome in the copy, as `apply_decisions` does (`redo`'s are marked in the copy).
    """
    current = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if current is None or current.status != "ready":
        raise ValueError(f"Round {round_number} has no edits waiting for a decision")
    if not ticked and not redo:
        raise ValueError("Tick the edits to apply to the copy")
    _check_exclusive(ticked, redo or {})  # before there's a copy to leave behind
    copy_story(repo, run_id, copy_id)
    return apply_decisions(repo, copy_id, round_number, ticked, redo)


def copy_story(repo: Repository, run_id: str, copy_id: str) -> None:
    """
    Copy a story as `copy_id`, as it is (`repo.copy_run`).

    The copy's own title is 'Original title (copy)', so renaming it drops the mark.
    """
    repo.copy_run(run_id, copy_id)
    run = repo.get_run(copy_id)
    if run is not None and (title := marked_title(run.custom_title or run.title, COPY_MARK)):
        repo.set_custom_title(copy_id, title)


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
    number = repo.start_round(
        run_id,
        source.kind,
        source.model_id,
        reopened_from=round_number,
        reasoning=source.reasoning,
        max_tokens=source.max_tokens,
    )
    repo.add_round_edits(run_id, number, [(e.step_index, e.edit) for e in unapplied])
    repo.finish_round(run_id, number, status="ready")
    return number


def restore_before_round(repo: Repository, run_id: str, round_number: int) -> int:
    """
    Put every written step back to its text from just before a round was applied.

    Later changes are undone too: it's the story (and its plan) as it was then, though steps
    finished since (chapters accepted after it) are kept. Saved as new versions, so nothing
    is lost. Returns how many steps changed. Changes nothing if any step's text from then is
    lost (see `text_as_of`).
    """
    source = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if (
        source is None
        or source.applied_at is None
        or not any(e.status == "applied" for e in source.edits)
    ):
        raise ValueError(f"Round {round_number} wasn't applied")
    applied_at = source.applied_at
    # every step a round can edit, including any chapter an edit cut to nothing
    steps = [
        r
        for r in repo.get_steps(run_id)
        if _editable(r) and r.finished_at is not None and r.finished_at <= applied_at
    ]
    then = {r.step.index: text_as_of(r, applied_at, before=True) for r in steps}
    if lost := [r.step.label for r in steps if then[r.step.index] is None]:
        raise ValueError(
            f"Can't restore: the text of {', '.join(lost)} from before round {round_number} "
            "wasn't kept (it was revised before version history kept original text)"
        )
    updates = [
        (r.step.index, text)
        for r in steps
        if (text := then[r.step.index]) is not None and text != r.output
    ]
    repo.restore_steps(run_id, round_number, updates)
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


def _settings(workspace: Workspace, run: RunRecord, current: RevisionRound) -> StepSettings:
    """A chat round's settings: its own reasoning and max_tokens, else the defaults."""
    return StepSettings(
        temperature=run.settings.temperature,
        min_p=run.settings.min_p,
        max_tokens=(
            revise_max_tokens(run) if current.max_tokens is None else current.max_tokens or None
        ),
        min_response_chars=0,
        extras=dict(workspace.config.models.get(current.model_id, {})),
        reasoning=current.reasoning,
    )


def revise_max_tokens(run: RunRecord) -> int | None:
    """The Revise chat's default max_tokens: the run's, at least REVISE_MAX_TOKENS."""
    max_tokens = run.settings.max_tokens
    return None if max_tokens is None else max(max_tokens, REVISE_MAX_TOKENS)


def editor_pass_max_tokens(workspace: Workspace, run: RunRecord) -> int | None:
    """An editor pass's default max_tokens: the run's editor's, else config.yaml's."""
    if run.editor is not None:
        return run.editor.settings.max_tokens
    return workspace.config.editor.max_tokens


def _editor_max_tokens(workspace: Workspace, run: RunRecord, current: RevisionRound) -> int | None:
    if current.max_tokens is None:
        return editor_pass_max_tokens(workspace, run)
    return current.max_tokens or None
