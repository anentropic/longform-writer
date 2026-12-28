"""
Revising a story: the Revise chat and editor passes.

Both propose edits in rounds. Nothing changes until the user decides which to apply; the
applied ones become new versions of the steps they edit. A story can be revised once it's
finished, or while it's paused (for review, or stopped): then edits to its plan shape the
chapters to come. A round may edit the step in review too: its edits apply to its latest
version, which Accept then promotes. Accept's own editor pass is such a round, with the step
`accepting` (see `accept_if_decided`).
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from pydantic import Field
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
from pydantic_ai.exceptions import ContentFilterError, ModelHTTPError, UnexpectedModelBehavior

from longform_writer.chapters import (
    TITLE_DECORATION,
    normalize_title,
    record_label,
    word_number_value,
)
from longform_writer.domain import RequestSettings, StepEdit, StepSettings, Usage
from longform_writer.editor import (
    Edit,
    apply_edits,
    check_edits,
    editor_message,
    run_editor,
    step_edits,
)
from longform_writer.editor import redo_request as editor_redo_request
from longform_writer.export import COPY_MARK, marked_title, parts_label
from longform_writer.llm import make_model_settings, providers_of, session_id
from longform_writer.pipeline import (
    LORE_KINDS,
    Sleep,
    call_with_http_retries,
    chapter_editor,
    describe_model_failure,
    editor_in_style,
    http_refusal_reason,
    is_refusal_error,
    last_native_reason,
    promote,
    refusal_problem,
    render_run_prompt,
    requested_editor,
    usage_of,
)
from longform_writer.prompts import REVISE_STORY_PROMPT
from longform_writer.telemetry import RequestTag, tagged
from longform_writer.typed import CheckedModel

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
        RunStatus,
        StepRecord,
        StepVersion,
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


class TitleEdit(CheckedModel):
    part: str = Field(description="The heading of the chapter this retitles, e.g. `Chapter 3`")
    title: str = Field(
        description="The chapter's new title alone: no chapter number, quotes or Markdown"
    )
    reason: str = Field(description="Briefly, why this title suits the chapter better")


class ReviseReply(CheckedModel):
    message: str = Field(description="What you say to the author")
    edits: list[PartEdit] = Field(
        description="Edits you propose; empty when you're only discussing the story"
    )
    titles: list[TitleEdit] = Field(
        default_factory=list[TitleEdit],
        description="New chapter titles you propose, at most one per chapter; usually empty",
    )


@dataclass(frozen=True)
class ReviseParts:
    """What a chat reply may edit, which the validator checks its edits against."""

    # the current text of each part, by its heading (the step's label)
    texts: Mapping[str, str]
    # the chapters among them, by heading: their current title (None: untitled)
    titles: Mapping[str, str | None]


revise_agent = Agent(
    output_type=ReviseReply, deps_type=ReviseParts, name="longform-reviser", retries=2
)


@revise_agent.output_validator
def _check_reply(ctx: RunContext[ReviseParts], reply: ReviseReply) -> ReviseReply:
    problems = reply_problems(ctx.deps.texts, reply.edits) + title_problems(
        ctx.deps.titles, reply.titles
    )
    if problems:
        raise ModelRetry(
            "Some edits can't be applied. Each edit must name a part you may edit, and its "
            "`find` must be copied exactly from that part, occur in it only once, and not "
            "overlap another edit's. Each title must name a chapter you may edit, once, and "
            "be a new title. Fix these and send your full reply again:\n"
            + "\n".join(f"- {p}" for p in problems)
        )
    return reply


_CHAPTER_REF = re.compile(r"^chapter\s+([a-z0-9][a-z0-9 -]*?)(?:\s+[-–—:]\s+.*)?$")


def _part_key(text: str) -> str:
    return " ".join(text.strip(TITLE_DECORATION).split()).casefold()


def _chapter_ref(text: str) -> int | None:
    """The chapter number a loose reference names (e.g. `3`, `Chapter Three`, `3 - Title`)."""
    flat = _part_key(text)
    number: str | None = None
    if m := _CHAPTER_REF.match(flat):
        number = m.group(1).strip()
    elif flat.isdigit():
        number = flat
    elif flat.split(" - ", 1)[0].strip().isdigit():
        number = flat.split(" - ", 1)[0].strip()
    elif " " not in flat and not flat.startswith("chapter"):
        number = flat  # a bare word number, e.g. `three`
    if number is None:
        return None
    if number.isdigit():
        return int(number)
    return word_number_value(number)


def part_chapter(part: str) -> int | None:
    """The chapter number a displayed part label names, if it's a chapter's."""
    return _chapter_ref(part)


def resolve_part(parts: Collection[str], name: str) -> str | None:
    """
    The part (a step's label) an edit's `part` names, if one of `parts`.

    Case, spacing and markdown decoration don't matter; a chapter's number also matches
    its titled label, in digits or words (e.g. `3`, `Chapter 3`, `Chapter Three`).
    """
    wanted = _part_key(name)
    found = next((part for part in parts if _part_key(part) == wanted), None)
    if found is not None:
        return found
    number = _chapter_ref(name)
    if number is None:
        return None
    return next((part for part in parts if part_chapter(part) == number), None)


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


def title_problems(chapters: Mapping[str, str | None], titles: Sequence[TitleEdit]) -> list[str]:
    """
    Why each of a reply's new titles can't be proposed, numbered by its place in the reply.

    `chapters` are the chapters it may retitle, by heading, with their current titles.
    """
    problems: list[str] = []
    retitled: set[str] = set()
    for index, proposed in enumerate(titles, 1):
        part = resolve_part(chapters, proposed.part)
        title = normalize_title(proposed.title)
        if part is None:
            allowed = ", ".join(chapters) or "none"
            why = f"retitles {proposed.part!r}, not a chapter you may edit (you may: {allowed})"
        elif title is None:
            why = "is empty"
        elif _numbered(title, part_chapter(part)):
            why = f"starts with its chapter number ({title!r}): give the title alone"
        elif title == chapters[part]:
            why = f"is already the title of {part}"
        elif part in retitled:
            why = f"retitles {part} again: propose one title per chapter"
        else:
            retitled.add(part)
            continue
        problems.append(f"title {index} {why}")
    return problems


# a number, then a separator and a space, starting a title: e.g. `Chapter Three - ` or `3: `
_NUMBERED_TITLE = re.compile(r"^((?:chapter\s+)?[\w-]+)\s*[-–—:.]\s+\S", re.I)


def _numbered(title: str, number: int | None) -> bool:
    """
    Whether a title starts with its chapter's `number`, e.g. `Chapter Three - Storm`.

    Only its own number: `1984: Again` or `9:15 to Yuma` is a title.
    """
    match = _NUMBERED_TITLE.match(title)
    return number is not None and match is not None and _chapter_ref(match[1]) == number


def title_edit(current: str | None, proposed: TitleEdit) -> StepEdit:
    """A proposed title as an edit of the chapter's `current` title (None: untitled)."""
    return StepEdit(
        find=current or "",
        replace=normalize_title(proposed.title) or "",
        reason=proposed.reason,
        title=True,
    )


def check_step_edits(
    text: str, title: str | None, edits: Sequence[StepEdit], *, where: str = "the chapter"
) -> dict[int, str]:
    """
    Edits that can't be applied to a step, by index, as `check_edits`, title edits included.

    A title edit must replace the chapter's title as it is now (`title`), and only one may.
    """
    prose = [(i, e) for i, e in enumerate(edits) if not e.title]
    found = check_edits(text, [e for _, e in prose], where=where)
    problems = {prose[j][0]: problem for j, problem in found.items()}
    retitled = False
    for index, edit in enumerate(edits):
        if not edit.title:
            continue
        if edit.find != (title or ""):
            problems[index] = f"(title {edit.find or '(none)'!r}): the title has changed since"
        elif retitled:
            problems[index] = "(title): another edit retitles it"
        else:
            retitled = True
    return problems


def apply_step_edits(
    text: str, title: str | None, edits: Sequence[StepEdit]
) -> tuple[str, str | None]:
    """A step's text and title with edits `check_step_edits` accepted applied."""
    for edit in edits:
        if edit.title:
            title = normalize_title(edit.replace)
    return apply_edits(text, [e for e in edits if not e.title]), title


def edit_summary(label: str, edit: StepEdit) -> str:
    """An edit in a line, e.g. `Chapter 3: tighter` or `Chapter 3: new title “X”: why`."""
    if edit.title:
        return f"{label}: new title “{edit.replace}”: {edit.reason}"
    return f"{label}: {edit.reason}"


def chapters_of(steps: Sequence[StepRecord]) -> dict[int, StepRecord]:
    """The written chapters by number (not one in review: that's a draft, until accepted)."""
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
    return [(record_label(r), r.step.index) for r in steps if _editable(r)]


def _editable(record: StepRecord) -> bool:
    """
    Whether a round can edit the step: it's written (if only to nothing, by an edit).

    The step in review counts, by its latest version, unless one's on its way (a revision on
    feedback, or Regenerate). Not Finalise, whose text is parsed into the run's title and
    summary: Regenerate it, or edit it by hand.
    """
    if record.step.kind == "title":
        return False
    if record.status == "review":
        return record.pending is None and not record.rewrite and record.latest_text is not None
    return record.status == "done" and record.output is not None


def default_targets(
    run: RunRecord, steps: Sequence[StepRecord], plan_steps: Collection[str]
) -> list[int]:
    """
    What a request works on unless told otherwise: the step in review, else a story's chapters.

    An unfinished one (paused, or stopped) gets its plan (`plan_steps`, the editor's context
    steps) instead, to change where the chapters still to come go.
    """
    # the step in review whatever it is (Finalise too, to rewrite or regenerate)
    if reviewing := [r.step.index for r in steps if r.status == "review"]:
        return reviewing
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


def targets_note(current: RevisionRound, steps: Sequence[StepRecord]) -> str:
    """
    E.g. '(You may edit: Final plan.)', starting a chat round's user turn; '' for older rounds.

    From the round's stored targets, so a replayed turn reads as it was sent.
    """
    if current.targets is None:
        return ""
    by_index = {r.step.index: r for r in steps}
    named = [by_index[i] for i in sorted(current.targets) if i in by_index]
    return f"(You may edit: {parts_label(named) or 'nothing'}.)\n\n"


def story_context(
    steps: Sequence[StepRecord], context_steps: Collection[str], targets: Collection[int] = ()
) -> str:
    """
    The planning steps the reviser sees (with any it may edit), then every chapter's text.

    In a story still being written, a line says which chapters are still to come. The step
    in review is a draft, shown (by its latest version) only if the round may edit it.
    """

    def shown(r: StepRecord) -> bool:
        return r.status == "done" or (r.status == "review" and r.step.index in targets)

    plan = [
        f"## {record_label(r)}\n\n{r.latest_text}"
        for r in steps
        if r.step.kind != "chapter"
        and shown(r)
        and r.latest_text
        and (r.step.name in context_steps or r.step.index in targets)
    ]
    chapters = [
        f"## {record_label(r)}\n\n{r.latest_text}"
        for r in steps
        if r.step.kind == "chapter" and shown(r) and r.latest_text
    ]
    notes: list[str] = []
    if to_come := [r.step for r in steps if r.step.kind == "chapter" and not shown(r)]:
        notes.append(
            f"(Not written yet: {parts_label(to_come)}. They'll be written from the plan.)"
        )
    if drafts := [r.step for r in steps if r.status == "review" and r.step.index in targets]:
        notes.append(f"({parts_label(drafts)}: a draft the author is reviewing, not accepted yet.)")
    parts = [*(["# The plan", *plan] if plan else []), "# The story", *notes, *chapters]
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
    labels = {r.step.index: record_label(r) for r in steps}
    origins = _reopened_origins(rounds)
    history: list[ModelMessage] = []
    last: dict[int, RevisionEdit] = {}  # the last reply's edits, by number, as decided
    last_round: int | None = None
    reconsidered: list[RevisionEdit] = []
    for done in rounds:
        if done.kind != "chat" or done.status != "done":
            continue
        if done.reply:
            # chapters headed with their titles as they were then, as the turn was sent
            then = [record_as_of(r, done.created_at) for r in steps]
            labels_then = {r.step.index: record_label(r) for r in then}
            proposed = "".join(
                f"\n{e.number}. {edit_summary(labels_then.get(e.step_index, '?'), e.edit)}"
                for e in done.edits
            )
            reply = done.reply + (f"\n\nProposed edits:{proposed}" if proposed else "")
            note = decision_note(list(last.values()), reconsidered, labels)
            request = note + targets_note(done, then) + (done.request or "")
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


def record_as_of(record: StepRecord, when: datetime) -> StepRecord:
    """
    A chapter's record as of `when`, for its label then: its versions so far, and its title.

    Its status and output stay current. Other steps are returned as they are.
    """
    if record.step.kind != "chapter":
        return record
    return replace(
        record,
        chapter_title=title_as_of(record, when),
        versions=[v for v in record.versions if v.created_at <= when],
    )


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
        f"{edit_summary((labels or {}).get(e.step_index, '?'), e.edit)} ({groups[e.status]})"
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
        self.providers += providers_of(messages)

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
        editable = {record_label(r): r for r in round_targets(current, steps)}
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
        tag = RequestTag(run_id, "revise", round_number=round_number, purpose="revise chat")
        with capture_run_messages() as messages, tagged(tag):
            try:
                result = await call_with_http_retries(
                    lambda: revise_agent.run(
                        note + targets_note(current, steps) + (current.request or ""),
                        model=model,
                        message_history=history,
                        instructions=instructions,
                        deps=ReviseParts(
                            texts={label: r.latest_text or "" for label, r in editable.items()},
                            titles={
                                label: r.display_title
                                for label, r in editable.items()
                                if r.step.kind == "chapter"
                            },
                        ),
                        model_settings=settings,
                    ),
                    run.settings,
                    sleep,
                )
            except ContentFilterError as e:
                reason = last_native_reason(messages)
                raise RevisionError(_refused(current.model_id, reason)) from e
            except ModelHTTPError as e:
                if not is_refusal_error(e):
                    raise
                raise RevisionError(_refused(current.model_id, http_refusal_reason(e))) from e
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
        for t in reply.titles:
            part = resolve_part(editable, t.part)
            assert part is not None  # the validator saw to it
            record = editable[part]
            edits.append((record.step.index, title_edit(record.display_title, t)))
        repo.add_round_edits(run_id, round_number, edits)
        status: RoundStatus = "ready" if edits else "done"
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
    """
    Run the editor over the round's chapters, proposing its edits rather than applying them.

    Each chapter's editor (`chapter_editor`) is on the round's model and settings, with its
    note (`request`). A redo round asks each for its own edits sent back (`redo_of`). A
    chapter in review it proposes nothing for gets an editor version all the same, so Accept
    doesn't run the editor over it again.
    """

    async def work(run: RunRecord, current: RevisionRound, spent: _Spent) -> RoundStatus:
        steps = repo.get_steps(run_id)
        request = round_request(current)
        models = workspace.config.models
        redo = _redo_edits(repo, run_id, current)
        errors: list[str] = []
        retryable_errors: list[bool] = []
        proposed = 0

        async def edit(record: StepRecord, chapter: str) -> None:
            editor = editor_in_style(
                workspace,
                run,
                requested_editor(chapter_editor(workspace, run, record), request, models),
                current.editor_style,
            )
            again = redo.get(record.step.index) if redo is not None else None
            message = await asyncio.to_thread(
                editor_message,
                steps,
                record,
                chapter,
                editor,
                redo=editor_redo_request(again) if again else None,
                note=None if redo is not None else current.request,
                glossary=run.lore.glossary if run.lore else (),
                writer_model=record.text_model,
            )
            settings = make_model_settings(
                editor.settings, session_id=session_id(run_id, "editor", editor.model_id)
            )
            logger.info(
                "Run %s round %d: editor pass, %s on %s",
                run_id,
                round_number,
                record_label(record),
                editor.model_id,
            )
            tag = RequestTag(
                run_id,
                "editor",
                record.step.index,
                round_number=round_number,
                purpose="editor pass",
            )
            with capture_run_messages() as messages, tagged(tag):
                try:
                    result = await call_with_http_retries(
                        lambda: run_editor(
                            editor,
                            message,
                            chapter,
                            writer_model=record.text_model,
                            model=model_factory(editor.model_id),
                            model_settings=settings,
                        ),
                        run.settings,
                        sleep,
                    )
                finally:
                    spent.add(messages)
            edits = step_edits(result.output)
            repo.add_round_edits(run_id, round_number, [(record.step.index, e) for e in edits])
            if not edits and record.status == "review":
                repo.add_version(
                    run_id,
                    record.step.index,
                    source="editor",
                    model_id=editor.model_id,
                    output=chapter,
                    chapter_title=record.display_title,
                )
            nonlocal proposed
            proposed += len(edits)

        for record in editor_chapters(current, steps):
            if redo is not None and record.step.index not in redo:
                continue
            try:
                await edit(record, record.latest_text or "")
            except Exception as e:  # one chapter failing shouldn't lose the others' edits
                if isinstance(e, ContentFilterError) or (
                    isinstance(e, ModelHTTPError) and is_refusal_error(e)
                ):
                    retryable_errors.append(False)
                    reason = http_refusal_reason(e) if isinstance(e, ModelHTTPError) else None
                    logger.warning("Editor pass on %s refused", record_label(record))
                    errors.append(
                        f"{record_label(record)}: {refusal_problem(current.model_id, reason)}"
                    )
                else:
                    retryable_errors.append(isinstance(e, ModelHTTPError))
                    logger.warning("Editor pass on %s failed: %s", record_label(record), e)
                    errors.append(f"{record_label(record)}: {type(e).__name__}: {e}")
        status: RoundStatus = "ready" if proposed else ("failed" if errors else "done")
        error = "; ".join(errors) or None
        retryable = bool(retryable_errors) and all(retryable_errors)
        repo.finish_round(
            run_id,
            round_number,
            status=status,
            usage=spent.usage,
            error=error,
            provider=spent.provider,
            keep_accepting=retryable,
            retryable=retryable,
        )
        return status

    await _round_job(repo, run_id, round_number, work)


def editor_chapters(current: RevisionRound, steps: Sequence[StepRecord]) -> list[StepRecord]:
    """The chapters an editor pass goes over: its targets (every one written, if it has none)."""
    return [
        r
        for r in steps
        if r.step.kind == "chapter"
        and _editable(r)
        and (r.status == "done" if current.targets is None else r.step.index in current.targets)
    ]


def _redo_edits(
    repo: Repository, run_id: str, current: RevisionRound
) -> dict[int, list[tuple[str, StepEdit, str | None]]] | None:
    """A redo round's edits to ask for again, by step, for `editor_redo_request`; else None."""
    if current.redo_of is None:
        return None
    source = next((r for r in repo.get_rounds(run_id) if r.round == current.redo_of), None)
    labels = {r.step.index: record_label(r) for r in repo.get_steps(run_id)}
    redo: dict[int, list[tuple[str, StepEdit, str | None]]] = {}
    for e in source.edits if source else []:
        if e.status == "redo":
            redo.setdefault(e.step_index, []).append(
                (labels.get(e.step_index, "?"), e.edit, e.comment)
            )
    return redo


def round_request(current: RevisionRound) -> RequestSettings:
    """The model and settings a round was asked with."""
    return RequestSettings(
        model_id=current.model_id,
        reasoning=current.reasoning,
        max_tokens=current.max_tokens,
        temperature=current.temperature,
        min_p=current.min_p,
    )


def _refused(model_id: str, reason: str | None) -> str:
    """A refused chat round's error: what refused it, and what to try instead."""
    return f"{refusal_problem(model_id, reason)}: ask in other words, or on another model"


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
        retryable = isinstance(e, ModelHTTPError) and not is_refusal_error(e)
        repo.finish_round(
            run_id,
            round_number,
            status="failed",
            usage=spent.usage,
            error=str(e) if isinstance(e, RevisionError) else f"{type(e).__name__}: {e}",
            provider=spent.provider,
            keep_accepting=retryable,
            retryable=retryable,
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

    Ticked edits are checked against each step's current text first (the step in review's
    latest version): one that no longer matches it exactly once, or overlaps another ticked
    edit, is marked stale instead. Edits in `redo` (by number, with the author's comment,
    maybe empty) are marked to be proposed again: `start_redo` then asks for them.
    """
    current = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if current is None or current.status != "ready":
        raise ValueError(f"Round {round_number} has no edits waiting for a decision")
    redo = redo or {}
    _check_exclusive(ticked, redo)
    steps = repo.get_steps(run_id)
    outputs = {r.step.index: r.latest_text or "" for r in steps}
    titles = {r.step.index: r.display_title for r in steps}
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
    retitled: dict[int, str | None] = {}
    for step_index, proposals in by_step.items():
        text = outputs.get(step_index, "")
        problems = check_step_edits(text, titles.get(step_index), [p.edit for p in proposals])
        good = [p.edit for i, p in enumerate(proposals) if i not in problems]
        for i, proposal in enumerate(proposals):
            statuses[proposal.number] = "stale" if i in problems else "applied"
        if good:
            text, title = apply_step_edits(text, titles.get(step_index), good)
            updates.append((step_index, text, good))
            if any(e.title for e in good):
                retitled[step_index] = title
    if current.kind == "editor":  # so Accept doesn't run the editor over it again
        changed = {index for index, _, _ in updates}
        updates += [
            (r.step.index, outputs[r.step.index], [])
            for r in editor_chapters(current, steps)
            if r.status == "review" and r.step.index not in changed
        ]
    statuses = dict(sorted(statuses.items()))
    repo.apply_round(
        run_id,
        round_number,
        source="revision" if current.kind == "chat" else "editor",
        model_id=current.model_id,
        statuses=statuses,
        updates=updates,
        comments={n: c.strip() for n, c in redo.items() if c.strip()},
        titles=retitled,
    )
    return statuses


def _check_exclusive(ticked: Collection[int], redo: Mapping[int, str]) -> None:
    if both := sorted(set(ticked) & set(redo)):
        raise ValueError(f"Edits can't be both applied and redone: {', '.join(map(str, both))}")


def start_redo(repo: Repository, run_id: str, round_number: int) -> int | None:
    """
    Open a round asking again for a decided round's edits sent back to redo.

    Returns its number, or None if none were sent back. They're asked of whoever proposed
    them, with the round's model and settings: an editor pass's of the editor (each chapter's,
    for its own edits); a chat round's of the chat, which may edit the parts the round could
    (with no stored targets, every chapter) and those its redone edits change.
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
    labels = {r.step.index: record_label(r) for r in steps}
    return repo.start_round(
        run_id,
        source.kind,
        source.model_id,
        request=redo_request(redo, labels),
        targets=targets,
        reasoning=source.reasoning,
        max_tokens=source.max_tokens,
        temperature=source.temperature,
        min_p=source.min_p,
        redo_of=round_number,
        editor_style=source.editor_style,
        keep_accepting=True,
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
    outputs = {r.step.index: r.latest_text or "" for r in steps}
    titles = {r.step.index: r.display_title for r in steps}
    by_step: dict[int, list[RevisionEdit]] = {}
    for proposed in current.edits:
        by_step.setdefault(proposed.step_index, []).append(proposed)
    fit: dict[int, str | None] = {}
    for step_index, proposals in by_step.items():
        problems = check_step_edits(
            outputs.get(step_index, ""), titles.get(step_index), [p.edit for p in proposals]
        )
        fit.update({p.number: problems.get(i) for i, p in enumerate(proposals)})
    return dict(sorted(fit.items()))


def text_as_of(record: StepRecord, when: datetime, *, before: bool = False) -> str | None:
    """
    A step's text at `when` (just before it, with `before`): its latest version by then.

    A step with no versions predates them and hasn't changed since: its current output. One
    whose versions all came later gives None: it was revised before the text it replaced
    was kept (schema 6), so its text from then is lost.
    """
    if (version := _version_as_of(record, when, before=before)) is not None:
        return version.output
    return None if any(v.output is not None for v in record.versions) else record.output or ""


def _version_as_of(record: StepRecord, when: datetime, *, before: bool) -> StepVersion | None:
    """A step's latest version with text by `when` (just before it, with `before`), if any."""
    kept = [v for v in record.versions if v.output is not None]
    earlier = [v for v in kept if v.created_at < when or (not before and v.created_at == when)]
    return earlier[-1] if earlier else None


def title_as_of(record: StepRecord, when: datetime, *, before: bool = False) -> str | None:
    """A chapter's title at `when`, from the version `text_as_of` reads (else its own)."""
    version = _version_as_of(record, when, before=before)
    return version.chapter_title if version is not None else record.chapter_title


def retry_round(repo: Repository, run_id: str, round_number: int) -> int:
    """
    Open a new round repeating a failed round's request, on its model and settings.

    Returns the new round's number. The failed round stays in the history.
    """
    source = next((r for r in repo.get_rounds(run_id) if r.round == round_number), None)
    if source is None:
        raise KeyError(f"{run_id} round {round_number}")
    if source.status != "failed":
        raise ValueError(f"Round {round_number} hasn't failed")
    return repo.start_round(
        run_id,
        source.kind,
        source.model_id,
        request=source.request,
        targets=source.targets,
        reasoning=source.reasoning,
        max_tokens=source.max_tokens,
        temperature=source.temperature,
        min_p=source.min_p,
        redo_of=source.redo_of,
        editor_style=source.editor_style,
        keep_accepting=True,
    )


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
        targets=source.targets,
        reasoning=source.reasoning,
        max_tokens=source.max_tokens,
        temperature=source.temperature,
        min_p=source.min_p,
        editor_style=source.editor_style,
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
    rounds = repo.get_rounds(run_id)
    source = next((r for r in rounds if r.round == round_number), None)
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
    if lost := [record_label(r) for r in steps if then[r.step.index] is None]:
        raise ValueError(
            f"Can't restore: the text of {', '.join(lost)} from before round {round_number} "
            "wasn't kept (it was revised before version history kept original text)"
        )
    # titles go back only where this round or a later one retitled the chapter: one set
    # without a version since (backfill) isn't on the versions to go back to. The first such
    # retitle's `find` is the title it replaced ('' untitled), whatever set that title
    titles: dict[int, str | None] = {}
    for later in sorted(
        (r for r in rounds if r.applied_at is not None and r.applied_at >= applied_at),
        key=lambda r: (r.applied_at, r.round),
    ):
        for e in later.edits:
            if e.edit.title and e.status == "applied" and e.step_index not in titles:
                titles[e.step_index] = e.edit.find or None
    updates = [
        (r.step.index, text)
        for r in steps
        if (text := then[r.step.index]) is not None
        and (text != r.output or titles.get(r.step.index, r.chapter_title) != r.chapter_title)
    ]
    repo.restore_steps(run_id, round_number, updates, titles)
    return len(updates)


def finalise_is_stale(steps: Sequence[StepRecord]) -> bool:
    """Whether a chapter has changed since the run's title step was last done."""
    return any(r.step.kind == "title" for r in stale_after_chapters(steps))


def stale_after_chapters(steps: Sequence[StepRecord]) -> list[StepRecord]:
    """The done steps written from the chapters (Finalise, the lore) changed since."""
    return [
        record
        for record in steps
        if record.step.kind in ("title", *LORE_KINDS)
        and record.status == "done"
        and record.finished_at is not None
        and any(
            v.created_at > record.finished_at
            for r in steps
            if r.step.kind == "chapter"
            for v in r.text_changes
        )
    ]


def _run_prompt(workspace: Workspace, run: RunRecord, prompt_name: str) -> str:
    return render_run_prompt(
        workspace,
        prompt_name,
        genre_name=run.genre_context_name,
        story_prompt=run.story_prompt,
        settings=run.settings,
        genre_guidance=run.genre_guidance,
        background=run.background,
    )


def _settings(workspace: Workspace, run: RunRecord, current: RevisionRound) -> StepSettings:
    """A chat round's settings: its own, else the defaults (the story's, and the model's)."""
    return StepSettings(
        temperature=(
            run.settings.temperature if current.temperature is None else current.temperature
        ),
        min_p=run.settings.min_p if current.min_p is None else current.min_p,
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


def accept_if_decided(repo: Repository, run_id: str) -> bool:
    """
    Accept the step in review if it's `accepting` and the editor's rounds on it are decided.

    Returns whether it was (the run then carries on). Called once a round is decided, and
    when one finishes (with nothing to decide, it's decided).
    """
    rounds = repo.get_rounds(run_id)
    if any(r.status in ("working", "ready") for r in rounds):
        return False
    if rounds and rounds[-1].status == "failed":
        return False
    record = next((r for r in repo.get_steps(run_id) if r.status == "review"), None)
    if record is None or not record.accepting or record.pending is not None:
        return False
    promote(repo, run_id, record)
    return True
