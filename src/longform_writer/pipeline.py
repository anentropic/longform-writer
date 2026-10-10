"""Multi-step story generation: plan the steps, replay history, call the model, persist results."""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic_ai import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior

from longform_writer.domain import (
    EditorSettings,
    Finalise,
    PlannedStep,
    ProposedEdit,
    StepEdit,
    StepKind,
    StepRecord,
    StepSettings,
    Usage,
)
from longform_writer.editor import (
    apply_edits,
    check_edits,
    editor_agent,
    editor_message,
    redo_request,
    step_edits,
)
from longform_writer.llm import make_model_settings, providers_of, session_id, writer_agent
from longform_writer.prompts import (
    EDITOR_PROMPT,
    REVISE_PROMPT,
    background_block,
    guidance_block,
    previous_story_block,
    previous_story_note,
    render_prompt,
)

if TYPE_CHECKING:
    from pydantic_ai import AgentRunResult

    from longform_writer.config import (
        GenerationSettings,
        PipelineStep,
        ReasoningEffort,
        Workspace,
    )
    from longform_writer.db import Repository
    from longform_writer.domain import PreviousStory, RunRecord, StepVersion
    from longform_writer.llm import ModelFactory

logger = logging.getLogger(__name__)

type Sleep = Callable[[float], Awaitable[None]]

# HTTP statuses where retrying the same request can't help
_FATAL_HTTP_STATUSES = frozenset({400, 401, 402, 403, 404})

_THINKING_BLOCKS = re.compile(
    r"<(think|thinking|reasoning)>.*?</\1>|\[(thinking)\].*?\[/thinking\]"
    r"|\{(thinking)\}.*?\{/thinking\}",
    re.IGNORECASE | re.DOTALL,
)
_UNOPENED_THINK = re.compile(r"^.*?</think>", re.IGNORECASE | re.DOTALL)


class StepFailedError(RuntimeError):
    pass


# Replayed after a step revised on feedback (interactive runs), in place of its drafts
FEEDBACK_NOTE = (
    "While revising your reply above, which is the final version, I gave you this feedback. "
    "Keep it in mind for the rest of the story:"
)
FEEDBACK_ACK = "Understood. I'll keep that feedback in mind."


TEASER_MAX_CHARS = 280  # tweet length
# how much of a too-short reply its failure note quotes: enough to tell a refusal or a
# question back from a reply that just stopped early
_SHORT_REPLY_QUOTE = 160
# a chapter's max_tokens allows this many per word asked for, if that's more than the
# configured max_tokens (if any): real chapters use 1.3-2, reasoning included
TOKENS_PER_WORD = 5

# section key -> its label in the reply
_FINALISE_LABELS = {
    "title": "Title",
    "teaser": "Teaser",
    "synopsis": "Synopsis",
    "author_notes": "Author's notes",
}
# section labels at the start of a line, tolerating markdown decoration like **Title:** or
# ## Title:; only spaces are eaten after the colon, so a section's first line stays intact
_FINALISE_LABEL = re.compile(
    r"^[\s#*_>-]*(title|teaser|synopsis|author(?:['’]?s)?[ \t]+notes)[\s*_]*:[ \t*_]*",
    re.IGNORECASE | re.MULTILINE,
)


def parse_finalise(text: str) -> Finalise | str:
    """
    Extract the sections of a title step's reply, or return why that failed.

    Each section runs from its label to the next one, in any order; only the first label of
    each kind counts, so a repeated one is just part of the section before it.
    """
    starts: dict[str, re.Match[str]] = {}
    for match in _FINALISE_LABEL.finditer(text):
        label = match.group(1).lower()
        starts.setdefault("author_notes" if label.startswith("author") else label, match)
    missing = [f"`{label}:`" for key, label in _FINALISE_LABELS.items() if key not in starts]
    if missing:
        return f"reply is missing {', '.join(missing)}"
    ordered = sorted(starts.items(), key=lambda item: item[1].start())
    ends = [match.start() for _, match in ordered[1:]] + [len(text)]
    raw = {key: text[match.end() : end] for (key, match), end in zip(ordered, ends, strict=True)}
    sections = {
        "title": _strip_decoration(" ".join(raw["title"].split())),
        "teaser": _strip_decoration(" ".join(raw["teaser"].split())),
        "synopsis": raw["synopsis"].strip(),
        "author_notes": raw["author_notes"].strip(),
    }
    empty = [f"`{label}:`" for key, label in _FINALISE_LABELS.items() if not sections[key]]
    if empty:
        return f"reply has nothing after {', '.join(empty)}"
    if len(sections["teaser"]) > TEASER_MAX_CHARS:
        return f"teaser too long ({len(sections['teaser'])} chars, max {TEASER_MAX_CHARS})"
    return Finalise(**sections)


def format_finalise(finalise: Finalise) -> str:
    """A title step's reply with these sections, as `prompts/title.md` asks for it."""
    return (
        f"Title: {finalise.title}\nTeaser: {finalise.teaser}\n"
        f"Synopsis:\n{finalise.synopsis}\n\nAuthor's notes:\n{finalise.author_notes}"
    )


def _strip_decoration(value: str) -> str:
    return value.strip().strip("*_").strip().strip("\"'“”‘’").strip()


def plan_steps(
    workspace: Workspace,
    *,
    genre_name: str,
    story_prompt: str,
    planner_model: str,
    writer_model: str,
    settings: GenerationSettings,
    model_overrides: Mapping[str, str] | None = None,
    genre_guidance: Mapping[str, str] | None = None,
    background: str = "",
    previous_story: PreviousStory | None = None,
) -> list[PlannedStep]:
    """
    Expand the configured pipeline into concrete steps with rendered prompts and models.

    Model priority per step: run override (keyed by step name) > step config > the run's
    default: `writer_model` for chapters, `planner_model` for every other step.
    Genre guidance (prompt name -> text) defaults to the genre's `steps` in genres.yaml.
    """
    config = workspace.config
    guidance = workspace.genres[genre_name].steps if genre_guidance is None else genre_guidance
    overrides = model_overrides or {}
    common = _common_values(genre_name, story_prompt, settings, background, previous_story)

    planned: list[PlannedStep] = []

    def add(
        pipeline_step: PipelineStep,
        prompt_name: str,
        *,
        kind: StepKind,
        label: str,
        chapter_number: int | None = None,
    ) -> None:
        step_config = pipeline_step.config
        default = writer_model if kind == "chapter" else planner_model
        model_id = (overrides.get(pipeline_step.name) or step_config.model or default).strip()
        values = _step_values(common, genre_name, guidance, prompt_name, chapter_number)
        planned.append(
            PlannedStep(
                index=len(planned) + 1,
                name=pipeline_step.name,
                kind=kind,
                label=label,
                chapter_number=chapter_number,
                prompt_name=prompt_name,
                prompt=render_prompt(workspace.prompts[prompt_name], **values),
                model_id=model_id,
                settings=StepSettings(
                    temperature=_first(step_config.temperature, settings.temperature),
                    min_p=_first(step_config.min_p, settings.min_p),
                    max_tokens=_max_tokens(
                        _first(step_config.max_tokens, settings.max_tokens),
                        settings.words_per_chapter if kind == "chapter" else None,
                    ),
                    min_response_chars=_first(
                        step_config.min_response_chars, settings.min_response_chars
                    ),
                    extras=dict(config.models.get(model_id, {})),
                    reasoning=_first(
                        step_config.reasoning,
                        settings.writer_reasoning
                        if kind == "chapter"
                        else settings.planner_reasoning,
                    ),
                ),
            )
        )

    for pipeline_step in config.steps:
        if not pipeline_step.is_chapters:
            (prompt_name,) = pipeline_step.prompt_names
            kind: StepKind = "title" if pipeline_step.config.type == "title" else "prompt"
            add(pipeline_step, prompt_name, kind=kind, label=pipeline_step.label)
            continue
        first, middle, last = pipeline_step.prompt_names
        for number in range(1, settings.n_chapters + 1):
            if number == 1:
                prompt_name = first
            elif number == settings.n_chapters:
                prompt_name = last
            else:
                prompt_name = middle
            add(
                pipeline_step,
                prompt_name,
                kind="chapter",
                label=f"Chapter {number}",
                chapter_number=number,
            )
    return planned


def _max_tokens(max_tokens: int | None, words_per_chapter: int | None) -> int | None:
    """
    A step's max_tokens: at least the configured one, more if a chapter's length needs it.

    None (no limit) stays None.
    """
    if max_tokens is None or words_per_chapter is None:
        return max_tokens
    return max(max_tokens, words_per_chapter * TOKENS_PER_WORD)


def chapter_max_tokens(run: RunRecord, words_per_chapter: int) -> int | None:
    """A chapter's max_tokens for another word count, the run's max_tokens at least."""
    return _max_tokens(run.settings.max_tokens, words_per_chapter)


def token_limit(max_tokens: int | None) -> str:
    """The limit a reply ran into, for messages."""
    return "the model's output limit" if max_tokens is None else f"max_tokens ({max_tokens})"


def reasoning_hint(max_tokens: int | None, model_id: str) -> str:
    """What to change when reasoning used up a reply's tokens."""
    if max_tokens is None:
        return (
            "Reasoning tokens count towards the model's output limit: lower the reasoning "
            f"effort for {model_id} in config.yaml"
        )
    return (
        "Reasoning tokens count towards max_tokens: raise max_tokens, or lower the "
        f"reasoning effort for {model_id} in config.yaml"
    )


def _step_values(
    common: Mapping[str, object],
    genre_name: str,
    guidance: Mapping[str, str],
    prompt_name: str,
    chapter_number: int | None,
) -> dict[str, object]:
    """A step's placeholder values: the run's, its genre guidance, and its chapter number."""
    values: dict[str, object] = {
        **common,
        "genre_guidance": guidance_block(genre_name, guidance.get(prompt_name)),
    }
    if chapter_number is not None:
        values["chapter_number"] = chapter_number
    return values


def reword_prompt(
    workspace: Workspace, run: RunRecord, step: PlannedStep, words_per_chapter: int
) -> str:
    """
    A step's prompt asking for another number of words per chapter.

    Rendered again from its prompt file, which must still give exactly the step's prompt
    (with its current word count): else edits made to the file since would come with it.
    """
    template = workspace.prompts.get(step.prompt_name)

    def render(words: int) -> str:
        assert template is not None
        settings = run.settings.model_copy(update={"words_per_chapter": words})
        common = _common_values(
            run.genre_name, run.story_prompt, settings, run.background, run.previous_story
        )
        values = _step_values(
            common, run.genre_name, run.genre_guidance, step.prompt_name, step.chapter_number
        )
        return render_prompt(template, **values)

    current = step.settings.words_per_chapter or run.settings.words_per_chapter
    if template is None or render(current) != step.prompt:
        raise StepFailedError(
            f"prompts/{step.prompt_name}.md has changed since this story was planned, so "
            f"{step.label}'s word count can't be changed"
        )
    return render(words_per_chapter)


def plan_editor(
    workspace: Workspace,
    *,
    model_id: str,
    genre_name: str,
    story_prompt: str,
    settings: GenerationSettings,
    genre_guidance: Mapping[str, str] | None = None,
    background: str = "",
    reasoning: ReasoningEffort | None = None,
    max_tokens: int | None = None,
) -> EditorSettings:
    """
    The chapter editor's settings for a new run, with its instructions rendered.

    `reasoning` replaces the model's own reasoning effort (from config.yaml); `max_tokens`
    (None: no limit but the model's) is the editor's own, not the story's.
    """
    config = workspace.config
    model_id = model_id.strip()
    return EditorSettings(
        model_id=model_id,
        instructions=render_run_prompt(
            workspace,
            EDITOR_PROMPT,
            genre_name=genre_name,
            story_prompt=story_prompt,
            settings=settings,
            genre_guidance=genre_guidance,
            background=background,
        ),
        context_steps=list(config.editor.context_steps),
        recent_chapters=config.editor.recent_chapters,
        settings=StepSettings(
            temperature=settings.temperature,
            min_p=settings.min_p,
            max_tokens=max_tokens,
            min_response_chars=0,  # an empty list of edits is a fine reply
            extras=dict(config.models.get(model_id, {})),
            reasoning=reasoning,
        ),
    )


def render_run_prompt(
    workspace: Workspace,
    prompt_name: str,
    *,
    genre_name: str,
    story_prompt: str,
    settings: GenerationSettings,
    genre_guidance: Mapping[str, str] | None = None,
    background: str = "",
) -> str:
    """Render a prompt that isn't a pipeline step (e.g. instructions) with a run's values."""
    guidance = workspace.genres[genre_name].steps if genre_guidance is None else genre_guidance
    return render_prompt(
        workspace.prompts[prompt_name],
        **_common_values(genre_name, story_prompt, settings, background),
        genre_guidance=guidance_block(genre_name, guidance.get(prompt_name)),
    )


def revise_prompt(workspace: Workspace, feedback: str) -> str:
    """The user turn that asks for a revision, with the user's feedback in it."""
    return render_prompt(workspace.prompts[REVISE_PROMPT], feedback=feedback.strip())


def _common_values(
    genre_name: str,
    story_prompt: str,
    settings: GenerationSettings,
    background: str,
    previous_story: PreviousStory | None = None,
) -> dict[str, object]:
    # a sequel's previous story follows the background (see build_history for who sees it)
    context = [
        background_block(background),
        *([previous_story_block(previous_story)] if previous_story else []),
    ]
    return {
        "story_prompt": story_prompt.strip(),
        "background_context": "\n\n".join(part for part in context if part),
        "genre_name": genre_name,
        "n_chapters": settings.n_chapters,
        "words_per_chapter": settings.words_per_chapter,
    }


def plan_completion(
    workspace: Workspace, run: RunRecord, steps: Sequence[StepRecord]
) -> tuple[int, list[PlannedStep]]:
    """
    Steps that bring a run up to the current pipeline, and the step index they start at.

    Every step replays the ones before it, so only pipeline steps after the run's last one
    can be added. A final `title` step from before synopsis and author's notes existed is
    redone. Returns no steps if there's nothing to add.
    """
    pipeline = workspace.config.steps
    names = [step.name for step in pipeline]
    start = max((record.step.index for record in steps), default=0) + 1
    last = steps[-1] if steps else None
    if (
        last is not None
        and last.step.kind == "title"
        and last.status == "done"
        and not (run.synopsis and run.author_notes)
        and any(step.config.type == "title" for step in pipeline)
    ):
        start = last.step.index
    kept = [record for record in steps if record.step.index < start]
    after = max((names.index(r.step.name) for r in kept if r.step.name in names), default=-1)
    have = {record.step.name for record in kept}
    wanted = {name for name in names[after + 1 :] if name not in have}
    if not wanted:
        return start, []
    planned = plan_steps(
        workspace,
        genre_name=run.genre_name,
        story_prompt=run.story_prompt,
        planner_model=run.planner_model,
        writer_model=run.writer_model,
        settings=run.settings,
        genre_guidance=run.genre_guidance,
        background=run.background,
        previous_story=run.previous_story,
    )
    added = [step for step in planned if step.name in wanted]
    return start, [replace(step, index=start + i) for i, step in enumerate(added)]


def _first[T](override: T | None, default: T) -> T:
    return default if override is None else override


def build_history(
    steps: Sequence[StepRecord], upto: int, previous_story: PreviousStory | None = None
) -> list[ModelMessage]:
    """
    Replay completed steps before index `upto` as alternating user/assistant turns.

    A step revised on feedback replays its accepted output, then a short turn recalling the
    feedback, so later steps keep to it without replaying every draft. Feedback from before
    the user's own edit isn't recalled: their text replaced what it was about.

    A sequel's previous story is replayed in full only to the steps before the chapters (and
    the chapters, with `writer_sees_all`); other steps get a note and its last chapter.
    """
    swap = _previous_story_swap(steps, upto, previous_story)
    history: list[ModelMessage] = []
    for record in steps:
        if record.step.index >= upto:
            break
        if record.status != "done" or record.output is None:
            raise StepFailedError(
                f"Cannot run step {upto}: earlier step {record.step.index} has no output"
            )
        prompt = record.step.prompt.replace(*swap) if swap else record.step.prompt
        history.extend(_turn(prompt, record.output))
        lineage = record.lineage
        start = _base_version(lineage)
        since = lineage if start is None else lineage[start + 1 :]
        feedback = [
            v.feedback
            for v in since
            if v.source == "feedback" and v.output is not None and v.feedback
        ]
        if feedback:
            note = "\n".join(f"- {'\n  '.join(text.strip().splitlines())}" for text in feedback)
            history.extend(_turn(f"{FEEDBACK_NOTE}\n\n{note}", FEEDBACK_ACK))
    return history


def sees_full_previous_story(
    steps: Sequence[StepRecord], upto: int, previous_story: PreviousStory
) -> bool:
    """Whether step `upto` sees a sequel's previous story in full (else a note)."""
    chapters = [r.step.index for r in steps if r.step.kind == "chapter"]
    if not chapters or upto < min(chapters):
        return True
    return previous_story.writer_sees_all and upto in chapters


def step_prompt(
    steps: Sequence[StepRecord], step: PlannedStep, previous_story: PreviousStory | None = None
) -> str:
    """
    The prompt to send for `step`, with a sequel's previous story as that step sees it.

    Only matters if its own prompt has `{background_context}` (the shipped ones: brainstorm).
    """
    swap = _previous_story_swap(steps, step.index, previous_story)
    return step.prompt.replace(*swap) if swap else step.prompt


def _previous_story_swap(
    steps: Sequence[StepRecord], upto: int, previous_story: PreviousStory | None
) -> tuple[str, str] | None:
    """(full text, note) to swap in replayed prompts for step `upto`, if it gets the note."""
    if previous_story is None or sees_full_previous_story(steps, upto, previous_story):
        return None
    return previous_story_block(previous_story), previous_story_note(previous_story)


def revision_history(
    steps: Sequence[StepRecord], record: StepRecord, previous_story: PreviousStory | None = None
) -> list[ModelMessage]:
    """
    History for revising a step on feedback: the step's base output and the rounds since.

    The base is its latest version that isn't a feedback revision: the writer's, the
    editor's, or the user's own edit (which earlier feedback rounds then don't follow). A
    version brought back by Restore brings back its own base and rounds (`lineage`).
    """
    history = build_history(steps, record.step.index, previous_story)
    versions = record.lineage
    start = _base_version(versions)
    base = versions[start].output if start is not None else None
    if start is None or base is None:
        raise StepFailedError(f"Cannot revise step {record.step.index}: it has no output yet")
    history.extend(_turn(step_prompt(steps, record.step, previous_story), base))
    for version in versions[start + 1 :]:
        if version.source == "feedback" and version.output is not None:
            assert version.prompt is not None
            history.extend(_turn(version.prompt, version.output))
    return history


def _base_version(versions: Sequence[StepVersion]) -> int | None:
    """The index of a step's latest version that isn't a feedback revision, if any."""
    return max((i for i, v in enumerate(versions) if v.source != "feedback"), default=None)


def _turn(prompt: str, output: str) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content=prompt)]),
        ModelResponse(parts=[TextPart(content=output)]),
    ]


def clean_output(text: str) -> str:
    """Strip inline reasoning blocks some models emit in their text output."""
    text = _THINKING_BLOCKS.sub("", text)
    if "</think>" in text.lower():
        text = _UNOPENED_THINK.sub("", text, count=1)
    return text.strip()


async def generate_run(
    run_id: str,
    repo: Repository,
    model_factory: ModelFactory,
    *,
    sleep: Sleep = asyncio.sleep,
) -> None:
    """
    Run every pending step of a run in order, persisting each as it completes.

    An interactive run, or one with a step put back in review, stops at the first step
    waiting for review (`awaiting_review`); call again once it has feedback or has been
    accepted. Safe to call again on a
    failed/cancelled/interrupted run: completed steps and saved outputs are kept.
    """
    run = repo.get_run(run_id)
    if run is None:
        raise KeyError(run_id)
    repo.set_status(run_id, "running")
    try:
        for record in repo.get_steps(run_id):
            if record.status == "done":
                continue
            if await _process_step(repo, run, record.step.index, model_factory, sleep):
                repo.set_status(run_id, "awaiting_review")
                return
    except asyncio.CancelledError:
        repo.set_status(run_id, "cancelled")
        raise
    except Exception as e:
        logger.exception("Run %s failed", run_id)
        repo.set_status(run_id, "failed", error=f"{type(e).__name__}: {e}")
        return
    repo.set_status(run_id, "completed")


async def _process_step(
    repo: Repository,
    run: RunRecord,
    index: int,
    model_factory: ModelFactory,
    sleep: Sleep,
) -> bool:
    """
    Take a step as far as it can go: write, edit, revise, then promote or pause.

    Each stage saves a version, so a resumed step picks up after the last one saved.
    Returns whether the run should pause for the user's review.
    """

    def current() -> tuple[list[StepRecord], StepRecord]:
        steps = repo.get_steps(run.id)
        return steps, next(r for r in steps if r.step.index == index)

    steps, record = current()
    repo.start_step(run.id, index)
    if not record.versions or record.rewrite or _stale_draft(steps, record):
        await _write(repo, run, steps, record, model_factory, sleep)
        steps, record = current()
    # in review, the editor only proposes edits, when asked (`request_edits`, e.g. by Accept)
    if (
        run.editor is not None
        and record.step.kind == "chapter"
        and run.mode == "one-shot"
        and record.status != "review"
        and _needs_editor(record)
    ):
        await _edit(repo, run, record.editor or run.editor, steps, record, model_factory, sleep)
        steps, record = current()
    if (pending := record.pending_edits) is not None and pending.proposals is None:
        await _propose(repo, run, steps, record, pending, model_factory, sleep)
        steps, record = current()
    if (pending := record.pending_feedback) is not None:
        await _revise(repo, run, steps, record, pending, model_factory, sleep)
        steps, record = current()
    if record.accepting and record.pending is None:  # the editor proposed nothing
        promote(repo, run.id, record)
        return False
    # a step put back in review (`review_step`) is reviewed in a one-shot run too
    if run.mode == "interactive" or record.status == "review":
        if record.status != "review":
            repo.set_step_status(run.id, index, "review")
        return True
    promote(repo, run.id, record)
    return False


def _needs_editor(record: StepRecord) -> bool:
    """Whether the writer's latest draft hasn't been edited yet (revisions aren't edited)."""
    versions = record.lineage
    drafted = max((i for i, v in enumerate(versions) if v.source == "writer"), default=-1)
    return not any(v.source == "editor" for v in versions[drafted + 1 :])


def _stale_draft(steps: Sequence[StepRecord], record: StepRecord) -> bool:
    """
    Whether a step's saved draft, never reviewed, predates a change to an earlier step.

    E.g. a run stopped mid-chapter whose plan was then revised: resuming from the draft would
    promote a chapter written from the old plan. A step in review is the user's to Regenerate.
    """
    return record.status == "pending" and bool(changed_since_draft(steps, record))


def changed_since_draft(steps: Sequence[StepRecord], record: StepRecord) -> list[str]:
    """
    The earlier steps (their labels) changed since `record` was last drafted by its writer.

    The draft didn't see their new text, as its feedback revisions and a rewrite will. A step
    with no writer version (from before versions) was drafted when it was done; a version
    brought back by Restore, when its own draft was. An earlier step's new versions count once
    it's accepted, not while it's in review.
    """
    drafted = max(
        (v.created_at for v in record.lineage if v.source == "writer"),
        default=record.finished_at,
    )
    if drafted is None:
        return []
    return [
        r.step.label
        for r in steps
        if r.step.index < record.step.index
        and r.status == "done"
        and any(v.created_at > drafted for v in r.versions)
    ]


def promote(repo: Repository, run_id: str, record: StepRecord) -> None:
    """Make the step's latest version its output (and the run's finalise, for a title step)."""
    output = record.versions[-1].output if record.versions else None
    if output is None:
        raise StepFailedError(f"Step {record.step.index} ({record.step.label}) has no output")
    finalise = None
    if record.step.kind == "title":
        parsed = parse_finalise(output)
        if isinstance(parsed, str):
            raise StepFailedError(f"Step {record.step.index} ({record.step.label}): {parsed}")
        finalise = parsed
    repo.promote_step(run_id, record.step.index, output=output, finalise=finalise)


async def _write(
    repo: Repository,
    run: RunRecord,
    steps: list[StepRecord],
    record: StepRecord,
    model_factory: ModelFactory,
    sleep: Sleep,
) -> None:
    step = record.step
    history = build_history(steps, step.index, run.previous_story)
    prompt = step_prompt(steps, step, run.previous_story)
    model = model_factory(step.model_id)
    model_settings = make_model_settings(
        step.settings, session_id=session_id(run.id, "story", step.model_id)
    )
    result, usage, provider = await _attempts(
        repo,
        run,
        step,
        sleep,
        label="attempt",
        first=record.attempts + 1,  # attempts from earlier resumes count too
        model_id=step.model_id,
        max_tokens=step.settings.max_tokens,
        call=lambda: writer_agent.run(
            prompt, model=model, message_history=history, model_settings=model_settings
        ),
        check=lambda result: _text_problem(step, result),
    )
    repo.add_version(
        run.id,
        step.index,
        source="writer",
        model_id=step.model_id,
        output=clean_output(result.output),
        usage=usage,
        provider=provider,
    )


async def _edit(
    repo: Repository,
    run: RunRecord,
    editor: EditorSettings,
    steps: list[StepRecord],
    record: StepRecord,
    model_factory: ModelFactory,
    sleep: Sleep,
) -> None:
    """Have the editor edit the chapter's latest draft, applying its edits (one-shot runs)."""
    chapter = record.versions[-1].output
    assert chapter is not None
    edits, usage, provider = await _run_editor(
        repo, run, editor, steps, record, chapter, model_factory, sleep
    )
    repo.add_version(
        run.id,
        record.step.index,
        source="editor",
        model_id=editor.model_id,
        output=apply_edits(chapter, edits),
        usage=usage,
        edits=edits,
        provider=provider,
    )


async def _propose(
    repo: Repository,
    run: RunRecord,
    steps: list[StepRecord],
    record: StepRecord,
    pending: StepVersion,
    model_factory: ModelFactory,
    sleep: Sleep,
) -> None:
    """
    Have the chapter's editor propose edits to its text in review, for the user to decide on.

    If it proposes none, the pass is decided at once, leaving the text as it was.
    """
    editor = pending.editor or record.editor  # the step's: a pass asked for before v17
    chapter = record.latest_text
    if editor is None or chapter is None:
        raise StepFailedError(f"Step {record.step.index} ({record.step.label}) has no editor")
    edits, usage, provider = await _run_editor(
        repo, run, editor, steps, record, chapter, model_factory, sleep, redo=pending.feedback
    )
    repo.propose_edits(
        run.id, record.step.index, pending.version, edits, usage=usage, provider=provider
    )
    if not edits:
        repo.decide_edits(run.id, record.step.index, pending.version, output=chapter, proposals=[])


def decide_edits(
    repo: Repository,
    run_id: str,
    step_index: int,
    ticked: Collection[int],
    redo: Mapping[int, str] | None = None,
) -> list[ProposedEdit]:
    """
    Apply the ticked edits (by number, from 1) the editor proposed in review; reject the rest.

    A ticked edit that doesn't fit the text (overlapping another, say) is marked stale.
    Those in `redo` (by number, with the author's comment, if any) are asked for again: the
    same editor's next pass, against the text with the ticked edits applied, waits for the
    decision on it, accepting the step after it if this one would have. Returns every
    proposal with its outcome.
    """
    record = next((r for r in repo.get_steps(run_id) if r.step.index == step_index), None)
    pending = record.pending_edits if record else None
    if record is None or pending is None or pending.proposals is None:
        raise ValueError(f"Step {step_index} has no editor's edits waiting for a decision")
    again = redo or {}
    text = record.latest_text or ""
    chosen = [n for n in range(1, len(pending.proposals) + 1) if n in ticked and n not in again]
    problems = check_edits(text, [pending.proposals[n - 1].edit for n in chosen])
    stale = {n for i, n in enumerate(chosen) if i in problems}
    decided = [
        ProposedEdit(p.edit, "redo", again[n].strip() or None)
        if n in again
        else ProposedEdit(
            p.edit, ("stale" if n in stale else "applied") if n in chosen else "rejected"
        )
        for n, p in enumerate(pending.proposals, 1)
    ]
    output = apply_edits(text, [p.edit for p in decided if p.status == "applied"])
    repo.decide_edits(run_id, step_index, pending.version, output=output, proposals=decided)
    if asked := [(record.step.label, p.edit, p.comment) for p in decided if p.status == "redo"]:
        editor = pending.editor or record.editor
        assert editor is not None  # it made these edits
        repo.request_edits(
            run_id, step_index, editor, accepting=record.accepting, redo=redo_request(asked)
        )
    return decided


async def _run_editor(
    repo: Repository,
    run: RunRecord,
    editor: EditorSettings,
    steps: list[StepRecord],
    record: StepRecord,
    chapter: str,
    model_factory: ModelFactory,
    sleep: Sleep,
    *,
    redo: str | None = None,
) -> tuple[list[StepEdit], Usage, str | None]:
    """
    The editor's edits to `chapter` (validated against it), its usage and provider.

    Retried as a writer's are. `redo` asks for some of an earlier pass's edits again
    (`editor.redo_request`).
    """
    message = editor_message(steps, record, chapter, editor, redo)
    model = model_factory(editor.model_id)
    model_settings = make_model_settings(
        editor.settings, session_id=session_id(run.id, "editor", editor.model_id)
    )
    result, usage, provider = await _attempts(
        repo,
        run,
        record.step,
        sleep,
        label="editor attempt",
        model_id=editor.model_id,
        max_tokens=editor.settings.max_tokens,
        call=lambda: editor_agent.run(
            message,
            model=model,
            deps=chapter,
            instructions=editor.instructions,
            model_settings=model_settings,
        ),
        check=lambda result: (
            f"cut off at {token_limit(editor.settings.max_tokens)}"
            if result.response.finish_reason == "length"
            else None
        ),
    )
    return step_edits(result.output), usage, provider


async def _revise(
    repo: Repository,
    run: RunRecord,
    steps: list[StepRecord],
    record: StepRecord,
    pending: StepVersion,
    model_factory: ModelFactory,
    sleep: Sleep,
) -> None:
    step = record.step
    assert pending.prompt is not None
    prompt = pending.prompt
    history = revision_history(steps, record, run.previous_story)
    model = model_factory(pending.model_id)
    # the story's conversation: its history is the steps', as the writer's is
    model_settings = make_model_settings(
        step.settings, session_id=session_id(run.id, "story", pending.model_id)
    )
    result, usage, provider = await _attempts(
        repo,
        run,
        step,
        sleep,
        label="revision attempt",
        model_id=pending.model_id,
        max_tokens=step.settings.max_tokens,
        call=lambda: writer_agent.run(
            prompt, model=model, message_history=history, model_settings=model_settings
        ),
        check=lambda result: _text_problem(step, result),
    )
    repo.fill_version(
        run.id,
        step.index,
        pending.version,
        output=clean_output(result.output),
        usage=usage,
        provider=provider,
    )


def _text_problem(step: PlannedStep, result: AgentRunResult[str]) -> str | None:
    """Why a writer's reply can't be used, or None if it can."""
    output = clean_output(result.output)
    if result.response.finish_reason == "length":
        return (
            f"cut off at {token_limit(step.settings.max_tokens)} after {len(output)} chars of text"
        )
    if step.kind == "title":
        # judged on its format rather than its length
        parsed = parse_finalise(output)
        return parsed if isinstance(parsed, str) else None
    if len(output) < step.settings.min_response_chars:
        return (
            f"response too short ({len(output)} chars, "
            f"need at least {step.settings.min_response_chars})" + _quote(output)
        )
    return None


def _quote(text: str) -> str:
    """E.g. ': “I can't help with that.”', a reply on one line, cut short; '' if it's empty."""
    flat = " ".join(text.split())
    if not flat:
        return ""
    if len(flat) > _SHORT_REPLY_QUOTE:
        flat = flat[: _SHORT_REPLY_QUOTE - 1].rsplit(" ", 1)[0] + "…"
    return f": “{flat}”"


async def _attempts[T](
    repo: Repository,
    run: RunRecord,
    step: PlannedStep,
    sleep: Sleep,
    *,
    label: str,
    model_id: str,
    max_tokens: int | None,
    call: Callable[[], Awaitable[AgentRunResult[T]]],
    check: Callable[[AgentRunResult[T]], str | None],
    first: int = 1,
) -> tuple[AgentRunResult[T], Usage, str | None]:
    """
    Call the model until `check` finds no problem, up to `content_retries` times.

    Returns the result, its usage, and the providers OpenRouter routed every attempt to
    (joined: more than one, a reroute). Each failed attempt is recorded on the step with why
    it failed and its provider; only the writer's (`label="attempt"`) count towards the
    step's attempts.
    """
    settings = run.settings
    problem = "no attempts made"
    hit_token_limit = False
    providers: list[str] = []
    for number in range(first, first + settings.content_retries):
        logger.info(
            "Run %s step %d (%s) %s %d on %s",
            run.id,
            step.index,
            step.label,
            label,
            number,
            model_id,
        )
        result: AgentRunResult[T] | None = None
        with capture_run_messages() as messages:
            try:
                result = await call_with_http_retries(call, settings, sleep)
            except UnexpectedModelBehavior as e:
                problem, limit = describe_model_failure(e, max_tokens)
                hit_token_limit |= limit
        # failed attempts cost tokens too (often all reasoning), so count every response
        usage = usage_of(messages)
        tried = providers_of(messages)
        providers += tried
        if result is not None:
            hit_token_limit |= result.response.finish_reason == "length"
            found = check(result)
            if found is None:
                return result, usage, ", ".join(dict.fromkeys(providers)) or None
            problem = found
        logger.warning(
            "Run %s step %d (%s) %s %d failed: %s",
            run.id,
            step.index,
            step.label,
            label,
            number,
            problem,
        )
        repo.record_failed_attempt(
            run.id,
            step.index,
            note=f"{label} {number}: {problem}" + (f" (via {', '.join(tried)})" if tried else ""),
            usage=usage,
            count_attempt=label == "attempt",
        )

    hint = f". {reasoning_hint(max_tokens, model_id)}" if hit_token_limit else ""
    raise StepFailedError(
        f"Step {step.index} ({step.label}) failed after {settings.content_retries} {label}s: "
        f"{problem}{hint}"
    )


def describe_model_failure(
    error: UnexpectedModelBehavior, max_tokens: int | None
) -> tuple[str, bool]:
    """Summarise a failed model call; the flag says whether it ran out of tokens."""
    if "token limit" in error.message.lower():
        return (
            f"no text: {token_limit(max_tokens)} used up before any text "
            "was written (likely all reasoning)",
            True,
        )
    return f"unexpected model behaviour: {error.message}", False


def usage_of(messages: Sequence[ModelMessage]) -> Usage:
    # replayed history responses carry zero usage, so summing everything is safe
    responses = [m for m in messages if isinstance(m, ModelResponse)]
    return Usage(
        input_tokens=sum(r.usage.input_tokens for r in responses),
        output_tokens=sum(r.usage.output_tokens for r in responses),
        cache_read_tokens=sum(r.usage.cache_read_tokens for r in responses),
    )


async def call_with_http_retries[T](
    call: Callable[[], Awaitable[AgentRunResult[T]]],
    settings: GenerationSettings,
    sleep: Sleep,
) -> AgentRunResult[T]:
    for attempt in range(settings.http_retries + 1):
        try:
            return await call()
        except ModelHTTPError as e:
            if e.status_code in _FATAL_HTTP_STATUSES or attempt == settings.http_retries:
                raise
            delay = settings.retry_backoff_seconds * 2**attempt
            if e.status_code == 429:
                delay *= 2
            logger.warning("HTTP %d from %s, retrying in %.0fs", e.status_code, e.model_name, delay)
        except ModelAPIError as e:
            if attempt == settings.http_retries:
                raise
            delay = settings.retry_backoff_seconds * 2**attempt
            logger.warning("API error (%s), retrying in %.0fs", e, delay)
        await sleep(delay)
    raise AssertionError("unreachable")
