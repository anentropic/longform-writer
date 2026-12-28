"""Multi-step story generation: plan the steps, replay history, call the model, persist results."""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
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
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelAPIError,
    ModelHTTPError,
    UnexpectedModelBehavior,
)

from longform_writer.chapters import format_chapter, parse_chapter, parse_title, record_label
from longform_writer.domain import (
    EditorSettings,
    Finalise,
    PlannedStep,
    StepEdit,
    StepKind,
    StepRecord,
    StepSettings,
    Usage,
)
from longform_writer.editor import (
    apply_edits,
    editor_message,
    run_editor,
    step_edits,
)
from longform_writer.export import story_title
from longform_writer.llm import make_model_settings, providers_of, session_id, writer_agent
from longform_writer.prompts import (
    CHAPTER_TITLE_PROMPT,
    EDITOR_DESLOP_PROMPT,
    EDITOR_PROMPT,
    REVISE_PROMPT,
    background_block,
    guidance_block,
    lore_block,
    lore_note,
    previous_story_block,
    previous_story_note,
    render_prompt,
)
from longform_writer.telemetry import RequestTag, tagged

if TYPE_CHECKING:
    from pydantic_ai import AgentRunResult

    from longform_writer.config import (
        EditorStyle,
        GenerationSettings,
        PipelineStep,
        ReasoningEffort,
        Workspace,
    )
    from longform_writer.db import Repository
    from longform_writer.domain import (
        Lore,
        PreviousStory,
        RequestSettings,
        RunRecord,
        StepVersion,
    )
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


class RefusedError(StepFailedError):
    """The provider's safety filter declined the request: asking again won't help."""


# words in an error from OpenRouter that say the request was refused, not that it failed
_REFUSAL_WORDS = ("refus", "content filter", "content_filter", "moderation", "flagged", "safety")


def native_finish_reason(response: ModelResponse) -> str | None:
    """Why the provider behind OpenRouter says it stopped, e.g. `refusal` for a decline."""
    reason = (response.provider_details or {}).get("finish_reason")
    return str(reason) if reason else None


def is_refusal_error(error: ModelHTTPError) -> bool:
    """Whether an error from OpenRouter says the request was refused (e.g. by moderation)."""
    text = f"{error.body or ''} {error.message}".casefold()
    return any(word in text for word in _REFUSAL_WORDS) or "restricted content" in text


_REFUSAL_FAILURE = re.compile(
    "|".join(re.escape(word) for word in (*_REFUSAL_WORDS, "restricted content")),
    re.IGNORECASE,
)


_MODEL_NAME = re.compile(r"model_name:\s*[^,)\n]*")


def is_http_failure(error: str | None) -> bool:
    """
    Whether an error is a `ModelHTTPError` (e.g. out of quota), not a refusal.

    Only the exception's own text after `ModelHTTPError` counts: a chapter title or model
    name earlier in a step's error may contain a refusal word without being one.
    """
    if not error:
        return False
    marker = error.find("ModelHTTPError")
    if marker < 0:
        return False
    detail = _MODEL_NAME.sub("", error[marker + len("ModelHTTPError") :])
    return not _REFUSAL_FAILURE.search(detail)


def http_refusal_reason(error: ModelHTTPError) -> str:
    """An OpenRouter error refusing the request, as its finish reason in a note."""
    return f"HTTP {error.status_code}: {error.body or error.message}"


def refusal_problem(model_id: str, reason: str | None, partial: str = "") -> str:
    """A failed attempt's note on a refusal, with the text written before it stopped, if any."""
    why = f" (finish reason: {reason})" if reason else ""
    return f"refused by {model_id}'s safety filter{why}" + _quote(partial)


REFUSAL_HINT = (
    "Not retried: the same request is likely to be refused again. Rework what leads up to it "
    "(e.g. the plan, or Rewrite with guidance), or write it on another model (Step settings, "
    "or Regenerate with another model)"
)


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


# a pipeline step's type -> its steps' kind, for the types other than `prompt`'s
_STEP_KINDS: Mapping[str, StepKind] = {
    "title": "title",
    "story_lore": "story_lore",
    "setting_lore": "setting_lore",
}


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
    lore: Lore | None = None,
) -> list[PlannedStep]:
    """
    Expand the configured pipeline into concrete steps with rendered prompts and models.

    Model priority per step: run override (keyed by step name) > step config > the run's
    default: `writer_model` for the chapters, Finalise and the lore steps after them,
    `planner_model` for every other step.
    `genre_name` is the name the prompts get (a genre's context name, not the app's), and
    genre guidance maps prompt names to text for their {genre_guidance} slot.
    A `type: lore` step (the lore brief) is only for a run with lore, and a `type:
    setting_lore` step only for one whose lore is a setting's.
    """
    config = workspace.config
    guidance = genre_guidance or {}
    overrides = model_overrides or {}
    common = _common_values(genre_name, story_prompt, settings, background, previous_story, lore)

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
        writes = step_config.uses_writer
        default = writer_model if writes else planner_model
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
                    # a lore step's reply is as long as what the story established
                    min_response_chars=_first(
                        step_config.min_response_chars,
                        1 if kind in LORE_KINDS else settings.min_response_chars,
                    ),
                    extras=dict(config.models.get(model_id, {})),
                    reasoning=_first(
                        step_config.reasoning,
                        settings.writer_reasoning if writes else settings.planner_reasoning,
                    ),
                ),
            )
        )

    for pipeline_step in config.steps:
        if pipeline_step.config.type == "lore" and lore is None:
            continue
        if pipeline_step.config.type == "setting_lore" and (lore is None or not lore.setting_id):
            continue
        if not pipeline_step.is_chapters:
            (prompt_name,) = pipeline_step.prompt_names
            kind = _STEP_KINDS.get(pipeline_step.config.type, "prompt")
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


def story_lore(steps: Sequence[StepRecord]) -> str | None:
    """A story's story lore (its `type: story_lore` step's output), once written."""
    return next((r.output for r in steps if r.step.kind == "story_lore" and r.output), None)


# the steps that gather lore from the written chapters
LORE_KINDS: tuple[StepKind, ...] = ("story_lore", "setting_lore")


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
            run.genre_context_name,
            run.story_prompt,
            settings,
            run.background,
            run.previous_story,
            run.lore,
        )
        values = _step_values(
            common,
            run.genre_context_name,
            run.genre_guidance,
            step.prompt_name,
            step.chapter_number,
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
    style: EditorStyle = "standard",
) -> EditorSettings:
    """
    The chapter editor's settings for a new run, with its instructions rendered.

    `reasoning` replaces the model's own reasoning effort (from config.yaml); `max_tokens`
    (None: no limit but the model's) is the editor's own, not the story's. `style` chooses
    its instructions (`editor_prompt`).
    """
    config = workspace.config
    model_id = model_id.strip()
    return EditorSettings(
        model_id=model_id,
        instructions=render_run_prompt(
            workspace,
            editor_prompt(style),
            genre_name=genre_name,
            story_prompt=story_prompt,
            settings=settings,
            genre_guidance=genre_guidance,
            background=background,
            guidance_name=EDITOR_PROMPT,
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
        style=style,
    )


def editor_prompt(style: EditorStyle) -> str:
    """The prompt with an editor style's instructions (both styles take `editor` guidance)."""
    return EDITOR_DESLOP_PROMPT if style == "deslop" else EDITOR_PROMPT


def editor_in_style(
    workspace: Workspace, run: RunRecord, editor: EditorSettings, style: EditorStyle | None
) -> EditorSettings:
    """
    `editor` in another style (None: its own): its instructions rendered for the run afresh.

    Its model, settings and context are kept.
    """
    if style is None or style == editor.style:
        return editor
    instructions = render_run_prompt(
        workspace,
        editor_prompt(style),
        genre_name=run.genre_context_name,
        story_prompt=run.story_prompt,
        settings=run.settings,
        genre_guidance=run.genre_guidance,
        background=run.background,
        guidance_name=EDITOR_PROMPT,
    )
    return replace(editor, instructions=instructions, style=style)


def chapter_editor(
    workspace: Workspace, run: RunRecord, record: StepRecord | None
) -> EditorSettings:
    """
    A chapter's editor (from Step settings); else the story's; else config.yaml's.

    The last uses `prompts/editor.md` as it is now, on `editor`'s model (else the writer's).
    """
    config = workspace.config.editor
    return (
        (record.editor if record is not None else None)
        or run.editor
        or plan_editor(
            workspace,
            model_id=config.model or run.writer_model,
            genre_name=run.genre_context_name,
            story_prompt=run.story_prompt,
            settings=run.settings,
            genre_guidance=run.genre_guidance,
            background=run.background,
            reasoning=config.reasoning,
            max_tokens=config.max_tokens,
            style=config.style,
        )
    )


def requested_settings(
    model_id: str,
    settings: StepSettings,
    request: RequestSettings,
    models: Mapping[str, Mapping[str, object]],
) -> StepSettings:
    """
    `settings` (for `model_id`) as a request asks: on another model, it brings its own.

    Its reasoning replaces theirs; its other settings, when it has them.
    """
    if request.model_id != model_id:
        settings = replace(settings, extras=dict(models.get(request.model_id, {})))
    settings = replace(settings, reasoning=request.reasoning)
    if request.max_tokens is not None:
        settings = replace(settings, max_tokens=request.max_tokens or None)
    if request.temperature is not None:
        settings = replace(settings, temperature=request.temperature)
    if request.min_p is not None:
        settings = replace(settings, min_p=request.min_p)
    return settings


def requested_editor(
    editor: EditorSettings, request: RequestSettings, models: Mapping[str, Mapping[str, object]]
) -> EditorSettings:
    """An editor on a request's model and settings; its instructions and context as they are."""
    settings = requested_settings(editor.model_id, editor.settings, request, models)
    return replace(editor, model_id=request.model_id, settings=settings)


def render_run_prompt(
    workspace: Workspace,
    prompt_name: str,
    *,
    genre_name: str,
    story_prompt: str,
    settings: GenerationSettings,
    genre_guidance: Mapping[str, str] | None = None,
    background: str = "",
    guidance_name: str | None = None,
) -> str:
    """
    Render a prompt that isn't a pipeline step (e.g. instructions) with a run's values.

    Its genre guidance is the prompt's, or `guidance_name`'s.
    """
    guidance = genre_guidance or {}
    return render_prompt(
        workspace.prompts[prompt_name],
        **_common_values(genre_name, story_prompt, settings, background),
        genre_guidance=guidance_block(genre_name, guidance.get(guidance_name or prompt_name)),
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
    lore: Lore | None = None,
) -> dict[str, object]:
    # the lore, then a sequel's previous story, follow the background (see build_history for
    # who sees them)
    context = [
        background_block(background),
        *([lore_block(lore)] if lore else []),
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
        genre_name=run.genre_context_name,
        story_prompt=run.story_prompt,
        planner_model=run.planner_model,
        writer_model=run.writer_model,
        settings=run.settings,
        genre_guidance=run.genre_guidance,
        background=run.background,
        previous_story=run.previous_story,
        lore=run.lore,
    )
    added = [step for step in planned if step.name in wanted]
    return start, [replace(step, index=start + i) for i, step in enumerate(added)]


NO_SETTING_LORE_YET = (
    "This setting has no lore yet: the story is the first source for its canon. Gather "
    "everything about its world that later stories set here should keep to."
)


def with_attached_lore(added: Sequence[PlannedStep], lore: Lore) -> list[PlannedStep]:
    """
    `added`, for a story added to a setting once written: the lore in full in a lore step.

    Its planning steps never saw the lore, so the first lore step's prompt opens with it,
    and a later one sees it in that step's replay. A new setting with no lore yet tells its
    Setting lore step to gather the whole initial canon instead.
    """
    steps = list(added)
    if lore.files:
        first = next((i for i, step in enumerate(steps) if step.kind in LORE_KINDS), None)
        if first is not None:
            steps[first] = replace(
                steps[first], prompt=f"{lore_block(lore)}\n\n{steps[first].prompt}"
            )
    else:
        setting = next((i for i, step in enumerate(steps) if step.kind == "setting_lore"), None)
        if setting is not None:
            steps[setting] = replace(
                steps[setting], prompt=f"{NO_SETTING_LORE_YET}\n\n{steps[setting].prompt}"
            )
    return steps


def _first[T](override: T | None, default: T) -> T:
    return default if override is None else override


def build_history(
    steps: Sequence[StepRecord],
    upto: int,
    previous_story: PreviousStory | None = None,
    lore: Lore | None = None,
) -> list[ModelMessage]:
    """
    Replay completed steps before index `upto` as alternating user/assistant turns.

    A step revised on feedback replays its accepted output, then a short turn recalling the
    feedback, so later steps keep to it without replaying every draft. Feedback from before
    the user's own edit isn't recalled: their text replaced what it was about.

    A sequel's previous story is replayed in full only to the steps before the chapters (and
    the chapters, with `writer_sees_all`); other steps get a note and its last chapter. The
    setting's lore likewise goes in full to the steps before the chapters, and as a note to
    the rest.
    """
    swaps = _swaps(steps, upto, previous_story, lore)
    history: list[ModelMessage] = []
    for record in steps:
        if record.step.index >= upto:
            break
        if record.status != "done" or record.output is None:
            raise StepFailedError(
                f"Cannot run step {upto}: earlier step {record.step.index} has no output"
            )
        prompt = _swapped(record.step.prompt, swaps)
        output = (
            format_chapter(record.chapter_title, record.output)
            if record.step.kind == "chapter"
            else record.output
        )
        history.extend(_turn(prompt, output))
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


def sees_full_lore(steps: Sequence[StepRecord], upto: int) -> bool:
    """
    Whether step `upto` sees the setting's lore in full (else a note): before the chapters.

    The lore steps after them see it too, to judge what the story added to it.
    """
    if any(r.step.index == upto and r.step.kind in LORE_KINDS for r in steps):
        return True
    chapters = [r.step.index for r in steps if r.step.kind == "chapter"]
    return not chapters or upto < min(chapters)


def step_prompt(
    steps: Sequence[StepRecord],
    step: PlannedStep,
    previous_story: PreviousStory | None = None,
    lore: Lore | None = None,
) -> str:
    """
    The prompt to send for `step`, with a sequel's previous story and the lore as it sees them.

    Only matters if its own prompt has `{background_context}` (the shipped ones: brainstorm).
    """
    return _swapped(step.prompt, _swaps(steps, step.index, previous_story, lore))


def _swaps(
    steps: Sequence[StepRecord],
    upto: int,
    previous_story: PreviousStory | None,
    lore: Lore | None,
) -> list[tuple[str, str]]:
    """(full text, note) pairs to swap in replayed prompts for step `upto`: what gets a note."""
    swaps: list[tuple[str, str]] = []
    if lore is not None and not sees_full_lore(steps, upto):
        swaps.append((lore_block(lore), lore_note(lore)))
    if previous_story is not None and not sees_full_previous_story(steps, upto, previous_story):
        swaps.append((previous_story_block(previous_story), previous_story_note(previous_story)))
    return swaps


def _swapped(prompt: str, swaps: Sequence[tuple[str, str]]) -> str:
    for full, note in swaps:
        prompt = prompt.replace(full, note)
    return prompt


def revision_history(
    steps: Sequence[StepRecord],
    record: StepRecord,
    previous_story: PreviousStory | None = None,
    lore: Lore | None = None,
) -> list[ModelMessage]:
    """
    History for revising a step on feedback: the step's base output and the rounds since.

    The base is its latest version that isn't a feedback revision: the writer's, the
    editor's, or the user's own edit (which earlier feedback rounds then don't follow). A
    version brought back by Restore brings back its own base and rounds (`lineage`).
    """
    history = build_history(steps, record.step.index, previous_story, lore)
    versions = record.lineage
    start = _base_version(versions)
    base = versions[start].output if start is not None else None
    if start is None or base is None:
        raise StepFailedError(f"Cannot revise step {record.step.index}: it has no output yet")
    base_version = versions[start]
    base_output = (
        format_chapter(base_version.chapter_title, base) if record.step.kind == "chapter" else base
    )
    history.extend(_turn(step_prompt(steps, record.step, previous_story, lore), base_output))
    for version in versions[start + 1 :]:
        if version.source == "feedback" and version.output is not None:
            assert version.prompt is not None
            output = (
                format_chapter(version.chapter_title, version.output)
                if record.step.kind == "chapter"
                else version.output
            )
            history.extend(_turn(version.prompt, output))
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
        retryable = isinstance(e, ModelHTTPError) and not is_refusal_error(e)
        repo.set_status(run_id, "failed", error=f"{type(e).__name__}: {e}", retryable=retryable)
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
    if needs_writing(steps, record):
        await _write(repo, run, steps, record, model_factory, sleep)
        steps, record = current()
    if (editor := editor_to_run(run, record)) is not None:
        await _edit(repo, run, editor, steps, record, model_factory, sleep)
        steps, record = current()
    if (pending := record.pending_feedback) is not None:
        await _revise(repo, run, steps, record, pending, model_factory, sleep)
        steps, record = current()
    # a step put back in review (`review_step`) is reviewed in a one-shot run too, and one
    # that must be reviewed (`review_required`) pauses again if cancelled and continued
    if run.mode == "interactive" or record.status == "review" or record.review_required:
        if record.status != "review":
            repo.set_step_status(run.id, index, "review")
        return True
    promote(repo, run.id, record)
    return False


def needs_writing(steps: Sequence[StepRecord], record: StepRecord) -> bool:
    """Whether `_process_step` writes a step (again) before anything else."""
    return not record.versions or record.rewrite or _stale_draft(steps, record)


def editor_to_run(run: RunRecord, record: StepRecord) -> EditorSettings | None:
    """
    The editor `_process_step` runs on a step's written draft, if it runs one.

    Only a one-shot run's chapters are edited so; in review, the editor only proposes edits,
    in a round (e.g. Accept's: see revise.py).
    """
    if (
        run.editor is None
        or record.step.kind != "chapter"
        or run.mode != "one-shot"
        or record.status == "review"
        or not _needs_editor(record)
    ):
        return None
    return record.editor or run.editor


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
        record_label(r)
        for r in steps
        if r.step.index < record.step.index
        and r.status == "done"
        and any(v.created_at > drafted for v in r.text_changes)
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
    chapter_title = record.versions[-1].chapter_title if record.versions else record.chapter_title
    repo.promote_step(
        run_id,
        record.step.index,
        output=output,
        finalise=finalise,
        chapter_title=chapter_title if record.step.kind == "chapter" else None,
    )


async def _write(
    repo: Repository,
    run: RunRecord,
    steps: list[StepRecord],
    record: StepRecord,
    model_factory: ModelFactory,
    sleep: Sleep,
) -> None:
    step = record.step
    history = build_history(steps, step.index, run.previous_story, run.lore)
    prompt = step_prompt(steps, step, run.previous_story, run.lore)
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
        conversation="story",
        first=record.attempts + 1,  # attempts from earlier resumes count too
        model_id=step.model_id,
        max_tokens=step.settings.max_tokens,
        call=lambda: writer_agent.run(
            prompt, model=model, message_history=history, model_settings=model_settings
        ),
        check=lambda result: _text_problem(step, result),
    )
    reply = clean_output(result.output)
    title, prose = parse_chapter(reply) if step.kind == "chapter" else (None, reply)
    if step.kind == "chapter" and title is None:
        # a regenerate or rewrite whose reply omits the title line keeps the step's title
        title = record.display_title
    repo.add_version(
        run.id,
        step.index,
        source="writer",
        model_id=step.model_id,
        output=prose,
        usage=usage,
        provider=provider,
        chapter_title=title,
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
        chapter_title=record.display_title,
    )


async def _run_editor(
    repo: Repository,
    run: RunRecord,
    editor: EditorSettings,
    steps: list[StepRecord],
    record: StepRecord,
    chapter: str,
    model_factory: ModelFactory,
    sleep: Sleep,
) -> tuple[list[StepEdit], Usage, str | None]:
    """The editor's edits to `chapter` (validated against it), its usage and provider."""
    message = await asyncio.to_thread(
        editor_message,
        steps,
        record,
        chapter,
        editor,
        glossary=run.lore.glossary if run.lore else (),
        writer_model=record.text_model,
    )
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
        conversation="editor",
        model_id=editor.model_id,
        max_tokens=editor.settings.max_tokens,
        call=lambda: run_editor(
            editor,
            message,
            chapter,
            writer_model=record.text_model,
            model=model,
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
    history = revision_history(steps, record, run.previous_story, run.lore)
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
        conversation="story",
        model_id=pending.model_id,
        max_tokens=step.settings.max_tokens,
        call=lambda: writer_agent.run(
            prompt, model=model, message_history=history, model_settings=model_settings
        ),
        check=lambda result: _text_problem(step, result),
    )
    reply = clean_output(result.output)
    if step.kind == "chapter":
        title, prose = parse_chapter(reply)
        if title is None:
            title = pending.chapter_title
    else:
        title, prose = None, reply
    repo.fill_version(
        run.id,
        step.index,
        pending.version,
        output=prose,
        usage=usage,
        provider=provider,
        chapter_title=title,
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
    body = parse_chapter(output)[1] if step.kind == "chapter" else output
    if len(body) < step.settings.min_response_chars:
        return (
            f"response too short ({len(body)} chars, "
            f"need at least {step.settings.min_response_chars})" + _quote(body)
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
    conversation: str,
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
    step's attempts. Its requests are tagged with the step, `label` and attempt number, in
    `conversation` (`llm.session_id`'s), for their telemetry.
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
        refused = False
        # the writer's chapter target; the editor's requests don't depend on it
        words = (
            step.settings.words_per_chapter or settings.words_per_chapter
            if step.kind == "chapter" and conversation == "story"
            else None
        )
        tag = RequestTag(
            run.id, conversation, step.index, purpose=label, attempt=number, words=words
        )
        with capture_run_messages() as messages, tagged(tag):
            try:
                result = await call_with_http_retries(call, settings, sleep)
            except ContentFilterError:
                # declined before any text: the reason is on the response it raised for
                refused = True
                problem = refusal_problem(model_id, last_native_reason(messages))
            except UnexpectedModelBehavior as e:
                problem, limit = describe_model_failure(e, max_tokens)
                hit_token_limit |= limit
                if reason := last_native_reason(messages):
                    problem += f" (finish reason: {reason})"
            except ModelHTTPError as e:
                if not is_refusal_error(e):
                    raise
                refused = True
                problem = refusal_problem(model_id, http_refusal_reason(e))
        # failed attempts cost tokens too (often all reasoning), so count every response
        usage = usage_of(messages)
        tried = providers_of(messages)
        providers += tried
        if result is not None:
            response = result.response
            hit_token_limit |= response.finish_reason == "length"
            if response.finish_reason == "content_filter":
                # stopped partway: what it wrote is a fragment, however long
                refused = True
                problem = refusal_problem(
                    model_id, native_finish_reason(response), str(result.output)
                )
            elif (found := check(result)) is None:
                return result, usage, ", ".join(dict.fromkeys(providers)) or None
            else:
                reason = native_finish_reason(response)
                problem = found + (f" (finish reason: {reason})" if reason else "")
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
        if refused:
            raise RefusedError(f"Step {step.index} ({step.label}) {problem}. {REFUSAL_HINT}")

    hint = f". {reasoning_hint(max_tokens, model_id)}" if hit_token_limit else ""
    raise StepFailedError(
        f"Step {step.index} ({step.label}) failed after {settings.content_retries} {label}s: "
        f"{problem}{hint}"
    )


def last_native_reason(messages: Sequence[ModelMessage]) -> str | None:
    """The native finish reason of the last response among `messages`, if any."""
    responses = [m for m in messages if isinstance(m, ModelResponse)]
    return native_finish_reason(responses[-1]) if responses else None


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
            fatal = e.status_code in _FATAL_HTTP_STATUSES or is_refusal_error(e)
            if fatal or attempt == settings.http_retries:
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


def untitled_chapters(steps: Sequence[StepRecord]) -> list[StepRecord]:
    """Written (done) chapters that have no title yet, for backfilling."""
    return [
        record
        for record in steps
        if record.step.kind == "chapter"
        and record.status == "done"
        and record.output
        and not record.chapter_title
    ]


def chapter_title_prompt(workspace: Workspace, run: RunRecord, record: StepRecord) -> str:
    """The rendered title-only prompt for a written chapter, with the chapter's prose."""
    return render_prompt(
        workspace.prompts[CHAPTER_TITLE_PROMPT],
        story_title=story_title(run),
        chapter_number=record.step.chapter_number or 0,
        chapter=(record.output or "").strip(),
        genre_name=run.genre_context_name,
    )


async def backfill_titles(
    repo: Repository,
    workspace: Workspace,
    run_id: str,
    model_factory: ModelFactory,
    *,
    sleep: Sleep = asyncio.sleep,
) -> dict[int, str]:
    """
    Ask each written untitled chapter's model for a title, saving each as metadata.

    Chapters are independent: one failing doesn't stop the rest, and its note is recorded
    on the step. Returns the failures by step index. Titles are saved without prose
    versions, and these requests don't count as writer attempts.
    """
    run = repo.get_run(run_id)
    if run is None:
        raise KeyError(run_id)
    failures: dict[int, str] = {}
    for record in untitled_chapters(repo.get_steps(run_id)):
        step = record.step
        try:
            model_id = record.text_model
            settings = step.settings
            if model_id != step.model_id:
                settings = replace(settings, extras=dict(workspace.config.models.get(model_id, {})))
            if workspace.config.effort_problem(model_id, settings.reasoning) is not None:
                settings = replace(settings, reasoning=None)
            model_settings = make_model_settings(
                settings, session_id=session_id(run.id, "title", model_id)
            )
            prompt = chapter_title_prompt(workspace, run, record)
            model = model_factory(model_id)

            def check(result: AgentRunResult[str], step: PlannedStep = step) -> str | None:
                if result.response.finish_reason == "length":
                    return f"cut off at {token_limit(step.settings.max_tokens)}"
                if parse_title(clean_output(result.output)) is None:
                    return "empty title" + _quote(clean_output(result.output))
                return None

            result, usage, _provider = await _attempts(
                repo,
                run,
                step,
                sleep,
                label="title attempt",
                conversation="title",
                model_id=model_id,
                max_tokens=settings.max_tokens,
                call=lambda prompt=prompt, model=model, model_settings=model_settings: (
                    writer_agent.run(prompt, model=model, model_settings=model_settings)
                ),
                check=check,
            )
            title = parse_title(clean_output(result.output))
            if title is None:
                raise StepFailedError(f"Step {step.index} ({step.label}) gave no title")
            repo.set_chapter_title(run.id, step.index, title, usage=usage)
        except Exception as e:
            if not isinstance(e, StepFailedError):
                repo.record_failed_attempt(
                    run.id,
                    step.index,
                    note=f"title attempt: {type(e).__name__}: {e}",
                    count_attempt=False,
                )
            logger.warning("Title backfill for run %s step %d failed: %s", run.id, step.index, e)
            failures[step.index] = f"{type(e).__name__}: {e}"
    return failures
