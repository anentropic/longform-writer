"""Application config: YAML loading, validation and cross-checks against the prompts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, cast

import yaml
from pydantic import ConfigDict, Field, field_validator, model_validator

from longform_writer.prompts import (
    CHAPTER_PLACEHOLDERS,
    CHAPTER_TITLE_PLACEHOLDERS,
    CHAPTER_TITLE_PROMPT,
    COMMON_PLACEHOLDERS,
    EDITOR_DESLOP_PROMPT,
    EDITOR_PROMPT,
    REVISE_PLACEHOLDERS,
    REVISE_PROMPT,
    REVISE_STORY_PROMPT,
    load_prompts,
    validate_template,
)
from longform_writer.typed import CheckedModel


class ConfigError(ValueError):
    """Raised when config or prompts are invalid or inconsistent."""


class _Strict(CheckedModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ServerSettings(_Strict):
    host: str = "127.0.0.1"
    port: int = 7860


class UISettings(_Strict):
    theme: str | None = None
    """A Gradio theme: a built-in name like `soft` or `ocean`, or a Hub theme `owner/name`."""


class PublishSettings(_Strict):
    """Where the Library is published to (`--publish`, the Library's Publish button)."""

    project: str = Field(default="longform-library", pattern=r"^[a-z0-9][a-z0-9-]{0,56}$")
    """The Cloudflare Pages project, created on first publish: https://<project>.pages.dev"""
    site_name: str = "Library"


# OpenRouter's reasoning effort levels; none switches reasoning off where the model allows it
type ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

# the chapter editor's instructions: prompts/editor.md, or prompts/editor_deslop.md with
# deslop's scanner (`longform_writer.deslop`) reporting on each chapter
type EditorStyle = Literal["standard", "deslop"]
EDITOR_STYLES: tuple[EditorStyle, ...] = ("standard", "deslop")


class GenerationSettings(_Strict):
    """
    A run's own settings, snapshotted on it: from the config's defaults (`run_defaults`).

    Its fields come from `generation`, the roles' `reasoning` and `retries`; it's stored as
    is on each run, so its shape stays put when the config's changes.
    """

    n_chapters: int = Field(default=8, ge=2)
    words_per_chapter: int = Field(default=1000, gt=0)
    temperature: float | None = Field(default=None, ge=0)
    """None: the model's (its `models` entry), else the provider's."""
    min_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    """Per response, reasoning included; None leaves it to the model's own output limit."""
    planner_reasoning: ReasoningEffort | None = None
    """Reasoning effort for the planning steps; None: the model's own."""
    writer_reasoning: ReasoningEffort | None = None
    """Reasoning effort for the chapters, Finalise and lore steps; None: the model's own."""
    min_response_chars: int = Field(default=500, ge=0)
    content_retries: int = Field(default=5, ge=1)
    http_retries: int = Field(default=3, ge=0)
    retry_backoff_seconds: float = Field(default=5, ge=0)


class GenerationDefaults(_Strict):
    """Story defaults the New story form starts from (the config's `generation`)."""

    n_chapters: int = Field(default=8, ge=2)
    words_per_chapter: int = Field(default=1000, gt=0)
    temperature: float | None = Field(default=None, ge=0)
    """None: the model's (its `models` entry), else the provider's."""
    min_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    """Per response, reasoning included; None leaves it to the model's own output limit."""
    min_response_chars: int = Field(default=500, ge=0)


class RetrySettings(_Strict):
    """How often a step's model call is tried again."""

    content: int = Field(default=5, ge=1)
    """Attempts at a usable reply (not cut off, long enough, well formed)."""
    http: int = Field(default=3, ge=0)
    """Retries of a request that failed with a transient HTTP error."""
    backoff_seconds: float = Field(default=5, ge=0)
    """The first HTTP retry's wait, doubling for each after."""


class RoleConfig(_Strict):
    """A model role's defaults for new runs (the planner's, the writer's)."""

    model: str
    reasoning: ReasoningEffort | None = None
    """Replaces the model's own reasoning effort (from `models`); None: the model's own."""


class ChapterPrompts(_Strict):
    first: str = "chapter_first"
    middle: str = "chapter"
    last: str = "chapter_last"


class StepConfig(_Strict):
    """One entry of the `pipeline` map; an empty YAML value means all defaults."""

    type: Literal["prompt", "chapters", "title", "lore", "story_lore", "setting_lore"] = "prompt"
    """
    `title`: the reply gives title, teaser, synopsis and author's notes, stored on the run.
    `lore`: the lore brief, only for a run with lore (the last step to read it in full).
    `story_lore`: the world as the chapters established it, carried to a sequel's background.
    `setting_lore`: what the story adds to its setting's canon, only for a run in a setting.
    """
    prompt: str | None = None
    label: str | None = None
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    min_response_chars: int | None = Field(default=None, ge=0)
    reasoning: ReasoningEffort | None = None
    """Replaces the run's planner (or, for `uses_writer` steps, writer) reasoning here."""
    prompts: ChapterPrompts | None = None

    @model_validator(mode="after")
    def _check_prompts_field(self) -> Self:
        if self.type != "chapters" and self.prompts is not None:
            raise ValueError("`prompts` is only valid on a `type: chapters` step")
        if self.type == "chapters" and self.prompt is not None:
            raise ValueError("a `type: chapters` step takes `prompts`, not `prompt`")
        return self

    @property
    def uses_writer(self) -> bool:
        """Whether the run's writer (model and reasoning), not the planner, is the default."""
        # the lore steps too: they read the whole story, which the writer knows best
        return self.type in ("chapters", "title", "story_lore", "setting_lore")


class EditorConfig(_Strict):
    """The optional chapter editor, switched on per run in the UI."""

    model: str | None = None
    """Default editor model for new runs; unset means the run's writer model."""
    style: EditorStyle = "standard"
    """Default editor style for new runs: `standard` (editor.md) or `deslop` (editor_deslop.md)."""
    reasoning: ReasoningEffort | None = None
    """Default editor reasoning for new runs; None: the model's own (`models`)."""
    max_tokens: int | None = Field(default=None, gt=0)
    """Default per editor reply, reasoning included; None: no limit but the model's own."""
    context_steps: list[str] = []
    """Pipeline steps (before the chapters) whose outputs the editor sees, e.g. the plan."""
    recent_chapters: int = Field(default=2, ge=0)
    """How many of the chapters before the one being edited the editor sees."""


class SequelConfig(_Strict):
    """What a sequel carries from the story it follows, besides its text and Finalise notes."""

    context_steps: list[str] = []
    """Pipeline steps (before the chapters) whose outputs it carries, e.g. the characters."""


@dataclass(frozen=True)
class PipelineStep:
    """A pipeline entry with its defaults resolved."""

    name: str
    config: StepConfig

    @property
    def is_chapters(self) -> bool:
        return self.config.type == "chapters"

    @property
    def uses_writer(self) -> bool:
        """Whether the run's writer model (not the planner's) is the step's default."""
        return self.config.uses_writer

    @property
    def is_lore(self) -> bool:
        return self.config.type == "lore"

    @property
    def label(self) -> str:
        if self.config.label:
            return self.config.label
        return self.name.replace("_", " ").capitalize()

    @property
    def prompt_names(self) -> tuple[str, ...]:
        if self.is_chapters:
            chapter_prompts = self.config.prompts or ChapterPrompts()
            return (chapter_prompts.first, chapter_prompts.middle, chapter_prompts.last)
        return (self.config.prompt or self.name,)


# a model's keys in `models` that are the app's, not sent to OpenRouter: the field each fills
_APP_MODEL_KEYS = {"efforts": "model_efforts", "forced_tool_choice": "model_forced_tool_choice"}


class AppConfig(_Strict):
    database_path: Path = Path("data/longform.db")
    exports_dir: Path = Path("data/exports")
    prompts_dir: Path = Path("prompts")
    api_key_env: str = "OPENROUTER_API_KEY"
    max_concurrent_runs: int = Field(default=2, ge=1)
    server: ServerSettings = ServerSettings()
    ui: UISettings = UISettings()
    publish: PublishSettings = PublishSettings()
    models: dict[str, dict[str, Any]] = Field(min_length=1)
    """Each model's settings, sent with its requests (but the app's own, `_APP_MODEL_KEYS`)."""
    model_efforts: dict[str, tuple[ReasoningEffort, ...]] = {}
    """The reasoning efforts a model takes, from its `efforts` in `models`; unlisted: any."""
    model_forced_tool_choice: dict[str, bool] = {}
    """
    From a model's `forced_tool_choice` in `models`: False if its provider refuses a tool call
    being required (an output tool's, e.g. the editor's), so it's asked for with `auto`.
    """
    planner: RoleConfig
    """Defaults for every step except the chapters (planning, Finalise)."""
    writer: RoleConfig
    """Defaults for the chapters."""
    editor: EditorConfig = EditorConfig()
    sequel: SequelConfig = SequelConfig()
    generation: GenerationDefaults = GenerationDefaults()
    retries: RetrySettings = RetrySettings()
    pipeline: dict[str, StepConfig] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _moved_keys(cls, data: object) -> object:
        """Say where settings from older configs have moved to."""
        if not isinstance(data, dict):
            return data
        raw = cast("dict[str, object]", data)
        generation = raw.get("generation")
        nested = cast("dict[str, object]", generation) if isinstance(generation, dict) else {}
        moved = [
            f"`{old}` -> `{new}`"
            for old, new, present in (
                ("default_model", "planner.model and writer.model", "default_model" in raw),
                ("planner_model", "planner.model", "planner_model" in raw),
                ("writer_model", "writer.model", "writer_model" in raw),
                *(
                    (f"generation.{old}", new, old in nested)
                    for old, new in (
                        ("planner_reasoning", "planner.reasoning"),
                        ("writer_reasoning", "writer.reasoning"),
                        ("content_retries", "retries.content"),
                        ("http_retries", "retries.http"),
                        ("retry_backoff_seconds", "retries.backoff_seconds"),
                    )
                ),
            )
            if present
        ]
        if moved:
            raise ValueError("settings have moved: " + ", ".join(moved))
        return raw

    @model_validator(mode="before")
    @classmethod
    def _no_genres_file(cls, data: object) -> object:
        if isinstance(data, dict) and "genres_file" in data:
            raise ValueError(
                "genres are kept in the database now (the Genres tab): remove `genres_file`"
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def _no_lore_list(cls, data: object) -> object:
        if isinstance(data, dict) and "lore" in data:
            raw = cast("dict[str, object]", data)
            if not raw["lore"]:  # the empty list config.yaml used to have
                return {k: v for k, v in raw.items() if k != "lore"}
            raise ValueError(
                "lore is kept in the database now, as settings (the Lore tab): add each "
                "`lore` entry there (its name, folder and glossary), then remove `lore`"
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def _app_keys_from_models(cls, data: object) -> object:
        # a model's `efforts` and `forced_tool_choice` are the app's, not settings to send
        if not isinstance(data, dict):
            return data
        raw = cast("dict[str, object]", data)
        for key, field in _APP_MODEL_KEYS.items():
            if field in raw:
                raise ValueError(f"set a model's `{key}` under it in `models`")
        models = raw.get("models")
        if not isinstance(models, dict):
            return raw
        settings: dict[str, object] = {}
        taken: dict[str, dict[str, object]] = {field: {} for field in _APP_MODEL_KEYS.values()}
        for model_id, value in cast("dict[str, object]", models).items():
            if isinstance(value, dict):
                own = dict(cast("dict[str, object]", value))
                for key, field in _APP_MODEL_KEYS.items():
                    if key in own:
                        taken[field][model_id] = own.pop(key)
                settings[model_id] = own
            else:
                settings[model_id] = value
        return {**raw, "models": settings, **taken}

    @field_validator("models", "pipeline", mode="before")
    @classmethod
    def _empty_values_to_defaults(cls, value: object) -> object:
        # `brainstorm:` with no value parses as None; treat it as "all defaults"
        if isinstance(value, dict):
            items = cast("dict[str, object]", value)
            empty: dict[str, object] = {}
            return {k: empty.copy() if v is None else v for k, v in items.items()}
        return value

    @model_validator(mode="after")
    def _check_pipeline(self) -> Self:
        names = list(self.pipeline)
        chapter_steps = [name for name, step in self.pipeline.items() if step.type == "chapters"]
        if len(chapter_steps) != 1:
            raise ValueError(
                f"pipeline must contain exactly one `type: chapters` step, found {chapter_steps}"
            )
        title_steps = [name for name, step in self.pipeline.items() if step.type == "title"]
        if len(title_steps) > 1:
            raise ValueError(
                f"pipeline can have at most one `type: title` step, found {title_steps}"
            )
        if title_steps and names.index(title_steps[0]) < names.index(chapter_steps[0]):
            raise ValueError("the `type: title` step must come after the chapters step")
        before_chapters = names[: names.index(chapter_steps[0])]
        lore_steps = [name for name, step in self.pipeline.items() if step.type == "lore"]
        if len(lore_steps) > 1:
            raise ValueError(f"pipeline can have at most one `type: lore` step, found {lore_steps}")
        if lore_steps and lore_steps[0] not in before_chapters:
            raise ValueError("the `type: lore` step must come before the chapters step")
        for kind in ("story_lore", "setting_lore"):
            found = [name for name, step in self.pipeline.items() if step.type == kind]
            if len(found) > 1:
                raise ValueError(
                    f"pipeline can have at most one `type: {kind}` step, found {found}"
                )
            if found and found[0] in before_chapters:
                raise ValueError(f"the `type: {kind}` step must come after the chapters step")
        for key, steps in (
            ("editor", self.editor.context_steps),
            ("sequel", self.sequel.context_steps),
        ):
            if bad := [name for name in steps if name not in before_chapters]:
                raise ValueError(
                    f"{key}.context_steps must name pipeline steps before the chapters, found {bad}"
                )
        return self

    @model_validator(mode="after")
    def _check_efforts(self) -> Self:
        """
        Refuse a default reasoning effort its model doesn't take (its `efforts`).

        A pipeline step is checked with the effort it gets: its own, else its role's.
        """

        def role(step: StepConfig) -> RoleConfig:
            return self.writer if step.uses_writer else self.planner

        defaults: list[tuple[str, str, ReasoningEffort | None]] = [
            ("planner", self.planner.model, self.planner.reasoning),
            ("writer", self.writer.model, self.writer.reasoning),
            ("editor", self.editor.model or self.writer.model, self.editor.reasoning),
            *(
                (
                    f"pipeline.{name}",
                    step.model or role(step).model,
                    step.reasoning or role(step).reasoning,
                )
                for name, step in self.pipeline.items()
            ),
        ]
        problems = [
            f"{key}: {problem}"
            for key, model_id, effort in defaults
            if (problem := self.effort_problem(model_id, effort))
        ]
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def steps(self) -> list[PipelineStep]:
        return [PipelineStep(name, step) for name, step in self.pipeline.items()]

    @property
    def planner_model(self) -> str:
        return self.planner.model

    @property
    def writer_model(self) -> str:
        return self.writer.model

    @property
    def run_defaults(self) -> GenerationSettings:
        """A new run's settings, before the New story form changes any."""
        return GenerationSettings(
            **self.generation.model_dump(),
            planner_reasoning=self.planner.reasoning,
            writer_reasoning=self.writer.reasoning,
            content_retries=self.retries.content,
            http_retries=self.retries.http,
            retry_backoff_seconds=self.retries.backoff_seconds,
        )

    def effort_problem(self, model_id: str, effort: ReasoningEffort | None) -> str | None:
        """Why `model_id` can't be given reasoning `effort`, if its `efforts` don't list it."""
        accepted = self.model_efforts.get(model_id)
        if effort is None or accepted is None or effort in accepted:
            return None
        return f"{model_id} takes reasoning {', '.join(accepted)}, not {effort}"

    def resolve_paths(self, base: Path) -> AppConfig:
        """Return a copy with relative paths resolved against `base` (the config file's dir)."""
        update: dict[str, Any] = {
            field: base / path
            for field in ("database_path", "exports_dir", "prompts_dir")
            if not (path := getattr(self, field)).is_absolute()
        }
        return self.model_copy(update=update)


@dataclass(frozen=True)
class Workspace:
    """Everything loaded from disk that defines how stories are generated."""

    config: AppConfig
    prompts: dict[str, str]
    # what a setting's relative folder is from (the config file's folder)
    config_dir: Path = Path()


def load_config(path: Path) -> AppConfig:
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"Cannot read config {path}: {e}") from e
    try:
        config = AppConfig.model_validate(raw)
    except ValueError as e:
        raise ConfigError(f"Invalid config {path}:\n{e}") from e
    # absolute, since exports_dir goes to Gradio's allowed_paths
    return config.resolve_paths(path.resolve().parent)


def load_workspace(config_path: Path) -> Workspace:
    config = load_config(config_path)
    try:
        prompts = load_prompts(config.prompts_dir)
    except (OSError, ValueError) as e:  # ValueError: e.g. a file that isn't UTF-8
        raise ConfigError(str(e)) from e
    validate_workspace(config, prompts)
    return Workspace(config=config, prompts=prompts, config_dir=config_path.resolve().parent)


def validate_workspace(config: AppConfig, prompts: dict[str, str]) -> None:
    """Cross-check the pipeline and its prompt templates; raise on any problem."""
    errors: list[str] = []
    for step in config.steps:
        for prompt_name in step.prompt_names:
            if prompt_name not in prompts:
                errors.append(
                    f"step {step.name!r}: prompt file {prompt_name!r}.md not found "
                    f"in {config.prompts_dir}"
                )
                continue
            allowed = CHAPTER_PLACEHOLDERS if step.is_chapters else COMMON_PLACEHOLDERS
            errors.extend(
                f"prompt {prompt_name!r}: {problem}"
                for problem in validate_template(prompts[prompt_name], allowed)
            )
    for prompt_name, allowed, purpose in (
        (EDITOR_PROMPT, COMMON_PLACEHOLDERS, "the chapter editor's instructions"),
        (EDITOR_DESLOP_PROMPT, COMMON_PLACEHOLDERS, "the deslop editor's instructions"),
        (REVISE_STORY_PROMPT, COMMON_PLACEHOLDERS, "the Revise chat's instructions"),
        (REVISE_PROMPT, REVISE_PLACEHOLDERS, "sent with feedback in interactive runs"),
        (
            CHAPTER_TITLE_PROMPT,
            CHAPTER_TITLE_PLACEHOLDERS,
            "used when backfilling chapter titles",
        ),
    ):
        if prompt_name not in prompts:
            errors.append(
                f"prompt file {prompt_name!r}.md ({purpose}) not found in {config.prompts_dir}"
            )
            continue
        errors.extend(
            f"prompt {prompt_name!r}: {problem}"
            for problem in validate_template(prompts[prompt_name], allowed)
        )
    if errors:
        raise ConfigError("Invalid configuration:\n" + "\n".join(f"- {e}" for e in errors))
