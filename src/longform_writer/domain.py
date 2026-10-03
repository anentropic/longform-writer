"""Records shared by the pipeline, persistence, export and UI layers."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from datetime import datetime

    from longform_writer.config import GenerationSettings

type RunStatus = Literal["pending", "running", "completed", "failed", "cancelled", "interrupted"]
type StepKind = Literal["prompt", "chapter", "title"]
type StepStatus = Literal["pending", "done"]

ACTIVE_STATUSES: frozenset[RunStatus] = frozenset({"pending", "running"})
RESUMABLE_STATUSES: frozenset[RunStatus] = frozenset({"failed", "cancelled", "interrupted"})


@dataclass(frozen=True)
class StepSettings:
    """Effective settings for one step, snapshotted at run creation."""

    temperature: float
    min_p: float
    max_tokens: int
    min_response_chars: int
    extras: dict[str, Any] = field(default_factory=dict[str, Any])


@dataclass(frozen=True)
class PlannedStep:
    index: int
    name: str
    kind: StepKind
    label: str
    chapter_number: int | None
    prompt_name: str
    prompt: str
    model_id: str
    settings: StepSettings


@dataclass(frozen=True)
class StepRecord:
    step: PlannedStep
    status: StepStatus
    output: str | None
    attempts: int
    input_tokens: int | None
    output_tokens: int | None
    started_at: datetime | None
    finished_at: datetime | None
    # why each failed attempt failed, oldest first
    notes: list[str] = field(default_factory=list[str])


@dataclass(frozen=True)
class Finalise:
    """What a `type: title` step's reply gives: parsed, then stored on the run."""

    title: str
    teaser: str
    synopsis: str
    author_notes: str


@dataclass(frozen=True)
class NewRun:
    id: str
    default_model: str
    genre_name: str
    genre_guidance: dict[str, str]
    story_prompt: str
    settings: GenerationSettings
    background: str = ""


@dataclass(frozen=True)
class RunRecord:
    id: str
    created_at: datetime
    updated_at: datetime
    default_model: str
    genre_name: str
    genre_guidance: dict[str, str]
    story_prompt: str
    settings: GenerationSettings
    status: RunStatus
    error: str | None
    started_at: datetime | None
    finished_at: datetime | None
    steps_done: int
    steps_total: int
    background: str = ""
    # written by the pipeline's `type: title` step, if it has one
    title: str | None = None
    teaser: str | None = None
    synopsis: str | None = None
    author_notes: str | None = None
