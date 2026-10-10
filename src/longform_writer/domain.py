"""Records shared by the pipeline, persistence, export and UI layers."""

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from longform_writer.config import GenerationSettings, ReasoningEffort

type RunStatus = Literal[
    "pending", "running", "awaiting_review", "completed", "failed", "cancelled", "interrupted"
]
type RunMode = Literal["one-shot", "interactive"]
type StepKind = Literal["prompt", "chapter", "title"]
# review: generated, waiting for the user to give feedback or accept it (interactive runs)
type StepStatus = Literal["pending", "review", "done"]
# revision: edits applied from the Revise chat; restore: the text from before a revision
# round, put back; manual: text the user wrote in the Edit tab
type VersionSource = Literal["writer", "editor", "feedback", "revision", "restore", "manual"]
type RoundKind = Literal["chat", "editor"]
# working: model calls running; ready: edits await a decision; done: decided (or none proposed)
type RoundStatus = Literal["working", "ready", "done", "failed"]
# redo: sent back to the Revise chat to be proposed again (with the author's comment)
type EditStatus = Literal["proposed", "applied", "rejected", "stale", "redo"]

ACTIVE_STATUSES: frozenset[RunStatus] = frozenset({"pending", "running"})


class Usage(NamedTuple):
    """Token usage of one or more model calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0  # the part of input_tokens served from the provider's cache


@dataclass(frozen=True)
class StepSettings:
    """Effective settings for one step, snapshotted at run creation."""

    temperature: float
    min_p: float
    max_tokens: int | None  # None: no limit but the model's own
    min_response_chars: int
    extras: dict[str, Any] = field(default_factory=dict[str, Any])
    # a chapter's own word count, once regenerated with one (else the run's)
    words_per_chapter: int | None = None
    # replaces the model's own reasoning setting (from `extras`), and stays on another model
    reasoning: ReasoningEffort | None = None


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
class EditorSettings:
    """The chapter editor's model, instructions and context, snapshotted at run creation."""

    model_id: str
    instructions: str
    # pipeline steps whose outputs the editor sees, and how many earlier chapters
    context_steps: list[str]
    recent_chapters: int
    settings: StepSettings


@dataclass(frozen=True)
class StepEdit:
    """One targeted edit by the editor: `find` (verbatim, unique) becomes `replace`."""

    find: str
    replace: str
    reason: str


@dataclass(frozen=True)
class ProposedEdit:
    """An edit the editor proposed for a chapter in review, and what the user made of it."""

    edit: StepEdit
    # then applied, rejected, stale (no longer fitting), or redo (asked for again)
    status: EditStatus = "proposed"
    comment: str | None = None  # the author's, on an edit asked for again


@dataclass(frozen=True)
class StepVersion:
    """
    One output a step went through: the writer's, the editor's, or a revision on feedback.

    The step's promoted output is its latest version's. An editor version asked for in
    review has no output at first: the editor is working (`proposals` None), then its edits
    await the user's decision (`proposals`), which gives it its text and `edits`.
    """

    version: int
    source: VersionSource
    model_id: str
    output: str | None  # None while a feedback revision, or an editor's in review, is pending
    created_at: datetime
    feedback: str | None = None  # the user's message (feedback versions)
    prompt: str | None = None  # the rendered revise prompt sent for it (feedback versions)
    edits: list[StepEdit] = field(default_factory=list[StepEdit])
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    # an editor version in review: the edits it proposed, numbered from 1 (else None)
    proposals: list[ProposedEdit] | None = None
    # an editor version in review: the editor asked for (None: before the database kept it)
    editor: EditorSettings | None = None
    # a restore version brought back in review: the version it copies (see `lineage`)
    restored_from: int | None = None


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
    cache_read_tokens: int | None = None
    versions: list[StepVersion] = field(default_factory=list[StepVersion])
    # reopened to be written again (e.g. Redo Finalise), though it already has versions
    rewrite: bool = False
    # a chapter's own editor (from Step settings), else the story's
    editor: EditorSettings | None = None
    # accepted, once the editor's edits are decided (Accept with an editor)
    accepting: bool = False

    @property
    def pending(self) -> StepVersion | None:
        """Its latest version, while it has no text yet: a pending revision or editor pass."""
        if self.versions and self.versions[-1].output is None:
            return self.versions[-1]
        return None

    @property
    def pending_feedback(self) -> StepVersion | None:
        """The feedback version still waiting for its revision, if any."""
        pending = self.pending
        return pending if pending is not None and pending.source == "feedback" else None

    @property
    def pending_edits(self) -> StepVersion | None:
        """The editor version asked for in review, while it's working or awaits a decision."""
        pending = self.pending
        return pending if pending is not None and pending.source == "editor" else None

    @property
    def latest_text(self) -> str | None:
        """Its latest version's text (a pending one's is still to come), else its output."""
        texts = [v.output for v in self.versions if v.output is not None]
        return texts[-1] if texts else self.output

    @property
    def lineage(self) -> list[StepVersion]:
        """Its versions leading to its latest text (see `version_lineage`)."""
        return version_lineage(self.versions)


def version_lineage(versions: Sequence[StepVersion]) -> list[StepVersion]:
    """
    The versions leading to the latest: a version brought back stands for what came between.

    A restore with `restored_from` (Restore in review) is replaced by the lineage of the
    version it copies, so its feedback and drafting carry on from there; other restores (by
    Cancel, or the Revise tab) are versions of their own.
    """
    numbers = {v.version: i for i, v in enumerate(versions)}
    # by index: the lineage up to each version, as where it ends and, for each version in a
    # lineage, the one before it, so a restore takes its origin's in one step
    ends: list[int | None] = []
    before: dict[int, int | None] = {}
    end: int | None = None
    for i, version in enumerate(versions):
        origin = numbers.get(version.restored_from) if version.restored_from else None
        if version.source == "restore" and origin is not None and origin < i:
            end = ends[origin]
        else:
            before[i] = end
            end = i
        ends.append(end)
    lineage: list[StepVersion] = []
    while end is not None:
        lineage.append(versions[end])
        end = before[end]
    return lineage[::-1]


@dataclass(frozen=True)
class RevisionEdit:
    """An edit proposed for a step (a chapter, or a planning step), and what became of it."""

    number: int  # 1-based within its round
    step_index: int  # the step it edits
    edit: StepEdit
    status: EditStatus = "proposed"
    comment: str | None = None  # the author's, on an edit sent back to be redone


@dataclass(frozen=True)
class RevisionRound:
    """One Revise chat reply, or one editor pass, over a finished story or one paused for review."""

    round: int
    kind: RoundKind
    model_id: str
    status: RoundStatus
    created_at: datetime
    request: str | None = None  # the user's message (chat)
    reply: str | None = None  # the model's message (chat)
    error: str | None = None
    usage: Usage = Usage()
    edits: list[RevisionEdit] = field(default_factory=list[RevisionEdit])
    applied_at: datetime | None = None  # when its edits were applied (None if none were)
    reopened_from: int | None = None  # the round whose unapplied edits this one offers again
    # the steps a chat round may edit, by index; None: every chapter (rounds from before)
    targets: list[int] | None = None
    # its own reasoning effort and max_tokens; None: the default (0 max_tokens: no limit)
    reasoning: ReasoningEffort | None = None
    max_tokens: int | None = None


@dataclass(frozen=True)
class Finalise:
    """What a `type: title` step's reply gives: parsed, then stored on the run."""

    title: str
    teaser: str
    synopsis: str
    author_notes: str


@dataclass(frozen=True)
class PreviousStory:
    """
    The story a sequel follows, snapshotted when the sequel is created.

    The steps before the chapters see its full text; the chapters and later steps see a note
    and its last chapter, unless `writer_sees_all` gives the chapters the full text too.
    """

    title: str
    chapters: tuple[str, ...]  # a tuple: Gradio hashes it, holding it in a gr.State
    writer_sees_all: bool = False
    run_id: str | None = None  # the run it was taken from (None: unknown, from older sequels)
    # its outputs of `sequel.context_steps` (e.g. its character sketches), as (label, text)
    planning: tuple[tuple[str, str], ...] = ()


def new_genre_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True)
class Genre:
    """
    A genre in the catalogue (the Genres tab): what the New story form pre-fills.

    A run keeps its own copy of what it took from its genre (its id and name, and the
    background and guidance as edited on the New story form), so changing or deleting a genre
    leaves the runs written with it alone.
    """

    name: str
    """What the app calls it (the Genres tab, the New story form, the Workspace, the Library)."""
    context_name: str = ""
    """What the model is told the genre is (the prompts' {genre_name}); the Genres tab fills it."""
    background: str = ""
    """Pre-fills the background context, which goes before the story prompt."""
    guidance: dict[str, str] = field(default_factory=dict[str, str])
    """Prompt name -> guidance for that prompt's {genre_guidance} slot."""
    id: str = field(default_factory=new_genre_id)
    """A new one's is made here; saving a genre with an existing id saves over that one."""


@dataclass(frozen=True)
class NewRun:
    id: str
    # the defaults for steps without a model of their own: every step but the chapters, and
    # the chapters
    planner_model: str
    writer_model: str
    # the genre's name (the app's) and context name (the prompts' {genre_name}), and its
    # guidance (prompt name -> text) as the run uses it, edited on the form: copies, as is
    # `genre_id`, not references to the genre
    genre_name: str
    genre_context_name: str
    genre_guidance: dict[str, str]
    story_prompt: str
    settings: GenerationSettings
    background: str = ""
    mode: RunMode = "one-shot"
    editor: EditorSettings | None = None
    previous_story: PreviousStory | None = None  # a sequel's
    genre_id: str | None = None  # None: unknown (e.g. reused from a run from before genre ids)
    custom_title: str | None = None  # the user's own title (a sequel's, from the previous one)


@dataclass(frozen=True)
class RunRecord:
    id: str
    created_at: datetime
    updated_at: datetime
    planner_model: str  # the default for steps other than chapters
    writer_model: str  # the default for chapters
    genre_name: str  # the app's name for its genre
    genre_context_name: str  # the prompts' {genre_name} (for runs from before: `genre_name`)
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
    mode: RunMode = "one-shot"
    editor: EditorSettings | None = None  # None: chapters aren't edited
    previous_story: PreviousStory | None = None  # a sequel's
    copied_from: str | None = None  # the run this one is a copy of (Revise's Apply to a copy)
    genre_id: str | None = None  # its genre's (None: from before genres had ids)
    published_at: datetime | None = None  # when it was put in the Library (None: it isn't)
    # when a step last got new text (its latest version's; None: no versions)
    edited_at: datetime | None = None
    # when the story was first started, if before this run: a copy's (its original's)
    written_at: datetime | None = None
    # the user's own title, which the story goes by in place of Finalise's
    custom_title: str | None = None
    # written by the pipeline's `type: title` step, if it has one
    title: str | None = None
    teaser: str | None = None
    synopsis: str | None = None
    author_notes: str | None = None
