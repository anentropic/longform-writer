"""Records shared by the pipeline, persistence, export and UI layers."""

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from longform_writer.config import EditorStyle, GenerationSettings, ReasoningEffort

type RunStatus = Literal[
    "pending", "running", "awaiting_review", "completed", "failed", "cancelled", "interrupted"
]
type RunMode = Literal["one-shot", "interactive"]
# story_lore: the world as the chapters established it, for a series (a `type: story_lore`
# step); setting_lore: what the story adds to its setting's canon (`type: setting_lore`)
type StepKind = Literal["prompt", "chapter", "title", "story_lore", "setting_lore"]
# review: generated, waiting for the user to give feedback or accept it (interactive runs)
type StepStatus = Literal["pending", "review", "done"]
# revision: edits applied from the Revise chat; restore: the text from before a revision
# round, put back; manual: text the user wrote in the Edit tab
type VersionSource = Literal["writer", "editor", "feedback", "revision", "restore", "manual"]
# chat: a Revise chat reply; editor: an editor pass over chapters (Accept's, in review, too)
type RoundKind = Literal["chat", "editor"]
# working: model calls running; ready: edits await a decision; done: decided (or none proposed)
type RoundStatus = Literal["working", "ready", "done", "failed"]
# redo: sent back to be proposed again by whoever proposed it (with the author's comment)
type EditStatus = Literal["proposed", "applied", "rejected", "stale", "redo"]

ACTIVE_STATUSES: frozenset[RunStatus] = frozenset({"pending", "running"})


class Usage(NamedTuple):
    """Token usage of one or more model calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0  # the part of input_tokens served from the provider's cache


type TimingGroup = Literal["planning", "chapter", "other"]


@dataclass(frozen=True)
class TimingRow:
    """
    Successful writer requests' durations, for one group, model, reasoning and word count.

    A row of `Repository.request_timings`, for the `--timings` report. `group` is `planning`
    (prompt steps), `chapter` or `other` (Finalise, lore); `reasoning` is the
    `openrouter_reasoning` setting sent, as JSON (None: none sent); `words` is a chapter's
    target word count when it was requested (None: not known, or not a chapter).
    """

    group: TimingGroup
    model_id: str
    reasoning: str | None
    words: int | None
    requests: int
    total_ms: int
    min_ms: int
    max_ms: int


@dataclass(frozen=True)
class StepSettings:
    """Effective settings for one step, snapshotted at run creation."""

    temperature: float | None  # None: the model's (from `extras`), else the provider's
    min_p: float | None
    max_tokens: int | None  # None: no limit but the model's own
    min_response_chars: int
    extras: dict[str, Any] = field(default_factory=dict[str, Any])
    # a chapter's own word count, once regenerated with one (else the run's)
    words_per_chapter: int | None = None
    # replaces the model's own reasoning setting (from `extras`), and stays on another model
    reasoning: ReasoningEffort | None = None

    @property
    def sampling(self) -> str:
        """Its temperature and min_p as sent: its own, else the model's, else the provider's."""
        extra_body = cast("dict[str, Any]", self.extras.get("extra_body") or {})
        model_min_p = self.extras.get("min_p", extra_body.get("min_p"))
        return sampling_label(
            self.extras.get("temperature") if self.temperature is None else self.temperature,
            model_min_p if self.min_p is None else self.min_p,
        )


def sampling_label(temperature: object, min_p: object) -> str:
    """Temperature and min_p, None for the default (the model's, else the provider's)."""
    return (
        f"temperature {'default' if temperature is None else temperature} · "
        f"min_p {'default' if min_p is None else min_p}"
    )


@dataclass(frozen=True)
class RequestSettings:
    """
    The model and settings chosen for one request: a feedback revision, Regenerate, a round.

    `reasoning` is used as it is (None: the model's own); the others keep the default when
    None, and a `max_tokens` of 0 is no limit.
    """

    model_id: str
    reasoning: ReasoningEffort | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    min_p: float | None = None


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
    # standard: prompts/editor.md; deslop: prompts/editor_deslop.md, with deslop's scanner
    style: EditorStyle = "standard"


@dataclass(frozen=True)
class StepEdit:
    """One targeted edit by the editor: `find` (verbatim, unique) becomes `replace`."""

    find: str
    replace: str
    reason: str
    # a chapter title edit: `find` is the title it replaces ('' if untitled), not prose
    title: bool = False


@dataclass(frozen=True)
class ProposedEdit:
    """
    An edit the editor proposed for a chapter in review, and what the user made of it.

    From before schema 22, when an editor pass in review was a version's: now it's a round's.
    """

    edit: StepEdit
    # then applied, rejected, stale (no longer fitting), or redo (asked for again)
    status: EditStatus = "proposed"
    comment: str | None = None  # the author's, on an edit asked for again


@dataclass(frozen=True)
class StepVersion:
    """
    One output a step went through: the writer's, the editor's, or a revision on feedback.

    The step's promoted output is its latest version's. A feedback version has no output
    until its revision is written. Editor versions decided in review before schema 22 keep
    what they proposed (`proposals`) and the editor asked for (`editor`); since, an editor
    pass is a round (`RevisionRound`), its applied edits a version.
    """

    version: int
    source: VersionSource
    model_id: str
    output: str | None  # None while a feedback revision is pending
    created_at: datetime
    feedback: str | None = None  # the user's message (feedback versions)
    prompt: str | None = None  # the rendered revise prompt sent for it (feedback versions)
    edits: list[StepEdit] = field(default_factory=list[StepEdit])
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    # an editor version decided in review before schema 22: the edits it proposed, numbered
    # from 1 (else None), and the editor asked for
    proposals: list[ProposedEdit] | None = None
    editor: EditorSettings | None = None
    # a restore version brought back in review: the version it copies (see `lineage`)
    restored_from: int | None = None
    provider: str | None = None  # the one OpenRouter routed its request to
    chapter_title: str | None = None  # a chapter version's title, separate from its prose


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
    # pauses for review whatever the run's mode, every time (an attached story's Setting lore)
    review_required: bool = False
    # a chapter's own editor (from Step settings), else the story's
    editor: EditorSettings | None = None
    # in review: accepted once the editor's round on it is decided (Accept with an editor)
    accepting: bool = False
    # the accepted chapter title (None: untitled); drafts have theirs on their version
    chapter_title: str | None = None

    @property
    def display_title(self) -> str | None:
        """The chapter title to present: the accepted one, or the latest draft in progress."""
        if self.status == "done":
            return self.chapter_title
        return self.versions[-1].chapter_title if self.versions else self.chapter_title

    @property
    def pending(self) -> StepVersion | None:
        """Its latest version, while it has no text yet: a revision on feedback, pending."""
        if self.versions and self.versions[-1].output is None:
            return self.versions[-1]
        return None

    @property
    def pending_feedback(self) -> StepVersion | None:
        """The feedback version still waiting for its revision, if any."""
        pending = self.pending
        return pending if pending is not None and pending.source == "feedback" else None

    @property
    def latest_text(self) -> str | None:
        """Its latest version's text (a pending one's is still to come), else its output."""
        texts = [v.output for v in self.versions if v.output is not None]
        return texts[-1] if texts else self.output

    @property
    def text_changes(self) -> list[StepVersion]:
        """
        Its versions but those that only retitled it (the same text as before, a new title).

        A retitle doesn't make the steps written from it stale: their text still follows.
        """
        changes: list[StepVersion] = []
        last: StepVersion | None = None
        for v in self.versions:
            if v.output is None:
                changes.append(v)
                continue
            if not (last and v.output == last.output and v.chapter_title != last.chapter_title):
                changes.append(v)
            last = v
        return changes

    @property
    def lineage(self) -> list[StepVersion]:
        """Its versions leading to its latest text (see `version_lineage`)."""
        return version_lineage(self.versions)

    @property
    def text_origin(self) -> StepVersion | None:
        """The version that wrote its latest text (see `text_origin`)."""
        return text_origin(self.versions)

    @property
    def text_model(self) -> str:
        """
        The model that wrote its latest text (`text_origin`'s), else the step's own.

        Not simply the step's model, which Step settings or Regenerate may have switched since;
        the step's only for text from before versions, or only edits and restores.
        """
        origin = self.text_origin
        return origin.model_id if origin is not None else self.step.model_id


def version_lineage(versions: Sequence[StepVersion]) -> list[StepVersion]:
    """
    The versions leading to the latest: a version brought back stands for what came between.

    A restore with `restored_from` (Restore in review) is replaced by the lineage of the
    version it copies, so its feedback and drafting carry on from there; other restores (by
    Cancel, or Restore to before this round) are versions of their own.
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


def text_origin(versions: Sequence[StepVersion]) -> StepVersion | None:
    """
    The writer or feedback version that wrote the latest text (its lineage's), if any.

    Edits after it don't change who wrote it. A restore with no origin in the lineage (Cancel
    review's, Restore to before a round's) puts back an earlier text, so it stands for the
    latest earlier version with that text, not for the drafts it undid. None: text from before
    versions, or only edits and restores.
    """
    lineage = version_lineage(versions)
    i = len(lineage) - 1
    while i >= 0:
        version = lineage[i]
        if version.output is None:  # feedback waiting for its revision: no text yet
            pass
        elif version.source in ("writer", "feedback"):
            return version
        elif version.source == "restore":
            origin = next(
                (j for j in range(i - 1, -1, -1) if lineage[j].output == version.output), None
            )
            if origin is not None:
                i = origin
                continue
        i -= 1
    return None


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
    """
    One Revise chat reply, or one editor pass, proposing edits to a story's written steps.

    A round may edit done steps and the step in review (its latest version), in a story
    finished or paused. Its settings are its own: None keeps the default (each chapter
    editor's, for an editor pass), a max_tokens of 0 is no limit.
    """

    round: int
    kind: RoundKind
    model_id: str
    status: RoundStatus
    created_at: datetime
    # the user's message (chat), or note for the editor; a redo round's request for its edits
    request: str | None = None
    reply: str | None = None  # the model's message (chat)
    error: str | None = None
    usage: Usage = Usage()
    edits: list[RevisionEdit] = field(default_factory=list[RevisionEdit])
    applied_at: datetime | None = None  # when its edits were applied (None if none were)
    reopened_from: int | None = None  # the round whose unapplied edits this one offers again
    # the steps it may edit (an editor pass: the chapters it goes over), by index; None:
    # every chapter (rounds from before)
    targets: list[int] | None = None
    reasoning: ReasoningEffort | None = None
    max_tokens: int | None = None
    provider: str | None = None  # the ones OpenRouter routed its requests to, joined
    temperature: float | None = None
    min_p: float | None = None
    # the round whose edits sent back to redo this one asks for again (an editor pass's: each
    # chapter's editor is asked for its own)
    redo_of: int | None = None
    # an editor pass's style (None: each chapter's editor's own)
    editor_style: EditorStyle | None = None
    # failed with an HTTP error Retry can repeat (not a refusal or other failure)
    retryable: bool = False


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
    # when `writer_sees_all` was changed mid-story (Step settings), and to what, in order
    changes: tuple[tuple[datetime, bool], ...] = ()
    # each chapter's title, aligned with `chapters` (empty for older sequels, or untitled)
    chapter_titles: tuple[str | None, ...] = ()

    def title_of(self, index: int) -> str | None:
        """The title of its chapter `index` (0-based), if it had one."""
        return self.chapter_titles[index] if index < len(self.chapter_titles) else None

    def sees_all_at(self, when: datetime) -> bool:
        """`writer_sees_all` as it was at `when`: what a chapter written then saw."""
        sees_all = not self.changes[0][1] if self.changes else self.writer_sees_all
        for at, changed_to in self.changes:
            if at > when:
                break
            sees_all = changed_to
        return sees_all


@dataclass(frozen=True)
class GlossaryTerm:
    """A term from a lore folder's glossary, with the other names it goes by."""

    name: str
    aliases: tuple[str, ...]
    definition: str


@dataclass(frozen=True)
class Lore:
    """
    A setting's lore: a folder of markdown, snapshotted when the run is created.

    The steps before the chapters read it in full (among them the `type: lore` step, which
    writes the story's lore brief from it); the chapters and later steps see a note instead.
    The glossary's entries go to the chapter editor for the terms each chapter uses. A
    story added to a setting once written reads its lore only in the lore steps run then.
    """

    path: str  # the folder it was read from
    files: tuple[tuple[str, str], ...]  # (path within the folder, text), in path order
    glossary: tuple[GlossaryTerm, ...] = ()
    name: str = ""  # its setting's (older runs: as config.yaml's `lore` list named it)
    setting_id: str | None = None  # the setting it was read from (None: older runs)
    # added to the setting after the story was written: only the lore steps then read it
    attached: bool = False
    # the setting's stories (run ids) whose additions it read, and those it left out (None:
    # older runs, or older lore)
    additions: tuple[str, ...] | None = None
    left_out: tuple[str, ...] = ()


def new_setting_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True)
class Setting:
    """
    A world stories are set in (the Lore tab): its canon, and what its stories add to it.

    A story in it reads, when it starts, the canon (the folder's markdown and `canon`) and
    the setting lore of the setting's other stories (`SettingAddition`), as its `Lore`.
    """

    name: str
    folder: str = ""
    """A folder of markdown (relative: to config.yaml's folder); empty: none."""
    glossary: str | None = None
    """The glossary's path within the folder (see `lore.parse_glossary`)."""
    canon: str = ""
    """Canon written in the Lore tab, read with the folder's (or on its own)."""
    id: str = field(default_factory=new_setting_id)


@dataclass(frozen=True)
class SettingAddition:
    """What a story in a setting added to it: its `type: setting_lore` step's output."""

    run_id: str
    title: str
    text: str
    included: bool  # read by the setting's new stories (a copy's starts excluded)
    created_at: datetime
    step_index: int = 0
    step_status: StepStatus = "done"


@dataclass(frozen=True)
class PendingSettingLore:
    """A story's Setting lore draft waiting in review before it becomes an addition."""

    run_id: str
    title: str
    step_index: int
    text: str
    accepted: bool  # this is a re-review of an addition the setting already reads


@dataclass(frozen=True)
class SettingLoreEdit:
    """An agreed revision to an earlier addition, applied when a draft is accepted."""

    run_id: str
    step_index: int
    expected: str
    output: str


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
    # the defaults for steps without a model of their own: the planning steps, and the
    # chapters, Finalise and the lore steps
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
    lore: Lore | None = None
    custom_title: str | None = None  # the user's own title (a sequel's, from the previous one)


@dataclass(frozen=True)
class RunRecord:
    id: str
    created_at: datetime
    updated_at: datetime
    planner_model: str  # the default for the planning steps
    writer_model: str  # the default for the chapters, Finalise and the lore steps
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
    lore: Lore | None = None  # the setting's, read in full by the planning steps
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
    # failed with an HTTP error Retry can repeat (not a refusal or other failure)
    retryable: bool = False
