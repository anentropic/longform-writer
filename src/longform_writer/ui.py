"""Gradio web UI: start, browse, monitor and download runs, read the Library, edit genres."""

import difflib
import hashlib
import html
import queue
import re
import threading
import uuid
from collections import Counter
from collections.abc import Iterator  # noqa: TC003 (Gradio reads a handler's annotations)
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import gradio as gr
import gradio.themes as gr_themes
from pydantic import ValidationError

from longform_writer.chapters import normalize_title, record_label
from longform_writer.config import EDITOR_STYLES, REASONING_EFFORTS, GenerationSettings
from longform_writer.domain import (
    ACTIVE_STATUSES,
    Finalise,
    Genre,
    NewRun,
    PreviousStory,
    RequestSettings,
    RunMode,
    Setting,
    new_genre_id,
    new_setting_id,
    sampling_label,
    text_origin,
)
from longform_writer.export import (
    FORK_MARK,
    SEQUEL_MARK,
    delete_exports,
    edits_markdown,
    marked_title,
    models_used,
    planning_markdown,
    planning_overview_markdown,
    planning_step_markdown,
    planning_steps,
    revisions_markdown,
    story_markdown,
    story_title,
    summary_markdown,
    write_exports,
)
from longform_writer.llm import reasoning_label
from longform_writer.lore import (
    EmptyLoreFolder,
    LoreError,
    contradictions,
    has_glossary,
    load_setting,
    lore_paths,
    lore_tab_clash,
    read_additions,
    setting_folder,
    tokens_label,
    with_chosen,
    without_contradictions,
)
from longform_writer.pipeline import (
    LORE_KINDS,
    TEASER_MAX_CHARS,
    TOKENS_PER_WORD,
    StepFailedError,
    changed_since_draft,
    chapter_editor,
    chapter_max_tokens,
    editor_to_run,
    format_finalise,
    needs_writing,
    parse_finalise,
    plan_completion,
    plan_editor,
    plan_steps,
    promote,
    requested_settings,
    revise_prompt,
    reword_prompt,
    story_lore,
    untitled_chapters,
    with_attached_lore,
)
from longform_writer.pipeline import (
    backfill_titles as run_backfill_titles,
)
from longform_writer.prompts import (
    EDITOR_DESLOP_PROMPT,
    EDITOR_PROMPT,
    GUIDANCE_SLOT,
    REVISE_STORY_PROMPT,
    STORY_LORE_HEADING,
    has_guidance_slot,
)
from longform_writer.publish import PublishError, publish_library
from longform_writer.reader import location_of, page_html
from longform_writer.revise import (
    REVISABLE_STATUSES,
    accept_if_decided,
    apply_decisions,
    apply_to_copy,
    copy_story,
    default_targets,
    edit_fit,
    edit_summary,
    editor_pass,
    parts_label,
    reopen_round,
    restore_before_round,
    retry_round,
    revise_max_tokens,
    revise_story,
    stale_after_chapters,
    start_redo,
    target_choices,
    text_as_of,
)
from longform_writer.setting_review import (
    RESOLUTION_CUSTOM,
    RESOLUTION_EXISTING,
    RESOLUTION_LEAVE,
    RESOLUTION_NEW,
    ConflictDecision,
    EntryDecision,
    SettingLoreEntry,
    decide_review,
    review_lore,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
    from datetime import datetime

    from longform_writer.config import EditorStyle, PipelineStep, ReasoningEffort, Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import (
        EditorSettings,
        EditStatus,
        PendingSettingLore,
        PlannedStep,
        RevisionEdit,
        RevisionRound,
        RunRecord,
        SettingAddition,
        StepEdit,
        StepRecord,
        StepSettings,
        StepVersion,
        VersionSource,
    )
    from longform_writer.jobs import JobManager
    from longform_writer.llm import ModelFactory

DEFAULT_CHOICE = "(default)"
# the Write tab's requests: edits to decide on, from the chat or the editor, or the whole step
# written again, on the message (revising it) or from its prompt alone
SUGGEST_EDITS = "Suggest edits"
REWRITE = "Rewrite"
EDITOR = "Editor"
REGENERATE = "Regenerate"
WORK_ACTIONS = [SUGGEST_EDITS, EDITOR, REWRITE, REGENERATE]
# chosen as two kinds, each with a switch: edits (the editor's instructions, or the chat's), or
# the step written again (from its current text on the message, or from its prompt alone)
WORK_KINDS = [SUGGEST_EDITS, REWRITE]
# reasoning dropdowns: the effort levels, after DEFAULT_CHOICE (each model's own, config.yaml's)
REASONING_CHOICES = [DEFAULT_CHOICE, *REASONING_EFFORTS]
SAMPLING_INFO = "Empty or 0: each model's own (config.yaml), else its provider's default"
KEEP_SAMPLING_INFO = "Empty or 0: each step's own"
REASONING_INFO = (
    f"{DEFAULT_CHOICE} = the model's own (config.yaml). none: off, where the model allows it. "
    "A model takes only the efforts listed for it in config.yaml. Reasoning tokens count "
    "towards max tokens"
)
EDITOR_STYLE_INFO = (
    "standard: prompts/editor.md. deslop: prompts/editor_deslop.md, given a scan of each "
    "chapter for the fingerprints of model prose (deslop's scanner), its edits scanned again"
)
REFRESH_SECONDS = 3
# when the review chat changes, scroll its latest reply's top into view (not the chat's
# bottom, where a long reply ends), once per new reply: refreshes re-send the same chat
SCROLL_TO_LATEST_REPLY = """
() => setTimeout(() => {
  const log = document.querySelector("#review-chat .bubble-wrap");
  const rows = log ? log.querySelectorAll(".message-row.bot-row") : [];
  const last = rows[rows.length - 1];
  if (!last) return;
  const key = rows.length + ":" + last.textContent.slice(0, 200);
  if (log.dataset.scrolledTo === key) return;
  log.dataset.scrolledTo = key;
  // clear of the chat's label, which floats over its top
  log.scrollTop += last.getBoundingClientRect().top - log.getBoundingClientRect().top - 32;
}, 100)
"""

RUN_HEADERS = ["", "", "Created", "Status", "Progress", "Title", "Genre", "Model(s)", "Prompt"]
# clicking this column copies the run's parameters to the New story form
REUSE_COLUMN = 0
REUSE_LABEL = "↩ Reuse"
# clicking this one does too, but with the run's synopsis and author's notes as background
SEQUEL_COLUMN = 1
SEQUEL_LABEL = "➕ Sequel"
STEP_HEADERS = [
    "#",
    "Step",
    "Model",
    "Status",
    "Attempts",
    "In tokens",
    "Cached",
    "Provider",
    "Out tokens",
    "Seconds",
    "Versions",
    "Retry reasons",
]
MODE_CHOICES: list[tuple[str, RunMode]] = [("One-shot", "one-shot"), ("Interactive", "interactive")]

# Gradio 6 takes custom CSS at launch(); see cli.main. Edit style.css to restyle, or
# shared.css for what the published Library shares with the app (publish.site_css)
CSS = "\n".join(
    (Path(__file__).parent / name).read_text(encoding="utf-8")
    for name in ("shared.css", "style.css")
)
# and scripts in the page head: the Story tab's chapter links
_NAV_JS = (Path(__file__).parent / "chapter_nav.js").read_text(encoding="utf-8")
HEAD = f"<script>{_NAV_JS}</script>"
# the Library tab's reader, run by its gr.HTML
_READER_JS = (Path(__file__).parent / "reader.js").read_text(encoding="utf-8")
# marks a published story's title in the Workspace's list
PUBLISHED_MARK = "📖"
# the New story form's genre choice for the genre ↩ Reuse or ➕ Sequel carried over
STORY_GENRE = "(the story's)"


class StoryGenre(NamedTuple):
    """
    A story's genre, carried over to the New story form by ↩ Reuse or ➕ Sequel.

    The story's own copy (`RunRecord.genre_id`, `genre_name`, `genre_context_name`,
    `genre_guidance`), so the new story gets the same, whatever has happened to the genre since.
    """

    id: str | None
    name: str
    context_name: str
    guidance: tuple[tuple[str, str], ...]  # a tuple: it's held in a gr.State


class LoadedEdit(NamedTuple):
    """What the Edit tab's chosen step held when loaded, to save over (in a gr.State)."""

    step_index: int
    text: str
    fields: bool  # Finalise's text, shown in its own fields
    chapter_title: str | None = None  # the chapter's title when opened (None: untitled)


_KEEP_CHAPTER_TITLE: Any = object()


def builtin_themes() -> dict[str, type[gr_themes.Base]]:
    """Gradio's built-in themes by lowercase name (e.g. `soft`, `ocean`, `citrus`)."""
    themes: dict[str, type[gr_themes.Base]] = {}
    for name in dir(gr_themes):
        attr = getattr(gr_themes, name)
        if isinstance(attr, type) and issubclass(attr, gr_themes.Base):
            themes[name.lower()] = attr
    return themes


def resolve_theme(name: str | None) -> gr_themes.Base | str | None:
    """Turn the config's theme name into what `launch(theme=...)` expects."""
    if name is None or not name.strip():
        return None  # Gradio's default
    themes = builtin_themes()
    if name.strip().lower() in themes:
        return themes[name.strip().lower()]()
    if "/" in name:
        return name.strip()  # a Hugging Face Hub theme, fetched by Gradio at launch
    raise ValueError(
        f"Unknown theme {name!r}: use one of {', '.join(sorted(themes))}, "
        "or a Hub theme like 'owner/name'"
    )


# the New story form's Setting choice of none
NO_SETTING = "none"

_STATUS_ICONS = {
    "pending": "⏳",
    "running": "✍️",
    "awaiting_review": "💬",
    "completed": "✅",
    "failed": "❌",
    "cancelled": "⏹️",
    "interrupted": "⚠️",
}


def build_app(workspace: Workspace, repo: Repository, jobs: JobManager) -> gr.Blocks:
    config = workspace.config
    pipeline = config.steps
    # the lore brief's steps, which list the plan's contradictions with the lore
    brief_names = {s.name for s in pipeline if s.config.type == "lore"}
    plan_names = config.editor.context_steps
    model_choices = list(config.models)
    guidance_slots = _guidance_slots(workspace)
    genres = repo.list_genres()
    # genre dropdowns' choices: (name, id)
    genre_choices = _genre_choices(genres)
    # the New story form starts with the first genre's text (refreshed on load: see load_genres)
    first_genre = genres[0] if genres else Genre("")
    settings = repo.list_settings()  # refreshed on load too: see load_settings
    gen = config.run_defaults
    # export files are served by URL, so writing and deleting them must not interleave
    exports_lock = threading.Lock()
    # review and revise actions check the run's state, then act on it: one at a time, so
    # e.g. a concurrent accept can't promote a step that feedback was just queued on, or two
    # sends both start a revision round
    review_lock = threading.Lock()

    def reader_page(location: str) -> str:
        """The Library reader's page at `location`, for reader.js."""
        return page_html(repo, location)

    with gr.Blocks(title="Longform Writer") as app:
        selected_run = gr.State(None)
        table_run_ids = gr.State([])
        fingerprint = gr.State("")

        with gr.Tabs() as tabs:
            with gr.Tab("New story", id="new"), gr.Row():
                with gr.Column(scale=3):
                    with gr.Group():
                        with gr.Row():
                            planner_model = gr.Dropdown(
                                model_choices,
                                value=config.planner_model,
                                allow_custom_value=True,
                                label="Planner model",
                                info="The planning steps: every step but the chapters, "
                                "Finalise and the lore steps",
                            )
                            writer_model = gr.Dropdown(
                                model_choices,
                                value=config.writer_model,
                                allow_custom_value=True,
                                label="Writer model",
                                info="The chapters, Finalise and the lore steps after them",
                            )
                        with gr.Row():
                            planner_reasoning = gr.Dropdown(
                                REASONING_CHOICES,
                                value=gen.planner_reasoning or DEFAULT_CHOICE,
                                label="Planner reasoning",
                                info=REASONING_INFO,
                            )
                            writer_reasoning = gr.Dropdown(
                                REASONING_CHOICES,
                                value=gen.writer_reasoning or DEFAULT_CHOICE,
                                label="Writer reasoning",
                                info=REASONING_INFO,
                            )
                        with gr.Row():
                            words_per_chapter = gr.Number(
                                gen.words_per_chapter,
                                precision=0,
                                minimum=50,
                                label="Words per chapter",
                                info="A target written into the prompts as a hint to the "
                                "model, not enforced",
                            )
                            max_tokens = gr.Number(
                                gen.max_tokens,
                                precision=0,
                                minimum=0,
                                label="Max tokens per response",
                                info="0: no limit but the model's. At least; chapters get "
                                f"{TOKENS_PER_WORD} per word if that's more",
                            )
                    genre = gr.Dropdown(
                        genre_choices,
                        value=genres[0].id if genres else None,
                        label="Genre",
                        info="Add and edit genres in the Genres tab",
                    )
                    background = gr.Textbox(
                        first_genre.background,
                        lines=4,
                        max_lines=20,
                        label="Background context",
                        info="Optional. Added to the brainstorm prompt, before the story prompt",
                    )
                    # a sequel's previous story (a PreviousStory), snapshotted by ➕ Sequel
                    sequel_source = gr.State(None)
                    # a StoryGenre, carried over by ↩ Reuse or ➕ Sequel (the STORY_GENRE choice)
                    story_genre = gr.State(None)
                    # what the form last filled in from a genre: (background, *guidance), so
                    # change_genre still tells it from the user's text once the genre has
                    # been edited or deleted
                    genre_prefill = gr.State(_prefill(first_genre, guidance_slots))
                    with gr.Column(visible=False) as sequel_box:
                        sequel_note = gr.Markdown()
                        writer_sees_all = gr.Checkbox(
                            value=False,
                            label="Writer sees the full previous story",
                            info="Off: only the planning steps read it in full; the chapters "
                            "get the background above and its last chapter. On: every chapter "
                            "re-reads it too (more input tokens, and the writer may echo it)",
                        )
                        not_sequel_btn = gr.Button("Not a sequel", size="sm")
                    lore_choice = gr.Dropdown(
                        _setting_choices(settings),
                        value=NO_SETTING,
                        label="Setting",
                        info="Its lore (from the Lore tab), with what its other stories added: "
                        "the planning steps read all of it, and write a lore brief from it that "
                        "the chapters work from",
                        visible=bool(settings),
                    )
                    lore_stories = gr.CheckboxGroup(
                        [],
                        value=[],
                        label="What its stories added, read by this one",
                        info="Ticked as in the Lore tab: untick a story to leave it out of this "
                        "one, or tick one left out there",
                        visible=False,
                    )
                    # the setting `lore_stories` was filled in for (by Reuse, to keep its ticks)
                    stories_for = gr.State(None)
                    # the stories it listed: one added since keeps the Lore tab's tick
                    stories_listed = gr.State([])
                    lore_info = gr.Markdown()
                    story_prompt = gr.Textbox(lines=6, label="Story prompt")
                    n_chapters = gr.Slider(2, 30, value=gen.n_chapters, step=1, label="Chapters")
                    with gr.Accordion("Per-step models", open=False):
                        step_models = [
                            gr.Dropdown(
                                [DEFAULT_CHOICE, *model_choices],
                                value=DEFAULT_CHOICE,
                                allow_custom_value=True,
                                label=_step_row_label(step),
                                info=_default_model_info(
                                    step, config.planner_model, config.writer_model
                                ),
                            )
                            for step in pipeline
                        ]
                        reset_models = gr.Button("Reset all to default", size="sm")
                    with gr.Accordion("Editor", open=False):
                        use_editor = gr.Checkbox(
                            value=False,
                            label="Edit each chapter",
                            info="An editor model makes targeted fixes to each chapter "
                            "(continuity, AI-isms) before the story continues",
                        )
                        editor_model = gr.Dropdown(
                            [DEFAULT_CHOICE, *model_choices],
                            value=config.editor.model or DEFAULT_CHOICE,
                            allow_custom_value=True,
                            label="Editor model",
                            info=f"{DEFAULT_CHOICE} = the writer model",
                        )
                        editor_reasoning = gr.Dropdown(
                            REASONING_CHOICES,
                            value=config.editor.reasoning or DEFAULT_CHOICE,
                            label="Editor reasoning",
                            info=REASONING_INFO,
                        )
                        editor_max_tokens = gr.Number(
                            config.editor.max_tokens,
                            precision=0,
                            minimum=0,
                            label="Editor max tokens per reply",
                            info="0: no limit but the model's. The editor's own, not the story's",
                        )
                        editor_style = gr.Radio(
                            list(EDITOR_STYLES),
                            value=config.editor.style,
                            label="Editor style",
                            info=EDITOR_STYLE_INFO,
                        )
                    with gr.Accordion("Advanced", open=False):
                        temperature = gr.Number(
                            gen.temperature,
                            minimum=0,
                            maximum=2,
                            step=0.05,
                            label="Temperature",
                            info=SAMPLING_INFO,
                        )
                        min_p = gr.Number(
                            gen.min_p,
                            minimum=0,
                            maximum=1,
                            step=0.01,
                            label="min_p",
                            info=SAMPLING_INFO,
                        )
                    mode = gr.Radio(
                        MODE_CHOICES,
                        value="one-shot",
                        label="Mode",
                        info="Interactive pauses after every step so you can give feedback "
                        "and accept the result before it continues",
                    )
                    generate = gr.Button("Generate", variant="primary")
                with gr.Column(scale=2):
                    gr.Markdown(
                        "### Genre guidance\n\nAdded to each step's prompt. Pre-filled from "
                        "the genre (Genres tab); edit freely, or clear a box to skip it."
                    )
                    guidance_boxes = [
                        gr.Textbox(
                            first_genre.guidance.get(prompt_name, ""),
                            lines=2,
                            max_lines=12,
                            label=label,
                        )
                        for prompt_name, label in guidance_slots
                    ]

            with gr.Tab("Workspace", id="workspace"):
                refresh = gr.Button("Refresh", size="sm")
                runs_table = gr.Dataframe(
                    headers=RUN_HEADERS, interactive=False, wrap=True, max_height=320
                )
                with gr.Column(visible=False) as detail:
                    run_header = gr.Markdown()
                    # the user's own title, loaded on choosing a run (not by `render`, which
                    # would replace what's being typed)
                    with gr.Row(equal_height=True):
                        title_box = gr.Textbox(
                            label="Title",
                            placeholder="Finalise's title",
                            info="Your own title for the story, which Finalise's doesn't "
                            "replace. Empty: the one Finalise gives it",
                            max_lines=1,
                            scale=4,
                        )
                        save_title_btn = gr.Button("Save title", scale=1)
                    # the whole story: its downloads, the Library, and deleting it
                    with gr.Row(equal_height=True):
                        story_dl = gr.DownloadButton("Story (.md)", visible=False)
                        planning_dl = gr.DownloadButton("Planning (.md)", visible=False)
                        bundle_dl = gr.DownloadButton("Bundle (.zip)", visible=False)
                        published = gr.Checkbox(
                            value=False,
                            label="Published",
                            info=f"In the Library tab (marked {PUBLISHED_MARK} in the list)",
                        )
                        copy_story_btn = gr.Button("Copy")
                        fill_titles_btn = gr.Button("Backfill titles")
                        delete_btn = gr.Button("Delete", visible=False)
                        confirm_delete_btn = gr.Button(
                            "Confirm delete", variant="stop", visible=False
                        )
                    with gr.Tabs():
                        # writing the story: carrying on, and every way of reworking its steps
                        with gr.Tab("Write"):
                            with gr.Row():
                                continue_btn = gr.Button(
                                    "Continue", variant="primary", visible=False
                                )
                                stop_btn = gr.Button("Stop", variant="stop", visible=False)
                                retry_btn = gr.Button("Retry", variant="primary", visible=False)
                            work_header = gr.Markdown()
                            work_chat = gr.Chatbot(
                                label="Conversation",
                                elem_id="review-chat",
                                autoscroll=False,  # SCROLL_TO_LATEST_REPLY instead
                                height=600,
                                feedback_options=None,
                                group_consecutive_messages=False,
                            )
                            # the step in review's way on, first; Next: what Accept writes
                            with gr.Row(elem_classes="review-actions") as review_actions:
                                with gr.Column(min_width=0, elem_classes="accept-col"):
                                    accept_btn = gr.Button("Accept & continue", variant="primary")
                                    accept_next = gr.Markdown(elem_classes="accept-next")
                                accept_finish_btn = gr.Button("Accept & finish one-shot")
                                cancel_review_btn = gr.Button("Cancel review")
                            # "run_id:round" while a round's edits await a decision; the
                            # cards below are rebuilt only when it changes, keeping ticks
                            proposal_key = gr.State(None)
                            ticked = gr.State([])
                            # edits to ask for again, by number, with the author's comment
                            to_redo = gr.State({})

                            # the cards and their buttons: hidden by style.css while empty, so
                            # they leave no gap
                            with gr.Column(elem_classes="edit-cards"):

                                @gr.render(inputs=proposal_key, triggers=[proposal_key.change])  # ty: ignore[dynamic-function-decorator-return] -- gradio leaves render untyped
                                def proposed_edits(key: str | None) -> None:
                                    if key:
                                        _edit_cards(repo, key, ticked, to_redo)

                                with gr.Row():
                                    apply_btn = gr.Button(
                                        "Apply ticked", variant="primary", visible=False
                                    )
                                    copy_btn = gr.Button("Apply ticked to a copy", visible=False)
                                    reject_btn = gr.Button("Reject all", visible=False)
                            # "run_id:step" of the step in review ('-': none): the steps and
                            # the request's settings are chosen afresh when it changes
                            work_focus = gr.State(None)
                            # a request: what to do, to which steps, and with what
                            # the request chosen (one of WORK_ACTIONS), from the kind and
                            # its switch below
                            work_action = gr.State(SUGGEST_EDITS)
                            # what it works on, then the message, then what to do with it
                            with gr.Group():
                                # the contradictions the story's lore steps found, and a button
                                # filling the request below from them, for the chapters
                                with gr.Accordion(
                                    "Contradictions with the lore", open=False, visible=False
                                ) as contradictions_view:
                                    contradictions_text = gr.Markdown()
                                    contradictions_btn = gr.Button(
                                        "Fill in a request to fix them", size="sm"
                                    )
                                work_steps = gr.Dropdown(
                                    [],
                                    value=[],
                                    multiselect=True,
                                    label="Steps",
                                    info="What it works on: the step in review, unless you "
                                    "choose others",
                                )
                                # its value, for refreshes: a server restart leaves an open
                                # tab's choices empty server-side, failing every event that
                                # takes the dropdown until a refresh puts them back
                                work_chosen = gr.State([])
                                work_box = _message_box(
                                    SUGGEST_EDITS, lines=3, max_lines=12, elem_id="work-message"
                                )
                                with gr.Row(equal_height=True):
                                    work_kind = gr.Radio(
                                        WORK_KINDS, value=SUGGEST_EDITS, label="Action", scale=1
                                    )
                                    # each kind's switch; the other kind's is greyed out
                                    work_with_editor = gr.Checkbox(
                                        value=False,
                                        elem_classes="work-switch",
                                        label="Suggest edits with the editor's instructions",
                                        info="prompts/editor.md, on chapters only. Your "
                                        "message becomes an optional note",
                                        scale=2,
                                    )
                                    work_editor_style = gr.Dropdown(
                                        [DEFAULT_CHOICE, *EDITOR_STYLES],
                                        value=DEFAULT_CHOICE,
                                        label="Editor style",
                                        info=f"With the editor's instructions. {DEFAULT_CHOICE}: "
                                        "each chapter's editor's own; deslop: "
                                        "prompts/editor_deslop.md, with a scan of each chapter",
                                        scale=1,
                                    )
                                    work_from_text = gr.Checkbox(
                                        value=True,
                                        elem_classes="work-switch",
                                        interactive=False,
                                        label="Rewrite from the current text",
                                        info="Off: Regenerate from the step's prompt alone, "
                                        "without your message",
                                        scale=2,
                                    )
                                with gr.Row(equal_height=True):
                                    work_model = gr.Dropdown(
                                        model_choices,
                                        allow_custom_value=True,
                                        label="Model",
                                        scale=2,
                                    )
                                    work_reasoning = gr.Dropdown(
                                        REASONING_CHOICES,
                                        value=DEFAULT_CHOICE,
                                        label="Reasoning",
                                        info=f"{DEFAULT_CHOICE}: the model's own",
                                    )
                                    work_max_tokens = gr.Number(
                                        None,
                                        precision=0,
                                        minimum=0,
                                        label="Max tokens",
                                        info="Per reply, reasoning included. 0: no limit",
                                    )
                                    work_temperature = gr.Number(
                                        None, minimum=0, maximum=2, step=0.05, label="Temperature"
                                    )
                                    work_min_p = gr.Number(
                                        None, minimum=0, maximum=1, step=0.01, label="min_p"
                                    )
                                    send_btn = gr.Button("Send", variant="primary", scale=1)
                                work_note = gr.Markdown()
                            with gr.Group(), gr.Row(equal_height=True):
                                restore_choice = gr.Dropdown(
                                    [],
                                    value=None,
                                    label="Restore version",
                                    info="Of the step in review, or the one step chosen (which "
                                    "goes back in review): brings an earlier version back as "
                                    "the latest, with its feedback and model. Empty: the one "
                                    "before",
                                    scale=3,
                                )
                                restore_version_btn = gr.Button("Restore", scale=1)
                            # settings saved for when steps are next written: nothing is written now
                            with gr.Accordion(
                                "Step settings", open=False, visible=False
                            ) as settings_panel:
                                with gr.Row(equal_height=True):
                                    settings_steps = gr.Dropdown(
                                        [],
                                        value=None,
                                        label="Steps",
                                        info="Saved for when they're written; the step in "
                                        "review's start its requests' settings. With chapters, "
                                        "the editor's boxes show too",
                                        scale=2,
                                    )
                                    settings_model = gr.Dropdown(
                                        model_choices,
                                        value=None,
                                        allow_custom_value=True,
                                        label="Model",
                                        info="Empty: each step keeps its own",
                                        scale=2,
                                    )
                                settings_note = gr.Markdown()
                                with gr.Row():
                                    settings_words = gr.Number(
                                        None,
                                        precision=0,
                                        minimum=50,
                                        label="Words (chapters)",
                                        info="A target written into each chapter's prompt as a "
                                        "hint to the model, not enforced",
                                    )
                                    settings_temperature = gr.Number(
                                        None,
                                        minimum=0,
                                        maximum=2,
                                        step=0.05,
                                        label="Temperature",
                                        info=KEEP_SAMPLING_INFO,
                                    )
                                    settings_min_p = gr.Number(
                                        None,
                                        minimum=0,
                                        maximum=1,
                                        step=0.01,
                                        label="min_p",
                                        info=KEEP_SAMPLING_INFO,
                                    )
                                    settings_max_tokens = gr.Number(
                                        None,
                                        precision=0,
                                        minimum=0,
                                        label="Max tokens per response",
                                        info="0: no limit. Empty with a new word count: "
                                        f"{TOKENS_PER_WORD} per word, at least the story's",
                                    )
                                    settings_reasoning = gr.Dropdown(
                                        REASONING_CHOICES,
                                        value=None,
                                        label="Reasoning",
                                        info=f"Empty: each step keeps its own. {REASONING_INFO}",
                                    )
                                # shown once the steps chosen include chapters
                                with gr.Row(visible=False) as settings_editor:
                                    settings_editor_model = gr.Dropdown(
                                        model_choices,
                                        value=None,
                                        allow_custom_value=True,
                                        label="Editor model (chapters)",
                                        info="The chapter's editor: Editor's starting choice, "
                                        "and Accept and one-shot passes if the story has an "
                                        "editor. Empty: each keeps its own",
                                    )
                                    settings_editor_reasoning = gr.Dropdown(
                                        REASONING_CHOICES,
                                        value=None,
                                        label="Editor reasoning (chapters)",
                                        info="Empty: each keeps its own",
                                    )
                                    settings_editor_max_tokens = gr.Number(
                                        None,
                                        precision=0,
                                        minimum=0,
                                        label="Editor max tokens (chapters)",
                                        info="0: no limit. Empty: each keeps its own",
                                    )
                                settings_btn = gr.Button("Save settings")
                                # a sequel's, for every chapter written from now on: saved at once
                                settings_sees_all = gr.Checkbox(
                                    value=False,
                                    label="Writer sees the full previous story (sequel)",
                                    info="For the whole story, saved when ticked: the chapters "
                                    "written from now on (and the one in review's feedback and "
                                    "Regenerate) re-read it in full. Off: they get the "
                                    "background and its last chapter",
                                    visible=False,
                                )
                            with (
                                gr.Accordion("Rework a step", open=False),
                                gr.Row(equal_height=True),
                            ):
                                rework_step = gr.Dropdown(
                                    [],
                                    value=None,
                                    label="Step",
                                    info="Review here puts it back in review as it is, keeping "
                                    "the steps after it (Rewrite, Regenerate and Restore do too). "
                                    "Fork copies the story for you to review it there, then "
                                    "writes the steps after it again",
                                    scale=3,
                                )
                                review_again_btn = gr.Button("Review here", scale=1)
                                fork_btn = gr.Button("Fork", scale=1)
                            with gr.Accordion("Past rounds", open=False):
                                past_round = gr.Dropdown(
                                    [],
                                    value=None,
                                    label="Round",
                                    info="Every Suggest edits reply and editor pass, newest "
                                    "first. Edits are shown against the text they were "
                                    "proposed for",
                                )
                                past_view = gr.HTML()
                                with gr.Row():
                                    reopen_btn = gr.Button(
                                        "Reopen unapplied edits", interactive=False
                                    )
                                    restore_btn = gr.Button(
                                        "Restore to before this round", interactive=False
                                    )
                        with gr.Tab("Story"), gr.Row(equal_height=False):
                            story_view = gr.Markdown(elem_id="story-view")
                            with gr.Column(scale=0, min_width=90, elem_id="chapter-nav-col"):
                                chapter_nav = gr.HTML()
                        with gr.Tab("Planning") as planning_view:
                            # "run_id:digest" of the planning text: the tabs below are rebuilt
                            # only when it changes, keeping the one being read selected, and on
                            # opening this tab (tabs built while it's hidden don't get events)
                            planning_key = gr.State(None)
                            planning_tab = gr.State(PLANNING_OVERVIEW)

                            @gr.render(  # ty: ignore[dynamic-function-decorator-return] -- gradio leaves render untyped
                                inputs=[planning_key, planning_tab],
                                triggers=[planning_key.change, planning_view.select],
                            )
                            def planning_tabs(key: str | None, selected: str | None) -> None:
                                if key:
                                    _planning_tabs(repo, key, selected, planning_tab)

                        with gr.Tab("Steps"):
                            steps_table = gr.Dataframe(
                                headers=STEP_HEADERS, interactive=False, wrap=True
                            )
                        with gr.Tab("Summary"):
                            # models often separate paragraphs with single newlines
                            summary_view = gr.Markdown(line_breaks=True)
                        with gr.Tab("Revisions"):
                            revisions_view = gr.Markdown()
                        with gr.Tab("Edit"):
                            edit_note = gr.Markdown()
                            edit_step = gr.Dropdown([], value=None, label="Step")
                            # what the chosen step held when loaded: a LoadedEdit
                            edit_loaded = gr.State(None)
                            edit_chapter_title = gr.Textbox(
                                label="Chapter title",
                                max_lines=1,
                                visible=False,
                                info="Optional. Empty: untitled. Shown as 'Chapter Three - Title'.",
                            )
                            edit_text = gr.Textbox(lines=20, max_lines=60, label="Text")
                            with gr.Column(visible=False) as finalise_fields:
                                edit_title = gr.Textbox(label="Title", max_lines=1)
                                edit_teaser = gr.Textbox(
                                    label="Teaser",
                                    lines=2,
                                    max_lines=4,
                                    info=f"At most {TEASER_MAX_CHARS} characters",
                                )
                                edit_synopsis = gr.Textbox(label="Synopsis", lines=12, max_lines=40)
                                edit_notes = gr.Textbox(
                                    label="Author's notes", lines=12, max_lines=40
                                )
                            with gr.Row():
                                save_edit_btn = gr.Button("Save", variant="primary")
                                discard_edit_btn = gr.Button("Discard changes")

            with gr.Tab("Genres", id="genres"):
                gr.Markdown(
                    "The genres on the New story form. Choosing one there pre-fills its "
                    "background context and guidance, which you can still edit for that story. "
                    "A story keeps what it was written with, so changing or deleting a genre "
                    "here leaves it alone."
                )
                # the id of the genre the form is editing (None: a new one)
                editing_genre = gr.State(None)
                # the genre Copy as new copied: its guidance for prompts without a box is kept
                copied_genre = gr.State(None)
                # the listed genres' ids, by row; a row chosen is edited in the form below
                genre_ids = gr.State([g.id for g in genres])
                genre_list = gr.Dataframe(
                    _genre_table(genres), interactive=False, wrap=True, max_height=320
                )
                with gr.Row(equal_height=True):
                    genre_form_title = gr.Markdown(_genre_form_title(None))
                    new_genre_btn = gr.Button("New genre", size="sm", scale=0, min_width=120)
                    copy_genre_btn = gr.Button(
                        "Copy as new", size="sm", scale=0, min_width=120, visible=False
                    )
                with gr.Row():
                    with gr.Column(scale=3):
                        genre_name_box = gr.Textbox(
                            label="Name", max_lines=1, info="What the app calls it"
                        )
                        genre_context_box = gr.Textbox(
                            label="Context name",
                            max_lines=1,
                            info="What the model is told the genre is (the prompts' "
                            "{genre_name}, and each guidance's heading). Empty: the name",
                        )
                        genre_background_box = gr.Textbox(
                            lines=4,
                            max_lines=20,
                            label="Background context",
                            info="Pre-fills the New story form's, which goes before the story "
                            "prompt",
                        )
                        genre_note = gr.Markdown()
                        with gr.Row():
                            save_genre_btn = gr.Button("Save genre", variant="primary")
                            delete_genre_btn = gr.Button("Delete genre", visible=False)
                            confirm_delete_genre_btn = gr.Button(
                                "Confirm delete", variant="stop", visible=False
                            )
                    with gr.Column(scale=2):
                        gr.Markdown(
                            "### Guidance\n\nAdded to each step's prompt (where it has a "
                            f"`{GUIDANCE_SLOT}` slot). Leave a box empty to add nothing."
                        )
                        genre_guidance_boxes = [
                            gr.Textbox(lines=2, max_lines=12, label=label)
                            for _, label in guidance_slots
                        ]
            with gr.Tab("Lore", id="lore"):
                gr.Markdown(
                    "The settings on the New story form. A setting's canon is a folder of "
                    "markdown, canon written here, or both. A story set in it reads all of it, "
                    "with what the setting's earlier stories added to it (their **Setting "
                    "lore** step's), when it starts. A story keeps the lore it was written "
                    "with, so changing or deleting a setting here leaves it alone. A story "
                    "finished outside a setting can be added to one, even an empty one: its "
                    "Setting lore step is written then, from the setting's lore, and waits "
                    "for your review below before it becomes an addition."
                )
                # the id of the setting the form is editing (None: a new one)
                editing_setting = gr.State(None)
                # the stories' additions the form shows, by run id: ticking changes only these
                shown_additions = gr.State([])
                # the listed settings' ids, by row; a row chosen is edited in the form below
                setting_ids = gr.State([s.id for s in settings])
                setting_list = gr.Dataframe(
                    _setting_table(settings), interactive=False, wrap=True, max_height=320
                )
                with gr.Row(equal_height=True):
                    setting_form_title = gr.Markdown(_setting_form_title(None))
                    new_setting_btn = gr.Button("New setting", size="sm", scale=0, min_width=120)
                    copy_setting_btn = gr.Button(
                        "Copy as new", size="sm", scale=0, min_width=120, visible=False
                    )
                with gr.Row():
                    with gr.Column(scale=3):
                        setting_name_box = gr.Textbox(label="Name", max_lines=1)
                        setting_folder_box = gr.Textbox(
                            label="Folder",
                            max_lines=1,
                            info="Its canon: every markdown file under it, but hidden ones. A "
                            "relative path is from config.yaml's folder. Empty: none",
                        )
                        setting_glossary_box = gr.Textbox(
                            label="Glossary",
                            max_lines=1,
                            info="Its path within the folder: `### Term` entries, each "
                            "optionally followed by an `*Also: alias; alias.*` line. The editor "
                            "gets the entries for the terms a chapter uses. Empty: none",
                        )
                        setting_canon_box = gr.Textbox(
                            lines=6,
                            max_lines=30,
                            label="Canon",
                            info="Canon written here, read after the folder's (or on its own)",
                        )
                        setting_note = gr.Markdown()
                        with gr.Row():
                            save_setting_btn = gr.Button("Save setting", variant="primary")
                            delete_setting_btn = gr.Button("Delete setting", visible=False)
                            confirm_delete_setting_btn = gr.Button(
                                "Confirm delete", variant="stop", visible=False
                            )
                    with gr.Column(scale=2):
                        gr.Markdown(
                            "### Added by its stories\n\nWhat each finished story set here "
                            "added to the setting's canon. Untick one to keep it from the "
                            "setting's new stories: a copy of a story starts unticked, since "
                            "the original adds the same."
                        )
                        setting_added = gr.CheckboxGroup(
                            [], value=[], label="Read by the setting's new stories"
                        )
                        with gr.Accordion("What they added", open=False):
                            setting_added_text = gr.Markdown()
                        attach_story_box = gr.Dropdown(
                            [],
                            value=None,
                            label="Add a story to it",
                            info="A story finished without a setting: its Setting lore is "
                            "written for review below, from this setting's lore, and listed "
                            "above once you accept it",
                            visible=False,
                        )
                        attach_story_btn = gr.Button("Add story", visible=False)
                        gr.Markdown(
                            "### Review Setting lore\n\nA story's Setting lore is written "
                            "for review before it becomes an addition. Choose its entries, "
                            "edit their wording, and resolve contradictions with earlier "
                            "stories here. Accepting never changes the story chapters."
                        )
                        # "setting id|digest" of drafts and additions: cards rebuild only
                        # when the text awaiting review changes, keeping unsaved edits
                        setting_review_key = gr.State("")

                        def render_setting_review(setting_id: str, pending: Any) -> None:
                            additions = repo.setting_additions(setting_id)
                            review = review_lore(pending.text)
                            status = (
                                "reconsidering an addition the setting already reads"
                                if pending.accepted
                                else "waiting to become an addition"
                            )
                            gr.Markdown(f"#### {pending.title}\n\n*Setting lore is {status}.*")
                            entries = []
                            for number, entry in enumerate(review.entries, 1):
                                with gr.Row(equal_height=True):
                                    keep = gr.Checkbox(
                                        value=True,
                                        label=f"Entry {number}",
                                        info=entry.topic or None,
                                        scale=0,
                                        min_width=120,
                                    )
                                    body = gr.Textbox(
                                        value=entry.text,
                                        lines=min(6, max(1, entry.text.count("\n") + 1)),
                                        max_lines=12,
                                        label="Wording",
                                        scale=4,
                                    )
                                entries.append((entry, keep, body))
                            targets = [
                                a
                                for a in additions
                                if a.run_id != pending.run_id
                                and a.included
                                and a.step_status == "done"
                            ]
                            target_labels = dict(
                                zip(
                                    (a.run_id for a in targets),
                                    _addition_labels(targets),
                                    strict=True,
                                )
                            )
                            earlier = {a.run_id: (a.step_index, a.text) for a in targets}
                            old_texts = {key: value[1] for key, value in earlier.items()}
                            target_choices = [
                                ("None: amend folder lore or Canon separately", ""),
                                *((target_labels[a.run_id], a.run_id) for a in targets),
                            ]
                            conflicts = []
                            for number, conflict in enumerate(review.conflicts, 1):
                                with gr.Group():
                                    gr.Markdown(f"**Contradiction {number}**\n\n{conflict}")
                                    action = gr.Radio(
                                        [
                                            (
                                                "Keep existing setting lore",
                                                RESOLUTION_EXISTING,
                                            ),
                                            ("Use this story's account", RESOLUTION_NEW),
                                            (
                                                "Write a custom resolution",
                                                RESOLUTION_CUSTOM,
                                            ),
                                            ("Leave unresolved", RESOLUTION_LEAVE),
                                        ],
                                        value=RESOLUTION_LEAVE,
                                        label="Resolution",
                                    )
                                    new_text = gr.Textbox(
                                        lines=2,
                                        max_lines=8,
                                        label="Setting lore entry to add",
                                        info="For 'Use this story's account' or a custom "
                                        "resolution. It joins this addition under "
                                        "'Setting resolutions'.",
                                    )
                                    target = gr.Dropdown(
                                        target_choices,
                                        value=None,
                                        label="Earlier addition to revise",
                                        info="For 'Use this story's account' or a custom "
                                        "resolution: edit its complete text below. It "
                                        "becomes a new version; its chapters don't change.",
                                    )
                                    replacement = gr.Textbox(
                                        lines=8,
                                        max_lines=30,
                                        label="Replacement text for that earlier addition",
                                    )
                                    target.change(
                                        lambda chosen, texts=old_texts: _target_replacement(
                                            texts, chosen
                                        ),
                                        inputs=target,
                                        outputs=replacement,
                                    )
                                conflicts.append((conflict, action, new_text, target, replacement))
                            inputs: list[Any] = [
                                component for _, keep, body in entries for component in (keep, body)
                            ] + [component for _, *controls in conflicts for component in controls]

                            def accept_lore_review(*values: Any) -> str:
                                with review_lock:
                                    return _accept_lore_review(
                                        repo,
                                        jobs,
                                        setting_id=setting_id,
                                        pending=pending,
                                        entries=[entry for entry, _, _ in entries],
                                        conflicts=[conflict for conflict, *_ in conflicts],
                                        earlier=earlier,
                                        values=values,
                                    )

                            accept_btn = gr.Button("Accept reviewed addition", variant="primary")
                            accept_btn.click(
                                accept_lore_review, inputs=inputs, outputs=setting_review_key
                            )

                        @gr.render(inputs=setting_review_key, triggers=[setting_review_key.change])  # ty: ignore[dynamic-function-decorator-return] -- gradio leaves render untyped
                        def setting_lore_review(key: str | None) -> None:
                            if not key:
                                gr.Markdown("*Choose a setting above to review its lore.*")
                                return
                            setting_id = key.split("|", 1)[0]
                            if repo.get_setting(setting_id) is None:
                                gr.Markdown("*That setting no longer exists.*")
                                return
                            pending = repo.pending_setting_lore(setting_id)
                            if not pending:
                                gr.Markdown(
                                    "*Nothing is waiting for review. Add a story to this "
                                    "setting to write what it adds; you can also put an "
                                    "earlier Setting lore back in review from the story's "
                                    "Write tab.*"
                                )
                                return
                            for draft in pending:
                                with gr.Group():
                                    render_setting_review(setting_id, draft)

            with gr.Tab("Library", id="library") as library_tab:
                with gr.Row():
                    publish_status = gr.Markdown(elem_id="publish-status")
                    publish_btn = gr.Button(
                        "Publish",
                        variant="primary",
                        size="sm",
                        scale=0,
                        min_width=120,
                        elem_id="publish-library",
                    )
                # filled on load and whenever the tab is chosen; reader.js swaps the pages
                reader = gr.HTML(
                    "",
                    js_on_load=_READER_JS,
                    apply_default_css=False,
                    server_functions=[reader_page],
                    elem_id="reader",
                )

        timer = gr.Timer(REFRESH_SECONDS)

        # --- New story ---

        def change_genre(
            choice: str | None,
            carried: StoryGenre | None,
            prefill: tuple[str, ...] | None,
            current_background: str | None,
            *current: str | None,
        ) -> list[Any]:
            """
            Swap in the new genre's background and guidance, keeping anything the user wrote.

            A box is the user's unless it's empty, holds what the form last filled in from a
            genre (`prefill`), or holds a genre's text.
            """
            filled = prefill or ("",) * (1 + len(guidance_slots))
            catalogue = repo.list_genres()
            guidances = [g.guidance for g in catalogue]
            if carried is not None:
                guidances.append(dict(carried.guidance))
            if choice == STORY_GENRE and carried is not None:
                # the story's background isn't its genre's (a sequel's is the story so far)
                chosen_background, chosen_guidance = None, dict(carried.guidance)
            else:
                chosen = next((g for g in catalogue if g.id == choice), Genre(""))
                chosen_background, chosen_guidance = chosen.background, chosen.guidance

            def untouched(value: str | None, known: set[str]) -> bool:
                return not (value or "").strip() or value in known

            context = (
                chosen_background
                if chosen_background is not None
                and untouched(current_background, {filled[0], *(g.background for g in catalogue)})
                else gr.update()
            )
            boxes = [
                chosen_guidance.get(prompt_name, "")
                if untouched(value, {was, *(g.get(prompt_name, "") for g in guidances)})
                else gr.update()
                for (prompt_name, _), value, was in zip(
                    guidance_slots, current, filled[1:], strict=True
                )
            ]
            now_filled = (
                filled[0] if chosen_background is None else chosen_background,
                *(chosen_guidance.get(prompt_name, "") for prompt_name, _ in guidance_slots),
            )
            return [context, *boxes, now_filled]

        # `input` (user changes only), so reusing a run doesn't swap out its values
        genre.input(
            change_genre,
            inputs=[genre, story_genre, genre_prefill, background, *guidance_boxes],
            outputs=[background, *guidance_boxes, genre_prefill],
        )

        def update_default_infos(planner_id: str, writer_id: str) -> list[Any]:
            return [
                gr.update(info=_default_model_info(step, planner_id, writer_id))
                for step in pipeline
            ]

        for default_model in (planner_model, writer_model):
            default_model.change(
                update_default_infos, inputs=[planner_model, writer_model], outputs=step_models
            )
        reset_models.click(
            lambda: [DEFAULT_CHOICE] * len(step_models), inputs=None, outputs=step_models
        )

        def start_run(
            planner_id: str | None,
            writer_id: str | None,
            genre_choice: str | None,
            carried: StoryGenre | None,
            context: str | None,
            prompt: str | None,
            chapters: float,
            words: float | None,
            temp: float | None,
            minp: float | None,
            tokens: float | None,
            run_mode: RunMode | None,
            edit_chapters: bool,
            editor_choice: str | None,
            previous: PreviousStory | None,
            writer_sees_all_value: bool,
            setting_id: str | None,
            planner_effort: str | None,
            writer_effort: str | None,
            editor_effort: str | None,
            editor_tokens: float | None,
            editor_style_value: str | None,
            *per_step: Any,
        ) -> tuple[Any, str | None, str]:
            # each step's model, the guidance, then the setting's stories read (if sent)
            step_model_values = per_step[: len(step_models)]
            guidance_values = per_step[len(step_models) : len(step_models) + len(guidance_slots)]
            stories = per_step[len(step_models) + len(guidance_slots) :]
            stories_read = cast("list[str] | None", stories[0]) if stories else None
            stories_listed_value = cast("list[str] | None", stories[1]) if stories[1:] else None
            planner_id, writer_id = (planner_id or "").strip(), (writer_id or "").strip()
            if not planner_id or not writer_id:
                raise gr.Error("Choose or enter a planner and a writer model")
            # the run keeps copies: nothing about it reads the genre again
            if genre_choice == STORY_GENRE and carried is not None:
                genre_id, genre_name, context_name = carried.id, carried.name, carried.context_name
            elif (chosen := repo.get_genre(genre_choice) if genre_choice else None) is not None:
                genre_id, genre_name, context_name = chosen.id, chosen.name, chosen.context_name
            else:
                raise gr.Error("Choose a genre (add one in the Genres tab)")
            if not prompt or not prompt.strip():
                raise gr.Error("Enter a story prompt")
            try:
                settings = GenerationSettings.model_validate(
                    {
                        **gen.model_dump(),
                        "n_chapters": int(chapters),
                        "words_per_chapter": int(words or gen.words_per_chapter),
                        # an untouched empty box comes as 0: each model's own, as when empty
                        "temperature": temp or None,
                        "min_p": minp or None,
                        # the browser sends an empty box as 0
                        "max_tokens": int(tokens) if tokens else None,
                        "planner_reasoning": _effort(planner_effort),
                        "writer_reasoning": _effort(writer_effort),
                    }
                )
            except ValidationError as e:
                raise gr.Error(f"Invalid settings: {e}") from e
            overrides = {
                step.name: value.strip()
                for step, value in zip(pipeline, step_model_values, strict=True)
                if value and value.strip() and value != DEFAULT_CHOICE
            }
            guidance = {
                prompt_name: value.strip()
                for (prompt_name, _), value in zip(guidance_slots, guidance_values, strict=True)
                if value and value.strip()
            }
            previous_story = (
                replace(previous, writer_sees_all=bool(writer_sees_all_value)) if previous else None
            )
            lore = None
            if setting_id and setting_id != NO_SETTING:
                setting = repo.get_setting(setting_id)
                if setting is None:
                    raise gr.Error("That setting no longer exists (the Lore tab)")
                if not any(step.is_lore for step in pipeline):
                    # the chapters would get neither the lore nor a brief written from it
                    raise gr.Error(
                        "The pipeline in config.yaml has no `type: lore` step to write the "
                        "lore brief: add one before the chapters, or choose None for Setting"
                    )
                try:
                    lore = load_setting(
                        setting,
                        workspace.config_dir,
                        repo.setting_additions(setting.id),
                        stories_read,
                        stories_listed_value,
                    )
                except LoreError as e:
                    raise gr.Error(str(e)) from e
            # the prompts get the genre's context name
            steps = plan_steps(
                workspace,
                genre_name=context_name,
                story_prompt=prompt,
                planner_model=planner_id,
                writer_model=writer_id,
                settings=settings,
                model_overrides=overrides,
                genre_guidance=guidance,
                background=context or "",
                previous_story=previous_story,
                lore=lore,
            )
            editor = None
            if edit_chapters:
                choice = (editor_choice or "").strip()
                editor = plan_editor(
                    workspace,
                    model_id=writer_id if choice in ("", DEFAULT_CHOICE) else choice,
                    genre_name=context_name,
                    story_prompt=prompt,
                    settings=settings,
                    genre_guidance=guidance,
                    background=context or "",
                    reasoning=_effort(editor_effort),
                    max_tokens=int(editor_tokens) if editor_tokens else None,
                    style=_editor_style(editor_style_value) or config.editor.style,
                )
            check_efforts(
                [
                    *((s.model_id, s.settings.reasoning) for s in steps),
                    *([(editor.model_id, editor.settings.reasoning)] if editor else []),
                ]
            )
            run = repo.create_run(
                NewRun(
                    id=uuid.uuid4().hex,
                    planner_model=planner_id,
                    writer_model=writer_id,
                    genre_name=genre_name,
                    genre_context_name=context_name,
                    genre_guidance=guidance,
                    story_prompt=prompt.strip(),
                    settings=settings,
                    background=(context or "").strip(),
                    mode=run_mode or "one-shot",
                    editor=editor,
                    previous_story=previous_story,
                    genre_id=genre_id,
                    lore=lore,
                    custom_title=marked_title(
                        previous_story.title if previous_story else None, SEQUEL_MARK
                    ),
                ),
                steps,
            )
            jobs.submit(run.id)
            gr.Info(f"Started: {story_title(run)}")
            return gr.Tabs(selected="workspace"), run.id, ""

        # --- Workspace ---

        def render(
            run_id: str | None,
            previous: str | None,
            current_key: str | None = None,
            focus: str | None = None,
            chosen: list[int] | None = None,
        ) -> list[Any]:
            """
            Refresh the workspace; `previous=None` forces it, else unchanged views are skipped.

            `current_key` is `proposal_key`'s value: it's only replaced (rebuilding the edit
            cards and their ticks) when a different round's edits await a decision. `focus`,
            `work_focus`'s, likewise when the step in review changes. `chosen`: the steps
            chosen for a request, whose versions Restore offers (with no step in review).
            """
            runs = repo.list_runs()
            run = next((r for r in runs if r.id == run_id), None)
            current = _fingerprint(runs, run, active=run is not None and jobs.is_active(run.id))
            if current == previous:
                return [gr.update()] * len(view_outputs)
            table = {
                "headers": RUN_HEADERS,
                "data": [_run_row(r) for r in runs],
            }
            ids = [r.id for r in runs]
            hidden: list[Any] = [
                current,
                table,
                ids,
                gr.Column(visible=False),
                *[gr.update()] * (len(view_outputs) - 4),
            ]
            if current_key is not None:
                hidden[view_outputs.index(proposal_key)] = None
            # listed without its lore
            run = repo.get_run(run.id) if run is not None else None
            if run is None:
                return hidden
            steps = repo.get_steps(run.id)
            rounds = repo.get_rounds(run.id)
            has_story = any(r.step.kind == "chapter" and r.output for r in steps)
            with exports_lock:
                # the run may have been deleted since it was listed; don't recreate its files
                if not repo.run_exists(run.id):
                    return hidden
                exports = write_exports(run, steps, config.exports_dir, rounds)
            # revision jobs leave a run `completed`, but can be cancelled all the same
            active = run.status in ACTIVE_STATUSES or jobs.is_active(run.id)
            waiting = run.status == "awaiting_review"
            start, added = plan_completion(workspace, run, steps)
            unfinished = any(r.status != "done" for r in steps)
            review = next((r for r in steps if r.status == "review"), None)
            # nothing waits on a request, or the edits proposed
            open_round = next((r for r in rounds if r.status in ("working", "ready")), None)
            idle = not active and run.status in REVISABLE_STATUSES
            # as `idle_run` has it: no edits to decide on, nor the step in review being written
            free = (
                idle
                and open_round is None
                and (review is None or (review.pending is None and not review.rewrite))
            )
            can_accept = free and waiting and review is not None
            settings_choices = _settings_choices(steps)
            new_focus = f"{run.id}:{review.step.index if review else '-'}"
            restorable = review or _single(steps, chosen)
            retry = _retry_kind(run, steps, rounds, active=active)
            setting_id = run.lore.setting_id if run.lore is not None else None
            setting_exists = bool(setting_id and repo.get_setting(setting_id) is not None)
            return [
                current,
                table,
                ids,
                gr.Column(visible=True),
                _run_header(run, steps),
                gr.Button(
                    _continue_label(steps, start, added),
                    visible=not active and not waiting and (unfinished or bool(added)),
                    interactive=open_round is None,
                ),
                gr.Button(visible=active),
                gr.Button(
                    "Retry",
                    variant="primary",
                    visible=retry is not None,
                    interactive=retry is not None,
                ),
                gr.Button(visible=not active),
                gr.Button(visible=False),
                _work_header(
                    run, review, steps, open_round, idle=idle, setting_exists=setting_exists
                ),
                _work_messages(review, rounds, steps),
                gr.Row(visible=review is not None),
                gr.Button(interactive=can_accept),
                _next_after(steps, review),
                gr.Button(interactive=can_accept),
                gr.Button(interactive=free and review is not None),
                gr.Button(interactive=free),
                *_contradictions_view(
                    *_contradictions(run, steps, review, brief_names, plan_names, free=free)
                ),
                gr.Accordion(visible=run.status != "completed" and bool(settings_choices)),
                gr.update(choices=settings_choices),
                gr.Button(interactive=not active),
                gr.update(choices=_rework_choices(steps)),
                gr.Button(interactive=free and review is None),
                gr.Button(interactive=not active),
                revisions_markdown(steps),
                *proposal_view(run, steps, rounds, current_key, idle=idle),
                gr.update(choices=_round_choices(rounds)),
                gr.update(choices=_work_choices(steps)),
                new_focus if new_focus != focus else gr.update(),
                *edit_view(steps, editable=not active),
                gr.Checkbox(value=run.published_at is not None, interactive=has_story),
                gr.Button(interactive=free and bool(untitled_chapters(steps))),
                _chapter_nav(steps),
                gr.update(choices=_restore_choices(restorable) if restorable else []),
                gr.Button(
                    interactive=free
                    and restorable is not None
                    and bool(_restore_choices(restorable))
                ),
                gr.DownloadButton(value=str(exports.story), visible=has_story),
                gr.DownloadButton(value=str(exports.planning), visible=True),
                gr.DownloadButton(value=str(exports.bundle), visible=True),
                # the prompt is on the Summary tab
                story_markdown(run, steps, with_prompt=False)
                if has_story
                else "*No chapters written yet.*",
                f"{run.id}:{_digest(planning_markdown(run, steps))}",
                summary_markdown(run, steps),
                {"headers": STEP_HEADERS, "data": [_step_row(r, steps) for r in steps]},
            ]

        view_outputs: list[Any] = [
            fingerprint,
            runs_table,
            table_run_ids,
            detail,
            run_header,
            continue_btn,
            stop_btn,
            retry_btn,
            delete_btn,
            confirm_delete_btn,
            work_header,
            work_chat,
            review_actions,
            accept_btn,
            accept_next,
            accept_finish_btn,
            cancel_review_btn,
            send_btn,
            contradictions_view,
            contradictions_text,
            settings_panel,
            settings_steps,
            settings_btn,
            rework_step,
            review_again_btn,
            fork_btn,
            revisions_view,
            proposal_key,
            ticked,
            to_redo,
            apply_btn,
            copy_btn,
            reject_btn,
            past_round,
            work_steps,
            work_focus,
            edit_note,
            edit_step,
            save_edit_btn,
            published,
            fill_titles_btn,
            chapter_nav,
            restore_choice,
            restore_version_btn,
            story_dl,
            planning_dl,
            bundle_dl,
            story_view,
            planning_key,
            summary_view,
            steps_table,
        ]

        def proposal_view(
            run: RunRecord,
            steps: list[StepRecord],
            rounds: list[RevisionRound],
            current_key: str | None,
            *,
            idle: bool,
        ) -> list[Any]:
            """The edit cards' key, ticks and buttons, in `view_outputs` order."""
            ready = next((r for r in rounds if r.status == "ready"), None)
            key = f"{run.id}:{ready.round}" if ready and idle else None
            if key == current_key:
                key_outputs: list[Any] = [gr.update()] * 3
            else:
                fit = edit_fit(ready, steps) if key and ready else {}
                key_outputs = [key, [n for n, problem in fit.items() if problem is None], {}]
            review = next((r for r in steps if r.status == "review"), None)
            then = " & accept" if review and review.accepting else ""
            return [
                *key_outputs,
                gr.Button(f"Apply ticked{then}", visible=key is not None),
                gr.Button(visible=key is not None),
                gr.Button(f"Reject all{then}", visible=key is not None),
            ]

        def edit_view(steps: list[StepRecord], *, editable: bool) -> list[Any]:
            """The Edit tab's outputs, in `view_outputs` order (its text loads on choosing)."""
            note = (
                "Edit a step's text and save it as a new version; the earlier ones are kept "
                "(see Revisions). Steps already written after it aren't rewritten, but steps "
                "still to come follow your text."
                if editable
                else "*Editing is available once nothing is running for this run.*"
            )
            return [
                note,
                gr.update(choices=_edit_choices(steps)),
                gr.Button(interactive=editable),
            ]

        def force_render(
            run_id: str | None,
            current_key: str | None = None,
            focus: str | None = None,
            chosen: list[int] | None = None,
        ) -> list[Any]:
            return render(run_id, None, current_key, focus, chosen)

        render_inputs: list[Any] = [selected_run, proposal_key, work_focus, work_chosen]

        new_story_inputs: list[Any] = [
            planner_model,
            writer_model,
            genre,
            story_genre,
            background,
            story_prompt,
            n_chapters,
            words_per_chapter,
            temperature,
            min_p,
            max_tokens,
            mode,
            use_editor,
            editor_model,
            sequel_source,
            writer_sees_all,
            lore_choice,
            planner_reasoning,
            writer_reasoning,
            editor_reasoning,
            editor_max_tokens,
            editor_style,
            *step_models,
            *guidance_boxes,
            # last, so `start_run` can do without it
            lore_stories,
            stories_listed,
        ]

        generate.click(
            start_run,
            inputs=new_story_inputs,
            outputs=[tabs, selected_run, fingerprint],
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)

        def reuse_run(run: RunRecord, *, sequel: bool = False) -> list[Any]:
            """
            Values for the New story form that reproduce a past run's parameters.

            A sequel keeps them too, but starts from the run's synopsis and author's notes
            as background, with an empty story prompt, and the run's chapters as its previous
            story. Reusing a sequel keeps its previous story.

            Either way, the genre is the story's own copy (a StoryGenre), not the Genres tab's.
            """
            carried = StoryGenre(
                run.genre_id,
                run.genre_name,
                run.genre_context_name,
                tuple(run.genre_guidance.items()),
            )
            s = run.settings
            steps = repo.get_steps(run.id)
            written = [r for r in steps if r.step.kind == "chapter" and r.output]
            chapter_titles = tuple(r.chapter_title for r in written)
            previous = (
                PreviousStory(
                    title=story_title(run),
                    chapters=tuple(r.output for r in written if r.output is not None),
                    run_id=run.id,
                    planning=tuple(
                        (r.step.label, r.output)
                        for r in steps
                        if r.step.name in config.sequel.context_steps and r.output
                    ),
                    chapter_titles=chapter_titles if any(chapter_titles) else (),
                )
                if sequel
                # what it was changed to mid-story is the original's history, not the copy's
                else run.previous_story and replace(run.previous_story, changes=())
            )
            return [
                run.planner_model,
                run.writer_model,
                gr.Dropdown(
                    choices=_new_story_genre_choices(repo.list_genres(), carried),
                    value=STORY_GENRE,
                ),
                carried,
                _sequel_background(run, steps) if sequel else run.background,
                "" if sequel else run.story_prompt,
                s.n_chapters,
                s.words_per_chapter,
                s.temperature,
                s.min_p,
                s.max_tokens,
                run.mode,
                run.editor is not None,
                _editor_model_value(run, config.editor.model),
                previous,
                previous.writer_sees_all if previous else False,
                # read again from the folder when the story starts
                gr.Dropdown(
                    choices=_setting_choices(settings := repo.list_settings()),
                    value=(setting_id := _reused_setting(run, settings)),
                    visible=bool(settings),
                ),
                s.planner_reasoning or DEFAULT_CHOICE,
                s.writer_reasoning or DEFAULT_CHOICE,
                (run.editor.settings.reasoning if run.editor else None) or DEFAULT_CHOICE,
                run.editor.settings.max_tokens if run.editor else config.editor.max_tokens,
                run.editor.style if run.editor else config.editor.style,
                *_step_model_overrides(pipeline, run, steps),
                # the guidance the run actually used, which may have been edited
                *[run.genre_guidance.get(prompt_name, "") for prompt_name, _ in guidance_slots],
                *reused_stories(run, setting_id),
            ]

        def reused_stories(run: RunRecord, setting_id: str) -> list[Any]:
            """
            The New story form's setting's stories, ticked as `run` read them, and whose they are.

            What's been added since it started is ticked as in the Lore tab.
            """
            setting = repo.get_setting(setting_id) if setting_id != NO_SETTING else None
            if setting is None:
                return [*_stories_view([]), None]
            additions = repo.setting_additions(setting.id)
            lore = run.lore
            if lore is None or lore.setting_id != setting.id or lore.additions is None:
                return [*_stories_view(additions), setting.id]
            known = {*lore.additions, *lore.left_out}
            chosen = [
                a.run_id
                for a in additions
                if a.run_id in lore.additions or (a.included and a.run_id not in known)
            ]
            return [*_stories_view(additions, chosen), setting.id]

        def select_in_table(run_ids: list[str], evt: gr.SelectData) -> list[Any]:
            # Dataframe selections report [row, col]
            index = cast("int | Sequence[int]", evt.index)
            row, col = (index, None) if isinstance(index, int) else (index[0], index[1])
            unchanged = [gr.update()] * (3 + len(new_story_inputs))
            if not 0 <= row < len(run_ids):
                return unchanged
            if col not in (REUSE_COLUMN, SEQUEL_COLUMN):
                return [run_ids[row], *unchanged[1:]]
            run = repo.get_run(run_ids[row])
            if run is None:
                raise gr.Error("That run no longer exists")
            sequel = col == SEQUEL_COLUMN
            if sequel and not _has_sequel_background(run):
                gr.Warning("This story has no synopsis or author's notes yet")
                return unchanged
            return [gr.update(), gr.Tabs(selected="new"), *reuse_run(run, sequel=sequel)]

        def show_sequel(previous: PreviousStory | None) -> tuple[Any, str]:
            """Show the sequel options while the form holds a previous story."""
            if previous is None:
                return gr.Column(visible=False), ""
            return gr.Column(visible=True), _sequel_note(previous)

        def not_a_sequel() -> None:
            """Drop the previous story, keeping the background text."""

        sequel_source.change(show_sequel, inputs=sequel_source, outputs=[sequel_box, sequel_note])

        def show_lore(
            setting_id: str | None,
            chosen: list[str] | None = None,
            shown: list[str] | None = None,
        ) -> str:
            """What the setting's lore holds, its stories' additions `shown` read as `chosen`."""
            setting = repo.get_setting(setting_id) if setting_id else None
            if setting is None:
                return ""
            additions = with_chosen(repo.setting_additions(setting.id), chosen, shown)
            return _setting_info(setting, workspace.config_dir, additions)

        def setting_stories(
            setting_id: str | None, chosen: list[str] | None = None, chosen_for: str | None = None
        ) -> list[Any]:
            """
            The New story form's setting's stories to tick, its lore's note, and whose they are.

            Ticked as `chosen` while they're for this setting (as Reuse fills them in), else as
            the Lore tab ticks them.
            """
            setting = repo.get_setting(setting_id) if setting_id else None
            if setting is None:
                return [*_stories_view([]), "", None]
            additions = repo.setting_additions(setting.id)
            kept = chosen if chosen_for == setting.id else None
            return [*_stories_view(additions, kept), show_lore(setting.id, kept), setting.id]

        stories_view = [lore_stories, stories_listed, lore_info, stories_for]
        # Reuse and Sequel change it too
        lore_choice.change(
            setting_stories, inputs=[lore_choice, lore_stories, stories_for], outputs=stories_view
        )
        lore_stories.input(
            show_lore, inputs=[lore_choice, lore_stories, stories_listed], outputs=lore_info
        )
        not_sequel_btn.click(not_a_sequel, outputs=sequel_source)

        runs_table.select(
            select_in_table,
            inputs=table_run_ids,
            outputs=[selected_run, tabs, *new_story_inputs, stories_for],
        ).then(force_render, inputs=render_inputs, outputs=view_outputs).then(
            # the setting may be unchanged, so its change event doesn't show the ticks' lore
            setting_stories,
            inputs=[lore_choice, lore_stories, stories_for],
            outputs=stories_view,
        )
        refresh.click(force_render, inputs=render_inputs, outputs=view_outputs)
        timer.tick(
            render,
            inputs=[selected_run, fingerprint, proposal_key, work_focus, work_chosen],
            outputs=view_outputs,
        )
        app.load(force_render, inputs=render_inputs, outputs=view_outputs)

        def continue_run(run_id: str | None) -> None:
            """Carry on with the run's pending steps, after adding any the pipeline now has."""
            # locked, so a Save in the Edit tab lands either before the run starts or not at all
            with review_lock:
                run = repo.get_run(run_id) if run_id else None
                if run is None:
                    return
                if run.status in ACTIVE_STATUSES or jobs.is_active(run.id):
                    gr.Warning("Run is already active")
                    return
                if run.status == "awaiting_review":
                    gr.Warning("Run is waiting for your review: accept the step to continue")
                    return
                # Revise edits may change the plan the steps to come are written from
                if any(r.status in ("working", "ready") for r in repo.get_rounds(run.id)):
                    gr.Warning("Decide on the proposed edits first")
                    return
                # planned afresh, in case the view is stale
                start, added = plan_completion(workspace, run, repo.get_steps(run.id))
                if added:
                    repo.replace_steps_from(run.id, start, added)
                jobs.submit(run.id)

        # --- Write: requests, review and the edits proposed ---

        def idle_run(run_id: str | None, action: str) -> RunRecord:
            """
            The run, finished or paused, with nothing running or waiting; a gr.Error otherwise.

            Nothing waiting: no edits proposed to decide on, and no revision of the step in
            review (or its Regenerate) on its way.
            """
            run = repo.get_run(run_id) if run_id else None
            if run is None or run.status not in REVISABLE_STATUSES or jobs.is_active(run.id):
                raise gr.Error(f"{action} is available once nothing is being written for the story")
            if any(r.status in ("working", "ready") for r in repo.get_rounds(run.id)):
                raise gr.Error("Decide on the proposed edits first")
            review = next((r for r in repo.get_steps(run.id) if r.status == "review"), None)
            if review is not None and (review.pending is not None or review.rewrite):
                raise gr.Error(f"{record_label(review)} is being written: wait for it")
            return run

        def step_in_review(run_id: str | None) -> tuple[RunRecord, StepRecord]:
            """The run and its step waiting for review, with nothing waiting; else a gr.Error."""
            run = repo.get_run(run_id) if run_id else None
            if run is None or run.status != "awaiting_review" or jobs.is_active(run.id):
                raise gr.Error("This run isn't waiting for review")
            run = idle_run(run.id, "Reviewing")
            record = next((r for r in repo.get_steps(run.id) if r.status == "review"), None)
            if record is None:
                raise gr.Error("This run isn't waiting for review")
            return run, record

        def into_review(run: RunRecord, record: StepRecord) -> StepRecord:
            """The step to write again or restore: put back in review first, if it's done."""
            if record.status == "review":
                return record
            if record.status != "done":
                raise gr.Error(f"{record_label(record)} hasn't been written yet")
            steps = repo.get_steps(run.id)
            if other := next((r for r in steps if r.status == "review"), None):
                raise gr.Error(
                    f"Accept or cancel {record_label(other)} first: one step is reviewed at a time"
                )
            repo.review_step(run.id, record.step.index)
            return next(r for r in repo.get_steps(run.id) if r.step.index == record.step.index)

        def continue_after(run_id: str) -> None:
            """Once a round's done: accept the step waiting on it if it's decided, carrying on."""
            with review_lock:
                if accept_if_decided(repo, run_id):
                    jobs.submit(run_id)

        def submit_round(
            run_id: str, number: int, work: Callable[[ModelFactory], Awaitable[None]]
        ) -> None:
            jobs.submit_revision(
                run_id,
                work,
                on_cancel=lambda: repo.fail_round_if_working(run_id, number, error="cancelled"),
                then=lambda: continue_after(run_id),
            )

        def default_request(
            run: RunRecord, steps: Sequence[StepRecord], records: Sequence[StepRecord], action: str
        ) -> RequestSettings:
            """
            What a request starts from: the chat's defaults, or an editor's, or a step's own.

            An editor pass's are its first chapter's editor's; a step's, the first chosen (or
            the one in review). A max_tokens of 0 is no limit.
            """
            if action == SUGGEST_EDITS:
                return RequestSettings(
                    _revise_model(run),
                    None,
                    revise_max_tokens(run) or 0,
                    run.settings.temperature,
                    run.settings.min_p,
                )
            if action == EDITOR:
                chapter = next((r for r in records if r.step.kind == "chapter"), None)
                editor = chapter_editor(workspace, run, chapter)
                s = editor.settings
                return RequestSettings(
                    editor.model_id, s.reasoning, s.max_tokens or 0, s.temperature, s.min_p
                )
            review = next((r for r in steps if r.status == "review"), None)
            record = records[0] if records else review
            if record is None:
                return RequestSettings(
                    run.writer_model,
                    None,
                    run.settings.max_tokens or 0,
                    run.settings.temperature,
                    run.settings.min_p,
                )
            s = record.step.settings
            return RequestSettings(
                record.step.model_id, s.reasoning, s.max_tokens or 0, s.temperature, s.min_p
            )

        def chosen_request(
            default: RequestSettings,
            model_id: str | None,
            reasoning: str | None,
            max_tokens: float | None,
            temperature: float | None,
            min_p: float | None,
        ) -> RequestSettings:
            """
            The request's boxes; an empty one is the default's. Its effort is checked.

            Reasoning's DEFAULT_CHOICE is the model's own.
            """
            chosen = (model_id or "").strip() or default.model_id
            # 0 is as empty (an untouched empty box comes as 0): the default's
            temperature, min_p = temperature or None, min_p or None
            effort = default.reasoning if not reasoning else _effort(reasoning)
            check_efforts([(chosen, effort)])
            if temperature is not None and not 0 <= temperature <= 2:
                raise gr.Error("Temperature goes from 0 to 2")
            if min_p is not None and not 0 <= min_p <= 1:
                raise gr.Error("min_p goes from 0 to 1")
            if max_tokens is not None and max_tokens < 0:
                raise gr.Error("Max tokens can't be negative (0: no limit)")
            return RequestSettings(
                chosen,
                effort,
                None if max_tokens is None else int(max_tokens),
                temperature,
                min_p,
            )

        def send_work(
            run_id: str | None,
            action: str | None,
            indexes: list[int] | None,
            message: str | None,
            model_id: str | None = None,
            reasoning: str | None = None,
            max_tokens: float | None = None,
            temperature: float | None = None,
            min_p: float | None = None,
            editor_style: str | None = None,
        ) -> str:
            """
            Send a request on the steps chosen, with its model and settings.

            Suggest edits and Editor propose edits (a round), to decide on; Rewrite and
            Regenerate write one step again, putting it back in review if it's done. Returns
            the Message: cleared, but for Regenerate, which doesn't use it, kept as it was.
            `editor_style` is an Editor pass's (DEFAULT_CHOICE: each chapter's editor's own).
            """
            # Regenerate's Message is greyed out: what's in it is kept for later, not used
            text = "" if action == REGENERATE else (message or "").strip()
            boxes = (model_id, reasoning, max_tokens, temperature, min_p)
            with review_lock:
                run = idle_run(run_id, "Reworking the story")
                steps = repo.get_steps(run.id)
                by_index = {r.step.index: r for r in steps}
                if not indexes:
                    raise gr.Error("Choose the steps")
                if any(int(i) not in by_index for i in indexes):
                    raise gr.Error("Some steps chosen aren't there: refresh and choose again")
                records = [by_index[i] for i in sorted({int(i) for i in indexes})]
                request = chosen_request(default_request(run, steps, records, action or ""), *boxes)
                if action == SUGGEST_EDITS:
                    suggest_edits(run, steps, records, text, request)
                elif action == EDITOR:
                    editor_round(run, records, text, request, _editor_style(editor_style))
                elif action in (REWRITE, REGENERATE):
                    write_again(run, records, text, request, rewrite=action == REWRITE)
                else:
                    raise gr.Error(f"Choose what to do: {', '.join(WORK_ACTIONS)}")
            return (message or "") if action == REGENERATE else ""

        def suggest_edits(
            run: RunRecord,
            steps: Sequence[StepRecord],
            records: Sequence[StepRecord],
            text: str,
            request: RequestSettings,
        ) -> None:
            """Start a Suggest edits (chat) round, which may edit the steps chosen."""
            if not text:
                raise gr.Error("Write a message first")
            choices = {index for _, index in target_choices(steps)}
            if bad := [record_label(r) for r in records if r.step.index not in choices]:
                raise gr.Error(
                    f"Suggest edits can't edit {', '.join(bad)}: Finalise is rewritten, "
                    "regenerated or edited by hand"
                )
            number = repo.start_round(
                run.id,
                "chat",
                request.model_id,
                request=text,
                targets=[r.step.index for r in records],
                reasoning=request.reasoning,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                min_p=request.min_p,
            )
            submit_round(run.id, number, lambda f: revise_story(repo, workspace, run.id, number, f))

        def editor_round(
            run: RunRecord,
            records: Sequence[StepRecord],
            text: str,
            request: RequestSettings,
            style: EditorStyle | None = None,
        ) -> None:
            """
            Start an editor pass over the chapters chosen; the message is a note for it.

            `style`: the editors' (None: each chapter's editor's own).
            """
            if any(r.step.kind != "chapter" for r in records):
                raise gr.Error("The editor edits chapters: choose only chapters")
            number = repo.start_round(
                run.id,
                "editor",
                request.model_id,
                request=text or None,
                targets=[r.step.index for r in records],
                reasoning=request.reasoning,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                min_p=request.min_p,
                editor_style=style,
            )
            submit_round(run.id, number, lambda f: editor_pass(repo, workspace, run.id, number, f))

        def write_again(
            run: RunRecord,
            records: Sequence[StepRecord],
            text: str,
            request: RequestSettings,
            *,
            rewrite: bool,
        ) -> None:
            """
            Rewrite one step on the message, or Regenerate it from its prompt.

            Its model and settings become the request's, for what follows (feedback,
            Regenerate). A done step goes back in review first.
            """
            what = REWRITE if rewrite else REGENERATE
            if len(records) != 1:
                raise gr.Error(f"{what} writes one step at a time: choose one")
            if rewrite and not text:
                raise gr.Error("Write what should change first")
            record = into_review(run, records[0])
            step = record.step
            settings = requested_settings(step.model_id, step.settings, request, config.models)
            if rewrite:
                repo.add_feedback(
                    run.id,
                    step.index,
                    model_id=request.model_id,
                    feedback=text,
                    prompt=revise_prompt(workspace, text),
                    settings=settings,
                )
            else:
                repo.regenerate_step(
                    run.id, step.index, model_id=request.model_id, settings=settings
                )
            jobs.submit(run.id)

        def accept(run_id: str | None, *, finish: bool) -> None:
            """
            Accept the step in review; a story's chapter, once the editor's edits are decided.

            The chapter's editor goes over the latest version first, unless it's the editor's
            own: a round on it, with the step accepted once it's decided (`accept_if_decided`).
            """
            with review_lock:
                run, record = step_in_review(run_id)
                if record.step.kind == "setting_lore" and record.review_required:
                    raise gr.Error(
                        "Review and accept this story's Setting lore in the Lore tab, so its "
                        "entries can be curated"
                    )
                # a version brought back by Restore is the editor's if it was
                latest = record.lineage[-1] if record.versions else None
                if finish:
                    repo.set_mode(run.id, "one-shot")
                if (
                    run.editor is not None
                    and record.step.kind == "chapter"
                    and (latest is None or latest.source != "editor")
                ):
                    editor = chapter_editor(workspace, run, record)
                    repo.set_accepting(run.id, record.step.index, accepting=True)
                    number = repo.start_round(
                        run.id,
                        "editor",
                        editor.model_id,
                        targets=[record.step.index],
                        reasoning=editor.settings.reasoning,
                        keep_accepting=True,
                    )
                    submit_round(
                        run.id, number, lambda f: editor_pass(repo, workspace, run.id, number, f)
                    )
                    return
                try:
                    promote(repo, run.id, record)
                except StepFailedError as e:
                    raise gr.Error(str(e)) from e
                jobs.submit(run.id)

        def accept_review(run_id: str | None) -> None:
            """Accept the step's latest version and continue to the next step."""
            accept(run_id, finish=False)

        def accept_finish(run_id: str | None) -> None:
            """Accept it, then run the rest without pausing for review."""
            accept(run_id, finish=True)

        def cancel_review(run_id: str | None) -> None:
            """
            Take the step out of review, keeping its drafts; the run pauses.

            One that keeps the text it had, saved again over drafts since, goes back to the
            model that wrote it, for its feedback and Regenerate, as Restore does: not the
            cancelled draft's. One with nothing written since keeps the model it was given (e.g.
            in Step settings), as does one written afresh (e.g. Regenerate's).
            """
            with review_lock:
                run, record = step_in_review(run_id)
                step = record.step
                repo.cancel_review(run.id, step.index)
                model = step.model_id
                kept = next(r for r in repo.get_steps(run.id) if r.step.index == step.index)
                if record.output is not None and len(kept.versions) > len(record.versions):
                    model = kept.text_model
                if model != step.model_id:
                    settings = with_model(step.settings, model)
                    problem = config.effort_problem(model, settings.reasoning)
                    if problem is None:
                        repo.set_step_settings(run.id, [(step.index, model, settings)])
                    else:  # it's out of review already: say why it stays on the draft's model
                        gr.Warning(f"{record_label(record)} stays on {step.model_id}: {problem}")
                        model = step.model_id
            gr.Info(
                f"Stopped reviewing {record_label(record)}: Continue carries on, writing it afresh"
                if record.output is None
                else f"Stopped reviewing {record_label(record)}: it keeps the text it had"
                + (f", on {model}" if model != step.model_id else "")
            )

        def backfill_titles(run_id: str | None) -> None:
            """Ask each written untitled chapter's model for a title, in the background."""
            with review_lock:
                run = idle_run(run_id, "Filling in titles")
                if not untitled_chapters(repo.get_steps(run.id)):
                    raise gr.Error("Every written chapter already has a title")

                async def work(factory: ModelFactory) -> None:
                    await run_backfill_titles(repo, workspace, run.id, factory)

                if not jobs.submit_revision(run.id, work, on_cancel=lambda: None):
                    raise gr.Error(
                        "Filling in titles is available once nothing is being written for the story"
                    )
            gr.Info("Filling in chapter titles…")

        def restore_version(
            run_id: str | None, indexes: list[int] | None, version: int | None
        ) -> None:
            """
            Bring back an earlier version of the step in review (else the one step chosen).

            Empty: the one before the latest. The step goes back to the model that wrote it (or
            last revised it), for its feedback and Regenerate; a done one, back in review.
            Resets the choice.
            """
            with review_lock:
                run = idle_run(run_id, "Restoring a version")
                steps = repo.get_steps(run.id)
                record = next((r for r in steps if r.status == "review"), None) or _single(
                    steps, indexes
                )
                if record is None:
                    raise gr.Error("Choose the one step to restore a version of")
                written = [v for v in record.versions if v.output is not None]
                if len(written) < 2:
                    raise gr.Error("There's no earlier version to restore")
                number = written[-2].version if version is None else int(version)
                if number == written[-1].version:
                    raise gr.Error("That's the latest version already")
                origin = next((i for i, v in enumerate(written) if v.version == number), None)
                if origin is None:
                    raise gr.Error(f"There's no version {number} to restore")
                step = record.step
                author = text_origin(written[: origin + 1])
                model = author.model_id if author is not None else step.model_id
                settings = (
                    with_model(step.settings, model) if model != step.model_id else (step.settings)
                )
                check_efforts([(model, settings.reasoning)])
                into_review(run, record)
                repo.restore_version(run.id, step.index, number, model_id=model, settings=settings)
            gr.Info(
                f"Restored version {number} of {record_label(record)}"
                + (f", on {model}" if model != step.model_id else "")
            )

        def retry_request(run_id: str | None) -> None:
            """Send the last HTTP-failed request again, as a new round or the run's job."""
            with review_lock:
                run = repo.get_run(run_id) if run_id else None
                if run is None:
                    raise gr.Error("That run no longer exists")
                if run.status in ACTIVE_STATUSES or jobs.is_active(run.id):
                    raise gr.Error("Retrying is available once nothing is being written")
                rounds = repo.get_rounds(run.id)
                if any(r.status in ("working", "ready") for r in rounds):
                    raise gr.Error("Decide on the proposed edits first")
                steps = repo.get_steps(run.id)
                kind = _retry_kind(run, steps, rounds, active=False)
                if kind is None:
                    raise gr.Error("There's no failed request to retry")
                if kind == "round":
                    source = rounds[-1]
                    try:
                        number = retry_round(repo, run.id, source.round)
                    except ValueError as e:
                        raise gr.Error(str(e)) from e
                    work = editor_pass if source.kind == "editor" else revise_story
                    submit_round(run.id, number, lambda f: work(repo, workspace, run.id, number, f))
                    gr.Info(f"Retrying round #{source.round}")
                    return
            continue_run(run.id)

        def check_efforts(models: Iterable[tuple[str, ReasoningEffort | None]]) -> None:
            """Refuse a reasoning effort a model's `efforts` in config.yaml don't list."""
            problems = [config.effort_problem(model_id, effort) for model_id, effort in models]
            if found := list(dict.fromkeys(p for p in problems if p is not None)):
                raise gr.Error(
                    f"{'; '.join(found)}: choose another reasoning effort, or the model's own"
                )

        def with_model(settings: StepSettings, model_id: str) -> StepSettings:
            """A step's settings on another model: its own (e.g. reasoning) come with it."""
            return replace(settings, extras=dict(config.models.get(model_id, {})))

        def edited_editor(
            editor: EditorSettings,
            model_id: str,
            reasoning: str | None,
            max_tokens: float | None = None,
        ) -> EditorSettings:
            """
            An editor on another model (with that model's settings), reasoning and/or max_tokens.

            A max_tokens of 0 is no limit; None keeps the editor's own.
            """
            settings = editor.settings
            if model_id and model_id != editor.model_id:
                settings = with_model(settings, model_id)
            if reasoning:
                settings = replace(settings, reasoning=_effort(reasoning))
            if max_tokens is not None:
                settings = replace(settings, max_tokens=int(max_tokens) or None)
            return replace(editor, model_id=model_id or editor.model_id, settings=settings)

        def paused_run(run_id: str | None, action: str) -> RunRecord:
            """The run, if nothing is running for it; a gr.Error otherwise."""
            run = repo.get_run(run_id) if run_id else None
            if run is None or run.status in ACTIVE_STATUSES or jobs.is_active(run.id):
                raise gr.Error(f"{action} is available once nothing is running for this run")
            return run

        def sees_all_setting(run_id: str | None) -> Any:
            """The selected run's Writer sees the full previous story box: a sequel's only."""
            run = repo.get_run(run_id) if run_id else None
            previous = run.previous_story if run else None
            return gr.Checkbox(
                value=previous.writer_sees_all if previous else False, visible=previous is not None
            )

        def set_sees_all(run_id: str | None, sees_all: bool) -> None:
            """Have a sequel's chapters written from now on see the previous story in full."""
            with review_lock:  # not while feedback, Regenerate, Accept or Continue start a job
                run = paused_run(run_id, "Changing what the writer sees")
                if run.previous_story is None:
                    raise gr.Error("This story isn't a sequel")
                repo.set_writer_sees_all(run.id, sees_all=bool(sees_all))
            gr.Info(
                "The chapters written from now on "
                + ("re-read the previous story in full" if sees_all else "get its last chapter")
            )

        def save_settings(
            run_id: str | None,
            target: str | None,
            model_id: str | None,
            words: float | None,
            temperature: float | None,
            min_p: float | None,
            max_tokens: float | None,
            reasoning: str | None = None,
            editor_model: str | None = None,
            editor_reasoning: str | None = None,
            editor_max_tokens: float | None = None,
        ) -> tuple[Any, ...]:
            """
            Save a model and settings for the chosen steps, for when they're next written.

            Empty choices keep each step's own; reasoning's DEFAULT_CHOICE goes back to each
            model's own. Every step not written yet (`ALL_AHEAD`) also sets the story's
            defaults, but for the word count, which is each chapter's own, and reasoning. The
            editor's model, reasoning and max_tokens are each chapter's (and the story's editor,
            if it has one, for every step not written yet). Resets the choices.
            """
            chosen = (model_id or "").strip()
            # 0 is as empty (an untouched empty box comes as 0): each step's own
            temperature, min_p = temperature or None, min_p or None
            editor_chosen = (editor_model or "").strip()
            values = (words, temperature, min_p, max_tokens)
            if not target:
                raise gr.Error("Choose the steps")
            writer_change = bool(chosen or reasoning) or any(v is not None for v in values)
            editor_change = bool(editor_chosen or editor_reasoning) or (
                editor_max_tokens is not None
            )
            if not writer_change and not editor_change:
                raise gr.Error("Choose a model or a setting to change")
            with review_lock:
                run = paused_run(run_id, "Changing settings")
                records = _settings_targets(repo.get_steps(run.id), target)
                if not records:
                    raise gr.Error("Those steps have all been written")
                chapters = [r for r in records if r.step.kind == "chapter"]
                if words is not None and not chapters:
                    raise gr.Error("The word count is for chapters")
                if editor_change and not chapters:
                    raise gr.Error("The editor's settings are for chapters")
                common: dict[str, float | int | None] = {
                    k: v
                    for k, v in (("temperature", temperature), ("min_p", min_p))
                    if v is not None
                }
                if max_tokens is not None:
                    common["max_tokens"] = int(max_tokens) or None  # 0: no limit
                try:  # checked as a run's settings would be
                    story = GenerationSettings.model_validate(
                        {
                            **run.settings.model_dump(),
                            **common,
                            **({} if words is None else {"words_per_chapter": int(words)}),
                        }
                    )
                except ValidationError as e:
                    raise gr.Error(f"Invalid settings: {e}") from e
                models: list[tuple[int, str, StepSettings]] = []
                prompts: dict[int, str] = {}
                for record in records:
                    step = record.step
                    own = dict(common)
                    if words is not None and step.kind == "chapter":
                        own["words_per_chapter"] = int(words)
                        if max_tokens is None:  # enough for the new length
                            own["max_tokens"] = chapter_max_tokens(run, int(words))
                        try:
                            prompts[step.index] = reword_prompt(workspace, run, step, int(words))
                        except StepFailedError as e:
                            raise gr.Error(str(e)) from e
                    model = chosen or step.model_id
                    settings = with_model(step.settings, model) if chosen else step.settings
                    if reasoning:
                        settings = replace(settings, reasoning=_effort(reasoning))
                    models.append((step.index, model, replace(settings, **own)))
                editors = (
                    {
                        r.step.index: edited_editor(
                            chapter_editor(workspace, run, r),
                            editor_chosen,
                            editor_reasoning,
                            editor_max_tokens,
                        )
                        for r in chapters
                    }
                    if editor_change
                    else {}
                )
                story_editor = (
                    edited_editor(run.editor, editor_chosen, editor_reasoning, editor_max_tokens)
                    if editors and run.editor and target == ALL_AHEAD
                    else None
                )
                check_efforts(
                    [
                        *((model, settings.reasoning) for _, model, settings in models),
                        *((e.model_id, e.settings.reasoning) for e in editors.values()),
                    ]
                )
                defaults = (
                    run.settings.model_copy(update={k: getattr(story, k) for k in common})
                    if target == ALL_AHEAD
                    else None
                )
                repo.set_step_settings(
                    run.id,
                    models if writer_change else [],
                    prompts=prompts,
                    run_settings=defaults,
                    editors=editors,
                    run_editor=story_editor,
                )
                saved = describe_settings(run.id, target)
            gr.Info(f"Saved for {_settings_label(records)}")
            return *[None] * len(settings_values), saved

        def choose_settings_steps(run_id: str | None, target: str | None) -> tuple[Any, ...]:
            """
            Describe the chosen steps; the editor's boxes show only if they include chapters.

            Hidden, the boxes are emptied, so a save doesn't send what they held.
            """
            run = repo.get_run(run_id) if run_id else None
            records = _settings_targets(repo.get_steps(run.id), target) if run and target else []
            chapters = any(r.step.kind == "chapter" for r in records)
            empty: list[Any] = [gr.update() if chapters else None] * 3
            return describe_settings(run_id, target), gr.Row(visible=chapters), *empty

        def describe_settings(run_id: str | None, target: str | None) -> str:
            """The chosen steps' models and settings now."""
            run = repo.get_run(run_id) if run_id else None
            if run is None or not target:
                return ""
            steps = _settings_targets(repo.get_steps(run.id), target)
            return _settings_note(run, steps, story=target == ALL_AHEAD)

        def review_again(run_id: str | None, index: int | None) -> None:
            """Put the chosen done step back in review, keeping the steps after it."""
            if index is None:
                raise gr.Error("Choose a step to review")
            with review_lock:
                run = paused_run(run_id, "Reviewing a step again")
                steps = repo.get_steps(run.id)
                if run.status == "awaiting_review" or any(r.status == "review" for r in steps):
                    raise gr.Error("Accept the step in review first")
                if any(r.status in ("working", "ready") for r in repo.get_rounds(run.id)):
                    raise gr.Error("Decide on the proposed edits first")
                record = next((r for r in steps if r.step.index == index), None)
                if record is None or record.status != "done":
                    raise gr.Error("Review a step that's been written")
                repo.review_step(run.id, record.step.index)
            gr.Info(f"{record_label(record)} is in review: accept it to carry on")

        def copy_whole_story(run_id: str | None) -> str:
            """Copy the story as it is, as a new one to take its own way; selects the copy."""
            with review_lock:
                run = paused_run(run_id, "Copying")
                copy_id = uuid.uuid4().hex
                copy_story(repo, run.id, copy_id)
            gr.Info(f"Copied {story_title(run)}: the original is unchanged")
            return copy_id

        def fork(run_id: str | None, index: int | None) -> str:
            """Copy the run to continue interactively from the chosen step; selects the copy."""
            if index is None:
                raise gr.Error("Choose a step to fork from")
            with review_lock:
                run = paused_run(run_id, "Forking")
                record = next((r for r in repo.get_steps(run.id) if r.step.index == index), None)
                if record is None or record.status != "done":
                    raise gr.Error("Fork from a step that's been written")
                fork_id = uuid.uuid4().hex
                repo.fork_run(run.id, fork_id, record.step.index)
                # from the original's title, as a Finalise to be written again clears the fork's
                if title := marked_title(run.custom_title or run.title, FORK_MARK):
                    repo.set_custom_title(fork_id, title)
            gr.Info(f"Forked from {record_label(record)}: review it to continue")
            return fork_id

        def clear_choices() -> tuple[Any, ...]:
            """
            Forget the steps chosen, the settings and the message for another run.

            The version to restore, and the past round viewed, too.
            """
            return (*(None, None, *[None] * len(settings_values), ""), None, "", None)

        def reset_work(run_id: str | None) -> Any:
            """The steps to choose from, the step in review (else the default) chosen."""
            run = repo.get_run(run_id) if run_id else None
            if run is None:
                return gr.update(choices=[], value=[])
            steps = repo.get_steps(run.id)
            return gr.update(
                choices=_work_choices(steps),
                value=default_targets(run, steps, config.editor.context_steps),
            )

        def choose_action(
            kind: str | None, with_editor: bool, from_text: bool
        ) -> tuple[str, Any, Any, Any]:
            """
            The request a kind and its switch choose, with the switches and Message to match.

            The other kind's switch is greyed out, and the Message is for Regenerate.
            """
            action = _work_action(kind, with_editor=with_editor, from_text=from_text)
            return (
                action,
                gr.Checkbox(interactive=kind == SUGGEST_EDITS),
                gr.Checkbox(interactive=kind == REWRITE),
                _message_box(action),
            )

        def use_contradictions(run_id: str | None) -> list[Any]:
            """
            A Suggest edits request on the chapters, or the plan, from the contradictions found.

            The story's lore steps list the chapters', and the lore brief the plan's, before
            the chapters (`lore.contradictions`): the request asks to make them keep to the
            lore, which the author can edit before sending it.
            """
            run = repo.get_run(run_id) if run_id else None
            steps = repo.get_steps(run.id) if run else []
            review = next((r for r in steps if r.status == "review"), None)
            found, targets = (
                _contradictions(run, steps, review, brief_names, plan_names, free=True)
                if run
                else ([], [])
            )
            if run is None or not found:
                raise gr.Error("No contradictions with the lore were found")
            listed = "\n\n".join(f"From {label}:\n\n{text}" for label, text in found)
            chapters = [r.step.index for r in targets]
            in_plan = targets[0].step.kind != "chapter"
            fixing = (
                ", ".join(r.step.label for r in targets)
                if in_plan
                else f"{len(chapters)} chapter{'' if len(chapters) == 1 else 's'}"
            )
            then = f", then Regenerate {found[0][0]} to brief from the plan as fixed"
            gr.Info(
                f"Filled in a Suggest edits request for {fixing}, with {_revise_model(run)}: "
                "check it (or choose another model), then Send. Nothing changes until you "
                f"apply the edits it proposes{then if in_plan else ''}"
            )
            request = PLAN_CONTRADICTIONS_REQUEST if in_plan else CONTRADICTIONS_REQUEST
            return [
                gr.Radio(value=SUGGEST_EDITS),
                gr.Checkbox(value=False, interactive=True),
                gr.Checkbox(interactive=False),
                SUGGEST_EDITS,
                chapters,
                _message_box(SUGGEST_EDITS, value=f"{request}\n\n{listed}"),
            ]

        def work_defaults(
            run_id: str | None, action: str | None, indexes: list[int] | None
        ) -> tuple[Any, ...]:
            """The request's boxes, from what it starts from (`default_request`), and its note."""
            run = repo.get_run(run_id) if run_id else None
            if run is None:
                return (*[gr.update()] * 5, "")
            steps = repo.get_steps(run.id)
            records = [r for r in steps if r.step.index in set(indexes or [])]
            request = default_request(run, steps, records, action or "")
            return (
                request.model_id,
                request.reasoning or DEFAULT_CHOICE,
                request.max_tokens,
                request.temperature,
                request.min_p,
                _action_note(action or ""),
            )

        def round_to_decide(run_id: str | None, key: str | None) -> tuple[RunRecord, int]:
            """The run and its round `key` (the one whose cards are showing), if still ready."""
            run = repo.get_run(run_id) if run_id else None
            if run is None or run.status not in REVISABLE_STATUSES or jobs.is_active(run.id):
                raise gr.Error("Deciding is available once nothing is being written for the story")
            ready = next((r for r in repo.get_rounds(run.id) if r.status == "ready"), None)
            if ready is None:
                raise gr.Error("No edits are waiting for a decision")
            if key != f"{run.id}:{ready.round}":
                raise gr.Error("These edits are out of date: refresh to see the current ones")
            return run, ready.round

        def redo_edits(run_id: str, number: int) -> bool:
            """Ask again for round `number`'s edits sent back to redo, if any (and say if so)."""
            again = start_redo(repo, run_id, number)
            if again is None:
                return False
            source = next(r for r in repo.get_rounds(run_id) if r.round == number)
            work = editor_pass if source.kind == "editor" else revise_story
            submit_round(run_id, again, lambda f: work(repo, workspace, run_id, again, f))
            return True

        def settle(run_id: str, number: int) -> str:
            """After a decision: ask again for the edits sent back, else accept if waiting."""
            if redo_edits(run_id, number):
                return ""
            if accept_if_decided(repo, run_id):
                jobs.submit(run_id)
                return ": accepted"
            return ""

        def decide(
            run_id: str | None,
            key: str | None,
            numbers: list[int] | None,
            redo: dict[int, str] | None = None,
        ) -> None:
            """Decide on the edits of round `key` (the one whose cards are showing)."""
            with review_lock:
                run, number = round_to_decide(run_id, key)
                try:
                    outcome = apply_decisions(repo, run.id, number, set(numbers or []), redo or {})
                except ValueError as e:
                    raise gr.Error(str(e)) from e
                try:
                    accepted = settle(run.id, number)
                except StepFailedError as e:
                    raise gr.Error(str(e)) from e
            gr.Info(_outcome_summary(outcome) + accepted)

        def apply_ticked_to_copy(
            run_id: str | None,
            key: str | None,
            numbers: list[int] | None,
            redo: dict[int, str] | None = None,
        ) -> str:
            """Save the story as a new run with the ticked edits; selects the copy."""
            with review_lock:
                run, number = round_to_decide(run_id, key)
                copy_id = uuid.uuid4().hex
                try:
                    outcome = apply_to_copy(
                        repo, run.id, number, set(numbers or []), copy_id, redo or {}
                    )
                    settle(copy_id, number)
                except (ValueError, StepFailedError) as e:
                    raise gr.Error(str(e)) from e
            gr.Info(
                f"Saved as a copy: {_outcome_summary(outcome)}. The original is unchanged, "
                "its edits still waiting for a decision"
            )
            return copy_id

        def apply_ticked(
            run_id: str | None,
            key: str | None,
            numbers: list[int] | None,
            redo: dict[int, str] | None = None,
        ) -> None:
            """Apply the ticked edits, ask again for those sent back, and reject the rest."""
            decide(run_id, key, numbers, redo)

        def reject_all(run_id: str | None, key: str | None) -> None:
            decide(run_id, key, [])

        def reopen_past(run_id: str | None, number: int | None) -> None:
            """Offer the viewed round's unapplied edits again, for ticking."""
            with review_lock:
                run = idle_run(run_id, "Reopening edits")
                try:
                    reopen_round(repo, run.id, int(number or 0))
                except ValueError as e:
                    raise gr.Error(str(e)) from e

        def restore_past(run_id: str | None, number: int | None) -> None:
            """Put the story back as it was just before the viewed round was applied."""
            with review_lock:
                run = idle_run(run_id, "Restoring the story")
                try:
                    changed = restore_before_round(repo, run.id, int(number or 0))
                except ValueError as e:
                    raise gr.Error(str(e)) from e
            gr.Info(f"Restored {changed} step(s) to before round {number}")

        def view_round(run_id: str | None, number: int | None) -> tuple[str, Any, Any]:
            """The viewed past round's edits, and whether it can be reopened or restored."""
            off = ("", gr.Button(interactive=False), gr.Button(interactive=False))
            if not run_id or not number:
                return off
            current = next((r for r in repo.get_rounds(run_id) if r.round == number), None)
            if current is None:
                return off
            unapplied = any(e.status != "applied" for e in current.edits)
            applied = any(e.status == "applied" for e in current.edits)
            return (
                _round_html(current, repo.get_steps(run_id)),
                gr.Button(interactive=current.status in ("done", "failed") and unapplied),
                gr.Button(interactive=current.applied_at is not None and applied),
            )

        # --- Edit ---

        def load_edit(run_id: str | None, index: int | None) -> list[Any]:
            """The chosen step's text: in the text box, or Finalise's in its own fields."""
            steps = repo.get_steps(run_id) if run_id else []
            record = next((r for r in steps if r.step.index == index), None)
            text = _editable_text(record) if record is not None else None
            if record is None or text is None:
                return [
                    gr.Textbox(value="", visible=True),
                    gr.Column(visible=False),
                    *[""] * 4,
                    gr.Textbox(value="", visible=False),
                    None,
                ]
            parsed = parse_finalise(text) if record.step.kind == "title" else None
            if parsed is None or isinstance(parsed, str):
                chapter_title = record.display_title if record.step.kind == "chapter" else None
                return [
                    gr.Textbox(value=text, visible=True),
                    gr.Column(visible=False),
                    *[""] * 4,
                    gr.Textbox(
                        value=chapter_title or "",
                        visible=record.step.kind == "chapter",
                    ),
                    LoadedEdit(
                        record.step.index,
                        text,
                        fields=False,
                        chapter_title=chapter_title,
                    ),
                ]
            return [
                gr.Textbox(value="", visible=False),
                gr.Column(visible=True),
                parsed.title,
                parsed.teaser,
                parsed.synopsis,
                parsed.author_notes,
                gr.Textbox(value="", visible=False),
                LoadedEdit(record.step.index, text, fields=True),
            ]

        def save_edit(
            run_id: str | None,
            loaded: LoadedEdit | None,
            text: str | None,
            title: str | None,
            teaser: str | None,
            synopsis: str | None,
            notes: str | None,
            chapter_title: str | None | object = _KEEP_CHAPTER_TITLE,
        ) -> LoadedEdit:
            """Save the edited text (or title) as the step's new version; returns what's loaded."""
            if not loaded:
                raise gr.Error("Choose a step to edit")
            with review_lock:
                run = repo.get_run(run_id) if run_id else None
                if run is None or run.status in ACTIVE_STATUSES or jobs.is_active(run.id):
                    raise gr.Error("Editing is available once nothing is running for this run")
                record = next(
                    (r for r in repo.get_steps(run.id) if r.step.index == loaded.step_index), None
                )
                current = _editable_text(record) if record is not None else None
                if record is None or current is None:
                    raise gr.Error("This step can't be edited now")
                label = _edit_label(record)
                is_chapter = record.step.kind == "chapter"
                current_title = record.display_title if is_chapter else None
                if current != loaded.text or (is_chapter and current_title != loaded.chapter_title):
                    raise gr.Error(
                        f"{label} has changed since you opened it. Copy your changes, then "
                        "Discard changes to load the new text"
                    )
                if loaded.fields:
                    finalise = _finalise_from_fields(title, teaser, synopsis, notes)
                    if finalise == parse_finalise(current):
                        gr.Info("No changes to save")
                        return loaded
                    output = format_finalise(finalise)
                    repo.edit_step(run.id, record.step.index, output=output, finalise=finalise)
                    gr.Info(f"Saved your edit to {label}")
                    return loaded._replace(text=output)
                output = (text or "").strip()
                if not output:
                    raise gr.Error("The text is empty")
                if is_chapter:
                    wanted_title = (
                        loaded.chapter_title
                        if chapter_title is _KEEP_CHAPTER_TITLE
                        else normalize_title(str(chapter_title or ""))
                    )
                else:
                    wanted_title = None
                text_changed = output != current
                title_changed = is_chapter and wanted_title != loaded.chapter_title
                if not text_changed and not title_changed:
                    gr.Info("No changes to save")
                    return loaded
                if not text_changed and record.status == "done":
                    repo.set_chapter_title(run.id, record.step.index, wanted_title)
                    gr.Info(f"Saved the title of {label}")
                    return loaded._replace(chapter_title=wanted_title)
                parsed = parse_finalise(output) if record.step.kind == "title" else None
                if isinstance(parsed, str) and record.status == "done":
                    raise gr.Error(f"Can't save {label}: {parsed}")
                finalise = parsed if isinstance(parsed, Finalise) else None
                if is_chapter:
                    repo.edit_step(
                        run.id,
                        record.step.index,
                        output=output,
                        finalise=finalise,
                        chapter_title=wanted_title,
                    )
                else:
                    repo.edit_step(run.id, record.step.index, output=output, finalise=finalise)
            gr.Info(f"Saved your edit to {label}")
            return loaded._replace(
                text=output, chapter_title=wanted_title if is_chapter else loaded.chapter_title
            )

        def clear_edit() -> None:
            """Forget the chosen step when another run is selected."""

        def stop(run_id: str | None) -> None:
            """Stop what's being written for the run (a step, or a Revise round)."""
            if run_id and not jobs.cancel(run_id):
                gr.Warning("Run is not active")

        def confirm_delete() -> tuple[Any, Any]:
            return gr.Button(visible=False), gr.Button(visible=True)

        def delete(run_id: str | None) -> None:
            if run_id:
                jobs.cancel(run_id)
                with exports_lock:
                    repo.delete_run(run_id)
                    delete_exports(run_id, config.exports_dir)

        def load_title(run_id: str | None) -> str:
            """The run's own title, for the Title box."""
            run = repo.get_run(run_id) if run_id else None
            return (run.custom_title or "") if run else ""

        def save_title(run_id: str | None, value: str | None) -> str:
            """Give the story its own title, or none (Finalise's); tidies the box."""
            run = repo.get_run(run_id) if run_id else None
            if run is None:
                raise gr.Error("That run no longer exists")
            title = " ".join((value or "").split())
            repo.set_custom_title(run.id, title or None)
            gr.Info(f"Titled {title}" if title else "Title cleared: it goes by Finalise's")
            return title

        def set_published(run_id: str | None, value: bool) -> None:
            """Put the story in the Library, or take it out."""
            run = repo.get_run(run_id) if run_id else None
            if run is None:
                raise gr.Error("That run no longer exists")
            if value and not any(
                r.step.kind == "chapter" and r.output for r in repo.get_steps(run.id)
            ):
                raise gr.Error("Publish a story once it has a chapter")
            repo.set_published(run.id, value)
            gr.Info(
                f"Published: {story_title(run)} is in the Library"
                if value
                else f"{story_title(run)} is no longer in the Library"
            )

        # --- Genres ---

        def load_genres() -> list[Any]:
            """Both tabs' genre choices afresh, the New story form showing the first genre."""
            catalogue = repo.list_genres()
            choices = _genre_choices(catalogue)
            first = catalogue[0] if catalogue else Genre("")
            return [
                gr.Dropdown(choices=choices, value=catalogue[0].id if catalogue else None),
                None,  # no story's genre carried over
                *(prefill := _prefill(first, guidance_slots)),
                prefill,
                *genre_list_values(catalogue),
                *genre_form(None),
            ]

        def genre_list_values(catalogue: Sequence[Genre]) -> list[Any]:
            """The Genres tab's list, and its rows' ids."""
            return [_genre_table(catalogue), [g.id for g in catalogue]]

        def genre_form(chosen: Genre | None, *, copy: bool = False) -> list[Any]:
            """
            The Genres tab's form showing `chosen` (None: blank, for a new genre).

            `copy`: as a new genre, named as its copy, to save as one.
            """
            shown = chosen or Genre("")
            editing = chosen if chosen is not None and not copy else None
            return [
                editing.id if editing else None,
                f"{shown.name} (copy)" if copy else shown.name,
                shown.context_name,
                shown.background,
                *[shown.guidance.get(prompt_name, "") for prompt_name, _ in guidance_slots],
                _unused_guidance_note(shown, guidance_slots),
                gr.Button(visible=editing is not None),
                gr.Button(visible=False),
                _genre_form_title(editing, copy_of=shown.name if copy else None),
                gr.Button(visible=editing is not None),
                chosen.id if chosen is not None and copy else None,
            ]

        def pick_genre(genre_id: str | None) -> list[Any]:
            chosen = repo.get_genre(genre_id) if genre_id else None
            if genre_id and chosen is None:
                gr.Warning("That genre no longer exists")
            return genre_form(chosen)

        def select_genre(ids: list[str], evt: gr.SelectData) -> list[Any]:
            """Edit the genre whose row was chosen in the list."""
            return pick_genre(_row_id(ids, evt, {g.name: g.id for g in repo.list_genres()}))

        def new_genre() -> list[Any]:
            return genre_form(None)

        def copy_genre(editing: str | None) -> list[Any]:
            """The form showing the genre it's editing as a new one, to save as a copy."""
            chosen = repo.get_genre(editing) if editing else None
            if chosen is None:
                raise gr.Error("Choose a genre in the list to copy")
            return genre_form(chosen, copy=True)

        def save_genre(
            editing: str | None,
            new_story_genre: str | None,
            carried: StoryGenre | None,
            copied: str | None,
            name: str | None,
            context_name: str | None,
            context: str | None,
            *guidance: str | None,
        ) -> list[Any]:
            """
            Save the form as a new genre, or over the one it's editing (maybe renamed).

            An empty context name is saved as the name: the two are separate once saved.
            """
            name = (name or "").strip()
            if not name:
                raise gr.Error("Give the genre a name")
            previous = repo.get_genre(editing) if editing else None
            if editing and previous is None:
                raise gr.Error("The genre you were editing no longer exists")
            # keep guidance for prompts the form has no box for (see _unused_guidance_note),
            # a copy's from the genre it copied
            source = previous or (repo.get_genre(copied) if copied else None)
            slots = {prompt_name for prompt_name, _ in guidance_slots}
            kept = {k: v for k, v in (source.guidance if source else {}).items() if k not in slots}
            saved = Genre(
                id=previous.id if previous else new_genre_id(),
                name=name,
                context_name=(context_name or "").strip() or name,
                background=(context or "").strip(),
                guidance={
                    **kept,
                    **{
                        prompt_name: value.strip()
                        for (prompt_name, _), value in zip(guidance_slots, guidance, strict=True)
                        if value and value.strip()
                    },
                },
            )
            try:
                repo.save_genre(saved)
            except ValueError as e:
                raise gr.Error(str(e)) from e
            gr.Info(f"Saved {name}")
            catalogue = repo.list_genres()
            # by id, so the New story form's choice survives a rename
            return [
                *genre_list_values(catalogue),
                gr.Dropdown(
                    choices=_new_story_genre_choices(catalogue, carried), value=new_story_genre
                ),
                *genre_form(saved),
            ]

        def confirm_delete_genre() -> tuple[Any, Any]:
            return gr.Button(visible=False), gr.Button(visible=True)

        def delete_genre(
            editing: str | None, new_story_genre: str | None, carried: StoryGenre | None
        ) -> list[Any]:
            if editing and (gone := repo.get_genre(editing)) is not None:
                repo.delete_genre(editing)
                gr.Info(f"Deleted {gone.name}")
            catalogue = repo.list_genres()
            return [
                *genre_list_values(catalogue),
                gr.Dropdown(
                    choices=_new_story_genre_choices(catalogue, carried),
                    value=None if new_story_genre == editing else new_story_genre,
                ),
                *genre_form(None),
            ]

        # --- Lore ---

        def setting_form(chosen: Setting | None, *, copy: bool = False) -> list[Any]:
            """
            The Lore tab's form showing `chosen` (None: blank, for a new setting).

            `copy`: as a new setting, named as its copy, to save as one. It starts with
            nothing added by stories: they're the original's.
            """
            shown = chosen or Setting("")
            editing = chosen if chosen is not None and not copy else None
            additions = repo.setting_additions(editing.id) if editing else []
            return [
                editing.id if editing else None,
                f"{shown.name} (copy)" if copy else shown.name,
                shown.folder,
                shown.glossary or "",
                shown.canon,
                _setting_info(shown, workspace.config_dir, additions) if chosen else "",
                gr.CheckboxGroup(
                    choices=list(
                        zip(_addition_labels(additions), (a.run_id for a in additions), strict=True)
                    ),
                    value=[a.run_id for a in additions if a.included],
                ),
                _additions_markdown(additions),
                gr.Button(visible=editing is not None),
                gr.Button(visible=False),
                _setting_form_title(editing, copy_of=shown.name if copy else None),
                gr.Button(visible=editing is not None),
                [a.run_id for a in additions],
                gr.Dropdown(
                    choices=_story_choices(outside_settings()) if editing else [],
                    value=None,
                    visible=editing is not None,
                ),
                gr.Button(visible=editing is not None),
            ]

        def outside_settings() -> list[RunRecord]:
            """The finished stories without lore, newest first: any can be added to a setting."""
            with_lore = repo.runs_with_lore()
            return [
                r for r in repo.list_runs() if r.status == "completed" and r.id not in with_lore
            ]

        def setting_dropdowns(
            catalogue: Sequence[Setting], new_story_setting: str | None
        ) -> list[Any]:
            """The Lore tab's list (and its rows' ids), and the New story form's Setting."""
            ids = {s.id for s in catalogue}
            return [
                _setting_table(catalogue),
                [s.id for s in catalogue],
                gr.Dropdown(
                    choices=_setting_choices(catalogue),
                    value=new_story_setting if new_story_setting in ids else NO_SETTING,
                    visible=bool(catalogue),
                ),
            ]

        def load_settings(new_story_setting: str | None) -> list[Any]:
            """Both tabs' setting choices afresh, e.g. changed in another browser tab."""
            catalogue = repo.list_settings()
            return [*setting_dropdowns(catalogue, new_story_setting), *setting_form(None)]

        def pick_setting(setting_id: str | None) -> list[Any]:
            chosen = repo.get_setting(setting_id) if setting_id else None
            if setting_id and chosen is None:
                gr.Warning("That setting no longer exists")
            return setting_form(chosen)

        def select_setting(ids: list[str], evt: gr.SelectData) -> list[Any]:
            """Edit the setting whose row was chosen in the list."""
            return pick_setting(_row_id(ids, evt, {s.name: s.id for s in repo.list_settings()}))

        def new_setting() -> list[Any]:
            return setting_form(None)

        def copy_setting(editing: str | None) -> list[Any]:
            """The form showing the setting it's editing as a new one, to save as a copy."""
            chosen = repo.get_setting(editing) if editing else None
            if chosen is None:
                raise gr.Error("Choose a setting in the list to copy")
            return setting_form(chosen, copy=True)

        def save_setting(
            editing: str | None,
            new_story_setting: str | None,
            name: str | None,
            folder: str | None,
            glossary: str | None,
            canon: str | None,
        ) -> list[Any]:
            """Save the form as a new setting, or over the one it's editing."""
            name = (name or "").strip()
            if not name:
                raise gr.Error("Give the setting a name")
            if name.casefold() == NO_SETTING.casefold():
                raise gr.Error("A setting can't be called None: the New story form's no setting")
            if (glossary or "").strip() and not (folder or "").strip():
                raise gr.Error("The glossary is a file in the setting's folder: give it a folder")
            if editing and repo.get_setting(editing) is None:
                raise gr.Error("The setting you were editing no longer exists")
            saved = Setting(
                id=editing or new_setting_id(),
                name=name,
                folder=(folder or "").strip(),
                glossary=(glossary or "").strip() or None,
                canon=(canon or "").strip(),
            )
            try:
                repo.save_setting(saved)
            except ValueError as e:
                raise gr.Error(str(e)) from e
            gr.Info(f"Saved {name}")
            return [
                *setting_dropdowns(repo.list_settings(), new_story_setting),
                *setting_form(saved),
            ]

        def confirm_delete_setting() -> tuple[Any, Any]:
            return gr.Button(visible=False), gr.Button(visible=True)

        def delete_setting(editing: str | None, new_story_setting: str | None) -> list[Any]:
            with review_lock:
                if editing and (gone := repo.get_setting(editing)) is not None:
                    repo.delete_setting(editing)
                    gr.Info(f"Deleted {gone.name}")
            return [
                *setting_dropdowns(repo.list_settings(), new_story_setting),
                *setting_form(None),
            ]

        def include_additions(
            editing: str | None, shown: list[str] | None, included: list[str] | None
        ) -> tuple[str, Any]:
            """
            Tick or untick what the setting's stories added: the setting's note, and the list.

            Only the additions `shown` change: one added since the form was shown is kept.
            """
            setting = repo.get_setting(editing) if editing else None
            if setting is None:
                return "", gr.update()
            chosen, listed = set(included or []), set(shown or [])
            additions = repo.setting_additions(setting.id)
            for addition in additions:
                if addition.run_id in listed and addition.included != (addition.run_id in chosen):
                    repo.set_adds_to_setting(addition.run_id, addition.run_id in chosen)
            additions = repo.setting_additions(setting.id)
            return (
                _setting_info(setting, workspace.config_dir, additions),
                _additions_markdown([a for a in additions if a.run_id in listed]),
            )

        def attach_story(editing: str | None, run_id: str | None) -> list[Any]:
            """
            Add a story finished without lore to the setting the form's editing.

            The story now reads the setting's lore as it is (only in the steps run from now).
            Its Setting lore is written to review first: accepting or editing that draft adds
            it to the setting. A new setting with no lore yet takes its first lore from the
            first story added.
            """
            if not run_id:
                raise gr.Error("Choose a story to add")
            with review_lock:
                setting = repo.get_setting(editing) if editing else None
                if setting is None:
                    raise gr.Error("Choose a setting in the list to add the story to")
                run = repo.get_run(run_id)
                if run is None:
                    raise gr.Error("That story no longer exists")
                if run.lore is not None:
                    # its planning replays the lore it has: two would muddle what's canon
                    raise gr.Error(
                        "That story is set in a setting already"
                        if run.lore.setting_id
                        else "That story has lore already, from config.yaml's old `lore` list"
                    )
                if run.status != "completed" or jobs.is_active(run.id):
                    raise gr.Error("Only a finished story can be added to a setting")
                if any(r.status in ("working", "ready") for r in repo.get_rounds(run.id)):
                    raise gr.Error("Decide on the story's proposed edits first")
                try:
                    lore = load_setting(
                        setting,
                        workspace.config_dir,
                        repo.setting_additions(setting.id),
                        allow_empty=True,
                    )
                except LoreError as e:
                    raise gr.Error(str(e)) from e
                lore = replace(lore, attached=True)
                start, added = plan_completion(
                    workspace, replace(run, lore=lore), repo.get_steps(run.id)
                )
                setting_step = next((step for step in added if step.kind == "setting_lore"), None)
                if setting_step is None:
                    raise gr.Error(
                        "The pipeline in config.yaml has no `type: setting_lore` step after "
                        "this story's last step, to write what it adds to the setting"
                    )
                repo.attach_to_setting(run.id, lore)
                repo.replace_steps_from(run.id, start, with_attached_lore(added, lore))
                # written, then paused for review in the Lore tab, even in a one-shot story
                repo.set_review_required(run.id, setting_step.index)
                jobs.submit(run.id)
            gr.Info(
                f"Added {story_title(run)} to {setting.name}: review its Setting lore before "
                "it becomes part of the setting"
            )
            return setting_form(setting)

        # --- Library ---

        def refresh_library(page: str | None) -> str:
            """The reader's page read afresh, e.g. with stories published since it was shown."""
            return page_html(repo, location_of(page))

        def publish_site() -> Iterator[str]:
            """
            Publish the Library's stories to their Cloudflare Pages site (as `just publish`).

            Each step shows in the status as it starts, and stays with the outcome (with any
            warning); publishing takes a minute or so.
            """
            lines: queue.Queue[str | None] = queue.Queue()
            outcome: list[str] = []

            def work() -> None:
                try:
                    published = publish_library(
                        repo, config.publish, theme=config.ui.theme, log=lines.put
                    )
                    url = published.url
                    outcome.append(
                        f"Published to [{url}]({url}), behind a password."
                        if published.confirmed
                        else f"Published to [{url}]({url}). Its password isn't confirmed: check "
                        "it asks for one in a browser before sharing the URL."
                    )
                except PublishError as e:
                    outcome.append(f"**Not published:** {e}")
                finally:
                    lines.put(None)

            threading.Thread(target=work, daemon=True).start()
            shown: list[str] = []
            while (line := lines.get()) is not None:
                # a step, as it starts; a warning is a sentence of its own
                shown.append(line if line.endswith(".") else f"{line}…")
                yield "  \n".join(shown)
            yield "  \n".join(
                [
                    *shown,
                    outcome[0]
                    if outcome
                    else "**Not published:** it stopped unexpectedly (see the server's log)",
                ]
            )

        continue_btn.click(continue_run, inputs=selected_run).then(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        stop_btn.click(stop, inputs=selected_run).then(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        retry_btn.click(retry_request, inputs=selected_run).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        work_boxes: list[Any] = [
            work_model,
            work_reasoning,
            work_max_tokens,
            work_temperature,
            work_min_p,
        ]
        send_btn.click(
            send_work,
            inputs=[
                selected_run,
                work_action,
                work_steps,
                work_box,
                *work_boxes,
                work_editor_style,
            ],
            outputs=work_box,
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        for button, review_fn in (
            (accept_btn, accept_review),
            (accept_finish_btn, accept_finish),
        ):
            button.click(review_fn, inputs=selected_run).success(
                force_render, inputs=render_inputs, outputs=view_outputs
            )
        work_chat.change(None, js=SCROLL_TO_LATEST_REPLY)
        cancel_review_btn.click(cancel_review, inputs=selected_run).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        restore_version_btn.click(
            restore_version, inputs=[selected_run, work_steps, restore_choice]
        ).success(lambda: None, outputs=restore_choice).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        # a request's boxes start from what it works on, chosen afresh with the step in review
        work_defaults_outputs: list[Any] = [*work_boxes, work_note]
        work_focus.change(reset_work, inputs=selected_run, outputs=work_steps).then(
            work_defaults,
            inputs=[selected_run, work_action, work_steps],
            outputs=work_defaults_outputs,
        )

        def keep_chosen(chosen: list[int] | None) -> list[int] | None:
            return chosen

        work_steps.change(keep_chosen, inputs=work_steps, outputs=work_chosen)
        work_steps.input(
            work_defaults,
            inputs=[selected_run, work_action, work_steps],
            outputs=work_defaults_outputs,
        )
        work_switches: list[Any] = [work_kind, work_with_editor, work_from_text]
        contradictions_btn.click(
            use_contradictions,
            inputs=selected_run,
            outputs=[*work_switches, work_action, work_steps, work_box],
        ).success(
            work_defaults,
            inputs=[selected_run, work_action, work_steps],
            outputs=work_defaults_outputs,
        )
        for chooser in work_switches:
            chooser.input(
                choose_action,
                inputs=work_switches,
                outputs=[work_action, work_with_editor, work_from_text, work_box],
            ).then(
                work_defaults,
                inputs=[selected_run, work_action, work_steps],
                outputs=work_defaults_outputs,
            )
        settings_values: list[Any] = [
            settings_model,
            settings_words,
            settings_temperature,
            settings_min_p,
            settings_max_tokens,
            settings_reasoning,
            settings_editor_model,
            settings_editor_reasoning,
            settings_editor_max_tokens,
        ]
        settings_btn.click(
            save_settings,
            inputs=[selected_run, settings_steps, *settings_values],
            outputs=[*settings_values, settings_note],
        ).success(force_render, inputs=render_inputs, outputs=view_outputs).success(
            work_defaults,
            inputs=[selected_run, work_action, work_steps],
            outputs=work_defaults_outputs,
        )
        settings_steps.change(
            choose_settings_steps,
            inputs=[selected_run, settings_steps],
            outputs=[
                settings_note,
                settings_editor,
                settings_editor_model,
                settings_editor_reasoning,
                settings_editor_max_tokens,
            ],
        )
        review_again_btn.click(review_again, inputs=[selected_run, rework_step]).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        fork_btn.click(fork, inputs=[selected_run, rework_step], outputs=selected_run).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        selected_run.change(
            clear_choices,
            outputs=[
                settings_steps,
                rework_step,
                *settings_values,
                settings_note,
                restore_choice,
                work_box,
                past_round,
            ],
        )
        apply_btn.click(apply_ticked, inputs=[selected_run, proposal_key, ticked, to_redo]).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        copy_btn.click(
            apply_ticked_to_copy,
            inputs=[selected_run, proposal_key, ticked, to_redo],
            outputs=selected_run,
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        reject_btn.click(reject_all, inputs=[selected_run, proposal_key]).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        selected_run.change(sees_all_setting, inputs=selected_run, outputs=settings_sees_all)
        # .input: the run's own value, shown on selecting it, isn't a change to save
        settings_sees_all.input(set_sees_all, inputs=[selected_run, settings_sees_all])
        past_view_outputs: list[Any] = [past_view, reopen_btn, restore_btn]
        past_round.change(view_round, inputs=[selected_run, past_round], outputs=past_view_outputs)
        for button, action in ((reopen_btn, reopen_past), (restore_btn, restore_past)):
            button.click(action, inputs=[selected_run, past_round]).success(
                force_render, inputs=render_inputs, outputs=view_outputs
            ).then(view_round, inputs=[selected_run, past_round], outputs=past_view_outputs)
        edit_outputs: list[Any] = [
            edit_text,
            finalise_fields,
            edit_title,
            edit_teaser,
            edit_synopsis,
            edit_notes,
            edit_chapter_title,
            edit_loaded,
        ]
        selected_run.change(clear_edit, outputs=edit_step)
        edit_step.change(load_edit, inputs=[selected_run, edit_step], outputs=edit_outputs)
        discard_edit_btn.click(load_edit, inputs=[selected_run, edit_step], outputs=edit_outputs)
        save_edit_btn.click(
            save_edit,
            inputs=[
                selected_run,
                edit_loaded,
                edit_text,
                edit_title,
                edit_teaser,
                edit_synopsis,
                edit_notes,
                edit_chapter_title,
            ],
            outputs=edit_loaded,
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        delete_btn.click(confirm_delete, outputs=[delete_btn, confirm_delete_btn])
        confirm_delete_btn.click(delete, inputs=selected_run).then(
            lambda: None, outputs=selected_run
        ).then(force_render, inputs=render_inputs, outputs=view_outputs)
        selected_run.change(load_title, inputs=selected_run, outputs=title_box)
        copy_story_btn.click(copy_whole_story, inputs=selected_run, outputs=selected_run).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        fill_titles_btn.click(backfill_titles, inputs=selected_run).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        save_title_btn.click(
            save_title, inputs=[selected_run, title_box], outputs=title_box
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        title_box.submit(save_title, inputs=[selected_run, title_box], outputs=title_box).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        # `input` (user changes only), so a render setting the box doesn't publish anything
        published.input(set_published, inputs=[selected_run, published]).then(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        library_tab.select(refresh_library, inputs=reader, outputs=reader)
        publish_btn.click(publish_site, outputs=publish_status, concurrency_limit=1)
        app.load(refresh_library, inputs=reader, outputs=reader)
        genre_form_outputs: list[Any] = [
            editing_genre,
            genre_name_box,
            genre_context_box,
            genre_background_box,
            *genre_guidance_boxes,
            genre_note,
            delete_genre_btn,
            confirm_delete_genre_btn,
            genre_form_title,
            copy_genre_btn,
            copied_genre,
        ]
        genre_list.select(select_genre, inputs=genre_ids, outputs=genre_form_outputs)
        new_genre_btn.click(new_genre, outputs=genre_form_outputs)
        copy_genre_btn.click(copy_genre, inputs=editing_genre, outputs=genre_form_outputs)
        save_genre_btn.click(
            save_genre,
            inputs=[
                editing_genre,
                genre,
                story_genre,
                copied_genre,
                genre_name_box,
                genre_context_box,
                genre_background_box,
                *genre_guidance_boxes,
            ],
            outputs=[genre_list, genre_ids, genre, *genre_form_outputs],
        )
        delete_genre_btn.click(
            confirm_delete_genre, outputs=[delete_genre_btn, confirm_delete_genre_btn]
        )
        confirm_delete_genre_btn.click(
            delete_genre,
            inputs=[editing_genre, genre, story_genre],
            outputs=[genre_list, genre_ids, genre, *genre_form_outputs],
        )
        setting_form_outputs: list[Any] = [
            editing_setting,
            setting_name_box,
            setting_folder_box,
            setting_glossary_box,
            setting_canon_box,
            setting_note,
            setting_added,
            setting_added_text,
            delete_setting_btn,
            confirm_delete_setting_btn,
            setting_form_title,
            copy_setting_btn,
            shown_additions,
            attach_story_box,
            attach_story_btn,
        ]

        def sync_setting_review(setting_id: str | None) -> str:
            return _setting_review_key(repo, setting_id)

        def refresh_setting_review(current: str | None) -> Any:
            if not current:
                return gr.update()
            fresh = _setting_review_key(repo, current.split("|", 1)[0])
            return fresh if fresh != current else gr.update()

        setting_list.select(select_setting, inputs=setting_ids, outputs=setting_form_outputs).then(
            sync_setting_review, inputs=editing_setting, outputs=setting_review_key
        )
        new_setting_btn.click(new_setting, outputs=setting_form_outputs).then(
            sync_setting_review, inputs=editing_setting, outputs=setting_review_key
        )
        copy_setting_btn.click(
            copy_setting, inputs=editing_setting, outputs=setting_form_outputs
        ).then(sync_setting_review, inputs=editing_setting, outputs=setting_review_key)
        save_setting_btn.click(
            save_setting,
            inputs=[
                editing_setting,
                lore_choice,
                setting_name_box,
                setting_folder_box,
                setting_glossary_box,
                setting_canon_box,
            ],
            outputs=[setting_list, setting_ids, lore_choice, *setting_form_outputs],
        ).then(setting_stories, inputs=lore_choice, outputs=stories_view).then(
            sync_setting_review, inputs=editing_setting, outputs=setting_review_key
        )
        delete_setting_btn.click(
            confirm_delete_setting, outputs=[delete_setting_btn, confirm_delete_setting_btn]
        )
        confirm_delete_setting_btn.click(
            delete_setting,
            inputs=[editing_setting, lore_choice],
            outputs=[setting_list, setting_ids, lore_choice, *setting_form_outputs],
        ).then(setting_stories, inputs=lore_choice, outputs=stories_view).then(
            sync_setting_review, inputs=editing_setting, outputs=setting_review_key
        )
        setting_added.input(
            include_additions,
            inputs=[editing_setting, shown_additions, setting_added],
            outputs=[setting_note, setting_added_text],
        ).then(setting_stories, inputs=lore_choice, outputs=stories_view).then(
            sync_setting_review, inputs=editing_setting, outputs=setting_review_key
        )
        attach_story_btn.click(
            attach_story,
            inputs=[editing_setting, attach_story_box],
            outputs=setting_form_outputs,
        ).then(setting_stories, inputs=lore_choice, outputs=stories_view).then(
            sync_setting_review, inputs=editing_setting, outputs=setting_review_key
        )
        app.load(
            load_settings,
            inputs=lore_choice,
            outputs=[setting_list, setting_ids, lore_choice, *setting_form_outputs],
        ).then(setting_stories, inputs=lore_choice, outputs=stories_view).then(
            sync_setting_review, inputs=editing_setting, outputs=setting_review_key
        )
        timer.tick(
            refresh_setting_review,
            inputs=setting_review_key,
            outputs=setting_review_key,
        )
        # genres may have changed since the app was built (e.g. in another browser tab)
        app.load(
            load_genres,
            outputs=[
                genre,
                story_genre,
                background,
                *guidance_boxes,
                genre_prefill,
                genre_list,
                genre_ids,
                *genre_form_outputs,
            ],
        )

    return app


def _step_row_label(step: PipelineStep) -> str:
    return f"{step.label} (all chapters)" if step.is_chapters else step.label


def _default_model_info(step: PipelineStep, planner_model: str, writer_model: str) -> str:
    if step.config.model:
        return f"(default) = {step.config.model} (from config)"
    if step.uses_writer:
        return f"(default) = {writer_model or 'the writer model'}"
    return f"(default) = {planner_model or 'the planner model'}"


def _guidance_slots(workspace: Workspace) -> list[tuple[str, str]]:
    """(prompt name, label) for each prompt that takes genre guidance, in pipeline order."""
    slots: dict[str, str] = {}
    for step in workspace.config.steps:
        if step.is_chapters:
            positions = ("first chapter", "middle chapters", "last chapter")
            labelled = [
                (name, f"{step.label}: {position} ({name})")
                for name, position in zip(step.prompt_names, positions, strict=True)
            ]
        else:
            labelled = [
                (name, step.label if name == step.name else f"{step.label} ({name})")
                for name in step.prompt_names
            ]
        for name, label in labelled:
            if has_guidance_slot(workspace.prompts.get(name, "")):
                slots.setdefault(name, label)
    # both editor styles take the editor's guidance
    if any(
        has_guidance_slot(workspace.prompts.get(name, ""))
        for name in (EDITOR_PROMPT, EDITOR_DESLOP_PROMPT)
    ):
        slots.setdefault(EDITOR_PROMPT, "Editor (if on)")
    if has_guidance_slot(workspace.prompts.get(REVISE_STORY_PROMPT, "")):
        slots.setdefault(REVISE_STORY_PROMPT, "Suggest edits chat")
    return list(slots.items())


def _genre_choices(genres: Iterable[Genre]) -> list[tuple[str, str]]:
    """A genre dropdown's choices: each genre's name, for its id."""
    return [(genre.name, genre.id) for genre in genres]


def _prefill(genre: Genre, slots: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """What the New story form fills in from `genre`: its background, then its guidance."""
    return (genre.background, *(genre.guidance.get(prompt_name, "") for prompt_name, _ in slots))


def _new_story_genre_choices(
    genres: Iterable[Genre], carried: StoryGenre | None
) -> list[tuple[str, str]]:
    """The New story form's genre choices: the Genres tab's, and any carried over."""
    story = [(f"{carried.name} (from the story)", STORY_GENRE)] if carried else []
    return [*_genre_choices(genres), *story]


def _unused_guidance_note(genre: Genre, slots: Sequence[tuple[str, str]]) -> str:
    """A note on the genre's guidance for prompts that take none now, if it has any."""
    boxed = {prompt_name for prompt_name, _ in slots}
    if not (unused := [name for name in genre.guidance if name not in boxed]):
        return ""
    names = ", ".join(f"`{name}`" for name in unused)
    return (
        f"It also has guidance for {names}, which no prompt in the pipeline takes now (none "
        f"with a `{GUIDANCE_SLOT}` slot): it's kept, but not used."
    )


def _fingerprint(runs: list[RunRecord], selected: RunRecord | None, *, active: bool) -> str:
    """Changes whenever the workspace view would; `active`: the selected run has a job."""
    parts = [
        f"{r.id}:{r.status}:{r.steps_done}:{r.custom_title}:{r.title}:{r.published_at is not None}"
        for r in runs
    ]
    if selected is not None:
        parts.append(f"selected={selected.id}:{selected.updated_at.isoformat()}:{active}")
    return "|".join(parts)


def _step_model_overrides(
    pipeline: list[PipelineStep], run: RunRecord, steps: list[StepRecord]
) -> list[str]:
    """Per-step model dropdown values that reproduce the models a run actually used."""
    values: list[str] = []
    for pipeline_step in pipeline:
        used = [r.step.model_id for r in steps if r.step.name == pipeline_step.name]
        run_default = run.writer_model if pipeline_step.uses_writer else run.planner_model
        default = pipeline_step.config.model or run_default
        # steps the run didn't have (pipeline changed since) fall back to the default
        values.append(used[0] if used and used[0] != default else DEFAULT_CHOICE)
    return values


def _revise_model(run: RunRecord) -> str:
    """The Revise chat's default model: the writer's, or the planner's while it's being written."""
    return run.writer_model if run.status == "completed" else run.planner_model


_EDIT_ICONS = {
    "proposed": "•",
    "applied": "✅",
    "rejected": "✖️",
    "stale": "⚠️ stale",
    "redo": "🔁",
}


def _round_is_stale(last: RevisionRound, steps: Sequence[StepRecord]) -> bool:
    """Whether the story changed since the round opened, so its request is out of date."""
    for step in steps:
        previous = step.output if not step.versions else None
        for version in step.versions:
            changed = version.output is not None and version.output != previous
            if version.created_at > last.created_at and (version.source != "editor" or changed):
                return True
            if version.output is not None:
                previous = version.output
    if last.targets is None:
        return False
    by_index = {step.step.index: step for step in steps}
    return any(
        (target := by_index.get(index)) is None or target.status not in ("done", "review")
        for index in last.targets
    )


def _retry_kind(
    run: RunRecord,
    steps: Sequence[StepRecord],
    rounds: Sequence[RevisionRound],
    *,
    active: bool,
) -> str | None:
    """What Retry repeats: `"round"` or `"run"` for the latest HTTP failure, else None."""
    if active or run.status not in REVISABLE_STATUSES:
        return None
    if any(r.status in ("working", "ready") for r in rounds):
        return None
    last = rounds[-1] if rounds else None
    failed_round = (
        last is not None
        and last.status == "failed"
        and last.retryable
        and not _round_is_stale(last, steps)
    )
    if run.status == "failed" and run.retryable:
        if failed_round and run.finished_at is not None and last.created_at > run.finished_at:
            return "round"
        return "run"
    return "round" if failed_round else None


def _work_header(
    run: RunRecord,
    review: StepRecord | None,
    steps: Sequence[StepRecord],
    open_round: RevisionRound | None,
    *,
    idle: bool,
    setting_exists: bool = True,
) -> str:
    """What the Write tab's working on: the step in review, or the story; and what's waiting."""
    lines: list[str] = []
    if review is not None:
        lines.extend(_review_lines(review, steps, setting_exists=setting_exists))
    elif not idle:
        lines.append(
            f"*Reworking the story is available once nothing is being written; it's {run.status}.*"
        )
    else:
        lines.append(
            "Choose the steps and what to do. **Suggest edits** and **Editor** propose edits "
            "for you to apply or reject: nothing changes until then. **Rewrite** and "
            "**Regenerate** write one step again, putting it back in review."
        )
        if run.status != "completed":
            lines.append(
                "The story isn't finished: edits to its plan shape the chapters still to come. "
                "**Continue** carries on once you've decided on them."
            )
    if open_round is not None and open_round.status == "working":
        what = "the editor pass" if open_round.kind == "editor" else "your message"
        lines.append(f"*Working on {what} ({open_round.model_id})…*")
    elif open_round is not None:
        then = (
            ", then it's accepted and the story carries on"
            if review is not None and review.accepting
            else ""
        )
        lines.append(
            f"**{len(open_round.edits)} proposed edits** below: untick any you don't want, "
            "or tick **Ask again** (with a comment, if you like) to have one proposed again, "
            f"then **Apply ticked**{then}."
        )
    stale = stale_after_chapters(steps) if idle and review is None else []
    if run.status == "completed" and any(r.step.kind == "title" for r in stale):
        lines.append(
            "Chapters have changed since Finalise: choose Finalise and **Regenerate** to "
            "write the title, teaser, synopsis and author's notes again, for your review."
        )
    if run.status == "completed" and (
        lore_steps := [r.step.label for r in stale if r.step.kind in LORE_KINDS]
    ):
        lines.append(
            f"Chapters have changed since {' and '.join(lore_steps)}: choose "
            f"{'it' if len(lore_steps) == 1 else 'them'} and **Regenerate** to gather what the "
            "story establishes about its world again, for your review."
        )
    return "\n\n".join(lines)


def _review_lines(
    record: StepRecord, steps: Sequence[StepRecord], *, setting_exists: bool = True
) -> list[str]:
    if record.pending_feedback is not None:
        return [f"### Revising *{record_label(record)}* on your feedback…"]
    if record.rewrite:
        return [f"### Writing *{record_label(record)}* again with {record.step.model_id}…"]
    lines = [
        f"### Reviewing *{record_label(record)}*\n\nAccept the latest version to carry on, or "
        "rework it below: suggest edits, have the editor go over it, rewrite it on your "
        "message, or regenerate it."
    ]
    if record.step.kind == "setting_lore":
        if record.review_required:
            lines.append(
                "Review its entries and contradictions with earlier stories, then accept it "
                "in the **Lore** tab."
            )
        elif setting_exists:
            lines.append(
                "Review its entries and contradictions with earlier stories in the **Lore** "
                "tab before accepting it."
            )
    if changed := changed_since_draft(steps, record):
        lines.append(
            f"⚠️ {', '.join(changed)} changed after this draft was written: **Regenerate** "
            "writes it again from the text as it is now."
        )
    return lines


def _action_note(action: str) -> str:
    """What a request does, under its boxes (which start from what it uses by default)."""
    notes = {
        SUGGEST_EDITS: "The chat reads the plan and the story written so far, and replies to "
        "your message with edits to the steps chosen, for you to apply or reject, or just "
        "answers. Only what changes is written, so it costs little output. Starts from the "
        "writer's model (the planner's while the story's being written).",
        EDITOR: "Each chapter chosen goes to its editor (`prompts/editor.md`), which proposes "
        "small edits for you to apply or reject. Your message, if any, is a note on what to "
        "look for. Starts from the first chapter's editor (see Step settings).",
        REWRITE: "The step's writer revises it on your message, carrying on the story's "
        "conversation, and replies with the whole step. A done step goes back in review. "
        "Starts from the step's model and settings, which the ones chosen replace.",
        REGENERATE: "Writes the step again from its prompt, from the earlier steps as they "
        "are now: your message isn't used. A done step goes back in review. Starts from the "
        "step's model and settings, which the ones chosen replace.",
    }
    return f"*{notes[action]}*" if action in notes else ""


def _next_after(steps: Sequence[StepRecord], review: StepRecord | None) -> str:
    """Under Accept & continue: the step written next once the one in review is accepted."""
    if review is None:
        return ""
    after = next(
        (r for r in steps if r.step.index > review.step.index and r.status != "done"), None
    )
    return f"Next: *{record_label(after)}*" if after else "Next: the story's finished"


def _editor_style(choice: str | None) -> EditorStyle | None:
    """An Editor style dropdown's choice (DEFAULT_CHOICE, or none: None)."""
    return next((style for style in EDITOR_STYLES if style == choice), None)


def _work_action(kind: str | None, *, with_editor: bool, from_text: bool) -> str:
    """The request (one of WORK_ACTIONS) a kind (WORK_KINDS) and its switch choose."""
    if kind == REWRITE:
        return REWRITE if from_text else REGENERATE
    return EDITOR if with_editor else SUGGEST_EDITS


# the Message box as each request uses it: Regenerate's is greyed out
_MESSAGE_PLACEHOLDERS = {
    SUGGEST_EDITS: "Required: what to ask about or change. The chat replies with edits to "
    "apply or reject (or just answers).",
    EDITOR: "Optional: a note on what the editor should look for.",
    REWRITE: "Required: what should change. The step comes back rewritten whole.",
    REGENERATE: "Not used: Regenerate writes the step from its prompt alone.",
}


def _message_box(action: str, **kwargs: Any) -> Any:
    """The Message box for a request (`kwargs`: the rest of a new one)."""
    used = action != REGENERATE
    return gr.Textbox(
        label="Message" if used else "Message (not used by Regenerate)",
        placeholder=_MESSAGE_PLACEHOLDERS.get(action, ""),
        interactive=used,
        **kwargs,
    )


def _work_choices(steps: Sequence[StepRecord]) -> list[tuple[str, int]]:
    """The steps a request can work on: those written, and the one in review."""
    return [
        (
            f"{record_label(r)} (in review)" if r.status == "review" else record_label(r),
            r.step.index,
        )
        for r in steps
        if r.status == "review" or (r.status == "done" and r.output is not None)
    ]


def _single(steps: Sequence[StepRecord], indexes: Sequence[int] | None) -> StepRecord | None:
    """The one step chosen, if just one is."""
    if not indexes or len(indexes) != 1:
        return None
    return next((r for r in steps if r.step.index == int(indexes[0])), None)


def _round_messages(r: RevisionRound, steps: Sequence[StepRecord]) -> list[dict[str, Any]]:
    """A round in the chat: its request, then its reply, with its edits and what became of them."""
    labels = {s.step.index: record_label(s) for s in steps}
    edits = "\n".join(
        f"- #{e.number} {edit_summary(labels.get(e.step_index, '?'), e.edit)} "
        f"{_EDIT_ICONS[e.status]}"
        for e in r.edits
    )
    messages: list[dict[str, Any]] = []
    if r.reopened_from is not None:
        body = f"Reopened round #{r.reopened_from} ({r.model_id})"
    elif r.kind == "chat":
        messages.append({"role": "user", "content": r.request or ""})
        body = r.reply or ""
    else:
        if r.request:
            messages.append({"role": "user", "content": r.request})
        targets = parts_label([s for s in steps if s.step.index in (r.targets or [])])
        body = f"Editor pass ({r.model_id})" + (f": {targets}" if targets else "")
    if edits:
        body += f"\n\n{edits}"
    elif r.status == "done":
        body += "\n\n*No edits proposed.*" if r.kind == "editor" else ""
    if r.status == "working":
        body += "\n\n*Working…*"
    if r.error:
        body += f"\n\n⚠️ {r.error}"
    messages.append({"role": "assistant", "content": body.strip()})
    return messages


def _work_messages(
    review: StepRecord | None, rounds: Sequence[RevisionRound], steps: Sequence[StepRecord]
) -> list[dict[str, Any]]:
    """
    The Write tab's chat: the step in review's versions, and the rounds since its first.

    In time order, everything before its current version (the latest with text) is folded
    away: replies are collapsed blocks, to click open; what asked for them stays in view.
    With no step in review, it's every round.
    """
    if review is None:
        return [m for r in rounds for m in _round_messages(r, steps)]
    versions = review.versions
    current = max((i for i, v in enumerate(versions) if v.output is not None), default=-1)
    current_at = versions[current].created_at if current >= 0 else None
    items: list[tuple[datetime, list[dict[str, Any]]]] = []
    for i, version in enumerate(versions):
        part = _version_messages(versions, i)
        items.append(
            (version.created_at, _folded(part, _version_label(version)) if i < current else part)
        )
    since = versions[0].created_at if versions else None
    for r in rounds:
        if since is None or r.created_at < since:
            continue
        part = _round_messages(r, steps)
        if current_at is not None and r.created_at < current_at:
            part = _folded(part, f"#{r.round} · {_round_title(r)} ({r.model_id})")
        items.append((r.created_at, part))
    items.sort(key=lambda item: item[0])  # stable: a version before a round made with it
    messages = [m for _, part in items for m in part]
    if not versions and review.output:  # from before versions were recorded
        messages.append({"role": "assistant", "content": review.output})
    if review.rewrite and versions:
        messages.append({"role": "user", "content": _write_again(review.step.model_id)})
        messages.append({"role": "assistant", "content": "*Writing…*"})
    return messages


_EDIT_STATUS_LABELS = {
    "proposed": "• proposed",
    "applied": "✅ applied",
    "rejected": "✖️ rejected",
    "stale": "⚠️ stale",
    "redo": "🔁 sent back to ask again",
}


def _round_title(r: RevisionRound) -> str:
    if r.reopened_from is not None:
        return f"Reopened round #{r.reopened_from}"
    if r.kind == "chat":
        return "Chat"
    # a pass in a chosen style says which, to tell two passes on the same model apart
    return f"Editor pass ({r.editor_style})" if r.editor_style else "Editor pass"


def _round_choices(rounds: Sequence[RevisionRound]) -> list[tuple[str, int]]:
    """Decided rounds with edits, newest first, labelled with what became of them."""
    choices: list[tuple[str, int]] = []
    for r in reversed(rounds):
        if r.status not in ("done", "failed") or not r.edits:
            continue
        counts = [
            f"{n} {_OUTCOMES[status]}"
            for status in ("applied", "rejected", "stale", "redo")
            if (n := sum(e.status == status for e in r.edits))
        ]
        label = f"#{r.round} · {_round_title(r)} · {r.model_id} · {len(r.edits)} edits"
        choices.append((f"{label}: {', '.join(counts)}" if counts else label, r.round))
    return choices


def _round_html(r: RevisionRound, steps: Sequence[StepRecord]) -> str:
    """A past round's edits as diffs, against each chapter's text when they were proposed."""
    records = {s.step.index: s for s in steps}
    parts = [f"<p><strong>{html.escape(_round_title(r))}</strong> · {html.escape(r.model_id)}"]
    if r.request:
        parts.append(f" · “{html.escape(r.request)}”")
    parts.append("</p>")
    current_step: int | None = None
    for e in sorted(r.edits, key=lambda e: (e.step_index, e.number)):
        record = records.get(e.step_index)
        if e.step_index != current_step:
            current_step = e.step_index
            label = record_label(record) if record else "?"
            parts.append(f"<h4>{html.escape(label)}</h4>")
        # no context if the chapter's text from then wasn't kept (a title edit has none)
        text = (
            e.edit.find
            if e.edit.title
            else (text_as_of(record, r.created_at) if record else None) or ""
        )
        comment = f" · “{html.escape(e.comment)}”" if e.comment else ""
        parts.append(
            f"<p>#{e.number} {_TITLE_MARK if e.edit.title else ''}"
            f"{html.escape(e.edit.reason)} · "
            f"{_EDIT_STATUS_LABELS[e.status]}{comment}</p>{edit_diff_html(text, e.edit)}"
        )
    return "".join(parts)


_TOKENS = re.compile(r"\s+|\S+")
_TITLE_MARK = "New title: "  # starts a chapter title edit's label
_DIFF_CONTEXT = 150


def edit_diff_html(text: str, edit: StepEdit) -> str:
    """
    An edit as separate before and after passages, with a little of the chapter around both.

    Words the edit removes are highlighted in the before (`<del class="diff-del">`), words it
    adds in the after (`<ins class="diff-ins">`); a cut shows `[cut]` in the after. Context
    is `<span class="diff-context">` (styled in style.css); everything is escaped. A title
    edit's before is the title it replaces (`(untitled)` if none), with no context.
    """
    if edit.title:
        edit = replace(edit, find=edit.find or "(untitled)")
        text = edit.find
    start = text.find(edit.find)
    lead = trail = ""
    if start >= 0:
        end = start + len(edit.find)
        lead = text[max(0, start - _DIFF_CONTEXT) : start]
        if start > _DIFF_CONTEXT:
            lead = "…" + lead.split(" ", 1)[-1]
        trail = text[end : end + _DIFF_CONTEXT]
        if end + _DIFF_CONTEXT < len(text):
            trail = trail.rsplit(" ", 1)[0] + "…"
    old, new = _TOKENS.findall(edit.find), _TOKENS.findall(edit.replace)
    before: list[str] = []
    after: list[str] = []
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            same = html.escape("".join(old[i1:i2]))
            before.append(same)
            after.append(same)
            continue
        if i2 > i1:
            before.append(f'<del class="diff-del">{html.escape("".join(old[i1:i2]))}</del>')
        if j2 > j1:
            after.append(f'<ins class="diff-ins">{html.escape("".join(new[j1:j2]))}</ins>')
    if not edit.replace:
        after.append('<span class="diff-cut">[cut]</span>')
    context = (_context_html(lead), _context_html(trail))

    def side(label: str, body: list[str]) -> str:
        return (
            f'<div class="diff-side"><div class="diff-label">{label}</div>'
            f'<div class="diff">{context[0]}{"".join(body)}{context[1]}</div></div>'
        )

    return f'<div class="diff-pair">{side("Before", before)}{side("After", after)}</div>'


def _context_html(text: str) -> str:
    return f'<span class="diff-context">{html.escape(text)}</span>' if text else ""


# the Planning tab's first tab, the story's inputs; the others are named by step
PLANNING_OVERVIEW = "*overview"


def _planning_tabs(repo: Repository, key: str, selected: str | None, chosen: gr.State) -> None:
    """
    The Planning tab of run `key` ("run_id:digest"): its inputs, then a tab per planning step.

    The tab `selected` (a step name) stays selected, if the run has it; choosing a tab saves
    its name in `chosen`.
    """
    run_id = key.rpartition(":")[0]
    run = repo.get_run(run_id)
    if run is None:
        return
    records = planning_steps(repo.get_steps(run_id))
    names = {PLANNING_OVERVIEW, *(r.step.name for r in records)}
    with gr.Tabs(selected=selected if selected in names else PLANNING_OVERVIEW):
        with gr.Tab("Overview", id=PLANNING_OVERVIEW) as tab:
            gr.Markdown(planning_overview_markdown(run))
        tab.select(_choose(PLANNING_OVERVIEW), outputs=chosen, queue=False)
        for record in records:
            with gr.Tab(record.step.label, id=record.step.name) as tab:
                gr.Markdown(planning_step_markdown(record))
            tab.select(_choose(record.step.name), outputs=chosen, queue=False)


def _choose(name: str) -> Any:
    def choose() -> str:
        return name

    return choose


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()[:12]


def _edit_cards(repo: Repository, key: str, ticked: gr.State, redo: gr.State) -> None:
    """
    The proposed edits of round `key` ("run_id:round"), one card each by chapter.

    Each card's Apply and Ask again boxes are exclusive (neither: rejected); ticking
    Ask again shows a box for a comment on what to change.
    """
    run_id, _, number = key.rpartition(":")
    current = next((r for r in repo.get_rounds(run_id) if r.round == int(number)), None)
    if current is None:
        return
    records = repo.get_steps(run_id)
    steps = {r.step.index: r for r in records}
    fit = edit_fit(current, records)
    by_step: dict[int, list[RevisionEdit]] = {}
    for proposed in current.edits:
        by_step.setdefault(proposed.step_index, []).append(proposed)
    for step_index, proposals in sorted(by_step.items()):
        record = steps.get(step_index)
        label = record_label(record) if record else "?"
        gr.Markdown(f"#### {label} · {len(proposals)} proposed")
        for proposed in proposals:
            problem = fit.get(proposed.number)
            with gr.Group():
                _edit_card(
                    f"#{proposed.number} {_TITLE_MARK if proposed.edit.title else ''}"
                    f"{proposed.edit.reason}"
                    + (f" ⚠️ no longer fits: edit {problem}" if problem else ""),
                    proposed.number,
                    ticked,
                    redo,
                    applying=problem is None,
                    diff=edit_diff_html(record.output or "" if record else "", proposed.edit),
                )


def _edit_card(
    label: str, number: int, ticked: gr.State, redo: gr.State, *, applying: bool, diff: str
) -> None:
    """
    A proposed edit's card: its Apply and Ask again boxes, exclusive (neither: rejected).

    Ticking Ask again shows a box for a comment on what to change.
    """
    # explicit: Gradio doesn't infer interactivity for components made in a render
    with gr.Row(equal_height=True):
        box = gr.Checkbox(value=applying, label=label, interactive=True, elem_classes="edit-apply")
        again = gr.Checkbox(
            value=False, label="Ask again", interactive=True, elem_classes="edit-redo"
        )
    comment = gr.Textbox(
        label="Comment (optional)",
        placeholder="What to change about it",
        visible=False,
        interactive=True,
    )
    gr.HTML(diff)
    # .input, not .change: one box unticking the other mustn't count as a choice
    box.input(
        _apply_box(number),
        inputs=[box, ticked, redo],
        outputs=[ticked, redo, again, comment],
        queue=False,
    )
    again.input(
        _redo_box(number),
        inputs=[again, ticked, redo, comment],
        outputs=[ticked, redo, box, comment],
        queue=False,
    )
    comment.input(_comment_box(number), inputs=[comment, redo], outputs=redo, queue=False)


def _apply_box(number: int) -> Any:
    """Ticking an edit's Apply unticks its Ask again (and hides its comment)."""

    def toggle(
        checked: bool, ticked: list[int] | None, redo: dict[int, str] | None
    ) -> tuple[list[int], dict[int, str], Any, Any]:
        rest = [n for n in ticked or [] if n != number]
        if not checked:
            return rest, redo or {}, gr.update(), gr.update()
        again = {n: c for n, c in (redo or {}).items() if n != number}
        return sorted([*rest, number]), again, False, gr.Textbox(visible=False)

    return toggle


def _redo_box(number: int) -> Any:
    """Ticking an edit's Ask again unticks its Apply and shows its comment."""

    def toggle(
        checked: bool, ticked: list[int] | None, redo: dict[int, str] | None, comment: str | None
    ) -> tuple[list[int], dict[int, str], Any, Any]:
        rest = {n: c for n, c in (redo or {}).items() if n != number}
        if not checked:
            return ticked or [], rest, gr.update(), gr.Textbox(visible=False)
        unticked = [n for n in ticked or [] if n != number]
        return unticked, {**rest, number: comment or ""}, False, gr.Textbox(visible=True)

    return toggle


def _comment_box(number: int) -> Any:
    def edit(comment: str | None, redo: dict[int, str] | None) -> dict[int, str]:
        current = redo or {}
        return {**current, number: comment or ""} if number in current else current

    return edit


def _effort(value: str | None) -> ReasoningEffort | None:
    """A reasoning dropdown's effort; None for DEFAULT_CHOICE (each model's own) or empty."""
    if value in (None, "", DEFAULT_CHOICE):
        return None
    if value not in REASONING_EFFORTS:
        raise gr.Error(f"Unknown reasoning effort {value!r}")
    return value  # narrowed by the check


def _editor_model_value(run: RunRecord, config_default: str | None) -> str:
    """The editor model dropdown value that reproduces a run's editor (or the default)."""
    if run.editor is None:
        return config_default or DEFAULT_CHOICE
    if run.editor.model_id == run.writer_model:
        return DEFAULT_CHOICE
    return run.editor.model_id


def _version_messages(versions: Sequence[StepVersion], i: int) -> list[dict[str, Any]]:
    """Version `i` in the review chat: what asked for it, then its reply."""
    version = versions[i]
    messages: list[dict[str, Any]] = []
    if version.source == "writer" and i > 0:
        messages.append({"role": "user", "content": _write_again(version.model_id)})
    if version.source == "writer":
        messages.append({"role": "assistant", "content": version.output or ""})
    elif version.source == "editor" and version.proposals is not None:
        messages.extend(_proposal_messages(version))
    elif version.source == "editor" and version.output is None:
        asked = version.feedback or f"*Edit it with {version.model_id}*"
        messages.append({"role": "user", "content": asked})
        messages.append({"role": "assistant", "content": "*Editing…*"})
    elif version.source in ("editor", "revision"):
        who = "Editor" if version.source == "editor" else "Suggested edits"
        messages.append(
            {
                "role": "assistant",
                "content": edits_markdown(version.edits) or "No edits applied.",
                "metadata": {"title": f"{who} ({version.model_id}): {len(version.edits)} edits"},
            }
        )
        messages.append({"role": "assistant", "content": version.output or ""})
    elif version.source in ("restore", "manual"):
        title = (
            "Your edit"
            if version.source == "manual"
            else f"Restored version {version.restored_from} ({version.model_id})"
            if version.restored_from
            else f"Restored ({version.model_id})"
        )
        messages.append(
            {
                "role": "assistant",
                "content": version.output or "",
                "metadata": {"title": title},
            }
        )
    else:
        messages.append({"role": "user", "content": version.feedback or ""})
        messages.append({"role": "assistant", "content": version.output or "*Revising…*"})
    return messages


def _folded(messages: list[dict[str, Any]], title: str) -> list[dict[str, Any]]:
    """
    A version's replies as collapsed blocks: its text (the last) titled `title`.

    Others (an editor's list of edits) keep their own titles, which say more.
    """
    text = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
    return [
        {
            **m,
            "metadata": {
                **m.get("metadata", {}),
                **({"title": title} if i == text else {}),
                "status": "done",
            },
        }
        if m["role"] == "assistant"
        else m
        for i, m in enumerate(messages)
    ]


def _proposal_messages(version: StepVersion) -> list[dict[str, Any]]:
    """An editor pass asked for in review: its edits as proposed, then as decided."""
    proposals = version.proposals or []
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": version.feedback or f"*Edit it with {version.model_id}*"}
    ]
    if version.output is None:
        messages.append(
            {
                "role": "assistant",
                "content": "*Proposed below, for you to decide on.*",
                "metadata": {"title": f"Editor ({version.model_id}): {len(proposals)} edits"},
            }
        )
        return messages
    applied = [p.edit for p in proposals if p.status == "applied"]
    declined = [p for p in proposals if p.status not in ("applied", "redo")]
    again = [p.edit for p in proposals if p.status == "redo"]
    summary = edits_markdown(applied) or "None applied."
    if declined:
        summary += "\n\n**Not applied:**\n\n" + edits_markdown([p.edit for p in declined])
    if again:
        summary += "\n\n**Asked for again:**\n\n" + edits_markdown(again)
    title = (
        f"Editor ({version.model_id}): {len(applied)} of {len(proposals)} edits applied"
        if proposals
        else f"Editor ({version.model_id}): no edits needed"
    )
    messages.append({"role": "assistant", "content": summary, "metadata": {"title": title}})
    messages.append({"role": "assistant", "content": version.output})
    return messages


# an edit status, after a count of edits
_OUTCOMES: dict[EditStatus, str] = {
    "proposed": "proposed",
    "applied": "applied",
    "rejected": "rejected",
    "stale": "stale",
    "redo": "to ask again",
}


def _outcome_summary(outcome: dict[int, EditStatus]) -> str:
    """E.g. '2 applied, 1 rejected, 1 to ask again'."""
    counts = [(sum(v == s for v in outcome.values()), label) for s, label in _OUTCOMES.items()]
    return ", ".join(f"{n} {label}" for n, label in counts if n)


def _limit(max_tokens: int | None) -> str:
    return "unlimited" if max_tokens is None else str(max_tokens)


def _write_again(model_id: str) -> str:
    return f"*Write it again with {model_id}*"


def _chapter_nav(steps: Sequence[StepRecord]) -> str:
    """Links to the Story tab's chapters; chapter_nav.js scrolls to them."""
    chapters = [r for r in steps if r.step.kind == "chapter" and r.output]
    if not chapters:
        return ""
    links = "".join(
        f'<a href="#" data-chapter="{r.step.chapter_number}">'
        + (f"Ch {r.step.chapter_number}" if not r.display_title else html.escape(record_label(r)))
        + "</a>"
        for r in chapters
    )
    return f'<nav class="chapter-nav"><a href="#" data-chapter="top">Top</a>{links}</nav>'


def _editable_text(record: StepRecord) -> str | None:
    """
    A step's text to edit: its output, or its latest version while it's in review.

    None if it can't be edited now: not written yet, or waiting for a revision on feedback or
    to be written again.
    """
    if record.pending is not None or record.rewrite:
        return None
    if record.status == "review":
        return record.versions[-1].output if record.versions else None
    return record.output if record.status == "done" else None


# Step settings' choice of every step not written yet; others are a step name, or REVIEWING
ALL_AHEAD = "*ahead"
REVIEWING = "*review"


def _settings_choices(steps: Sequence[StepRecord]) -> list[tuple[str, str]]:
    """
    What Step settings can change, e.g. 'Chapters 4–8 · model'.

    Every step not written yet (and the story's defaults), the step in review, then each
    kind of step (by pipeline step name) not all written yet, with their model(s).
    """
    choices: list[tuple[str, str]] = []
    if any(r.status == "pending" for r in steps):
        choices.append(("Every step not written yet, and the story's defaults", ALL_AHEAD))
    if review := next((r for r in steps if r.status == "review"), None):
        choices.append((f"{record_label(review)} (in review) · {review.step.model_id}", REVIEWING))
    ahead: dict[str, list[StepRecord]] = {}
    for record in steps:
        if record.status == "pending":
            ahead.setdefault(record.step.name, []).append(record)
    for name, records in ahead.items():
        models = dict.fromkeys(r.step.model_id for r in records)  # the ones they're written with
        choices.append((f"{_settings_label(records)} · {', '.join(models)}", name))
    return choices


def _settings_targets(steps: Sequence[StepRecord], target: str) -> list[StepRecord]:
    """The steps a Step settings choice (from `_settings_choices`) changes."""
    if target == REVIEWING:
        return [r for r in steps if r.status == "review"]
    ahead = [r for r in steps if r.status == "pending"]
    return ahead if target == ALL_AHEAD else [r for r in ahead if r.step.name == target]


def _settings_note(run: RunRecord, records: Sequence[StepRecord], *, story: bool = False) -> str:
    """The steps' models and settings now (several where they differ), and the story's."""
    if not records:
        return "*Those steps have all been written.*"

    def values(get: Callable[[StepRecord], object]) -> str:
        found = list(dict.fromkeys(str(get(r)) for r in records))
        return found[0] if len(found) == 1 else " / ".join(found)

    chapters = [r for r in records if r.step.kind == "chapter"]
    words = (
        f"~{values(lambda r: r.step.settings.words_per_chapter or run.settings.words_per_chapter)}"
        " words · "
        if chapters and len(chapters) == len(records)
        else ""
    )
    return (
        (
            f"*{_settings_label(records)}* now: {values(lambda r: r.step.model_id)} · {words}"
            f"{values(lambda r: r.step.settings.sampling)} · "
            f"max_tokens {values(lambda r: _limit(r.step.settings.max_tokens))} · "
            f"reasoning {values(lambda r: reasoning_label(r.step.settings))}"
        )
        + (
            " · editor "
            + " / ".join(dict.fromkeys(_editor_label(r.editor or run.editor) for r in chapters))
            if any(r.editor or run.editor for r in chapters)  # not for a story without one
            else ""
        )
        + (
            f". The story's: {sampling_label(run.settings.temperature, run.settings.min_p)} · "
            f"max_tokens {_limit(run.settings.max_tokens)}"
            if story
            else ""
        )
    )


def _editor_label(editor: EditorSettings | None) -> str:
    if editor is None:
        return "none"
    return (
        f"{editor.model_id} (reasoning {reasoning_label(editor.settings)}, "
        f"max_tokens {_limit(editor.settings.max_tokens)})"
    )


def _settings_label(records: Sequence[StepRecord]) -> str:
    """E.g. 'Chapters 4–8', or 'Plan, Chapters 1–8, Finalise': in the story's order."""
    if any(r.step.kind == "chapter" and r.display_title for r in records):
        return ", ".join(record_label(r) for r in records)
    parts: list[str | list[int]] = []  # labels, and runs of chapter numbers
    for record in records:
        number = record.step.chapter_number
        if record.step.kind != "chapter" or number is None:
            parts.append(record.step.label)
        elif parts and isinstance(last := parts[-1], list) and last[-1] + 1 == number:
            last.append(number)
        else:
            parts.append([number])
    return ", ".join(p if isinstance(p, str) else _chapters_label(p) for p in parts)


def _chapters_label(numbers: Sequence[int]) -> str:
    if len(numbers) == 1:
        return f"Chapter {numbers[0]}"
    return f"Chapters {numbers[0]}–{numbers[-1]}"


def _restore_choices(record: StepRecord) -> list[tuple[str, int]]:
    """A step in review's versions to bring back: all with text but the latest, newest first."""
    written = [v for v in record.versions if v.output is not None]
    return [(_version_label(v), v.version) for v in reversed(written[:-1])]


def _version_label(version: StepVersion) -> str:
    """E.g. 'v3 · Revision on feedback (model)'."""
    labels: dict[VersionSource, str] = {
        "writer": "Writer's draft",
        "editor": "Editor's edits",
        "feedback": "Revision on feedback",
        "revision": "Suggested edits",
        "restore": "Restored",
        "manual": "Your edit",
    }
    origin = f" v{version.restored_from}" if version.restored_from else ""
    who = "" if version.source == "manual" else f" ({version.model_id})"
    return f"v{version.version} · {labels[version.source]}{origin}{who}"


def _rework_choices(steps: Sequence[StepRecord]) -> list[tuple[str, int]]:
    """The steps to review again or fork from: those written."""
    return [(record_label(r), r.step.index) for r in steps if r.status == "done"]


def _edit_choices(steps: Sequence[StepRecord]) -> list[tuple[str, int]]:
    """The Edit tab's steps: every one with text to edit, Finalise as 'Title & summary'."""
    return [(_edit_label(r), r.step.index) for r in steps if _editable_text(r) is not None]


def _edit_label(record: StepRecord) -> str:
    return "Title & summary" if record.step.kind == "title" else record_label(record)


def _finalise_from_fields(
    title: str | None, teaser: str | None, synopsis: str | None, notes: str | None
) -> Finalise:
    """The Edit tab's title and summary fields, checked as a Finalise reply would be."""
    wanted = Finalise(
        title=" ".join((title or "").split()),
        teaser=" ".join((teaser or "").split()),
        synopsis=(synopsis or "").strip(),
        author_notes=(notes or "").strip(),
    )
    if not all((wanted.title, wanted.teaser, wanted.synopsis, wanted.author_notes)):
        raise gr.Error("Fill in the title, teaser, synopsis and author's notes")
    if len(wanted.teaser) > TEASER_MAX_CHARS:
        raise gr.Error(f"The teaser is {len(wanted.teaser)} characters; at most {TEASER_MAX_CHARS}")
    # saved as a Finalise reply, so it must read back the same
    parsed = parse_finalise(format_finalise(wanted))
    if isinstance(parsed, str) or (parsed.synopsis, parsed.author_notes) != (
        wanted.synopsis,
        wanted.author_notes,
    ):
        raise gr.Error(
            "A line in the synopsis starts like the next section's label ('Author's notes:'); "
            "reword it"
        )
    return parsed


def _versions_summary(record: StepRecord) -> str:
    """e.g. 'writer → editor (5 edits) → 2 feedback'."""
    parts: list[str] = []
    feedback = 0
    for version in record.versions:
        if version.source == "writer":
            parts.append("writer")
        elif version.source in ("editor", "revision"):
            parts.append(f"{version.source} ({len(version.edits)} edits)")
        elif version.source == "restore":
            parts.append(f"restored {version.model_id}")
        elif version.source == "manual":
            parts.append("your edit")
        else:
            feedback += 1
    if feedback:
        parts.append(f"{feedback} feedback")
    return " → ".join(parts)


def _continue_label(steps: list[StepRecord], start: int, added: list[PlannedStep]) -> str:
    """'Continue', naming any steps it adds, e.g. 'Continue (+ Finalise)'."""
    replaced = {r.step.name for r in steps if r.step.index >= start}
    labels = dict.fromkeys(
        ("redo " if step.name in replaced else "+ ")
        + ("Chapters" if step.kind == "chapter" else step.label)
        for step in added
    )
    return f"Continue ({', '.join(labels)})" if labels else "Continue"


def _has_sequel_background(run: RunRecord) -> bool:
    return bool(run.synopsis or run.author_notes)


def _reused_setting(run: RunRecord, settings: Sequence[Setting]) -> str:
    """
    The Setting choice that reuses `run`'s, if it's there: by id, else by name.

    By name for older runs, and for a setting deleted and made again. Its lore is read again
    when the new story starts.
    """
    if run.lore is None:
        return NO_SETTING
    found = next((s for s in settings if s.id == run.lore.setting_id), None) or next(
        (s for s in settings if run.lore.name and s.name.casefold() == run.lore.name.casefold()),
        None,
    )
    if found is None:
        gr.Warning(
            f"This story's setting, {run.lore.name or run.lore.path}, isn't in the Lore tab now"
        )
        return NO_SETTING
    return found.id


# opens the request `use_contradictions` fills in, before the contradictions found
CONTRADICTIONS_REQUEST = (
    "Fix these contradictions between the chapters and the story's world (its setting's lore, "
    "its background, or the stories before it), which were found after the story was written. "
    "Change the chapters to keep to the world, unless a note below says the story's version "
    "should stand. Leave alone anything not listed."
)


# likewise, before the contradictions the lore brief found in the plan
PLAN_CONTRADICTIONS_REQUEST = (
    "Fix these contradictions between the plan and the setting's lore, which the lore brief "
    "found before any chapter was written. Change the plan and the character profiles to keep "
    "to the lore, unless a note below says the story's version should stand. Leave alone "
    "anything not listed."
)


def _contradictions(
    run: RunRecord,
    steps: Sequence[StepRecord],
    review: StepRecord | None,
    brief_names: Collection[str],
    plan_names: Collection[str],
    *,
    free: bool,
) -> tuple[list[tuple[str, str]], list[StepRecord]]:
    """
    The contradictions with the lore to show on the Write tab, and the steps to fix them in.

    A finished story's are its lore steps', in the chapters. Before any chapter is written,
    they're the lore brief's (a step in `brief_names`), in the plan: the steps it checked
    (the plan's, `plan_names`, before it, else every planning step before it).
    """
    if not free:
        return [], []
    if run.status == "completed" and review is None:
        chapters = [r for r in steps if r.step.kind == "chapter" and r.output]
        return (found, chapters) if (found := _lore_contradictions(steps)) else ([], [])
    # a chapter drafted counts, in review or not yet accepted: it was written from the plan
    if any(r.step.kind == "chapter" and r.latest_text for r in steps):
        return [], []
    brief = next(
        (
            r
            for r in steps
            if r.step.name in brief_names
            and r.status in ("done", "review")
            and not changed_since_draft(steps, r)
        ),
        None,
    )
    # the step in review by its latest version
    if brief is None or not (found := contradictions(brief.latest_text or "")):
        return [], []
    before = [
        r for r in steps if r.step.index < brief.step.index and r.status == "done" and r.output
    ]
    if not before:
        return [], []
    return [(brief.step.label, found)], [r for r in before if r.step.name in plan_names] or before


def _contradictions_view(
    found: Sequence[tuple[str, str]], targets: Sequence[StepRecord] = ()
) -> list[Any]:
    """The Write tab's Contradictions accordion, shown with what was found, and its text."""
    in_plan = bool(targets) and targets[0].step.kind != "chapter"
    fixing = (
        f"{', '.join(r.step.label for r in targets)}, on the story's planner model"
        if in_plan
        else "every chapter, on the story's writer model"
    )
    # by step: Story lore and Setting lore often find the same ones
    counts = ", ".join(f"{label}: {max(1, len(_LISTED.findall(text)))}" for label, text in found)
    return [
        gr.Accordion(label=f"Contradictions with the lore ({counts})", visible=bool(found)),
        "\n\n".join(f"**{label}**\n\n{text}" for label, text in found)
        + (
            f"\n\n*The button fills in a Suggest edits request for {fixing} unless you "
            "choose another, listing them. Send it to have edits proposed, which you then "
            "apply or reject one by one.*"
            if found
            else ""
        ),
    ]


# a contradiction listed as a bullet or numbered item (not a point under one)
_LISTED = re.compile(r"^(?:[-*+]|\d+[.)])\s", re.MULTILINE)


def _lore_contradictions(steps: Sequence[StepRecord]) -> list[tuple[str, str]]:
    """
    The contradictions the story's lore steps found, as (step label, section).

    Not a step's the chapters changed since: they may be fixed, until it's written again.
    """
    stale = {r.step.index for r in stale_after_chapters(steps)}
    return [
        (r.step.label, found)
        for r in steps
        if r.step.kind in LORE_KINDS
        and r.step.index not in stale
        and r.status == "done"
        and r.output
        and (found := contradictions(r.output))
    ]


def _setting_table(settings: Sequence[Setting]) -> dict[str, Any]:
    """The Lore tab's list of settings, a row each, by name."""
    return {
        "headers": ["Setting", "Folder", "Glossary", "Canon"],
        "data": [[s.name, s.folder or "–", s.glossary or "–", _words(s.canon)] for s in settings],
    }


def _setting_form_title(editing: Setting | None, *, copy_of: str | None = None) -> str:
    if copy_of is not None:
        return f"### New setting, copied from {copy_of}"
    return f"### Editing {editing.name}" if editing else "### New setting"


def _genre_table(genres: Sequence[Genre]) -> dict[str, Any]:
    """The Genres tab's list of genres, a row each, by name."""
    return {
        "headers": ["Genre", "Context name", "Background", "Guidance for"],
        "data": [
            [
                g.name,
                g.context_name,
                _words(g.background),
                ", ".join(name for name, text in g.guidance.items() if text.strip()) or "–",
            ]
            for g in genres
        ],
    }


def _genre_form_title(editing: Genre | None, *, copy_of: str | None = None) -> str:
    if copy_of is not None:
        return f"### New genre, copied from {copy_of}"
    return f"### Editing {editing.name}" if editing else "### New genre"


def _words(text: str) -> str:
    """How long a text is, for a list: e.g. `120 words`, or `–` if it's empty."""
    count = len(text.split())
    return f"{count} {'word' if count == 1 else 'words'}" if count else "–"


def _additions_markdown(additions: Sequence[SettingAddition]) -> str:
    """What a setting's stories added to it, a section each."""
    if not additions:
        return (
            "*Nothing yet: a story set here adds to it once its Setting lore is written and "
            "accepted.*"
        )
    return "\n\n".join(
        f"#### {label}" + ("" if a.included else " *(not read)*") + f"\n\n{a.text.strip()}"
        for label, a in zip(_addition_labels(additions), additions, strict=True)
    )


def _addition_labels(additions: Sequence[SettingAddition]) -> list[str]:
    """Each addition's story title, with its date (and id) where two stories share one."""
    titles = Counter(a.title for a in additions)
    return [
        f"{a.title} ({a.created_at:%Y-%m-%d}, `{a.run_id[:8]}`)" if titles[a.title] > 1 else a.title
        for a in additions
    ]


def _row_id(ids: Sequence[str], evt: gr.SelectData, by_name: dict[str, str]) -> str | None:
    """
    The id of the list's row chosen: by its name, the first column, when the event has it.

    The row's index may be its place in a view sorted by a column header, not in `ids`.
    """
    if evt.row_value and (found := by_name.get(str(evt.row_value[0]))) is not None:
        return found
    index = cast("int | Sequence[int]", evt.index)
    row = index if isinstance(index, int) else index[0]
    return ids[row] if 0 <= row < len(ids) else None


def _story_choices(runs: Sequence[RunRecord]) -> list[tuple[str, str]]:
    """Stories as dropdown choices, (title, run id): with its date (and id) where two share one."""
    titles = Counter(story_title(r) for r in runs)
    return [
        (
            f"{story_title(r)} ({r.created_at:%Y-%m-%d}, {r.id[:8]})"
            if titles[story_title(r)] > 1
            else story_title(r),
            r.id,
        )
        for r in runs
    ]


def _setting_choices(settings: Sequence[Setting]) -> list[tuple[str, str]]:
    """The New story form's Setting choices, (name, id), after None."""
    return [("None", NO_SETTING), *((s.name, s.id) for s in settings)]


def _setting_review_key(repo: Repository, setting_id: str | None) -> str:
    """
    The Lore tab review's key for `setting_id`, changing with its drafts and additions.

    Only a changed key rebuilds the cards, so the review's unsaved ticks and wording survive
    the workspace timer's refresh of unrelated state.
    """
    if not setting_id:
        return ""
    pending = repo.pending_setting_lore(setting_id)
    additions = repo.setting_additions(setting_id)
    state = (
        [(p.run_id, p.step_index, p.text, p.accepted) for p in pending],
        [(a.run_id, a.step_index, a.text, a.included, a.step_status) for a in additions],
    )
    digest = hashlib.sha256(repr(state).encode()).hexdigest()[:16]
    return f"{setting_id}|{digest}"


def _lore_review_decisions(
    entries: Sequence[SettingLoreEntry],
    conflicts: Sequence[str],
    values: Sequence[Any],
) -> tuple[list[EntryDecision], list[ConflictDecision]]:
    """Map a review card's values, in input order, to entry and conflict decisions."""
    expected = 2 * len(entries) + 4 * len(conflicts)
    if len(values) != expected:
        raise ValueError("The review form changed: reload the setting's review")
    offset = 0
    entry_decisions: list[EntryDecision] = []
    for entry in entries:
        keep, body = values[offset], values[offset + 1]
        entry_decisions.append(EntryDecision(entry, bool(keep), str(body or "")))
        offset += 2
    decisions: list[ConflictDecision] = []
    for conflict in conflicts:
        resolution, new_lore, target_id, replacement = values[offset : offset + 4]
        offset += 4
        decisions.append(
            ConflictDecision(
                conflict,
                str(resolution or ""),
                str(new_lore or ""),
                str(target_id or ""),
                str(replacement or ""),
            )
        )
    return entry_decisions, decisions


def _target_replacement(old_texts: Mapping[str, str], chosen: str | None) -> str:
    """The chosen earlier addition's current text, to start its replacement box."""
    return old_texts.get(chosen or "", "")


def _accept_lore_review(
    repo: Repository,
    jobs: JobManager,
    *,
    setting_id: str,
    pending: PendingSettingLore,
    entries: Sequence[SettingLoreEntry],
    conflicts: Sequence[str],
    earlier: dict[str, tuple[int, str]],
    values: Sequence[Any],
) -> str:
    """Accept one Lore-tab review from its card's values; return the review key it changes to."""
    try:
        entry_decisions, conflict_decisions = _lore_review_decisions(entries, conflicts, values)
        decided = decide_review(entry_decisions, conflict_decisions, earlier)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    run = repo.get_run(pending.run_id)
    if run is None or run.status != "awaiting_review" or jobs.is_active(run.id):
        raise gr.Error("That story's Setting lore is no longer waiting for review")
    for edit in decided.edits:
        earlier_run = repo.get_run(edit.run_id)
        if earlier_run is None or jobs.is_active(edit.run_id):
            raise gr.Error("An earlier addition is busy; try again when its story is idle")
    try:
        repo.accept_setting_lore(
            pending.run_id,
            pending.step_index,
            expected=pending.text,
            output=decided.output,
            edits=decided.edits,
        )
    except ValueError as e:
        raise gr.Error(str(e)) from e
    jobs.submit(pending.run_id)
    gr.Info(
        f"Accepted {pending.title}'s Setting lore"
        + (f", revising {len(decided.edits)} earlier addition(s)" if decided.edits else "")
    )
    return _setting_review_key(repo, setting_id)


def _stories_view(
    additions: Sequence[SettingAddition], chosen: Collection[str] | None = None
) -> list[Any]:
    """
    The New story form's choice of a setting's stories' additions, and the stories listed.

    Those with lore to read, ticked as `chosen` (run ids), else as the Lore tab ticks them.
    """
    listed = [a for a in additions if without_contradictions(a.text)]
    return [
        gr.CheckboxGroup(
            choices=list(zip(_addition_labels(listed), (a.run_id for a in listed), strict=True)),
            value=[a.run_id for a in read_additions(with_chosen(listed, chosen))],
            visible=bool(listed),
        ),
        [a.run_id for a in listed],
    ]


def _setting_info(setting: Setting, base: Path, additions: Sequence[SettingAddition] = ()) -> str:
    """
    What a setting's lore holds, or why its folder can't be read.

    From the folder's files' sizes, without reading them: it's shown as the choice changes.
    """
    folder = setting_folder(setting, base)
    size = len(setting.canon.encode())
    included = read_additions(additions)
    parts: list[str] = []
    paths: list[Path] = []
    if folder is not None:
        try:
            paths = lore_paths(folder)
            relative = [p.relative_to(folder).as_posix() for p in paths]
            if (clash := lore_tab_clash(setting, relative, included)) is not None:
                return f"*{clash}*"
            size += sum(p.stat().st_size for p in paths)
            parts.append(f"{len(paths)} files")
        except EmptyLoreFolder as e:
            if not (setting.canon.strip() or included):
                return f"*{e}*"
            parts.append("no files in its folder")
        except LoreError as e:
            return f"*{e}*"
        except OSError as e:  # e.g. a file removed since it was listed
            return f"*Cannot read the lore folder {folder}: {e}*"
    if setting.canon.strip():
        parts.append("its canon")
    if included:
        size += sum(len(a.text.encode()) for a in included)
        parts.append(f"lore added by {len(included)} {_plural(len(included), 'story')}")
    if not parts:
        return "*No lore yet: give it a folder or canon.*"
    note = f"*{', '.join(parts)}: {tokens_label(size // 4)}.*"
    if (
        folder is not None
        and setting.glossary
        and not has_glossary(folder, paths, setting.glossary)
    ):
        note += f" *No glossary at `{setting.glossary}`: the editor won't get glossary entries.*"
    return note


def _plural(n: int, word: str) -> str:
    return word if n == 1 else ("stories" if word == "story" else f"{word}s")


def _sequel_note(previous: PreviousStory) -> str:
    chars = sum(len(text) for text in previous.chapters)
    chars += sum(len(text) for _, text in previous.planning)
    planning = "".join(f" and {label}" for label, _ in previous.planning)
    return (
        f'**Sequel to "{previous.title}"**: the planning steps read its full text{planning} '
        f"({len(previous.chapters)} chapters, ~{max(1, round(chars / 4400))}K tokens)."
    )


def _sequel_background(run: RunRecord, steps: Sequence[StepRecord]) -> str:
    """
    Background context for a sequel: the run's author's notes, synopsis and story lore.

    The story lore (its `type: story_lore` step's) is the whole series' so far, which the
    sequel's own story lore step carries forward (keep `prompts/story_lore.md` in sync).
    """
    lore = without_contradictions(found) if (found := story_lore(steps)) else None
    if lore and any(r.step.kind == "story_lore" for r in stale_after_chapters(steps)):
        gr.Warning(
            "Chapters have changed since this story's Story lore: regenerate it before the "
            "sequel, or edit the background, so the sequel carries the world as it is now"
        )
    parts = [
        f'This story is a sequel to "{story_title(run)}". '
        + (
            "The previous story's author's notes, synopsis and story lore follow."
            if lore
            else "The previous story's author's notes and synopsis follow."
        )
    ]
    if run.author_notes:
        parts.append(f"## Author's notes\n\n{run.author_notes}")
    if run.synopsis:
        parts.append(f"## Synopsis\n\n{run.synopsis}")
    if lore:
        parts.append(f"## {STORY_LORE_HEADING}\n\n{lore}")
    return "\n\n".join(parts)


def _run_models(run: RunRecord) -> str:
    """The run's default models: one if they're the same, else 'planner / writer'."""
    if run.planner_model == run.writer_model:
        return run.writer_model
    return f"{run.planner_model} / {run.writer_model}"


def _run_title(run: RunRecord) -> str:
    """The list's title: the story's own, else Finalise's, else its id (as the header shows it)."""
    return run.custom_title or run.title or run.id[:8]


def _run_row(run: RunRecord) -> list[str]:
    prompt = run.story_prompt.replace("\n", " ")
    return [
        REUSE_LABEL,
        SEQUEL_LABEL if _has_sequel_background(run) else "",
        f"{run.created_at.astimezone():%Y-%m-%d %H:%M}",
        f"{_STATUS_ICONS.get(run.status, '')} {run.status}",
        f"{run.steps_done}/{run.steps_total}",
        f"{PUBLISHED_MARK} {_run_title(run)}" if run.published_at else _run_title(run),
        run.genre_name,
        _run_models(run),
        prompt if len(prompt) <= 80 else prompt[:79] + "…",
    ]


def _step_row(record: StepRecord, steps: Sequence[StepRecord]) -> list[str | int]:
    seconds = ""
    if record.started_at and record.finished_at:
        seconds = f"{(record.finished_at - record.started_at).total_seconds():.0f}"
    return [
        record.step.index,
        record_label(record),
        record.step.model_id,
        _step_status(record, steps),
        record.attempts,
        "" if record.input_tokens is None else str(record.input_tokens),
        "" if record.cache_read_tokens is None else str(record.cache_read_tokens),
        _providers(record),
        "" if record.output_tokens is None else str(record.output_tokens),
        seconds,
        _versions_summary(record),
        "\n".join(record.notes),
    ]


def _providers(record: StepRecord) -> str:
    """
    Where OpenRouter routed the step's versions, by session: its conversation and model.

    Two providers in one session (a model's line) mean it was rerouted, missing the cache; the
    writer and the editor, or two models, are sessions of their own.
    """
    sessions: dict[tuple[bool, str], list[str]] = {}
    for v in record.versions:
        if v.provider:
            key = (v.source == "editor", v.model_id)
            sessions.setdefault(key, []).extend(v.provider.split(", "))
    if len(sessions) == 1:
        return ", ".join(dict.fromkeys(next(iter(sessions.values()))))
    return "\n".join(
        f"{'editor ' if editor else ''}{model}: {', '.join(dict.fromkeys(providers))}"
        for (editor, model), providers in sessions.items()
    )


def _step_status(record: StepRecord, steps: Sequence[StepRecord]) -> str:
    """A step's status, flagged if it was drafted before an earlier step changed."""
    if record.status == "done" and changed_since_draft(steps, record):
        return "done ⚠️ earlier steps changed since"
    return record.status


def _run_header(run: RunRecord, steps: list[StepRecord]) -> str:
    lines = [
        f"## {story_title(run)}",
        *([f"> {run.teaser}"] if run.teaser else []),
        f"{_STATUS_ICONS.get(run.status, '')} **{run.status}** · "
        f"{run.steps_done}/{run.steps_total} steps · {run.genre_name} · "
        f"{', '.join(models_used(steps))}",
    ]
    unfinished = next((r for r in steps if r.status != "done"), None)
    if run.status in ACTIVE_STATUSES and unfinished is not None:
        verb = "Working on" if run.status == "running" else "Queued, next"
        current = f"{verb}: *{record_label(unfinished)}* ({unfinished.step.model_id})"
        if run.status == "running":
            current += _stage(run, steps, unfinished)
        lines.append(current)
        if unfinished.notes:
            lines.append(f"⚠️ Last retry: {unfinished.notes[-1]}")
    if run.status == "awaiting_review" and unfinished is not None:
        lines.append(f"💬 Waiting for your review: *{record_label(unfinished)}*")
    if run.error:
        lines.append(f"**Error:** `{run.error}`")
    s = run.settings
    editor = f" · editor {run.editor.model_id}" if run.editor else ""
    efforts = (s.planner_reasoning, s.writer_reasoning)
    reasoning = (
        " · reasoning " + " / ".join(e or DEFAULT_CHOICE for e in efforts) if any(efforts) else ""
    )
    copied = f" · copy of `{run.copied_from[:8]}`" if run.copied_from else ""
    lines.append(
        f"<small>{run.mode} · {s.n_chapters} chapters × ~{s.words_per_chapter} words · "
        f"{sampling_label(s.temperature, s.min_p)} · "
        f"max_tokens {_limit(s.max_tokens)}{reasoning}{editor} · "
        f"created {run.created_at.astimezone():%Y-%m-%d %H:%M} · id `{run.id[:8]}`{copied}"
        "</small>"
    )
    return "\n\n".join(lines)


def _stage(run: RunRecord, steps: list[StepRecord], record: StepRecord) -> str:
    """What a running step is doing: writing (which attempt), editing or revising."""
    if record.pending_feedback is not None:
        return " · revising on your feedback"
    if not needs_writing(steps, record) and (editor := editor_to_run(run, record)) is not None:
        return f" · editing with {editor.model_id}"
    if record.started_at is None:
        return ""
    return f" · attempt {record.attempts + 1} · started {record.started_at.astimezone():%H:%M:%S}"
