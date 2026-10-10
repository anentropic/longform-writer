"""Gradio web UI: start, browse, monitor and download runs, read the Library, edit genres."""

import difflib
import hashlib
import html
import re
import threading
import uuid
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import gradio as gr
import gradio.themes as gr_themes
from pydantic import ValidationError

from longform_writer.config import REASONING_EFFORTS, GenerationSettings
from longform_writer.domain import (
    ACTIVE_STATUSES,
    Finalise,
    Genre,
    NewRun,
    PreviousStory,
    RunMode,
    new_genre_id,
    version_lineage,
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
from longform_writer.pipeline import (
    TEASER_MAX_CHARS,
    TOKENS_PER_WORD,
    StepFailedError,
    changed_since_draft,
    chapter_max_tokens,
    decide_edits,
    format_finalise,
    parse_finalise,
    plan_completion,
    plan_editor,
    plan_steps,
    promote,
    revise_prompt,
    reword_prompt,
)
from longform_writer.prompts import (
    EDITOR_PROMPT,
    GUIDANCE_SLOT,
    REVISE_STORY_PROMPT,
    has_guidance_slot,
)
from longform_writer.reader import location_of, page_html
from longform_writer.revise import (
    REVISABLE_STATUSES,
    apply_decisions,
    apply_to_copy,
    copy_story,
    default_targets,
    edit_fit,
    editor_pass,
    editor_pass_max_tokens,
    finalise_is_stale,
    reopen_round,
    restore_before_round,
    revise_max_tokens,
    revise_story,
    start_redo,
    target_choices,
    text_as_of,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Sequence

    from longform_writer.config import PipelineStep, ReasoningEffort, Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import (
        EditorSettings,
        EditStatus,
        PlannedStep,
        RevisionEdit,
        RevisionRound,
        RunRecord,
        StepEdit,
        StepRecord,
        StepSettings,
        StepVersion,
        VersionSource,
    )
    from longform_writer.jobs import JobManager
    from longform_writer.llm import ModelFactory

DEFAULT_CHOICE = "(default)"
SAME_MODEL = "(same model)"
# reasoning dropdowns: the effort levels, after DEFAULT_CHOICE (each model's own, config.yaml's)
REASONING_CHOICES = [DEFAULT_CHOICE, *REASONING_EFFORTS]
REASONING_INFO = (
    f"{DEFAULT_CHOICE} = the model's own (config.yaml). none: off, where the model allows it. "
    "A model takes only the efforts listed for it in config.yaml. Reasoning tokens count "
    "towards max tokens"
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
    "Out tokens",
    "Seconds",
    "Versions",
    "Retry reasons",
]
MODE_CHOICES: list[tuple[str, RunMode]] = [("One-shot", "one-shot"), ("Interactive", "interactive")]

# Gradio 6 takes custom CSS at launch(); see cli.main. Edit style.css to restyle
CSS = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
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
    model_choices = list(config.models)
    guidance_slots = _guidance_slots(workspace)
    genres = repo.list_genres()
    # genre dropdowns' choices: (name, id)
    genre_choices = _genre_choices(genres)
    # the New story form starts with the first genre's text (refreshed on load: see load_genres)
    first_genre = genres[0] if genres else Genre("")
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
                                info="Every step but the chapters (planning, Finalise)",
                            )
                            writer_model = gr.Dropdown(
                                model_choices,
                                value=config.writer_model,
                                allow_custom_value=True,
                                label="Writer model",
                                info="The chapters",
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
                    with gr.Accordion("Advanced", open=False):
                        temperature = gr.Slider(
                            0, 2, value=gen.temperature, step=0.05, label="Temperature"
                        )
                        min_p = gr.Slider(0, 1, value=gen.min_p, step=0.01, label="min_p")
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
                        delete_btn = gr.Button("Delete", visible=False)
                        confirm_delete_btn = gr.Button(
                            "Confirm delete", variant="stop", visible=False
                        )
                    with gr.Tabs():
                        # writing the story: carrying on, reviewing a step, and its settings
                        with gr.Tab("Write"):
                            with gr.Row():
                                continue_btn = gr.Button(
                                    "Continue", variant="primary", visible=False
                                )
                                stop_btn = gr.Button("Stop", variant="stop", visible=False)
                            with gr.Column(visible=False) as review_panel:
                                review_header = gr.Markdown()
                                review_chat = gr.Chatbot(
                                    label="Review",
                                    elem_id="review-chat",
                                    autoscroll=False,  # SCROLL_TO_LATEST_REPLY instead
                                    height=600,
                                    feedback_options=None,
                                    group_consecutive_messages=False,
                                )
                                # "run_id:step:version" while the editor's edits await a
                                # decision; the cards are rebuilt only when it changes
                                review_edits_key = gr.State(None)
                                review_ticked = gr.State([])
                                # edits to ask the editor for again, with the author's comment
                                review_to_redo = gr.State({})

                                @gr.render(
                                    inputs=review_edits_key, triggers=[review_edits_key.change]
                                )
                                def review_edit_cards(key: str | None) -> None:
                                    if key:
                                        _review_edit_cards(repo, key, review_ticked, review_to_redo)

                                with gr.Row():
                                    apply_edits_btn = gr.Button(
                                        "Apply ticked", variant="primary", visible=False
                                    )
                                    reject_edits_btn = gr.Button("Reject all", visible=False)
                                with gr.Group():
                                    feedback_box = gr.Textbox(
                                        lines=3,
                                        max_lines=12,
                                        label="Feedback",
                                        placeholder="What should change? The model replies "
                                        "with a full revision.",
                                    )
                                    with gr.Row(elem_classes="review-actions"):
                                        send_btn = gr.Button("Send feedback", variant="primary")
                                        accept_btn = gr.Button("Accept & continue")
                                        accept_finish_btn = gr.Button("Accept & finish one-shot")
                                        cancel_review_btn = gr.Button("Cancel")
                                with gr.Group(), gr.Row(equal_height=True):
                                    regenerate_model = gr.Dropdown(
                                        [SAME_MODEL, *model_choices],
                                        value=SAME_MODEL,
                                        allow_custom_value=True,
                                        label="Regenerate with",
                                        info="Writes the step again from scratch, with its "
                                        "settings (see Step settings); a model chosen here also "
                                        "takes any feedback after",
                                        scale=3,
                                    )
                                    regenerate_btn = gr.Button("Regenerate", scale=1)
                                with gr.Group(), gr.Row(equal_height=True):
                                    restore_choice = gr.Dropdown(
                                        [],
                                        value=None,
                                        label="Restore version",
                                        info="Brings an earlier version back as the latest, "
                                        "with its feedback and model. Empty: the one before",
                                        scale=3,
                                    )
                                    restore_version_btn = gr.Button("Restore", scale=1)
                                with gr.Column(visible=False) as review_editor:
                                    review_editor_note = gr.Markdown()
                                    # for one Run editor pass: the chapter's editor is unchanged
                                    with gr.Group(), gr.Row(equal_height=True):
                                        pass_editor_model = gr.Dropdown(
                                            model_choices,
                                            value=None,
                                            allow_custom_value=True,
                                            label="Editor model",
                                            info="This pass only. Empty: the chapter's editor's",
                                            scale=2,
                                        )
                                        pass_editor_reasoning = gr.Dropdown(
                                            REASONING_CHOICES,
                                            value=None,
                                            label="Editor reasoning",
                                            info="Empty: its own",
                                        )
                                        pass_editor_max_tokens = gr.Number(
                                            None,
                                            precision=0,
                                            minimum=0,
                                            label="Editor max tokens",
                                            info="0: no limit. Empty: its own",
                                        )
                                        run_editor_btn = gr.Button("Run editor", scale=1)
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
                                        "review's are for its feedback and Regenerate. With "
                                        "chapters, the editor's boxes show too",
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
                                        None, minimum=0, maximum=2, step=0.05, label="Temperature"
                                    )
                                    settings_min_p = gr.Number(
                                        None, minimum=0, maximum=1, step=0.01, label="min_p"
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
                                        info="The editor's, for Run editor; and Accept and "
                                        "one-shot passes if the story has an editor. Empty: each "
                                        "keeps its own",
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
                            with (
                                gr.Accordion("Rework a step", open=False),
                                gr.Row(equal_height=True),
                            ):
                                rework_step = gr.Dropdown(
                                    [],
                                    value=None,
                                    label="Step",
                                    info="Review here puts it back in review (feedback, "
                                    "Regenerate, Accept), keeping the steps after it. Fork copies "
                                    "the story for you to review it there, then writes the steps "
                                    "after it again",
                                    scale=3,
                                )
                                review_again_btn = gr.Button("Review here", scale=1)
                                fork_btn = gr.Button("Fork", scale=1)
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

                            @gr.render(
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
                        with gr.Tab("Revise"):
                            revise_note = gr.Markdown()
                            revise_chat = gr.Chatbot(
                                label="Revise",
                                height=500,
                                feedback_options=None,
                                group_consecutive_messages=False,
                            )
                            # "run_id:round" while a round's edits await a decision; the
                            # cards below are rebuilt only when it changes, keeping ticks
                            proposal_key = gr.State(None)
                            ticked = gr.State([])
                            # edits to ask for again, by number, with the author's comment
                            to_redo = gr.State({})

                            @gr.render(inputs=proposal_key, triggers=[proposal_key.change])
                            def proposed_edits(key: str | None) -> None:
                                if key:
                                    _edit_cards(repo, key, ticked, to_redo)

                            with gr.Row():
                                apply_btn = gr.Button("Apply ticked", variant="primary")
                                copy_btn = gr.Button("Apply ticked to a copy")
                                reject_btn = gr.Button("Reject all")
                            # the chat: a message, what it may edit and its model
                            with gr.Group():
                                revise_box = gr.Textbox(
                                    lines=3,
                                    max_lines=12,
                                    label="Message",
                                    placeholder="Ask about the story, or ask for a change. "
                                    "Changes come back as edits for you to apply or reject.",
                                )
                                revise_targets = gr.CheckboxGroup(
                                    [],
                                    label="May edit",
                                    info="What the chat may propose edits to; it reads the "
                                    "plan and every chapter written either way",
                                )
                                with gr.Row(equal_height=True):
                                    revise_model = gr.Dropdown(
                                        model_choices,
                                        allow_custom_value=True,
                                        label="Model",
                                        info="For the chat; defaults to the run's writer model, "
                                        "or its planner's while it's being written",
                                        scale=2,
                                    )
                                    revise_reasoning = gr.Dropdown(
                                        REASONING_CHOICES,
                                        value=DEFAULT_CHOICE,
                                        label="Reasoning",
                                        info=f"{DEFAULT_CHOICE}: the model's own",
                                    )
                                    revise_tokens = gr.Number(
                                        None,
                                        precision=0,
                                        minimum=0,
                                        label="Max tokens",
                                        info="Per reply, reasoning included. 0: no limit. "
                                        "Empty: the default",
                                    )
                                    revise_send = gr.Button("Send", variant="primary", scale=1)
                            # an editor pass over every chapter written
                            with gr.Group(), gr.Row(equal_height=True):
                                editor_pass_model = gr.Dropdown(
                                    model_choices,
                                    allow_custom_value=True,
                                    label="Editor model",
                                    info="Goes over every chapter written, proposing edits",
                                    scale=2,
                                )
                                editor_pass_reasoning = gr.Dropdown(
                                    REASONING_CHOICES,
                                    value=DEFAULT_CHOICE,
                                    label="Editor reasoning",
                                    info=f"{DEFAULT_CHOICE}: the model's own",
                                )
                                editor_pass_tokens = gr.Number(
                                    None,
                                    precision=0,
                                    minimum=0,
                                    label="Editor max tokens",
                                    info="Per chapter, reasoning included. 0: no limit. "
                                    "Empty: the editor's",
                                )
                                editor_pass_btn = gr.Button("Run editor", scale=1)
                            redo_finalise_btn = gr.Button("Redo Finalise", visible=False)
                            with gr.Accordion("Past rounds", open=False):
                                past_round = gr.Dropdown(
                                    [],
                                    value=None,
                                    label="Round",
                                    info="Every chat reply and editor pass, newest first. Edits "
                                    "are shown against the text they were proposed for",
                                )
                                past_view = gr.HTML()
                                with gr.Row():
                                    reopen_btn = gr.Button(
                                        "Reopen unapplied edits", interactive=False
                                    )
                                    restore_btn = gr.Button(
                                        "Restore to before this round", interactive=False
                                    )
                        with gr.Tab("Edit"):
                            edit_note = gr.Markdown()
                            edit_step = gr.Dropdown([], value=None, label="Step")
                            # what the chosen step held when loaded: {"index", "text", "fields"}
                            edit_loaded = gr.State(None)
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

            with gr.Tab("Library", id="library") as library_tab:
                # filled on load and whenever the tab is chosen; reader.js swaps the pages
                reader = gr.HTML(
                    "",
                    js_on_load=_READER_JS,
                    apply_default_css=False,
                    server_functions=[reader_page],
                    elem_id="reader",
                )

            with gr.Tab("Genres", id="genres"):
                gr.Markdown(
                    "The genres on the New story form. Choosing one there pre-fills its "
                    "background context and guidance, which you can still edit for that story. "
                    "A story keeps what it was written with, so changing or deleting a genre "
                    "here leaves it alone."
                )
                # the id of the genre the form is editing (None: a new one)
                editing_genre = gr.State(None)
                with gr.Row(equal_height=True):
                    genre_pick = gr.Dropdown(genre_choices, value=None, label="Edit genre", scale=3)
                    new_genre_btn = gr.Button("New genre", scale=1)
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
            temp: float,
            minp: float,
            tokens: float | None,
            run_mode: RunMode | None,
            edit_chapters: bool,
            editor_choice: str | None,
            previous: PreviousStory | None,
            writer_sees_all_value: bool,
            planner_effort: str | None,
            writer_effort: str | None,
            editor_effort: str | None,
            editor_tokens: float | None,
            *per_step: str | None,
        ) -> tuple[Any, str | None, str]:
            step_model_values = per_step[: len(step_models)]
            guidance_values = per_step[len(step_models) :]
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
                        "temperature": temp,
                        "min_p": minp,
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
            review_key: str | None = None,
        ) -> list[Any]:
            """
            Refresh the workspace; `previous=None` forces it, else unchanged views are skipped.

            `current_key` is `proposal_key`'s value: it's only replaced (rebuilding the edit
            cards and their ticks) when a different round's edits await a decision.
            `review_key`, `review_edits_key`'s, likewise for the editor's edits in review.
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
            if review_key is not None:
                hidden[view_outputs.index(review_edits_key)] = None
            if run is None:
                return hidden
            steps = repo.get_steps(run.id)
            rounds = repo.get_rounds(run.id)
            has_story = any(r.step.kind == "chapter" and r.output for r in steps)
            with exports_lock:
                # the run may have been deleted since it was listed; don't recreate its files
                if repo.get_run(run.id) is None:
                    return hidden
                exports = write_exports(run, steps, config.exports_dir, rounds)
            # revision jobs leave a run `completed`, but can be cancelled all the same
            active = run.status in ACTIVE_STATUSES or jobs.is_active(run.id)
            waiting = run.status == "awaiting_review"
            start, added = plan_completion(workspace, run, steps)
            unfinished = any(r.status != "done" for r in steps)
            # shown while waiting, revising, or failed mid-revision
            review = next((r for r in steps if r.status == "review"), None)
            # not while Revise chat edits (which may change the plan) are being made or decided
            round_open = any(r.status in ("working", "ready") for r in rounds)
            settings_choices = _settings_choices(steps)
            can_review = (
                waiting and review is not None and review.pending is None and not round_open
            )
            return [
                current,
                table,
                ids,
                gr.Column(visible=True),
                _run_header(run, steps),
                gr.Button(
                    _continue_label(steps, start, added),
                    visible=not active and not waiting and (unfinished or bool(added)),
                    interactive=not round_open,
                ),
                gr.Button(visible=active),
                gr.Button(visible=not active),
                gr.Button(visible=False),
                gr.Column(visible=review is not None),
                _review_header(review, steps, round_open=round_open) if review else "",
                _review_messages(review) if review else [],
                gr.Button(interactive=can_review),
                gr.Button(interactive=can_review),
                gr.Button(interactive=can_review),
                gr.Button(interactive=can_review),
                gr.Button(interactive=can_review),
                gr.Accordion(visible=run.status != "completed" and bool(settings_choices)),
                gr.update(choices=settings_choices),
                gr.Button(interactive=not active),
                gr.update(choices=_rework_choices(steps)),
                gr.Button(
                    interactive=not active and not waiting and review is None and not round_open
                ),
                gr.Button(interactive=not active),
                revisions_markdown(steps),
                *revise_view(run, steps, rounds, current_key),
                *edit_view(steps, editable=not active),
                gr.Checkbox(value=run.published_at is not None, interactive=has_story),
                _chapter_nav(steps),
                *review_editor_view(run, review, review_key, can_decide=waiting and not round_open),
                gr.Button(interactive=can_review),
                gr.update(choices=_restore_choices(review) if review else []),
                gr.Button(interactive=can_review and bool(review and _restore_choices(review))),
                gr.DownloadButton(value=str(exports.story), visible=has_story),
                gr.DownloadButton(value=str(exports.planning), visible=True),
                gr.DownloadButton(value=str(exports.bundle), visible=True),
                # the prompt is on the Summary tab
                story_markdown(run, steps, with_prompt=False)
                if has_story
                else "*No chapters written yet.*",
                f"{run.id}:{_digest(planning_markdown(run, steps))}",
                summary_markdown(run),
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
            delete_btn,
            confirm_delete_btn,
            review_panel,
            review_header,
            review_chat,
            send_btn,
            accept_btn,
            accept_finish_btn,
            cancel_review_btn,
            regenerate_btn,
            settings_panel,
            settings_steps,
            settings_btn,
            rework_step,
            review_again_btn,
            fork_btn,
            revisions_view,
            revise_note,
            revise_chat,
            proposal_key,
            ticked,
            to_redo,
            apply_btn,
            copy_btn,
            reject_btn,
            revise_send,
            editor_pass_btn,
            redo_finalise_btn,
            past_round,
            revise_targets,
            edit_note,
            edit_step,
            save_edit_btn,
            published,
            chapter_nav,
            review_edits_key,
            review_ticked,
            review_to_redo,
            apply_edits_btn,
            reject_edits_btn,
            review_editor,
            review_editor_note,
            run_editor_btn,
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

        def review_editor_view(
            run: RunRecord, review: StepRecord | None, current_key: str | None, *, can_decide: bool
        ) -> list[Any]:
            """
            The review panel's editor outputs, in `view_outputs` order (but Run editor's).

            The edit cards' key (and ticks: all, at first) only change when other edits await
            a decision.
            """
            pending = review.pending_edits if review else None
            proposals = pending.proposals if pending else None
            key = (
                f"{run.id}:{review.step.index}:{pending.version}"
                if review and pending and proposals is not None and can_decide
                else None
            )
            key_outputs: list[Any] = (
                [gr.update()] * 3
                if key == current_key
                else [key, list(range(1, len(proposals or []) + 1)), {}]
            )
            then = " & accept" if review and review.accepting else ""
            chapter = review is not None and review.step.kind == "chapter"
            return [
                *key_outputs,
                gr.Button(f"Apply ticked{then}", visible=key is not None),
                gr.Button(f"Reject all{then}", visible=key is not None),
                gr.Column(visible=chapter),
                _editor_info(run, review) if review and chapter else "",
            ]

        def revise_view(
            run: RunRecord,
            steps: list[StepRecord],
            rounds: list[RevisionRound],
            current_key: str | None,
        ) -> list[Any]:
            """The Revise tab's outputs, in `view_outputs` order."""
            revisable = run.status in REVISABLE_STATUSES and not jobs.is_active(run.id)
            open_round = next((r for r in rounds if r.status in ("working", "ready")), None)
            ready = open_round if open_round and open_round.status == "ready" else None
            key = f"{run.id}:{ready.round}" if ready and revisable else None
            stale = revisable and run.status == "completed" and finalise_is_stale(steps)
            if key == current_key:
                key_outputs: list[Any] = [gr.update()] * 3
            else:
                fit = edit_fit(ready, steps) if key and ready else {}
                key_outputs = [key, [n for n, problem in fit.items() if problem is None], {}]
            can_start = revisable and open_round is None
            return [
                _revise_note(run, open_round, stale=stale),
                _revise_messages(rounds, steps),
                *key_outputs,
                gr.Button(visible=key is not None),
                gr.Button(visible=key is not None),
                gr.Button(visible=key is not None),
                gr.Button(interactive=can_start),
                gr.Button(interactive=can_start),
                gr.Button(visible=stale, interactive=can_start),
                gr.update(choices=_round_choices(rounds)),
                gr.update(choices=target_choices(steps)),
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
            run_id: str | None, current_key: str | None = None, review_key: str | None = None
        ) -> list[Any]:
            return render(run_id, previous=None, current_key=current_key, review_key=review_key)

        render_inputs: list[Any] = [selected_run, proposal_key, review_edits_key]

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
            planner_reasoning,
            writer_reasoning,
            editor_reasoning,
            editor_max_tokens,
            *step_models,
            *guidance_boxes,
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
            previous = (
                PreviousStory(
                    title=story_title(run),
                    chapters=tuple(
                        r.output for r in steps if r.step.kind == "chapter" and r.output
                    ),
                    run_id=run.id,
                    planning=tuple(
                        (r.step.label, r.output)
                        for r in steps
                        if r.step.name in config.sequel.context_steps and r.output
                    ),
                )
                if sequel
                else run.previous_story
            )
            return [
                run.planner_model,
                run.writer_model,
                gr.Dropdown(
                    choices=_new_story_genre_choices(repo.list_genres(), carried),
                    value=STORY_GENRE,
                ),
                carried,
                _sequel_background(run) if sequel else run.background,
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
                s.planner_reasoning or DEFAULT_CHOICE,
                s.writer_reasoning or DEFAULT_CHOICE,
                (run.editor.settings.reasoning if run.editor else None) or DEFAULT_CHOICE,
                run.editor.settings.max_tokens if run.editor else config.editor.max_tokens,
                *_step_model_overrides(pipeline, run, steps),
                # the guidance the run actually used, which may have been edited
                *[run.genre_guidance.get(prompt_name, "") for prompt_name, _ in guidance_slots],
            ]

        def select_in_table(run_ids: list[str], evt: gr.SelectData) -> list[Any]:
            # Dataframe selections report [row, col]
            index = cast("int | Sequence[int]", evt.index)
            row, col = (index, None) if isinstance(index, int) else (index[0], index[1])
            unchanged = [gr.update()] * (2 + len(new_story_inputs))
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
        not_sequel_btn.click(not_a_sequel, outputs=sequel_source)

        runs_table.select(
            select_in_table,
            inputs=table_run_ids,
            outputs=[selected_run, tabs, *new_story_inputs],
        ).then(force_render, inputs=render_inputs, outputs=view_outputs)
        refresh.click(force_render, inputs=render_inputs, outputs=view_outputs)
        timer.tick(
            render,
            inputs=[selected_run, fingerprint, proposal_key, review_edits_key],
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
                    gr.Warning("Decide on the Revise tab's proposed edits first")
                    return
                # planned afresh, in case the view is stale
                start, added = plan_completion(workspace, run, repo.get_steps(run.id))
                if added:
                    repo.replace_steps_from(run.id, start, added)
                jobs.submit(run.id)

        def step_in_review(
            run_id: str | None, *, deciding: bool = False
        ) -> tuple[RunRecord, StepRecord]:
            """
            The run and its step waiting for review; a gr.Error if there isn't one.

            With `deciding`, the step must have the editor's edits awaiting a decision (else,
            nothing pending).
            """
            run = repo.get_run(run_id) if run_id else None
            if run is None or run.status != "awaiting_review" or jobs.is_active(run.id):
                raise gr.Error("This run isn't waiting for review")
            record = next((r for r in repo.get_steps(run.id) if r.status == "review"), None)
            pending = record.pending if record else None
            if record is None or (pending is not None) != deciding:
                raise gr.Error("This run isn't waiting for review")
            if deciding and (pending is None or pending.proposals is None):
                raise gr.Error("The editor's edits aren't ready yet")
            if any(r.status in ("working", "ready") for r in repo.get_rounds(run.id)):
                raise gr.Error("Decide on the Revise tab's proposed edits first")
            return run, record

        def chapter_editor(run: RunRecord, record: StepRecord) -> EditorSettings:
            """
            A chapter's editor (from Step settings); else the story's; else one on its writer.

            The last uses `prompts/editor.md` as it is now, as the Revise tab's editor does.
            """
            return (
                record.editor
                or run.editor
                or plan_editor(
                    workspace,
                    model_id=run.writer_model,
                    genre_name=run.genre_context_name,
                    story_prompt=run.story_prompt,
                    settings=run.settings,
                    genre_guidance=run.genre_guidance,
                    background=run.background,
                    max_tokens=config.editor.max_tokens,
                )
            )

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

        def send_feedback(run_id: str | None, feedback: str | None) -> str:
            """Ask for a revision of the step in review; clears the feedback box."""
            if not feedback or not feedback.strip():
                raise gr.Error("Write some feedback first")
            with review_lock:
                run, record = step_in_review(run_id)
                repo.add_feedback(
                    run.id,
                    record.step.index,
                    model_id=record.step.model_id,
                    feedback=feedback.strip(),
                    prompt=revise_prompt(workspace, feedback),
                )
                jobs.submit(run.id)
            return ""

        def accept(run_id: str | None, *, finish: bool) -> None:
            """
            Accept the step in review, a story's chapter once the editor's edits are decided.

            The chapter's editor goes over the latest version, unless it's the editor's own.
            """
            with review_lock:
                run, record = step_in_review(run_id)
                # a version brought back by Restore is the editor's if it was
                latest = record.lineage[-1] if record.versions else None
                if (
                    run.editor is not None
                    and record.step.kind == "chapter"
                    and (latest is None or latest.source != "editor")
                ):
                    editor = chapter_editor(run, record)
                    repo.request_edits(run.id, record.step.index, editor, accepting=True)
                else:
                    try:
                        promote(repo, run.id, record)
                    except StepFailedError as e:
                        raise gr.Error(str(e)) from e
                if finish:
                    repo.set_mode(run.id, "one-shot")
                jobs.submit(run.id)

        def accept_review(run_id: str | None) -> None:
            """Accept the step's latest version and continue to the next step."""
            accept(run_id, finish=False)

        def accept_finish(run_id: str | None) -> None:
            """Accept it, then run the rest without pausing for review."""
            accept(run_id, finish=True)

        def run_review_editor(
            run_id: str | None,
            model_id: str | None = None,
            reasoning: str | None = None,
            max_tokens: float | None = None,
        ) -> tuple[None, None, None]:
            """
            Have the chapter's editor propose edits to the chapter in review.

            A model, reasoning or max_tokens chosen is for this pass only: the chapter's editor
            stays as it was. Resets the choices.
            """
            with review_lock:
                run, record = step_in_review(run_id)
                if record.step.kind != "chapter":
                    raise gr.Error("The editor edits chapters")
                editor = edited_editor(
                    chapter_editor(run, record), (model_id or "").strip(), reasoning, max_tokens
                )
                check_efforts([(editor.model_id, editor.settings.reasoning)])
                repo.request_edits(run.id, record.step.index, editor, accepting=False)
                jobs.submit(run.id)
            return None, None, None

        def decide_review_edits(
            run_id: str | None,
            key: str | None,
            numbers: Sequence[int],
            redo: dict[int, str] | None = None,
        ) -> None:
            """
            Apply the ticked editor's edits (rejecting the rest), then accept if asked to.

            Those in `redo` are asked of the editor again instead: accepting waits for them.
            `key` names the edits ticked ("run_id:step:version"): refused if others await now.
            """
            with review_lock:
                run, record = step_in_review(run_id, deciding=True)
                pending = record.pending_edits
                assert pending is not None
                if key != f"{run.id}:{record.step.index}:{pending.version}":
                    raise gr.Error("These edits have been decided since: review the latest ones")
                decided = decide_edits(repo, run.id, record.step.index, set(numbers), redo)
                again = sum(p.status == "redo" for p in decided)
                if again:
                    jobs.submit(run.id)  # the editor's pass on them
                elif record.accepting:
                    accepted = next(r for r in repo.get_steps(run.id) if r.status == "review")
                    try:
                        promote(repo, run.id, accepted)
                    except StepFailedError as e:
                        raise gr.Error(str(e)) from e
                    jobs.submit(run.id)
            applied = sum(p.status == "applied" for p in decided)
            stale = sum(p.status == "stale" for p in decided)
            gr.Info(
                f"Applied {applied} of the editor's {len(decided)} edits"
                + (f" ({stale} no longer fitted)" if stale else "")
                + (f"; asking again for {again}" if again else "")
                + (": accepted" if record.accepting and not again else "")
            )

        def apply_review_edits(
            run_id: str | None,
            key: str | None,
            numbers: list[int] | None,
            redo: dict[int, str] | None = None,
        ) -> None:
            """Apply the ticked edits, ask the editor again for those sent back, reject the rest."""
            decide_review_edits(run_id, key, numbers or [], redo)

        def reject_review_edits(run_id: str | None, key: str | None) -> None:
            decide_review_edits(run_id, key, [])

        def cancel_review(run_id: str | None) -> None:
            """Take the step out of review, keeping its drafts; the run pauses."""
            with review_lock:
                run, record = step_in_review(run_id)
                repo.cancel_review(run.id, record.step.index)
            gr.Info(
                f"Stopped reviewing {record.step.label}: Continue carries on, writing it afresh"
                if record.output is None
                else f"Stopped reviewing {record.step.label}: it keeps the text it had"
            )

        def regenerate(run_id: str | None, model_id: str | None) -> str:
            """Write the step in review again, on the chosen model; resets the choice."""
            with review_lock:
                run, record = step_in_review(run_id)
                step = record.step
                chosen = (model_id or "").strip()
                chosen = step.model_id if chosen in ("", SAME_MODEL) else chosen
                check_efforts([(chosen, step.settings.reasoning)])
                repo.regenerate_step(
                    run.id, step.index, model_id=chosen, settings=with_model(step.settings, chosen)
                )
                jobs.submit(run.id)
            return SAME_MODEL

        def restore_version(run_id: str | None, version: int | None) -> None:
            """
            Bring an earlier version of the step in review back as its latest; resets the choice.

            Empty: the one before the latest. The step goes back to the model that wrote it (or
            last revised it), for its feedback and Regenerate.
            """
            with review_lock:
                run, record = step_in_review(run_id)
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
                model = next(
                    (
                        v.model_id
                        for v in reversed(version_lineage(written[: origin + 1]))
                        if v.source in ("writer", "feedback")
                    ),
                    step.model_id,
                )
                settings = (
                    with_model(step.settings, model) if model != step.model_id else (step.settings)
                )
                check_efforts([(model, settings.reasoning)])
                repo.restore_version(run.id, step.index, number, model_id=model, settings=settings)
            gr.Info(
                f"Restored version {number} of {step.label}"
                + (f", on {model}" if model != step.model_id else "")
            )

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

        def paused_run(run_id: str | None, action: str) -> RunRecord:
            """The run, if nothing is running for it; a gr.Error otherwise."""
            run = repo.get_run(run_id) if run_id else None
            if run is None or run.status in ACTIVE_STATUSES or jobs.is_active(run.id):
                raise gr.Error(f"{action} is available once nothing is running for this run")
            return run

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
                            chapter_editor(run, r),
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
                no_open_round(run)
                record = next((r for r in steps if r.step.index == index), None)
                if record is None or record.status != "done":
                    raise gr.Error("Review a step that's been written")
                repo.review_step(run.id, record.step.index)
            gr.Info(f"{record.step.label} is in review: accept it to carry on")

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
            gr.Info(f"Forked from {record.step.label}: review it to continue")
            return fork_id

        def clear_choices() -> tuple[Any, ...]:
            """
            Forget the steps chosen, Regenerate's model and the settings for another run.

            Run editor's choices for one pass, and the version to restore, too.
            """
            return (
                *(None, None, SAME_MODEL, *[None] * len(settings_values), ""),
                *(None, None, None, None),
            )

        # --- Revise (finished stories, or paused ones) ---

        def revisable_run(run_id: str | None) -> RunRecord:
            """A run finished or paused, with no job running; a gr.Error otherwise."""
            run = repo.get_run(run_id) if run_id else None
            if run is None or run.status not in REVISABLE_STATUSES or jobs.is_active(run.id):
                raise gr.Error("Revising is available once nothing is being written for the story")
            return run

        def submit_round(
            run_id: str, number: int, work: Callable[[ModelFactory], Awaitable[None]]
        ) -> None:
            jobs.submit_revision(
                run_id,
                work,
                on_cancel=lambda: repo.fail_round_if_working(run_id, number, error="cancelled"),
            )

        def no_open_round(run: RunRecord) -> None:
            if any(r.status in ("working", "ready") for r in repo.get_rounds(run.id)):
                raise gr.Error("Decide on the proposed edits first")

        def round_settings(
            model_id: str, reasoning: str | None, max_tokens: float | None
        ) -> tuple[ReasoningEffort | None, int | None]:
            """A round's reasoning and max_tokens from its boxes (0: no limit; None: default)."""
            effort = _effort(reasoning)
            check_efforts([(model_id, effort)])
            return effort, None if max_tokens is None else int(max_tokens)

        def send_revision(
            run_id: str | None,
            model_id: str | None,
            message: str | None,
            targets: list[int] | None,
            reasoning: str | None = None,
            max_tokens: float | None = None,
        ) -> str:
            """Start a Revise chat round with the user's message; clears the message box."""
            if not message or not message.strip():
                raise gr.Error("Write a message first")
            if not targets:
                raise gr.Error("Tick what the chat may edit")
            with review_lock:
                run = revisable_run(run_id)
                no_open_round(run)
                choices = {index for _, index in target_choices(repo.get_steps(run.id))}
                if not set(targets) <= choices:
                    raise gr.Error(
                        "Some of the ticked steps aren't written: refresh and tick again"
                    )
                chosen = (model_id or "").strip() or _revise_model(run)
                effort, limit = round_settings(chosen, reasoning, max_tokens)
                number = repo.start_round(
                    run.id,
                    "chat",
                    chosen,
                    request=message.strip(),
                    targets=sorted(targets),
                    reasoning=effort,
                    max_tokens=limit,
                )
                submit_round(
                    run.id, number, lambda f: revise_story(repo, workspace, run.id, number, f)
                )
            return ""

        def run_editor_pass(
            run_id: str | None,
            model_id: str | None,
            reasoning: str | None = None,
            max_tokens: float | None = None,
        ) -> None:
            """Have the editor propose edits to every chapter."""
            with review_lock:
                run = revisable_run(run_id)
                no_open_round(run)
                chosen = (model_id or "").strip() or _editor_pass_model(run, config.editor.model)
                effort, limit = round_settings(chosen, reasoning, max_tokens)
                number = repo.start_round(
                    run.id, "editor", chosen, reasoning=effort, max_tokens=limit
                )
                submit_round(
                    run.id, number, lambda f: editor_pass(repo, workspace, run.id, number, f)
                )

        def round_to_decide(run_id: str | None, key: str | None) -> tuple[RunRecord, int]:
            """The run and its round `key` (the one whose cards are showing), if still ready."""
            run = revisable_run(run_id)
            ready = next((r for r in repo.get_rounds(run.id) if r.status == "ready"), None)
            if ready is None:
                raise gr.Error("No edits are waiting for a decision")
            if key != f"{run.id}:{ready.round}":
                raise gr.Error("These edits are out of date: refresh to see the current ones")
            return run, ready.round

        def redo_edits(run_id: str, number: int) -> None:
            """Ask the chat again for round `number`'s edits sent back to redo, if any."""
            if (again := start_redo(repo, run_id, number)) is not None:
                submit_round(
                    run_id, again, lambda f: revise_story(repo, workspace, run_id, again, f)
                )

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
                redo_edits(run.id, number)
            gr.Info(_outcome_summary(outcome))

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
                except ValueError as e:
                    raise gr.Error(str(e)) from e
                redo_edits(copy_id, number)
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

        def redo_finalise(run_id: str | None) -> None:
            """Put the title step back in review, written again from the story as it is now."""
            with review_lock:
                run = revisable_run(run_id)
                if run.status != "completed":
                    raise gr.Error("Finalise is redone once the story is finished")
                no_open_round(run)
                title = next((r for r in repo.get_steps(run.id) if r.step.kind == "title"), None)
                if title is None:
                    raise gr.Error("This run has no Finalise step")
                repo.review_step(run.id, title.step.index, rewrite=True)
                jobs.submit(run.id)

        def reopen_past(run_id: str | None, number: int | None) -> None:
            """Offer the viewed round's unapplied edits again, for ticking."""
            with review_lock:
                run = revisable_run(run_id)
                no_open_round(run)
                try:
                    reopen_round(repo, run.id, int(number or 0))
                except ValueError as e:
                    raise gr.Error(str(e)) from e

        def restore_past(run_id: str | None, number: int | None) -> None:
            """Put the story back as it was just before the viewed round was applied."""
            with review_lock:
                run = revisable_run(run_id)
                no_open_round(run)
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

        def revise_models(run_id: str | None) -> tuple[Any, ...]:
            """
            Default the Revise tab's models, their settings and what it may edit, for the run.

            The chat's reasoning is the model's own; the editor's, the run's editor's (else
            config.yaml's). Clears the round view too.
            """
            run = repo.get_run(run_id) if run_id else None
            if run is None:
                return (*[gr.update()] * 6, None, gr.update())
            steps = repo.get_steps(run.id)
            editor_effort = (
                run.editor.settings.reasoning if run.editor is not None else config.editor.reasoning
            )
            return (
                _revise_model(run),
                DEFAULT_CHOICE,
                revise_max_tokens(run),
                _editor_pass_model(run, config.editor.model),
                editor_effort or DEFAULT_CHOICE,
                editor_pass_max_tokens(workspace, run),
                None,
                gr.update(
                    choices=target_choices(steps),
                    value=default_targets(run, steps, config.editor.context_steps),
                ),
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
                    None,
                ]
            loaded = {"index": record.step.index, "text": text}
            parsed = parse_finalise(text) if record.step.kind == "title" else None
            if parsed is None or isinstance(parsed, str):
                return [
                    gr.Textbox(value=text, visible=True),
                    gr.Column(visible=False),
                    *[""] * 4,
                    {**loaded, "fields": False},
                ]
            return [
                gr.Textbox(value="", visible=False),
                gr.Column(visible=True),
                parsed.title,
                parsed.teaser,
                parsed.synopsis,
                parsed.author_notes,
                {**loaded, "fields": True},
            ]

        def save_edit(
            run_id: str | None,
            loaded: dict[str, Any] | None,
            text: str | None,
            title: str | None,
            teaser: str | None,
            synopsis: str | None,
            notes: str | None,
        ) -> dict[str, Any]:
            """Save the edited text as the step's new version; returns what's now loaded."""
            if not loaded:
                raise gr.Error("Choose a step to edit")
            with review_lock:
                run = repo.get_run(run_id) if run_id else None
                if run is None or run.status in ACTIVE_STATUSES or jobs.is_active(run.id):
                    raise gr.Error("Editing is available once nothing is running for this run")
                record = next(
                    (r for r in repo.get_steps(run.id) if r.step.index == loaded["index"]), None
                )
                current = _editable_text(record) if record is not None else None
                if record is None or current is None:
                    raise gr.Error("This step can't be edited now")
                label = _edit_label(record)
                if current != loaded["text"]:
                    raise gr.Error(
                        f"{label} has changed since you opened it. Copy your changes, then "
                        "Discard changes to load the new text"
                    )
                if loaded["fields"]:
                    finalise = _finalise_from_fields(title, teaser, synopsis, notes)
                    if finalise == parse_finalise(current):
                        gr.Info("No changes to save")
                        return loaded
                    output = format_finalise(finalise)
                else:
                    output = (text or "").strip()
                    if not output:
                        raise gr.Error("The text is empty")
                    if output == current:
                        gr.Info("No changes to save")
                        return loaded
                    parsed = parse_finalise(output) if record.step.kind == "title" else None
                    if isinstance(parsed, str) and record.status == "done":
                        raise gr.Error(f"Can't save {label}: {parsed}")
                    finalise = parsed if isinstance(parsed, Finalise) else None
                repo.edit_step(run.id, record.step.index, output=output, finalise=finalise)
            gr.Info(f"Saved your edit to {label}")
            return {**loaded, "text": output}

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
                gr.Dropdown(choices=choices, value=None),
                *genre_form(None),
            ]

        def genre_form(chosen: Genre | None) -> list[Any]:
            """The Genres tab's form showing `chosen` (None: blank, for a new genre)."""
            shown = chosen or Genre("")
            return [
                chosen.id if chosen else None,
                shown.name,
                shown.context_name,
                shown.background,
                *[shown.guidance.get(prompt_name, "") for prompt_name, _ in guidance_slots],
                _unused_guidance_note(shown, guidance_slots),
                gr.Button(visible=chosen is not None),
                gr.Button(visible=False),
            ]

        def pick_genre(genre_id: str | None) -> list[Any]:
            chosen = repo.get_genre(genre_id) if genre_id else None
            if genre_id and chosen is None:
                gr.Warning("That genre no longer exists")
            return genre_form(chosen)

        def new_genre() -> list[Any]:
            return [None, *genre_form(None)]

        def save_genre(
            editing: str | None,
            new_story_genre: str | None,
            carried: StoryGenre | None,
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
            # keep guidance for prompts the form has no box for (see _unused_guidance_note)
            slots = {prompt_name for prompt_name, _ in guidance_slots}
            kept = {
                k: v for k, v in (previous.guidance if previous else {}).items() if k not in slots
            }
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
                gr.Dropdown(choices=_genre_choices(catalogue), value=saved.id),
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
                gr.Dropdown(choices=_genre_choices(catalogue), value=None),
                gr.Dropdown(
                    choices=_new_story_genre_choices(catalogue, carried),
                    value=None if new_story_genre == editing else new_story_genre,
                ),
                *genre_form(None),
            ]

        # --- Library ---

        def refresh_library(page: str | None) -> str:
            """The reader's page read afresh, e.g. with stories published since it was shown."""
            return page_html(repo, location_of(page))

        continue_btn.click(continue_run, inputs=selected_run).then(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        stop_btn.click(stop, inputs=selected_run).then(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        send_btn.click(
            send_feedback, inputs=[selected_run, feedback_box], outputs=feedback_box
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        for button, review_fn in (
            (accept_btn, accept_review),
            (accept_finish_btn, accept_finish),
        ):
            button.click(review_fn, inputs=selected_run).success(
                force_render, inputs=render_inputs, outputs=view_outputs
            )
        pass_editor = [pass_editor_model, pass_editor_reasoning, pass_editor_max_tokens]
        run_editor_btn.click(
            run_review_editor, inputs=[selected_run, *pass_editor], outputs=pass_editor
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        review_chat.change(None, js=SCROLL_TO_LATEST_REPLY)
        cancel_review_btn.click(cancel_review, inputs=selected_run).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        apply_edits_btn.click(
            apply_review_edits,
            inputs=[selected_run, review_edits_key, review_ticked, review_to_redo],
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        reject_edits_btn.click(
            reject_review_edits, inputs=[selected_run, review_edits_key]
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        regenerate_btn.click(
            regenerate, inputs=[selected_run, regenerate_model], outputs=regenerate_model
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        restore_version_btn.click(
            restore_version, inputs=[selected_run, restore_choice], outputs=restore_choice
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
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
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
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
                regenerate_model,
                *settings_values,
                settings_note,
                *pass_editor,
                restore_choice,
            ],
        )
        revise_send.click(
            send_revision,
            inputs=[
                selected_run,
                revise_model,
                revise_box,
                revise_targets,
                revise_reasoning,
                revise_tokens,
            ],
            outputs=revise_box,
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
        editor_pass_btn.click(
            run_editor_pass,
            inputs=[selected_run, editor_pass_model, editor_pass_reasoning, editor_pass_tokens],
        ).success(force_render, inputs=render_inputs, outputs=view_outputs)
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
        redo_finalise_btn.click(redo_finalise, inputs=selected_run).success(
            force_render, inputs=render_inputs, outputs=view_outputs
        )
        selected_run.change(
            revise_models,
            inputs=selected_run,
            outputs=[
                revise_model,
                revise_reasoning,
                revise_tokens,
                editor_pass_model,
                editor_pass_reasoning,
                editor_pass_tokens,
                past_round,
                revise_targets,
            ],
        )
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
        ]
        # `input` (user picks only): saving or deleting sets the pick along with the form
        genre_pick.input(pick_genre, inputs=genre_pick, outputs=genre_form_outputs)
        new_genre_btn.click(new_genre, outputs=[genre_pick, *genre_form_outputs])
        save_genre_btn.click(
            save_genre,
            inputs=[
                editing_genre,
                genre,
                story_genre,
                genre_name_box,
                genre_context_box,
                genre_background_box,
                *genre_guidance_boxes,
            ],
            outputs=[genre_pick, genre, *genre_form_outputs],
        )
        delete_genre_btn.click(
            confirm_delete_genre, outputs=[delete_genre_btn, confirm_delete_genre_btn]
        )
        confirm_delete_genre_btn.click(
            delete_genre,
            inputs=[editing_genre, genre, story_genre],
            outputs=[genre_pick, genre, *genre_form_outputs],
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
                genre_pick,
                *genre_form_outputs,
            ],
        )

    return app


def _step_row_label(step: PipelineStep) -> str:
    return f"{step.label} (all chapters)" if step.is_chapters else step.label


def _default_model_info(step: PipelineStep, planner_model: str, writer_model: str) -> str:
    if step.config.model:
        return f"(default) = {step.config.model} (from config)"
    if step.is_chapters:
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
    if has_guidance_slot(workspace.prompts.get(EDITOR_PROMPT, "")):
        slots.setdefault(EDITOR_PROMPT, "Editor (if on)")
    if has_guidance_slot(workspace.prompts.get(REVISE_STORY_PROMPT, "")):
        slots.setdefault(REVISE_STORY_PROMPT, "Revise chat")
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
        run_default = run.writer_model if pipeline_step.is_chapters else run.planner_model
        default = pipeline_step.config.model or run_default
        # steps the run didn't have (pipeline changed since) fall back to the default
        values.append(used[0] if used and used[0] != default else DEFAULT_CHOICE)
    return values


def _revise_model(run: RunRecord) -> str:
    """The Revise chat's default model: the writer's, or the planner's while it's being written."""
    return run.writer_model if run.status == "completed" else run.planner_model


def _editor_pass_model(run: RunRecord, config_default: str | None) -> str:
    """Run editor's default model: the run's editor's, else the configured one, else its writer."""
    if run.editor is not None:
        return run.editor.model_id
    return config_default or run.writer_model


_EDIT_ICONS = {
    "proposed": "•",
    "applied": "✅",
    "rejected": "✖️",
    "stale": "⚠️ stale",
    "redo": "🔁",
}


def _revise_note(run: RunRecord, open_round: RevisionRound | None, *, stale: bool) -> str:
    if run.status not in REVISABLE_STATUSES:
        return f"*Revising is available once nothing is being written; this story is {run.status}.*"
    lines = [
        "Ask about the story or ask for changes, or have the editor go over every chapter "
        "written. Proposed edits appear here for you to apply or reject; nothing changes "
        "until then."
    ]
    if run.status != "completed":
        carry_on = (
            "Review resumes" if run.status == "awaiting_review" else "**Continue** carries on"
        )
        lines.append(
            "The story isn't finished: edits to its plan shape the chapters still to come. "
            f"{carry_on} once you've decided on the edits."
        )
    if open_round is not None and open_round.status == "working":
        what = "the editor pass" if open_round.kind == "editor" else "your message"
        lines.append(f"*Working on {what} ({open_round.model_id})…*")
    elif open_round is not None:
        lines.append(
            f"**{len(open_round.edits)} proposed edits** below: untick any you don't want, "
            "or tick **Ask again** (with a comment, if you like) to have one proposed again, "
            "then **Apply ticked**."
        )
    if stale:
        lines.append(
            "Chapters have changed since Finalise: **Redo Finalise** writes the title, "
            "teaser, synopsis and author's notes again, for your review."
        )
    return "\n\n".join(lines)


def _revise_messages(
    rounds: Sequence[RevisionRound], steps: Sequence[StepRecord]
) -> list[dict[str, Any]]:
    """Revision rounds as a chat; edits listed briefly with what became of them."""
    labels = {r.step.index: r.step.label for r in steps}
    messages: list[dict[str, Any]] = []
    for r in rounds:
        edits = "\n".join(
            f"- #{e.number} {labels.get(e.step_index, '?')}: {e.edit.reason} "
            f"{_EDIT_ICONS[e.status]}"
            for e in r.edits
        )
        if r.reopened_from is not None:
            body = f"Reopened round #{r.reopened_from} ({r.model_id})"
        elif r.kind == "chat":
            messages.append({"role": "user", "content": r.request or ""})
            body = r.reply or ""
        else:
            body = f"Editor pass ({r.model_id})"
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
    return "Chat" if r.kind == "chat" else "Editor pass"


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
            label = record.step.label if record else "?"
            parts.append(f"<h4>{html.escape(label)}</h4>")
        # no context if the chapter's text from then wasn't kept
        text = (text_as_of(record, r.created_at) if record else None) or ""
        comment = f" · “{html.escape(e.comment)}”" if e.comment else ""
        parts.append(
            f"<p>#{e.number} {html.escape(e.edit.reason)} · "
            f"{_EDIT_STATUS_LABELS[e.status]}{comment}</p>{edit_diff_html(text, e.edit)}"
        )
    return "".join(parts)


_TOKENS = re.compile(r"\s+|\S+")
_DIFF_CONTEXT = 150


def edit_diff_html(text: str, edit: StepEdit) -> str:
    """
    An edit as separate before and after passages, with a little of the chapter around both.

    Words the edit removes are highlighted in the before (`<del class="diff-del">`), words it
    adds in the after (`<ins class="diff-ins">`); a cut shows `[cut]` in the after. Context
    is `<span class="diff-context">` (styled in style.css); everything is escaped.
    """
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
        label = record.step.label if record else "?"
        gr.Markdown(f"#### {label} · {len(proposals)} proposed")
        for proposed in proposals:
            problem = fit.get(proposed.number)
            with gr.Group():
                _edit_card(
                    f"#{proposed.number} {proposed.edit.reason}"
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


def _review_edit_cards(repo: Repository, key: str, ticked: gr.State, redo: gr.State) -> None:
    """
    The editor's edits awaiting a decision on step `key` ("run_id:step:version").

    Each card has Apply and Ask again boxes, as a Revise card has (`_edit_cards`).
    """
    run_id, step_index, _version = key.rsplit(":", 2)
    record = next((r for r in repo.get_steps(run_id) if r.step.index == int(step_index)), None)
    pending = record.pending_edits if record else None
    if record is None or pending is None or not pending.proposals:
        return
    text = record.latest_text or ""
    for number, proposed in enumerate(pending.proposals, 1):
        with gr.Group():
            _edit_card(
                f"#{number} {proposed.edit.reason}",
                number,
                ticked,
                redo,
                applying=True,
                diff=edit_diff_html(text, proposed.edit),
            )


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


def _review_header(record: StepRecord, steps: Sequence[StepRecord], *, round_open: bool) -> str:
    if record.pending_feedback is not None:
        return f"### Revising *{record.step.label}* on your feedback…"
    if (pending := record.pending_edits) is not None:
        if pending.proposals is None:
            return f"### The editor ({pending.model_id}) is going over *{record.step.label}*…"
        then = (
            ", then it's accepted and the story carries on"
            if record.accepting
            else ", then carry on reviewing it"
        )
        lines = [
            f"### The editor's edits to *{record.step.label}*\n\nUntick any you don't want, "
            "or tick **Ask again** (with a comment, if you like) to have the editor propose "
            f"one again, and **Apply ticked**; or **Reject all**{then}."
        ]
        if round_open:
            lines.append("*Decide on the Revise tab's proposed edits first.*")
        return "\n\n".join(lines)
    if record.rewrite:
        return f"### Writing *{record.step.label}* again with {record.step.model_id}…"
    lines = [
        f"### Reviewing *{record.step.label}*\n\nSend feedback for a revision, regenerate it "
        f"(on {record.step.model_id} or another model), or accept the latest version to "
        "continue."
    ]
    if changed := changed_since_draft(steps, record):
        lines.append(
            f"⚠️ {', '.join(changed)} changed after this draft was written: **Regenerate** "
            "writes it again from the text as it is now."
        )
    if round_open:
        lines.append("*Decide on the Revise tab's proposed edits to carry on reviewing.*")
    return "\n\n".join(lines)


def _review_messages(record: StepRecord) -> list[dict[str, Any]]:
    """
    The step's versions as a chat: drafts, edits and feedback rounds.

    Every version before the current one (the latest with text) is folded away: its replies
    are collapsed blocks, to click open. The feedback asking for each stays in view.
    """
    messages: list[dict[str, Any]] = []
    versions = record.versions
    current = max((i for i, v in enumerate(versions) if v.output is not None), default=-1)
    for i, version in enumerate(versions):
        part = _version_messages(versions, i)
        messages.extend(_folded(part, _version_label(version)) if i < current else part)
    if not versions and record.output:  # from before versions were recorded
        messages.append({"role": "assistant", "content": record.output})
    if record.rewrite and versions:
        messages.append({"role": "user", "content": _write_again(record.step.model_id)})
        messages.append({"role": "assistant", "content": "*Writing…*"})
    return messages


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
        who = "Editor" if version.source == "editor" else "Revise chat"
        messages.append(
            {
                "role": "assistant",
                "content": edits_markdown(version.edits) or "No edits needed.",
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


def _editor_info(run: RunRecord, record: StepRecord) -> str:
    """The chapter's editor, and when it runs."""
    editor = record.editor or run.editor
    current = (
        f"Editor: {editor.model_id}, reasoning {reasoning_label(editor.settings)}, "
        f"max_tokens {_limit(editor.settings.max_tokens)}"
        if editor
        else f"Editor: {run.writer_model}, the writer's (the story has no editor)"
    )
    when = (
        "**Accept** has it go over the latest version first, unless that's its own"
        if run.editor
        else "**Run editor** has it propose edits to the latest version"
    )
    return f"{current} (change it in Step settings, or for one pass below). {when}."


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
    chapters = [r.step.chapter_number for r in steps if r.step.kind == "chapter" and r.output]
    if not chapters:
        return ""
    links = "".join(f'<a href="#" data-chapter="{n}">Ch {n}</a>' for n in chapters)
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
        choices.append((f"{review.step.label} (in review) · {review.step.model_id}", REVIEWING))
    ahead: dict[str, list[StepRecord]] = {}
    for record in steps:
        if record.status == "pending":
            ahead.setdefault(record.step.name, []).append(record)
    choices.extend(
        (f"{_settings_label(records)} · {', '.join(models_used(records))}", name)
        for name, records in ahead.items()
    )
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
            f"temperature {values(lambda r: r.step.settings.temperature)} · "
            f"min_p {values(lambda r: r.step.settings.min_p)} · "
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
            f". The story's: temperature {run.settings.temperature} · min_p {run.settings.min_p} · "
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
        "revision": "Revise chat's edits",
        "restore": "Restored",
        "manual": "Your edit",
    }
    origin = f" v{version.restored_from}" if version.restored_from else ""
    who = "" if version.source == "manual" else f" ({version.model_id})"
    return f"v{version.version} · {labels[version.source]}{origin}{who}"


def _rework_choices(steps: Sequence[StepRecord]) -> list[tuple[str, int]]:
    """The steps to review again or fork from: those written."""
    return [(r.step.label, r.step.index) for r in steps if r.status == "done"]


def _edit_choices(steps: Sequence[StepRecord]) -> list[tuple[str, int]]:
    """The Edit tab's steps: every one with text to edit, Finalise as 'Title & summary'."""
    return [(_edit_label(r), r.step.index) for r in steps if _editable_text(r) is not None]


def _edit_label(record: StepRecord) -> str:
    return "Title & summary" if record.step.kind == "title" else record.step.label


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


def _sequel_note(previous: PreviousStory) -> str:
    chars = sum(len(text) for text in previous.chapters)
    chars += sum(len(text) for _, text in previous.planning)
    planning = "".join(f" and {label}" for label, _ in previous.planning)
    return (
        f'**Sequel to "{previous.title}"**: the planning steps read its full text{planning} '
        f"({len(previous.chapters)} chapters, ~{max(1, round(chars / 4400))}K tokens)."
    )


def _sequel_background(run: RunRecord) -> str:
    """Background context for a sequel: the run's author's notes and synopsis."""
    parts = [
        f'This story is a sequel to "{story_title(run)}". '
        "The previous story's author's notes and synopsis follow."
    ]
    if run.author_notes:
        parts.append(f"## Author's notes\n\n{run.author_notes}")
    if run.synopsis:
        parts.append(f"## Synopsis\n\n{run.synopsis}")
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
        record.step.label,
        record.step.model_id,
        _step_status(record, steps),
        record.attempts,
        "" if record.input_tokens is None else str(record.input_tokens),
        "" if record.cache_read_tokens is None else str(record.cache_read_tokens),
        "" if record.output_tokens is None else str(record.output_tokens),
        seconds,
        _versions_summary(record),
        "\n".join(record.notes),
    ]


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
        current = f"{verb}: *{unfinished.step.label}* ({unfinished.step.model_id})"
        if run.status == "running":
            current += _stage(run, unfinished)
        lines.append(current)
        if unfinished.notes:
            lines.append(f"⚠️ Last retry: {unfinished.notes[-1]}")
    if run.status == "awaiting_review" and unfinished is not None:
        lines.append(f"💬 Waiting for your review: *{unfinished.step.label}*")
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
        f"temperature {s.temperature} · min_p {s.min_p} · "
        f"max_tokens {_limit(s.max_tokens)}{reasoning}{editor} · "
        f"created {run.created_at.astimezone():%Y-%m-%d %H:%M} · id `{run.id[:8]}`{copied}"
        "</small>"
    )
    return "\n\n".join(lines)


def _stage(run: RunRecord, record: StepRecord) -> str:
    """What a running step is doing: writing (which attempt), editing or revising."""
    if record.pending_feedback is not None:
        return " · revising on your feedback"
    if (pending := record.pending_edits) is not None:
        return f" · editing with {pending.model_id}"
    if (
        record.versions
        and not record.rewrite
        and run.editor is not None
        and run.mode == "one-shot"
        and record.status != "review"
        and record.step.kind == "chapter"
    ):
        return f" · editing with {run.editor.model_id}"
    if record.started_at is None:
        return ""
    return f" · attempt {record.attempts + 1} · started {record.started_at.astimezone():%H:%M:%S}"
