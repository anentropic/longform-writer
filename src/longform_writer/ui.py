"""Gradio web UI: start new runs and browse, monitor and download past ones."""

import threading
import uuid
from typing import TYPE_CHECKING, Any, cast

import gradio as gr
import gradio.themes as gr_themes
from pydantic import ValidationError

from longform_writer.config import GenerationSettings
from longform_writer.domain import ACTIVE_STATUSES, NewRun
from longform_writer.export import (
    delete_exports,
    models_used,
    planning_markdown,
    story_markdown,
    story_title,
    summary_markdown,
    write_exports,
)
from longform_writer.genres import Genre
from longform_writer.pipeline import plan_completion, plan_steps
from longform_writer.prompts import has_guidance_slot

if TYPE_CHECKING:
    from collections.abc import Sequence

    from longform_writer.config import PipelineStep, Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import PlannedStep, RunRecord, StepRecord
    from longform_writer.jobs import JobManager

DEFAULT_CHOICE = "(default)"
REFRESH_SECONDS = 3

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
    "Out tokens",
    "Seconds",
    "Retry reasons",
]

# Gradio 6 takes custom CSS at launch(); see cli.main
CSS = """
#story-view .prose { font-size: calc(2 * var(--text-md)); }
#story-view .prose h1 { font-size: calc(2 * var(--text-xxl)); }
#story-view .prose h2 { font-size: calc(2 * var(--text-xl)); }
#story-view .prose h3 { font-size: calc(2 * var(--text-lg)); }
#story-view .prose code { font-size: calc(2 * var(--text-xs)); }
"""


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
    "completed": "✅",
    "failed": "❌",
    "cancelled": "⏹️",
    "interrupted": "⚠️",
}


def build_app(workspace: Workspace, repo: Repository, jobs: JobManager) -> gr.Blocks:
    config = workspace.config
    pipeline = config.steps
    model_choices = list(config.models)
    genre_names = list(workspace.genres)
    guidance_slots = _guidance_slots(workspace)
    gen = config.generation
    # export files are served by URL, so writing and deleting them must not interleave
    exports_lock = threading.Lock()

    with gr.Blocks(title="Longform Writer") as app:
        selected_run = gr.State(None)
        table_run_ids = gr.State([])
        fingerprint = gr.State("")

        with gr.Tabs() as tabs:
            with gr.Tab("New story", id="new"), gr.Row():
                with gr.Column(scale=3):
                    model = gr.Dropdown(
                        model_choices,
                        value=config.default_model,
                        allow_custom_value=True,
                        label="Model (all steps)",
                        info="Pick a preset or type any OpenRouter model code",
                    )
                    genre = gr.Dropdown(genre_names, value=genre_names[0], label="Genre")
                    background = gr.Textbox(
                        workspace.genres[genre_names[0]].background or "",
                        lines=4,
                        max_lines=20,
                        label="Background context",
                        info="Optional. Added to the brainstorm prompt, before the story prompt",
                    )
                    story_prompt = gr.Textbox(
                        workspace.genres[genre_names[0]].example or "",
                        lines=6,
                        label="Story prompt",
                        info="Pre-filled with the genre's example; edit or replace it",
                    )
                    with gr.Accordion("Per-step models", open=False):
                        step_models = [
                            gr.Dropdown(
                                [DEFAULT_CHOICE, *model_choices],
                                value=DEFAULT_CHOICE,
                                allow_custom_value=True,
                                label=_step_row_label(step),
                                info=_default_model_info(step, config.default_model),
                            )
                            for step in pipeline
                        ]
                        reset_models = gr.Button("Reset all to default", size="sm")
                    with gr.Accordion("Advanced", open=False):
                        n_chapters = gr.Slider(
                            2, 30, value=gen.n_chapters, step=1, label="Chapters"
                        )
                        words_per_chapter = gr.Number(
                            gen.words_per_chapter,
                            precision=0,
                            minimum=50,
                            label="Words per chapter",
                        )
                        temperature = gr.Slider(
                            0, 2, value=gen.temperature, step=0.05, label="Temperature"
                        )
                        min_p = gr.Slider(0, 1, value=gen.min_p, step=0.01, label="min_p")
                        max_tokens = gr.Number(
                            gen.max_tokens,
                            precision=0,
                            minimum=256,
                            label="Max tokens per response",
                        )
                    generate = gr.Button("Generate", variant="primary")
                with gr.Column(scale=2):
                    gr.Markdown(
                        "### Genre guidance\n\nAdded to each step's prompt. Pre-filled from "
                        "`genres.yaml`; edit freely, or clear a box to skip it."
                    )
                    first_genre = workspace.genres[genre_names[0]]
                    guidance_boxes = [
                        gr.Textbox(
                            first_genre.steps.get(prompt_name, ""),
                            lines=2,
                            max_lines=12,
                            label=label,
                        )
                        for prompt_name, label in guidance_slots
                    ]

            with gr.Tab("Library", id="library"):
                refresh = gr.Button("Refresh", size="sm")
                runs_table = gr.Dataframe(
                    headers=RUN_HEADERS, interactive=False, wrap=True, max_height=320
                )
                with gr.Column(visible=False) as detail:
                    run_header = gr.Markdown()
                    with gr.Row():
                        complete_btn = gr.Button("Complete", variant="primary", visible=False)
                        cancel_btn = gr.Button("Cancel", variant="stop", visible=False)
                        delete_btn = gr.Button("Delete", visible=False)
                        confirm_delete_btn = gr.Button(
                            "Confirm delete", variant="stop", visible=False
                        )
                    with gr.Row():
                        story_dl = gr.DownloadButton("Story (.md)", visible=False)
                        planning_dl = gr.DownloadButton("Planning (.md)", visible=False)
                        bundle_dl = gr.DownloadButton("Bundle (.zip)", visible=False)
                    with gr.Tabs():
                        with gr.Tab("Story"):
                            story_view = gr.Markdown(elem_id="story-view")
                        with gr.Tab("Planning"):
                            planning_view = gr.Markdown()
                        with gr.Tab("Steps"):
                            steps_table = gr.Dataframe(
                                headers=STEP_HEADERS, interactive=False, wrap=True
                            )
                        with gr.Tab("Summary"):
                            # models often separate paragraphs with single newlines
                            summary_view = gr.Markdown(line_breaks=True)
        timer = gr.Timer(REFRESH_SECONDS)

        # --- New story ---

        examples = {g.example for g in workspace.genres.values() if g.example}
        backgrounds = {g.background for g in workspace.genres.values() if g.background}
        # every genre's text per prompt, to tell yaml-provided guidance from user edits
        known_guidance = {
            prompt_name: {
                g.steps[prompt_name] for g in workspace.genres.values() if prompt_name in g.steps
            }
            for prompt_name, _ in guidance_slots
        }

        def change_genre(
            name: str,
            current_background: str | None,
            current_prompt: str | None,
            *current: str | None,
        ) -> list[Any]:
            """Swap in the new genre's yaml values, keeping anything the user wrote."""
            chosen = workspace.genres.get(name, Genre())

            def untouched(value: str | None, known: set[str]) -> bool:
                return not (value or "").strip() or value in known

            context = (
                chosen.background or ""
                if untouched(current_background, backgrounds)
                else gr.update()
            )
            prompt = chosen.example or "" if untouched(current_prompt, examples) else gr.update()
            boxes = [
                chosen.steps.get(prompt_name, "")
                if untouched(value, known_guidance[prompt_name])
                else gr.update()
                for (prompt_name, _), value in zip(guidance_slots, current, strict=True)
            ]
            return [context, prompt, *boxes]

        # `input` (user changes only), so reusing a run doesn't swap out its values
        genre.input(
            change_genre,
            inputs=[genre, background, story_prompt, *guidance_boxes],
            outputs=[background, story_prompt, *guidance_boxes],
        )

        def update_default_infos(all_steps_model: str) -> list[Any]:
            return [gr.update(info=_default_model_info(step, all_steps_model)) for step in pipeline]

        model.change(update_default_infos, inputs=model, outputs=step_models)
        reset_models.click(
            lambda: [DEFAULT_CHOICE] * len(step_models), inputs=None, outputs=step_models
        )

        def start_run(
            model_id: str | None,
            genre_name: str | None,
            context: str | None,
            prompt: str | None,
            chapters: float,
            words: float | None,
            temp: float,
            minp: float,
            tokens: float | None,
            *per_step: str | None,
        ) -> tuple[Any, str | None, str]:
            step_model_values = per_step[: len(step_models)]
            guidance_values = per_step[len(step_models) :]
            if not model_id or not model_id.strip():
                raise gr.Error("Choose or enter a model")
            if not genre_name or genre_name not in workspace.genres:
                raise gr.Error("Choose a genre")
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
                        "max_tokens": int(tokens or gen.max_tokens),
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
            steps = plan_steps(
                workspace,
                genre_name=genre_name,
                story_prompt=prompt,
                default_model=model_id.strip(),
                settings=settings,
                model_overrides=overrides,
                genre_guidance=guidance,
                background=context or "",
            )
            run = repo.create_run(
                NewRun(
                    id=uuid.uuid4().hex,
                    default_model=model_id.strip(),
                    genre_name=genre_name,
                    genre_guidance=guidance,
                    story_prompt=prompt.strip(),
                    settings=settings,
                    background=(context or "").strip(),
                ),
                steps,
            )
            jobs.submit(run.id)
            gr.Info(f"Started: {story_title(run)}")
            return gr.Tabs(selected="library"), run.id, ""

        # --- Library ---

        def render(run_id: str | None, previous: str | None) -> list[Any]:
            """Refresh the library; `previous=None` forces it, else unchanged views are skipped."""
            runs = repo.list_runs()
            run = next((r for r in runs if r.id == run_id), None)
            current = _fingerprint(runs, run)
            if current == previous:
                return [gr.update()] * len(view_outputs)
            table = {
                "headers": RUN_HEADERS,
                "data": [_run_row(r) for r in runs],
            }
            ids = [r.id for r in runs]
            hidden = [
                current,
                table,
                ids,
                gr.Column(visible=False),
                *[gr.update()] * (len(view_outputs) - 4),
            ]
            if run is None:
                return hidden
            steps = repo.get_steps(run.id)
            has_story = any(r.step.kind == "chapter" and r.output for r in steps)
            with exports_lock:
                # the run may have been deleted since it was listed; don't recreate its files
                if repo.get_run(run.id) is None:
                    return hidden
                exports = write_exports(run, steps, config.exports_dir)
            active = run.status in ACTIVE_STATUSES
            start, added = plan_completion(workspace, run, steps)
            unfinished = any(r.status == "pending" for r in steps)
            return [
                current,
                table,
                ids,
                gr.Column(visible=True),
                _run_header(run, steps),
                gr.Button(
                    _complete_label(steps, start, added),
                    visible=not active and (unfinished or bool(added)),
                ),
                gr.Button(visible=active),
                gr.Button(visible=not active),
                gr.Button(visible=False),
                gr.DownloadButton(value=str(exports.story), visible=has_story),
                gr.DownloadButton(value=str(exports.planning), visible=True),
                gr.DownloadButton(value=str(exports.bundle), visible=True),
                # the prompt is on the Summary tab
                story_markdown(run, steps, with_prompt=False)
                if has_story
                else "*No chapters written yet.*",
                planning_markdown(run, steps),
                summary_markdown(run),
                {"headers": STEP_HEADERS, "data": [_step_row(r) for r in steps]},
            ]

        view_outputs: list[Any] = [
            fingerprint,
            runs_table,
            table_run_ids,
            detail,
            run_header,
            complete_btn,
            cancel_btn,
            delete_btn,
            confirm_delete_btn,
            story_dl,
            planning_dl,
            bundle_dl,
            story_view,
            planning_view,
            summary_view,
            steps_table,
        ]

        def force_render(run_id: str | None) -> list[Any]:
            return render(run_id, previous=None)

        new_story_inputs: list[Any] = [
            model,
            genre,
            background,
            story_prompt,
            n_chapters,
            words_per_chapter,
            temperature,
            min_p,
            max_tokens,
            *step_models,
            *guidance_boxes,
        ]

        generate.click(
            start_run,
            inputs=new_story_inputs,
            outputs=[tabs, selected_run, fingerprint],
        ).success(force_render, inputs=selected_run, outputs=view_outputs)

        def reuse_run(run: RunRecord, *, sequel: bool = False) -> list[Any]:
            """
            Values for the New story form that reproduce a past run's parameters.

            A sequel keeps them too, but starts from the run's synopsis and author's notes
            as background, with an empty story prompt.
            """
            genre_value: Any = run.genre_name
            if run.genre_name not in workspace.genres:
                gr.Warning(f"Genre {run.genre_name!r} is no longer in genres.yaml")
                genre_value = gr.update()
            s = run.settings
            return [
                run.default_model,
                genre_value,
                _sequel_background(run) if sequel else run.background,
                "" if sequel else run.story_prompt,
                s.n_chapters,
                s.words_per_chapter,
                s.temperature,
                s.min_p,
                s.max_tokens,
                *_step_model_overrides(pipeline, run, repo.get_steps(run.id)),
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

        runs_table.select(
            select_in_table,
            inputs=table_run_ids,
            outputs=[selected_run, tabs, *new_story_inputs],
        ).then(force_render, inputs=selected_run, outputs=view_outputs)
        refresh.click(force_render, inputs=selected_run, outputs=view_outputs)
        timer.tick(render, inputs=[selected_run, fingerprint], outputs=view_outputs)
        app.load(force_render, inputs=selected_run, outputs=view_outputs)

        def complete_run(run_id: str | None) -> None:
            """Finish the run's pending steps, after adding any the pipeline now has."""
            run = repo.get_run(run_id) if run_id else None
            if run is None:
                return
            if run.status in ACTIVE_STATUSES or jobs.is_active(run.id):
                gr.Warning("Run is already active")
                return
            # planned afresh, in case the view is stale
            start, added = plan_completion(workspace, run, repo.get_steps(run.id))
            if added:
                repo.replace_steps_from(run.id, start, added)
            jobs.submit(run.id)

        def cancel(run_id: str | None) -> None:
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

        complete_btn.click(complete_run, inputs=selected_run).then(
            force_render, inputs=selected_run, outputs=view_outputs
        )
        cancel_btn.click(cancel, inputs=selected_run).then(
            force_render, inputs=selected_run, outputs=view_outputs
        )
        delete_btn.click(confirm_delete, outputs=[delete_btn, confirm_delete_btn])
        confirm_delete_btn.click(delete, inputs=selected_run).then(
            lambda: None, outputs=selected_run
        ).then(force_render, inputs=selected_run, outputs=view_outputs)

    return app


def _step_row_label(step: PipelineStep) -> str:
    return f"{step.label} (all chapters)" if step.is_chapters else step.label


def _default_model_info(step: PipelineStep, all_steps_model: str) -> str:
    if step.config.model:
        return f"(default) = {step.config.model} (from config)"
    return f"(default) = {all_steps_model or 'the all-steps model'}"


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
    return list(slots.items())


def _fingerprint(runs: list[RunRecord], selected: RunRecord | None) -> str:
    parts = [f"{r.id}:{r.status}:{r.steps_done}:{r.title}" for r in runs]
    if selected is not None:
        parts.append(f"selected={selected.id}:{selected.updated_at.isoformat()}")
    return "|".join(parts)


def _step_model_overrides(
    pipeline: list[PipelineStep], run: RunRecord, steps: list[StepRecord]
) -> list[str]:
    """Per-step model dropdown values that reproduce the models a run actually used."""
    values: list[str] = []
    for pipeline_step in pipeline:
        used = [r.step.model_id for r in steps if r.step.name == pipeline_step.name]
        default = pipeline_step.config.model or run.default_model
        # steps the run didn't have (pipeline changed since) fall back to the default
        values.append(used[0] if used and used[0] != default else DEFAULT_CHOICE)
    return values


def _complete_label(steps: list[StepRecord], start: int, added: list[PlannedStep]) -> str:
    """'Complete', naming any steps it adds, e.g. 'Complete (+ Finalise)'."""
    replaced = {r.step.name for r in steps if r.step.index >= start}
    labels = dict.fromkeys(
        ("redo " if step.name in replaced else "+ ")
        + ("Chapters" if step.kind == "chapter" else step.label)
        for step in added
    )
    return f"Complete ({', '.join(labels)})" if labels else "Complete"


def _has_sequel_background(run: RunRecord) -> bool:
    return bool(run.synopsis or run.author_notes)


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


def _run_row(run: RunRecord) -> list[str]:
    prompt = run.story_prompt.replace("\n", " ")
    return [
        REUSE_LABEL,
        SEQUEL_LABEL if _has_sequel_background(run) else "",
        f"{run.created_at.astimezone():%Y-%m-%d %H:%M}",
        f"{_STATUS_ICONS.get(run.status, '')} {run.status}",
        f"{run.steps_done}/{run.steps_total}",
        run.title or "—",
        run.genre_name,
        run.default_model,
        prompt if len(prompt) <= 80 else prompt[:79] + "…",
    ]


def _step_row(record: StepRecord) -> list[str | int]:
    seconds = ""
    if record.started_at and record.finished_at:
        seconds = f"{(record.finished_at - record.started_at).total_seconds():.0f}"
    return [
        record.step.index,
        record.step.label,
        record.step.model_id,
        record.status,
        record.attempts,
        "" if record.input_tokens is None else str(record.input_tokens),
        "" if record.output_tokens is None else str(record.output_tokens),
        seconds,
        "\n".join(record.notes),
    ]


def _run_header(run: RunRecord, steps: list[StepRecord]) -> str:
    lines = [
        f"## {story_title(run)}",
        *([f"> {run.teaser}"] if run.teaser else []),
        f"{_STATUS_ICONS.get(run.status, '')} **{run.status}** · "
        f"{run.steps_done}/{run.steps_total} steps · {run.genre_name} · "
        f"{', '.join(models_used(steps))}",
    ]
    if run.status in ACTIVE_STATUSES:
        pending = next((r for r in steps if r.status == "pending"), None)
        if pending is not None:
            verb = "Working on" if run.status == "running" else "Queued, next"
            current = f"{verb}: *{pending.step.label}* ({pending.step.model_id})"
            if pending.started_at and run.status == "running":
                current += (
                    f" · attempt {pending.attempts + 1} · "
                    f"started {pending.started_at.astimezone():%H:%M:%S}"
                )
            lines.append(current)
            if pending.notes:
                lines.append(f"⚠️ Last retry: {pending.notes[-1]}")
    if run.error:
        lines.append(f"**Error:** `{run.error}`")
    s = run.settings
    lines.append(
        f"<small>{s.n_chapters} chapters × ~{s.words_per_chapter} words · "
        f"temperature {s.temperature} · min_p {s.min_p} · max_tokens {s.max_tokens} · "
        f"created {run.created_at.astimezone():%Y-%m-%d %H:%M} · id `{run.id[:8]}`</small>"
    )
    return "\n\n".join(lines)
