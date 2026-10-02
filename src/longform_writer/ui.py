"""Gradio web UI: start new runs and browse, monitor and download past ones."""

import threading
import uuid
from typing import TYPE_CHECKING, Any, cast

import gradio as gr
from pydantic import ValidationError

from longform_writer.config import GenerationSettings
from longform_writer.domain import ACTIVE_STATUSES, RESUMABLE_STATUSES, NewRun
from longform_writer.export import (
    delete_exports,
    models_used,
    planning_markdown,
    story_markdown,
    story_title,
    write_exports,
)
from longform_writer.pipeline import plan_steps

if TYPE_CHECKING:
    from collections.abc import Sequence

    from longform_writer.config import PipelineStep, Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import RunRecord, StepRecord
    from longform_writer.jobs import JobManager

DEFAULT_CHOICE = "(default)"
REFRESH_SECONDS = 3

RUN_HEADERS = ["Created", "Status", "Progress", "Genre", "Model(s)", "Prompt"]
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
                    story_prompt = gr.Textbox(
                        lines=6,
                        label="Story prompt",
                        placeholder="A month ago the megastructures arrived. First, the "
                        "fish started dying. Then they spoke.",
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
                    genre_preview = gr.Markdown(
                        _genre_markdown(genre_names[0], workspace.genres[genre_names[0]])
                    )

            with gr.Tab("Library", id="library"):
                refresh = gr.Button("Refresh", size="sm")
                runs_table = gr.Dataframe(
                    headers=RUN_HEADERS, interactive=False, wrap=True, max_height=320
                )
                with gr.Column(visible=False) as detail:
                    run_header = gr.Markdown()
                    with gr.Row():
                        resume_btn = gr.Button("Resume", variant="primary", visible=False)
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
                            story_view = gr.Markdown()
                        with gr.Tab("Planning"):
                            planning_view = gr.Markdown()
                        with gr.Tab("Steps"):
                            steps_table = gr.Dataframe(
                                headers=STEP_HEADERS, interactive=False, wrap=True
                            )
        timer = gr.Timer(REFRESH_SECONDS)

        # --- New story ---

        def preview_genre(name: str) -> str:
            return _genre_markdown(name, workspace.genres.get(name, {}))

        genre.change(preview_genre, inputs=genre, outputs=genre_preview)

        def update_default_infos(all_steps_model: str) -> list[Any]:
            return [gr.update(info=_default_model_info(step, all_steps_model)) for step in pipeline]

        model.change(update_default_infos, inputs=model, outputs=step_models)
        reset_models.click(
            lambda: [DEFAULT_CHOICE] * len(step_models), inputs=None, outputs=step_models
        )

        def start_run(
            model_id: str | None,
            genre_name: str | None,
            prompt: str | None,
            chapters: float,
            words: float | None,
            temp: float,
            minp: float,
            tokens: float | None,
            *step_model_values: str | None,
        ) -> tuple[Any, str | None, str]:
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
            steps = plan_steps(
                workspace,
                genre_name=genre_name,
                story_prompt=prompt,
                default_model=model_id.strip(),
                settings=settings,
                model_overrides=overrides,
            )
            run = repo.create_run(
                NewRun(
                    id=uuid.uuid4().hex,
                    default_model=model_id.strip(),
                    genre_name=genre_name,
                    genre_guidance=workspace.genres[genre_name],
                    story_prompt=prompt.strip(),
                    settings=settings,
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
            return [
                current,
                table,
                ids,
                gr.Column(visible=True),
                _run_header(run, steps),
                gr.Button(visible=run.status in RESUMABLE_STATUSES),
                gr.Button(visible=active),
                gr.Button(visible=not active),
                gr.Button(visible=False),
                gr.DownloadButton(value=str(exports.story), visible=has_story),
                gr.DownloadButton(value=str(exports.planning), visible=True),
                gr.DownloadButton(value=str(exports.bundle), visible=True),
                story_markdown(run, steps) if has_story else "*No chapters written yet.*",
                planning_markdown(run, steps),
                {"headers": STEP_HEADERS, "data": [_step_row(r) for r in steps]},
            ]

        view_outputs: list[Any] = [
            fingerprint,
            runs_table,
            table_run_ids,
            detail,
            run_header,
            resume_btn,
            cancel_btn,
            delete_btn,
            confirm_delete_btn,
            story_dl,
            planning_dl,
            bundle_dl,
            story_view,
            planning_view,
            steps_table,
        ]

        def force_render(run_id: str | None) -> list[Any]:
            return render(run_id, previous=None)

        generate.click(
            start_run,
            inputs=[
                model,
                genre,
                story_prompt,
                n_chapters,
                words_per_chapter,
                temperature,
                min_p,
                max_tokens,
                *step_models,
            ],
            outputs=[tabs, selected_run, fingerprint],
        ).success(force_render, inputs=selected_run, outputs=view_outputs)

        def select_run(run_ids: list[str], evt: gr.SelectData) -> str | None:
            # Dataframe selections report [row, col]
            index = cast("int | Sequence[int]", evt.index)
            row = index if isinstance(index, int) else index[0]
            return run_ids[row] if 0 <= row < len(run_ids) else None

        runs_table.select(select_run, inputs=table_run_ids, outputs=selected_run).then(
            force_render, inputs=selected_run, outputs=view_outputs
        )
        refresh.click(force_render, inputs=selected_run, outputs=view_outputs)
        timer.tick(render, inputs=[selected_run, fingerprint], outputs=view_outputs)
        app.load(force_render, inputs=selected_run, outputs=view_outputs)

        def resume(run_id: str | None) -> None:
            if run_id:
                jobs.submit(run_id)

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

        resume_btn.click(resume, inputs=selected_run).then(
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


def _genre_markdown(name: str, guidance: dict[str, str]) -> str:
    if not guidance:
        return f"### {name}\n\n*No guidance defined for this genre.*"
    sections = "\n\n".join(f"**{prompt}**\n\n{text.strip()}" for prompt, text in guidance.items())
    return f"### {name}\n\n{sections}"


def _fingerprint(runs: list[RunRecord], selected: RunRecord | None) -> str:
    parts = [f"{r.id}:{r.status}:{r.steps_done}" for r in runs]
    if selected is not None:
        parts.append(f"selected={selected.id}:{selected.updated_at.isoformat()}")
    return "|".join(parts)


def _run_row(run: RunRecord) -> list[str]:
    prompt = run.story_prompt.replace("\n", " ")
    return [
        f"{run.created_at.astimezone():%Y-%m-%d %H:%M}",
        f"{_STATUS_ICONS.get(run.status, '')} {run.status}",
        f"{run.steps_done}/{run.steps_total}",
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
