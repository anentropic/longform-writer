"""Smoke tests for the Gradio UI."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import gradio as gr
import gradio.themes as gr_themes
import pytest

from longform_writer.config import load_workspace
from longform_writer.domain import NewRun
from longform_writer.jobs import JobManager
from longform_writer.pipeline import plan_steps
from longform_writer.ui import _guidance_slots, build_app, resolve_theme

from .conftest import MINIMAL_PROMPTS, FakeLLM, create_run, write_workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from longform_writer.config import Workspace
    from longform_writer.db import Repository


@pytest.fixture
def jobs(repo: Repository) -> Generator[JobManager]:
    manager = JobManager(repo, FakeLLM(), max_concurrent=1)
    yield manager
    manager.shutdown()


def handler(app: gr.Blocks, name: str) -> Callable[..., Any]:
    block_fn = next(f for f in app.fns.values() if f.name == name)
    fn = cast("Callable[..., Any] | None", block_fn.fn)
    assert fn is not None
    return fn


def test_build_app_has_a_model_row_per_pipeline_step(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = build_app(workspace, repo, jobs)
    labels = {getattr(block, "label", None) for block in app.blocks.values()}
    assert {"Brainstorm", "Plan", "Chapters (all chapters)"} <= labels


def test_render_completed_run_shows_story_and_downloads(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    jobs.submit("run1")
    jobs.wait("run1", timeout=10)
    render = handler(build_app(workspace, repo, jobs), "force_render")

    (fingerprint, table, ids, _detail, header, *_buttons, story_dl, planning_dl, bundle_dl,
     story, planning, steps) = render("run1")  # fmt: skip

    assert fingerprint and ids == ["run1"]
    assert table["data"][0][:3] == ["↩ Reuse", table["data"][0][1], "✅ completed"]
    assert "**completed** · 5/5 steps" in header
    assert story.count("## Chapter") == 3
    assert "## Plan" in planning
    assert len(steps["data"]) == 5
    for button in (story_dl, planning_dl, bundle_dl):
        assert button.visible
        assert Path(button.value["path"]).exists()  # gradio stores it as FileData


def test_render_skips_when_nothing_changed(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    app = build_app(workspace, repo, jobs)
    first = handler(app, "force_render")("run1")
    second = handler(app, "render")("run1", first[0])
    assert all(update == gr.update() for update in second)


def test_delete_removes_exports_and_forced_render_clears_library(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    app = build_app(workspace, repo, jobs)
    handler(app, "force_render")("run1")
    exports_dir = workspace.config.exports_dir / "run1"
    assert exports_dir.is_dir()

    handler(app, "delete")("run1")
    assert repo.get_run("run1") is None
    assert not exports_dir.exists()

    # the empty library's fingerprint is "", which must not suppress a forced render
    fingerprint, table, ids, detail, *_ = handler(app, "force_render")(None)
    assert (fingerprint, table["data"], ids, detail.visible) == ("", [], [], False)


def test_render_shows_retry_reasons(repo: Repository, workspace: Workspace, jobs: JobManager):
    create_run(repo, workspace)
    repo.set_status("run1", "running")
    repo.start_step("run1", 1)
    repo.record_failed_attempt("run1", 1, note="attempt 1: no text: max_tokens used up")
    render = handler(build_app(workspace, repo, jobs), "force_render")

    header, steps = render("run1")[4], render("run1")[-1]
    assert "Working on: *Brainstorm* (run/model) · attempt 2 · started" in header
    assert "⚠️ Last retry: attempt 1: no text: max_tokens used up" in header
    assert steps["data"][0][-1] == "attempt 1: no text: max_tokens used up"


def textbox(app: gr.Blocks, label: str) -> gr.Textbox:
    return next(b for b in app.blocks.values() if isinstance(b, gr.Textbox) and b.label == label)


NOIR_EXAMPLE = "A detective who is also the victim."
# guidance boxes in pipeline order: brainstorm, plan, chapter_first, chapter, chapter_last
NOIR_GUIDANCE = ["Rain and regret.", "", "", "", "End badly."]
NO_GUIDANCE = [""] * 5


def test_new_story_form_prefilled_from_first_genre(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = build_app(workspace, repo, jobs)
    assert textbox(app, "Story prompt").value == NOIR_EXAMPLE
    assert textbox(app, "Brainstorm").value == "Rain and regret."
    assert textbox(app, "Plan").value == ""
    assert textbox(app, "Chapters: last chapter (chapter_last)").value == "End badly."


def test_changing_genre_swaps_untouched_values_only(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    change_genre = handler(build_app(workspace, repo, jobs), "change_genre")

    # untouched example and guidance: swapped for the new genre's (all empty for Plain)
    assert change_genre("Plain", NOIR_EXAMPLE, *NOIR_GUIDANCE) == ["", *NO_GUIDANCE]
    # empty fields are filled
    assert change_genre("Noir", "", *NO_GUIDANCE) == [NOIR_EXAMPLE, *NOIR_GUIDANCE]
    # anything the user wrote is left alone
    edited = ["My brainstorm notes.", "", "", "", "End badly."]
    prompt, brainstorm, *_rest, last = change_genre("Plain", "My own idea.", *edited)
    assert (prompt, brainstorm) == (gr.update(), gr.update())
    assert last == ""  # untouched yaml guidance still swaps


def test_generate_uses_edited_guidance(repo: Repository, workspace: Workspace, jobs: JobManager):
    start_run = handler(build_app(workspace, repo, jobs), "start_run")
    gen = workspace.config.generation
    _tabs, run_id, _ = start_run(
        "run/model",
        "Noir",
        NOIR_EXAMPLE,
        3,
        gen.words_per_chapter,
        gen.temperature,
        gen.min_p,
        gen.max_tokens,
        *["(default)"] * 3,  # per-step models: brainstorm, plan, chapters
        "Fog, not rain.",  # edited brainstorm guidance
        "  ",  # blank: no plan guidance
        "",
        "",
        "End badly.",
    )
    jobs.wait(run_id, timeout=10)

    run = repo.get_run(run_id)
    assert run is not None
    assert run.genre_guidance == {"brainstorm": "Fog, not rain.", "chapter_last": "End badly."}
    brainstorm = repo.get_steps(run_id)[0].step.prompt
    assert "Genre guidance (Noir):\nFog, not rain." in brainstorm
    assert "Rain and regret." not in brainstorm


def select(row: int, col: int) -> gr.SelectData:
    return gr.SelectData(target=None, data={"index": [row, col], "value": "", "selected": True})


def test_reuse_cell_copies_run_parameters_to_new_story_form(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    settings = workspace.config.generation.model_copy(update={"n_chapters": 4, "temperature": 1.1})
    steps = plan_steps(
        workspace,
        genre_name="Noir",
        story_prompt="My own premise.",
        default_model="run/model",
        settings=settings,
        model_overrides={"brainstorm": "ui/override", "chapters": "ui/chapters"},
    )
    repo.create_run(
        NewRun(
            id="run1",
            default_model="run/model",
            genre_name="Noir",
            genre_guidance=workspace.genres["Noir"].steps,
            story_prompt="My own premise.",
            settings=settings,
        ),
        steps,
    )
    select_in_table = handler(build_app(workspace, repo, jobs), "select_in_table")

    selected, tabs, model, genre, prompt, n_chapters, _words, temp, *rest = select_in_table(
        ["run1"], select(0, 0)
    )
    _min_p, _max_tokens, *per_step = rest
    step_models, guidance = per_step[:3], per_step[3:]
    assert selected == gr.update()  # reusing doesn't change the Library selection
    assert tabs.selected == "new"
    assert (model, genre, prompt, n_chapters, temp) == (
        "run/model",
        "Noir",
        "My own premise.",
        4,
        1.1,
    )
    # brainstorm, plan, chapters: plan used its config default, so it shows "(default)"
    assert step_models == ["ui/override", "(default)", "ui/chapters"]
    # guidance comes from what the run used (here, Noir's from genres.yaml)
    assert guidance == NOIR_GUIDANCE


def test_clicking_other_cells_selects_the_run(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    select_in_table = handler(build_app(workspace, repo, jobs), "select_in_table")
    selected, tabs, *form = select_in_table(["run1"], select(0, 2))
    assert selected == "run1"
    assert tabs == gr.update()
    assert all(value == gr.update() for value in form)


def test_library_shows_title_and_teaser(
    repo: Repository, title_workspace: Workspace, jobs: JobManager
):
    create_run(repo, title_workspace)
    repo.set_title("run1", title="The Last Witness", teaser="She solved every case but her own.")
    render = handler(build_app(title_workspace, repo, jobs), "force_render")
    _fingerprint, table, _ids, _detail, header, *_ = render("run1")

    assert table["headers"][4] == "Title"
    assert table["data"][0][4] == "The Last Witness"
    assert header.startswith("## The Last Witness\n\n> She solved every case but her own.\n")


class TestResolveTheme:
    @pytest.mark.parametrize("name", [None, "", "  "])
    def test_unset_means_gradio_default(self, name: str | None):
        assert resolve_theme(name) is None

    @pytest.mark.parametrize(("name", "cls"), [("soft", gr_themes.Soft), ("Neon", gr_themes.Neon)])
    def test_builtin_names_any_case(self, name: str, cls: type[gr_themes.Base]):
        assert type(resolve_theme(name)) is cls

    def test_hub_theme_passed_through(self):
        assert resolve_theme("gstaff/xkcd") == "gstaff/xkcd"

    def test_unknown_name_rejected(self):
        with pytest.raises(ValueError, match="Unknown theme 'sofft'"):
            resolve_theme("sofft")


def test_escaped_slot_gets_no_guidance_box(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "plan": "Make the plan. Literal: {{genre_guidance}}"}
    workspace = load_workspace(write_workspace(tmp_path, prompts=prompts))
    assert "plan" not in dict(_guidance_slots(workspace))
    assert "brainstorm" in dict(_guidance_slots(workspace))
