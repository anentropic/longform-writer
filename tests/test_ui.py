"""Smoke tests for the Gradio UI."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import gradio as gr
import pytest

from longform_writer.jobs import JobManager
from longform_writer.ui import build_app

from .conftest import FakeLLM, create_run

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
    assert table["data"][0][1] == "✅ completed"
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
