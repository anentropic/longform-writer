"""Tests for SQLite persistence."""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from .conftest import create_run, make_steps

if TYPE_CHECKING:
    from longform_writer.config import Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import RunStatus


def test_create_run_round_trips_run_and_steps(repo: Repository, workspace: Workspace):
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    assert (run.status, run.genre_name, run.default_model) == ("pending", "Noir", "run/model")
    assert run.genre_guidance == workspace.genres["Noir"]
    assert run.settings == workspace.config.generation
    assert (run.steps_done, run.steps_total) == (0, 5)

    records = repo.get_steps("run1")
    assert [r.step for r in records] == make_steps(workspace)
    assert all(r.status == "pending" and r.output is None for r in records)


def test_complete_step_updates_progress(repo: Repository, workspace: Workspace):
    create_run(repo, workspace)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    repo.complete_step(
        "run1",
        1,
        output="Brainstormed.",
        attempts=2,
        input_tokens=10,
        output_tokens=20,
        started_at=start,
        finished_at=start + timedelta(seconds=5),
    )
    first = repo.get_steps("run1")[0]
    assert (first.status, first.output, first.attempts) == ("done", "Brainstormed.", 2)
    assert (first.input_tokens, first.output_tokens) == (10, 20)
    assert first.finished_at == start + timedelta(seconds=5)
    run = repo.get_run("run1")
    assert run is not None and run.steps_done == 1


def test_status_timestamps(repo: Repository, workspace: Workspace):
    create_run(repo, workspace)
    repo.set_status("run1", "running")
    running = repo.get_run("run1")
    assert running is not None
    assert running.started_at is not None and running.finished_at is None

    repo.set_status("run1", "failed", error="boom")
    failed = repo.get_run("run1")
    assert failed is not None
    assert (failed.error, failed.started_at) == ("boom", running.started_at)
    assert failed.finished_at is not None

    repo.set_status("run1", "running")  # resumed: keeps first start, clears error and finish
    resumed = repo.get_run("run1")
    assert resumed is not None
    assert (resumed.error, resumed.finished_at) == (None, None)
    assert resumed.started_at == running.started_at


def test_list_runs_newest_first(repo: Repository, workspace: Workspace):
    create_run(repo, workspace, "older")
    create_run(repo, workspace, "newer")
    assert [r.id for r in repo.list_runs()] == ["newer", "older"]


def test_stale_active_runs_marked_interrupted(repo: Repository, workspace: Workspace):
    statuses: list[tuple[str, RunStatus]] = [("a", "running"), ("b", "pending"), ("c", "completed")]
    for run_id, status in statuses:
        create_run(repo, workspace, run_id)
        repo.set_status(run_id, status)
    assert repo.mark_stale_running_as_interrupted() == 2
    assert {r.id: r.status for r in repo.list_runs()} == {
        "a": "interrupted",
        "b": "interrupted",
        "c": "completed",
    }


def test_delete_cascades_to_steps(repo: Repository, workspace: Workspace):
    create_run(repo, workspace)
    repo.delete_run("run1")
    assert repo.get_run("run1") is None
    assert repo.get_steps("run1") == []
