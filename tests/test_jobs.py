"""Tests for background job execution."""

import asyncio
import threading
import time
from typing import TYPE_CHECKING

from pydantic_ai import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from longform_writer.jobs import JobManager

from .conftest import FakeLLM, create_run, last_prompt

if TYPE_CHECKING:
    from collections.abc import Callable

    from longform_writer.config import Workspace
    from longform_writer.db import Repository


class BlockingLLM:
    """Model factory whose chapter calls block until released."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.blocked = threading.Event()

    def __call__(self, model_id: str) -> FunctionModel:
        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt = last_prompt(messages)
            if prompt.startswith("Write chapter 1"):
                self.blocked.set()
                while not self.release.is_set():
                    await asyncio.sleep(0.01)
            return ModelResponse(parts=[TextPart(prompt)])

        return FunctionModel(respond)


def wait_for(condition: Callable[[], bool], timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def status(repo: Repository, run_id: str) -> str:
    run = repo.get_run(run_id)
    assert run is not None
    return run.status


def test_submit_runs_to_completion(repo: Repository, workspace: Workspace) -> None:
    jobs = JobManager(repo, FakeLLM(), max_concurrent=2)
    try:
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        assert status(repo, "run1") == "completed"
        assert not jobs.is_active("run1")
    finally:
        jobs.shutdown()


def test_cancel_running_job(repo: Repository, workspace: Workspace) -> None:
    llm = BlockingLLM()
    jobs = JobManager(repo, llm, max_concurrent=1)
    try:
        create_run(repo, workspace)
        jobs.submit("run1")
        assert llm.blocked.wait(5)
        assert jobs.cancel("run1")
        jobs.wait("run1", timeout=5)
        assert status(repo, "run1") == "cancelled"
        run = repo.get_run("run1")
        assert run is not None and run.steps_done == 2
    finally:
        llm.release.set()
        jobs.shutdown()


def test_cancel_queued_job(repo: Repository, workspace: Workspace) -> None:
    llm = BlockingLLM()
    jobs = JobManager(repo, llm, max_concurrent=1)
    try:
        create_run(repo, workspace, "first")
        create_run(repo, workspace, "queued")
        jobs.submit("first")
        assert llm.blocked.wait(5)
        jobs.submit("queued")
        assert status(repo, "queued") == "pending"
        assert jobs.cancel("queued")
        jobs.wait("queued", timeout=5)
        wait_for(lambda: status(repo, "queued") == "cancelled")
        run = repo.get_run("queued")
        assert run is not None and run.steps_done == 0
    finally:
        llm.release.set()
        jobs.shutdown()


def test_resume_after_cancel_completes(repo: Repository, workspace: Workspace) -> None:
    llm = BlockingLLM()
    jobs = JobManager(repo, llm, max_concurrent=1)
    try:
        create_run(repo, workspace)
        jobs.submit("run1")
        assert llm.blocked.wait(5)
        jobs.cancel("run1")
        jobs.wait("run1", timeout=5)
        llm.release.set()
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        assert status(repo, "run1") == "completed"
    finally:
        llm.release.set()
        jobs.shutdown()


def test_shutdown_leaves_runs_interrupted(repo: Repository, workspace: Workspace) -> None:
    llm = BlockingLLM()
    jobs = JobManager(repo, llm, max_concurrent=1)
    create_run(repo, workspace)
    jobs.submit("run1")
    assert llm.blocked.wait(5)
    jobs.shutdown()
    assert status(repo, "run1") == "interrupted"


def test_shutdown_leaves_queued_runs_interrupted(repo: Repository, workspace: Workspace) -> None:
    llm = BlockingLLM()
    jobs = JobManager(repo, llm, max_concurrent=1)
    create_run(repo, workspace, "first")
    create_run(repo, workspace, "queued")
    jobs.submit("first")
    assert llm.blocked.wait(5)
    jobs.submit("queued")
    jobs.shutdown()
    assert status(repo, "first") == "interrupted"
    assert status(repo, "queued") == "interrupted"


def test_revision_work_leaves_the_run_status_alone(repo: Repository, workspace: Workspace) -> None:
    jobs = JobManager(repo, FakeLLM(), max_concurrent=1)
    try:
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        started = threading.Event()
        seen: list[object] = []

        async def work(factory: object) -> None:
            seen.append(factory)
            started.set()
            await asyncio.Event().wait()

        cancelled: list[str] = []
        assert jobs.submit_revision("run1", work, on_cancel=lambda: cancelled.append("run1"))
        started.wait(timeout=5)
        assert jobs.is_active("run1")
        assert not jobs.submit_revision("run1", work, on_cancel=lambda: None)  # one per run
        assert status(repo, "run1") == "completed"
        assert isinstance(seen[0], FakeLLM)

        assert jobs.cancel("run1")
        wait_for(lambda: not jobs.is_active("run1"))
        assert status(repo, "run1") == "completed"
        assert cancelled == ["run1"]
    finally:
        jobs.shutdown()


def test_revision_cancelled_while_queued_cleans_up(repo: Repository, workspace: Workspace) -> None:
    jobs = JobManager(repo, FakeLLM(), max_concurrent=1)
    try:
        for run_id in ("busy", "queued"):
            create_run(repo, workspace, run_id)
            jobs.submit(run_id)
            jobs.wait(run_id, timeout=10)
        started = threading.Event()

        async def hold(_factory: object) -> None:
            started.set()
            await asyncio.Event().wait()

        async def never(_factory: object) -> None:
            raise AssertionError("cancelled before it could start")

        cancelled: list[str] = []
        jobs.submit_revision("busy", hold, on_cancel=lambda: cancelled.append("busy"))
        assert started.wait(timeout=5)
        # waits for the only slot, which "busy" holds
        jobs.submit_revision("queued", never, on_cancel=lambda: cancelled.append("queued"))
        assert jobs.cancel("queued")
        wait_for(lambda: not jobs.is_active("queued"))
        assert cancelled == ["queued"]
        assert status(repo, "queued") == "completed"
    finally:
        jobs.shutdown()


def test_revision_work_then_starts_another_job(repo: Repository, workspace: Workspace) -> None:
    jobs = JobManager(repo, FakeLLM(), max_concurrent=1)
    try:
        create_run(repo, workspace)
        repo.set_status("run1", "completed")
        followed: list[bool] = []

        async def work(_factory: object) -> None:
            await asyncio.sleep(0)

        def then() -> None:
            followed.append(jobs.is_active("run1"))  # the work's job is gone
            jobs.submit("run1")  # e.g. carrying the run on

        assert jobs.submit_revision("run1", work, on_cancel=lambda: None, then=then)
        wait_for(lambda: bool(followed) and not jobs.is_active("run1"))
        assert followed == [False]
        assert status(repo, "run1") == "completed"  # the run's own job ran to the end
    finally:
        jobs.shutdown()


def test_revision_work_that_fails_or_is_cancelled_is_not_followed(
    repo: Repository, workspace: Workspace
) -> None:
    jobs = JobManager(repo, FakeLLM(), max_concurrent=1)
    try:
        create_run(repo, workspace)
        followed: list[str] = []

        async def fail(_factory: object) -> None:
            raise RuntimeError("boom")

        async def block(_factory: object) -> None:
            await asyncio.sleep(10)

        jobs.submit_revision(
            "run1", fail, on_cancel=lambda: None, then=lambda: followed.append("x")
        )
        wait_for(lambda: not jobs.is_active("run1"))
        jobs.submit_revision(
            "run1", block, on_cancel=lambda: None, then=lambda: followed.append("y")
        )
        jobs.cancel("run1")
        wait_for(lambda: not jobs.is_active("run1"))
        time.sleep(0.05)
        assert followed == []
    finally:
        jobs.shutdown()
