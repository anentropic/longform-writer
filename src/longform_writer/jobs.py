"""Background execution of runs on a dedicated asyncio loop, independent of UI requests."""

import asyncio
import concurrent.futures
import contextlib
import logging
import threading
from typing import TYPE_CHECKING

from longform_writer.pipeline import generate_run

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from longform_writer.db import Repository
    from longform_writer.domain import RunStatus
    from longform_writer.llm import ModelFactory

logger = logging.getLogger(__name__)


class JobManager:
    def __init__(
        self, repo: Repository, model_factory: ModelFactory, *, max_concurrent: int
    ) -> None:
        self._repo = repo
        self._model_factory = model_factory
        self._loop = asyncio.new_event_loop()
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._futures: dict[str, concurrent.futures.Future[None]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        # runs whose job is revision work, which mustn't change the run's status
        self._revisions: set[str] = set()
        self._lock = threading.Lock()
        self._shutting_down = False
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="longform-jobs", daemon=True
        )
        self._thread.start()

    def submit(self, run_id: str) -> None:
        """Start (or resume) a run; completed steps are skipped."""
        self._start(
            run_id,
            lambda: generate_run(run_id, self._repo, self._model_factory),
            set_status=True,
        )

    def submit_revision(self, run_id: str, work: Callable[[ModelFactory], Awaitable[None]]) -> bool:
        """
        Run revision work on a finished run (given the model factory), leaving its status alone.

        Returns False if the run already has a job, in which case nothing is started.
        """
        return self._start(run_id, lambda: work(self._model_factory), set_status=False)

    def _start(self, run_id: str, work: Callable[[], Awaitable[None]], *, set_status: bool) -> bool:
        with self._lock:
            if self._is_active(run_id):
                return False
            if set_status:
                self._repo.set_status(run_id, "pending")
            else:
                self._revisions.add(run_id)
            future = asyncio.run_coroutine_threadsafe(
                self._execute(run_id, work, set_status=set_status), self._loop
            )
            self._futures[run_id] = future
        future.add_done_callback(lambda _: self._forget(run_id, future))
        return True

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(run_id)
            future = self._futures.get(run_id)
        if task is not None:
            # cancel the task itself so its cleanup runs before the job counts as done
            self._loop.call_soon_threadsafe(task.cancel)
            return True
        if future is not None and future.cancel():
            # never started, so the pipeline never got the chance to record this (a revision
            # round left working is failed at the next startup)
            if run_id not in self._revisions:
                self._repo.set_status(run_id, self._stopped_status())
            return True
        return False

    def is_active(self, run_id: str) -> bool:
        with self._lock:
            return self._is_active(run_id)

    def wait(self, run_id: str, timeout: float | None = None) -> None:
        """Block until the run's job finishes (for tests and scripts)."""
        with self._lock:
            future = self._futures.get(run_id)
        if future is not None:
            with contextlib.suppress(concurrent.futures.CancelledError):
                future.result(timeout)

    def shutdown(self) -> None:
        """Stop all runs, leaving them `interrupted` (resumable) rather than `cancelled`."""
        with self._lock:
            self._shutting_down = True
            run_ids = list(self._futures)
        for run_id in run_ids:
            self.cancel(run_id)
        for run_id in run_ids:
            self.wait(run_id, timeout=5)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def _stopped_status(self) -> RunStatus:
        """Status for a run stopped before finishing: shutdown leaves it resumable."""
        return "interrupted" if self._shutting_down else "cancelled"

    def _is_active(self, run_id: str) -> bool:
        future = self._futures.get(run_id)
        return future is not None and not future.done()

    def _forget(self, run_id: str, future: concurrent.futures.Future[None]) -> None:
        with self._lock:
            if self._futures.get(run_id) is future:
                del self._futures[run_id]
                self._revisions.discard(run_id)

    async def _execute(
        self, run_id: str, work: Callable[[], Awaitable[None]], *, set_status: bool
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        with self._lock:
            self._tasks[run_id] = task
        try:
            async with self._semaphore:
                await work()
        except asyncio.CancelledError:
            # also covers cancellation while still queued on the semaphore
            if set_status:
                self._repo.set_status(run_id, self._stopped_status())
            raise
        except Exception:
            logger.exception("Job for run %s crashed", run_id)
            raise
        finally:
            with self._lock:
                self._tasks.pop(run_id, None)
