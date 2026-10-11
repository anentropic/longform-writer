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
        # runs whose job is revision work (which mustn't change the run's status), with the
        # cleanup to run if it's cancelled
        self._revisions: dict[str, Callable[[], None]] = {}
        # set once a job's done callback (its follow-up, if any) has run
        self._settled: dict[concurrent.futures.Future[None], threading.Event] = {}
        self._lock = threading.Lock()
        self._shutting_down = False
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="longform-jobs", daemon=True
        )
        self._thread.start()

    def submit(self, run_id: str) -> None:
        """Start (or resume) a run; completed steps are skipped."""
        self._start(run_id, lambda: generate_run(run_id, self._repo, self._model_factory))

    def submit_revision(
        self,
        run_id: str,
        work: Callable[[ModelFactory], Awaitable[None]],
        *,
        on_cancel: Callable[[], None],
        then: Callable[[], None] | None = None,
    ) -> bool:
        """
        Run revision work on a finished run (given the model factory), leaving its status alone.

        `on_cancel` runs if the job is cancelled, even before the work starts (the work may
        also have cleaned up after itself by then, so it should be idempotent). `then` runs
        once the work is done (not if it's cancelled or crashes), with the job gone, so it may
        start another (e.g. `submit`, to carry the run on). Returns False if the run already
        has a job, in which case nothing is started.
        """
        return self._start(
            run_id, lambda: work(self._model_factory), on_cancel=on_cancel, then=then
        )

    def _start(
        self,
        run_id: str,
        work: Callable[[], Awaitable[None]],
        *,
        on_cancel: Callable[[], None] | None = None,
        then: Callable[[], None] | None = None,
    ) -> bool:
        """Start a job: a run's (which tracks it in the run's status), or revision work."""
        with self._lock:
            if self._is_active(run_id):
                return False
            if on_cancel is None:
                self._repo.set_status(run_id, "pending")
                # e.g. started by a revision's follow-up, before that job is forgotten
                self._revisions.pop(run_id, None)
            else:
                self._revisions[run_id] = on_cancel
            future = asyncio.run_coroutine_threadsafe(
                self._execute(run_id, work, on_cancel), self._loop
            )
            self._futures[run_id] = future
            self._settled[future] = threading.Event()
        future.add_done_callback(lambda _: self._finish(run_id, future, then))
        return True

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(run_id)
            future = self._futures.get(run_id)
            # read before cancelling: cancelling the future forgets the job synchronously
            on_cancel = self._revisions.get(run_id)
        if task is not None:
            # cancel the task itself so its cleanup runs before the job counts as done
            self._loop.call_soon_threadsafe(task.cancel)
            return True
        if future is not None and future.cancel():
            # never started, so the job never got the chance to record this
            if on_cancel is not None:
                on_cancel()
            else:
                self._repo.set_status(run_id, self._stopped_status())
            return True
        return False

    def is_active(self, run_id: str) -> bool:
        with self._lock:
            return self._is_active(run_id)

    def wait(self, run_id: str, timeout: float | None = None) -> None:
        """
        Block until the run's job finishes, and any its follow-up starts (tests and scripts).

        `timeout` is for each job.
        """
        while True:
            with self._lock:
                future = self._futures.get(run_id)
                settled = self._settled.get(future) if future is not None else None
            if future is None or settled is None:
                return
            with contextlib.suppress(concurrent.futures.CancelledError):
                future.result(timeout)
            settled.wait(timeout)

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

    def _finish(
        self,
        run_id: str,
        future: concurrent.futures.Future[None],
        then: Callable[[], None] | None,
    ) -> None:
        """
        Once a job's done: its follow-up, if it finished, then forget it.

        The follow-up runs first, so a job it starts is the run's before this one is
        forgotten (`wait` follows it); this one, being done, no longer counts as active.
        """
        try:
            with self._lock:
                follow = not self._shutting_down
            if follow and then is not None and not future.cancelled() and not future.exception():
                then()
        except Exception:
            logger.exception("Follow-up to the job for run %s failed", run_id)
        finally:
            self._forget(run_id, future)
            with self._lock:
                settled = self._settled.pop(future, None)
            if settled is not None:
                settled.set()

    def _forget(self, run_id: str, future: concurrent.futures.Future[None]) -> None:
        with self._lock:
            if self._futures.get(run_id) is future:
                del self._futures[run_id]
                self._revisions.pop(run_id, None)

    async def _execute(
        self, run_id: str, work: Callable[[], Awaitable[None]], on_cancel: Callable[[], None] | None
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
            if on_cancel is not None:
                on_cancel()
            else:
                self._repo.set_status(run_id, self._stopped_status())
            raise
        except Exception:
            logger.exception("Job for run %s crashed", run_id)
            raise
        finally:
            with self._lock:
                self._tasks.pop(run_id, None)
