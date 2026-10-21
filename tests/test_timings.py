from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from longform_writer.telemetry import RequestStatus, RequestTag, RequestTelemetry
from longform_writer.timings import format_timings

from .conftest import create_run

if TYPE_CHECKING:
    from longform_writer.config import Workspace
    from longform_writer.db import Repository


def record(
    repo: Repository,
    step_index: int,
    seconds: float,
    *,
    effort: str | None = "low",
    conversation: str = "story",
    status: RequestStatus = "ok",
) -> None:
    started = datetime(2026, 1, 1, tzinfo=UTC)
    settings = {"openrouter_reasoning": {"effort": effort}} if effort else {}
    repo.record_request(
        RequestTelemetry(
            model_id="run/model",
            started_at=started,
            finished_at=started + timedelta(seconds=seconds),
            status=status,
            message_count=1,
            request_chars=1,
            settings=settings,
            tag=RequestTag("run1", conversation, step_index),
        )
    )


class TestRequestTimings:
    def test_grouped_by_step_type_model_reasoning_and_chapter_words(
        self, repo: Repository, title_workspace: Workspace
    ):
        create_run(repo, title_workspace)
        steps = [r.step for r in repo.get_steps("run1")]
        planning = next(s.index for s in steps if s.kind == "prompt")
        chapter = next(s.index for s in steps if s.kind == "chapter")
        title = next(s.index for s in steps if s.kind == "title")
        record(repo, planning, 10)
        record(repo, planning, 20)
        record(repo, chapter, 30)
        record(repo, chapter, 50, effort=None)
        record(repo, title, 5)
        record(repo, chapter, 99, status="error")  # not counted
        record(repo, chapter, 99, conversation="editor")  # not counted

        rows = repo.request_timings()

        words = title_workspace.config.run_defaults.words_per_chapter
        assert [
            (r["group"], r["effort"], r["words"], r["requests"], r["avg_ms"]) for r in rows
        ] == [
            ("planning", "low", None, 2, 15000),
            ("chapter", None, words, 1, 50000),
            ("chapter", "low", words, 1, 30000),
            ("other", "low", None, 1, 5000),
        ]

    def test_report_has_a_table_per_group(self, repo: Repository, workspace: Workspace):
        create_run(repo, workspace)
        planning = next(
            s.index for s in [r.step for r in repo.get_steps("run1")] if s.kind == "prompt"
        )
        record(repo, planning, 12.5)

        report = format_timings(repo.request_timings())

        assert report.startswith("Planning steps\n")
        assert "run/model" in report and "12.5s" in report
        assert "Chapter steps" not in report

    def test_nothing_recorded(self):
        assert format_timings([]) == "No timed requests yet."
