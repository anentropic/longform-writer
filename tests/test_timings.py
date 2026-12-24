from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest

from longform_writer.cli import main
from longform_writer.db import Repository
from longform_writer.telemetry import RequestStatus, RequestTag, RequestTelemetry
from longform_writer.timings import format_timings, reasoning_sent

from .conftest import create_run, write_workspace

if TYPE_CHECKING:
    from pathlib import Path

    from longform_writer.config import Workspace


def record(
    repo: Repository,
    step_index: int,
    seconds: float,
    *,
    reasoning: dict[str, Any] | None = None,
    words: int | None = None,
    conversation: str = "story",
    status: RequestStatus = "ok",
) -> None:
    started = datetime(2026, 1, 1, tzinfo=UTC)
    repo.record_request(
        RequestTelemetry(
            model_id="run/model",
            started_at=started,
            finished_at=started + timedelta(seconds=seconds),
            status=status,
            message_count=1,
            request_chars=1,
            settings={"openrouter_reasoning": reasoning} if reasoning else {},
            tag=RequestTag("run1", conversation, step_index, words=words),
        )
    )


def kinds(repo: Repository) -> dict[str, int]:
    steps = [r.step for r in repo.get_steps("run1")]
    return {
        kind: next(s.index for s in steps if s.kind == kind) for kind in {s.kind for s in steps}
    }


class TestRequestTimings:
    def test_grouped_by_step_type_model_reasoning_and_chapter_words(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        create_run(repo, title_workspace)
        at = kinds(repo)
        low = {"effort": "low"}
        record(repo, at["prompt"], 10, reasoning=low)
        record(repo, at["prompt"], 20, reasoning=low)
        record(repo, at["chapter"], 30, reasoning=low, words=1000)
        record(repo, at["chapter"], 50, reasoning=low, words=2000)  # regenerated longer
        record(repo, at["chapter"], 70, reasoning=low, words=2000)
        record(repo, at["title"], 5)
        record(repo, at["chapter"], 99, status="error")  # not counted
        record(repo, at["chapter"], 99, conversation="editor")  # not counted

        rows = repo.request_timings()

        assert sorted((r.group, r.words, r.requests, r.total_ms) for r in rows) == [
            ("chapter", 1000, 1, 30000),
            ("chapter", 2000, 2, 120000),
            ("other", None, 1, 5000),
            ("planning", None, 2, 30000),
        ]

    def test_report_has_a_table_per_group(self, repo: Repository, workspace: Workspace) -> None:
        create_run(repo, workspace)
        record(repo, kinds(repo)["prompt"], 12.5, reasoning={"effort": "high"})

        report = format_timings(repo.request_timings())

        assert report.startswith("Planning steps\n")
        assert "run/model" in report and "high" in report and "12.5s" in report
        assert "Chapter steps" not in report

    def test_chapters_without_a_recorded_word_count_show_a_question_mark(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        record(repo, kinds(repo)["chapter"], 3)

        assert " ?  " in format_timings(repo.request_timings())

    def test_nothing_recorded(self) -> None:
        assert format_timings([]) == "No timed requests yet."


class TestReasoningSent:
    @pytest.mark.parametrize(
        ("reasoning", "label"),
        [
            (None, "model default"),
            ('{"effort": "high"}', "high"),
            ('{"max_tokens": 16000}', "16000 tokens"),
            ('{"enabled": false}', "none"),
            ('{"enabled": true}', "model default"),
        ],
    )
    def test_labels_what_was_sent(self, reasoning: str | None, label: str) -> None:
        assert reasoning_sent(reasoning) == label

    def test_the_model_own_settings_are_kept_apart_from_none_sent(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        step = kinds(repo)["prompt"]
        record(repo, step, 1)
        record(repo, step, 3, reasoning={"max_tokens": 16000})
        record(repo, step, 5, reasoning={"enabled": False})

        report = format_timings(repo.request_timings())

        assert "model default" in report and "16000 tokens" in report and "none" in report


class TestTimingsCommand:
    def test_prints_the_report_from_the_given_database_without_an_api_key(
        self,
        tmp_path: Path,
        workspace: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        config = write_workspace(tmp_path)
        repo = Repository(tmp_path / "other.db")
        create_run(repo, workspace)
        record(repo, kinds(repo)["prompt"], 12.5, reasoning={"effort": "high"})

        main(["--config", str(config), "--db", str(tmp_path / "other.db"), "--timings"])

        assert "12.5s" in capsys.readouterr().out

    def test_a_missing_database_is_an_error_not_a_new_file(self, tmp_path: Path) -> None:
        config = write_workspace(tmp_path)

        with pytest.raises(SystemExit, match="No database at"):
            main(["--config", str(config), "--db", str(tmp_path / "typo.db"), "--timings"])

        assert not (tmp_path / "typo.db").exists()
