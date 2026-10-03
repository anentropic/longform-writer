"""SQLite persistence for runs and their steps."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from longform_writer.config import GenerationSettings
from longform_writer.domain import (
    Finalise,
    NewRun,
    PlannedStep,
    RunRecord,
    RunStatus,
    StepKind,
    StepRecord,
    StepSettings,
    StepStatus,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence
    from pathlib import Path

SCHEMA_VERSION = 4

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    default_model TEXT NOT NULL,
    genre_name TEXT NOT NULL,
    genre_json TEXT NOT NULL,
    story_prompt TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    started_at TEXT,
    finished_at TEXT,
    title TEXT,
    teaser TEXT,
    background TEXT NOT NULL DEFAULT '',
    synopsis TEXT,
    author_notes TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    step_index INTEGER NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    label TEXT NOT NULL,
    chapter_number INTEGER,
    prompt_name TEXT NOT NULL,
    prompt TEXT NOT NULL,
    model_id TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    output TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER,
    output_tokens INTEGER,
    started_at TEXT,
    finished_at TEXT,
    notes TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (run_id, step_index)
);
CREATE INDEX IF NOT EXISTS runs_created_at ON runs(created_at);
"""

# Schema version -> statements upgrading the previous version to it. `_SCHEMA` always
# describes the latest version: when adding a migration, update it to match (the
# tests check a migrated database ends up identical to a fresh one).
_MIGRATIONS = {
    2: ["ALTER TABLE steps ADD COLUMN notes TEXT NOT NULL DEFAULT '[]'"],
    3: ["ALTER TABLE runs ADD COLUMN title TEXT", "ALTER TABLE runs ADD COLUMN teaser TEXT"],
    4: [
        "ALTER TABLE runs ADD COLUMN background TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE runs ADD COLUMN synopsis TEXT",
        "ALTER TABLE runs ADD COLUMN author_notes TEXT",
    ],
}

_RUN_SELECT = """
SELECT runs.*,
    (SELECT COUNT(*) FROM steps WHERE steps.run_id = runs.id AND steps.status = 'done')
        AS steps_done,
    (SELECT COUNT(*) FROM steps WHERE steps.run_id = runs.id) AS steps_total
FROM runs
"""

_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})


def _now() -> datetime:
    return datetime.now(UTC)


def _ts(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _parse_ts(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class Repository:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _migrate(self) -> None:
        """Create or upgrade the schema in one transaction, so a failure changes nothing."""
        # autocommit mode, so the transaction is ours: sqlite3 won't commit around the DDL
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode = WAL")  # can't be changed inside a transaction
            conn.execute("BEGIN IMMEDIATE")  # take the write lock before reading the version
            try:
                version: int = conn.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise RuntimeError(
                        f"{self.path} has schema version {version}, newer than this app "
                        f"supports ({SCHEMA_VERSION})"
                    )
                is_new = (
                    conn.execute(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'runs'"
                    ).fetchone()[0]
                    == 0
                )
                if not is_new:
                    for target in range(version + 1, SCHEMA_VERSION + 1):
                        for statement in _MIGRATIONS.get(target, []):
                            conn.execute(statement)
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:  # commits on success, rolls back on error
                yield conn
        finally:
            conn.close()

    def create_run(self, run: NewRun, steps: Sequence[PlannedStep]) -> RunRecord:
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO runs (id, created_at, updated_at, default_model, genre_name,
                    genre_json, story_prompt, background, settings_json, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')""",
                (
                    run.id,
                    now,
                    now,
                    run.default_model,
                    run.genre_name,
                    json.dumps(run.genre_guidance),
                    run.story_prompt,
                    run.background,
                    run.settings.model_dump_json(),
                ),
            )
            _insert_steps(conn, run.id, steps)
        record = self.get_run(run.id)
        assert record is not None
        return record

    def replace_steps_from(
        self, run_id: str, start_index: int, steps: Sequence[PlannedStep]
    ) -> None:
        """Swap the run's steps from `start_index` on for `steps` (which number from it)."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM steps WHERE run_id = ? AND step_index >= ?", (run_id, start_index)
            )
            _insert_steps(conn, run_id, steps)
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (_ts(_now()), run_id))

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._connect() as conn:
            row = conn.execute(f"{_RUN_SELECT} WHERE runs.id = ?", (run_id,)).fetchone()
        return _run_from_row(row) if row else None

    def list_runs(self) -> list[RunRecord]:
        with self._connect() as conn:
            rows = conn.execute(f"{_RUN_SELECT} ORDER BY runs.created_at DESC").fetchall()
        return [_run_from_row(row) for row in rows]

    def get_steps(self, run_id: str) -> list[StepRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index", (run_id,)
            ).fetchall()
        return [_step_from_row(row) for row in rows]

    def set_status(self, run_id: str, status: RunStatus, *, error: str | None = None) -> None:
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                """UPDATE runs SET status = ?, error = ?, updated_at = ?,
                    started_at = CASE WHEN ? = 'running' THEN COALESCE(started_at, ?)
                        ELSE started_at END,
                    finished_at = CASE WHEN ? THEN ? ELSE NULL END
                WHERE id = ?""",
                (status, error, now, status, now, status in _TERMINAL_STATUSES, now, run_id),
            )

    def start_step(self, run_id: str, step_index: int) -> None:
        """Record when a step first started (kept across retries and resumes)."""
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                """UPDATE steps SET started_at = COALESCE(started_at, ?)
                WHERE run_id = ? AND step_index = ?""",
                (now, run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def record_failed_attempt(
        self,
        run_id: str,
        step_index: int,
        *,
        note: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Count a failed attempt, its token usage, and why it failed."""
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                """UPDATE steps SET attempts = attempts + 1,
                    input_tokens = COALESCE(input_tokens, 0) + ?,
                    output_tokens = COALESCE(output_tokens, 0) + ?,
                    notes = json_insert(notes, '$[#]', ?)
                WHERE run_id = ? AND step_index = ?""",
                (input_tokens, output_tokens, note, run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def complete_step(
        self,
        run_id: str,
        step_index: int,
        *,
        output: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        finalise: Finalise | None = None,
    ) -> None:
        """
        Save the successful attempt; counts and tokens add to any failed attempts.

        `finalise` is a title step's parsed reply, saved in the same transaction so a step
        can't end up `done` without it.
        """
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                """UPDATE steps SET status = 'done', output = ?, attempts = attempts + 1,
                    input_tokens = COALESCE(input_tokens, 0) + ?,
                    output_tokens = COALESCE(output_tokens, 0) + ?,
                    started_at = COALESCE(started_at, ?), finished_at = ?
                WHERE run_id = ? AND step_index = ?""",
                (output, input_tokens, output_tokens, now, now, run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))
            if finalise is not None:
                _save_finalise(conn, run_id, finalise)

    def set_finalise(self, run_id: str, finalise: Finalise) -> None:
        with self._connect() as conn:
            _save_finalise(conn, run_id, finalise)
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (_ts(_now()), run_id))

    def delete_run(self, run_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def mark_stale_running_as_interrupted(self) -> int:
        """Mark runs left active by a previous process as interrupted; call once at startup."""
        now = _ts(_now())
        with self._connect() as conn:
            cursor = conn.execute(
                """UPDATE runs SET status = 'interrupted', updated_at = ?, finished_at = ?
                WHERE status IN ('pending', 'running')""",
                (now, now),
            )
            return cursor.rowcount


def _insert_steps(conn: sqlite3.Connection, run_id: str, steps: Sequence[PlannedStep]) -> None:
    conn.executemany(
        """INSERT INTO steps (run_id, step_index, name, kind, label, chapter_number,
            prompt_name, prompt, model_id, settings_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                run_id,
                step.index,
                step.name,
                step.kind,
                step.label,
                step.chapter_number,
                step.prompt_name,
                step.prompt,
                step.model_id,
                json.dumps(asdict(step.settings)),
            )
            for step in steps
        ],
    )


def _save_finalise(conn: sqlite3.Connection, run_id: str, finalise: Finalise) -> None:
    conn.execute(
        """UPDATE runs SET title = ?, teaser = ?, synopsis = ?, author_notes = ?
        WHERE id = ?""",
        (finalise.title, finalise.teaser, finalise.synopsis, finalise.author_notes, run_id),
    )


def _run_from_row(row: sqlite3.Row) -> RunRecord:
    created_at = _parse_ts(row["created_at"])
    updated_at = _parse_ts(row["updated_at"])
    assert created_at is not None and updated_at is not None
    return RunRecord(
        id=row["id"],
        created_at=created_at,
        updated_at=updated_at,
        default_model=row["default_model"],
        genre_name=row["genre_name"],
        genre_guidance=cast("dict[str, str]", json.loads(row["genre_json"])),
        story_prompt=row["story_prompt"],
        settings=GenerationSettings.model_validate_json(row["settings_json"]),
        status=cast("RunStatus", row["status"]),
        error=row["error"],
        started_at=_parse_ts(row["started_at"]),
        finished_at=_parse_ts(row["finished_at"]),
        steps_done=row["steps_done"],
        steps_total=row["steps_total"],
        background=row["background"],
        title=row["title"],
        teaser=row["teaser"],
        synopsis=row["synopsis"],
        author_notes=row["author_notes"],
    )


def _step_from_row(row: sqlite3.Row) -> StepRecord:
    settings = cast("dict[str, Any]", json.loads(row["settings_json"]))
    return StepRecord(
        step=PlannedStep(
            index=row["step_index"],
            name=row["name"],
            kind=cast("StepKind", row["kind"]),
            label=row["label"],
            chapter_number=row["chapter_number"],
            prompt_name=row["prompt_name"],
            prompt=row["prompt"],
            model_id=row["model_id"],
            settings=StepSettings(**settings),
        ),
        status=cast("StepStatus", row["status"]),
        output=row["output"],
        attempts=row["attempts"],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        started_at=_parse_ts(row["started_at"]),
        finished_at=_parse_ts(row["finished_at"]),
        notes=cast("list[str]", json.loads(row["notes"])),
    )
