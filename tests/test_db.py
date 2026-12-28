"""Tests for SQLite persistence."""

import dataclasses
import json
import sqlite3
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from longform_writer import db
from longform_writer.db import SCHEMA_VERSION, Repository
from longform_writer.domain import (
    EditorSettings,
    Finalise,
    Genre,
    NewRun,
    PreviousStory,
    StepEdit,
    Usage,
)
from longform_writer.telemetry import RequestTag, RequestTelemetry

from .conftest import NOIR, create_run, finish_run, make_editor, make_steps

if TYPE_CHECKING:
    from pathlib import Path

    from longform_writer.config import Workspace
    from longform_writer.domain import RunStatus


def test_create_run_round_trips_run_and_steps(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    assert (run.status, run.genre_name, run.writer_model) == ("pending", "Noir", "run/model")
    assert run.genre_guidance == NOIR.guidance
    assert run.settings == workspace.config.run_defaults
    assert (run.steps_done, run.steps_total) == (0, 5)

    records = repo.get_steps("run1")
    assert [r.step for r in records] == make_steps(workspace)
    assert all(r.status == "pending" and r.output is None for r in records)


def test_promote_step_updates_progress(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    repo.start_step("run1", 1)
    started = repo.get_steps("run1")[0].started_at
    assert started is not None

    repo.add_version(
        "run1",
        1,
        source="writer",
        model_id="run/model",
        output="Brainstormed.",
        usage=Usage(10, 20, 4),
    )
    repo.promote_step("run1", 1, output="Brainstormed.")
    first = repo.get_steps("run1")[0]
    assert (first.status, first.output, first.attempts) == ("done", "Brainstormed.", 1)
    assert (first.input_tokens, first.output_tokens, first.cache_read_tokens) == (10, 20, 4)
    assert first.started_at == started
    assert first.finished_at is not None and first.finished_at >= started
    run = repo.get_run("run1")
    assert run is not None and run.steps_done == 1


def test_failed_attempts_accumulate_notes_and_tokens(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    repo.record_failed_attempt("run1", 1, note="attempt 1: no text", usage=Usage(0, 4000))
    repo.record_failed_attempt("run1", 1, note="attempt 2: too short", usage=Usage(5, 0))
    pending = repo.get_steps("run1")[0]
    assert (pending.status, pending.attempts) == ("pending", 2)
    assert pending.notes == ["attempt 1: no text", "attempt 2: too short"]

    repo.add_version("run1", 1, source="writer", model_id="m", output="Done.", usage=Usage(10, 20))
    # the editor's attempts are noted, but aren't the writer's attempts
    repo.record_failed_attempt(
        "run1", 1, note="editor attempt 1: bad", usage=Usage(1, 1), count_attempt=False
    )
    done = repo.get_steps("run1")[0]
    assert (done.attempts, done.input_tokens, done.output_tokens) == (3, 16, 4021)
    assert len(done.notes) == 3


EDITS = [StepEdit(find="Old", replace="New", reason="Fresher.")]


def test_versions_round_trip_in_order(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    repo.add_version("run1", 3, source="writer", model_id="run/model", output="Old text.")
    repo.add_version(
        "run1",
        3,
        source="editor",
        model_id="ed/model",
        output="New text.",
        edits=EDITS,
        usage=Usage(100, 10, 50),
    )
    repo.add_feedback("run1", 3, model_id="run/model", feedback="Shorter.", prompt="Revise.")

    record = repo.get_steps("run1")[2]
    writer, editor, feedback = record.versions
    assert (writer.version, writer.source, writer.output, writer.edits) == (
        1,
        "writer",
        "Old text.",
        [],
    )
    assert (editor.version, editor.model_id, editor.edits) == (2, "ed/model", EDITS)
    assert (editor.input_tokens, editor.output_tokens, editor.cache_read_tokens) == (100, 10, 50)
    assert (feedback.source, feedback.feedback, feedback.prompt, feedback.output) == (
        "feedback",
        "Shorter.",
        "Revise.",
        None,
    )
    assert record.pending_feedback == feedback
    assert record.attempts == 1  # only the writer's version counts as an attempt

    repo.fill_version("run1", 3, 3, output="Short text.", usage=Usage(7, 3))
    record = repo.get_steps("run1")[2]
    assert record.pending_feedback is None
    assert record.versions[-1].output == "Short text."
    assert (record.input_tokens, record.output_tokens) == (107, 13)
    assert all(not r.versions for r in repo.get_steps("run1") if r.step.index != 3)


def test_step_status_and_mode(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    repo.set_step_status("run1", 1, "review")
    assert repo.get_steps("run1")[0].status == "review"
    repo.set_mode("run1", "interactive")
    run = repo.get_run("run1")
    assert run is not None and (run.mode, run.steps_done) == ("interactive", 0)


# The schema as first shipped (version 1), frozen: migrations must upgrade this exact
# schema to match a fresh database. Never edit it to follow later changes.
V1_SCHEMA = """
CREATE TABLE runs (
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
    finished_at TEXT
);
CREATE TABLE steps (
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
    PRIMARY KEY (run_id, step_index)
);
CREATE INDEX runs_created_at ON runs(created_at);
INSERT INTO runs VALUES ('old', '2026-10-01T00:00:00+00:00', '2026-10-01T00:00:00+00:00',
    'run/model', 'Noir', '{}', 'A prompt.', '{}', 'completed', NULL, NULL, NULL);
INSERT INTO steps (run_id, step_index, name, kind, label, prompt_name, prompt, model_id,
    settings_json, status, output, attempts)
VALUES ('old', 1, 'brainstorm', 'prompt', 'Brainstorm', 'brainstorm', 'Go.', 'run/model',
    '{"temperature": 0.7, "min_p": 0.1, "max_tokens": 4000, "min_response_chars": 500,
    "extras": {}}', 'done', 'Ideas.', 1);
PRAGMA user_version = 1;
"""


def _undo_schema_31(conn: sqlite3.Connection) -> None:
    """Store proposed edits as a version 30 database did: none of them a chapter title's."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(revision_edits)")}
    if "title" in columns:  # else undone already, to an older version
        conn.execute("ALTER TABLE revision_edits DROP COLUMN title")


def test_upgrade_from_30_adds_title_edits(tmp_path: Path, workspace: Workspace) -> None:
    path = tmp_path / "v30.db"
    repo = Repository(path)
    create_run(repo, workspace)
    number = repo.start_round("run1", "chat", "rev/model", request="Tighter.")
    repo.add_round_edits("run1", number, [(3, StepEdit("a", "b", "R."))])
    # chapter 1 backfilled as schema 30 did, on its latest version only; chapter 2 written
    # titled, then its title removed by hand
    for version in (1, 2):
        repo.add_version("run1", 3, source="writer", model_id="m", output=f"v{version}.")
    repo.promote_step("run1", 3, output="v2.")
    repo.add_version("run1", 4, source="writer", model_id="m", output="a.", chapter_title="A")
    repo.add_version("run1", 4, source="manual", model_id="you", output="a.", chapter_title=None)
    repo.promote_step("run1", 4, output="a.", chapter_title=None)
    with sqlite3.connect(path) as conn:
        _undo_schema_31(conn)
        conn.execute("UPDATE steps SET chapter_title = 'Rain' WHERE step_index = 3")
        conn.execute(
            "UPDATE step_versions SET chapter_title = 'Rain' WHERE step_index = 3 AND version = 2"
        )
        conn.execute("PRAGMA user_version = 30")
    repo = Repository(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    (edit,) = repo.get_rounds("run1")[-1].edits
    assert edit.edit == StepEdit("a", "b", "R.", title=False)
    steps = repo.get_steps("run1")
    assert [v.chapter_title for v in steps[2].versions] == ["Rain", "Rain"]
    assert [v.chapter_title for v in steps[3].versions] == ["A", None]


def _undo_schema_30(conn: sqlite3.Connection) -> None:
    """Store chapters as a version 29 database did: without titles or retryable flags."""
    _undo_schema_31(conn)
    drops = (
        ("steps", "chapter_title"),
        ("step_versions", "chapter_title"),
        ("runs", "retryable"),
        ("revision_rounds", "retryable"),
    )
    for table, column in drops:
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column in columns:  # else undone already, to an older version
            conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")


def _undo_schema_29(conn: sqlite3.Connection) -> None:
    """Store steps as a version 28 database did: without a persistent review mark."""
    _undo_schema_30(conn)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(steps)")}
    if "review_required" in columns:  # else undone already, to an older version
        conn.execute("ALTER TABLE steps DROP COLUMN review_required")


def test_upgrade_from_29_adds_chapter_titles_and_retryable(tmp_path: Path) -> None:
    path = tmp_path / "v29.db"
    Repository(path)
    with sqlite3.connect(path) as conn:
        _undo_schema_30(conn)
        conn.execute("PRAGMA user_version = 29")
        assert "chapter_title" not in {row[1] for row in conn.execute("PRAGMA table_info(steps)")}
        assert "retryable" not in {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    Repository(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert "chapter_title" in {row[1] for row in conn.execute("PRAGMA table_info(steps)")}
        assert "chapter_title" in {
            row[1] for row in conn.execute("PRAGMA table_info(step_versions)")
        }
        assert "retryable" in {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
        assert "retryable" in {row[1] for row in conn.execute("PRAGMA table_info(revision_rounds)")}


def _undo_schema_28(conn: sqlite3.Connection) -> None:
    """Store rounds as a version 27 database did: without an editor pass's style."""
    _undo_schema_29(conn)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(revision_rounds)")}
    if "editor_style" in columns:  # else undone already, to an older version
        conn.execute("ALTER TABLE revision_rounds DROP COLUMN editor_style")


def _undo_schema_27(conn: sqlite3.Connection) -> None:
    """Store requests as a version 26 database did: without a chapter's word count."""
    _undo_schema_28(conn)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(model_requests)")}
    if "words" in columns:  # else undone already, to an older version
        conn.execute("ALTER TABLE model_requests DROP COLUMN words")


def _undo_schema_26(conn: sqlite3.Connection) -> None:
    """Store lore as a version 25 database did: no settings, nor a run's setting."""
    _undo_schema_27(conn)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    if "run_lore" in tables:  # else undone already, to an older version
        conn.execute("ALTER TABLE run_lore DROP COLUMN setting_id")
        conn.execute("ALTER TABLE run_lore DROP COLUMN adds_to_setting")
    conn.execute("DROP TABLE lore_settings")


def _undo_schema_25(conn: sqlite3.Connection) -> None:
    """Store genres as a version 24 database did: a run's guidance as JSON, no genre tables."""
    _undo_schema_26(conn)
    conn.execute("ALTER TABLE runs ADD COLUMN genre_json TEXT NOT NULL DEFAULT '{}'")
    conn.execute(
        """UPDATE runs SET genre_json = (
            SELECT json_group_object(prompt_name, guidance) FROM (
                SELECT prompt_name, guidance FROM run_guidance g
                WHERE g.run_id = runs.id ORDER BY g.rowid
            )
        )"""
    )
    conn.execute("ALTER TABLE runs DROP COLUMN genre_id")
    conn.execute("ALTER TABLE runs DROP COLUMN genre_context_name")
    for table in ("run_guidance", "genre_guidance", "genres"):
        conn.execute(f"DROP TABLE {table}")


def _schema(path: Path) -> dict[str, list[tuple[object, ...]]]:
    """Each table's columns as (name, type, notnull, default, pk), sorted by name."""
    with sqlite3.connect(path) as conn:
        tables = [
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        ]
        return {
            table: sorted(
                tuple(column[1:]) for column in conn.execute(f"PRAGMA table_info({table})")
            )
            for table in sorted(tables)
        }


def _old_database(path: Path) -> Path:
    with sqlite3.connect(path) as conn:
        conn.executescript(V1_SCHEMA)
    return path


def test_migrated_schema_matches_fresh_schema(tmp_path: Path) -> None:
    Repository(tmp_path / "fresh.db")
    migrated = _old_database(tmp_path / "old.db")
    Repository(migrated)
    assert _schema(migrated) == _schema(tmp_path / "fresh.db")
    with sqlite3.connect(migrated) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_migration_keeps_existing_data(tmp_path: Path) -> None:
    repo = Repository(_old_database(tmp_path / "old.db"))
    run = repo.get_run("old")
    assert run is not None
    assert (run.status, run.title, run.teaser) == ("completed", None, None)
    assert (run.background, run.synopsis, run.author_notes) == ("", None, None)
    assert run.genre_id is None  # from before genres had ids
    step = repo.get_steps("old")[0]
    assert (step.output, step.attempts, step.notes) == ("Ideas.", 1, [])


def test_genres_start_empty(tmp_path: Path) -> None:
    assert Repository(_old_database(tmp_path / "old.db")).list_genres() == []
    assert Repository(tmp_path / "new.db").list_genres() == []


class TestGenres:
    def test_listed_by_name_in_any_case(self, tmp_path: Path) -> None:
        repo = Repository(tmp_path / "genres.db")
        for name in ("noir", "Gothic", "Western"):
            repo.save_genre(Genre(name, context_name=name))
        assert [g.name for g in repo.list_genres()] == ["Gothic", "noir", "Western"]

    def test_a_new_genre_gets_a_uuid(self) -> None:
        first, second = Genre("Gothic"), Genre("Gothic")
        assert first.id != second.id
        assert uuid.UUID(first.id).version == 4

    def test_saved_by_id_so_renaming_keeps_it(self, repo: Repository) -> None:
        gothic = Genre(
            "Gothic",
            context_name="gothic horror",
            background="An abbey.",
            guidance={"plan": "Dread."},
        )
        repo.save_genre(gothic)
        assert repo.get_genre(gothic.id) == gothic
        renamed = dataclasses.replace(gothic, name="Grimdark", background="")
        repo.save_genre(renamed)
        assert repo.get_genre(gothic.id) == renamed
        assert [g.name for g in repo.list_genres()] == ["Grimdark", "Noir", "Plain"]

    def test_names_are_unique_in_any_case(self, repo: Repository) -> None:
        with pytest.raises(ValueError, match="already a genre called 'Noir'"):
            repo.save_genre(Genre("NOIR", context_name="noir"))
        with pytest.raises(ValueError, match="already a genre called 'Plain'"):
            repo.save_genre(dataclasses.replace(NOIR, name="plain"))
        with pytest.raises(ValueError, match="needs a name and a context name"):
            repo.save_genre(Genre(" ", context_name="x"))
        with pytest.raises(ValueError, match="needs a name and a context name"):
            repo.save_genre(Genre("Gothic"))
        repo.save_genre(dataclasses.replace(NOIR, name="NOIR"))  # its own name, in a new case
        assert [g.name for g in repo.list_genres()] == ["NOIR", "Plain"]

    def test_delete(self, repo: Repository) -> None:
        repo.delete_genre(NOIR.id)
        assert [g.name for g in repo.list_genres()] == ["Plain"]

    def test_a_run_keeps_its_own_copy_of_its_genre(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        repo.save_genre(dataclasses.replace(NOIR, name="Neo-noir", guidance={}))
        repo.copy_run("run1", "copy1")
        repo.delete_genre(NOIR.id)
        for run_id in ("run1", "copy1"):
            run = repo.get_run(run_id)
            assert run is not None
            assert (run.genre_id, run.genre_name) == (NOIR.id, "Noir")
            assert run.genre_guidance == NOIR.guidance

    def test_guidance_keeps_its_order(self, repo: Repository) -> None:
        guidance = {"plan": "P.", "brainstorm": "B.", "chapter_last": "L."}
        repo.save_genre(Genre("Gothic", context_name="gothic", guidance=guidance))
        (gothic,) = [g for g in repo.list_genres() if g.name == "Gothic"]
        assert list(gothic.guidance.items()) == list(guidance.items())

    def test_deleting_a_genre_deletes_its_guidance(self, repo: Repository) -> None:
        repo.delete_genre(NOIR.id)
        with sqlite3.connect(repo.path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM genre_guidance").fetchone() == (0,)


def test_upgrade_moves_a_runs_guidance_into_its_table(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    with sqlite3.connect(repo.path) as conn:
        _undo_schema_25(conn)
        conn.execute("PRAGMA user_version = 24")
        assert conn.execute("SELECT genre_json FROM runs").fetchone() == (
            '{"brainstorm":"Rain and regret.","chapter_last":"End badly."}',
        )

    run = Repository(repo.path).get_run("run1")
    assert run is not None
    assert list(run.genre_guidance.items()) == list(NOIR.guidance.items())
    assert (run.genre_id, run.genre_name) == (None, "Noir")
    assert run.genre_context_name == "Noir"  # the name its prompts were given


def test_upgrade_gives_chapter_requests_their_chapters_word_count(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    chapter = next(r.step for r in repo.get_steps("run1") if r.step.kind == "chapter")
    for step_index, conversation in (
        (1, "story"),
        (chapter.index, "story"),
        (chapter.index, "editor"),
    ):
        repo.record_request(
            RequestTelemetry(
                model_id="m",
                started_at=datetime(2026, 1, 1, tzinfo=UTC),
                finished_at=datetime(2026, 1, 1, tzinfo=UTC),
                status="ok",
                message_count=1,
                request_chars=1,
                tag=RequestTag("run1", conversation, step_index),
            )
        )
    with sqlite3.connect(repo.path) as conn:
        _undo_schema_27(conn)
        conn.execute("PRAGMA user_version = 26")

    rows = Repository(repo.path).get_requests("run1")

    words = workspace.config.run_defaults.words_per_chapter
    assert [r["words"] for r in rows] == [None, words, None]  # planning, chapter, editor


def test_failed_migration_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "current.db"
    Repository(path)
    before = _schema(path)
    monkeypatch.setattr(db, "SCHEMA_VERSION", SCHEMA_VERSION + 1)
    monkeypatch.setitem(
        db._MIGRATIONS,
        SCHEMA_VERSION + 1,
        ["ALTER TABLE runs ADD COLUMN extra TEXT", "THIS IS NOT SQL"],
    )

    with pytest.raises(sqlite3.OperationalError):
        Repository(path)
    # the first statement succeeded but was rolled back with the second
    assert _schema(path) == before
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert db.backup_path(path, SCHEMA_VERSION).exists()  # taken all the same


class TestBackup:
    def test_an_upgrade_backs_up_the_database_first(
        self, tmp_path: Path, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "longform.db"
        create_run(Repository(path), workspace)
        monkeypatch.setattr(db, "SCHEMA_VERSION", SCHEMA_VERSION + 1)
        monkeypatch.setitem(
            db._MIGRATIONS, SCHEMA_VERSION + 1, ["ALTER TABLE runs ADD COLUMN extra TEXT"]
        )
        Repository(path)

        copy = tmp_path / f"longform.v{SCHEMA_VERSION}.bak.db"
        assert db.backup_path(path, SCHEMA_VERSION) == copy
        with sqlite3.connect(copy) as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
            assert conn.execute("SELECT id FROM runs").fetchall() == [("run1",)]
            columns = [row[1] for row in conn.execute("PRAGMA table_info(runs)")]
        assert "extra" not in columns  # as it was before the upgrade
        with sqlite3.connect(path) as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION + 1

    def test_taken_holding_the_write_lock(
        self, tmp_path: Path, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "longform.db"
        create_run(Repository(path), workspace)
        monkeypatch.setattr(db, "SCHEMA_VERSION", SCHEMA_VERSION + 1)
        backup = db._backup
        locked: list[bool] = []

        def check_lock(at: Path, version: int) -> Path:
            other = sqlite3.connect(at, timeout=0, isolation_level=None)
            try:
                other.execute("BEGIN IMMEDIATE")  # another writer, mid-backup
            except sqlite3.OperationalError as e:
                locked.append("locked" in str(e))
            finally:
                other.close()
            return backup(at, version)

        monkeypatch.setattr(db, "_backup", check_lock)
        Repository(path)
        assert locked == [True]
        assert db.backup_path(path, SCHEMA_VERSION).exists()

    def test_none_for_a_new_or_current_database(self, tmp_path: Path) -> None:
        path = tmp_path / "longform.db"
        Repository(path)
        Repository(path)
        assert sorted(p.name for p in tmp_path.iterdir() if ".bak" in p.name) == []

    def test_an_old_database_is_backed_up_at_its_version(self, tmp_path: Path) -> None:
        path = _old_database(tmp_path / "old.db")
        Repository(path)
        assert db.backup_path(path, 1).exists()  # V1_SCHEMA is version 1


def test_refuses_database_from_newer_app(tmp_path: Path) -> None:
    path = tmp_path / "future.db"
    Repository(path)
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError, match="newer than this app supports"):
        Repository(path)


FINALISE = Finalise(
    title="The Water Baron",
    teaser="A drone saw everything.",
    synopsis="The drone testifies.",
    author_notes="Dry, wry, near future.",
)


def test_set_finalise(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    repo.set_finalise("run1", FINALISE)
    run = repo.get_run("run1")
    assert run is not None
    assert (run.title, run.teaser, run.synopsis, run.author_notes) == (
        "The Water Baron",
        "A drone saw everything.",
        "The drone testifies.",
        "Dry, wry, near future.",
    )


def test_previous_story_round_trips(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    plain = repo.get_run("run1")
    assert plain is not None and plain.previous_story is None
    previous = PreviousStory(
        "The Last Witness",
        ("One.", "Two."),
        writer_sees_all=True,
        run_id="run1",
        planning=(("Characters", "# Vera\n\nA detective."),),
    )
    repo.create_run(
        NewRun(
            id="run2",
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance={},
            story_prompt="A prompt.",
            settings=workspace.config.run_defaults,
            previous_story=previous,
        ),
        make_steps(workspace),
    )
    sequel = repo.get_run("run2")
    assert sequel is not None and sequel.previous_story == previous
    hash(sequel.previous_story)  # Gradio hashes it in a gr.State


def test_background_round_trips(repo: Repository, workspace: Workspace) -> None:
    repo.create_run(
        NewRun(
            id="run1",
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance={},
            story_prompt="A prompt.",
            settings=workspace.config.run_defaults,
            background="Part one ended in fire.",
        ),
        make_steps(workspace),
    )
    run = repo.get_run("run1")
    assert run is not None and run.background == "Part one ended in fire."


def test_status_timestamps(repo: Repository, workspace: Workspace) -> None:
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


def test_list_runs_newest_first(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace, "older")
    create_run(repo, workspace, "newer")
    assert [r.id for r in repo.list_runs()] == ["newer", "older"]


def test_stale_active_runs_marked_interrupted(repo: Repository, workspace: Workspace) -> None:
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


def test_delete_cascades_to_steps(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    assert repo.run_exists("run1")
    repo.delete_run("run1")
    assert repo.get_run("run1") is None
    assert not repo.run_exists("run1")
    assert repo.get_steps("run1") == []


def test_copy_run_copies_everything_and_stands_alone(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    repo.add_version("run1", 3, source="writer", model_id="run/model", output="Chapter one.")
    repo.promote_step("run1", 3, output="Chapter one.")
    repo.set_finalise("run1", Finalise("Title", "Teaser.", "Synopsis.", "Notes."))
    chat = repo.start_round("run1", "chat", "rev/model", request="Shorter.")
    repo.add_round_edits("run1", chat, [(3, EDITS[0])])
    repo.finish_round("run1", chat, status="ready", reply="Done.")
    original = repo.get_run("run1")
    assert original is not None

    repo.copy_run("run1", "run2")
    copy = repo.get_run("run2")
    assert copy is not None
    assert (copy.copied_from, original.copied_from) == ("run1", None)
    assert copy.created_at > original.created_at
    assert copy.written_at == original.created_at  # the story's, from when it was first started
    unchanged = {"id", "created_at", "updated_at", "copied_from", "written_at"}
    fields = [f.name for f in dataclasses.fields(copy) if f.name not in unchanged]
    assert [getattr(copy, f) for f in fields] == [getattr(original, f) for f in fields]
    assert repo.get_steps("run2") == repo.get_steps("run1")
    assert repo.get_rounds("run2") == repo.get_rounds("run1")

    # each goes its own way
    repo.edit_step("run2", 3, output="Chapter ONE.")
    assert repo.get_steps("run1")[2].output == "Chapter one."
    repo.delete_run("run1")
    assert [r.id for r in repo.list_runs()] == ["run2"]
    assert len(repo.get_steps("run2")[2].versions) == 2
    assert len(repo.get_rounds("run2")[0].edits) == 1


def test_fork_run_keeps_a_steps_text_from_before_versions(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    finish_run(repo)  # outputs with no versions, as before versions were kept
    repo.set_finalise("run1", Finalise("Title", "Teaser.", "Synopsis.", "Notes."))
    repo.fork_run("run1", "run2", 3)

    fork = repo.get_run("run2")
    assert fork is not None
    assert fork.title == "Title"  # no Finalise step after it to write it again
    chapter1 = repo.get_steps("run2")[2]
    assert chapter1.status == "review"
    assert [(v.source, v.output) for v in chapter1.versions] == [("writer", "Done.")]


def test_review_step_keeps_its_text_and_the_steps_after_it(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    finish_run(repo)  # outputs with no versions, as before versions were kept
    repo.set_status("run1", "completed")
    before = repo.get_steps("run1")
    repo.review_step("run1", 3)

    run = repo.get_run("run1")
    assert run is not None and (run.status, run.finished_at) == ("awaiting_review", None)
    steps = repo.get_steps("run1")
    assert (steps[2].status, steps[2].output, steps[2].rewrite) == ("review", "Done.", False)
    assert [(v.source, v.output) for v in steps[2].versions] == [("writer", "Done.")]
    assert steps[:2] == before[:2] and steps[3:] == before[3:]


def test_replace_steps_from(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    repo.promote_step("run1", 5, output="Old ending.")
    last = repo.get_steps("run1")[-1].step
    redone = dataclasses.replace(last, prompt="Redo it.")
    added = dataclasses.replace(last, index=6, name="epilogue", kind="prompt", prompt="More.")
    repo.replace_steps_from("run1", 5, [redone, added])

    records = repo.get_steps("run1")
    assert [(r.step.index, r.step.prompt, r.status) for r in records[3:]] == [
        (4, "Write chapter 2.", "pending"),
        (5, "Redo it.", "pending"),
        (6, "More.", "pending"),
    ]
    run = repo.get_run("run1")
    assert run is not None and (run.steps_done, run.steps_total) == (0, 6)


def test_promote_step_saves_finalise_with_the_step(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    repo.promote_step("run1", 1, output="Title: ...", finalise=FINALISE)
    run = repo.get_run("run1")
    assert run is not None
    assert (run.title, run.synopsis, run.author_notes, run.steps_done) == (
        FINALISE.title,
        FINALISE.synopsis,
        FINALISE.author_notes,
        1,
    )


def test_edit_step_saves_a_manual_version(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    # written before versions were recorded: its text is kept as the first version
    repo.promote_step("run1", 1, output="Title: ...")
    repo.edit_step("run1", 1, output="Title: mine", finalise=FINALISE)
    step = repo.get_steps("run1")[0]
    assert step.output == "Title: mine"
    assert [(v.source, v.model_id, v.output) for v in step.versions] == [
        ("writer", "run/model", "Title: ..."),
        ("manual", "you", "Title: mine"),
    ]
    run = repo.get_run("run1")
    assert run is not None and run.title == FINALISE.title

    # a step in review keeps its output (none yet) until accepted
    repo.add_version("run1", 2, source="writer", model_id="run/model", output="Plan.")
    repo.set_step_status("run1", 2, "review")
    repo.edit_step("run1", 2, output="My plan.", finalise=FINALISE)
    plan = repo.get_steps("run1")[1]
    assert (plan.status, plan.output, plan.versions[-1].output) == ("review", None, "My plan.")


def test_versions_go_with_their_steps(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    for index in (4, 5):
        repo.add_version("run1", index, source="writer", model_id="m", output="Draft.")
    last = repo.get_steps("run1")[-1].step
    repo.replace_steps_from("run1", 5, [dataclasses.replace(last, prompt="Redo it.")])
    assert [len(r.versions) for r in repo.get_steps("run1")] == [0, 0, 0, 1, 0]

    repo.delete_run("run1")
    with sqlite3.connect(repo.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM step_versions").fetchone()[0] == 0


def test_mode_and_editor_round_trip(repo: Repository, workspace: Workspace) -> None:
    editor = EditorSettings(
        model_id="ed/model",
        instructions="Edit it.",
        context_steps=["plan"],
        recent_chapters=1,
        settings=make_steps(workspace)[0].settings,
    )
    repo.create_run(
        NewRun(
            id="run1",
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance={},
            story_prompt="A prompt.",
            settings=workspace.config.run_defaults,
            mode="interactive",
            editor=editor,
        ),
        make_steps(workspace),
    )
    run = repo.get_run("run1")
    assert run is not None and (run.mode, run.editor) == ("interactive", editor)
    create_run(repo, workspace, "plain")
    plain = repo.get_run("plain")
    assert plain is not None and (plain.mode, plain.editor) == ("one-shot", None)


def test_an_editor_from_before_styles_is_the_standard_one(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace, editor=make_editor(workspace, style="deslop"))
    run = repo.get_run("run1")
    assert run is not None and run.editor is not None and run.editor.style == "deslop"
    with sqlite3.connect(repo.path) as conn:
        conn.execute("UPDATE runs SET editor_json = json_remove(editor_json, '$.style')")
    run = repo.get_run("run1")
    assert run is not None and run.editor is not None and run.editor.style == "standard"


def test_revision_rounds_round_trip(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    chat = repo.start_round("run1", "chat", "rev/model", request="Shorter, please.")
    repo.add_round_edits("run1", chat, [(3, EDITS[0])])
    repo.add_round_edits("run1", chat, [(4, StepEdit("a", "b", "c."))])  # numbered on
    repo.finish_round("run1", chat, status="ready", reply="Done.", usage=Usage(10, 2, 5))
    editor = repo.start_round("run1", "editor", "ed/model")

    first, second = repo.get_rounds("run1")
    assert (first.round, first.kind, first.status, first.request, first.reply) == (
        1, "chat", "ready", "Shorter, please.", "Done."
    )  # fmt: skip
    assert first.usage == Usage(10, 2, 5)
    assert [(e.number, e.step_index, e.edit, e.status) for e in first.edits] == [
        (1, 3, EDITS[0], "proposed"),
        (2, 4, StepEdit("a", "b", "c."), "proposed"),
    ]
    assert (second.round, second.kind, second.status, second.edits) == (
        editor, "editor", "working", []
    )  # fmt: skip

    assert repo.fail_working_rounds() == 1
    assert repo.get_rounds("run1")[1].status == "failed"
    repo.delete_run("run1")
    with sqlite3.connect(repo.path) as conn:
        for table in ("revision_rounds", "revision_edits"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_apply_round_saves_versions_and_decisions(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    repo.promote_step("run1", 3, output="Old text.")
    number = repo.start_round("run1", "chat", "rev/model", request="Fix.")
    repo.add_round_edits("run1", number, [(3, EDITS[0]), (3, StepEdit("x", "y", "z."))])
    repo.finish_round("run1", number, status="ready")

    repo.apply_round(
        "run1",
        number,
        source="revision",
        model_id="rev/model",
        statuses={1: "applied", 2: "rejected"},
        updates=[(3, "New text.", [EDITS[0]])],
    )
    (current,) = repo.get_rounds("run1")
    assert current.status == "done"
    assert [e.status for e in current.edits] == ["applied", "rejected"]
    chapter = repo.get_steps("run1")[2]
    assert chapter.output == "New text."
    # it had no versions, so its original text was kept as one first
    assert [(v.source, v.model_id, v.output, v.edits) for v in chapter.versions] == [
        ("writer", "run/model", "Old text.", []),
        ("revision", "rev/model", "New text.", EDITS),
    ]
    assert current.applied_at is not None


def test_migration_backfills_when_rounds_were_applied(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    repo.add_version("run1", 3, source="writer", model_id="m", output="Old text.")
    repo.promote_step("run1", 3, output="Old text.")
    applied = repo.start_round("run1", "chat", "rev/model", request="Fix.")
    repo.add_round_edits("run1", applied, [(3, StepEdit("Old", "New", "Fresher."))])
    repo.finish_round("run1", applied, status="ready")
    repo.apply_round(
        "run1",
        applied,
        source="revision",
        model_id="rev/model",
        statuses={1: "applied"},
        updates=[(3, "New text.", [StepEdit("Old", "New", "Fresher.")])],
    )
    rejected = repo.start_round("run1", "editor", "ed/model")
    repo.add_round_edits("run1", rejected, [(3, StepEdit("New", "Newer", "R."))])
    repo.finish_round("run1", rejected, status="ready")
    repo.apply_round(
        "run1", rejected, source="editor", model_id="ed/model", statuses={1: "rejected"}, updates=[]
    )
    first_applied_at = repo.get_rounds("run1")[0].applied_at
    # back to how a version 6 database stored them
    with sqlite3.connect(repo.path) as conn:
        conn.execute("ALTER TABLE revision_edits DROP COLUMN comment")
        _drop_round_settings(conn)
        conn.execute("ALTER TABLE revision_rounds DROP COLUMN provider")
        conn.execute("ALTER TABLE step_versions DROP COLUMN provider")
        conn.execute("ALTER TABLE revision_rounds DROP COLUMN max_tokens")
        conn.execute("ALTER TABLE revision_rounds DROP COLUMN reasoning")
        conn.execute("ALTER TABLE revision_rounds DROP COLUMN targets")
        conn.execute("ALTER TABLE revision_rounds DROP COLUMN applied_at")
        conn.execute("ALTER TABLE revision_rounds DROP COLUMN reopened_from")
        conn.execute("ALTER TABLE step_versions DROP COLUMN restored_from")
        conn.execute("ALTER TABLE step_versions DROP COLUMN editor_json")
        conn.execute("ALTER TABLE step_versions DROP COLUMN proposals")
        conn.execute("ALTER TABLE step_versions DROP COLUMN text_at")
        # and the runs table as it was before version 8
        conn.execute("ALTER TABLE runs DROP COLUMN custom_title")
        conn.execute("ALTER TABLE runs DROP COLUMN written_at")
        conn.execute("ALTER TABLE runs DROP COLUMN published_at")
        conn.execute("ALTER TABLE runs DROP COLUMN copied_from")
        conn.execute("ALTER TABLE runs DROP COLUMN previous_story_json")
        conn.execute("ALTER TABLE runs DROP COLUMN planner_model")
        conn.execute("ALTER TABLE runs RENAME COLUMN writer_model TO default_model")
        conn.execute("ALTER TABLE steps DROP COLUMN review_from")
        conn.execute("ALTER TABLE steps DROP COLUMN editor_json")
        conn.execute("ALTER TABLE steps DROP COLUMN accepting")
        _undo_schema_25(conn)
        conn.execute("PRAGMA user_version = 6")

    migrated = Repository(repo.path)
    run = migrated.get_run("run1")
    assert run is not None and (run.planner_model, run.writer_model) == ("run/model", "run/model")
    first, second = migrated.get_rounds("run1")
    assert first.applied_at == first_applied_at  # when its version was saved
    assert second.applied_at is None  # nothing of it was applied


class TestPublished:
    def test_set_published_dates_it_once_and_unpublishing_clears_it(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        run = repo.get_run("run1")
        assert run is not None and run.published_at is None

        repo.set_published("run1", True)
        published = repo.get_run("run1")
        assert published is not None and published.published_at is not None
        assert published.updated_at > run.updated_at
        repo.set_published("run1", True)  # already published: keeps its date
        again = repo.get_run("run1")
        assert again is not None and again.published_at == published.published_at

        repo.set_published("run1", False)
        unpublished = repo.get_run("run1")
        assert unpublished is not None and unpublished.published_at is None

    def test_edited_at_is_the_latest_version_with_text(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        run = repo.get_run("run1")
        assert run is not None and run.edited_at is None

        repo.add_version("run1", 1, source="writer", model_id="m", output="Plan.")
        written = repo.get_run("run1")
        assert written is not None and written.edited_at is not None
        repo.add_feedback("run1", 1, model_id="m", feedback="More.", prompt="More.")
        repo.set_published("run1", True)
        later = repo.get_run("run1")
        assert later is not None and later.edited_at == written.edited_at  # no new text

        repo.fill_version("run1", 1, 2, output="More plan.")  # when the revision came
        revised = repo.get_run("run1")
        assert revised is not None and revised.edited_at is not None
        assert revised.edited_at > written.edited_at

    def test_copies_and_forks_start_unpublished(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        finish_run(repo)
        repo.set_published("run1", True)
        repo.copy_run("run1", "copy")
        repo.fork_run("run1", "fork", 3)
        for run_id in ("copy", "fork"):
            run = repo.get_run(run_id)
            assert run is not None and run.published_at is None
        original = repo.get_run("run1")
        assert original is not None and original.published_at is not None

    def test_migration_links_older_sequels_to_their_previous_story(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace, "older")
        repo.set_finalise("older", FINALISE)
        create_run(repo, workspace, "first")
        repo.set_finalise("first", FINALISE)
        for run_id, title in (("sequel", FINALISE.title), ("orphan", "Long Gone")):
            repo.create_run(
                NewRun(
                    id=run_id,
                    planner_model="run/model",
                    writer_model="run/model",
                    genre_name="Noir",
                    genre_context_name="Noir",
                    genre_guidance={},
                    story_prompt="A prompt.",
                    settings=workspace.config.run_defaults,
                    previous_story=PreviousStory(title, ("One.",)),
                ),
                make_steps(workspace),
            )
        # back to how a version 11 database stored them: no published_at, no run_id
        with sqlite3.connect(repo.path) as conn:
            _drop_round_settings(conn)
            conn.execute("ALTER TABLE revision_rounds DROP COLUMN provider")
            conn.execute("ALTER TABLE step_versions DROP COLUMN provider")
            conn.execute("ALTER TABLE revision_rounds DROP COLUMN max_tokens")
            conn.execute("ALTER TABLE revision_rounds DROP COLUMN reasoning")
            conn.execute("ALTER TABLE runs DROP COLUMN custom_title")
            conn.execute("ALTER TABLE runs DROP COLUMN written_at")
            conn.execute("ALTER TABLE step_versions DROP COLUMN restored_from")
            conn.execute("ALTER TABLE step_versions DROP COLUMN editor_json")
            conn.execute("ALTER TABLE step_versions DROP COLUMN proposals")
            conn.execute("ALTER TABLE step_versions DROP COLUMN text_at")
            conn.execute("ALTER TABLE runs DROP COLUMN published_at")
            conn.execute(
                "UPDATE runs SET previous_story_json = json_remove(previous_story_json, '$.run_id')"
            )
            conn.execute("ALTER TABLE revision_edits DROP COLUMN comment")
            conn.execute("ALTER TABLE steps DROP COLUMN review_from")
            conn.execute("ALTER TABLE steps DROP COLUMN editor_json")
            conn.execute("ALTER TABLE steps DROP COLUMN accepting")
            _undo_schema_25(conn)
            conn.execute("PRAGMA user_version = 11")

        migrated = Repository(repo.path)
        sequel, orphan = migrated.get_run("sequel"), migrated.get_run("orphan")
        assert sequel is not None and sequel.previous_story is not None
        assert orphan is not None and orphan.previous_story is not None
        # the latest earlier run with its title
        assert sequel.previous_story.run_id == "first"
        assert orphan.previous_story.run_id is None
        assert sequel.published_at is None

    def test_migration_dates_copies_by_their_original_and_versions_by_their_text(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        repo.add_version("run1", 1, source="writer", model_id="m", output="Plan.")
        repo.add_feedback("run1", 1, model_id="m", feedback="More.", prompt="More.")
        repo.copy_run("run1", "copy")
        repo.copy_run("copy", "copy2")
        repo.copy_run("run1", "orphan")
        repo.delete_run("run1")
        repo.copy_run("copy2", "copy3")  # its original kept: the earliest still here
        # back to how a version 12 database stored them
        with sqlite3.connect(repo.path) as conn:
            _drop_round_settings(conn)
            conn.execute("ALTER TABLE revision_rounds DROP COLUMN provider")
            conn.execute("ALTER TABLE step_versions DROP COLUMN provider")
            conn.execute("ALTER TABLE revision_rounds DROP COLUMN max_tokens")
            conn.execute("ALTER TABLE revision_rounds DROP COLUMN reasoning")
            conn.execute("ALTER TABLE runs DROP COLUMN custom_title")
            conn.execute("ALTER TABLE runs DROP COLUMN written_at")
            conn.execute("ALTER TABLE step_versions DROP COLUMN restored_from")
            conn.execute("ALTER TABLE step_versions DROP COLUMN editor_json")
            conn.execute("ALTER TABLE step_versions DROP COLUMN proposals")
            conn.execute("ALTER TABLE step_versions DROP COLUMN text_at")
            conn.execute("ALTER TABLE revision_edits DROP COLUMN comment")
            conn.execute("ALTER TABLE steps DROP COLUMN review_from")
            conn.execute("ALTER TABLE steps DROP COLUMN editor_json")
            conn.execute("ALTER TABLE steps DROP COLUMN accepting")
            _undo_schema_25(conn)
            conn.execute("PRAGMA user_version = 12")
            created = dict(conn.execute("SELECT id, created_at FROM runs").fetchall())

        migrated = Repository(repo.path)
        written = {r.id: r.written_at for r in migrated.list_runs()}
        assert written["copy"] is None and written["orphan"] is None  # their original's gone
        assert written["copy2"] == written["copy3"] == datetime.fromisoformat(created["copy"])
        copy = migrated.get_run("copy")
        assert copy is not None and copy.edited_at is not None  # its writer's version
        with sqlite3.connect(repo.path) as conn:
            pending = conn.execute(
                "SELECT text_at FROM step_versions WHERE run_id = 'copy' AND source = 'feedback'"
            ).fetchone()
        assert pending == (None,)


def _drop_round_settings(conn: sqlite3.Connection) -> None:
    """Back to a version 21 database: rounds with no temperature, min_p or redo_of; no lore."""
    for column in ("temperature", "min_p", "redo_of"):
        conn.execute(f"ALTER TABLE revision_rounds DROP COLUMN {column}")
    conn.execute("DROP TABLE run_lore")


def _pending_editor_pass(
    conn: sqlite3.Connection, step_index: int, proposals: list[dict[str, str]] | None
) -> None:
    """An editor pass in review as a version 21 database kept it: a version with no text."""
    conn.execute(
        """INSERT INTO step_versions (run_id, step_index, version, source, model_id, feedback,
            created_at, proposals, editor_json)
        VALUES ('run1', ?, 2, 'editor', 'ed/model', 'Redo these.', '2026-01-01T00:00:00+00:00',
            ?, '{"settings": {"reasoning": "high", "max_tokens": 900, "temperature": 0.4,
                "min_p": 0.2}}')""",
        (
            step_index,
            None
            if proposals is None
            else json.dumps([{**p, "status": "proposed"} for p in proposals]),
        ),
    )
    conn.execute(
        "UPDATE steps SET accepting = 1 WHERE run_id = 'run1' AND step_index = ?", (step_index,)
    )


class TestEditorPassesInReviewBecomeRounds:
    def test_one_awaiting_a_decision_is_a_ready_round(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        repo.add_version("run1", 3, source="writer", model_id="m", output="One two.")
        repo.set_step_status("run1", 3, "review")
        with sqlite3.connect(repo.path) as conn:
            _drop_round_settings(conn)
            _pending_editor_pass(
                conn,
                3,
                [
                    {"find": "One", "replace": "Uno", "reason": "Spanish."},
                    {"find": "two", "replace": "dos", "reason": "Spanish."},
                ],
            )
            _undo_schema_25(conn)
            conn.execute("PRAGMA user_version = 21")

        migrated = Repository(repo.path)
        (current,) = migrated.get_rounds("run1")
        assert (current.kind, current.status, current.model_id, current.targets) == (
            "editor",
            "ready",
            "ed/model",
            [3],
        )
        assert (current.reasoning, current.max_tokens, current.request) == (
            "high",
            900,
            "Redo these.",
        )
        assert (current.temperature, current.min_p) == (0.4, 0.2)  # for Ask again
        assert [(e.number, e.step_index, e.edit.replace) for e in current.edits] == [
            (1, 3, "Uno"),
            (2, 3, "dos"),
        ]
        chapter = migrated.get_steps("run1")[2]
        assert [v.source for v in chapter.versions] == ["writer"]  # the pass is the round's
        assert chapter.accepting  # still accepted once it's decided

    def test_one_the_editor_hadnt_finished_is_failed(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        repo.add_version("run1", 3, source="writer", model_id="m", output="One two.")
        repo.set_step_status("run1", 3, "review")
        with sqlite3.connect(repo.path) as conn:
            _drop_round_settings(conn)
            _pending_editor_pass(conn, 3, None)
            _undo_schema_25(conn)
            conn.execute("PRAGMA user_version = 21")

        migrated = Repository(repo.path)
        (current,) = migrated.get_rounds("run1")
        assert current.status == "failed" and current.error is not None
        chapter = migrated.get_steps("run1")[2]
        assert chapter.pending is None and not chapter.accepting


class TestChapterTitles:
    def test_title_survives_versions_promotion_edits_and_restore(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        repo.add_version(
            "run1",
            3,
            source="writer",
            model_id="run/model",
            output="Prose.",
            chapter_title="The Rain",
        )
        repo.promote_step("run1", 3, output="Prose.")
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.display_title) == ("The Rain", "The Rain")

        # a manual prose edit keeps the title unless it says otherwise
        repo.edit_step("run1", 3, output="Edited prose.")
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.versions[-1].chapter_title) == (
            "The Rain",
            "The Rain",
        )
        repo.edit_step("run1", 3, output="Another edit.", chapter_title="A New Title")
        assert repo.get_steps("run1")[2].chapter_title == "A New Title"
        repo.edit_step("run1", 3, output="Untitled now.", chapter_title=None)
        assert repo.get_steps("run1")[2].chapter_title is None

        # restoring a version in review shows its own title until Accept promotes it
        repo.review_step("run1", 3)
        repo.restore_version(
            "run1", 3, 1, model_id="run/model", settings=repo.get_steps("run1")[2].step.settings
        )
        restored = repo.get_steps("run1")[2]
        assert (restored.versions[-1].chapter_title, restored.display_title) == (
            "The Rain",
            "The Rain",
        )
        repo.promote_step("run1", 3, output=restored.output or "", chapter_title="The Rain")
        assert repo.get_steps("run1")[2].chapter_title == "The Rain"

    def test_set_chapter_title_is_metadata_without_a_version(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        repo.add_version("run1", 3, source="writer", model_id="run/model", output="Prose.")
        repo.promote_step("run1", 3, output="Prose.")
        repo.set_chapter_title("run1", 3, "  The   Rain  ")
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.versions[-1].chapter_title) == (
            "The Rain",
            "The Rain",
        )
        assert len(chapter.versions) == 1 and chapter.attempts == 1
        repo.set_chapter_title("run1", 3, None)
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.versions[-1].chapter_title) == (None, None)
        with pytest.raises(ValueError, match="isn't a completed step"):
            repo.set_chapter_title("run1", 4, "Too soon")

    def test_feedback_copies_the_current_title(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        repo.add_version(
            "run1", 3, source="writer", model_id="run/model", output="Prose.", chapter_title="Rain"
        )
        repo.promote_step("run1", 3, output="Prose.")
        repo.add_feedback(
            "run1", 3, model_id="run/model", feedback="Darker.", prompt="Revise it: Darker."
        )
        chapter = repo.get_steps("run1")[2]
        assert chapter.pending_feedback is not None
        assert chapter.pending_feedback.chapter_title == "Rain"
        repo.fill_version(
            "run1", 3, chapter.pending_feedback.version, output="Revised.", chapter_title="Rain"
        )
        assert repo.get_steps("run1")[2].versions[-1].chapter_title == "Rain"

    def test_copy_keeps_titles_and_fork_clears_steps_after_it(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        for index in (3, 4, 5):
            repo.add_version(
                "run1",
                index,
                source="writer",
                model_id="run/model",
                output=f"Chapter {index}.",
                chapter_title=f"Title {index}",
            )
            repo.promote_step("run1", index, output=f"Chapter {index}.")
        repo.copy_run("run1", "copy")
        assert [r.chapter_title for r in repo.get_steps("copy")[2:]] == [
            "Title 3",
            "Title 4",
            "Title 5",
        ]
        repo.fork_run("run1", "fork", 3)
        assert [r.chapter_title for r in repo.get_steps("fork")[2:]] == ["Title 3", None, None]


def test_previous_story_round_trips_chapter_titles(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    previous = PreviousStory(
        "The Last Witness", ("One.", "Two."), chapter_titles=("The Rain", None)
    )
    repo.create_run(
        NewRun(
            id="run2",
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance={},
            story_prompt="A prompt.",
            settings=workspace.config.run_defaults,
            previous_story=previous,
        ),
        make_steps(workspace),
    )
    sequel = repo.get_run("run2")
    assert sequel is not None and sequel.previous_story == previous
