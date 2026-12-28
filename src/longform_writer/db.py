"""SQLite persistence for runs and their steps."""

import json
import logging
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, cast

from longform_writer.chapters import normalize_title
from longform_writer.config import GenerationSettings
from longform_writer.domain import (
    EditorSettings,
    EditStatus,
    Finalise,
    Genre,
    GlossaryTerm,
    Lore,
    NewRun,
    PendingSettingLore,
    PlannedStep,
    PreviousStory,
    ProposedEdit,
    RevisionEdit,
    RevisionRound,
    RoundKind,
    RoundStatus,
    RunMode,
    RunRecord,
    RunStatus,
    Setting,
    SettingAddition,
    SettingLoreEdit,
    StepEdit,
    StepKind,
    StepRecord,
    StepSettings,
    StepStatus,
    StepVersion,
    TimingRow,
    Usage,
    VersionSource,
)
from longform_writer.export import title_of

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence
    from pathlib import Path

    from longform_writer.config import EditorStyle, ReasoningEffort
    from longform_writer.telemetry import RequestTelemetry

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 31

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    writer_model TEXT NOT NULL,
    genre_name TEXT NOT NULL,
    story_prompt TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    retryable INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    finished_at TEXT,
    title TEXT,
    teaser TEXT,
    background TEXT NOT NULL DEFAULT '',
    synopsis TEXT,
    author_notes TEXT,
    mode TEXT NOT NULL DEFAULT 'one-shot',
    editor_json TEXT,
    planner_model TEXT NOT NULL DEFAULT '',
    previous_story_json TEXT,
    copied_from TEXT,
    published_at TEXT,
    written_at TEXT,
    custom_title TEXT,
    genre_id TEXT,
    genre_context_name TEXT NOT NULL DEFAULT ''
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
    cache_read_tokens INTEGER,
    rewrite INTEGER NOT NULL DEFAULT 0,
    review_from INTEGER,
    editor_json TEXT,
    accepting INTEGER NOT NULL DEFAULT 0,
    chapter_title TEXT,
    review_required INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, step_index)
);
CREATE TABLE IF NOT EXISTS step_versions (
    run_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    version INTEGER NOT NULL,
    source TEXT NOT NULL,
    model_id TEXT NOT NULL,
    feedback TEXT,
    prompt TEXT,
    output TEXT,
    edits TEXT NOT NULL DEFAULT '[]',
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    created_at TEXT NOT NULL,
    text_at TEXT,
    proposals TEXT,
    editor_json TEXT,
    restored_from INTEGER,
    provider TEXT,
    chapter_title TEXT,
    PRIMARY KEY (run_id, step_index, version),
    FOREIGN KEY (run_id, step_index) REFERENCES steps(run_id, step_index) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS revision_rounds (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    round INTEGER NOT NULL,
    kind TEXT NOT NULL,
    model_id TEXT NOT NULL,
    request TEXT,
    reply TEXT,
    status TEXT NOT NULL,
    error TEXT,
    retryable INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    created_at TEXT NOT NULL,
    applied_at TEXT,
    reopened_from INTEGER,
    targets TEXT,
    reasoning TEXT,
    max_tokens INTEGER,
    provider TEXT,
    temperature REAL,
    min_p REAL,
    redo_of INTEGER,
    editor_style TEXT,
    PRIMARY KEY (run_id, round)
);
CREATE TABLE IF NOT EXISTS revision_edits (
    run_id TEXT NOT NULL,
    round INTEGER NOT NULL,
    number INTEGER NOT NULL,
    step_index INTEGER NOT NULL,
    find TEXT NOT NULL,
    replace TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'proposed',
    comment TEXT,
    title INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, round, number),
    FOREIGN KEY (run_id, round) REFERENCES revision_rounds(run_id, round) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS run_guidance (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    prompt_name TEXT NOT NULL,
    guidance TEXT NOT NULL,
    PRIMARY KEY (run_id, prompt_name)
);
CREATE TABLE IF NOT EXISTS genres (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    context_name TEXT NOT NULL,
    background TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS genre_guidance (
    genre_id TEXT NOT NULL REFERENCES genres(id) ON DELETE CASCADE,
    prompt_name TEXT NOT NULL,
    guidance TEXT NOT NULL,
    PRIMARY KEY (genre_id, prompt_name)
);
CREATE TABLE IF NOT EXISTS run_lore (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    lore_json TEXT NOT NULL,
    setting_id TEXT,
    adds_to_setting INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS lore_settings (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    folder TEXT NOT NULL DEFAULT '',
    glossary TEXT,
    canon TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    conversation TEXT,
    step_index INTEGER,
    round INTEGER,
    purpose TEXT,
    attempt INTEGER,
    model_id TEXT NOT NULL,
    session_id TEXT,
    settings_json TEXT NOT NULL,
    message_count INTEGER NOT NULL,
    request_chars INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    status TEXT NOT NULL,
    error_type TEXT,
    error TEXT,
    http_status INTEGER,
    error_body_json TEXT,
    response_model TEXT,
    provider TEXT,
    generation_id TEXT,
    finish_reason TEXT,
    native_finish_reason TEXT,
    service_tier TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_write_tokens INTEGER,
    reasoning_tokens INTEGER,
    cost REAL,
    upstream_cost REAL,
    is_byok INTEGER,
    usage_json TEXT,
    provider_details_json TEXT,
    response_json TEXT,
    words INTEGER
);
CREATE INDEX IF NOT EXISTS runs_created_at ON runs(created_at);
CREATE INDEX IF NOT EXISTS model_requests_run ON model_requests(run_id, step_index);
"""


# Schema version -> statements upgrading the previous version to it. `_SCHEMA` always
# describes the latest version: when adding a migration, update it to match (the
# tests check a migrated database ends up identical to a fresh one). A new table must be
# created by its migration too (IF NOT EXISTS), since `_SCHEMA` only runs after all of
# them: later migrations may alter or read it.
_MIGRATIONS = {
    2: ["ALTER TABLE steps ADD COLUMN notes TEXT NOT NULL DEFAULT '[]'"],
    3: ["ALTER TABLE runs ADD COLUMN title TEXT", "ALTER TABLE runs ADD COLUMN teaser TEXT"],
    4: [
        "ALTER TABLE runs ADD COLUMN background TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE runs ADD COLUMN synopsis TEXT",
        "ALTER TABLE runs ADD COLUMN author_notes TEXT",
    ],
    # new tables are created here as first added, not left to `_SCHEMA`, so that later
    # migrations can use them
    5: [
        "ALTER TABLE runs ADD COLUMN mode TEXT NOT NULL DEFAULT 'one-shot'",
        "ALTER TABLE runs ADD COLUMN editor_json TEXT",
        "ALTER TABLE steps ADD COLUMN cache_read_tokens INTEGER",
        """CREATE TABLE IF NOT EXISTS step_versions (
            run_id TEXT NOT NULL,
            step_index INTEGER NOT NULL,
            version INTEGER NOT NULL,
            source TEXT NOT NULL,
            model_id TEXT NOT NULL,
            feedback TEXT,
            prompt TEXT,
            output TEXT,
            edits TEXT NOT NULL DEFAULT '[]',
            input_tokens INTEGER,
            output_tokens INTEGER,
            cache_read_tokens INTEGER,
            created_at TEXT NOT NULL,
            PRIMARY KEY (run_id, step_index, version),
            FOREIGN KEY (run_id, step_index) REFERENCES steps(run_id, step_index)
                ON DELETE CASCADE
        )""",
    ],
    6: [
        "ALTER TABLE steps ADD COLUMN rewrite INTEGER NOT NULL DEFAULT 0",
        """CREATE TABLE IF NOT EXISTS revision_rounds (
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            round INTEGER NOT NULL,
            kind TEXT NOT NULL,
            model_id TEXT NOT NULL,
            request TEXT,
            reply TEXT,
            status TEXT NOT NULL,
            error TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cache_read_tokens INTEGER,
            created_at TEXT NOT NULL,
            PRIMARY KEY (run_id, round)
        )""",
        """CREATE TABLE IF NOT EXISTS revision_edits (
            run_id TEXT NOT NULL,
            round INTEGER NOT NULL,
            number INTEGER NOT NULL,
            step_index INTEGER NOT NULL,
            find TEXT NOT NULL,
            replace TEXT NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'proposed',
            PRIMARY KEY (run_id, round, number),
            FOREIGN KEY (run_id, round) REFERENCES revision_rounds(run_id, round)
                ON DELETE CASCADE
        )""",
    ],
    7: [
        "ALTER TABLE revision_rounds ADD COLUMN applied_at TEXT",
        "ALTER TABLE revision_rounds ADD COLUMN reopened_from INTEGER",
        # rounds decided before now: only one round is open at a time, so a round's edits
        # were applied at the first revision/editor version after it, in a chapter it changed
        """UPDATE revision_rounds SET applied_at = (
            SELECT MIN(v.created_at) FROM step_versions v
            JOIN revision_edits e ON e.run_id = v.run_id AND e.step_index = v.step_index
            WHERE e.run_id = revision_rounds.run_id AND e.round = revision_rounds.round
                AND e.status = 'applied' AND v.source IN ('revision', 'editor')
                AND v.created_at > revision_rounds.created_at
        ) WHERE status = 'done'""",
    ],
    8: [
        # one default model for every step became a planner and a writer default
        "ALTER TABLE runs RENAME COLUMN default_model TO writer_model",
        "ALTER TABLE runs ADD COLUMN planner_model TEXT NOT NULL DEFAULT ''",
        "UPDATE runs SET planner_model = writer_model",
    ],
    9: ["ALTER TABLE runs ADD COLUMN previous_story_json TEXT"],
    10: ["ALTER TABLE runs ADD COLUMN copied_from TEXT"],
    11: ["ALTER TABLE revision_rounds ADD COLUMN targets TEXT"],
    12: [
        "ALTER TABLE runs ADD COLUMN published_at TEXT",
        # sequels from before a previous story named its run: the latest earlier run with its
        # title, if there is one
        """UPDATE runs SET previous_story_json = json_set(previous_story_json, '$.run_id', (
            SELECT p.id FROM runs p
            WHERE p.title = json_extract(runs.previous_story_json, '$.title')
                AND p.created_at < runs.created_at
            ORDER BY p.created_at DESC LIMIT 1
        )) WHERE previous_story_json IS NOT NULL
            AND json_type(previous_story_json, '$.run_id') IS NULL""",
    ],
    13: [
        # when a story was first started, for a copy: the earliest run it was copied from
        # that's still kept
        "ALTER TABLE runs ADD COLUMN written_at TEXT",
        """WITH RECURSIVE chain(id, source) AS (
            SELECT id, copied_from FROM runs WHERE copied_from IS NOT NULL
            UNION
            SELECT chain.id, r.copied_from FROM chain JOIN runs r ON r.id = chain.source
                WHERE r.copied_from IS NOT NULL
        )
        UPDATE runs SET written_at = (
            SELECT MIN(r.created_at) FROM chain JOIN runs r ON r.id = chain.source
            WHERE chain.id = runs.id
        ) WHERE copied_from IS NOT NULL""",
        # when a version got its text: a revision's comes after its feedback was saved
        "ALTER TABLE step_versions ADD COLUMN text_at TEXT",
        "UPDATE step_versions SET text_at = created_at WHERE output IS NOT NULL",
    ],
    # the author's comment on an edit sent back to be redone
    14: ["ALTER TABLE revision_edits ADD COLUMN comment TEXT"],
    # a written step's latest version when it was put back in review, for Cancel
    15: ["ALTER TABLE steps ADD COLUMN review_from INTEGER"],
    # an editor pass asked for in review: the chapter's editor, whether it's then accepted,
    # and the edits it proposed (with what became of them)
    16: [
        "ALTER TABLE steps ADD COLUMN editor_json TEXT",
        "ALTER TABLE steps ADD COLUMN accepting INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE step_versions ADD COLUMN proposals TEXT",
    ],
    # an editor pass's own editor (e.g. Run editor's, for that pass only)
    17: ["ALTER TABLE step_versions ADD COLUMN editor_json TEXT"],
    # the user's own title for the story, apart from Finalise's
    18: ["ALTER TABLE runs ADD COLUMN custom_title TEXT"],
    # the version a restore in review brought back
    19: ["ALTER TABLE step_versions ADD COLUMN restored_from INTEGER"],
    # a Revise round's own reasoning effort and max_tokens, chosen for it
    20: [
        "ALTER TABLE revision_rounds ADD COLUMN reasoning TEXT",
        "ALTER TABLE revision_rounds ADD COLUMN max_tokens INTEGER",
    ],
    # the provider OpenRouter routed a version's (or round's) requests to
    21: [
        "ALTER TABLE step_versions ADD COLUMN provider TEXT",
        "ALTER TABLE revision_rounds ADD COLUMN provider TEXT",
    ],
    # a round's own temperature and min_p, and the round an editor pass redoes edits of; an
    # editor pass asked for in review, not decided yet, becomes a round of its own (as every
    # editor pass now is), its edits to decide on there. One the editor hadn't finished is
    # failed, as the app stopping fails a round: Accept or Run editor asks again
    22: [
        "ALTER TABLE revision_rounds ADD COLUMN temperature REAL",
        "ALTER TABLE revision_rounds ADD COLUMN min_p REAL",
        "ALTER TABLE revision_rounds ADD COLUMN redo_of INTEGER",
        # its usage stays the step's, where it was counted
        """INSERT INTO revision_rounds (run_id, round, kind, model_id, request, status, error,
            created_at, targets, reasoning, max_tokens, provider, temperature, min_p)
        SELECT v.run_id,
            (SELECT COALESCE(MAX(r.round), 0) + 1 FROM revision_rounds r
                WHERE r.run_id = v.run_id),
            'editor', v.model_id, v.feedback,
            CASE WHEN v.proposals IS NULL THEN 'failed' ELSE 'ready' END,
            CASE WHEN v.proposals IS NULL
                THEN 'interrupted: the app was upgraded while it was running' END,
            v.created_at, json_array(v.step_index),
            json_extract(v.editor_json, '$.settings.reasoning'),
            json_extract(v.editor_json, '$.settings.max_tokens'), v.provider,
            json_extract(v.editor_json, '$.settings.temperature'),
            json_extract(v.editor_json, '$.settings.min_p')
        FROM step_versions v WHERE v.source = 'editor' AND v.output IS NULL""",
        """INSERT INTO revision_edits (run_id, round, number, step_index, find, replace, reason)
        SELECT v.run_id,
            (SELECT MAX(r.round) FROM revision_rounds r WHERE r.run_id = v.run_id),
            p.key + 1, v.step_index, json_extract(p.value, '$.find'),
            json_extract(p.value, '$.replace'), json_extract(p.value, '$.reason')
        FROM step_versions v, json_each(v.proposals) p
        WHERE v.source = 'editor' AND v.output IS NULL AND v.proposals IS NOT NULL""",
        # a ready round with nothing proposed has nothing to decide
        """UPDATE revision_rounds SET status = 'done' WHERE status = 'ready'
            AND NOT EXISTS (SELECT 1 FROM revision_edits e
                WHERE e.run_id = revision_rounds.run_id AND e.round = revision_rounds.round)""",
        """UPDATE steps SET accepting = 0 WHERE accepting = 1 AND NOT EXISTS (
            SELECT 1 FROM step_versions v
            WHERE v.run_id = steps.run_id AND v.step_index = steps.step_index
                AND v.source = 'editor' AND v.output IS NULL AND v.proposals IS NOT NULL
                AND json_array_length(v.proposals) > 0)""",
        "DELETE FROM step_versions WHERE source = 'editor' AND output IS NULL",
    ],
    # a setting's lore, snapshotted from its folder: a table of its own, so listing runs
    # doesn't read it
    23: [
        """CREATE TABLE IF NOT EXISTS run_lore (
            run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
            lore_json TEXT NOT NULL
        )"""
    ],
    # telemetry: a row per model request (`telemetry.RequestTelemetry`). Not a run's data
    # (not in `_RUN_TABLES`, no foreign key): it outlives a deleted run, and isn't copied
    24: [
        """CREATE TABLE IF NOT EXISTS model_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT,
            conversation TEXT,
            step_index INTEGER,
            round INTEGER,
            purpose TEXT,
            attempt INTEGER,
            model_id TEXT NOT NULL,
            session_id TEXT,
            settings_json TEXT NOT NULL,
            message_count INTEGER NOT NULL,
            request_chars INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL,
            duration_ms INTEGER NOT NULL,
            status TEXT NOT NULL,
            error_type TEXT,
            error TEXT,
            http_status INTEGER,
            error_body_json TEXT,
            response_model TEXT,
            provider TEXT,
            generation_id TEXT,
            finish_reason TEXT,
            native_finish_reason TEXT,
            service_tier TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cache_read_tokens INTEGER,
            cache_write_tokens INTEGER,
            reasoning_tokens INTEGER,
            cost REAL,
            upstream_cost REAL,
            is_byok INTEGER,
            usage_json TEXT,
            provider_details_json TEXT,
            response_json TEXT
        )""",
        "CREATE INDEX IF NOT EXISTS model_requests_run ON model_requests(run_id, step_index)",
    ],
    # genres moved from genres.yaml into the database, which starts with none. A run keeps
    # its genre's id (none for older runs) and context name (the name its prompts were given),
    # and its guidance moves into a table of its own
    25: [
        "ALTER TABLE runs ADD COLUMN genre_id TEXT",
        "ALTER TABLE runs ADD COLUMN genre_context_name TEXT NOT NULL DEFAULT ''",
        "UPDATE runs SET genre_context_name = genre_name",
        """CREATE TABLE IF NOT EXISTS run_guidance (
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            prompt_name TEXT NOT NULL,
            guidance TEXT NOT NULL,
            PRIMARY KEY (run_id, prompt_name)
        )""",
        """INSERT INTO run_guidance (run_id, prompt_name, guidance)
        SELECT runs.id, j.key, j.value FROM runs, json_each(runs.genre_json) AS j
        ORDER BY runs.id, j.id""",
        "ALTER TABLE runs DROP COLUMN genre_json",
        """CREATE TABLE IF NOT EXISTS genres (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            context_name TEXT NOT NULL,
            background TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS genre_guidance (
            genre_id TEXT NOT NULL REFERENCES genres(id) ON DELETE CASCADE,
            prompt_name TEXT NOT NULL,
            guidance TEXT NOT NULL,
            PRIMARY KEY (genre_id, prompt_name)
        )""",
    ],
    # settings (the Lore tab) in place of config.yaml's `lore` list. A run's lore records
    # the setting it was read from (none for older runs), and whether its setting lore is
    # read by the setting's new stories
    26: [
        "ALTER TABLE run_lore ADD COLUMN setting_id TEXT",
        "ALTER TABLE run_lore ADD COLUMN adds_to_setting INTEGER NOT NULL DEFAULT 1",
        """CREATE TABLE IF NOT EXISTS lore_settings (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            folder TEXT NOT NULL DEFAULT '',
            glossary TEXT,
            canon TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""",
    ],
    # a chapter request's target word count (`RequestTag.words`); the rows before it get the
    # chapter's current one, which is the count they were written with unless it changed since
    27: [
        "ALTER TABLE model_requests ADD COLUMN words INTEGER",
        """UPDATE model_requests SET words = (
            SELECT COALESCE(
                json_extract(s.settings_json, '$.words_per_chapter'),
                json_extract(r.settings_json, '$.words_per_chapter')
            )
            FROM steps s JOIN runs r ON r.id = s.run_id
            WHERE s.run_id = model_requests.run_id AND s.step_index = model_requests.step_index
                AND s.kind = 'chapter'
        ) WHERE conversation = 'story'""",
    ],
    # an editor pass's style (NULL: each chapter's editor's own)
    28: ["ALTER TABLE revision_rounds ADD COLUMN editor_style TEXT"],
    # a step that pauses for review in every run mode, every time (an attached story's
    # Setting lore, curated in the Lore tab before it becomes an addition)
    29: ["ALTER TABLE steps ADD COLUMN review_required INTEGER NOT NULL DEFAULT 0"],
    # chapter titles apart from prose, and retryable HTTP failures
    30: [
        "ALTER TABLE steps ADD COLUMN chapter_title TEXT",
        "ALTER TABLE step_versions ADD COLUMN chapter_title TEXT",
        "ALTER TABLE runs ADD COLUMN retryable INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE revision_rounds ADD COLUMN retryable INTEGER NOT NULL DEFAULT 0",
    ],
    # a proposed edit may retitle a chapter (`StepEdit.title`)
    31: [
        "ALTER TABLE revision_edits ADD COLUMN title INTEGER NOT NULL DEFAULT 0",
        # a backfilled title was saved on a chapter's latest version only: give it to its
        # untitled ones too, as `set_chapter_title` now does, so Restore keeps it. Only where
        # no version has a title (a writer's or one typed in, whose history this would blur)
        """UPDATE step_versions SET chapter_title = (
            SELECT s.chapter_title FROM steps s
            WHERE s.run_id = step_versions.run_id AND s.step_index = step_versions.step_index)
        WHERE chapter_title IS NULL AND EXISTS (
            SELECT 1 FROM steps s
            WHERE s.run_id = step_versions.run_id AND s.step_index = step_versions.step_index
                AND s.kind = 'chapter' AND s.chapter_title IS NOT NULL)
        AND NOT EXISTS (
            SELECT 1 FROM step_versions v
            WHERE v.run_id = step_versions.run_id AND v.step_index = step_versions.step_index
                AND v.chapter_title IS NOT NULL
                AND v.version <> (SELECT MAX(version) FROM step_versions w
                    WHERE w.run_id = v.run_id AND w.step_index = v.step_index))""",
    ],
}

# a step's latest draft text (mirrors `StepRecord.latest_text` for versions with text)
_LATEST_TEXT = """(
    SELECT v.output FROM step_versions v
    WHERE v.run_id = steps.run_id AND v.step_index = steps.step_index
        AND v.output IS NOT NULL
    ORDER BY v.version DESC LIMIT 1
)"""

_RUN_SELECT = """
SELECT runs.*,
    (SELECT COUNT(*) FROM steps WHERE steps.run_id = runs.id AND steps.status = 'done')
        AS steps_done,
    (SELECT COUNT(*) FROM steps WHERE steps.run_id = runs.id) AS steps_total,
    (SELECT MAX(v.text_at) FROM step_versions v WHERE v.run_id = runs.id) AS edited_at,
    (SELECT json_group_object(prompt_name, guidance) FROM (
        SELECT prompt_name, guidance FROM run_guidance g WHERE g.run_id = runs.id ORDER BY g.rowid
    )) AS guidance
FROM runs
"""

# a genre's guidance as an object, in the order it was saved
_GENRE_SELECT = """
SELECT genres.*,
    (SELECT json_group_object(prompt_name, guidance) FROM (
        SELECT prompt_name, guidance FROM genre_guidance g
        WHERE g.genre_id = genres.id ORDER BY g.rowid
    )) AS guidance
FROM genres
"""

# every table holding a run's data, and the column naming the run: `copy_run` copies them all
_RUN_TABLES = (
    ("runs", "id"),
    ("steps", "run_id"),
    ("step_versions", "run_id"),
    ("revision_rounds", "run_id"),
    ("revision_edits", "run_id"),
    ("run_guidance", "run_id"),
    ("run_lore", "run_id"),
)

_NO_USAGE = Usage()


class _KeepTitle(Enum):
    """Omitted `chapter_title`: keep the step's current title (an explicit None clears it)."""

    KEEP = "keep"


_KEEP_TITLE = _KeepTitle.KEEP
type TitleChoice = str | None | _KeepTitle
# the model_id of versions the user wrote (`manual`)
MANUAL_MODEL_ID = "you"

_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})


def _now() -> datetime:
    return datetime.now(UTC)


def backup_path(path: Path, version: int) -> Path:
    """Where a database at schema `version` is backed up before an upgrade."""
    return path.with_name(f"{path.stem}.v{version}.bak{path.suffix}")


def _backup(path: Path, version: int) -> Path:
    """
    Copy the database at schema `version` to `backup_path`, replacing any copy there.

    Called holding the migration's write lock, before it has changed anything, so the copy
    is the database as it was. It reads through a connection of its own: SQLite can't back
    up from one in a write transaction, and in WAL mode a reader doesn't wait for the lock.
    """
    target = backup_path(path, version)
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
    logger.info("Backed up %s (schema version %d) to %s before upgrading it", path, version, target)
    return target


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
        """
        Create or upgrade the schema in one transaction, so a failure changes nothing.

        An existing database is backed up beside it before it's upgraded (`_backup`), since
        an older app refuses it once it has the newer schema. The copy is taken holding the
        write lock, so nothing can be written in between.
        """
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
                if not is_new and version < SCHEMA_VERSION:
                    _backup(self.path, version)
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
                """INSERT INTO runs (id, created_at, updated_at, planner_model, writer_model,
                    genre_id, genre_name, genre_context_name, story_prompt, background,
                    settings_json, mode, editor_json, previous_story_json, custom_title, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')""",
                (
                    run.id,
                    now,
                    now,
                    run.planner_model,
                    run.writer_model,
                    run.genre_id,
                    run.genre_name,
                    run.genre_context_name,
                    run.story_prompt,
                    run.background,
                    run.settings.model_dump_json(),
                    run.mode,
                    json.dumps(asdict(run.editor)) if run.editor else None,
                    _previous_story_json(run.previous_story) if run.previous_story else None,
                    run.custom_title,
                ),
            )
            conn.executemany(
                "INSERT INTO run_guidance (run_id, prompt_name, guidance) VALUES (?, ?, ?)",
                [(run.id, name, text) for name, text in run.genre_guidance.items()],
            )
            if run.lore is not None:
                conn.execute(
                    "INSERT INTO run_lore (run_id, lore_json, setting_id) VALUES (?, ?, ?)",
                    (
                        run.id,
                        json.dumps(asdict(run.lore), ensure_ascii=False),
                        run.lore.setting_id,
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

    def copy_run(self, run_id: str, new_id: str) -> None:
        """
        Copy a run as `new_id`: its steps, versions and revision rounds, as they are now.

        The copy is created now, so it lists first, and records which run it came from.
        """
        with self._connect() as conn:
            _copy_run(conn, run_id, new_id)

    def fork_run(self, run_id: str, new_id: str, step_index: int) -> None:
        """
        Copy a run as `new_id` to carry on, interactively, from one of its done steps.

        The steps before it are kept as they are. It waits for review with its text as it
        is (its versions kept), and the steps after it are cleared to be written again, with
        the run's Finalise if one of them made it. The copy starts with no revision rounds:
        they were about the story as it was.
        """
        with self._connect() as conn:
            _copy_run(conn, run_id, new_id)
            conn.execute("DELETE FROM revision_rounds WHERE run_id = ?", (new_id,))
            conn.execute(
                "DELETE FROM step_versions WHERE run_id = ? AND step_index > ?",
                (new_id, step_index),
            )
            conn.execute(
                """UPDATE steps SET status = 'pending', output = NULL, attempts = 0,
                    input_tokens = NULL, output_tokens = NULL, cache_read_tokens = NULL,
                    started_at = NULL, finished_at = NULL, notes = '[]', rewrite = 0,
                    editor_json = NULL, accepting = 0, chapter_title = NULL
                WHERE run_id = ? AND step_index > ?""",
                (new_id, step_index),
            )
            # its setting lore, written again, is its own: it adds to the setting as the
            # original's does (or doesn't)
            conn.execute(
                """UPDATE run_lore SET adds_to_setting = (
                    SELECT adds_to_setting FROM run_lore WHERE run_id = ?)
                WHERE run_id = ? AND EXISTS (
                    SELECT 1 FROM steps WHERE run_id = ? AND kind = 'setting_lore'
                    AND step_index > ?)""",
                (run_id, new_id, new_id, step_index),
            )
            _keep_baseline(conn, new_id, step_index)
            _review(conn, new_id, step_index, rewrite=False)
            # a Finalise still to be written again takes its title and summary with it
            redone = conn.execute(
                "SELECT 1 FROM steps WHERE run_id = ? AND step_index > ? AND kind = 'title'",
                (new_id, step_index),
            ).fetchone()
            conn.execute(
                # started again: its first job sets started_at, as a new run's does
                "UPDATE runs SET mode = 'interactive', started_at = NULL WHERE id = ?",
                (new_id,),
            )
            if redone:
                conn.execute(
                    """UPDATE runs SET title = NULL, teaser = NULL, synopsis = NULL,
                        author_notes = NULL
                    WHERE id = ?""",
                    (new_id,),
                )

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._connect() as conn:
            row = conn.execute(f"{_RUN_SELECT} WHERE runs.id = ?", (run_id,)).fetchone()
            lore = conn.execute(
                "SELECT lore_json FROM run_lore WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return replace(_run_from_row(row), lore=_lore_from_json(lore[0]) if lore else None)

    def run_exists(self, run_id: str) -> bool:
        """Whether the run is there, without reading it (or its lore)."""
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone()
        return row is not None

    def list_runs(self) -> list[RunRecord]:
        """
        Every run, newest first, without its lore (`lore` is None): `get_run` reads it.

        A lore is a whole corpus, so listing doesn't read it (the UI lists runs on every
        refresh).
        """
        with self._connect() as conn:
            rows = conn.execute(f"{_RUN_SELECT} ORDER BY runs.created_at DESC").fetchall()
        return [_run_from_row(row) for row in rows]

    def set_published(self, run_id: str, published: bool) -> None:
        """Put the story in the Library, dated now (kept if it already is), or take it out."""
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                """UPDATE runs SET updated_at = ?,
                    published_at = CASE WHEN ? THEN COALESCE(published_at, ?) END
                WHERE id = ?""",
                (now, published, now, run_id),
            )

    def get_steps(self, run_id: str) -> list[StepRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index", (run_id,)
            ).fetchall()
            version_rows = conn.execute(
                "SELECT * FROM step_versions WHERE run_id = ? ORDER BY step_index, version",
                (run_id,),
            ).fetchall()
        versions: dict[int, list[StepVersion]] = {}
        for row in version_rows:
            versions.setdefault(row["step_index"], []).append(_version_from_row(row))
        return [_step_from_row(row, versions.get(row["step_index"], [])) for row in rows]

    def set_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        error: str | None = None,
        retryable: bool = False,
    ) -> None:
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                """UPDATE runs SET status = ?, error = ?, retryable = ?, updated_at = ?,
                    started_at = CASE WHEN ? = 'running' THEN COALESCE(started_at, ?)
                        ELSE started_at END,
                    finished_at = CASE WHEN ? THEN ? ELSE NULL END
                WHERE id = ?""",
                (
                    status,
                    error,
                    int(retryable),
                    now,
                    status,
                    now,
                    status in _TERMINAL_STATUSES,
                    now,
                    run_id,
                ),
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

    def record_request(self, telemetry: RequestTelemetry) -> None:
        """Save a model request's telemetry as a `model_requests` row."""
        row = telemetry.row()
        columns = ", ".join(row)
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO model_requests ({columns}) VALUES ({', '.join('?' * len(row))})",
                tuple(row.values()),
            )

    def get_requests(self, run_id: str) -> list[dict[str, Any]]:
        """A run's `model_requests` rows, as sent."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_requests WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def request_timings(self) -> list[TimingRow]:
        """
        Writer-request durations across all runs, grouped for the `--timings` report.

        Only successful requests of a step's own conversation (not editor passes or Revise
        chats).
        """
        sql = """
            SELECT
                CASE s.kind WHEN 'prompt' THEN 'planning' WHEN 'chapter' THEN 'chapter'
                    ELSE 'other' END AS "group",
                m.model_id AS model_id,
                json_extract(m.settings_json, '$.openrouter_reasoning') AS reasoning,
                CASE WHEN s.kind = 'chapter' THEN m.words END AS words,
                COUNT(*) AS requests,
                SUM(m.duration_ms) AS total_ms,
                MIN(m.duration_ms) AS min_ms,
                MAX(m.duration_ms) AS max_ms
            FROM model_requests m
            JOIN steps s ON s.run_id = m.run_id AND s.step_index = m.step_index
            WHERE m.conversation = 'story' AND m.status = 'ok'
            GROUP BY "group", m.model_id, reasoning, words
        """
        with self._connect() as conn:
            return [TimingRow(**row) for row in conn.execute(sql).fetchall()]

    def record_failed_attempt(
        self,
        run_id: str,
        step_index: int,
        *,
        note: str,
        usage: Usage = _NO_USAGE,
        count_attempt: bool = True,
    ) -> None:
        """
        Record why an attempt failed and add its token usage to the step.

        `count_attempt=False` for the editor's and revisions' attempts: `attempts` counts the
        writer's.
        """
        now = _ts(_now())
        with self._connect() as conn:
            _add_usage(conn, run_id, step_index, usage)
            conn.execute(
                """UPDATE steps SET attempts = attempts + ?, notes = json_insert(notes, '$[#]', ?)
                WHERE run_id = ? AND step_index = ?""",
                (int(count_attempt), note, run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def add_version(
        self,
        run_id: str,
        step_index: int,
        *,
        source: VersionSource,
        model_id: str,
        output: str,
        usage: Usage = _NO_USAGE,
        edits: Sequence[StepEdit] = (),
        provider: str | None = None,
        chapter_title: TitleChoice = _KEEP_TITLE,
    ) -> None:
        """Save a writer or editor output; a writer's also counts as one of the attempts."""
        now = _ts(_now())
        with self._connect() as conn:
            title = _resolve_title(conn, run_id, step_index, chapter_title)
            _insert_version(
                conn,
                run_id,
                step_index,
                source,
                model_id,
                output,
                edits,
                usage,
                now,
                provider,
                chapter_title=title,
            )
            _add_usage(conn, run_id, step_index, usage)
            if source == "writer":
                conn.execute(
                    """UPDATE steps SET attempts = attempts + 1, rewrite = 0
                    WHERE run_id = ? AND step_index = ?""",
                    (run_id, step_index),
                )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def restore_version(
        self,
        run_id: str,
        step_index: int,
        version: int,
        *,
        model_id: str,
        settings: StepSettings,
    ) -> None:
        """
        Bring a step in review's earlier version back as its latest, as a `restore` copy.

        The copy records the version it's of (`restored_from`), whose feedback and drafting it
        carries on from (`StepRecord.lineage`). The step is given `model_id` and `settings`
        for its feedback and Regenerate, and isn't to be written again.
        """
        now = _ts(_now())
        with self._connect() as conn:
            row = conn.execute(
                """SELECT model_id, output, chapter_title FROM step_versions
                WHERE run_id = ? AND step_index = ? AND version = ?""",
                (run_id, step_index, version),
            ).fetchone()
            if row is None or row["output"] is None:
                raise ValueError(f"Step {step_index} has no version {version} with text")
            _insert_version(
                conn,
                run_id,
                step_index,
                "restore",
                row["model_id"],
                row["output"],
                (),
                _NO_USAGE,
                now,
                chapter_title=row["chapter_title"],
            )
            conn.execute(
                """UPDATE step_versions SET restored_from = ?
                WHERE run_id = ? AND step_index = ? AND version = (
                    SELECT MAX(version) FROM step_versions WHERE run_id = ? AND step_index = ?)""",
                (version, run_id, step_index, run_id, step_index),
            )
            _set_step_model(conn, run_id, step_index, model_id, settings)
            conn.execute(
                """UPDATE steps SET rewrite = 0, accepting = 0
                WHERE run_id = ? AND step_index = ?""",
                (run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def add_feedback(
        self,
        run_id: str,
        step_index: int,
        *,
        model_id: str,
        feedback: str,
        prompt: str,
        settings: StepSettings | None = None,
    ) -> None:
        """
        Queue a revision: a feedback version with no output until the model replies.

        With `settings`, the step's model and settings become `model_id` and them first, for
        this revision and what follows (as Regenerate's do).
        """
        now = _ts(_now())
        with self._connect() as conn:
            if settings is not None:
                _set_step_model(conn, run_id, step_index, model_id, settings)
            conn.execute(
                """INSERT INTO step_versions (run_id, step_index, version, source, model_id,
                    feedback, prompt, created_at, chapter_title)
                VALUES (?, ?, (SELECT COALESCE(MAX(version), 0) + 1 FROM step_versions
                    WHERE run_id = ? AND step_index = ?), 'feedback', ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    step_index,
                    run_id,
                    step_index,
                    model_id,
                    feedback,
                    prompt,
                    now,
                    _current_title(conn, run_id, step_index),
                ),
            )
            conn.execute(
                "UPDATE steps SET accepting = 0 WHERE run_id = ? AND step_index = ?",
                (run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def fill_version(
        self,
        run_id: str,
        step_index: int,
        version: int,
        *,
        output: str,
        usage: Usage = _NO_USAGE,
        provider: str | None = None,
        chapter_title: TitleChoice = _KEEP_TITLE,
    ) -> None:
        """Save the revision a pending feedback version was waiting for."""
        now = _ts(_now())
        with self._connect() as conn:
            title = _resolve_title(conn, run_id, step_index, chapter_title)
            conn.execute(
                """UPDATE step_versions SET output = ?, input_tokens = ?, output_tokens = ?,
                    cache_read_tokens = ?, text_at = ?, provider = ?, chapter_title = ?
                WHERE run_id = ? AND step_index = ? AND version = ?""",
                (output, *usage, now, provider, title, run_id, step_index, version),
            )
            _add_usage(conn, run_id, step_index, usage)
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def review_step(self, run_id: str, step_index: int, *, rewrite: bool = False) -> None:
        """
        Put a done step back in review, its text as it is, keeping the steps after it.

        The run waits for review (whatever its mode) until it's accepted, then carries on
        from where it was. `rewrite` has it written again first (Redo Finalise). Its output
        stays until a version is accepted.
        """
        with self._connect() as conn:
            _keep_baseline(conn, run_id, step_index)
            _review(conn, run_id, step_index, rewrite=rewrite)

    def cancel_review(self, run_id: str, step_index: int) -> None:
        """
        Take a step out of review, pausing its run (`cancelled`, or `completed` if it's done).

        One never accepted goes back to be written afresh, its drafts kept as versions. One
        put back in review (`review_step`) keeps the text it had: saved again as a `restore`
        version if drafts or feedback came since (`review_from`), so they don't count as its
        latest, even a revision that left its text as it was.
        """
        now = _ts(_now())
        with self._connect() as conn:
            output, chapter_title, review_from = conn.execute(
                """SELECT output, chapter_title, review_from FROM steps
                WHERE run_id = ? AND step_index = ?""",
                (run_id, step_index),
            ).fetchone()
            if output is None:
                conn.execute(
                    """UPDATE steps SET status = 'pending', rewrite = 1, accepting = 0
                    WHERE run_id = ? AND step_index = ?""",
                    (run_id, step_index),
                )
            else:
                latest = conn.execute(
                    """SELECT version, output FROM step_versions
                    WHERE run_id = ? AND step_index = ? ORDER BY version DESC LIMIT 1""",
                    (run_id, step_index),
                ).fetchone()
                if review_from is not None:  # anything since it was put back in review
                    changed = latest is not None and latest[0] > review_from
                else:  # put back in review before schema 15 recorded when
                    changed = latest is None or latest[1] != output
                if changed:
                    _insert_version(
                        conn,
                        run_id,
                        step_index,
                        "restore",
                        "before review",
                        output,
                        (),
                        _NO_USAGE,
                        now,
                        chapter_title=chapter_title,
                    )
                conn.execute(
                    """UPDATE steps SET status = 'done', rewrite = 0, review_from = NULL,
                        accepting = 0
                    WHERE run_id = ? AND step_index = ?""",
                    (run_id, step_index),
                )
            (unwritten,) = conn.execute(
                "SELECT COUNT(*) FROM steps WHERE run_id = ? AND status != 'done'", (run_id,)
            ).fetchone()
            conn.execute(
                """UPDATE runs SET status = ?, error = NULL, finished_at = ?, updated_at = ?
                WHERE id = ?""",
                ("cancelled" if unwritten else "completed", now, now, run_id),
            )

    def regenerate_step(
        self,
        run_id: str,
        step_index: int,
        *,
        model_id: str,
        settings: StepSettings,
    ) -> None:
        """
        Have a step in review written again from scratch, with its new model and settings.

        They're its own from now on. Its versions are kept; the new one is reviewed like the
        first.
        """
        with self._connect() as conn:
            _set_step_model(conn, run_id, step_index, model_id, settings)
            conn.execute(
                """UPDATE steps SET rewrite = 1, accepting = 0
                WHERE run_id = ? AND step_index = ?""",
                (run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (_ts(_now()), run_id))

    def set_step_settings(
        self,
        run_id: str,
        models: Sequence[tuple[int, str, StepSettings]],
        *,
        prompts: Mapping[int, str] | None = None,
        run_settings: GenerationSettings | None = None,
        editors: Mapping[int, EditorSettings] | None = None,
        run_editor: EditorSettings | None = None,
    ) -> None:
        """
        Give steps (by index) a model and settings, for when they're next written.

        `prompts` replace steps' prompts (e.g. for another word count); `run_settings`, the
        story's own, which Continue and Revise start from. `editors` are chapters' own
        editors; `run_editor`, the story's.
        """
        with self._connect() as conn:
            for step_index, model_id, settings in models:
                _set_step_model(conn, run_id, step_index, model_id, settings)
            conn.executemany(
                "UPDATE steps SET prompt = ? WHERE run_id = ? AND step_index = ?",
                [(prompt, run_id, index) for index, prompt in (prompts or {}).items()],
            )
            if run_settings is not None:
                conn.execute(
                    "UPDATE runs SET settings_json = ? WHERE id = ?",
                    (run_settings.model_dump_json(), run_id),
                )
            conn.executemany(
                "UPDATE steps SET editor_json = ? WHERE run_id = ? AND step_index = ?",
                [
                    (json.dumps(asdict(editor)), run_id, index)
                    for index, editor in (editors or {}).items()
                ],
            )
            if run_editor is not None:
                conn.execute(
                    "UPDATE runs SET editor_json = ? WHERE id = ?",
                    (json.dumps(asdict(run_editor)), run_id),
                )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (_ts(_now()), run_id))

    def set_accepting(self, run_id: str, step_index: int, *, accepting: bool) -> None:
        """Have a step in review accepted once the editor's round on it is decided, or not."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE steps SET accepting = ? WHERE run_id = ? AND step_index = ?",
                (int(accepting), run_id, step_index),
            )

    def set_step_status(self, run_id: str, step_index: int, status: StepStatus) -> None:
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                "UPDATE steps SET status = ? WHERE run_id = ? AND step_index = ?",
                (status, run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def set_review_required(self, run_id: str, step_index: int, *, required: bool = True) -> None:
        """Have a step wait for review before it's promoted, whatever the run's mode."""
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                "UPDATE steps SET review_required = ? WHERE run_id = ? AND step_index = ?",
                (int(required), run_id, step_index),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def promote_step(
        self,
        run_id: str,
        step_index: int,
        *,
        output: str,
        finalise: Finalise | None = None,
        chapter_title: TitleChoice = _KEEP_TITLE,
    ) -> None:
        """
        Mark the step done with `output`, its latest version's.

        `finalise` is a title step's parsed reply, saved in the same transaction so a step
        can't end up `done` without it. `chapter_title` is the chapter's accepted title;
        omitted, its latest version's title is kept.
        """
        with self._connect() as conn:
            now = _now().isoformat()
            title = _resolve_title(conn, run_id, step_index, chapter_title)
            _promote(conn, run_id, step_index, output, now, finalise, chapter_title=title)

    def edit_step(
        self,
        run_id: str,
        step_index: int,
        *,
        output: str,
        finalise: Finalise | None = None,
        chapter_title: TitleChoice = _KEEP_TITLE,
    ) -> None:
        """
        Save the user's own text for a step, as a `manual` version.

        A done step's output becomes it (and `finalise` the run's, for a title step); a step
        in review keeps it as its latest version, which Accept promotes. `chapter_title`
        replaces (or, None, removes) a chapter's title in that version; omitted, its
        current title is kept.
        """
        with self._connect() as conn:
            now = _now().isoformat()
            title = _resolve_title(conn, run_id, step_index, chapter_title)
            _save_manual(
                conn, run_id, step_index, output, now, finalise=finalise, chapter_title=title
            )

    def set_chapter_title(
        self,
        run_id: str,
        step_index: int,
        title: str | None,
        *,
        usage: Usage = _NO_USAGE,
    ) -> None:
        """
        Save a completed chapter's title without creating a prose version (backfill).

        The latest version gets the title too, and so does every untitled one: a title found
        for it later is the one it always had, so restoring an earlier version keeps it.
        `usage` adds a title request's tokens to the step (failed attempts are recorded
        already; the successful one has no version to carry it).
        """
        now = _ts(_now())
        title = normalize_title(title) if title else None
        with self._connect() as conn:
            cursor = conn.execute(
                """UPDATE steps SET chapter_title = ?
                WHERE run_id = ? AND step_index = ? AND status = 'done'""",
                (title, run_id, step_index),
            )
            if not cursor.rowcount:
                raise ValueError(f"Step {step_index} isn't a completed step")
            conn.execute(
                """UPDATE step_versions SET chapter_title = ?
                WHERE run_id = ? AND step_index = ? AND (chapter_title IS NULL OR version = (
                    SELECT MAX(version) FROM step_versions
                    WHERE run_id = ? AND step_index = ?))""",
                (title, run_id, step_index, run_id, step_index),
            )
            if usage.input_tokens or usage.output_tokens or usage.cache_read_tokens:
                _add_usage(conn, run_id, step_index, usage)
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def set_mode(self, run_id: str, mode: RunMode) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET mode = ?, updated_at = ? WHERE id = ?",
                (mode, _ts(_now()), run_id),
            )

    def start_round(
        self,
        run_id: str,
        kind: RoundKind,
        model_id: str,
        *,
        request: str | None = None,
        reopened_from: int | None = None,
        targets: Sequence[int] | None = None,
        reasoning: ReasoningEffort | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        min_p: float | None = None,
        redo_of: int | None = None,
        editor_style: EditorStyle | None = None,
        keep_accepting: bool = False,
    ) -> int:
        """
        Open a `working` revision round; returns its number.

        `targets`: the steps it may edit, by index (None: every chapter). `reasoning`,
        `max_tokens`, `temperature`, `min_p`: the round's own (None: the default; a max_tokens
        of 0: no limit). `redo_of`: the round whose edits sent back it asks for again.
        `editor_style`: an editor pass's (None: each chapter's editor's own).
        `keep_accepting`: the round carries on an Accept (`Accept`, retry, redo) that the step
        in review is waiting on; any other round abandons it.
        """
        now = _ts(_now())
        with self._connect() as conn:
            if not keep_accepting:
                _unaccept(conn, run_id)
            (number,) = conn.execute(
                "SELECT COALESCE(MAX(round), 0) + 1 FROM revision_rounds WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            conn.execute(
                """INSERT INTO revision_rounds (run_id, round, kind, model_id, request, status,
                    created_at, reopened_from, targets, reasoning, max_tokens, temperature, min_p,
                    redo_of, editor_style)
                VALUES (?, ?, ?, ?, ?, 'working', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    number,
                    kind,
                    model_id,
                    request,
                    now,
                    reopened_from,
                    None if targets is None else json.dumps(list(targets)),
                    reasoning,
                    max_tokens,
                    temperature,
                    min_p,
                    redo_of,
                    editor_style,
                ),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))
        return cast("int", number)

    def add_round_edits(
        self, run_id: str, round_number: int, edits: Sequence[tuple[int, StepEdit]]
    ) -> None:
        """Add proposed edits, as (step index, edit), numbered after any already there."""
        now = _ts(_now())
        with self._connect() as conn:
            (count,) = conn.execute(
                "SELECT COUNT(*) FROM revision_edits WHERE run_id = ? AND round = ?",
                (run_id, round_number),
            ).fetchone()
            conn.executemany(
                """INSERT INTO revision_edits (run_id, round, number, step_index, find, replace,
                    reason, title)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (run_id, round_number, count + n, index, e.find, e.replace, e.reason, e.title)
                    for n, (index, e) in enumerate(edits, 1)
                ],
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def finish_round(
        self,
        run_id: str,
        round_number: int,
        *,
        status: RoundStatus,
        reply: str | None = None,
        usage: Usage = _NO_USAGE,
        error: str | None = None,
        provider: str | None = None,
        keep_accepting: bool = False,
        retryable: bool = False,
    ) -> None:
        """
        Record a round's outcome; a failed one isn't accepted on (see `_unaccept`).

        `keep_accepting`: a failed HTTP round may be retried, so leave the step accepting.
        `retryable`: it failed with an HTTP error Retry can repeat.
        """
        now = _ts(_now())
        with self._connect() as conn:
            conn.execute(
                """UPDATE revision_rounds SET status = ?, reply = ?, error = ?, retryable = ?,
                    input_tokens = ?, output_tokens = ?, cache_read_tokens = ?, provider = ?
                WHERE run_id = ? AND round = ?""",
                (
                    status,
                    reply,
                    error,
                    int(retryable and status == "failed"),
                    *usage,
                    provider,
                    run_id,
                    round_number,
                ),
            )
            if status == "failed" and not keep_accepting:
                _unaccept(conn, run_id)
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def get_rounds(self, run_id: str) -> list[RevisionRound]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM revision_rounds WHERE run_id = ? ORDER BY round", (run_id,)
            ).fetchall()
            edit_rows = conn.execute(
                "SELECT * FROM revision_edits WHERE run_id = ? ORDER BY round, number", (run_id,)
            ).fetchall()
        edits: dict[int, list[RevisionEdit]] = {}
        for row in edit_rows:
            edits.setdefault(row["round"], []).append(
                RevisionEdit(
                    number=row["number"],
                    step_index=row["step_index"],
                    edit=StepEdit(
                        find=row["find"],
                        replace=row["replace"],
                        reason=row["reason"],
                        title=bool(row["title"]),
                    ),
                    status=cast("EditStatus", row["status"]),
                    comment=row["comment"],
                )
            )
        return [_round_from_row(row, edits.get(row["round"], [])) for row in rows]

    def apply_round(
        self,
        run_id: str,
        round_number: int,
        *,
        source: VersionSource,
        model_id: str,
        statuses: Mapping[int, EditStatus],
        updates: Sequence[tuple[int, str, Sequence[StepEdit]]],
        comments: Mapping[int, str] | None = None,
        titles: Mapping[int, str | None] | None = None,
    ) -> None:
        """
        Record the decision on a round's edits and apply the accepted ones, all at once.

        `statuses` maps edit numbers to their outcome; `updates` gives each changed step as
        (step index, new text, edits applied), saved as a version that becomes a done step's
        output (a step in review's is its latest, for Accept). `titles` gives the chapters a
        title edit retitled, by step index (the rest keep theirs). `comments` are the
        author's, on edits sent back to be redone, by number.
        """
        retitled = titles or {}
        now = _ts(_now())
        notes = comments or {}
        with self._connect() as conn:
            conn.executemany(
                """UPDATE revision_edits SET status = ?, comment = ?
                WHERE run_id = ? AND round = ? AND number = ?""",
                [(status, notes.get(n), run_id, round_number, n) for n, status in statuses.items()],
            )
            for step_index, output, edits in updates:
                _keep_baseline(conn, run_id, step_index)
                title = (
                    normalize_title(retitled[step_index] or "")
                    if step_index in retitled
                    else _current_title(conn, run_id, step_index)
                )
                _insert_version(
                    conn,
                    run_id,
                    step_index,
                    source,
                    model_id,
                    output,
                    edits,
                    _NO_USAGE,
                    now,
                    chapter_title=title,
                )
                _set_done_output(conn, run_id, step_index, output, title)
            # applied_at stays unset if nothing was applied (all rejected or stale), as
            # migration 7 leaves such rounds: there's nothing to restore from before them (an
            # editor pass's unchanged version of the step in review doesn't count)
            applied = any(status == "applied" for status in statuses.values())
            conn.execute(
                """UPDATE revision_rounds SET status = 'done', applied_at = ?
                WHERE run_id = ? AND round = ?""",
                (now if applied else None, run_id, round_number),
            )
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def restore_steps(
        self,
        run_id: str,
        round_number: int,
        updates: Sequence[tuple[int, str]],
        titles: Mapping[int, str | None] | None = None,
    ) -> None:
        """
        Put steps back to earlier text, as (step index, text): new `restore` versions.

        `titles` puts chapters' titles back too, by step index (the rest keep theirs).
        """
        now = _ts(_now())
        earlier = titles or {}
        with self._connect() as conn:
            for step_index, output in updates:
                _keep_baseline(conn, run_id, step_index)
                title = (
                    earlier[step_index]
                    if step_index in earlier
                    else _current_title(conn, run_id, step_index)
                )
                _insert_version(
                    conn,
                    run_id,
                    step_index,
                    "restore",
                    f"before round {round_number}",
                    output,
                    (),
                    _NO_USAGE,
                    now,
                    chapter_title=title,
                )
                _set_done_output(conn, run_id, step_index, output, title)
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))

    def fail_round_if_working(self, run_id: str, round_number: int, *, error: str) -> None:
        """Mark a round failed unless it already finished (safe to call more than once)."""
        with self._connect() as conn:
            cursor = conn.execute(
                """UPDATE revision_rounds SET status = 'failed', error = ?
                WHERE run_id = ? AND round = ? AND status = 'working'""",
                (error, run_id, round_number),
            )
            if cursor.rowcount:
                _unaccept(conn, run_id)
                conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (_ts(_now()), run_id))

    def fail_working_rounds(self) -> int:
        """Mark revision rounds left working by a previous process as failed; call at startup."""
        with self._connect() as conn:
            runs = [
                row[0]
                for row in conn.execute(
                    "SELECT DISTINCT run_id FROM revision_rounds WHERE status = 'working'"
                )
            ]
            cursor = conn.execute(
                """UPDATE revision_rounds SET status = 'failed',
                    error = 'interrupted: the app stopped while it was running'
                WHERE status = 'working'"""
            )
            for run_id in runs:
                _unaccept(conn, run_id)
            return cursor.rowcount

    def set_custom_title(self, run_id: str, title: str | None) -> None:
        """Give the story the user's own title, which Finalise's doesn't replace; None: none."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET custom_title = ?, updated_at = ? WHERE id = ?",
                (title, _ts(_now()), run_id),
            )

    def set_writer_sees_all(self, run_id: str, *, sees_all: bool) -> None:
        """
        Whether a sequel's chapters written from now on see its previous story in full.

        A change is recorded (`PreviousStory.changes`), so what each chapter saw is known.
        """
        now = _now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT previous_story_json FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
            previous = _previous_story_from_json(row[0] if row else None)
            if previous is None or previous.writer_sees_all == sees_all:
                return
            changed = replace(
                previous, writer_sees_all=sees_all, changes=(*previous.changes, (now, sees_all))
            )
            conn.execute(
                "UPDATE runs SET previous_story_json = ?, updated_at = ? WHERE id = ?",
                (_previous_story_json(changed), _ts(now), run_id),
            )

    def set_finalise(self, run_id: str, finalise: Finalise) -> None:
        with self._connect() as conn:
            _save_finalise(conn, run_id, finalise)
            conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (_ts(_now()), run_id))

    def delete_run(self, run_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def list_genres(self) -> list[Genre]:
        """The genre catalogue, by name."""
        with self._connect() as conn:
            rows = conn.execute(f"{_GENRE_SELECT} ORDER BY name").fetchall()
        return [_genre_from_row(row) for row in rows]

    def get_genre(self, genre_id: str) -> Genre | None:
        with self._connect() as conn:
            row = conn.execute(f"{_GENRE_SELECT} WHERE id = ?", (genre_id,)).fetchone()
        return _genre_from_row(row) if row else None

    def save_genre(self, genre: Genre) -> None:
        """
        Add `genre`, or save it over the one with its id (renaming it, if its name is new).

        Raises ValueError if another genre has its name (in any case).
        """
        if not genre.name.strip() or not genre.context_name.strip():
            raise ValueError("A genre needs a name and a context name")
        now = _ts(_now())
        with self._connect() as conn:
            clash = conn.execute(
                "SELECT name FROM genres WHERE name = ? AND id != ?", (genre.name, genre.id)
            ).fetchone()
            if clash:
                raise ValueError(f"There's already a genre called {clash['name']!r}")
            conn.execute(
                """INSERT INTO genres (id, name, context_name, background, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    name = excluded.name, context_name = excluded.context_name,
                    background = excluded.background, updated_at = excluded.updated_at""",
                (genre.id, genre.name, genre.context_name, genre.background, now, now),
            )
            conn.execute("DELETE FROM genre_guidance WHERE genre_id = ?", (genre.id,))
            conn.executemany(
                "INSERT INTO genre_guidance (genre_id, prompt_name, guidance) VALUES (?, ?, ?)",
                [(genre.id, name, text) for name, text in genre.guidance.items()],
            )

    def delete_genre(self, genre_id: str) -> None:
        """Delete the genre (and its guidance). Runs keep their own copies of what they used."""
        with self._connect() as conn:
            conn.execute("DELETE FROM genres WHERE id = ?", (genre_id,))

    def list_settings(self) -> list[Setting]:
        """The settings (the Lore tab's), by name."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM lore_settings ORDER BY name").fetchall()
        return [_setting_from_row(row) for row in rows]

    def get_setting(self, setting_id: str) -> Setting | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM lore_settings WHERE id = ?", (setting_id,)).fetchone()
        return _setting_from_row(row) if row else None

    def save_setting(self, setting: Setting) -> None:
        """
        Add `setting`, or save it over the one with its id.

        Raises ValueError if another setting has its name (in any case).
        """
        if not setting.name.strip():
            raise ValueError("A setting needs a name")
        now = _ts(_now())
        with self._connect() as conn:
            clash = conn.execute(
                "SELECT name FROM lore_settings WHERE name = ? AND id != ?",
                (setting.name, setting.id),
            ).fetchone()
            if clash:
                raise ValueError(f"There's already a setting called {clash['name']!r}")
            conn.execute(
                """INSERT INTO lore_settings
                    (id, name, folder, glossary, canon, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    name = excluded.name, folder = excluded.folder,
                    glossary = excluded.glossary, canon = excluded.canon,
                    updated_at = excluded.updated_at""",
                (
                    setting.id,
                    setting.name,
                    setting.folder,
                    setting.glossary,
                    setting.canon,
                    now,
                    now,
                ),
            )

    def delete_setting(self, setting_id: str) -> None:
        """
        Delete the setting. Its stories keep the lore they were written with.

        A story added to it no longer needs its Setting lore curated in the Lore tab, so
        its review mark is cleared: a draft still in review, or one written again later,
        can be accepted in the Write tab.
        """
        with self._connect() as conn:
            conn.execute(
                """UPDATE steps SET review_required = 0
                WHERE kind = 'setting_lore' AND run_id IN (
                    SELECT run_id FROM run_lore WHERE setting_id = ?
                )""",
                (setting_id,),
            )
            conn.execute("DELETE FROM lore_settings WHERE id = ?", (setting_id,))

    def setting_additions(self, setting_id: str) -> list[SettingAddition]:
        """
        What the setting's stories added to it, oldest story first.

        A story's addition is its `setting_lore` step's output, once written: read afresh,
        so a story's edits and rewrites of it count.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT runs.id, runs.created_at, runs.custom_title, runs.title,
                    runs.story_prompt, runs.genre_name, run_lore.adds_to_setting, steps.output,
                    steps.step_index, steps.status
                FROM run_lore
                JOIN runs ON runs.id = run_lore.run_id
                JOIN steps ON steps.run_id = runs.id AND steps.kind = 'setting_lore'
                WHERE run_lore.setting_id = ? AND steps.status IN ('done', 'review')
                    AND steps.output IS NOT NULL
                ORDER BY runs.created_at""",
                (setting_id,),
            ).fetchall()
        additions: list[SettingAddition] = []
        for row in rows:
            created_at = _parse_ts(row["created_at"])
            assert created_at is not None
            additions.append(
                SettingAddition(
                    run_id=row["id"],
                    title=title_of(
                        row["custom_title"], row["title"], row["story_prompt"], row["genre_name"]
                    ),
                    text=row["output"],
                    included=bool(row["adds_to_setting"]),
                    created_at=created_at,
                    step_index=row["step_index"],
                    step_status=row["status"],
                )
            )
        return additions

    def pending_setting_lore(self, setting_id: str) -> list[PendingSettingLore]:
        """
        The setting's stories whose Setting lore is waiting for review, oldest first.

        `text` is the latest draft with text, or the promoted text for an older addition put
        back in review before anything was changed.
        """
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT runs.id, runs.custom_title, runs.title, runs.story_prompt,
                    runs.genre_name, steps.step_index, steps.output,
                    {_LATEST_TEXT} AS draft
                FROM run_lore
                JOIN runs ON runs.id = run_lore.run_id
                JOIN steps ON steps.run_id = runs.id AND steps.kind = 'setting_lore'
                WHERE run_lore.setting_id = ? AND steps.status = 'review'
                    AND runs.status = 'awaiting_review'
                ORDER BY runs.created_at""",
                (setting_id,),
            ).fetchall()
        pending: list[PendingSettingLore] = []
        for row in rows:
            text = _latest_text(row["draft"], row["output"])
            if text is None:
                continue
            pending.append(
                PendingSettingLore(
                    run_id=row["id"],
                    title=title_of(
                        row["custom_title"], row["title"], row["story_prompt"], row["genre_name"]
                    ),
                    step_index=row["step_index"],
                    text=text,
                    accepted=row["output"] is not None,
                )
            )
        return pending

    def accept_setting_lore(
        self,
        run_id: str,
        step_index: int,
        *,
        expected: str,
        output: str,
        edits: Sequence[SettingLoreEdit] = (),
    ) -> None:
        """
        Accept a Setting lore draft, revising earlier additions in the same transaction.

        `expected` must still be the draft the reviewer saw. Each edit's `expected` must
        still be the earlier addition's output, and that step must be done: a partial or
        stale resolution changes nothing. Refuses while the draft or an addition's story
        has open rounds, a revision is pending, or is being written again. Every resulting
        text is saved as a manual version, so the originals remain in version history.
        """
        now = _now().isoformat()
        with self._connect() as conn:
            row = conn.execute(
                f"""SELECT steps.status, steps.kind, steps.output, steps.rewrite,
                    runs.status AS run_status, run_lore.setting_id,
                    {_LATEST_TEXT} AS draft
                FROM steps
                JOIN runs ON runs.id = steps.run_id
                LEFT JOIN run_lore ON run_lore.run_id = steps.run_id
                WHERE steps.run_id = ? AND steps.step_index = ?""",
                (run_id, step_index),
            ).fetchone()
            if row is None or row["kind"] != "setting_lore" or row["setting_id"] is None:
                raise ValueError("That Setting lore step no longer exists")
            if row["status"] != "review" or row["run_status"] != "awaiting_review":
                raise ValueError("That Setting lore is no longer waiting for review")
            if _has_open_rounds(conn, run_id):
                raise ValueError("Decide on the proposed edits first")
            if _step_being_written(conn, run_id, step_index, bool(row["rewrite"])):
                raise ValueError("That Setting lore is being written: wait for it")
            current = _latest_text(row["draft"], row["output"])
            if current != expected:
                raise ValueError(
                    "The Setting lore draft changed since it was shown: review it again"
                )
            if not output.strip():
                raise ValueError("A Setting lore addition cannot be empty")
            seen: set[tuple[str, int]] = set()
            for edit in edits:
                key = (edit.run_id, edit.step_index)
                if key in seen or (edit.run_id, edit.step_index) == (run_id, step_index):
                    raise ValueError("The same Setting lore addition can only be revised once")
                seen.add(key)
                target = conn.execute(
                    """SELECT steps.kind, steps.status, steps.output, steps.rewrite,
                        runs.status AS run_status, run_lore.setting_id
                    FROM steps
                    JOIN runs ON runs.id = steps.run_id
                    LEFT JOIN run_lore ON run_lore.run_id = steps.run_id
                    WHERE steps.run_id = ? AND steps.step_index = ?""",
                    (edit.run_id, edit.step_index),
                ).fetchone()
                if (
                    target is None
                    or target["kind"] != "setting_lore"
                    or target["setting_id"] != row["setting_id"]
                ):
                    raise ValueError("An addition this resolution would revise no longer exists")
                if target["status"] != "done":
                    raise ValueError(
                        "An earlier addition this resolution would revise is not finished"
                    )
                if (
                    target["run_status"] in ("pending", "running")
                    or _has_open_rounds(conn, edit.run_id)
                    or _step_being_written(
                        conn, edit.run_id, edit.step_index, bool(target["rewrite"])
                    )
                ):
                    raise ValueError(
                        "An earlier addition is busy: try again when its story is idle"
                    )
                if target["output"] != edit.expected:
                    raise ValueError(
                        "An earlier addition changed since this review was opened: reload it"
                    )
                if not edit.output.strip():
                    raise ValueError("An earlier addition cannot be made empty")
            for edit in edits:
                _save_manual(conn, edit.run_id, edit.step_index, edit.output, now)
            _save_manual(conn, run_id, step_index, output, now)
            _promote(conn, run_id, step_index, output, now)

    def runs_with_lore(self) -> set[str]:
        """The ids of the runs with lore: set in a setting, or written from config.yaml's."""
        with self._connect() as conn:
            rows = conn.execute("SELECT run_id FROM run_lore").fetchall()
        return {row[0] for row in rows}

    def attach_to_setting(self, run_id: str, lore: Lore) -> None:
        """Set a story written without lore in `lore`'s setting, adding to it."""
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO run_lore (run_id, lore_json, setting_id, adds_to_setting)
                VALUES (?, ?, ?, 1)""",
                (run_id, json.dumps(asdict(lore), ensure_ascii=False), lore.setting_id),
            )

    def set_adds_to_setting(self, run_id: str, included: bool) -> None:
        """Whether the run's setting lore is read by its setting's new stories."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE run_lore SET adds_to_setting = ? WHERE run_id = ?", (included, run_id)
            )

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


def _insert_version(
    conn: sqlite3.Connection,
    run_id: str,
    step_index: int,
    source: VersionSource,
    model_id: str,
    output: str,
    edits: Sequence[StepEdit],
    usage: Usage,
    now: str | None,
    provider: str | None = None,
    *,
    chapter_title: str | None = None,
) -> None:
    conn.execute(
        """INSERT INTO step_versions (run_id, step_index, version, source, model_id,
            output, edits, input_tokens, output_tokens, cache_read_tokens, created_at, text_at,
            provider, chapter_title)
        VALUES (?, ?, (SELECT COALESCE(MAX(version), 0) + 1 FROM step_versions
            WHERE run_id = ? AND step_index = ?), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            run_id,
            step_index,
            run_id,
            step_index,
            source,
            model_id,
            output,
            json.dumps([asdict(edit) for edit in edits]),
            *usage,
            now,
            now,
            provider,
            chapter_title,
        ),
    )


def _resolve_title(
    conn: sqlite3.Connection,
    run_id: str,
    step_index: int,
    chapter_title: TitleChoice,
) -> str | None:
    """A caller's title argument, or the step's current title when omitted."""
    if chapter_title is _KEEP_TITLE:
        return _current_title(conn, run_id, step_index)
    return normalize_title(chapter_title) if isinstance(chapter_title, str) else None


def _current_title(conn: sqlite3.Connection, run_id: str, step_index: int) -> str | None:
    """The title to carry into a new version: the latest version's, else the step's."""
    row = conn.execute(
        """SELECT chapter_title FROM step_versions
        WHERE run_id = ? AND step_index = ? ORDER BY version DESC LIMIT 1""",
        (run_id, step_index),
    ).fetchone()
    if row is not None:
        return cast("str | None", row["chapter_title"])
    step = conn.execute(
        "SELECT chapter_title FROM steps WHERE run_id = ? AND step_index = ?",
        (run_id, step_index),
    ).fetchone()
    return cast("str | None", step["chapter_title"]) if step is not None else None


def _copy_run(conn: sqlite3.Connection, run_id: str, new_id: str) -> None:
    now = _ts(_now())
    # parents before children, for the foreign keys
    for table, key in _RUN_TABLES:
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        values = ", ".join("?" if column == key else column for column in columns)
        conn.execute(
            f"INSERT INTO {table} ({', '.join(columns)}) "  # noqa: S608 (our names)
            f"SELECT {values} FROM {table} WHERE {key} = ?",
            (new_id, run_id),
        )
    conn.execute(
        # a copy is the same story: it keeps the date the story was first started
        """UPDATE runs SET written_at = COALESCE(written_at, created_at), created_at = ?,
            updated_at = ?, copied_from = ?, published_at = NULL
        WHERE id = ?""",
        (now, now, run_id, new_id),
    )
    # the same story's lore again: it adds to its setting once the user says so (Lore tab);
    # until its setting lore's written (in review counts), the copy will write its own, which
    # adds as the original's
    conn.execute(
        """UPDATE run_lore SET adds_to_setting = 0 WHERE run_id = ? AND EXISTS (
            SELECT 1 FROM steps WHERE run_id = ? AND kind = 'setting_lore' AND (
                output IS NOT NULL OR EXISTS (SELECT 1 FROM step_versions v
                    WHERE v.run_id = steps.run_id AND v.step_index = steps.step_index)))""",
        (new_id, new_id),
    )


def _set_done_output(
    conn: sqlite3.Connection,
    run_id: str,
    step_index: int,
    output: str,
    chapter_title: str | None = None,
) -> None:
    """Make `output` a done step's: a step in review's waits for Accept, as its latest."""
    conn.execute(
        """UPDATE steps SET output = ?, chapter_title = ?
        WHERE run_id = ? AND step_index = ? AND status = 'done'""",
        (output, chapter_title, run_id, step_index),
    )


def _unaccept(conn: sqlite3.Connection, run_id: str) -> None:
    """A run's step isn't to be accepted after all: its editor's round failed or was abandoned."""
    conn.execute("UPDATE steps SET accepting = 0 WHERE run_id = ?", (run_id,))


def _set_step_model(
    conn: sqlite3.Connection, run_id: str, step_index: int, model_id: str, settings: StepSettings
) -> None:
    """Give a step a model and settings, and any feedback still waiting for its revision."""
    conn.execute(
        """UPDATE steps SET model_id = ?, settings_json = ?
        WHERE run_id = ? AND step_index = ?""",
        (model_id, json.dumps(asdict(settings)), run_id, step_index),
    )
    # a revision is written on its feedback version's model (with the step's settings): one
    # that failed is retried on the new one
    conn.execute(
        """UPDATE step_versions SET model_id = ?
        WHERE run_id = ? AND step_index = ? AND output IS NULL AND source = 'feedback'
            AND version = (SELECT MAX(version) FROM step_versions
                WHERE run_id = ? AND step_index = ?)""",
        (model_id, run_id, step_index, run_id, step_index),
    )


def _review(conn: sqlite3.Connection, run_id: str, step_index: int, *, rewrite: bool) -> None:
    """Put a written step back in review, and its run waiting for it."""
    conn.execute(
        """UPDATE steps SET status = 'review', rewrite = ?, accepting = 0, review_from = (
            SELECT MAX(version) FROM step_versions v
            WHERE v.run_id = steps.run_id AND v.step_index = steps.step_index
        ) WHERE run_id = ? AND step_index = ?""",
        (int(rewrite), run_id, step_index),
    )
    conn.execute(
        """UPDATE runs SET status = 'awaiting_review', error = NULL, finished_at = NULL,
            updated_at = ?
        WHERE id = ?""",
        (_ts(_now()), run_id),
    )


def _keep_baseline(conn: sqlite3.Connection, run_id: str, step_index: int) -> None:
    """
    Save a step's output as its first version if it has none (it predates versions).

    Otherwise replacing the output would lose the original text for good.
    """
    row = conn.execute(
        """SELECT model_id, output, finished_at, chapter_title FROM steps
        WHERE run_id = ? AND step_index = ? AND output IS NOT NULL
            AND NOT EXISTS (SELECT 1 FROM step_versions v
                WHERE v.run_id = steps.run_id AND v.step_index = steps.step_index)""",
        (run_id, step_index),
    ).fetchone()
    if row is not None:
        # dated when it was written, so it reads as the text from before any revision
        _insert_version(
            conn,
            run_id,
            step_index,
            "writer",
            row[0],
            row[1],
            (),
            _NO_USAGE,
            row[2] or _ts(_now()),
            chapter_title=row["chapter_title"],
        )


def _save_manual(
    conn: sqlite3.Connection,
    run_id: str,
    step_index: int,
    output: str,
    now: str,
    *,
    finalise: Finalise | None = None,
    chapter_title: str | None = None,
) -> None:
    """Save the user's `output` as a manual version; a done step's output becomes it."""
    _keep_baseline(conn, run_id, step_index)
    _insert_version(
        conn,
        run_id,
        step_index,
        "manual",
        MANUAL_MODEL_ID,
        output,
        (),
        _NO_USAGE,
        now,
        chapter_title=chapter_title,
    )
    cursor = conn.execute(
        """UPDATE steps SET output = ?, chapter_title = ?
        WHERE run_id = ? AND step_index = ? AND status = 'done'""",
        (output, chapter_title, run_id, step_index),
    )
    if cursor.rowcount and finalise is not None:
        _save_finalise(conn, run_id, finalise)
    conn.execute(
        "UPDATE steps SET accepting = 0 WHERE run_id = ? AND step_index = ?",
        (run_id, step_index),
    )
    conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))


def _promote(
    conn: sqlite3.Connection,
    run_id: str,
    step_index: int,
    output: str,
    now: str,
    finalise: Finalise | None = None,
    *,
    chapter_title: str | None = None,
) -> None:
    """Make `output` a done step's, ending any review, and touch the run."""
    conn.execute(
        """UPDATE steps SET status = 'done', output = ?, chapter_title = ?, accepting = 0,
            rewrite = 0, review_from = NULL, started_at = COALESCE(started_at, ?), finished_at = ?
        WHERE run_id = ? AND step_index = ?""",
        (output, chapter_title, now, now, run_id, step_index),
    )
    conn.execute("UPDATE runs SET updated_at = ? WHERE id = ?", (now, run_id))
    if finalise is not None:
        _save_finalise(conn, run_id, finalise)


def _latest_text(draft: str | None, output: str | None) -> str | None:
    """A step's latest version with text, else its promoted output (as `latest_text`)."""
    return draft if draft is not None else output


def _has_open_rounds(conn: sqlite3.Connection, run_id: str) -> bool:
    """Whether `run_id` has a revision round still working or awaiting a decision."""
    return (
        conn.execute(
            """SELECT 1 FROM revision_rounds
            WHERE run_id = ? AND status IN ('working', 'ready') LIMIT 1""",
            (run_id,),
        ).fetchone()
        is not None
    )


def _step_being_written(
    conn: sqlite3.Connection, run_id: str, step_index: int, rewrite: bool
) -> bool:
    """Whether `step_index` is being written again: rewritten, or waiting on a revision."""
    if rewrite:
        return True
    latest = conn.execute(
        """SELECT output FROM step_versions
        WHERE run_id = ? AND step_index = ? ORDER BY version DESC LIMIT 1""",
        (run_id, step_index),
    ).fetchone()
    return latest is not None and latest["output"] is None


def _add_usage(conn: sqlite3.Connection, run_id: str, step_index: int, usage: Usage) -> None:
    conn.execute(
        """UPDATE steps SET input_tokens = COALESCE(input_tokens, 0) + ?,
            output_tokens = COALESCE(output_tokens, 0) + ?,
            cache_read_tokens = COALESCE(cache_read_tokens, 0) + ?
        WHERE run_id = ? AND step_index = ?""",
        (*usage, run_id, step_index),
    )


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


def _genre_from_row(row: sqlite3.Row) -> Genre:
    return Genre(
        id=row["id"],
        name=row["name"],
        context_name=row["context_name"],
        background=row["background"],
        guidance=cast("dict[str, str]", json.loads(row["guidance"])),
    )


def _setting_from_row(row: sqlite3.Row) -> Setting:
    return Setting(
        id=row["id"],
        name=row["name"],
        folder=row["folder"],
        glossary=row["glossary"],
        canon=row["canon"],
    )


def _run_from_row(row: sqlite3.Row) -> RunRecord:
    created_at = _parse_ts(row["created_at"])
    updated_at = _parse_ts(row["updated_at"])
    assert created_at is not None and updated_at is not None
    return RunRecord(
        id=row["id"],
        created_at=created_at,
        updated_at=updated_at,
        planner_model=row["planner_model"],
        writer_model=row["writer_model"],
        genre_id=row["genre_id"],
        genre_name=row["genre_name"],
        genre_context_name=row["genre_context_name"],
        genre_guidance=cast("dict[str, str]", json.loads(row["guidance"])),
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
        mode=cast("RunMode", row["mode"]),
        editor=_editor_from_json(row["editor_json"]),
        previous_story=_previous_story_from_json(row["previous_story_json"]),
        copied_from=row["copied_from"],
        published_at=_parse_ts(row["published_at"]),
        edited_at=_parse_ts(row["edited_at"]),
        written_at=_parse_ts(row["written_at"]),
        custom_title=row["custom_title"],
        retryable=bool(row["retryable"]),
    )


def _round_from_row(row: sqlite3.Row, edits: list[RevisionEdit]) -> RevisionRound:
    created_at = _parse_ts(row["created_at"])
    assert created_at is not None
    return RevisionRound(
        round=row["round"],
        kind=cast("RoundKind", row["kind"]),
        model_id=row["model_id"],
        status=cast("RoundStatus", row["status"]),
        created_at=created_at,
        request=row["request"],
        reply=row["reply"],
        error=row["error"],
        usage=Usage(
            row["input_tokens"] or 0, row["output_tokens"] or 0, row["cache_read_tokens"] or 0
        ),
        edits=edits,
        applied_at=_parse_ts(row["applied_at"]),
        reopened_from=row["reopened_from"],
        targets=None if row["targets"] is None else json.loads(row["targets"]),
        reasoning=cast("ReasoningEffort | None", row["reasoning"]),
        max_tokens=row["max_tokens"],
        provider=row["provider"],
        temperature=row["temperature"],
        min_p=row["min_p"],
        redo_of=row["redo_of"],
        editor_style=cast("EditorStyle | None", row["editor_style"]),
        retryable=bool(row["retryable"]),
    )


def _editor_from_json(value: str | None) -> EditorSettings | None:
    if value is None:
        return None
    data = cast("dict[str, Any]", json.loads(value))
    return EditorSettings(
        model_id=data["model_id"],
        instructions=data["instructions"],
        context_steps=data["context_steps"],
        recent_chapters=data["recent_chapters"],
        settings=StepSettings(**data["settings"]),
        style=data.get("style", "standard"),  # editors from before styles: the standard one
    )


def _previous_story_json(previous: PreviousStory) -> str:
    data = asdict(previous)
    data["changes"] = [[_ts(at), sees_all] for at, sees_all in previous.changes]
    return json.dumps(data)


def _previous_story_from_json(value: str | None) -> PreviousStory | None:
    if value is None:
        return None
    data = cast("dict[str, Any]", json.loads(value))
    changes: list[tuple[datetime, bool]] = []
    for at, sees_all in data.get("changes", ()):
        when = _parse_ts(at)
        assert when is not None
        changes.append((when, bool(sees_all)))
    return PreviousStory(
        title=data["title"],
        chapters=tuple(data["chapters"]),
        writer_sees_all=data["writer_sees_all"],
        run_id=data.get("run_id"),
        planning=tuple((label, text) for label, text in data.get("planning", ())),
        changes=tuple(changes),
        chapter_titles=tuple(data.get("chapter_titles", ())),
    )


def _lore_from_json(value: str | None) -> Lore | None:
    if value is None:
        return None
    data = cast("dict[str, Any]", json.loads(value))
    return Lore(
        path=data["path"],
        files=tuple((path, text) for path, text in data["files"]),
        glossary=tuple(
            GlossaryTerm(term["name"], tuple(term["aliases"]), term["definition"])
            for term in data["glossary"]
        ),
        name=data.get("name", ""),
        setting_id=data.get("setting_id"),
        attached=bool(data.get("attached", False)),
        additions=tuple(read) if (read := data.get("additions")) is not None else None,
        left_out=tuple(data.get("left_out", ())),
    )


def _version_from_row(row: sqlite3.Row) -> StepVersion:
    created_at = _parse_ts(row["created_at"])
    assert created_at is not None
    edits = cast("list[dict[str, Any]]", json.loads(row["edits"]))
    return StepVersion(
        version=row["version"],
        source=cast("VersionSource", row["source"]),
        model_id=row["model_id"],
        output=row["output"],
        created_at=created_at,
        feedback=row["feedback"],
        prompt=row["prompt"],
        edits=[StepEdit(**edit) for edit in edits],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        cache_read_tokens=row["cache_read_tokens"],
        proposals=_proposals_from_json(row["proposals"]),
        editor=_editor_from_json(row["editor_json"]),
        restored_from=row["restored_from"],
        provider=row["provider"],
        chapter_title=row["chapter_title"],
    )


def _proposals_from_json(value: str | None) -> list[ProposedEdit] | None:
    if value is None:
        return None
    items = cast("list[dict[str, str]]", json.loads(value))
    return [
        ProposedEdit(
            StepEdit(find=item["find"], replace=item["replace"], reason=item["reason"]),
            cast("EditStatus", item["status"]),
            item.get("comment"),
        )
        for item in items
    ]


def _step_from_row(row: sqlite3.Row, versions: list[StepVersion]) -> StepRecord:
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
        cache_read_tokens=row["cache_read_tokens"],
        versions=versions,
        rewrite=bool(row["rewrite"]),
        review_required=bool(row["review_required"]),
        editor=_editor_from_json(row["editor_json"]),
        accepting=bool(row["accepting"]),
        chapter_title=row["chapter_title"],
    )
