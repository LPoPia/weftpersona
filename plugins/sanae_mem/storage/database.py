from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from datetime import date, datetime
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypeGuard, TypeVar

from ..infra.atomic_io import atomic_write_text
from ..infra.sleep_rhythm import SleepRhythmState, SleepRhythmStore

T = TypeVar("T")
SqlParams = Sequence[Any] | Mapping[str, Any]


def _configure_connection(
    conn: sqlite3.Connection,
    *,
    readonly: bool = False,
    wal: bool = True,
) -> sqlite3.Connection:
    """Apply standard PRAGMAs and Row factory to a SQLite connection."""
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    if readonly:
        conn.execute("PRAGMA foreign_keys=ON")
        # A restricted reader can start before the first writable schema upgrade.
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if 8 <= version < 15:
            conn.execute(
                """CREATE TEMP VIEW events AS
                   SELECT *, '' AS claim_kind, '' AS claim_subject, '' AS claim_certainty,
                          NULL AS superseded_by, '' AS supersession_kind FROM main.events"""
            )
        if 8 <= version < 16:
            _legacy_source_views(conn)
        conn.execute("PRAGMA query_only=ON")
        return conn
    if wal:
        for attempt in range(10):
            try:
                row = conn.execute("PRAGMA journal_mode").fetchone()
                mode = str(row[0]).lower() if row is not None else ""
                if mode == "wal":
                    break
                conn.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" not in msg and "busy" not in msg) or attempt == 9:
                    raise
                time.sleep(0.02 * (attempt + 1))
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _connect_database(
    path: Path | str, *, readonly: bool = False, create: bool = False, wal: bool = True
) -> sqlite3.Connection:
    file = Path(path)
    if create:
        file.parent.mkdir(parents=True, exist_ok=True)
        target = str(file)
    else:
        mode = "ro" if readonly else "rw"
        target = f"{file.resolve().as_uri()}?mode={mode}"
    conn = sqlite3.connect(
        target, uri=not create, timeout=10.0, check_same_thread=False
    )
    try:
        return _configure_connection(conn, readonly=readonly, wal=wal)
    except BaseException:
        conn.close()
        raise


def connect_readonly(path: Path | str) -> sqlite3.Connection:
    return _connect_database(path, readonly=True)


def connect_readwrite(
    path: Path | str, *, create: bool = True, wal: bool = True
) -> sqlite3.Connection:
    return _connect_database(path, create=create, wal=wal)


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            """SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?1
               UNION ALL SELECT 1 FROM sqlite_temp_schema
               WHERE type IN ('table','view') AND name=?1""",
            (name,),
        ).fetchone()
        is not None
    )


def owner_predicate(
    owners: Sequence[str], *, column: str = "owner_key"
) -> tuple[str, list[str]]:
    """Translate authorized owner keys into a fail-closed SQL predicate."""
    if not owners:
        return "0", []
    return f"{column} IN ({','.join('?' for _ in owners)})", list(owners)


class _ThreadReadState(threading.local):
    readonly: sqlite3.Connection | None = None


class SqliteFacade:
    """One writer with nested savepoints and independent thread-local readers."""

    def __init__(
        self,
        *,
        lock: threading.RLock | None = None,
        conn: sqlite3.Connection | None = None,
        db_path: Path | str | None = None,
    ) -> None:
        self._lock = lock if lock is not None else threading.RLock()
        self._metadata_lock = threading.Lock()
        self._thread_state = _ThreadReadState()
        self.attach(conn, db_path=db_path)

    @property
    def is_open(self) -> bool:
        if self._thread_state.readonly is not None:
            return True
        with self._metadata_lock:
            return self._metadata[0]

    @property
    def connection(self) -> sqlite3.Connection | None:
        with self.read_connection() as conn:
            return conn

    @property
    def db_path(self) -> Path | None:
        with self._metadata_lock:
            return self._metadata[1]

    @property
    def tx_depth(self) -> int:
        with self._lock:
            return self._tx_depth

    def attach(
        self,
        conn: sqlite3.Connection | None,
        *,
        db_path: Path | str | None = None,
    ) -> None:
        with self._lock:
            if db_path is None and conn is not None:
                db_path = next(
                    (
                        row[2]
                        for row in conn.execute("PRAGMA database_list")
                        if row[1] == "main"
                    ),
                    None,
                )
            path = Path(db_path).resolve() if db_path else None
            self._owned_conn = conn
            self._tx_depth = 0
            with self._metadata_lock:
                self._metadata = (conn is not None, path)

    def close(self) -> None:
        with self._lock:
            with self._metadata_lock:
                self._metadata = (False, None)
            conn, self._owned_conn = self._owned_conn, None
            self._tx_depth = 0
            if conn is not None:
                try:
                    if conn.in_transaction:
                        conn.rollback()
                finally:
                    conn.close()

    def read(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        with self.read_connection(required=True) as conn:
            assert conn is not None
            return fn(conn)

    @contextmanager
    def read_connection(
        self, *, required: bool = False
    ) -> Iterator[sqlite3.Connection | None]:
        if self._thread_state.readonly is not None:
            yield self._thread_state.readonly
            return
        with self._lock:
            conn = self._owned_conn
            if required and conn is None:
                raise RuntimeError("SQLite connection is not open")
            yield conn

    def permission_reader(
        self, connection: sqlite3.Connection | None
    ) -> AbstractContextManager[sqlite3.Connection | None]:
        """Use the caller's write transaction, or read committed grants without its lock."""
        if connection is not None:
            return nullcontext(connection)
        return (
            self.thread_readonly()
            if self.db_path is not None
            else self.read_connection()
        )

    def read_optional(self, fn: Callable[[sqlite3.Connection | None], T]) -> T:
        with self.read_connection() as conn:
            return fn(conn)

    def fetchone(self, sql: str, params: SqlParams = ()) -> sqlite3.Row | None:
        return self.read(lambda conn: conn.execute(sql, params).fetchone())

    def fetchall(self, sql: str, params: SqlParams = ()) -> list[sqlite3.Row]:
        return self.read(lambda conn: conn.execute(sql, params).fetchall())

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Acquire the facade's reentrant lock without opening a transaction."""
        with self._lock:
            yield

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        if self._thread_state.readonly is not None:
            raise RuntimeError(
                "cannot open write transaction inside read-only thread scope"
            )
        with self._lock:
            conn = self._owned_conn
            if conn is None:
                raise RuntimeError("SQLite connection is not open")
            savepoint = f"_sanae_sp_{self._tx_depth}" if conn.in_transaction else ""
            conn.execute(f"SAVEPOINT {savepoint}" if savepoint else "BEGIN IMMEDIATE")
            self._tx_depth += 1
            try:
                yield conn
                if savepoint:
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                elif conn.in_transaction:
                    conn.commit()
            except BaseException:
                if conn.in_transaction:
                    if savepoint:
                        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                    else:
                        conn.rollback()
                raise
            finally:
                self._tx_depth -= 1

    def write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        with self.transaction() as conn:
            return fn(conn)

    def execute(self, sql: str, params: SqlParams = ()) -> sqlite3.Cursor:
        with self.transaction() as conn:
            return conn.execute(sql, params)

    @contextmanager
    def thread_readonly(
        self,
        *,
        deadline: float | None = None,
    ) -> Iterator[sqlite3.Connection | None]:
        if self._thread_state.readonly is not None:
            yield self._thread_state.readonly
            return
        with self._metadata_lock:
            is_open, path = self._metadata
        if not is_open:
            raise RuntimeError("SQLite connection is not open")
        if path is None or not path.is_file():
            yield None
            return
        conn = connect_readonly(path)
        try:
            if deadline is not None:
                conn.set_progress_handler(
                    lambda: int(time.monotonic() >= deadline), 5000
                )
            self._thread_state.readonly = conn
            yield conn
        finally:
            self._thread_state.readonly = None
            conn.close()


@contextmanager
def open_sleep_rhythm(data_dir: Path, profile_key: str) -> Iterator[SleepRhythmStore]:
    path = data_dir / "sanae.db"
    if path.is_file():
        with closing(connect_readwrite(path, create=False)) as connection:
            if supported_schema_version(connection) == CURRENT_SCHEMA_VERSION:
                yield SleepRhythmStore(connection, profile_key)
                return
    with closing(open_database(path)) as connection:
        yield SleepRhythmStore(connection, profile_key)


def read_sleep_rhythm(data_dir: Path, profile_key: str) -> SleepRhythmState | None:
    path = data_dir / "sanae.db"
    if not path.is_file():
        return None
    with closing(open_readonly_database(path)) as connection:
        if supported_schema_version(connection) != CURRENT_SCHEMA_VERSION:
            return None
        return SleepRhythmStore(connection, profile_key).view()


def supported_schema_version(conn: sqlite3.Connection) -> int:
    """Return a readable schema version, rejecting unsupported database states."""
    version, has_schema = conn.execute(
        "SELECT user_version, EXISTS(SELECT 1 FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%') "
        "FROM pragma_user_version"
    ).fetchone()
    if 8 <= version <= CURRENT_SCHEMA_VERSION:
        return int(version)
    if version > CURRENT_SCHEMA_VERSION:
        raise RuntimeError(
            f"sanae_mem schema version {version} is newer than supported "
            f"version {CURRENT_SCHEMA_VERSION}"
        )
    if version == 0 and not has_schema:
        return int(version)
    raise RuntimeError(
        f"sanae_mem schema version {version} is no longer supported. "
        "First upgrade it to v8 using commit db855b094e56ff595228b0fb3251d881e768ae52."
    )


def _check_existing_database(path: Path) -> None:
    wal = path.with_name(path.name + "-wal")
    shm = path.with_name(path.name + "-shm")
    journal = path.with_name(path.name + "-journal")
    for attempt in range(3):
        sidecars = tuple(sidecar for sidecar in (wal, journal) if sidecar.is_file())
        try:
            if wal in sidecars and shm.is_file():
                with closing(connect_readonly(path)) as conn:
                    supported_schema_version(conn)
            elif sidecars:
                # Recover an orphan journal on a disposable copy so SQLite never has to
                # create shared memory or recover pages next to the source.
                with TemporaryDirectory(prefix="vivemind-db-check-") as directory:
                    copy = Path(directory) / path.name
                    shutil.copyfile(path, copy)
                    for sidecar in sidecars:
                        shutil.copyfile(sidecar, copy.with_name(sidecar.name))
                    with closing(connect_readwrite(copy, wal=False)) as conn:
                        supported_schema_version(conn)
            else:
                # A checkpointed WAL database can create side files even with mode=ro.
                uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
                with closing(sqlite3.connect(uri, uri=True)) as conn:
                    supported_schema_version(conn)
        except FileNotFoundError as exc:
            # SQLite may checkpoint or finish rollback between seeing a sidecar
            # and opening it. Discard that copy and check the current layout.
            if (
                attempt == 2
                or exc.filename is None
                or Path(exc.filename) not in sidecars
            ):
                raise
        else:
            return


def open_database(
    path: Path | str,
    *,
    archive_dir: Path | str | None = None,
) -> sqlite3.Connection:
    """Open a supported database and ensure its current schema.

    Retires obsolete tables (such as ``free_think_reflections``) only after
    archiving any remaining rows to ``archive_dir`` (or a sibling
    ``memory-archive`` directory when not supplied).
    """
    database_path = Path(path)
    if database_path.is_file():
        _check_existing_database(database_path)
    conn = connect_readwrite(database_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            version = supported_schema_version(conn)
            if version != CURRENT_SCHEMA_VERSION or not _current_layout(conn):
                _install_schema(conn, version, database_path, archive_dir)
    except BaseException:
        conn.close()
        raise
    return conn


_ADDITIVE_COLUMNS = {
    "events": (
        "night_meme_reviewed_through",
        "claim_kind",
        "claim_subject",
        "claim_certainty",
        "superseded_by",
        "supersession_kind",
    ),
    "meme_records": (
        "tier",
        "visibility_scope",
        "evidence_status",
        "source_material_id",
    ),
    "impression_revisions": ("source_context",),
    "impression_night_evidence": ("outgoing_message_id",),
    "impression_night_recent": ("perspective",),
    "commitments": (
        "source_context",
        "private_probe_turn",
        "private_probe_at",
        "deadline_at",
    ),
    "cron_state_settlements": ("curiosity_snapshot",),
    "memory_staging": ("review_ready_at",),
    "inner_state_revisions": ("pending_spark_id", "pending_spark_text"),
    "sleep_rhythm_state": (
        "sleep_hours_accumulated",
        "wake_buffer_minutes",
        "sleep_kind",
        "sleep_need_hours",
        "goodnight_chat_turns",
    ),
    "sleep_wake_claims": ("afterglow",),
}


@cache
def _schema() -> tuple[tuple[str, ...], frozenset[str], dict[tuple[str, str], str]]:
    statements = []
    statement = ""
    for line in CURRENT_SCHEMA_SQL.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            statements.append(statement)
            statement = ""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(CURRENT_SCHEMA_SQL)
        conn.execute(_NIGHT_EVIDENCE_TIME_INDEX_SQL)
        names = frozenset(
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'"
            )
        )
        defaults = {}
        for table, additions in _ADDITIVE_COLUMNS.items():
            for _, column, data_type, required, default, _ in conn.execute(
                "SELECT * FROM pragma_table_info(?)", (table,)
            ):
                if column in additions:
                    defaults[table, column] = (
                        data_type
                        + (" NOT NULL" if required else "")
                        + (f" DEFAULT {default}" if default is not None else "")
                    )
        if len(defaults) != sum(map(len, _ADDITIVE_COLUMNS.values())):
            raise RuntimeError("current schema is missing a migratable column")
        return tuple(statements), names, defaults


def _missing_columns(
    conn: sqlite3.Connection,
    definitions: dict[tuple[str, str], str],
) -> dict[tuple[str, str], str]:
    tables = tuple(_ADDITIVE_COLUMNS)
    marks = ",".join("?" for _ in tables)
    columns = {
        (table, column)
        for table, column in conn.execute(
            f"""SELECT schema.name, info.name FROM sqlite_schema AS schema
                JOIN pragma_table_info(schema.name) AS info
                WHERE schema.type='table' AND schema.name IN ({marks})""",
            tables,
        )
    }
    return {
        key: definition for key, definition in definitions.items() if key not in columns
    }


_RETIRED_VIDEO_TRIGGERS = ("video_ai", "video_ad", "video_au")


def _current_layout(conn: sqlite3.Connection) -> bool:
    _, expected_names, additions = _schema()
    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema")}
    if (
        not expected_names <= names
        or names.intersection(_RETIRED_VIDEO_TRIGGERS)
        or "free_think_reflections" in names
        or "idx_impression_night_personal_occurrence" in names
        or _missing_columns(conn, additions)
    ):
        return False
    return not _legacy_night_unique_key(conn)


def _install_schema(
    conn: sqlite3.Connection,
    version: int,
    path: Path,
    archive_dir: Path | str | None,
) -> None:
    if version in (8, 9, 10, 11, 12, 13):
        _upgrade_daily_context(conn)
    if version < 15:
        conn.execute("DROP INDEX IF EXISTS idx_source_materials_dedup")
    for trigger in _RETIRED_VIDEO_TRIGGERS:
        conn.execute(f"DROP TRIGGER IF EXISTS {trigger}")
    old_references = version < 16 and _has_column(
        conn, "source_experiences", "watch_id"
    )
    if old_references:
        conn.execute("ALTER TABLE source_experiences RENAME TO source_experiences_v15")
    if version < 16 and table_exists(conn, "video_watches"):
        conn.execute("DROP INDEX IF EXISTS idx_video_watches_identity")
        conn.execute("DROP INDEX IF EXISTS idx_video_watches_scope")
        if not _has_column(conn, "video_watches", "source_plugin"):
            conn.execute(
                "ALTER TABLE video_watches ADD COLUMN source_plugin TEXT NOT NULL DEFAULT ''"
            )
        conn.execute(
            f"UPDATE video_watches SET source_plugin={_LEGACY_VIDEO_PLUGIN} WHERE source_plugin=''"
        )
    statements, _, additions = _schema()
    for statement in statements:
        conn.execute(statement)
    for (table, column), definition in _missing_columns(conn, additions).items():
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
    if old_references:
        conn.execute(
            "INSERT INTO source_experiences "
            + _legacy_contacts(conn, "source_experiences_v15")
        )
        conn.execute("DROP TABLE source_experiences_v15")
    elif version < 15:
        _backfill_video_watch_experiences(conn)
    if version in (8, 9):
        _rebuild_commitments_status_check(conn)
    _ensure_night_evidence_indexes(conn)
    _retire_free_think_reflections(conn, database_path=path, archive_dir=archive_dir)
    if version != CURRENT_SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version={CURRENT_SCHEMA_VERSION}")


# Only the legacy built-in video integration had a known source identity.
_LEGACY_VIDEO_PLUGIN = (
    "CASE WHEN platform='bilibili' THEN 'bilibili_public' ELSE '' END"
)


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM pragma_table_info(?) WHERE name=?", (table, column)
        ).fetchone()
        is not None
    )


def _legacy_contacts(conn: sqlite3.Connection, table: str) -> str:
    conn.create_function("legacy_session", 4, _legacy_session)
    # A v15 contact could point to both stores. Prefer an existing watch and
    # never fill its fields from the archive, even if both numeric IDs match.
    return f"""
        SELECT e.id,
               CASE WHEN w.id IS NOT NULL OR e.material_id IS NULL
                    THEN 'video' ELSE 'material' END AS store_kind,
               COALESCE(w.id, e.material_id, e.watch_id) AS target_id,
               COALESCE(w.source_plugin, m.source_plugin, '') AS source_plugin,
               e.platform, e.source_object_id, e.cid, e.owner_key, e.read_scope,
               e.receipt, e.observed_at, e.channel, e.actor, e.recommended_by,
               e.author, e.impression,
               legacy_session(w.raw_observation, w.session_id, w.watched_at, e.receipt) AS session_id,
               '' AS turn_id
          FROM main.{table} e
          LEFT JOIN video_watches w ON w.id=e.watch_id
          LEFT JOIN source_materials m ON w.id IS NULL AND m.id=e.material_id
    """


def _legacy_source_views(conn: sqlite3.Connection) -> None:
    has_watches = table_exists(conn, "video_watches")
    if has_watches and not _has_column(conn, "video_watches", "source_plugin"):
        conn.execute(
            f"""CREATE TEMP VIEW video_watches AS
                SELECT *, {_LEGACY_VIDEO_PLUGIN} AS source_plugin FROM main.video_watches"""
        )
    if _has_column(conn, "source_experiences", "watch_id"):
        conn.execute(
            "CREATE TEMP VIEW source_experiences AS "
            + _legacy_contacts(conn, "source_experiences")
        )
    elif not table_exists(conn, "source_experiences"):
        # The main file is mode=ro. Rebuild pre-v15 receipts in this connection only.
        conn.execute(
            _SOURCE_EXPERIENCES_SQL.replace("CREATE TABLE", "CREATE TEMP TABLE")
        )
        if has_watches:
            with conn:
                _backfill_video_watch_experiences(conn)


def _legacy_deliveries(
    raw: str, session: str, watched_at: str
) -> Iterator[tuple[str, str, str, str]]:
    try:
        observation = json.loads(raw)
    except (TypeError, ValueError):
        return
    if not isinstance(observation, dict):
        return
    author = str(observation.get("author_uid") or "")
    deliveries = observation.get("_watch_deliveries")
    found = False
    if isinstance(deliveries, list):
        for item in deliveries:
            if not isinstance(item, dict):
                continue
            receipt = item.get("receipt_id")
            session_id = item.get("session_id")
            observed_at = item.get("watched_at")
            if (
                _valid_watch_receipt(receipt)
                and isinstance(session_id, str)
                and session_id.strip()
                and _valid_watch_date(observed_at)
            ):
                found = True
                yield receipt, session_id, observed_at, author
    last = observation.get("_watch_receipt")
    if (
        not found
        and _valid_watch_receipt(last)
        and session.strip()
        and _valid_watch_date(watched_at)
    ):
        yield last, session, watched_at, author


def _legacy_session(raw: str, session: str, watched_at: str, receipt: str) -> str:
    if raw:
        for evidence, session_id, _, _ in _legacy_deliveries(raw, session, watched_at):
            if receipt == evidence:
                return session_id
    return ""


def _backfill_video_watch_experiences(conn: sqlite3.Connection) -> None:
    """Restore legacy watch experiences backed by verifiable delivery evidence."""
    watches = conn.execute(
        """SELECT id, source_plugin, platform, source_object_id, cid, owner_key, read_scope,
                  raw_observation, watched_at, session_id
             FROM video_watches
            WHERE raw_observation <> ''"""
    )
    for watch in watches:
        for receipt, session_id, observed_at, author in _legacy_deliveries(
            watch["raw_observation"], watch["session_id"], watch["watched_at"]
        ):
            conn.execute(
                """INSERT INTO source_experiences(
                       store_kind, target_id, source_plugin, platform, source_object_id, cid,
                       owner_key, read_scope, receipt, observed_at, channel, actor, author, session_id)
                   VALUES ('video', ?, ?, ?, ?, ?, ?, ?, ?, ?, 'video', '', ?, ?)
                   ON CONFLICT DO NOTHING""",
                (
                    watch["id"],
                    watch["source_plugin"],
                    watch["platform"],
                    watch["source_object_id"],
                    watch["cid"] or "",
                    watch["owner_key"],
                    watch["read_scope"],
                    receipt,
                    observed_at,
                    author,
                    session_id,
                ),
            )


def _valid_watch_receipt(receipt: object) -> TypeGuard[str]:
    return (
        isinstance(receipt, str)
        and len(receipt) == 32
        and all(character in "0123456789abcdef" for character in receipt)
    )


def _valid_watch_date(value: object) -> TypeGuard[str]:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _retire_free_think_reflections(
    conn: sqlite3.Connection,
    *,
    database_path: Path,
    archive_dir: Path | str | None,
) -> None:
    """Archive any legacy ``free_think_reflections`` rows before dropping the retired table."""
    if not table_exists(conn, "free_think_reflections"):
        return
    rows = conn.execute(
        """SELECT owner_key, execution_id, job_id, session_id, finished_at, reflection, created_at
           FROM free_think_reflections
           ORDER BY finished_at, owner_key, execution_id"""
    ).fetchall()
    if rows:
        target_dir = (
            Path(archive_dir)
            if archive_dir is not None
            else database_path.resolve().parent / "memory-archive"
        )
        archive_path = target_dir / "free_think_reflections-archived.jsonl"
        archived_at = datetime.now().astimezone().isoformat()
        existing_lines: list[str] = []
        seen_keys: set[tuple[str, str]] = set()
        if archive_path.is_file():
            for raw_line in archive_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                existing_lines.append(line)
                try:
                    parsed = json.loads(line)
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    seen_keys.add(
                        (
                            str(parsed.get("owner_key") or ""),
                            str(parsed.get("execution_id") or ""),
                        )
                    )
        new_records = [
            json.dumps(
                {
                    "archived_at": archived_at,
                    "table": "free_think_reflections",
                    **dict(row),
                },
                ensure_ascii=False,
            )
            for row in rows
            if (str(row["owner_key"]), str(row["execution_id"])) not in seen_keys
        ]
        if new_records:
            atomic_write_text(
                archive_path, "\n".join([*existing_lines, *new_records]) + "\n"
            )
    conn.execute("DROP INDEX IF EXISTS idx_free_think_reflections_owner_time")
    conn.execute("DROP TABLE free_think_reflections")


def _rebuild_legacy_table(
    conn: sqlite3.Connection,
    table: str,
    ddl: str,
    columns: str,
    *,
    autoincrement: bool = False,
) -> None:
    replacement = table + "_replacement"
    sequence = (
        conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name=?", (table,)
        ).fetchone()
        if autoincrement
        else None
    )
    conn.execute(ddl.replace(f"{table} (", f"{replacement} (", 1))
    conn.execute(f"INSERT INTO {replacement} ({columns}) SELECT {columns} FROM {table}")
    conn.execute(f"DROP TABLE {table}")
    conn.execute(f"ALTER TABLE {replacement} RENAME TO {table}")
    if sequence is not None:
        updated = conn.execute(
            "UPDATE sqlite_sequence SET seq=MAX(seq, ?) WHERE name=?",
            (sequence[0], table),
        )
        if not updated.rowcount:
            conn.execute(
                "INSERT INTO sqlite_sequence(name,seq) VALUES (?,?)",
                (table, sequence[0]),
            )


def _upgrade_daily_context(conn: sqlite3.Connection) -> None:
    existing = {
        row[1]
        for row in conn.execute("SELECT * FROM pragma_table_info('daily_context')")
    }
    if not existing:
        return
    base_columns = (
        "entry_id",
        "owner_key",
        "profile_key",
        "kind",
        "slot",
        "text",
        "opened_on",
        "expires_on",
        "source_quote",
        "source_turn",
        "source_kind",
        "author_kind",
        "topics",
        "source_ref",
        "status",
        "version",
        "created_at",
        "updated_at",
    )
    columns = ", ".join(column for column in base_columns if column in existing)
    _rebuild_legacy_table(
        conn,
        "daily_context",
        _DAILY_CONTEXT_TABLE_SQL,
        columns,
        autoincrement=True,
    )


def _legacy_night_unique_key(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            """SELECT 1 FROM pragma_index_list('impression_night_evidence') AS indexes
           WHERE indexes.origin='u' AND (
               SELECT group_concat(name, ',') FROM
                 (SELECT name FROM pragma_index_info(indexes.name) ORDER BY seqno)
           )='profile_key,owner_key,perspective,topic,episode' LIMIT 1"""
        ).fetchone()
        is not None
    )


def _ensure_night_evidence_indexes(conn: sqlite3.Connection) -> None:
    legacy_personal_index = "idx_impression_night_personal_occurrence"
    has_legacy_key = _legacy_night_unique_key(conn)
    has_legacy_personal_index = (
        conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='index' AND name=?",
            (legacy_personal_index,),
        ).fetchone()
        is not None
    )
    if has_legacy_key or has_legacy_personal_index:
        _repair_night_recent_occurrence_days(conn)
    if has_legacy_key:
        _rebuild_legacy_table(
            conn,
            "impression_night_evidence",
            _NIGHT_EVIDENCE_TABLE_SQL,
            "profile_key, owner_key, turn_id, platform, incoming_message_id, delivered_at, "
            "report_day, episode, perspective, topic, quote, reply_quote, outgoing_message_id",
        )
    if has_legacy_personal_index:
        conn.execute(f"DROP INDEX IF EXISTS {legacy_personal_index}")
    conn.execute(_NIGHT_EVIDENCE_TIME_INDEX_SQL)


def _repair_night_recent_occurrence_days(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        """SELECT profile_key, owner_key, episode, evidence FROM impression_night_recent
           WHERE perspective='relationship' AND episode<>''"""
    ).fetchall()
    for profile_key, owner_key, published_day, raw_evidence in rows:
        try:
            evidence = json.loads(raw_evidence)
        except json.JSONDecodeError:
            continue
        if (
            not isinstance(evidence, list)
            or len(evidence) != 2
            or any(
                not isinstance(item, dict)
                or item.get("perspective") != "relationship"
                or not item.get("message_id")
                or not item.get("delivery_id")
                for item in evidence
            )
        ):
            continue
        try:
            dates = [
                (
                    date.fromisoformat(item.get("episode")),
                    date.fromisoformat(item.get("sleep_day")),
                )
                for item in evidence
            ]
        except (TypeError, ValueError):
            continue
        days = {sleep_day for _, sleep_day in dates}
        if (
            len(days) != 2
            or any(
                (calendar_day - sleep_day).days not in (0, 1)
                for calendar_day, sleep_day in dates
            )
            or max(calendar_day for calendar_day, _ in dates).isoformat()
            != published_day
        ):
            continue
        corrected_day = max(days).isoformat()
        if corrected_day < published_day:
            conn.execute(
                """UPDATE impression_night_recent SET episode=?
                   WHERE profile_key=? AND owner_key=?""",
                (corrected_day, profile_key, owner_key),
            )


def open_readonly_database(path: Path | str) -> sqlite3.Connection:
    """Open an existing DB read-only, or an in-memory read-only schema if absent."""
    database_path = Path(path)
    if database_path.is_file():
        _check_existing_database(database_path)
        return connect_readonly(database_path)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        for statement in _schema()[0]:
            conn.execute(statement)
        conn.execute(_NIGHT_EVIDENCE_TIME_INDEX_SQL)
        conn.execute(f"PRAGMA user_version={CURRENT_SCHEMA_VERSION}")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA query_only=ON")
    except BaseException:
        conn.close()
        raise
    return conn


CURRENT_SCHEMA_VERSION = 16


def _rebuild_commitments_status_check(conn: sqlite3.Connection) -> None:
    # The installed schema has no FK to or from this table. Leave enforcement
    # enabled for unrelated tables and refuse an unexpected reference before DROP.
    linked = conn.execute("""
        SELECT schema.name FROM sqlite_schema AS schema
        JOIN pragma_foreign_key_list(schema.name) AS link
        WHERE schema.type='table' AND (schema.name='commitments' OR link."table"='commitments')
        LIMIT 1
    """).fetchone()
    if linked is not None:
        raise RuntimeError("commitments migration found an unexpected foreign key")
    _rebuild_legacy_table(
        conn,
        "commitments",
        _COMMITMENTS_TABLE_SQL,
        "id, owner_key, text, masked_text, source_quote, turn_id, status, version, created_at, "
        "updated_at, fulfilled_at, cancelled_at, resolution_evidence, source_context, "
        "private_probe_turn, private_probe_at, deadline_at",
        autoincrement=True,
    )
    for statement in _COMMITMENTS_INDEXES_SQL.strip().split(";"):
        if statement.strip():
            conn.execute(statement)


_NIGHT_EVIDENCE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS impression_night_evidence (
    profile_key TEXT NOT NULL,
    owner_key TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    incoming_message_id TEXT NOT NULL,
    delivered_at REAL NOT NULL,
    report_day TEXT NOT NULL,
    episode TEXT NOT NULL,
    perspective TEXT NOT NULL CHECK(perspective IN ('personal','relationship')),
    topic TEXT NOT NULL,
    quote TEXT NOT NULL,
    reply_quote TEXT NOT NULL,
    outgoing_message_id TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(profile_key, owner_key, turn_id),
    UNIQUE(profile_key, owner_key, platform, incoming_message_id)
);
"""
_NIGHT_EVIDENCE_TIME_INDEX_SQL = """CREATE INDEX IF NOT EXISTS idx_impression_night_evidence_time
                                   ON impression_night_evidence(profile_key, delivered_at)"""


_DAILY_CONTEXT_TABLE_SQL = """
                CREATE TABLE IF NOT EXISTS daily_context (
                  entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                  owner_key TEXT NOT NULL CHECK(owner_key <> ''),
                  profile_key TEXT NOT NULL CHECK(profile_key <> ''),
                  kind TEXT NOT NULL CHECK(kind IN ('DAILY_FACT','ACTIVE_CONSTRAINT','OPEN_THREAD','PRIVATE_NOTE','PRIVATE_SHARE','SELF_ACTIVITY')),
                  slot TEXT NOT NULL CHECK(slot <> ''),
                  text TEXT NOT NULL,
                  opened_on TEXT NOT NULL,
                  expires_on TEXT,
                  source_quote TEXT NOT NULL DEFAULT '',
                  source_turn TEXT NOT NULL DEFAULT '',
                  -- B2+（2026-10-06）：'statement'＝用户本轮明确陈述；'inference'＝由本轮证据
                  -- 推出的短期推测（渲染必须与事实分开、并标"未确认"）。老行一律默认
                  -- 'statement' —— 迁移前能进这张表的都来自用户明确陈述，语义有依据。
                  source_kind TEXT NOT NULL DEFAULT 'statement',
                  -- Who authored the daily statement. Old rows stay unknown; only a
                  -- verified fixed maintainer write records maintainer here.
                  author_kind TEXT NOT NULL DEFAULT 'unknown',
                  topics TEXT NOT NULL DEFAULT '[]',
                  source_ref TEXT NOT NULL DEFAULT '',
                  status TEXT NOT NULL CHECK(status IN ('active','superseded','closed','expired')),
                  version INTEGER NOT NULL DEFAULT 1,
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL
                );
"""


_NIGHT_HABIT_EVIDENCE_TABLE_SQL = (
    _NIGHT_EVIDENCE_TABLE_SQL.replace(
        "impression_night_evidence", "impression_habit_evidence"
    )
    .replace("IN ('personal','relationship')", "= 'habit'")
    .replace(
        "report_day TEXT NOT NULL,",
        "report_day TEXT NOT NULL, reported_at TEXT NOT NULL DEFAULT '',",
    )
)

_NIGHT_RECENT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS impression_night_recent (
    profile_key TEXT NOT NULL,
    owner_key TEXT NOT NULL,
    episode TEXT NOT NULL,
    text TEXT NOT NULL,
    evidence TEXT NOT NULL,
    published_at REAL NOT NULL,
    reviewed_through REAL NOT NULL,
    perspective TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(profile_key, owner_key)
);
"""


_COMMITMENTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS commitments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  owner_key TEXT NOT NULL CHECK(owner_key <> ''),
  text TEXT NOT NULL CHECK(text <> ''),
  masked_text TEXT NOT NULL DEFAULT '',
  source_quote TEXT NOT NULL DEFAULT '',
  turn_id TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL CHECK(status IN ('pending', 'fulfilled', 'cancelled', 'archived_stale')) DEFAULT 'pending',
  version INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  fulfilled_at TEXT,
  cancelled_at TEXT,
  resolution_evidence TEXT NOT NULL DEFAULT '',
  -- v5: canonical provenance JSON of the turn that made the promise. Empty = old private row.
  source_context TEXT NOT NULL DEFAULT '',
  private_probe_turn TEXT NOT NULL DEFAULT '',
  private_probe_at TEXT NOT NULL DEFAULT '',
  deadline_at TEXT
);
"""
_COMMITMENTS_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_commitments_owner_status
  ON commitments(owner_key, status);
CREATE INDEX IF NOT EXISTS idx_commitments_quote
  ON commitments(owner_key, source_quote);
"""

SOURCE_MATERIAL_CID_SQL = (
    "COALESCE(CASE WHEN json_valid(extra_metadata) "
    "THEN CAST(json_extract(extra_metadata, '$.cid') AS TEXT) END, '')"
)

_SOURCE_EXPERIENCES_SQL = """
CREATE TABLE IF NOT EXISTS source_experiences (
  id INTEGER PRIMARY KEY,
  store_kind TEXT NOT NULL CHECK(store_kind IN ('material','video')),
  target_id INTEGER NOT NULL,
  source_plugin TEXT NOT NULL DEFAULT '',
  platform TEXT NOT NULL,
  source_object_id TEXT NOT NULL,
  cid TEXT NOT NULL DEFAULT '',
  owner_key TEXT NOT NULL,
  read_scope TEXT NOT NULL,
  receipt TEXT NOT NULL CHECK(receipt <> ''),
  observed_at TEXT NOT NULL,
  channel TEXT NOT NULL,
  actor TEXT NOT NULL,
  recommended_by TEXT NOT NULL DEFAULT '',
  author TEXT NOT NULL DEFAULT '',
  impression TEXT NOT NULL DEFAULT '',
  session_id TEXT NOT NULL DEFAULT '',
  turn_id TEXT NOT NULL DEFAULT '',
  UNIQUE(store_kind, source_plugin, platform, source_object_id, cid, owner_key, read_scope, receipt)
);
"""

CURRENT_SCHEMA_SQL = (
    r"""
CREATE TABLE IF NOT EXISTS public_aftertaste (
    profile_key TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL,
    delivered_at REAL NOT NULL,
    text TEXT NOT NULL,
    source_context TEXT NOT NULL,
    consumed_at REAL
);

CREATE TABLE IF NOT EXISTS private_cue_spacing (
  profile_key TEXT NOT NULL,
  owner_key TEXT NOT NULL,
  turn_id TEXT NOT NULL,
  delivered_at REAL NOT NULL,
  intervening_turns TEXT NOT NULL DEFAULT '[]',
  PRIMARY KEY(profile_key, owner_key)
);
CREATE TABLE IF NOT EXISTS events (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  ts TEXT NOT NULL,
                  raw TEXT NOT NULL,
                  -- 2026-10-09 统一重构准备：raw＝原文全文（不截断）；summary＝展示／检索摘要。
                  summary TEXT DEFAULT '',
                  -- 2026-10-10：summary 的**来源**（后台限度标识；不进注入/展示）。
                  summary_source TEXT DEFAULT '',
                  keywords TEXT DEFAULT '',
                  importance REAL DEFAULT 0.5,
                  confidence REAL DEFAULT 0.6,
                  topic TEXT DEFAULT '',
                  ttl_expire TEXT,
                  asked INTEGER DEFAULT 0,
                  asked_at TEXT NOT NULL DEFAULT '',
                  blacklist INTEGER DEFAULT 0,
                  created_at TEXT NOT NULL,
                  updated_at TEXT,
                  vec BLOB,
                  session_id TEXT DEFAULT '',
                  tier TEXT DEFAULT 'short',
                  -- ⚠️ promoted_at 的**双语义**（2026-09-17 C 批收窄，历史不可分、不回填）：
                  --   历史语义＝「进过候选池」（mark_pending 也写它）⇒ 生产上存在
                  --   tier 仍为 'pending' 而 promoted_at 非空的行；
                  --   自 2026-09-17 起新写**只表示「确认晋升」**（long／important／distilled），
                  --   mark_pending 改写 staged_at。
                  --   ⇒ **不能再用 promoted_at 非空单独推出 tier**；判「是否确认晋升」必须同时看 tier。
                  promoted_at TEXT,
                  cross_session_hits INTEGER DEFAULT 0,
                  pending_to TEXT DEFAULT '',
                  distilled_at TEXT,
                  expired_at TEXT,
                  -- 间隔重激活半衰期：跨日有效召回次数、最后一次活跃时间戳、当前半衰期（天）。
                  recall_count INTEGER NOT NULL DEFAULT 0,
                  last_active_at TEXT NOT NULL DEFAULT '',
                  half_life_days REAL NOT NULL DEFAULT 14.0,
                  -- 曲线自己算出的 ttl_expire 的镜像。两者不一致＝显式参数或人工改期，
                  -- 读侧据此区分自然衰减与显式过期。
                  curve_ttl TEXT NOT NULL DEFAULT '',
                  original_fingerprint TEXT NOT NULL DEFAULT '',
                  -- Latest reviewed mention id, or -1 once this event has settled as a private meme.
                  night_meme_reviewed_through INTEGER NOT NULL DEFAULT 0,
                  a_conflict INTEGER NOT NULL DEFAULT 0,
                  affect INTEGER NOT NULL DEFAULT 0,
                  owner_key TEXT NOT NULL DEFAULT '',
                  source_snapshot TEXT NOT NULL DEFAULT '',
                  source_snapshot_sha256 TEXT NOT NULL DEFAULT '',
                  candidate_reason TEXT DEFAULT '',
                  staged_at TEXT,
                  promoted_reason TEXT DEFAULT '',
                  asked_via TEXT DEFAULT '',
                  asked_session TEXT DEFAULT '',
                  -- 公开交流批次（2026-10-13）：这条事件**当时的可信出处**（宿主接入层字段的
                  -- canonical JSON：kind/author_id/platform/ref/time/certainty/visibility）。
                  -- 旧行留空＝unknown，不批量猜填；它不是 USER 证言，也不由模型改。
                  source_context TEXT NOT NULL DEFAULT '',
                  -- 已由**可信层显式审阅**的公开投影。
                  -- 空＝没有公开视图 ⇒ 公开检索看不见这一行；公开检索只返回这一列，不返回
                  -- raw/summary 或任何后台快照。
                  public_excerpt TEXT NOT NULL DEFAULT '',
                  -- 个人经历主体／涉及对象／读取范围（2026-10-20 多用户第一批）。
                  -- 旧行全部留空＝unknown，不批量回填；owner_key 仍是用户隔离键，不承担这三者。
                  experience_subject TEXT NOT NULL DEFAULT '',
                  fact_subject TEXT NOT NULL DEFAULT '',
                  involved_owner_keys TEXT NOT NULL DEFAULT '',
                  read_scope TEXT NOT NULL DEFAULT '',
                  -- Host-only neutral safe view for another user's shared
                  -- interaction; never derived from that user's raw/summary/vec.
                  shared_view TEXT NOT NULL DEFAULT '',
                  claim_kind TEXT NOT NULL DEFAULT '',
                  claim_subject TEXT NOT NULL DEFAULT '',
                  claim_certainty TEXT NOT NULL DEFAULT '',
                  superseded_by INTEGER,
                  supersession_kind TEXT NOT NULL DEFAULT ''
                );
CREATE INDEX IF NOT EXISTS idx_events_owner_key ON events(owner_key);
CREATE INDEX IF NOT EXISTS idx_events_experience_subject ON events(experience_subject);
CREATE INDEX IF NOT EXISTS idx_events_self_attribution
    ON events(owner_key, experience_subject, fact_subject);

                -- Every original utterance in a near-duplicate group keeps its own immutable
                -- text, time and *optional* source proof; one event ID remains the recall unit.
                CREATE TABLE IF NOT EXISTS event_occurrences (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                  raw TEXT NOT NULL,
                  observed_at TEXT NOT NULL,
                  source_snapshot TEXT NOT NULL DEFAULT '',
                  source_snapshot_sha256 TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_event_occurrences_event
                  ON event_occurrences(event_id, id);
                CREATE VIRTUAL TABLE IF NOT EXISTS events_fts
                  USING fts5(raw, keywords, content='events', content_rowid='id');
                CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
                  INSERT INTO events_fts(rowid, raw, keywords) VALUES (new.id, new.raw, new.keywords);
                END;
                CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
                  INSERT INTO events_fts(events_fts, rowid, raw, keywords)
                    VALUES ('delete', old.id, old.raw, old.keywords);
                END;
                CREATE TRIGGER IF NOT EXISTS events_au AFTER UPDATE ON events BEGIN
                  INSERT INTO events_fts(events_fts, rowid, raw, keywords)
                    VALUES ('delete', old.id, old.raw, old.keywords);
                  INSERT INTO events_fts(rowid, raw, keywords) VALUES (new.id, new.raw, new.keywords);
                END;
                -- 梗与表情记忆区：独立于普通 events。文字/解释/别名/来源在这里，
                -- 素材原文件在 <data_dir>/memes/，同图按 sha256 去重；不建图片向量。
                CREATE TABLE IF NOT EXISTS meme_records (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  title TEXT NOT NULL DEFAULT '',
                  meaning TEXT NOT NULL DEFAULT '',
                  aliases TEXT NOT NULL DEFAULT '[]',
                  source TEXT NOT NULL DEFAULT '',
                  source_ref TEXT NOT NULL DEFAULT '',
                  source_time TEXT NOT NULL DEFAULT '',
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  vec BLOB,
                  owner_key TEXT NOT NULL DEFAULT '',
                  session_id TEXT NOT NULL DEFAULT '',
                  tier TEXT NOT NULL DEFAULT 'common',
                  visibility_scope TEXT NOT NULL DEFAULT 'private',
                  evidence_status TEXT NOT NULL DEFAULT 'uncertain',
                  source_material_id INTEGER
                );
                CREATE TABLE IF NOT EXISTS meme_assets (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  record_id INTEGER NOT NULL REFERENCES meme_records(id) ON DELETE CASCADE,
                  path TEXT NOT NULL,
                  sha256 TEXT NOT NULL UNIQUE,
                  mime TEXT NOT NULL,
                  bytes INTEGER NOT NULL DEFAULT 0,
                  width INTEGER NOT NULL DEFAULT 0,
                  height INTEGER NOT NULL DEFAULT 0,
                  created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_meme_assets_record
                  ON meme_assets(record_id);
                CREATE TABLE IF NOT EXISTS meme_forgotten (
                  fingerprint TEXT PRIMARY KEY,
                  created_at TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS meme_fts
                  USING fts5(title, meaning, aliases, content='meme_records', content_rowid='id');
                CREATE TRIGGER IF NOT EXISTS meme_ai AFTER INSERT ON meme_records BEGIN
                  INSERT INTO meme_fts(rowid, title, meaning, aliases)
                    VALUES (new.id, new.title, new.meaning, new.aliases);
                END;
                CREATE TRIGGER IF NOT EXISTS meme_ad AFTER DELETE ON meme_records BEGIN
                  INSERT INTO meme_fts(meme_fts, rowid, title, meaning, aliases)
                    VALUES ('delete', old.id, old.title, old.meaning, old.aliases);
                END;
                CREATE TRIGGER IF NOT EXISTS meme_au AFTER UPDATE ON meme_records BEGIN
                  INSERT INTO meme_fts(meme_fts, rowid, title, meaning, aliases)
                    VALUES ('delete', old.id, old.title, old.meaning, old.aliases);
                  INSERT INTO meme_fts(rowid, title, meaning, aliases)
                    VALUES (new.id, new.title, new.meaning, new.aliases);
                END;
                CREATE TABLE IF NOT EXISTS forgotten (
                  fingerprint TEXT PRIMARY KEY,
                  created_at TEXT NOT NULL
                );
                -- 核心①（2026-10-09 返工）：长期候选的**语义审核结果**由后端真实生成并保全。
                -- 它把「实际候选正文 hash ＋ 固定目标 ＋ 事件 id/全文 hash/版本 ＋ 审核当时的常驻
                -- baseline」绑在一起；审批重放只能按这张记录核对，**不接受调用方自报 duty/hash**。
                -- 换正文／换目标／换事件／常驻变了 ⇒ 记录对不上 ⇒ 重放拒写并要求重新审核。
                CREATE TABLE IF NOT EXISTS event_reviews (
                  event_id INTEGER NOT NULL,
                  review_sha256 TEXT NOT NULL,
                  target TEXT NOT NULL,
                  duty TEXT NOT NULL,
                  content_sha256 TEXT NOT NULL,
                  event_sha256 TEXT NOT NULL,
                  event_version TEXT NOT NULL DEFAULT '',
                  baseline_sha256 TEXT NOT NULL DEFAULT '',
                  source_kind TEXT NOT NULL DEFAULT 'unknown',
                  significance TEXT NOT NULL DEFAULT '',
                  -- 审核过的**候选正文**（插件内部绑定/复用；不进注入、不进报告、面板不出）。
                  -- 它只用于「同一事件同一版本不重复花一次辅助调用」与提案文本的忠实回放。
                  reviewed_text TEXT NOT NULL DEFAULT '',
                  -- Evidence IDs and fingerprints of the event text, version and source snapshot.
                  evidence_group TEXT NOT NULL DEFAULT '',
                  reviewed_at TEXT NOT NULL,
                  PRIMARY KEY (event_id, review_sha256)
                );
                -- Audit-only support links; USER prose stays short and is never auto-edited.
                -- A recognition has at most three CURRENT representative event references.
                CREATE TABLE IF NOT EXISTS recognition_review_targets (
                  review_sha256 TEXT PRIMARY KEY,
                  covered_sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recognition_evidence (
                  recognition_sha256 TEXT NOT NULL,
                  event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE RESTRICT,
                  review_sha256 TEXT NOT NULL,
                  linked_at TEXT NOT NULL,
                  PRIMARY KEY (recognition_sha256, event_id)
                );
                CREATE TABLE IF NOT EXISTS inner_state_revisions (
                  profile_key TEXT NOT NULL CHECK(profile_key <> ''),
                  revision INTEGER NOT NULL CHECK(revision > 0),
                  text TEXT NOT NULL,
                  recent_words TEXT NOT NULL,
                  -- 2026-11-06: the moment the current words were picked up verbatim.
                  -- Rows written before the split keep NULL and read as felt_at.
                  recent_words_at REAL,
                  variables TEXT NOT NULL,
                  felt_at REAL NOT NULL,
                  updated_at REAL NOT NULL,
                  processed_at REAL,
                  source TEXT NOT NULL CHECK(source IN ('manual','flash')),
                  thought_source TEXT NOT NULL CHECK(thought_source IN ('manual','flash')),
                  turn_id TEXT NOT NULL,
                  changed INTEGER NOT NULL CHECK(changed IN (0,1)),
                  last_spark_at REAL NOT NULL DEFAULT 0.0,
                  -- Author of text/recent_words. Empty = pre-owner legacy row; it keeps
                  -- its verbatim text and slow variables but is never claimed or shown.
                  owner_key TEXT NOT NULL DEFAULT '',
                  -- 'private' rows belong to one verified owner. 'internal' rows are the
                  -- trusted autonomous heart, unbound to any person: never rendered into
                  -- a conversation, world block, shared projection or journal.
                  visibility TEXT NOT NULL DEFAULT 'private',
                  pending_spark_id TEXT NOT NULL DEFAULT '',
                  pending_spark_text TEXT NOT NULL DEFAULT '',
                  PRIMARY KEY(profile_key, revision)
                );
                -- Host-only common view for people who are not the author of the
                -- current private revision. Written only by the independent shared
                -- call whose payload has no private inputs.
                CREATE TABLE IF NOT EXISTS inner_state_shared (
                  profile_key TEXT PRIMARY KEY CHECK(profile_key <> ''),
                  text TEXT NOT NULL,
                  variables TEXT NOT NULL,
                  felt_at REAL NOT NULL,
                  updated_at REAL NOT NULL,
                  source_revision INTEGER NOT NULL DEFAULT 0
                );
                -- B2（2026-10-05）当日上下文独立小表：不扩 events、不进召回/晋升/蒸馏。
                -- 作用域与 events 不同：owner_key/profile_key 必须非空（缺一个就 fail-closed，
                -- 绝不落到 events 允许的空 owner 共享桶）。同槽同时只允许一条 active（部分唯一索引）。
"""
    + _DAILY_CONTEXT_TABLE_SQL
    + r"""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_daily_context_active_slot
                  ON daily_context(owner_key, profile_key, kind, slot) WHERE status='active';
                CREATE INDEX IF NOT EXISTS idx_daily_context_scope
                  ON daily_context(owner_key, profile_key, status);
                CREATE INDEX IF NOT EXISTS idx_daily_context_day
                  ON daily_context(owner_key, profile_key, opened_on);

CREATE TABLE IF NOT EXISTS impression_revisions (
    profile_key TEXT NOT NULL,
    owner_key TEXT NOT NULL,
    revision INTEGER NOT NULL,
    text TEXT NOT NULL,
    speaker TEXT NOT NULL,
    evidence TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    updated_at REAL NOT NULL,
    recorded_at REAL NOT NULL,
    baseline TEXT,
    recent TEXT,
    -- v5: the same canonical provenance JSON as events.source_context, so a group-scoped
    -- impression keeps its real speaker, chat/thread and message. Empty = old private row
    -- whose provenance was never recorded (unknown, never backfilled).
    source_context TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(profile_key, owner_key, revision)
);

"""
    + _NIGHT_EVIDENCE_TABLE_SQL
    + _NIGHT_HABIT_EVIDENCE_TABLE_SQL
    + _NIGHT_RECENT_TABLE_SQL
    + (
        _NIGHT_RECENT_TABLE_SQL.replace(
            "impression_night_recent", "impression_habit_recent"
        ).replace(
            "PRIMARY KEY(profile_key, owner_key)",
            "superseded_revision INTEGER NOT NULL DEFAULT 0, superseded_text TEXT NOT NULL DEFAULT '', "
            "PRIMARY KEY(profile_key, owner_key)",
        )
    )
    + """

"""
    + _COMMITMENTS_TABLE_SQL
    + _COMMITMENTS_INDEXES_SQL
    + """
CREATE TABLE IF NOT EXISTS video_watches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bvid TEXT NOT NULL,
  source_plugin TEXT NOT NULL DEFAULT '',
  platform TEXT NOT NULL DEFAULT 'bilibili',
  source_object_id TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL DEFAULT '',
  cid TEXT NOT NULL DEFAULT '',
  mode TEXT NOT NULL DEFAULT '',
  analysis TEXT NOT NULL DEFAULT '',
  captions TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL DEFAULT '',
  source_context TEXT NOT NULL DEFAULT '',
  raw_observation TEXT NOT NULL DEFAULT '',
  read_scope TEXT NOT NULL DEFAULT '',
  public_excerpt TEXT NOT NULL DEFAULT '',
  owner_key TEXT NOT NULL DEFAULT '',
  session_id TEXT NOT NULL DEFAULT '',
  watched_at TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_video_watches_bvid ON video_watches(bvid);
CREATE INDEX IF NOT EXISTS idx_video_watches_identity
    ON video_watches(source_plugin, platform, source_object_id, cid, owner_key);
CREATE INDEX IF NOT EXISTS idx_video_watches_watched ON video_watches(watched_at);
CREATE INDEX IF NOT EXISTS idx_video_watches_owner ON video_watches(owner_key);
CREATE UNIQUE INDEX IF NOT EXISTS idx_video_watches_scope
    ON video_watches(source_plugin, platform, source_object_id, cid, owner_key, read_scope)
    WHERE source_object_id <> '';

CREATE TABLE IF NOT EXISTS memory_axis_mentions (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  owner_key TEXT NOT NULL CHECK(owner_key <> ''),
                  turn_id TEXT NOT NULL CHECK(turn_id <> ''),
                  event_id INTEGER,
                  channel TEXT NOT NULL CHECK(channel IN
                    ('delivered_remention','inner_state_flash','explicit_save')),
                  sleep_day TEXT NOT NULL,
                  observed_at TEXT NOT NULL,
                  delivered_at TEXT NOT NULL DEFAULT '',
                  user_quote TEXT NOT NULL,
                  assistant_quote TEXT NOT NULL,
                  user_sha256 TEXT NOT NULL,
                  assistant_sha256 TEXT NOT NULL,
                  stage TEXT NOT NULL CHECK(stage IN ('instant','medium','long')),
                  evidence_json TEXT NOT NULL DEFAULT '',
                  created_at TEXT NOT NULL,
                  UNIQUE(owner_key, turn_id, channel)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_axis_one_event_day
                  ON memory_axis_mentions(owner_key, event_id, channel, sleep_day)
                  WHERE event_id IS NOT NULL;
                CREATE INDEX IF NOT EXISTS idx_memory_axis_owner_day
                  ON memory_axis_mentions(owner_key, sleep_day, id);
                CREATE TABLE IF NOT EXISTS memory_axis_promotions (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  owner_key TEXT NOT NULL CHECK(owner_key <> ''),
                  event_id INTEGER NOT NULL,
                  channel TEXT NOT NULL CHECK(channel IN
                    ('delivered_remention','inner_state_flash','explicit_save')),
                  mention_id INTEGER,
                  previous_tier TEXT NOT NULL DEFAULT '',
                  promoted_at TEXT NOT NULL,
                  UNIQUE(owner_key, event_id, channel)
                );
                CREATE INDEX IF NOT EXISTS idx_memory_axis_promotions_event
                  ON memory_axis_promotions(owner_key, event_id);
                CREATE TABLE IF NOT EXISTS memory_axis_watermarks (
                  owner_key TEXT NOT NULL CHECK(owner_key <> ''),
                  channel TEXT NOT NULL CHECK(channel IN
                    ('delivered_remention','inner_state_flash','explicit_save')),
                  last_delivered_at TEXT NOT NULL DEFAULT '',
                  last_turn_id TEXT NOT NULL DEFAULT '',
                  last_sleep_day TEXT NOT NULL DEFAULT '',
                  last_error TEXT NOT NULL DEFAULT '',
                  failed_count INTEGER NOT NULL DEFAULT 0,
                  updated_at TEXT NOT NULL,
                  PRIMARY KEY(owner_key, channel)
                );
                CREATE TABLE IF NOT EXISTS nightly_journal_runs (
                  owner_key TEXT NOT NULL CHECK(owner_key <> ''),
                  day TEXT NOT NULL CHECK(day <> ''),
                  status TEXT NOT NULL CHECK(status IN ('running','completed','failed')),
                  entry_sha256 TEXT NOT NULL DEFAULT '',
                  attempts INTEGER NOT NULL DEFAULT 0,
                  last_error TEXT NOT NULL DEFAULT '',
                  completed_at TEXT NOT NULL DEFAULT '',
                  updated_at TEXT NOT NULL,
                  PRIMARY KEY(owner_key, day)
                );
                CREATE TABLE IF NOT EXISTS sleep_wake_claims (
                  profile TEXT NOT NULL CHECK(profile <> ''),
                  owner_key TEXT NOT NULL CHECK(owner_key <> ''),
                  sleep_day TEXT NOT NULL CHECK(sleep_day <> ''),
                  status TEXT NOT NULL CHECK(status IN ('running','completed','failed')),
                  llm_error TEXT NOT NULL DEFAULT '',
                  last_error TEXT NOT NULL DEFAULT '',
                  afterglow TEXT NOT NULL DEFAULT '',
                  updated_at TEXT NOT NULL,
                  PRIMARY KEY(profile, owner_key, sleep_day)
                );
                CREATE TABLE IF NOT EXISTS source_materials (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  owner_key TEXT NOT NULL DEFAULT '',
                  session_id TEXT NOT NULL DEFAULT '',
                  source_plugin TEXT NOT NULL,
                  platform TEXT NOT NULL,
                  source_object_id TEXT NOT NULL DEFAULT '',
                  material_kind TEXT NOT NULL CHECK(material_kind IN ('raw', 'processed')),
                  author TEXT,
                  occurred_at TEXT,
                  collected_at TEXT,
                  privacy_scope TEXT NOT NULL CHECK(privacy_scope IN ('private', 'restricted', 'public')),
                  processing_type TEXT,
                  processing_version TEXT,
                  raw_locator TEXT,
                  credibility TEXT NOT NULL CHECK(credibility IN ('verified_raw', 'derived_processed', 'unverified_external')),
                  user_md_eligible INTEGER NOT NULL DEFAULT 0 CHECK(user_md_eligible = 0),
                  verbatim_eligible INTEGER NOT NULL DEFAULT 0 CHECK(verbatim_eligible IN (0, 1)),
                  title TEXT NOT NULL DEFAULT '',
                  content TEXT NOT NULL,
                  content_sha256 TEXT NOT NULL,
                  extra_metadata TEXT NOT NULL DEFAULT '{}',
                  linked_event_id INTEGER,
                  ingested_at TEXT NOT NULL
                );
"""
    + f"""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_source_materials_dedup
                  ON source_materials(
                    owner_key,
                    source_plugin,
                    platform,
                    source_object_id,
                    material_kind,
                    COALESCE(processing_type, ''),
                    privacy_scope,
                    COALESCE(processing_version, ''),
                    {SOURCE_MATERIAL_CID_SQL},
                    content_sha256
                  );
                CREATE INDEX IF NOT EXISTS idx_source_materials_lookup
                  ON source_materials(owner_key, platform, source_object_id, material_kind);
"""
    + _SOURCE_EXPERIENCES_SQL
)

RECEIPT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS session_reply_watermarks (
    owner_key TEXT NOT NULL CHECK(owner_key <> ''),
    session_id TEXT NOT NULL CHECK(session_id <> ''),
    platform TEXT NOT NULL DEFAULT '',
    delivered_at REAL NOT NULL,
    turn_id TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(owner_key, session_id)
);
CREATE INDEX IF NOT EXISTS idx_session_reply_watermarks_owner_plat
    ON session_reply_watermarks(owner_key, platform, delivered_at DESC);
"""

CRON_SETTLEMENT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cron_state_settlements (
    profile_key TEXT NOT NULL,
    job_id TEXT NOT NULL,
    execution_id TEXT NOT NULL,
    owner_key TEXT NOT NULL,
    session_id TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    delivery_outcome TEXT NOT NULL,
    curiosity_snapshot TEXT,
    mood_settled INTEGER NOT NULL DEFAULT 0 CHECK(mood_settled IN (0, 1)),
    curiosity_settled INTEGER NOT NULL DEFAULT 0 CHECK(curiosity_settled IN (0, 1)),
    outbound_settled INTEGER NOT NULL DEFAULT 0 CHECK(outbound_settled IN (0, 1)),
    PRIMARY KEY (profile_key, job_id, execution_id)
);
"""

STAGING_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memory_staging (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note TEXT NOT NULL,
    owner_key TEXT NOT NULL CHECK(owner_key <> ''),
    session_id TEXT NOT NULL CHECK(session_id <> ''),
    turn_id TEXT NOT NULL CHECK(turn_id <> ''),
    evidence_json TEXT NOT NULL,
    target_hint TEXT NOT NULL CHECK(target_hint IN ('user','memory')),
    status TEXT NOT NULL CHECK(status IN ('pending','done','dead')),
    delivered_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    route TEXT,
    result TEXT,
    error_code TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    review_ready_at REAL
);
CREATE INDEX IF NOT EXISTS idx_memory_staging_pending ON memory_staging(owner_key,status,delivered_at,id);
"""

SLEEP_RHYTHM_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sleep_rhythm_state (
    profile_key TEXT PRIMARY KEY CHECK(profile_key <> ''),
    updated_at REAL NOT NULL,
    stage TEXT NOT NULL CHECK(stage IN ('awake','asleep','disturbed','wake_buffer')),
    energy REAL NOT NULL CHECK(energy BETWEEN 0 AND 100),
    sleep_debt_hours REAL NOT NULL CHECK(sleep_debt_hours BETWEEN 0 AND 48),
    sleep_started_at REAL,
    sleep_hours_accumulated REAL NOT NULL DEFAULT 0 CHECK(sleep_hours_accumulated BETWEEN 0 AND 24),
    wake_target_at REAL,
    wake_buffer_minutes INTEGER NOT NULL DEFAULT 10 CHECK(wake_buffer_minutes BETWEEN 5 AND 15),
    disturbed_since REAL,
    wake_inertia_until REAL,
    quiet_since REAL NOT NULL,
    goodnight_at REAL,
    goodnight_chat_turns INTEGER NOT NULL DEFAULT 0,
    last_activity_at REAL NOT NULL,
    load_today REAL NOT NULL DEFAULT 0,
    rhythm_offset_minutes INTEGER NOT NULL DEFAULT 0,
    sleep_kind TEXT NOT NULL DEFAULT '' CHECK(sleep_kind IN ('','overnight','nap','deep_nap')),
    sleep_need_hours REAL NOT NULL DEFAULT 8.0 CHECK(sleep_need_hours BETWEEN 6.0 AND 10.0)
);
"""

CURRENT_SCHEMA_SQL += (
    RECEIPT_SCHEMA_SQL
    + CRON_SETTLEMENT_SCHEMA_SQL
    + STAGING_SCHEMA_SQL
    + SLEEP_RHYTHM_SCHEMA_SQL
)

# v4：维护者账号绑定（一人多平台账号的显式确认映射）。
# 一行＝「某平台范围里的某个账号」已确认属于 `person_owner_key` 这个既有归属锚。
# 只由 `memory_identity` 锚所在的人写入；平台账号在一个范围内只能属于一个人（主键即冲突面）。
MAINTAINER_BINDING_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS maintainer_account_bindings (
    -- Host profile is part of the account identity; an absent profile is normalized to 'default'.
    profile TEXT NOT NULL DEFAULT 'default' CHECK(profile <> ''),
    platform TEXT NOT NULL CHECK(platform <> ''),
    account_id TEXT NOT NULL CHECK(account_id <> ''),
    -- Slack workspace / QQ Bot app ID. Empty only for Discord, whose user snowflake is global
    -- (the conversation guild is not part of the user's identity).

    scope_id TEXT NOT NULL DEFAULT '',
    person_owner_key TEXT NOT NULL CHECK(person_owner_key <> ''),
    created_at TEXT NOT NULL,
    PRIMARY KEY(profile, platform, account_id, scope_id)
);
CREATE INDEX IF NOT EXISTS idx_maintainer_bindings_person
    ON maintainer_account_bindings(person_owner_key, profile, platform);
"""

CURRENT_SCHEMA_SQL += MAINTAINER_BINDING_SCHEMA_SQL
