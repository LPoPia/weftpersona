"""SQLite persistence and value types for inner state revisions and shared view."""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
import sqlite3
import time
from typing import Any

from ..infra.clock import sleep_day_date
from ..infra.mood_axes import GlobalMood, MoodAxes, PrivateMood, TENSION_TAGS, live_axes
from ..infra.contracts import CasConflictError
from .database import open_database
from .sqlite_facade import open_sqlite_connection

InnerStateTarget = tuple[Path, str]


@dataclass(frozen=True)
class InnerState:
    revision: int
    text: str
    recent_words: str
    recent_words_at: float | None
    axes: MoodAxes
    felt_at: float
    updated_at: float
    processed_at: float | None
    source: str
    thought_source: str
    turn_id: str
    changed: bool
    owner_key: str = ""
    text_kind: str = "legacy"
    last_spark_at: float = 0.0
    pending_spark_id: str = ""
    pending_spark_text: str = ""

    @property
    def revision_at(self) -> float:
        """The latest write or processed receipt, independent of the decay anchor."""
        return max(self.updated_at, self.processed_at) if self.processed_at is not None else self.updated_at


@dataclass(frozen=True)
class InnerStateView:
    """One current common head plus the two independently-timed visible segments.

    ``head`` is always the newest revision of the single profile chain: its
    revision, global axes, clocks and delivery watermark are the only common
    metadata. ``shared`` is the current safe common view and ``private`` is the
    latest revision authored by the requesting owner (or, for an internal read,
    the latest autonomous internal revision). Neither segment replaces the
    other; each keeps its own ``felt_at`` and TTL.
    """

    head: InnerState
    shared: InnerState | None = None
    private: InnerState | None = None

    @property
    def segment(self) -> InnerState | None:
        return self.private or self.shared

    @property
    def revision(self) -> int:
        return self.head.revision

    @property
    def axes(self) -> MoodAxes:
        return MoodAxes(
            self.head.axes.head, self.private.axes.private if self.private is not None else None,
        )

    @property
    def processed_at(self) -> float | None:
        return self.head.processed_at

    @property
    def updated_at(self) -> float:
        return self.head.updated_at

    @property
    def text(self) -> str:
        """Both visible raw segments, shared first; neither hides the other."""
        parts: list[str] = []
        if self.shared is not None and self.shared.text:
            parts.append(self.shared.text)
        if self.private is not None and self.private.text and self.private.text not in parts:
            parts.append(self.private.text)
        return "\n".join(parts)

    @property
    def recent_words(self) -> str:
        return self.private.recent_words if self.private is not None else ""

    @property
    def recent_words_at(self) -> float | None:
        return self.private.recent_words_at if self.private is not None else None

    @property
    def felt_at(self) -> float:
        return self.segment.felt_at if self.segment is not None else self.head.felt_at

    @property
    def pending_spark_id(self) -> str:
        return self.private.pending_spark_id if self.private is not None else ""

    @property
    def pending_spark_text(self) -> str:
        return self.private.pending_spark_text if self.private is not None else ""

    @property
    def source(self) -> str:
        return self.segment.source if self.segment is not None else self.head.source

    @property
    def thought_source(self) -> str:
        return self.segment.thought_source if self.segment is not None else self.head.thought_source

    @property
    def turn_id(self) -> str:
        return self.segment.turn_id if self.segment is not None else self.head.turn_id

    @property
    def changed(self) -> bool:
        return self.segment.changed if self.segment is not None else self.head.changed

    @property
    def owner_key(self) -> str:
        return self.private.owner_key if self.private is not None else ""

    @property
    def text_kind(self) -> str:
        return self.segment.text_kind if self.segment is not None else "shared"


def _state_to_dict(state: InnerState) -> dict[str, Any]:
    return {
        "revision": state.revision,
        "text": state.text,
        "recent_words": state.recent_words,
        "recent_words_at": state.recent_words_at,
        "axes": asdict(state.axes),
        "felt_at": state.felt_at,
        "updated_at": state.updated_at,
        "processed_at": state.processed_at,
        "source": state.source,
        "thought_source": state.thought_source,
        "turn_id": state.turn_id,
        "changed": state.changed,
        "owner_key": state.owner_key,
        "text_kind": state.text_kind,
        "last_spark_at": state.last_spark_at,
        "pending_spark_id": state.pending_spark_id,
        "pending_spark_text": state.pending_spark_text,
    }


def _connect(database: Path, mode: str) -> sqlite3.Connection:
    conn_mode = "ro" if mode == "ro" else "rw"
    return open_sqlite_connection(database, mode=conn_mode)


def _visible_kind(visibility: str, owner_key: str) -> str:
    if visibility in {"internal", "public"}:
        return visibility
    return "private" if owner_key else "legacy"


def _row_visibility(state: InnerState) -> str:
    return state.text_kind if state.text_kind in {"internal", "public"} else "private"


def _axes_to_json(axes: MoodAxes) -> str:
    return json.dumps({"axes_version": 1, **asdict(axes)})


def _axes_from_json(raw: str) -> MoodAxes:
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("axes payload must be an object")
        if data.keys() == {"tension", "closeness", "energy"} and all(
            type(value) in (int, float) and -1 <= value <= 1 for value in data.values()
        ):
            # v8 has profile-wide values and no evidence to bind them to a person.
            return MoodAxes()
        if type(data.get("axes_version")) is not int or data["axes_version"] != 1:
            raise ValueError("unsupported axes format")
        own = data["head"]
        relation = data["private"]
        if not isinstance(own, dict) or own.keys() != {"mood", "focus_out", "tension", "at", "conflict"}:
            raise ValueError("incomplete global axes")
        if relation is not None and (
            not isinstance(relation, dict) or relation.keys() != {"dom", "defense", "at", "conflict"}
        ):
            raise ValueError("incomplete private axes")
        head = GlobalMood(**own)
        private = PrivateMood(**relation) if relation is not None else None
        delta = data["delta"]
        if (
            type(head.mood) is not int or not -100 <= head.mood <= 100
            or type(head.focus_out) is not int or not 0 <= head.focus_out <= 100
            or head.tension not in TENSION_TAGS or type(head.conflict) is not bool
            or type(head.at) not in (int, float) or not isfinite(head.at)
            or type(delta) is not int or not -60 <= delta <= 45
            or (private is not None and (
                type(private.dom) is not int or not 0 <= private.dom <= 100
                or type(private.defense) is not int or not 0 <= private.defense <= 100
                or type(private.conflict) is not bool
                or type(private.at) not in (int, float) or not isfinite(private.at)
            ))
        ):
            raise ValueError("invalid axes fields")
        return MoodAxes(head=head, private=private, delta=delta)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise sqlite3.DataError("invalid persisted inner state axes") from exc


def _state_from_row(row: sqlite3.Row | dict) -> InnerState:
    values = dict(row)
    if values["recent_words_at"] is None and values["recent_words"]:
        values["recent_words_at"] = values["felt_at"]
    values["axes"] = _axes_from_json(values.pop("variables"))
    values["changed"] = bool(values["changed"])
    values["last_spark_at"] = float(values.get("last_spark_at") or 0.0)
    owner = str(values.get("owner_key") or "")
    values["owner_key"] = owner
    values["text_kind"] = _visible_kind(values.pop("visibility", "private"), owner)
    values["pending_spark_id"] = str(values.get("pending_spark_id") or "")
    values["pending_spark_text"] = str(values.get("pending_spark_text") or "")
    return InnerState(**values)


def _has_spark_columns(conn: sqlite3.Connection) -> bool:
    cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(inner_state_revisions)").fetchall()
    }
    return "pending_spark_id" in cols and "pending_spark_text" in cols


def _states(conn: sqlite3.Connection, profile_key: str, limit: int, *,
            before: int | None = None, owner_key: str | None = None,
            visibility: str | None = None) -> list[InnerState]:
    spark_cols = ", pending_spark_id, pending_spark_text" if _has_spark_columns(conn) else ""
    sql = (
        "SELECT revision, text, recent_words, recent_words_at, variables, felt_at, updated_at, "
        "processed_at, source, thought_source, turn_id, changed, owner_key, visibility, "
        f"last_spark_at{spark_cols} "
        "FROM inner_state_revisions WHERE profile_key=?"
    )
    params: list = [profile_key]
    if owner_key is not None:
        sql += " AND owner_key=?"
        params.append(owner_key)
    if visibility is not None:
        sql += " AND visibility=?"
        params.append(visibility)
    if before is not None:
        sql += " AND revision<? AND changed=1"
        params.append(before)
    sql += " ORDER BY revision DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [_state_from_row(row) for row in rows]


def _latest_state(conn: sqlite3.Connection, profile_key: str, *,
                  owner_key: str | None = None,
                  visibility: str | None = None) -> InnerState | None:
    rows = _states(conn, profile_key, 1, owner_key=owner_key, visibility=visibility)
    return rows[0] if rows else None


def _clock_state(conn: sqlite3.Connection, profile_key: str) -> InnerState | None:
    row = conn.execute(
        "SELECT revision, json_replace(variables, '$.private', NULL) AS variables, "
        "felt_at, updated_at, processed_at, source, turn_id, last_spark_at "
        "FROM inner_state_revisions WHERE profile_key=? ORDER BY revision DESC LIMIT 1",
        (profile_key,),
    ).fetchone()
    if row is None:
        return None
    return InnerState(
        revision=int(row["revision"]), text="", recent_words="", recent_words_at=None,
        axes=MoodAxes(head=_axes_from_json(row["variables"]).head), felt_at=float(row["felt_at"]),
        updated_at=float(row["updated_at"]), processed_at=row["processed_at"],
        source=str(row["source"]), thought_source=str(row["source"]),
        turn_id=str(row["turn_id"] or ""), changed=False,
        owner_key="", text_kind="legacy", last_spark_at=float(row["last_spark_at"] or 0.0),
    )


def _shared_table_exists(conn: sqlite3.Connection) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inner_state_shared'"
    ).fetchone() is not None


def _shared_state(conn: sqlite3.Connection, profile_key: str) -> InnerState | None:
    if not profile_key or not _shared_table_exists(conn):
        return None
    row = conn.execute(
        "SELECT text, variables, felt_at, updated_at, source_revision "
        "FROM inner_state_shared WHERE profile_key=?",
        (profile_key,),
    ).fetchone()
    if row is None or not str(row["text"] or "").strip():
        return None
    return InnerState(
        revision=int(row["source_revision"] or 0), text=str(row["text"] or ""),
        recent_words="", recent_words_at=None, axes=MoodAxes(head=_axes_from_json(row["variables"]).head),
        felt_at=float(row["felt_at"]), updated_at=float(row["updated_at"]),
        processed_at=None, source="flash", thought_source="flash", turn_id="",
        changed=True, owner_key="", text_kind="shared",
    )


def inspect_inner_state(
    database: Path, profile_key: str, *, recent: int, owner_key: str = "",
) -> dict:
    """Inspect one authorized scope without opening a writer.

    ``owner_key`` selects that interlocutor's private revisions; without it only
    the safe shared view is returned (never an unbound legacy row).
    """
    if recent < 0:
        raise ValueError("recent must be nonnegative")
    if not Path(database).is_file():
        return {"current": None, "recent": []}
    with closing(_connect(database, "ro")) as conn:
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inner_state_revisions'"
        ).fetchone() is None:
            return {"current": None, "recent": []}
        if not owner_key:
            shared = _shared_state(conn, profile_key)
            return {"current": _state_to_dict(shared) if shared is not None else None, "recent": []}
        states = _states(conn, profile_key, 1, owner_key=owner_key, visibility="private")
        if not states:
            return {"current": None, "recent": []}
        current = states[0]
        changes = _states(conn, profile_key, recent, before=current.revision,
                          owner_key=owner_key, visibility="private")
        return {"current": _state_to_dict(current), "recent": [_state_to_dict(state) for state in changes]}


def latest_state(database: Path, profile_key: str) -> InnerState | None:
    if not profile_key or not Path(database).is_file():
        return None
    with closing(_connect(database, "ro")) as conn:
        return _clock_state(conn, profile_key)


def owner_state(database: Path, profile_key: str, owner_key: str) -> InnerState | None:
    if not owner_key or not Path(database).is_file():
        return None
    with closing(_connect(database, "ro")) as conn:
        return _latest_state(conn, profile_key, owner_key=owner_key, visibility="private")


def read_free_think_axes(database: Path, profile_key: str, owner_key: str) -> MoodAxes:
    """Read only state metadata for the already-authorized free-think target."""
    if not owner_key:
        raise ValueError("free-think axes require the verified target owner")
    if not database.is_file():
        return MoodAxes()
    with closing(_connect(database, "ro")) as conn:
        conn.execute("BEGIN")
        head = _clock_state(conn, profile_key)
        if head is None:
            return MoodAxes()
        row = conn.execute(
            """SELECT json_extract(variables, '$.private.defense') AS defense,
                      json_extract(variables, '$.private.at') AS at,
                      json_extract(variables, '$.private.conflict') AS conflict
                 FROM inner_state_revisions
                 WHERE profile_key=? AND owner_key=? AND visibility='private'
                 ORDER BY revision DESC LIMIT 1""",
            (profile_key, owner_key),
        ).fetchone()
        relation = (
            PrivateMood(defense=row["defense"], at=row["at"], conflict=bool(row["conflict"]))
            if row is not None and row["defense"] is not None else None
        )
        return MoodAxes(head.axes.head, relation)


def read_state(
    database: Path, profile_key: str, *, owner_key: str = "",
    shared_only: bool = False, internal: bool = False, include_head_only: bool = False,
) -> InnerStateView | None:
    if not profile_key or not Path(database).is_file():
        return None
    with closing(_connect(database, "ro")) as conn:
        conn.execute("BEGIN")
        head = _clock_state(conn, profile_key)
        if head is None:
            return None
        shared = _shared_state(conn, profile_key)
        private = None
        if internal:
            private = _latest_state(conn, profile_key, owner_key="", visibility="internal")
        elif not shared_only and owner_key:
            private = _latest_state(conn, profile_key, owner_key=owner_key, visibility="private")
        if shared is None and private is None and not include_head_only:
            return None
        return InnerStateView(head=head, shared=shared, private=private)


def has_public_mood_receipt(database: Path, profile_key: str, turn_id: str) -> bool:
    if not database.is_file():
        return False
    with closing(_connect(database, "ro")) as conn:
        return conn.execute(
            "SELECT 1 FROM inner_state_revisions WHERE profile_key=? AND visibility='public' "
            "AND turn_id=? LIMIT 1",
            (profile_key, turn_id),
        ).fetchone() is not None


def append_state(database: Path, target: InnerStateTarget, state: InnerState) -> bool:
    data_dir, profile_key = target
    if not state.owner_key and state.text_kind not in {"internal", "public"}:
        return False
    with closing(_connect(database, "rw")) as conn, conn:
        cursor = conn.execute(
            """INSERT INTO inner_state_revisions
               (profile_key, revision, text, recent_words, recent_words_at, variables,
                felt_at, updated_at, processed_at, source, thought_source, turn_id, changed,
                owner_key, visibility, last_spark_at, pending_spark_id, pending_spark_text)
               SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
               WHERE COALESCE((SELECT MAX(revision) FROM inner_state_revisions
                               WHERE profile_key=?), 0)=?""",
            (profile_key, state.revision, state.text, state.recent_words, state.recent_words_at,
             _axes_to_json(state.axes), state.felt_at, state.updated_at, state.processed_at,
             state.source, state.thought_source, state.turn_id, state.changed, state.owner_key,
             _row_visibility(state), float(state.last_spark_at),
             state.pending_spark_id, state.pending_spark_text,
             profile_key, state.revision - 1),
        )
        return cursor.rowcount == 1


_HOUR = 3600

_MIN_SLEEP = 5 * _HOUR

_WORDS_TTL = 12 * _HOUR

_WORDS_AFTER_SLEEP_TTL = 8 * _HOUR


def _slept_over(earlier: float, now: float) -> bool:
    return now - earlier >= _MIN_SLEEP and sleep_day_date(now) > sleep_day_date(earlier)


def _live_words(state: InnerState | None, now: float) -> str:
    if state is None or not state.recent_words:
        return ""
    said = state.recent_words_at if state.recent_words_at is not None else state.felt_at
    elapsed = max(0.0, now - said)
    limit = _WORDS_AFTER_SLEEP_TTL if _slept_over(said, now) else _WORDS_TTL
    return state.recent_words if elapsed < limit else ""


def _kept_words(state: InnerState | None, now: float) -> tuple[str, float | None]:
    words = _live_words(state, now)
    if state is None or not words:
        return "", None
    said = state.recent_words_at if state.recent_words_at is not None else state.felt_at
    return words, said


def append_manual_state(
    target: InnerStateTarget, text: str, *, owner_key: str, turn_id: str = "",
    now: float | None = None, internal: bool = False,
    initialize: bool = False,
) -> InnerState:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("心里话不能为空")
    owner = str(owner_key or "").strip()
    if not owner:
        raise ValueError("owner_key 必须来自宿主核验的对话者")
    now = time.time() if now is None else now
    data_dir, profile_key = target
    database = data_dir / "sanae.db"
    if initialize:
        with closing(open_database(database)):
            pass
    latest = latest_state(database, profile_key)
    prior = None if internal else owner_state(database, profile_key, owner)
    words, words_at = ("", None) if internal else _kept_words(prior, now)
    state = InnerState(
        revision=(latest.revision if latest else 0) + 1, text=text.strip(),
        recent_words=words, recent_words_at=words_at,
        axes=live_axes(
            latest.axes.head if latest else GlobalMood(),
            None if internal else ((prior.axes.private if prior else None) or PrivateMood()),
            now,
        ),
        felt_at=now, updated_at=now,
        processed_at=latest.processed_at if latest else None,
        source="manual", thought_source="manual", turn_id=turn_id, changed=True,
        owner_key="" if internal else owner,
        text_kind="internal" if internal else "private",
        last_spark_at=prior.last_spark_at if prior else 0.0,
    )
    if append_state(database, target, state):
        return state
    raise CasConflictError("inner_state revision changed during manual write")


def consume_pending_spark_by_id(
    database: Path,
    target: InnerStateTarget,
    *,
    owner_key: str,
    spark_id: str,
    exclude_turn_id: str = "",
    delivered_at: float | None = None,
) -> bool:
    """Clear structured pending spark fields strictly matching *spark_id* for *owner_key*."""
    _data_dir, profile_key = target
    sid = str(spark_id or "").strip()
    if not owner_key or not profile_key or not sid:
        return False
    sql = (
        "UPDATE inner_state_revisions SET pending_spark_id='', pending_spark_text='' "
        "WHERE profile_key=? AND owner_key=? AND pending_spark_id=?"
    )
    params: list[Any] = [profile_key, owner_key, sid]
    if exclude_turn_id:
        sql += " AND turn_id<>?"
        params.append(exclude_turn_id)
    if delivered_at is not None:
        sql += " AND updated_at<=?"
        params.append(float(delivered_at))
    with closing(_connect(database, "rw")) as conn, conn:
        if not _has_spark_columns(conn):
            return False
        cursor = conn.execute(sql, params)
        return cursor.rowcount >= 1


def replace_state_text(
    database: Path, target: InnerStateTarget, state: InnerState, *,
    owner_key: str, new_text: str,
) -> bool:
    data_dir, profile_key = target
    if not owner_key or state.owner_key != owner_key:
        return False
    with closing(_connect(database, "rw")) as conn, conn:
        cursor = conn.execute(
            "UPDATE inner_state_revisions SET text=? "
            "WHERE profile_key=? AND owner_key=? AND revision=? AND text=?",
            (new_text, profile_key, owner_key, state.revision, state.text),
        )
        return cursor.rowcount == 1


def read_shared_state(database: Path, profile_key: str) -> InnerState | None:
    if not profile_key or not Path(database).is_file():
        return None
    with closing(_connect(database, "ro")) as conn:
        return _shared_state(conn, profile_key)


def write_shared_state(
    database: Path, profile_key: str, *, text: str, head: GlobalMood,
    now: float, source_revision: int,
) -> bool:
    with closing(_connect(database, "rw")) as conn, conn:
        cursor = conn.execute(
            """INSERT INTO inner_state_shared
               (profile_key, text, variables, felt_at, updated_at, source_revision)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(profile_key) DO UPDATE SET
                 text=excluded.text, variables=excluded.variables,
                 felt_at=excluded.felt_at, updated_at=excluded.updated_at,
                 source_revision=excluded.source_revision
               WHERE excluded.updated_at >= inner_state_shared.updated_at
                 AND excluded.text <> inner_state_shared.text""",
            (profile_key, text, _axes_to_json(MoodAxes(head=head)), now, now, int(source_revision)),
        )
        return cursor.rowcount == 1
