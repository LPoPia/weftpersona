from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Mapping,
    NotRequired,
    Optional,
    Sequence,
    TypedDict,
)

from ..governance.group_scope import GroupAccess, GroupGrant
from ..infra.atomic_io import _append_fsynced_jsonl
from ..infra.chat_scope import current_chat_scope, in_public_interaction, is_system_turn
from ..infra.clock import shanghai_datetime
from ..infra.event_fields import (
    exclude_group_rows,
    is_group_owner,
    parse_source,
)
from ..infra.host_bridge import get_hermes_home
from ..infra.textutil import (
    _EXPLICIT_INJECT_MIN_SEMANTIC,
    _candidate_text,
    _contiguous_tokens,
    _embed,
    _fingerprint,
    _pack_vector,
    _tokens,
    event_keywords,
)
from .database import owner_predicate
from .event_recall import GIST_FADED_NOTICE as GIST_FADED_NOTICE
from .event_recall import HISTORICAL_LIMIT_NOTICE as HISTORICAL_LIMIT_NOTICE
from .event_recall import (
    SUMMARY_SOURCE_DISTILLED,
    SUMMARY_SOURCE_GIST_FADED,
    VISIBLE_TTL,
    EventRecall,
)
from .event_recall import SUMMARY_SOURCE_HISTORICAL as SUMMARY_SOURCE_HISTORICAL
from .event_recall import SUMMARY_SOURCE_ORIGINAL as SUMMARY_SOURCE_ORIGINAL
from .event_recall import gist_provenance as gist_provenance

if TYPE_CHECKING:
    from ..governance.turn_authority import TurnAuthority
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)

CURVE_BASE_DAYS = 6.0
CURVE_GROWTH_EXPONENT = 0.7
CURVE_TTL_SPAN = 2.0
CURVE_MIN_GAP = timedelta(hours=12)
CURVE_COUNTED_VIAS = frozenset({"chat", "explicit_past"})

HALF_LIFE_MIN_DAYS = 9.0
HALF_LIFE_MAX_LONG_DAYS = 120.0
HALF_LIFE_MAX_SHORT_DAYS = 60.0
SHORT_TIERS = frozenset({"short", "pending"})


def half_life_ceiling(tier: Optional[str]) -> float:
    """该层级允许的半衰期上界（短期/待定及未设层级均按短期 60，其余长期层为 120）。"""
    normalized = str(tier or "").strip() or "short"
    return (
        HALF_LIFE_MAX_SHORT_DAYS
        if normalized in SHORT_TIERS
        else HALF_LIFE_MAX_LONG_DAYS
    )


def bounded_half_life(value: float, tier: Optional[str]) -> float:
    return max(HALF_LIFE_MIN_DAYS, min(float(value or 0.0), half_life_ceiling(tier)))


def initial_half_life(base_days: float, importance: float, affect: int = 0) -> float:
    """S0 = d_base * (1 + 2.5*importance) * (1 + 0.5*affect_norm)。"""
    affect_norm = min(1.0, max(0.0, float(affect or 0) / 3.0))
    value = (
        float(base_days) * (1.0 + 2.5 * float(importance)) * (1.0 + 0.5 * affect_norm)
    )
    return max(1.0, value)


def strengthened_half_life(half_life_days: float, recall_count: int) -> float:
    """从存量 S_{n-1} 推到 S_n = S0 * (1+n)^0.7，不需要另存 S0。"""
    previous = max(0, int(recall_count or 0))
    current = float(half_life_days or 0.0)
    if current <= 0:
        current = initial_half_life(CURVE_BASE_DAYS, 0.5)
    base = current / ((1.0 + previous) ** CURVE_GROWTH_EXPONENT)
    return base * ((1.0 + previous + 1) ** CURVE_GROWTH_EXPONENT)


def terminal_ttl(now: datetime, half_life_days: float) -> datetime:
    return now + timedelta(days=CURVE_TTL_SPAN * max(0.0, float(half_life_days or 0.0)))


_PERMANENT_TIERS = ("long", "important", "distilled")
_CURVE_READ_COLUMNS = "tier, recall_count, half_life_days, last_active_at, updated_at, created_at, ttl_expire"


_CURVE_VIVID_FLOOR = 0.35
_CURVE_DORMANT_FLOOR = 0.15
_CURVE_DORMANT_IMPORTANCE = 0.6
_CURVE_DEFAULT_HALF_LIFE_DAYS = 14.0


_ARCHIVE_PROVENANCE = (
    "source_context",
    "owner_key",
    "experience_subject",
    "fact_subject",
    "involved_owner_keys",
    "read_scope",
    "shared_view",
    "claim_kind",
    "claim_subject",
    "claim_certainty",
    "superseded_by",
    "supersession_kind",
)
_ARCHIVE_COLUMNS = ", ".join(_ARCHIVE_PROVENANCE)
_OCCURRENCE_ARCHIVE_COLUMNS = (
    "event_id AS id, raw, observed_at, source_snapshot, source_snapshot_sha256"
)
_HAS_GROUNDED_EVIDENCE = "events.id IN (SELECT event_id FROM recognition_evidence)"


_DISTILLABLE = """blacklist=0 AND distilled_at IS NULL
    AND (tier='short' OR (tier IN ('long','important') AND length(raw)>150))
    AND COALESCE(summary_source,'') NOT IN ('gist_faded', 'distilled')
    AND expired_at IS NULL AND superseded_by IS NULL
    AND (ttl_expire IS NULL OR ttl_expire>?)"""


class EventDraft(TypedDict):
    ts: str
    raw: str
    summary: str
    summary_source: str
    keywords: str
    importance: float
    confidence: float
    topic: str
    ttl_expire: str
    created_at: str
    vec: bytes | None
    session_id: str
    a_conflict: int
    affect: int
    owner_key: str
    source_snapshot: str
    source_snapshot_sha256: str
    source_context: str
    experience_subject: str
    fact_subject: str
    involved_owner_keys: str
    read_scope: str
    last_active_at: str
    half_life_days: float
    curve_ttl: str
    original_fingerprint: str
    claim_kind: NotRequired[str]
    claim_subject: NotRequired[str]
    claim_certainty: NotRequired[str]
    supersession_kind: NotRequired[str]
    superseded_by: NotRequired[int | None]


def insert_event_columns(conn: sqlite3.Connection, values: Mapping[str, Any]) -> int:
    """Insert trusted storage columns inside the caller's write transaction."""
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    cursor = conn.execute(
        f"INSERT INTO events ({columns}) VALUES ({placeholders})",
        tuple(values.values()),
    )
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def _insert_event_occurrence(
    conn: sqlite3.Connection,
    event_id: int,
    raw: str,
    observed_at: str,
    snapshot: str = "",
    snapshot_sha: str = "",
) -> None:
    conn.execute(
        "INSERT INTO event_occurrences"
        "(event_id,raw,observed_at,source_snapshot,source_snapshot_sha256) VALUES(?,?,?,?,?)",
        (event_id, raw, observed_at, snapshot, snapshot_sha),
    )


def latest_event_review(
    conn: sqlite3.Connection, event_id: int
) -> Optional[sqlite3.Row]:
    """Select the true chronologically latest review across mixed ISO timezone offsets."""
    rows = conn.execute(
        """SELECT r.rowid, r.*, t.covered_sha256 FROM event_reviews AS r
           LEFT JOIN recognition_review_targets AS t USING (review_sha256) WHERE r.event_id=?""",
        (int(event_id),),
    ).fetchall()
    if not rows:
        return None

    def _sort_key(row: sqlite3.Row) -> tuple[float, int]:
        raw_at = str(row["reviewed_at"] or "").strip()
        try:
            ts = shanghai_datetime(datetime.fromisoformat(raw_at)).timestamp()
        except (TypeError, ValueError, OverflowError, OSError):
            ts = float("-inf")
        return (ts, int(row["rowid"]))

    return max(rows, key=_sort_key)


class EventStore:
    """Event rows and occurrences on the shared SQLite facade with per-call authority."""

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime
        self._sqlite = runtime.sqlite
        self._recall = EventRecall(runtime)

    @staticmethod
    def backup_paths(data_dir: Path) -> list[str]:
        return [str(data_dir / name) for name in ("sanae.db", "memes")]

    def _cron_maintenance_authorized(self) -> bool:
        """True only for a trusted local/cron maintenance runtime in its own HOME."""
        if self._runtime.agent_context != "cron":
            return False
        if in_public_interaction() or current_chat_scope().visibility != "local":
            return False
        configured_home = self._runtime.home
        if configured_home:
            try:
                if Path(get_hermes_home()).resolve() != Path(configured_home).resolve():
                    return False
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                logger.warning(
                    "sanae_mem: cron maintenance home check failed (%s)",
                    type(exc).__name__,
                )
                return False
        return True

    def private_owner_write_clause(self) -> Optional[tuple[str, list[str]]]:
        """Scope private lifecycle updates (asked/reset/promote) to actual private ownership.

        Never touches group rows; returns ``None`` when this turn holds no private authority.
        """
        if self._runtime.group_scene_active() or in_public_interaction():
            return None
        agent_context = self._runtime.agent_context
        owner_key = self._runtime.owner_key
        if agent_context == "primary":
            scope = current_chat_scope()
            if scope.visibility == "private" and not self._runtime.private_chat_owner():
                return None
            owners = [
                key
                for key in self.read_owner_keys_for()
                if key and not is_group_owner(key)
            ]
            if not owners:
                return None
            clause, params = owner_predicate(owners)
            return f"({clause}) AND {exclude_group_rows()}", params
        if agent_context == "cron":
            if not self._cron_maintenance_authorized():
                return None
            if owner_key:
                if is_group_owner(owner_key):
                    return None
                return (f"owner_key=? AND {exclude_group_rows()}", [owner_key])
            return (exclude_group_rows(), [])
        return None

    def mark_asked(self, ids: List[int], via: str = "", session_id: str = "") -> int:
        if not ids:
            return 0
        scope = self.private_owner_write_clause()
        if scope is None:
            return 0
        scope_clause, scope_params = scope
        now = datetime.now().astimezone().isoformat()
        session_digest = (
            hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()[:16]
            if session_id
            else ""
        )
        placeholders = ",".join("?" for _ in ids)
        with self._sqlite.transaction() as conn:
            cursor = conn.execute(
                f"UPDATE events SET asked=1, asked_at=?, asked_via=?, asked_session=? "
                f"WHERE id IN ({placeholders}) AND {scope_clause}",
                [now, str(via or ""), session_digest, *ids, *scope_params],
            )
        return max(0, int(cursor.rowcount))

    @staticmethod
    def _asked_at_before_date(value: Any, before_date: str, local_tz: Any) -> bool:
        raw = str(value or "").strip()
        if not raw:
            return True
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return True
        if parsed.tzinfo is not None and local_tz is not None:
            parsed = parsed.astimezone(local_tz)
        return parsed.date().isoformat() < before_date

    def reset_asked_all(self, *, before_date: Optional[str] = None) -> int | None:
        scope = self.private_owner_write_clause()
        if scope is None:
            return None
        scope_clause, scope_params = scope
        with self._sqlite.transaction() as conn:
            if before_date is None:
                cursor = conn.execute(
                    f"UPDATE events SET asked=0, asked_via='', asked_session='' WHERE {scope_clause}",
                    scope_params,
                )
                return max(0, int(cursor.rowcount))
            rows = conn.execute(
                f"SELECT id, asked_at FROM events WHERE asked=1 AND {scope_clause}",
                scope_params,
            ).fetchall()
            local_tz = datetime.now().astimezone().tzinfo
            stale = [
                row["id"]
                for row in rows
                if self._asked_at_before_date(row["asked_at"], before_date, local_tz)
            ]
            return conn.execute(
                f"""UPDATE events SET asked=0,asked_via='',asked_session=''
                    WHERE id IN (SELECT value FROM json_each(?)) AND {scope_clause}""",
                (json.dumps(stale), *scope_params),
            ).rowcount

    def _may_count_recall(self, via: str, session_id: str) -> bool:
        return (
            via in CURVE_COUNTED_VIAS
            and self._runtime.agent_context == "primary"
            and not is_system_turn(session_id)
            and not is_system_turn(self._runtime.session_id)
            and not in_public_interaction()
        )

    @classmethod
    def _recall_changes(
        cls, row: sqlite3.Row | Mapping[str, Any], now: datetime
    ) -> dict[str, float | str | None]:
        tier = str(row["tier"] or "")
        if (
            tier == "dormant"
            or (tier in SHORT_TIERS and row["ttl_expire"] is None)
            or now - cls._row_last_active(row) < CURVE_MIN_GAP
        ):
            return {}
        half_life = bounded_half_life(
            strengthened_half_life(row["half_life_days"], row["recall_count"]),
            tier,
        )
        expire = (
            None
            if tier in _PERMANENT_TIERS
            else terminal_ttl(now, half_life).isoformat()
        )
        return {
            "recall_count": int(row["recall_count"] or 0) + 1,
            "half_life_days": half_life,
            "last_active_at": now.isoformat(),
            "ttl_expire": expire,
            "curve_ttl": expire or "",
            "expired_at": None,
        }

    def reinforce_on_recall(
        self,
        ids: List[int],
        via: str = "",
        now: Optional[datetime] = None,
        session_id: str = "",
    ) -> int:
        """Count distinct private recalls with a twelve-hour gap, leaving promotion to the memory axis."""
        unique = sorted({item for item in ids if type(item) is int})
        if not unique or not self._may_count_recall(via, session_id):
            return 0
        current = self._as_local_time(now)
        marks = ",".join("?" for _ in unique)
        with self._sqlite.transaction() as conn:
            scope, params = self.read_scope_clause(self._runtime.owner_key)
            rows = conn.execute(
                f"""SELECT id,{_CURVE_READ_COLUMNS} FROM events
                    WHERE id IN ({marks}) AND blacklist=0 AND superseded_by IS NULL AND {scope}""",
                (*unique, *params),
            )
            changes = [
                {**renewed, "id": row["id"]}
                for row in rows
                if (renewed := self._recall_changes(row, current))
            ]
            conn.executemany(
                """UPDATE events SET recall_count=:recall_count, half_life_days=:half_life_days,
                   last_active_at=:last_active_at, ttl_expire=:ttl_expire, curve_ttl=:curve_ttl,
                   expired_at=:expired_at WHERE id=:id""",
                changes,
            )
        return len(changes)

    @staticmethod
    def _as_local_time(value: Any) -> datetime:
        current = value
        if isinstance(value, str) and value:
            try:
                current = datetime.fromisoformat(value)
            except ValueError:
                current = None
        if not isinstance(current, datetime):
            current = datetime.now().astimezone()
        return (
            current
            if current.tzinfo
            else current.replace(tzinfo=datetime.now().astimezone().tzinfo)
        )

    @classmethod
    def _row_last_active(cls, row: sqlite3.Row | Mapping[str, Any]) -> datetime:
        anchor = str(row["last_active_at"] or "") or str(
            row["updated_at"] or row["created_at"] or ""
        )
        return cls._as_local_time(anchor)

    def group_maintenance_clause(self) -> tuple[str, list[str]]:
        """Background rows: a disabled group is neither updated nor deleted."""
        owners = self._runtime.group_maintenance_owners()
        clause, params = owner_predicate(owners)
        return f"({exclude_group_rows()} OR {clause})", params

    def read_owner_keys_for(self, owner_key: Optional[str] = None) -> list[str]:
        """Readable owners for this query: the bound private owner plus its legacy accounts.

        The union only widens the *reader*: every row keeps its own owner and source facts.
        """
        owner = str(self._runtime.owner_key if owner_key is None else owner_key or "")
        if not owner:
            return []
        if owner != str(self._runtime.owner_key or ""):
            return [owner]
        history = (str(key) for key in self._runtime.read_owner_keys)
        return sorted({owner, *(key for key in history if key)})

    def read_scope_clause(
        self, owner_key: Optional[str] = None, *, group: GroupAccess | None = None
    ) -> tuple[str, list[str]]:
        group = self._runtime.group_access() if group is None else group
        if group.active:
            allowed = group.grant.read_owners if group.grant else ()
            return owner_predicate(
                [key for key in self.read_owner_keys_for(owner_key) if key in allowed]
                if owner_key is not None and str(owner_key)
                else sorted(allowed)
            )
        keys = self.read_owner_keys_for(owner_key)
        if owner_key is not None and any(is_group_owner(key) for key in keys):
            return "0", []
        return owner_predicate(keys or [""])

    def current_claims(
        self, access: TurnAuthority, text: str
    ) -> dict[int, sqlite3.Row]:
        owner = access.write_owner
        if (
            not owner
            or owner not in access.read_owners
            or access.scene not in {"private_maintainer", "private_external"}
        ):
            return {}
        related = [
            hit["id"]
            for hit in self.search({"query": text, "top_k": 8}, access=access)
            if hit.get("claim_kind") and not hit.get("shared")
        ]
        rows = self._sqlite.fetchall(
            f"""SELECT id,raw,claim_kind,claim_subject,claim_certainty,updated_at,
                       CASE WHEN summary_source IN (?,?) THEN summary ELSE raw END AS evidence
                  FROM events WHERE owner_key=? AND {exclude_group_rows()}
                   AND blacklist=0 AND superseded_by IS NULL AND expired_at IS NULL
                   AND tier<>'dormant' AND {VISIBLE_TTL} AND claim_kind<>''
                   AND CASE WHEN json_valid(read_scope)
                       THEN json_extract(read_scope,'$.kind')='owner'
                        AND json_extract(read_scope,'$.owner')=? END
                 ORDER BY id IN (SELECT value FROM json_each(?)) DESC,
                          updated_at DESC,id DESC LIMIT 12""",
            (
                SUMMARY_SOURCE_GIST_FADED,
                SUMMARY_SOURCE_HISTORICAL,
                owner,
                datetime.now().astimezone().isoformat(),
                owner,
                json.dumps(related),
            ),
        )
        return {row["id"]: row for row in rows}

    def find_duplicate_candidates(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        *,
        previous: sqlite3.Row | None,
        group: GroupAccess,
        owner_key: str,
        experience_subject: str,
        fact_subject: str,
        involved_owner_keys: str,
        read_scope: str,
        fingerprint: str,
        body: str,
    ) -> List[sqlite3.Row]:
        grant = group.grant
        if group.active or grant is not None:
            if grant is None or owner_key not in grant.read_owners:
                return []
            writable = owner_key == grant.write_owner
        else:
            writable = True
        clauses = [
            "blacklist=0",
            "tier<>'dormant'",
            "superseded_by IS NULL",
            "owner_key=?",
            "experience_subject=?",
            "fact_subject=?",
            "involved_owner_keys=?",
            "read_scope=?",
        ]
        if grant is None:
            clauses.append(exclude_group_rows())
        params: list[Any] = [
            owner_key,
            experience_subject,
            fact_subject,
            involved_owner_keys,
            read_scope,
        ]
        if previous is not None:
            clauses.extend(
                (
                    "id=?",
                    "updated_at IS ?",
                    "raw=?",
                    "expired_at IS NULL",
                    VISIBLE_TTL,
                    "claim_kind=?",
                    "claim_subject=?",
                )
            )
            params.extend(
                (
                    previous["id"],
                    previous["updated_at"],
                    previous["raw"],
                    datetime.now().astimezone().isoformat(),
                    previous["claim_kind"],
                    previous["claim_subject"],
                )
            )
        else:
            clauses.append(
                "(original_fingerprint=? OR (original_fingerprint='' AND substr(raw,instr(raw,'] ')+2)=?))"
            )
            params.extend((fingerprint, body))
        recall, recall_params = (
            self.read_scope_clause(self._runtime.owner_key, group=group)
            if self._may_count_recall("chat", session_id)
            else ("0", [])
        )
        return conn.execute(
            f"""SELECT id,owner_key,raw,claim_kind,claim_subject,importance,topic,expired_at,summary_source,
                       source_context,source_snapshot,source_snapshot_sha256,{_CURVE_READ_COLUMNS},
                       ? AS writable, ({recall}) AS can_reinforce
                  FROM events WHERE {" AND ".join(clauses)}
                 ORDER BY id DESC""",
            (writable, *recall_params, *params),
        ).fetchall()

    def set_shared_view(
        self, event_id: int, owner: str, text: str, *, evidence: sqlite3.Row
    ) -> bool:
        """Publish only against the exact private material reviewed by the model."""
        fields = (
            "raw",
            "summary",
            "shared_view",
            "experience_subject",
            "fact_subject",
            "read_scope",
        )
        match = " AND ".join(f"{column} IS ?" for column in fields)
        return (
            self._sqlite.execute(
                f"""UPDATE events SET shared_view=?
                WHERE id=? AND owner_key=? AND blacklist=0 AND superseded_by IS NULL AND {exclude_group_rows()} AND {match}""",
                (text, event_id, owner, *(evidence[column] for column in fields)),
            ).rowcount
            == 1
        )

    def _commitment_continuation_owner(
        self,
        conn: sqlite3.Connection,
        values: EventDraft,
        commitment_id: int | None,
        grant: GroupGrant,
    ) -> bool:
        owner = values["owner_key"]
        if type(commitment_id) is not int or owner not in grant.resolution_owners:
            return False
        row = conn.execute(
            "SELECT text FROM commitments WHERE id=? AND owner_key=? AND status='fulfilled'",
            (commitment_id, owner),
        ).fetchone()
        if (
            row is None
            or not (promised := str(row["text"] or "").strip())
            or promised not in values["raw"]
        ):
            return False
        origin = parse_source(values["source_context"]) or {}
        try:
            scope = json.loads(values["read_scope"])
        except (TypeError, ValueError):
            return False
        return (
            origin.get("commitment_id") == str(commitment_id)
            and isinstance(scope, dict)
            and scope.get("owner") == owner
        )

    def insert_event_row(
        self,
        conn: sqlite3.Connection,
        values: EventDraft,
        *,
        group: GroupAccess,
        utterance: str,
        fulfillment_commitment_id: int | None,
    ) -> int | None:
        """Insert the event and its utterance in the ingestion transaction."""
        owner = values["owner_key"]
        grant = group.grant
        continuation = False
        if group.active:
            if grant is None:
                return None
            if owner != grant.write_owner:
                continuation = self._commitment_continuation_owner(
                    conn, values, fulfillment_commitment_id, grant
                )
                if not continuation:
                    return None
        elif is_group_owner(owner):
            return None
        if (
            conn.execute(
                "SELECT 1 FROM forgotten WHERE fingerprint=?",
                (values["original_fingerprint"],),
            ).fetchone()
            is not None
        ):
            return None
        event_id = insert_event_columns(conn, values)
        _insert_event_occurrence(
            conn,
            event_id,
            values["raw"] if continuation else utterance,
            values["created_at"],
            values["source_snapshot"],
            values["source_snapshot_sha256"],
        )
        return event_id

    def reinforce_ingested_event(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        utterance: str,
        body: str,
        observed_at: str,
        importance: float,
        source_snapshot: str,
        source_snapshot_sha256: str,
        reactivate_until: str | None,
        now: datetime,
    ) -> sqlite3.Row | None:
        """Keep original evidence and renew the same writable event under the same lock."""
        if not row["writable"]:
            return None
        event_id = row["id"]
        changes: dict[str, float | str | None] = {
            "importance": importance,
            "updated_at": observed_at,
        }
        if (
            reactivate_until
            and row["tier"] == "short"
            and row["expired_at"] is not None
        ):
            changes.update(
                ttl_expire=reactivate_until,
                curve_ttl=reactivate_until,
                asked=0,
                expired_at=None,
            )
        keep_original = row["summary_source"] != SUMMARY_SOURCE_GIST_FADED
        if (
            keep_original
            and body not in row["raw"]
            and conn.execute(
                "SELECT 1 FROM recognition_evidence WHERE event_id=? LIMIT 1",
                (event_id,),
            ).fetchone()
            is None
        ):
            changes.update(
                raw=f"{row['raw']}\n[补充 {observed_at}] {utterance}",
                summary=utterance[:150],
            )
        if row["can_reinforce"]:
            changes.update(
                self._recall_changes({**dict(row), **changes}, self._as_local_time(now))
            )
        assignments = ", ".join(f"{key}=?" for key in changes)
        changed = conn.execute(
            f"""UPDATE events SET {assignments} WHERE id=? AND owner_key=? AND updated_at IS ?
                AND blacklist=0 RETURNING raw,summary,topic,ts""",
            (*changes.values(), event_id, row["owner_key"], row["updated_at"]),
        ).fetchone()
        if changed is not None and keep_original:
            conn.execute(
                """INSERT INTO event_occurrences
                   (event_id,raw,observed_at,source_snapshot,source_snapshot_sha256)
                   SELECT ?,?,?,?,?
                   WHERE NOT EXISTS(SELECT 1 FROM event_occurrences WHERE event_id=?)""",
                (
                    event_id,
                    row["raw"],
                    row["created_at"],
                    row["source_snapshot"],
                    row["source_snapshot_sha256"],
                    event_id,
                ),
            )
            _insert_event_occurrence(
                conn,
                event_id,
                utterance,
                observed_at,
                source_snapshot,
                source_snapshot_sha256,
            )
        return changed

    def _archive_events(
        self,
        conn: sqlite3.Connection,
        rows: Sequence[sqlite3.Row],
        *,
        include_occurrences: bool = False,
        reason: str = "",
    ) -> None:
        occurrences = (
            conn.execute(
                f"""SELECT {_OCCURRENCE_ARCHIVE_COLUMNS} FROM event_occurrences
                   WHERE event_id IN (SELECT value FROM json_each(?)) ORDER BY event_id,id""",
                (json.dumps([row["id"] for row in rows]),),
            ).fetchall()
            if include_occurrences
            else ()
        )
        path = self._runtime.home / "memory-archive" / "events-archived.jsonl"
        stamp = datetime.now().astimezone().isoformat()
        sources = {
            row["id"]: {key: row[key] for key in _ARCHIVE_PROVENANCE} for row in rows
        }

        def archive_lines():
            for row in (*rows, *occurrences):
                entry = {
                    "archived_at": stamp,
                    "id": row["id"],
                    "raw": row["raw"],
                    **sources[row["id"]],
                }
                if "observed_at" in row.keys():
                    entry["observed_at"] = str(row["observed_at"] or "")
                for key in ("source_snapshot", "source_snapshot_sha256"):
                    if row[key]:
                        entry[key] = row[key]
                if reason:
                    entry["archive_reason"] = reason
                yield json.dumps(entry, ensure_ascii=False)

        _append_fsynced_jsonl(path, archive_lines())

    def _purge_matching_events(
        self,
        predicate: str,
        args: Sequence[Any],
        *,
        tombstone: bool,
        owner: str | None,
    ) -> list[int]:
        with self._sqlite.transaction() as conn:
            if owner is None:
                scope, params = self.group_maintenance_clause()
                scope += f" AND NOT ({_HAS_GROUNDED_EVIDENCE})"
            else:
                scope, params = self.read_scope_clause(owner)
            rows = conn.execute(
                f"""SELECT id, raw, original_fingerprint, source_snapshot,
                           source_snapshot_sha256, {_ARCHIVE_COLUMNS}
                      FROM events WHERE {predicate} AND {scope} ORDER BY id""",
                (*args, *params),
            ).fetchall()
            ids = [row["id"] for row in rows]
            if not ids:
                return []
            self._archive_events(conn, rows, include_occurrences=True)
            if tombstone:
                now = datetime.now().astimezone().isoformat()
                conn.executemany(
                    "INSERT OR REPLACE INTO forgotten(fingerprint, created_at) VALUES (?, ?)",
                    (
                        (
                            row["original_fingerprint"]
                            or _fingerprint(re.sub(r"^\[[^]]+\]\s*", "", row["raw"])),
                            now,
                        )
                        for row in rows
                    ),
                )
            conn.execute(
                "DELETE FROM events WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps(ids),),
            )
        return ids

    def promote_events(self, ids: List[int], to: str, now: str) -> int:
        if not ids:
            return 0
        scope = self.private_owner_write_clause()
        if scope is None:
            return 0
        scope_clause, scope_params = scope
        placeholders = ",".join("?" for _ in ids)
        ceiling = half_life_ceiling(to)
        with self._sqlite.transaction() as conn:
            rows = conn.execute(
                f"UPDATE events SET tier=?, promoted_at=?, last_active_at=?, "
                "recall_count=MAX(recall_count,3), curve_ttl='', "
                "half_life_days=MIN(?, MAX(?, COALESCE(half_life_days, ?))), "
                "promoted_reason=COALESCE(NULLIF(candidate_reason,''),'manual'), "
                f"pending_to='', ttl_expire=NULL, expired_at=NULL "
                f"WHERE id IN ({placeholders}) AND blacklist=0 AND superseded_by IS NULL AND {scope_clause} "
                "RETURNING id",
                [
                    to,
                    now,
                    now,
                    ceiling,
                    HALF_LIFE_MIN_DAYS,
                    HALF_LIFE_MIN_DAYS,
                    *ids,
                    *scope_params,
                ],
            ).fetchall()
        return len(rows)

    def expire_to_review(self, now: str) -> int:
        visible, visible_params = self.group_maintenance_clause()
        with self._sqlite.transaction() as conn:
            rows = conn.execute(
                f"""UPDATE events
                       SET tier='short', pending_to='', expired_at=?, ttl_expire=NULL,
                           asked=0, updated_at=?
                       WHERE tier IN ('short', 'pending') AND expired_at IS NULL
                         AND ttl_expire IS NOT NULL AND ttl_expire<? AND ttl_expire<>curve_ttl
                         AND {visible}
                         AND NOT ({_HAS_GROUNDED_EVIDENCE})
                       RETURNING id""",
                (now, now, now, *visible_params),
            ).fetchall()
        return len(rows)

    def purge_expiring(
        self,
        now: datetime,
        window_days: int,
        importance_threshold: float,
        *,
        natural: bool = False,
    ) -> int:
        """Select and archive eligible expirations while holding the SQLite writer lock."""
        cutoff = (now - timedelta(days=window_days)).isoformat()
        accelerated_cutoff = (now - timedelta(days=1)).isoformat()
        removed = self._purge_matching_events(
            """tier='short' AND blacklist=0
                 AND expired_at IS NOT NULL AND COALESCE(ttl_expire=curve_ttl,0)=?
                 AND (expired_at<=? OR (?=0 AND importance<? AND expired_at<=?))""",
            (
                int(natural),
                cutoff,
                int(natural),
                importance_threshold,
                accelerated_cutoff,
            ),
            tombstone=not natural,
            owner=None,
        )
        return len(removed)

    def _curve_candidates(self, now: datetime) -> List[sqlite3.Row]:
        visible, visible_params = self.group_maintenance_clause()
        return self._sqlite.fetchall(
            f"""SELECT id, ts, raw, summary, summary_source, topic, importance, tier,
                          recall_count, last_active_at, half_life_days, created_at, updated_at,
                          ttl_expire,curve_ttl,source_snapshot,source_snapshot_sha256
                   FROM events
                   WHERE blacklist=0 AND expired_at IS NULL AND (
                       (tier IN ('short','pending') AND ttl_expire=curve_ttl)
                       OR (tier IN ('important','long','distilled') AND curve_ttl='' AND trim(COALESCE(summary,''))<>''
                           AND julianday(?) - julianday(COALESCE(NULLIF(last_active_at,''),
                               NULLIF(updated_at,''),created_at)) > 45))
                     AND {visible} AND NOT ({_HAS_GROUNDED_EVIDENCE})
                   ORDER BY id""",
            (now.isoformat(), *visible_params),
        )

    @staticmethod
    def _curve_idle_and_half_life(
        row: sqlite3.Row, now: datetime
    ) -> tuple[float, float]:
        anchor = datetime.fromisoformat(
            str(row["last_active_at"] or "").strip()
            or str(row["updated_at"] or "").strip()
            or str(row["created_at"])
        )
        if anchor.tzinfo is None:
            anchor = anchor.replace(tzinfo=now.tzinfo)
        idle_days = max(0.0, (now - anchor).total_seconds() / 86400)
        half_life = float(row["half_life_days"] or 0) or _CURVE_DEFAULT_HALF_LIFE_DAYS
        return idle_days, half_life

    def collapse_forgetting_curve(self, now: datetime) -> dict[str, int]:
        """每晚推进三阶模糊痕迹坍缩：鲜活 → 大概印象 → 深层休眠／自然淡忘。

        受证据锁保护的行原样保留；已坍缩过或已休眠的行不再二次处理，保证幂等。
        """
        result = {"faded": 0, "dormant": 0}
        for row in self._curve_candidates(now):
            event_id = row["id"]
            body = re.sub(r"\s+", " ", _candidate_text(row["raw"])).strip()
            if (
                row["tier"] in ("long", "important", "distilled")
                and row["summary_source"] in ("original", "", None)
                and len(body) > 150
                and row["summary"].strip() == body[:150]
            ):
                continue
            idle_days, half_life = self._curve_idle_and_half_life(row, now)
            importance = float(row["importance"] or 0)
            activation = max(0.0, min(1.0, importance)) * 2 ** (-idle_days / half_life)
            if idle_days < half_life or activation >= _CURVE_VIVID_FLOOR:
                continue
            dormant = activation < _CURVE_DORMANT_FLOOR
            quiet = (
                dormant
                and row["tier"] == "short"
                and not row["recall_count"]
                and importance < _CURVE_DORMANT_IMPORTANCE
            )
            already_faded = row["summary_source"] == SUMMARY_SOURCE_GIST_FADED
            if already_faded and not dormant:
                continue
            gist = (
                str(row["summary"] or "").strip()
                or _candidate_text(row["raw"])[:80]
                or str(row["raw"] or "").strip()[:80]
            )
            vector = (
                None
                if quiet or already_faded
                else _embed(gist, data_dir=self._runtime.data_dir)
            )
            expired_quiet = False
            with self._sqlite.transaction() as conn:
                visible, params = self.group_maintenance_clause()
                current = conn.execute(
                    f"""SELECT * FROM events WHERE id=? AND blacklist=0
                        AND expired_at IS NULL AND {visible}
                        AND NOT ({_HAS_GROUNDED_EVIDENCE})""",
                    (event_id, *params),
                ).fetchone()
                if current is None or any(
                    current[key] != row[key] for key in row.keys()
                ):
                    continue
                if quiet:
                    conn.execute(
                        "UPDATE events SET expired_at=? WHERE id=?",
                        (now.isoformat(), event_id),
                    )
                    expired_quiet = True
                else:
                    changes: dict[str, Any] = {}
                    if vector is not None:
                        self._archive_events(
                            conn,
                            [current],
                            include_occurrences=True,
                            reason="gist_collapse",
                        )
                        conn.execute(
                            "DELETE FROM event_occurrences WHERE event_id=?",
                            (event_id,),
                        )
                        original = re.sub(r"^\[[^]]*\]\s*", "", row["raw"]).split(
                            "\n[补充 ", 1
                        )[0]
                        changes.update(
                            raw=f"[{row['ts']}] {gist}",
                            summary=gist,
                            summary_source=SUMMARY_SOURCE_GIST_FADED,
                            keywords=event_keywords(gist),
                            original_fingerprint=_fingerprint(original),
                            source_snapshot="",
                            source_snapshot_sha256="",
                        )
                        if vector:
                            changes["vec"] = _pack_vector(vector)
                    if dormant:
                        changes.update(
                            tier="dormant", ttl_expire=None, curve_ttl="", pending_to=""
                        )
                    elif row["ttl_expire"] and row["ttl_expire"] == row["curve_ttl"]:
                        anchor = datetime.fromisoformat(
                            row["last_active_at"]
                            or row["updated_at"]
                            or row["created_at"]
                        )
                        days = row["half_life_days"] * math.log2(
                            row["importance"] / _CURVE_DORMANT_FLOOR
                        )
                        until = (anchor + timedelta(days=days)).isoformat()
                        changes.update(ttl_expire=until, curve_ttl=until)
                    if changes:
                        assignments = ", ".join(f"{column}=?" for column in changes)
                        conn.execute(
                            f"UPDATE events SET {assignments} WHERE id=?",
                            (*changes.values(), event_id),
                        )
            if expired_quiet:
                continue
            if vector is not None:
                result["faded"] += 1
            result["dormant"] += int(dormant)
        return result

    def decay_expiring_importance(self, factor: float, floor: float, now: str) -> int:
        visible, visible_params = self.group_maintenance_clause()
        cursor = self._sqlite.execute(
            f"""UPDATE events
                   SET importance=MAX(?, importance * ?), updated_at=?
                   WHERE tier='short' AND blacklist=0 AND expired_at IS NOT NULL
                     AND {visible}""",
            (floor, factor, now, *visible_params),
        )
        return max(0, int(cursor.rowcount))

    def decay_confidence(
        self, older_than: str, factor: float, floor: float, now: str
    ) -> int:
        visible, visible_params = self.group_maintenance_clause()
        cursor = self._sqlite.execute(
            "UPDATE events SET confidence=MAX(?, confidence * ?), updated_at=? "
            f"WHERE created_at<? AND asked=0 AND blacklist=0 AND {visible}",
            (floor, factor, now, older_than, *visible_params),
        )
        return max(0, int(cursor.rowcount))

    def count_distilled_between(self, start: str, end: str) -> int:
        row = self._sqlite.fetchone(
            """SELECT COUNT(*) FROM events WHERE distilled_at>=? AND distilled_at<?
                   AND CASE WHEN json_valid(source_context) THEN
                       COALESCE(json_extract(source_context, '$.processing'), '')<>'group_receipt_ingest'
                       OR json_extract(source_context, '$.distilled_by')='maintenance'
                   ELSE 1 END""",
            (start, end),
        )
        assert row is not None
        return int(row[0])

    def list_distill_candidates(
        self,
        now: str,
        *,
        group_owners: Sequence[str] | None = None,
    ) -> List[sqlite3.Row]:
        if group_owners is None:
            visible, params = self.summary_write_scope()
            visible = f"{exclude_group_rows()} AND {visible}"
        elif not group_owners:
            return []
        else:
            visible = "owner_key IN (" + ",".join("?" for _ in group_owners) + ")"
            params = list(group_owners)
        return self._sqlite.fetchall(
            f"""SELECT id, raw, importance, topic, ts, session_id, source_context,
                       COALESCE(NULLIF(updated_at,''), created_at, '') AS event_version
                  FROM events WHERE {_DISTILLABLE} AND {visible}
                 ORDER BY importance DESC, id DESC""",
            (now, *params),
        )

    def summary_write_scope(self) -> tuple[str, list[str]]:
        """Rows an id-based summary write may touch in this runtime.

        A trusted private turn keeps the whole readable history of its bound person, so an old
        row under a previously bound owner is still summarized by its own id (its owner and
        source are never rewritten). A group turn is limited to its one write owner and
        trusted cron to the groups the current config still enables. A caller-supplied
        parameter never widens any of them.
        """
        group = self._runtime.group_access()
        if (
            self._runtime.agent_context == "primary"
            and bool(self._runtime.owner_key)
            and not self._runtime.group_scene_active()
        ):
            return self.read_scope_clause(group=group)
        if group.grant is not None:
            return "owner_key=?", [group.grant.write_owner]
        return ("0", []) if group.active else self.group_maintenance_clause()

    def get_distillable_event(self, event_id: int, now: str) -> Optional[sqlite3.Row]:
        visible, params = self.summary_write_scope()
        return self._sqlite.fetchone(
            f"""SELECT id, raw, source_context, importance, topic, ts,
                       COALESCE(NULLIF(updated_at,''), created_at, '') AS event_version
                  FROM events WHERE id=? AND {_DISTILLABLE} AND {visible}""",
            (event_id, now, *params),
        )

    def promote_distilled_event(
        self,
        event_id: int,
        summary: str,
        keywords: str,
        vector: bytes | None,
        now: str,
        *,
        record_distilled_at: bool = True,
        event_version: str | None = None,
    ) -> sqlite3.Row | None:
        visible, params = self.summary_write_scope()
        distilled_at = now if record_distilled_at else None
        version_filter = (
            "AND COALESCE(NULLIF(updated_at,''), created_at, '') = ?"
            if event_version is not None
            else ""
        )
        if event_version is not None:
            params.append(event_version)
        with self._sqlite.transaction() as conn:
            return conn.execute(
                f"""UPDATE events
                       SET summary=?, summary_source=?, keywords=?, vec=COALESCE(?, vec),
                           distilled_at=COALESCE(?, distilled_at), updated_at=?,
                           source_context=CASE WHEN ? IS NOT NULL AND json_valid(source_context) THEN
                               CASE WHEN json_extract(source_context, '$.processing')='group_receipt_ingest'
                                    THEN json_set(source_context, '$.distilled_by', 'maintenance')
                                    ELSE source_context END
                               ELSE source_context END
                     WHERE id=? AND {_DISTILLABLE} AND {visible} {version_filter}
                     RETURNING topic, importance, ts""",
                (
                    summary,
                    SUMMARY_SOURCE_DISTILLED,
                    keywords,
                    vector,
                    distilled_at,
                    now,
                    distilled_at,
                    event_id,
                    now,
                    *params,
                ),
            ).fetchone()

    def recent_merge_rows(self, cutoff: str) -> List[sqlite3.Row]:
        """返回 24 小时内可参与去重的行，包含层级、可信出处和人物主体字段。

        合并方据此保护长期保留行，并按出处及主体分组；深层休眠的行不参与合并，
        否则一次近重复合并就会把休眠事件翻出来或直接删掉。"""
        visible, visible_params = self.group_maintenance_clause()
        return self._sqlite.fetchall(
            f"""SELECT id, keywords, importance, confidence, tier, owner_key, source_context,
                          experience_subject, fact_subject, involved_owner_keys,
                          ({_HAS_GROUNDED_EVIDENCE}) AS grounded
                   FROM events
                   WHERE created_at>=? AND blacklist=0 AND expired_at IS NULL
                     AND superseded_by IS NULL AND claim_kind=''
                     AND tier<>'dormant' AND COALESCE(summary_source,'')<>'gist_faded'
                     AND {visible} ORDER BY id""",
            (cutoff, *visible_params),
        )

    def merge_duplicate_events(
        self,
        survivor_id: int,
        duplicates: List[int],
        importance: float,
        confidence: float,
        now: str,
    ) -> int:
        """Lossless compact: archive, move each occurrence, then delete duplicate IDs in one DB txn."""
        survivor_id = int(survivor_id)
        ids = sorted(set(map(int, duplicates)) - {survivor_id})
        if not ids:
            return 0

        def load(conn: sqlite3.Connection) -> tuple[list[int], list[sqlite3.Row]]:
            protected = set(
                item[0]
                for item in conn.execute(
                    "SELECT event_id FROM recognition_evidence "
                    "WHERE event_id IN (SELECT value FROM json_each(?))",
                    (json.dumps([survivor_id, *ids]),),
                )
            )
            candidates = [event_id for event_id in ids if event_id not in protected]
            if not candidates or survivor_id in protected:
                return [], []
            marks = ",".join("?" for _ in candidates)
            visible, params = self.summary_write_scope()
            rows = conn.execute(
                f"""SELECT id,raw,topic,ts,created_at,updated_at,source_snapshot,source_snapshot_sha256,
                           {_ARCHIVE_COLUMNS}
                    FROM events WHERE id IN (?,{marks}) AND superseded_by IS NULL AND claim_kind='' AND {visible} ORDER BY id""",
                (survivor_id, *candidates, *params),
            ).fetchall()
            return candidates, rows

        candidates, events = self._sqlite.read(load)
        if not candidates or len(events) != len(candidates) + 1:
            return 0
        keep = next(row for row in events if row["id"] == survivor_id)
        rows = [row for row in events if row["id"] != survivor_id]
        text = str(keep["raw"] or "") + "".join(
            f"\n[补充 {row['created_at']}] {row['raw']}" for row in rows
        )
        vector = _embed(text, data_dir=self._runtime.data_dir)
        summary = text[-150:]
        with self._sqlite.transaction() as conn:
            current_ids, current = load(conn)
            if current_ids != candidates or current != events:
                return 0
            ids = candidates
            marks = ",".join("?" for _ in ids)
            for fields, reason in (
                (("owner_key",), "merge_owner_or_row_drift"),
                (("source_context",), "merge_source_drift"),
                (
                    ("experience_subject", "fact_subject", "involved_owner_keys"),
                    "merge_subject_drift",
                ),
            ):
                if any(row[key] != keep[key] for row in rows for key in fields):
                    raise ValueError(reason)
            self._archive_events(conn, rows)
            conn.execute(
                f"""INSERT INTO event_occurrences
                      (event_id, raw, observed_at, source_snapshot, source_snapshot_sha256)
                    SELECT id, raw, created_at, source_snapshot, source_snapshot_sha256
                    FROM events
                    WHERE (id IN ({marks}) OR (id=? AND source_snapshot<>''))
                      AND NOT EXISTS (SELECT 1 FROM event_occurrences WHERE event_id=events.id)
                    ORDER BY id<>?, id""",
                (*ids, survivor_id, survivor_id),
            )
            conn.execute(
                f"UPDATE event_occurrences SET event_id=? WHERE event_id IN ({marks})",
                (survivor_id, *ids),
            )
            conn.execute(
                "UPDATE events SET raw=?, summary=?, vec=COALESCE(?, vec), importance=?, confidence=?, updated_at=? "
                "WHERE id=?",
                (
                    text,
                    summary,
                    _pack_vector(vector),
                    importance,
                    confidence,
                    now,
                    int(survivor_id),
                ),
            )
            conn.execute(f"DELETE FROM events WHERE id IN ({marks})", ids)
        return len(ids)

    def review_source(
        self,
        event_id: int,
        *,
        maintenance: bool,
        conn: sqlite3.Connection | None = None,
    ) -> sqlite3.Row | None:
        visible, params = (
            self.summary_write_scope()
            if maintenance
            else self.read_scope_clause(self._runtime.owner_key)
        )
        sql = f"""SELECT id,raw,updated_at,created_at,owner_key,source_context,
                        experience_subject,fact_subject,ts
                    FROM events WHERE id=? AND blacklist=0 AND superseded_by IS NULL AND {exclude_group_rows()} AND {visible}"""
        args = (event_id, *params)
        return (
            self._sqlite.fetchone(sql, args)
            if conn is None
            else conn.execute(sql, args).fetchone()
        )

    def put_event_review(
        self,
        event_id: int,
        *,
        target: str,
        duty: str,
        baseline_sha256: str,
        source_kind: str,
        significance: str,
        reviewed_text: str,
        now: str,
        covered_text: str = "",
        reviewed_event: sqlite3.Row | None = None,
        maintenance: bool = False,
    ) -> str:
        if event_id > 0 and reviewed_event is None:
            raise ValueError("an event review requires the reviewed source row")
        review_sha = uuid.uuid4().hex
        event_sha = event_version = ""
        with self._sqlite.transaction() as conn:
            if reviewed_event is not None:
                current = self.review_source(
                    event_id, maintenance=maintenance, conn=conn
                )
                # The display timestamp is not part of the reviewed evidence.
                if current is None or current[:-1] != reviewed_event[:-1]:
                    return ""
                event_sha = hashlib.sha256(
                    str(current["raw"] or "").encode("utf-8")
                ).hexdigest()
                event_version = str(
                    current["updated_at"] or current["created_at"] or ""
                )
            conn.execute(
                """INSERT INTO event_reviews
                       (event_id, review_sha256, target, duty, content_sha256, event_sha256,
                        event_version, baseline_sha256, source_kind, significance, reviewed_text,
                        reviewed_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    int(event_id),
                    review_sha,
                    target,
                    duty,
                    hashlib.sha256(reviewed_text.encode("utf-8")).hexdigest(),
                    event_sha,
                    event_version,
                    baseline_sha256,
                    source_kind,
                    significance[:200],
                    reviewed_text,
                    now,
                ),
            )
            if covered_text:
                conn.execute(
                    "INSERT INTO recognition_review_targets(review_sha256, covered_sha256) VALUES(?,?)",
                    (
                        review_sha,
                        hashlib.sha256(covered_text.encode("utf-8")).hexdigest(),
                    ),
                )
        return review_sha

    def get_event_review(self, event_id: int) -> sqlite3.Row | None:
        return self._sqlite.read(lambda conn: latest_event_review(conn, event_id))

    def _forget_owner(self) -> str:
        try:
            owner = str(self._runtime.owner_key or "")
        except PermissionError:
            owner = ""
        if not owner:
            raise PermissionError("forget requires a verified current owner")
        return owner

    def tool_forget(self, args: Mapping[str, Any]) -> dict:
        target = str(args.get("target") or "")
        if target and target not in {"user", "memory"}:
            raise ValueError("target must be user or memory")
        owner = self._forget_owner()
        event_id = args.get("id")
        query = str(args.get("query") or "").strip()
        if event_id is not None:
            ids = [int(event_id)]
        elif query:
            baseline_q = set(_tokens(query) + event_keywords(query).split())
            contig_q = set(_contiguous_tokens(query) + event_keywords(query).split())
            ids = []
            for item in self.search({"query": query, "top_k": 10}, internal=True):
                item_id = item.get("id")
                if (
                    not isinstance(item_id, int)
                    or isinstance(item_id, bool)
                    or item.get("shared")
                ):
                    continue
                raw_text = str(item.get("raw") or "")
                sum_text = str(item.get("summary") or "")
                baseline_row = set(_tokens(raw_text) + _tokens(sum_text))
                contig_row = set(
                    _contiguous_tokens(raw_text) + _contiguous_tokens(sum_text)
                )
                matched = bool(
                    (baseline_q & baseline_row) & (contig_q & contig_row)
                ) or (
                    bool(item.get("embedding_real"))
                    and float(item.get("semantic") or 0.0)
                    >= _EXPLICIT_INJECT_MIN_SEMANTIC
                )
                if matched:
                    ids.append(item_id)
        else:
            raise ValueError("id or query is required")
        db_ids = (
            self._purge_matching_events(
                "id IN (SELECT value FROM json_each(?))",
                (json.dumps(ids),),
                tombstone=True,
                owner=owner,
            )
            if ids
            else []
        )
        deleted = len(db_ids)
        return {
            "deleted": deleted,
            "ids": db_ids,
            "db_ids": db_ids,
            "chroma_ids": [],
            "blacklisted": deleted,
            "target": target or None,
        }

    def recall_rows(
        self,
        now: datetime,
        *,
        read_owners: tuple[str, ...],
        include_shared: bool,
        topic: str,
        created_after: str | None,
        window_start: str | None,
        include_dormant: bool,
        include_expiring: bool,
    ) -> list[sqlite3.Row]:
        return self._recall.recall_rows(
            now,
            read_owners=read_owners,
            include_shared=include_shared,
            topic=topic,
            created_after=created_after,
            window_start=window_start,
            include_dormant=include_dormant,
            include_expiring=include_expiring,
        )

    def query_event_occurrences(self, event_ids: List[int]) -> dict:
        return self._recall.query_event_occurrences(event_ids)

    def tool_search(
        self, args: Mapping[str, Any], *, authority: TurnAuthority
    ) -> List[dict]:
        return self._recall.tool_search(args, authority=authority)

    def public_search(
        self, args: Mapping[str, Any], *, access: TurnAuthority
    ) -> List[dict]:
        return self._recall.public_search(args, access=access)

    def search(
        self,
        args: Mapping[str, Any],
        internal: bool = False,
        for_injection: bool = False,
        explicit_history: bool = False,
        *,
        access: TurnAuthority | None = None,
    ) -> List[dict]:
        return self._recall.search(
            args, internal, for_injection, explicit_history, access=access
        )

    def association_search(
        self,
        args: Mapping[str, Any],
        *,
        for_injection: bool,
        explicit_history: bool,
        access: TurnAuthority | None,
    ) -> list[dict]:
        return self._recall.association_search(
            args,
            for_injection=for_injection,
            explicit_history=explicit_history,
            access=access,
        )
