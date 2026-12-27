from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Tuple

from ..infra.clock import shanghai_datetime, sleep_day_iso
from ..infra.event_fields import exclude_group_rows
from ..infra.mood_axes import MOOD, MoodAxes, label
from ..storage.event_store import HALF_LIFE_MAX_LONG_DAYS, latest_event_review

if TYPE_CHECKING:
    from ..infra.status_store import StatusStore
    from ..storage.database import SqliteFacade

logger = logging.getLogger(__name__)


class _AxisTxAbort(Exception):
    pass


AXIS_CHANNELS = (
    "delivered_remention",
    "inner_state_flash",
    "explicit_save",
)
_MIN_TEXT = 8
_MIN_SHARED_TRIGRAMS = 4
_MIN_MATCH_RATIO = 0.20
_QUOTE_LIMIT = 500
_NIGHTLY_REVIEW_MIN_IMPORTANCE = 0.70
_NIGHTLY_REVIEW_MIN_AFFECT = 2
_NIGHTLY_REVIEW_MIN_RECALLS = 1
_NIGHTLY_REVIEW_MIN_REMENTION_DAYS = 2
_NIGHTLY_REVIEW_DEFAULT_LIMIT = 10
_AXIS_CANDIDATE_LIMIT = 120
# Cap prefilter trigrams so `2 * len(terms)` OR-ed LIKE clauses stay <= 256,
# well below SQLite's default SQLITE_MAX_EXPR_DEPTH (1000).
_MAX_PREFILTER_TERMS: int = 128
_AXIS_EVENT_COLUMNS = (
    "id, owner_key, raw, summary, tier, created_at, updated_at, "
    "candidate_reason, promoted_reason, shared_view, a_conflict"
)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_ASCII_ALPHA_PAIR_RE = re.compile(r"[a-z]{2}")
_RAW_PREFIX_RE = re.compile(r"^(?:\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*)+")
_CLEAN_UNIT_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z0-9]+(?:[._-][a-z0-9]+)*")
_GENERIC_CJK_TRIGRAMS = frozenset(
    {
        "的时候",
        "为什么",
        "不知道",
        "怎么样",
        "有没有",
        "是不是",
        "我自己",
        "你觉得",
        "我觉得",
        "感觉有",
        "有一点",
        "其实我",
        "就是说",
        "可以说",
        "应该是",
        "可能会",
        "这件事",
        "那件事",
        "没什么",
        "算了吧",
        "怎么说",
        "还是会",
        "一直都",
        "真的好",
    }
)


def _normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _strip_raw_prefix(text: Any) -> str:
    """Remove leading ingest timestamp/provenance brackets such as ``[2026-12-04 21:27|今天晚上]``."""
    return _RAW_PREFIX_RE.sub("", _normalize(text)).strip()


def _clean_cjk_runs(text: str) -> tuple[str, ...]:
    return tuple(_CJK_RUN_RE.findall(str(text or "")))


def _clean_cjk_ngrams(text: str, n: int) -> set[str]:
    grams: set[str] = set()
    for run in _clean_cjk_runs(text):
        if len(run) >= n:
            grams.update(run[index : index + n] for index in range(len(run) - n + 1))
    return grams


def _clean_ascii_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _ASCII_WORD_RE.findall(str(text or "").lower()):
        if len(match) >= 3 and _ASCII_ALPHA_PAIR_RE.search(match):
            tokens.add(match)
    return tokens


def _clean_sequence(text: str) -> str:
    """Canonical lowercase sequence of CJK runs and valid ASCII words for verbatim containment."""
    parts: list[str] = []
    for unit in _CLEAN_UNIT_RE.findall(str(text or "").lower()):
        if "\u4e00" <= unit[0] <= "\u9fff":
            parts.append(unit)
        elif len(unit) >= 3 and _ASCII_ALPHA_PAIR_RE.search(unit):
            parts.append(unit)
    return " ".join(parts)


def _content_tokens(text: str, *, drop_generic: bool = False) -> set[str]:
    cjk = _clean_cjk_ngrams(text, 3)
    if drop_generic:
        cjk -= _GENERIC_CJK_TRIGRAMS
    return cjk | _clean_ascii_tokens(text)


def _content_length(text: str) -> int:
    cjk_len = sum(len(run) for run in _clean_cjk_runs(text))
    ascii_len = sum(len(tok) for tok in _clean_ascii_tokens(text))
    return cjk_len + ascii_len


def _contains_sequence(needle: str, haystack: str) -> bool:
    """Check whether canonical sequence ``needle`` appears in ``haystack`` with ASCII word boundaries."""
    if not needle or not haystack or len(needle) > len(haystack):
        return False
    need_left = needle[0].isascii()
    need_right = needle[-1].isascii()
    pos = 0
    while True:
        start = haystack.find(needle, pos)
        if start < 0:
            return False
        end = start + len(needle)
        left_ok = (not need_left) or start == 0 or haystack[start - 1] == " "
        right_ok = (not need_right) or end == len(haystack) or haystack[end] == " "
        if left_ok and right_ok:
            return True
        pos = start + 1


def _match_score(query: str, candidate: str) -> Tuple[int, float]:
    """Score literal content overlap while ignoring kaomoji, punctuation, and bare numbers."""
    left_len = _content_length(query)
    right_len = _content_length(candidate)
    if left_len < _MIN_TEXT or right_len < _MIN_TEXT:
        return 0, 0.0
    left_seq = _clean_sequence(query)
    right_seq = _clean_sequence(candidate)
    if _contains_sequence(left_seq, right_seq) or _contains_sequence(
        right_seq, left_seq
    ):
        return max(left_len, _MIN_SHARED_TRIGRAMS), 1.0
    left_tokens = _content_tokens(query)
    if not left_tokens:
        return 0, 0.0
    shared = len(left_tokens & _content_tokens(candidate))
    return shared, shared / len(left_tokens)


def _recalled_pair_score(user_text: str, assistant_text: str, candidate: str) -> float:
    """Confirm that a turn's delivered exchange actually continued a recalled prior event.

    A single shared ASCII keyword (e.g. 'gemini') is never enough on its own even if
    both sides mention it: require either a shared non-generic CJK phrase or at least
    two distinct shared tokens across the recalled event.
    """
    cand_cjk = _clean_cjk_ngrams(candidate, 3) - _GENERIC_CJK_TRIGRAMS
    cand_ascii = _clean_ascii_tokens(candidate)
    cand_tokens = cand_cjk | cand_ascii
    if not cand_tokens:
        return 0.0
    user_hits = _content_tokens(user_text, drop_generic=True) & cand_tokens
    assistant_hits = _content_tokens(assistant_text, drop_generic=True) & cand_tokens
    combined = user_hits | assistant_hits
    has_cjk_hit = bool(combined & cand_cjk)
    if user_hits and assistant_hits and (has_cjk_hit or len(combined) >= 2):
        return min(0.95, 0.35 + 0.12 * len(combined))
    if len(user_hits) >= 2:
        return min(0.90, 0.30 + 0.12 * len(user_hits))
    if len(assistant_hits) >= 3:
        cand_bi = _clean_cjk_ngrams(candidate, 2)
        if _clean_cjk_ngrams(user_text, 2) & cand_bi:
            return min(0.85, 0.25 + 0.08 * len(assistant_hits))
    return 0.0


def _prefilter_terms(text: str) -> tuple[str, ...]:
    if _content_length(text) < _MIN_TEXT:
        return ()
    terms = tuple(
        dict.fromkeys(
            [
                run[index : index + 3]
                for run in _clean_cjk_runs(text)
                for index in range(len(run) - 2)
            ]
            + sorted(_clean_ascii_tokens(text))
        )
    )
    if len(terms) <= _MAX_PREFILTER_TERMS:
        return terms
    return tuple(
        terms[index * (len(terms) - 1) // (_MAX_PREFILTER_TERMS - 1)]
        for index in range(_MAX_PREFILTER_TERMS)
    )


def _like_pattern(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _quote(value: Any) -> str:
    return _normalize(value)[:_QUOTE_LIMIT]


def _quote_sha(quote: str) -> str:
    return hashlib.sha256(quote.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DeliveredExchangeProof:
    incoming_message_id: str
    outgoing_message_id: str
    user_excerpt: str
    reply_excerpt: str


class AxisState(Protocol):
    @property
    def axes(self) -> MoodAxes: ...

    @property
    def revision_at(self) -> float: ...


class MemoryAxisScope(Protocol):
    @property
    def owner_key(self) -> str: ...

    @property
    def daily_owner_key(self) -> str: ...


class MemoryAxis:
    """Record memory mentions and promotions against the current turn's scope.

    Public worker contracts::

        record_delivered_rementions(*, owner_key, user_text, assistant_text,
                                    turn_id, delivered_at, proof=None)
        record_inner_state_flash(*, owner_key, user_text, assistant_text,
                                 turn_id, previous_state, current_state, now)

    Both return a JSON-serializable dict.  ``ok=False`` is a real failure: the
    corresponding watermark was not advanced.  ``recorded=False`` with ``ok=True``
    means this turn was already recorded (idempotent replay) or did not deepen.
    """

    def __init__(
        self,
        sqlite: SqliteFacade,
        *,
        scope: MemoryAxisScope,
        read_owner_keys: Callable[[str], Sequence[str]],
        current_recall_event_ids: Callable[[], tuple[int, ...]],
        status: StatusStore,
    ) -> None:
        self._sqlite = sqlite
        self._scope = scope
        self._read_owner_keys = read_owner_keys
        self._current_recall_event_ids = current_recall_event_ids
        self._status = status

    def trusted_owner(self, owner_key: str) -> str:
        owner = str(owner_key or "").strip()
        return (
            owner
            if owner in (self._scope.owner_key, self._scope.daily_owner_key)
            else ""
        )

    def _axis_note_success(self, channel: str, now: datetime) -> None:
        components = self._status.read().get("components")
        current = (
            components.get("memory_axis") if isinstance(components, dict) else None
        )
        if (
            isinstance(current, dict)
            and current.get("ok") is False
            and current.get("stage") == channel
        ):
            self._status.write_maintenance(
                "memory_axis", ok=True, stage=channel, now=now
            )

    def _axis_note_failure(
        self,
        owner_key: str,
        channel: str,
        reason: str,
        now: datetime,
        *,
        delivered_at: datetime | None = None,
    ) -> None:
        if self._sqlite.is_open and owner_key and channel in AXIS_CHANNELS:
            delivery_stamp = (
                delivered_at.isoformat(timespec="microseconds")
                if delivered_at
                else None
            )
            try:
                with self._sqlite.transaction() as conn:
                    watermark = conn.execute(
                        """INSERT INTO memory_axis_watermarks
                           (owner_key, channel, last_error, failed_count, updated_at)
                           VALUES (?, ?, ?, 1, ?)
                           ON CONFLICT(owner_key, channel) DO UPDATE SET
                             last_error=CASE WHEN ? < last_delivered_at THEN last_error ELSE excluded.last_error END,
                             failed_count=memory_axis_watermarks.failed_count + 1,
                             updated_at=MAX(memory_axis_watermarks.updated_at, excluded.updated_at)
                           RETURNING last_delivered_at""",
                        (
                            owner_key,
                            channel,
                            str(reason or "write_failed")[:240],
                            now.isoformat(timespec="microseconds"),
                            delivery_stamp,
                        ),
                    ).fetchone()
                if (
                    delivery_stamp is not None
                    and watermark is not None
                    and delivery_stamp < watermark[0]
                ):
                    return
            except (sqlite3.Error, RuntimeError) as exc:
                logger.warning(
                    "sanae_mem: memory-axis failure state not written (%s)",
                    type(exc).__name__,
                )
        self._status.write_maintenance(
            "memory_axis", ok=False, stage=channel or "unknown", error=reason, now=now
        )

    def _axis_find_event(
        self,
        owner_key: str,
        user_text: str,
        assistant_text: str,
        now: datetime,
        *,
        recalled_event_ids: Sequence[int] | None,
        prefer_prior: bool,
        turn_event_ids: Sequence[int] = (),
    ) -> sqlite3.Row | None:
        allowed = self._read_owner_keys(owner_key)
        recalled_ids = (
            self._current_recall_event_ids()
            if recalled_event_ids is None
            else recalled_event_ids
        )
        recalled = frozenset(
            eid for eid in recalled_ids if type(eid) is int and eid > 0
        )
        query_text = user_text or assistant_text
        terms = _prefilter_terms(query_text)
        turn_ids = tuple(
            dict.fromkeys(eid for eid in turn_event_ids if type(eid) is int and eid > 0)
        )
        if not allowed or not (terms or recalled or turn_ids):
            return None
        pattern = " OR ".join(
            ["raw LIKE ? ESCAPE '\\'", "summary LIKE ? ESCAPE '\\'"] * len(terms)
        )
        rows = self._sqlite.fetchall(
            f"""WITH scoped AS NOT MATERIALIZED (
                    SELECT {_AXIS_EVENT_COLUMNS} FROM events
                     WHERE owner_key IN (SELECT value FROM json_each(?)) AND blacklist=0 AND superseded_by IS NULL
                ), recent AS (
                    SELECT id FROM scoped WHERE created_at>=? AND ({pattern or "0"})
                     ORDER BY id DESC LIMIT ?
                ), ranked AS (
                    SELECT id FROM recent UNION SELECT value FROM json_each(?)
                ), fresh AS (
                    SELECT value AS id, key AS ordinal FROM json_each(?)
                )
                SELECT scoped.*, ranked.id IS NOT NULL AS rankable,
                       CASE WHEN COALESCE(a_conflict,0)<2 THEN fresh.ordinal END AS fallback_order
                  FROM scoped LEFT JOIN ranked USING (id) LEFT JOIN fresh USING (id)
                 WHERE ranked.id IS NOT NULL OR fresh.id IS NOT NULL""",
            (
                json.dumps(list(allowed)),
                (shanghai_datetime(now) - timedelta(days=366)).isoformat(),
                *(needle for term in terms for needle in (_like_pattern(term),) * 2),
                _AXIS_CANDIDATE_LIMIT,
                json.dumps(sorted(recalled)),
                json.dumps(turn_ids),
            ),
        )
        today = sleep_day_iso(now)
        current_at = shanghai_datetime(now)
        current_start = current_at - timedelta(hours=6)
        best: dict[bool, tuple[float, int, sqlite3.Row]] = {}
        fallback: list[tuple[int, sqlite3.Row]] = []
        for row in rows:
            try:
                created_at = shanghai_datetime(
                    datetime.fromisoformat(row["created_at"] or "")
                )
            except (TypeError, ValueError):
                continue
            if (
                row["fallback_order"] is not None
                and abs((current_at - created_at).total_seconds()) <= 300
            ):
                fallback.append((row["fallback_order"], row))
            if not row["rankable"]:
                continue
            is_prior = sleep_day_iso(created_at) < today
            if not is_prior and created_at < current_start:
                continue
            texts = (_strip_raw_prefix(row["raw"]), _strip_raw_prefix(row["summary"]))
            shared, ratio = max(
                _match_score(query_text, candidate) for candidate in texts
            )
            if shared >= _MIN_SHARED_TRIGRAMS and ratio >= _MIN_MATCH_RATIO:
                score = ratio
            elif is_prior and row["id"] in recalled:
                score = max(
                    _recalled_pair_score(query_text, assistant_text, candidate)
                    for candidate in texts
                )
            else:
                continue
            previous = best.get(is_prior)
            if score > 0 and (previous is None or (score, row["id"]) > previous[:2]):
                best[is_prior] = (score, row["id"], row)
        prior, current = best.get(True), best.get(False)
        if prior and (
            prefer_prior
            or current is None
            or prior[0] >= max(_MIN_MATCH_RATIO, current[0] * 0.8)
        ):
            return prior[2]
        if winner := current or prior:
            return winner[2]
        for _, row in sorted(fallback, key=lambda item: item[0], reverse=True):
            raw = _strip_raw_prefix(row["raw"])
            summary = _strip_raw_prefix(row["summary"])
            if (summary and summary != raw) or any(
                _recalled_pair_score(user_text, assistant_text, body) > 0
                for body in (summary, raw)
            ):
                return row
        return None

    def _axis_promote_locked(
        self,
        owner_key: str,
        event_id: int,
        channel: str,
        mention_id: Optional[int],
        now: datetime,
        conn: sqlite3.Connection,
        reason: str = "",
        *,
        row: sqlite3.Row | None = None,
    ) -> str:
        row = (
            row
            if row is not None
            else conn.execute(
                """SELECT id, owner_key, tier, updated_at, promoted_reason, candidate_reason
               FROM events WHERE id=? AND blacklist=0 AND superseded_by IS NULL""",
                (int(event_id),),
            ).fetchone()
        )
        if row is None:
            raise _AxisTxAbort("event_not_found")
        row_owner = str(row["owner_key"] or "")
        if row_owner not in self._read_owner_keys(owner_key):
            raise _AxisTxAbort("event_owner_mismatch")
        if str(row["tier"] or "") == "long":
            return "already_long"
        version = row["updated_at"]
        stamp = now.isoformat(timespec="seconds")
        if reason:
            promoted_reason = reason
        elif channel == "explicit_save":
            promoted_reason = str(row["candidate_reason"] or "") or "manual"
        else:
            promoted_reason = f"memory_axis:{channel}"
        cursor = conn.execute(
            """UPDATE events SET tier='long', promoted_at=?, last_active_at=?,
                      recall_count=MAX(recall_count, 3),
                      half_life_days=?,
                      curve_ttl='', pending_to='', ttl_expire=NULL, expired_at=NULL,
                      promoted_reason=?
               WHERE id=? AND owner_key=? AND blacklist=0 AND superseded_by IS NULL AND tier<>'long'
                 AND (updated_at IS ? )""",
            (
                stamp,
                stamp,
                float(HALF_LIFE_MAX_LONG_DAYS),
                promoted_reason,
                int(event_id),
                row_owner,
                version,
            ),
        )
        if cursor.rowcount != 1:
            raise _AxisTxAbort("event_version_changed")
        conn.execute(
            """INSERT OR IGNORE INTO memory_axis_promotions
               (owner_key, event_id, channel, mention_id, previous_tier, promoted_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                owner_key,
                int(event_id),
                channel,
                mention_id,
                str(row["tier"] or ""),
                stamp,
            ),
        )
        return "promoted"

    @staticmethod
    def _advance_watermark(
        conn: sqlite3.Connection,
        owner: str,
        channel: str,
        now: datetime,
        turn_id: str = "",
        *,
        preserve_error: bool = False,
    ) -> None:
        explicit = channel == "explicit_save"
        stamp = now.isoformat(timespec="seconds" if explicit else "microseconds")
        updated = (
            stamp
            if explicit
            else shanghai_datetime().isoformat(timespec="microseconds")
        )
        conn.execute(
            """INSERT INTO memory_axis_watermarks
               (owner_key,channel,last_delivered_at,last_turn_id,last_sleep_day,last_error,failed_count,updated_at)
               VALUES (?,?,?,?,?,'',0,?)
               ON CONFLICT(owner_key,channel) DO UPDATE SET
                 last_delivered_at=excluded.last_delivered_at,
                 last_turn_id=CASE WHEN ? THEN last_turn_id ELSE excluded.last_turn_id END,
                 last_sleep_day=excluded.last_sleep_day,
                 last_error=CASE WHEN ? THEN last_error ELSE '' END,
                 updated_at=CASE WHEN ? THEN excluded.updated_at ELSE MAX(updated_at,excluded.updated_at) END
               WHERE ? OR last_delivered_at<=excluded.last_delivered_at""",
            (
                owner,
                channel,
                stamp,
                turn_id,
                sleep_day_iso(now),
                updated,
                explicit,
                preserve_error,
                explicit,
                explicit,
            ),
        )

    def _axis_commit_mention(
        self,
        *,
        owner_key: str,
        turn_id: str,
        channel: str,
        event: sqlite3.Row | None,
        user_text: str,
        assistant_text: str,
        observed_at: datetime,
        evidence: dict[str, Any],
        proof: DeliveredExchangeProof | None = None,
    ) -> dict[str, Any]:
        event_id = event["id"] if event is not None else None
        day = sleep_day_iso(observed_at)
        stamp = observed_at.isoformat(timespec="seconds")
        with self._sqlite.transaction() as conn:
            duplicate = conn.execute(
                """SELECT id,event_id,stage,turn_id FROM memory_axis_mentions
                   WHERE owner_key=? AND channel=?
                     AND (turn_id=? OR (event_id=? AND sleep_day=?))
                   ORDER BY (turn_id=?) DESC,id LIMIT 1""",
                (owner_key, channel, turn_id, event_id, day, turn_id),
            ).fetchone()
            replay = duplicate is not None and duplicate["turn_id"] == turn_id
            if event is not None and not replay:
                # Metadata-only touches do not replace the content and scope that matched.
                permitted = self._read_owner_keys(owner_key)
                fields = ("owner_key", "raw", "summary", "a_conflict", "created_at")
                match = " AND ".join(f"{field} IS ?" for field in fields)
                current = conn.execute(
                    f"""SELECT {_AXIS_EVENT_COLUMNS} FROM events WHERE id=? AND blacklist=0 AND superseded_by IS NULL
                       AND owner_key IN (SELECT value FROM json_each(?)) AND {match}""",
                    (
                        event_id,
                        json.dumps(list(permitted)),
                        *(event[field] for field in fields),
                    ),
                ).fetchone()
                if current is None:
                    raise _AxisTxAbort("event_version_changed")
                event = current
            if duplicate is not None:
                self._advance_watermark(conn, owner_key, channel, observed_at, turn_id)
                return {
                    "ok": True,
                    "recorded": False,
                    "reason": "already_recorded" if replay else "same_sleep_day",
                    "mention_id": duplicate["id"],
                    "event_id": duplicate["event_id"],
                    "stage": duplicate["stage"] or "instant",
                }
            stage = "instant"
            if event_id is not None and channel == "delivered_remention":
                (days,) = conn.execute(
                    """SELECT COUNT(DISTINCT sleep_day) FROM memory_axis_mentions
                       WHERE owner_key=? AND event_id=? AND channel=?""",
                    (owner_key, event_id, channel),
                ).fetchone()
                stage = ("instant", "medium", "long")[min(days, 2)]
            user_quote = (
                proof.user_excerpt[:_QUOTE_LIMIT] if proof else _quote(user_text)
            )
            reply_quote = (
                proof.reply_excerpt[:_QUOTE_LIMIT] if proof else _quote(assistant_text)
            )
            mention_id = conn.execute(
                """INSERT INTO memory_axis_mentions
                   (owner_key,turn_id,event_id,channel,sleep_day,observed_at,delivered_at,
                    user_quote,assistant_quote,user_sha256,assistant_sha256,stage,evidence_json,created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    owner_key,
                    turn_id,
                    event_id,
                    channel,
                    day,
                    stamp,
                    stamp,
                    user_quote,
                    reply_quote,
                    _quote_sha(user_quote),
                    _quote_sha(reply_quote),
                    stage,
                    json.dumps(evidence, ensure_ascii=False, sort_keys=True),
                    stamp,
                ),
            ).lastrowid
            assert mention_id is not None
            promotion = "not_due"
            if event_id is not None and (
                stage == "long" or channel == "inner_state_flash"
            ):
                promotion = self._axis_promote_locked(
                    owner_key,
                    event_id,
                    channel,
                    mention_id,
                    observed_at,
                    conn,
                    row=event,
                )
            self._advance_watermark(conn, owner_key, channel, observed_at, turn_id)
        return {
            "ok": True,
            "recorded": True,
            "mention_id": mention_id,
            "event_id": event_id,
            "stage": stage,
            "promoted": promotion == "promoted",
            "promotion_reason": promotion,
        }

    def _mention_failure(
        self,
        owner: str,
        channel: str,
        now: datetime,
        reason: str,
        *,
        delivery: datetime | None = None,
    ) -> dict[str, Any]:
        self._axis_note_failure(owner, channel, reason, now, delivered_at=delivery)
        return {"ok": False, "recorded": False, "reason": reason}

    def record_delivered_rementions(
        self,
        *,
        owner_key: str,
        user_text: str,
        assistant_text: str,
        turn_id: str,
        delivered_at: datetime | str | int | float,
        proof: DeliveredExchangeProof | None = None,
        recalled_event_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Record an actual private delivery; promote only on a third distinct sleep day."""
        channel = "delivered_remention"
        owner = self.trusted_owner(owner_key)
        text, answer, turn = map(_normalize, (user_text, assistant_text, turn_id))
        now = shanghai_datetime()
        if not (self._sqlite.is_open and owner and text and answer and turn):
            reason = (
                "not_initialized"
                if not self._sqlite.is_open
                else "untrusted_owner"
                if not owner
                else "empty_text"
                if not (text and answer)
                else "turn_id_required"
            )
            return self._mention_failure(owner, channel, now, reason)
        delivered = None
        try:
            if isinstance(delivered_at, str) and delivered_at.strip():
                delivered_at = datetime.fromisoformat(delivered_at.strip())
            if not isinstance(delivered_at, (datetime, int, float)) or isinstance(
                delivered_at, bool
            ):
                raise ValueError("delivery_time_required")
            delivered = shanghai_datetime(delivered_at)
            if delivered > now + timedelta(minutes=5):
                raise ValueError("delivery_time_in_future")
            event = self._axis_find_event(
                owner,
                text,
                answer,
                delivered,
                recalled_event_ids=recalled_event_ids,
                prefer_prior=True,
            )
            evidence: dict[str, Any] = {
                "kind": "delivered_turn",
                "event_match": event is not None,
            }
            proof = proof if event is not None else None
            if proof:
                evidence["private_exchange"] = {
                    "incoming_message_id": proof.incoming_message_id,
                    "outgoing_message_id": proof.outgoing_message_id,
                }
            result = self._axis_commit_mention(
                owner_key=owner,
                turn_id=turn,
                channel=channel,
                event=event,
                user_text=text,
                assistant_text=answer,
                observed_at=delivered,
                evidence=evidence,
                proof=proof,
            )
        except _AxisTxAbort as exc:
            return self._mention_failure(
                owner, channel, now, str(exc), delivery=delivered
            )
        except (sqlite3.Error, RuntimeError, ValueError, OverflowError, OSError) as exc:
            logger.warning(
                "sanae_mem: delivered remention write failed (%s)", type(exc).__name__
            )
            return self._mention_failure(
                owner, channel, now, f"{type(exc).__name__}:{exc}", delivery=delivered
            )
        self._axis_note_success(channel, now)
        return result

    def record_inner_state_flash(
        self,
        *,
        owner_key: str,
        user_text: str,
        assistant_text: str,
        turn_id: str,
        previous_state: AxisState | None,
        current_state: AxisState | None,
        now: datetime | int | float | None,
        recalled_event_ids: Sequence[int] | None = None,
        turn_event_ids: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Promote an event only if the same owner's state shows a supported transition."""
        channel = "inner_state_flash"
        owner = self.trusted_owner(owner_key)
        text, answer, turn = map(_normalize, (user_text, assistant_text, turn_id))
        try:
            current_at = shanghai_datetime(now if not isinstance(now, bool) else None)
        except (TypeError, ValueError, OverflowError, OSError):
            current_at = shanghai_datetime()
        if not (self._sqlite.is_open and owner and turn and (text or answer)):
            reason = (
                "not_initialized"
                if not self._sqlite.is_open
                else "untrusted_owner"
                if not owner
                else "turn_id_required"
                if not turn
                else "empty_text"
            )
            return self._mention_failure(owner, channel, current_at, reason)
        if current_state is None:
            return self._mention_failure(
                owner, channel, current_at, "state_axes_required", delivery=current_at
            )
        if now is None:
            current_at = shanghai_datetime(current_state.revision_at)
        previous_at = (
            shanghai_datetime(previous_state.revision_at)
            if previous_state
            else current_at
        )
        if current_at < previous_at:
            return self._mention_failure(
                owner, channel, current_at, "state_time_reversed", delivery=current_at
            )

        def processed(reason: str, **details: Any) -> dict[str, Any]:
            with self._sqlite.transaction() as conn:
                self._advance_watermark(conn, owner, channel, current_at, turn)
            self._axis_note_success(channel, current_at)
            return {"ok": True, "recorded": False, "reason": reason, **details}

        try:
            if previous_state is None:
                return processed("no_previous_state")
            current, previous = current_state.axes, previous_state.axes
            start = current.head.mood - current.delta
            start_label, end_label = label(start, MOOD), label(current.head.mood, MOOD)
            mood_bands = [name for _, name in MOOD]
            band_change = abs(
                mood_bands.index(end_label) - mood_bands.index(start_label)
            )
            today = sleep_day_iso(current_at)
            slept = today > sleep_day_iso(previous_at)
            direction = current.tags()["delta"]
            strong_shift = band_change > 0 and (
                direction in {"骤升", "骤降"}
                or (band_change >= 2 and direction != "平稳")
            )
            private = current.private
            afterglow = (
                slept
                and bool(text)
                and previous.head.conflict
                and previous.private is not None
                and previous.private.conflict
                and start == round(previous.head.mood / 2)
                and previous.head.mood < current.head.mood <= -16
                and private is not None
                and private.conflict
            )
            delta = round(abs(current.delta) / 100, 4)
            details = {"delta": delta, "slept": slept}
            if not (strong_shift or afterglow):
                return processed("no_strong_shift", **details)
            event = self._axis_find_event(
                owner,
                text,
                answer,
                current_at,
                recalled_event_ids=recalled_event_ids,
                prefer_prior=False,
                turn_event_ids=turn_event_ids if strong_shift else (),
            )
            if event is None:
                return processed("no_event_evidence", **details)
            if (
                afterglow
                and not strong_shift
                and sleep_day_iso(datetime.fromisoformat(event["created_at"])) >= today
            ):
                return processed("afterglow_without_prior_event", **details)
            conflict = int(event["a_conflict"] or 0) >= 2
            if (
                conflict
                and private is not None
                and (private.conflict or private.defense >= 20)
            ):
                return processed("conflict_episode", **details)
            result = self._axis_commit_mention(
                owner_key=owner,
                turn_id=turn,
                channel=channel,
                event=event,
                user_text=text,
                assistant_text=answer,
                observed_at=current_at,
                evidence={
                    "kind": channel,
                    **details,
                    "previous_mood": start_label,
                    "current_mood": end_label,
                    "retained_afterglow": afterglow and not strong_shift,
                    "conflict_evidence": conflict,
                },
            )
        except _AxisTxAbort as exc:
            return self._mention_failure(
                owner, channel, current_at, str(exc), delivery=current_at
            )
        except (sqlite3.Error, RuntimeError, ValueError, OverflowError, OSError) as exc:
            logger.warning(
                "sanae_mem: inner-state flash write failed (%s)", type(exc).__name__
            )
            return self._mention_failure(
                owner,
                channel,
                current_at,
                f"{type(exc).__name__}:{exc}",
                delivery=current_at,
            )
        self._axis_note_success(channel, current_at)
        return {**result, **details}

    def promote_explicit_save(
        self,
        event_id: int,
        *,
        owner_key: Optional[str] = None,
        now: Optional[datetime] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Channel 3: the persona's own save tool or nightly consolidation review."""
        if not self._sqlite.is_open:
            self._axis_note_failure(
                "", "explicit_save", "not_initialized", shanghai_datetime(now)
            )
            return {"ok": False, "promoted": False, "reason": "not_initialized"}
        owner = self.trusted_owner(
            owner_key if owner_key is not None else self._scope.owner_key
        )
        if not owner:
            self._axis_note_failure(
                "", "explicit_save", "untrusted_owner", shanghai_datetime(now)
            )
            return {"ok": False, "promoted": False, "reason": "untrusted_owner"}
        stamp = shanghai_datetime(now)
        try:
            with self._sqlite.transaction() as conn:
                outcome = self._axis_promote_locked(
                    owner,
                    int(event_id),
                    "explicit_save",
                    None,
                    stamp,
                    conn,
                    reason=reason,
                )
                self._advance_watermark(conn, owner, "explicit_save", stamp)
        except _AxisTxAbort as exc:
            self._axis_note_failure(owner, "explicit_save", str(exc), stamp)
            return {"ok": False, "promoted": False, "reason": str(exc)}
        except (
            sqlite3.Error,
            RuntimeError,
            TypeError,
            ValueError,
            OverflowError,
            OSError,
        ) as exc:
            logger.warning(
                "sanae_mem: explicit-save promotion failed (%s)", type(exc).__name__
            )
            error = f"{type(exc).__name__}:{exc}"
            self._axis_note_failure(owner, "explicit_save", error, stamp)
            return {"ok": False, "promoted": False, "reason": error}
        self._axis_note_success("explicit_save", stamp)
        return {"ok": True, "promoted": outcome == "promoted", "reason": outcome}

    def promote_nightly_reviewed(
        self,
        *,
        owner_key: Optional[str] = None,
        now: Optional[datetime] = None,
        limit: int = _NIGHTLY_REVIEW_DEFAULT_LIMIT,
    ) -> Dict[str, Any]:
        """Promote short events that passed nightly semantic review and hold a second signal.

        Re-validates event raw hash, latest chronological review verdict, conflict level,
        and reinforcement signals inside the same write transaction that performs the
        promotion so concurrent edits cannot bypass the gate.
        """
        if not self._sqlite.is_open:
            return {"ok": False, "promoted_ids": [], "reason": "not_initialized"}
        owner = self.trusted_owner(
            owner_key if owner_key is not None else self._scope.owner_key
        )
        if not owner:
            return {"ok": False, "promoted_ids": [], "reason": "untrusted_owner"}
        cap = max(0, int(limit))
        if cap == 0:
            return {"ok": True, "promoted_ids": [], "checked": 0}
        stamp = shanghai_datetime(now)
        allowed = self._read_owner_keys(owner)
        placeholders = ",".join("?" for _ in allowed)

        eligible = f"""tier='short' AND blacklist=0 AND superseded_by IS NULL AND expired_at IS NULL
                       AND COALESCE(a_conflict, 0) < 2
                       AND {exclude_group_rows()}
                       AND owner_key IN ({placeholders})"""
        try:
            candidates = self._sqlite.fetchall(
                f"""SELECT id FROM events WHERE {eligible}
                    AND EXISTS (SELECT 1 FROM event_reviews WHERE event_id=events.id)
                    ORDER BY importance DESC, affect DESC, recall_count DESC, id DESC""",
                tuple(allowed),
            )
        except sqlite3.Error as exc:
            logger.warning(
                "sanae_mem: nightly reviewed promotion query failed (%s)",
                type(exc).__name__,
            )
            return {
                "ok": False,
                "promoted_ids": [],
                "reason": f"{type(exc).__name__}:{exc}",
            }

        promoted_ids: list[int] = []
        aborted: list[dict[str, Any]] = []
        checked = 0
        for candidate in candidates:
            event_id = int(candidate["id"])
            if len(promoted_ids) >= cap:
                break
            checked += 1
            promoted_this = False
            try:
                with self._sqlite.transaction() as conn:
                    row = conn.execute(
                        f"""SELECT id, owner_key, raw, tier, importance, affect, recall_count,
                                   updated_at, candidate_reason
                            FROM events WHERE id=? AND {eligible}
                            AND (importance>=? OR affect>=? OR recall_count>=? OR (
                                SELECT COUNT(DISTINCT sleep_day) FROM memory_axis_mentions
                                WHERE owner_key=? AND event_id=events.id AND channel='delivered_remention'
                            )>=?)""",
                        (
                            event_id,
                            *allowed,
                            _NIGHTLY_REVIEW_MIN_IMPORTANCE,
                            _NIGHTLY_REVIEW_MIN_AFFECT,
                            _NIGHTLY_REVIEW_MIN_RECALLS,
                            owner,
                            _NIGHTLY_REVIEW_MIN_REMENTION_DAYS,
                        ),
                    ).fetchone()
                    if row is None:
                        continue
                    latest_review = latest_event_review(conn, event_id)
                    if latest_review is None:
                        continue
                    if (
                        str(latest_review["duty"] or "") not in ("user", "memory")
                        or str(latest_review["target"] or "") not in ("user", "memory")
                        or not str(latest_review["reviewed_text"] or "").strip()
                    ):
                        continue
                    raw_sha = hashlib.sha256(
                        str(row["raw"] or "").encode("utf-8")
                    ).hexdigest()
                    if str(latest_review["event_sha256"] or "") != raw_sha:
                        continue
                    result = self._axis_promote_locked(
                        owner,
                        event_id,
                        "explicit_save",
                        None,
                        stamp,
                        conn,
                        reason="nightly_review",
                        row=row,
                    )
                    self._advance_watermark(
                        conn,
                        owner,
                        "explicit_save",
                        stamp,
                        preserve_error=bool(aborted),
                    )
                    promoted_this = result == "promoted"
            except _AxisTxAbort as abort:
                abort_reason = str(abort)
                logger.warning(
                    "sanae_mem: nightly reviewed promotion aborted for event %d (%s)",
                    event_id,
                    abort_reason,
                )
                self._axis_note_failure(
                    owner, "explicit_save", f"event:{event_id}:{abort_reason}", stamp
                )
                aborted.append({"event_id": event_id, "reason": abort_reason})
                continue
            except sqlite3.Error as exc:
                logger.warning(
                    "sanae_mem: nightly reviewed promotion write failed (%s)",
                    type(exc).__name__,
                )
                self._axis_note_failure(
                    owner, "explicit_save", f"{type(exc).__name__}:{exc}", stamp
                )
                return {
                    "ok": False,
                    "promoted_ids": promoted_ids,
                    "reason": f"{type(exc).__name__}:{exc}",
                }
            if promoted_this:
                promoted_ids.append(event_id)
        if promoted_ids and not aborted:
            self._axis_note_success("explicit_save", stamp)
        if aborted:
            return {
                "ok": False,
                "promoted_ids": promoted_ids,
                "checked": checked,
                "aborted": aborted,
                "reason": f"aborted:{aborted[0]['reason']}",
            }
        return {"ok": True, "promoted_ids": promoted_ids, "checked": checked}
