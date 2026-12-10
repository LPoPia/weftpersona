from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Tuple

from ..infra.clock import shanghai_datetime, sleep_day_iso
from ..infra.event_fields import exclude_group_rows
from ..infra.mood_axes import MOOD, MoodAxes, label
from ..storage.curve import HALF_LIFE_MAX_LONG_DAYS

if TYPE_CHECKING:
    from ..infra.status_store import StatusStore
    from ..storage.sqlite_facade import SqliteFacade

logger = logging.getLogger(__name__)


class _AxisTxAbort(Exception):
    """Internal sentinel to abort a SqliteFacade transaction cleanly."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        super().__init__()
        self.payload = payload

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
_AXIS_EVENT_COLUMNS = ("id, owner_key, raw, summary, tier, created_at, updated_at, "
                       "promoted_reason, shared_view, a_conflict")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_ASCII_ALPHA_PAIR_RE = re.compile(r"[a-z]{2}")
_RAW_PREFIX_RE = re.compile(r"^(?:\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*)+")
_CLEAN_UNIT_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z0-9]+(?:[._-][a-z0-9]+)*")
_GENERIC_CJK_TRIGRAMS = frozenset({
    "的时候", "为什么", "不知道", "怎么样", "有没有", "是不是",
    "我自己", "你觉得", "我觉得", "感觉有", "有一点", "其实我",
    "就是说", "可以说", "应该是", "可能会", "这件事", "那件事",
    "没什么", "算了吧", "怎么说", "还是会", "一直都", "真的好",
})


def _normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _strip_raw_prefix(text: Any) -> str:
    """Remove leading ingest timestamp/provenance brackets such as ``[2026-12-04 21:27|今天晚上]``."""
    return _RAW_PREFIX_RE.sub("", _normalize(text)).strip()


def _trigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", text)
    return {compact[index:index + 3] for index in range(max(0, len(compact) - 2))}


def _clean_cjk_runs(text: str) -> tuple[str, ...]:
    return tuple(_CJK_RUN_RE.findall(str(text or "")))


def _clean_cjk_ngrams(text: str, n: int) -> set[str]:
    grams: set[str] = set()
    for run in _clean_cjk_runs(text):
        if len(run) >= n:
            grams.update(run[index:index + n] for index in range(len(run) - n + 1))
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
    if _contains_sequence(left_seq, right_seq) or _contains_sequence(right_seq, left_seq):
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


def _ordered_trigrams(text: str) -> Tuple[str, ...]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 3:
        return ()
    return tuple(dict.fromkeys(
        compact[index:index + 3] for index in range(len(compact) - 2)
    ))


def _sample_terms(terms: Tuple[str, ...], max_terms: int) -> Tuple[str, ...]:
    if max_terms <= 0:
        raise ValueError("max_terms must be positive")
    total = len(terms)
    if total <= max_terms:
        return terms
    if max_terms == 1:
        return (terms[0],)
    span = total - 1
    denom = max_terms - 1
    return tuple(terms[(index * span) // denom] for index in range(max_terms))


def _prefilter_terms(
    text: str,
    *,
    max_terms: int = _MAX_PREFILTER_TERMS,
) -> Tuple[str, ...]:
    if max_terms <= 0:
        raise ValueError("max_terms must be positive")
    normalized = _normalize(text)
    if len(normalized) < _MIN_TEXT:
        return ()
    ordered = _ordered_trigrams(normalized)
    selected = _sample_terms(ordered, max_terms)
    return tuple(sorted(selected))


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

    def write_owner(self) -> str: ...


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
        if not owner:
            return ""
        trusted = {self._scope.owner_key, self._scope.daily_owner_key}
        try:
            write_owner = self._scope.write_owner()
        except PermissionError:
            write_owner = ""
        if write_owner:
            trusted.add(write_owner)
        return owner if owner in trusted else ""

    def _axis_note_success(self, channel: str, now: datetime) -> None:
        components = self._status.read().get("components")
        current = components.get("memory_axis") if isinstance(components, dict) else None
        if (isinstance(current, dict) and current.get("ok") is False
                and current.get("stage") == channel):
            self._status.write_maintenance("memory_axis", ok=True, stage=channel, now=now)

    def _axis_note_failure(self, owner_key: str, channel: str, reason: str,
                           now: datetime, *, delivered_at: datetime | None = None) -> None:
        if self._sqlite.is_open and owner_key and channel in AXIS_CHANNELS:
            delivery_stamp = delivered_at.isoformat(timespec="microseconds") if delivered_at else None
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
                        (owner_key, channel, str(reason or "write_failed")[:240],
                         now.isoformat(timespec="microseconds"), delivery_stamp),
                    ).fetchone()
                if delivery_stamp is not None and watermark is not None and delivery_stamp < watermark[0]:
                    return
            except (sqlite3.Error, RuntimeError) as exc:
                logger.warning("sanae_mem: memory-axis failure state not written (%s)",
                               type(exc).__name__)
        self._status.write_maintenance("memory_axis", ok=False, stage=channel or "unknown",
                                       error=reason, now=now)

    @staticmethod
    def _axis_event_score(text: str, row: sqlite3.Row) -> Tuple[int, float]:
        return max(
            _match_score(text, _strip_raw_prefix(row["raw"])),
            _match_score(text, _strip_raw_prefix(row["summary"])),
        )

    def _axis_candidate_rows(
        self,
        owner_key: str,
        text: str,
        earliest: str,
        *,
        recall_ids: Sequence[int] | None = None,
    ) -> tuple[list[sqlite3.Row], frozenset[int]]:
        assert self._sqlite.is_open
        allowed = self._read_owner_keys(owner_key)
        placeholders = ",".join("?" for _ in allowed)
        resolved_recall_ids = tuple(
            dict.fromkeys(
                int(eid)
                for eid in (
                    self._current_recall_event_ids() if recall_ids is None else recall_ids
                )
                if type(eid) is int and eid > 0
            )
        )
        recall_set = frozenset(resolved_recall_ids)
        clean_terms: list[str] = []
        for run in _clean_cjk_runs(text):
            if len(run) >= 3:
                clean_terms.extend(run[index:index + 3] for index in range(len(run) - 2))
        clean_terms.extend(sorted(_clean_ascii_tokens(text)))
        deduped = tuple(dict.fromkeys(clean_terms))
        terms: Tuple[str, ...] = (
            tuple(sorted(_sample_terms(deduped, _MAX_PREFILTER_TERMS)))
            if deduped and _content_length(text) >= _MIN_TEXT
            else ()
        )

        def _load(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            rows: list[sqlite3.Row] = []
            seen: set[int] = set()
            for event_id in resolved_recall_ids:
                row = conn.execute(
                    f"SELECT {_AXIS_EVENT_COLUMNS} FROM events "
                    f"WHERE id=? AND owner_key IN ({placeholders}) AND blacklist=0",
                    (event_id, *allowed),
                ).fetchone()
                if row is not None and int(row["id"]) not in seen:
                    seen.add(int(row["id"]))
                    rows.append(row)
            if terms:
                pattern = " OR ".join(
                    ["raw LIKE ? ESCAPE '\\'", "summary LIKE ? ESCAPE '\\'"] * len(terms)
                )
                params: list[Any] = [*allowed, earliest]
                for term in terms:
                    params.extend([_like_pattern(term)] * 2)
                params.append(_AXIS_CANDIDATE_LIMIT)
                for row in conn.execute(
                    f"SELECT {_AXIS_EVENT_COLUMNS} FROM events "
                    f"WHERE owner_key IN ({placeholders}) AND blacklist=0 AND created_at>=? "
                    f"AND ({pattern}) ORDER BY id DESC LIMIT ?",
                    params,
                ).fetchall():
                    if int(row["id"]) not in seen:
                        seen.add(int(row["id"]))
                        rows.append(row)
            return rows

        return self._sqlite.read(_load), recall_set

    def _axis_find_event(
        self,
        owner_key: str,
        user_text: str,
        assistant_text: str,
        now: datetime,
        *,
        recalled_event_ids: Sequence[int] | None = None,
        prefer_prior: bool = True,
    ) -> Optional[sqlite3.Row]:
        assert self._sqlite.is_open
        today = sleep_day_iso(now)
        earliest = (shanghai_datetime(now) - timedelta(days=366)).isoformat()
        current_start = shanghai_datetime(now) - timedelta(hours=6)
        prior: Optional[sqlite3.Row] = None
        prior_score = 0.0
        current: Optional[sqlite3.Row] = None
        current_score = 0.0
        candidates, recall_set = self._axis_candidate_rows(
            owner_key, _normalize(user_text), earliest, recall_ids=recalled_event_ids,
        )
        for row in candidates:
            created = str(row["created_at"] or "")
            try:
                created_at = shanghai_datetime(datetime.fromisoformat(created))
            except (TypeError, ValueError):
                continue
            shared, ratio = self._axis_event_score(user_text, row)
            matched = shared >= _MIN_SHARED_TRIGRAMS and ratio >= _MIN_MATCH_RATIO
            effective_score = ratio if matched else 0.0
            row_id = int(row["id"])
            is_prior_day = sleep_day_iso(created_at) < today
            if is_prior_day:
                if not matched and row_id in recall_set:
                    recalled_score = max(
                        _recalled_pair_score(user_text, assistant_text, _strip_raw_prefix(row["summary"])),
                        _recalled_pair_score(user_text, assistant_text, _strip_raw_prefix(row["raw"])),
                    )
                    if recalled_score > 0.0:
                        matched = True
                        effective_score = recalled_score
                if not matched:
                    continue
                if effective_score > prior_score or (
                    effective_score == prior_score and prior is not None
                    and row_id > int(prior["id"])
                ):
                    prior, prior_score = row, effective_score
            elif created_at >= current_start and matched:
                if effective_score > current_score or (
                    effective_score == current_score and current is not None
                    and row_id > int(current["id"])
                ):
                    current, current_score = row, effective_score
        if prior is not None and (
            prefer_prior or prior_score >= max(_MIN_MATCH_RATIO, current_score * 0.8)
        ):
            return prior
        return current if current is not None else prior

    def _axis_turn_event_fallback(
        self,
        owner_key: str,
        user_text: str,
        assistant_text: str,
        turn_event_ids: Sequence[int],
        now: datetime,
    ) -> Optional[sqlite3.Row]:
        """Link an inner-state flash to a freshly created same-turn paraphrased event."""
        ids = tuple(dict.fromkeys(int(eid) for eid in turn_event_ids if type(eid) is int and eid > 0))
        if not ids:
            return None
        allowed = self._read_owner_keys(owner_key)
        placeholders = ",".join("?" for _ in allowed)
        current_at = shanghai_datetime(now)

        def _load(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
            for event_id in reversed(ids):
                row = conn.execute(
                    f"SELECT {_AXIS_EVENT_COLUMNS} FROM events "
                    f"WHERE id=? AND owner_key IN ({placeholders}) AND blacklist=0",
                    (event_id, *allowed),
                ).fetchone()
                if row is None or int(row["a_conflict"] or 0) >= 2:
                    continue
                try:
                    created_at = shanghai_datetime(datetime.fromisoformat(str(row["created_at"] or "")))
                except (TypeError, ValueError):
                    continue
                if abs((current_at - created_at).total_seconds()) > 300:
                    continue
                raw_body = _strip_raw_prefix(row["raw"])
                summary_body = _strip_raw_prefix(row["summary"])
                if (
                    _recalled_pair_score(user_text, assistant_text, summary_body) > 0.0
                    or _recalled_pair_score(user_text, assistant_text, raw_body) > 0.0
                    or (bool(summary_body) and summary_body != raw_body)
                ):
                    return row
            return None

        return self._sqlite.read(_load)

    @staticmethod
    def _axis_stage(owner_key: str, event_id: int, channel: str,
                    current_day: str, conn: sqlite3.Connection) -> str:
        if channel != "delivered_remention":
            return "instant"
        row = conn.execute(
            """SELECT COUNT(DISTINCT sleep_day) AS days,
                      MIN(sleep_day) AS first_day, MAX(sleep_day) AS last_day
               FROM memory_axis_mentions
               WHERE owner_key=? AND event_id=? AND channel=?""",
            (owner_key, event_id, channel),
        ).fetchone()
        days = int(row["days"] or 0)
        if current_day not in {str(row["first_day"] or ""), str(row["last_day"] or "")}:
            existing = conn.execute(
                """SELECT 1 FROM memory_axis_mentions
                   WHERE owner_key=? AND event_id=? AND channel=? AND sleep_day=?
                   LIMIT 1""",
                (owner_key, event_id, channel, current_day),
            ).fetchone()
            if existing is None:
                days += 1
        if days >= 3:
            return "long"
        if days >= 2:
            return "medium"
        return "instant"

    def _axis_promote_locked(self, owner_key: str, event_id: int, channel: str,
                             mention_id: Optional[int], now: datetime,
                             conn: sqlite3.Connection, reason: str = "") -> Dict[str, Any]:
        row = conn.execute(
            """SELECT id, owner_key, tier, updated_at, promoted_reason, candidate_reason
               FROM events WHERE id=? AND blacklist=0""",
            (int(event_id),),
        ).fetchone()
        if row is None:
            return {"ok": False, "reason": "event_not_found"}
        row_owner = str(row["owner_key"] or "")
        if row_owner not in self._read_owner_keys(owner_key):
            return {"ok": False, "reason": "event_owner_mismatch"}
        if str(row["tier"] or "") == "long":
            return {"ok": True, "promoted": False, "reason": "already_long"}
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
               WHERE id=? AND owner_key=? AND blacklist=0 AND tier<>'long'
                 AND (updated_at IS ? )""",
            (stamp, stamp, float(HALF_LIFE_MAX_LONG_DAYS),
             promoted_reason, int(event_id), row_owner, version),
        )
        if cursor.rowcount != 1:
            return {"ok": False, "reason": "event_version_changed"}
        conn.execute(
            """INSERT OR IGNORE INTO memory_axis_promotions
               (owner_key, event_id, channel, mention_id, previous_tier, promoted_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (owner_key, int(event_id), channel, mention_id, str(row["tier"] or ""), stamp),
        )
        return {"ok": True, "promoted": True, "reason": "promoted"}

    @staticmethod
    def _axis_touch_watermark(conn: sqlite3.Connection, owner_key: str, channel: str,
                              delivery: datetime, turn_id: str, observed_at: datetime) -> None:
        conn.execute(
            """INSERT INTO memory_axis_watermarks
               (owner_key, channel, last_delivered_at, last_turn_id, last_sleep_day,
                last_error, failed_count, updated_at)
               VALUES (?, ?, ?, ?, ?, '', 0, ?)
               ON CONFLICT(owner_key, channel) DO UPDATE SET
                 last_delivered_at=excluded.last_delivered_at,
                 last_turn_id=excluded.last_turn_id,
                 last_sleep_day=excluded.last_sleep_day,
                 last_error='',
                 updated_at=MAX(memory_axis_watermarks.updated_at, excluded.updated_at)
               WHERE memory_axis_watermarks.last_delivered_at <= excluded.last_delivered_at""",
            (owner_key, channel, delivery.isoformat(timespec="microseconds"), turn_id,
             sleep_day_iso(observed_at), shanghai_datetime().isoformat(timespec="microseconds")),
        )

    def _axis_commit_mention(self, *, owner_key: str, turn_id: str, channel: str,
                             event: Optional[sqlite3.Row], user_text: str,
                             assistant_text: str, delivered_at: Optional[datetime],
                             observed_at: datetime, evidence: Dict[str, Any],
                             stage: str, proof: DeliveredExchangeProof | None = None) -> Dict[str, Any]:
        assert self._sqlite.is_open
        event_id = int(event["id"]) if event is not None else None
        now_iso = observed_at.isoformat(timespec="seconds")
        delivery = delivered_at or observed_at
        delivered_iso = delivery.isoformat(timespec="seconds")
        user_quote = proof.user_excerpt[:_QUOTE_LIMIT] if proof is not None else _quote(user_text)
        assistant_quote = proof.reply_excerpt[:_QUOTE_LIMIT] if proof is not None else _quote(assistant_text)
        try:
            with self._sqlite.transaction() as conn:
                existing = conn.execute(
                    """SELECT id, event_id, stage FROM memory_axis_mentions
                       WHERE owner_key=? AND turn_id=? AND channel=?""",
                    (owner_key, turn_id, channel),
                ).fetchone()
                if existing is not None:
                    self._axis_touch_watermark(
                        conn, owner_key, channel, delivery, turn_id, observed_at)
                    return {"ok": True, "recorded": False, "reason": "already_recorded",
                            "mention_id": int(existing["id"]),
                            "event_id": int(existing["event_id"]) if existing["event_id"] else None,
                            "stage": str(existing["stage"] or "instant")}
                if event_id is not None:
                    same_day = conn.execute(
                        """SELECT id, stage FROM memory_axis_mentions
                           WHERE owner_key=? AND event_id=? AND channel=? AND sleep_day=?
                           LIMIT 1""",
                        (owner_key, event_id, channel, sleep_day_iso(observed_at)),
                    ).fetchone()
                    if same_day is not None:
                        self._axis_touch_watermark(
                            conn, owner_key, channel, delivery, turn_id, observed_at)
                        return {"ok": True, "recorded": False, "reason": "same_sleep_day",
                                "mention_id": int(same_day["id"]), "event_id": event_id,
                                "stage": str(same_day["stage"] or "instant")}
                cursor = conn.execute(
                    """INSERT INTO memory_axis_mentions
                       (owner_key, turn_id, event_id, channel, sleep_day, observed_at,
                        delivered_at, user_quote, assistant_quote, user_sha256,
                        assistant_sha256, stage, evidence_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (owner_key, turn_id, event_id, channel, sleep_day_iso(observed_at),
                     now_iso, delivered_iso, user_quote, assistant_quote,
                     _quote_sha(user_quote), _quote_sha(assistant_quote), stage,
                     json.dumps(evidence, ensure_ascii=False, sort_keys=True), now_iso),
                )
                assert cursor.lastrowid is not None
                mention_id = int(cursor.lastrowid)
                promotion: Dict[str, Any] = {"ok": True, "promoted": False, "reason": "not_due"}
                if event_id is not None and (stage == "long" or channel == "inner_state_flash"):
                    promotion = self._axis_promote_locked(
                        owner_key, event_id, channel, mention_id, observed_at, conn)
                    if not promotion.get("ok"):
                        raise _AxisTxAbort({
                            "ok": False,
                            "recorded": False,
                            "reason": str(promotion.get("reason") or "promotion_failed"),
                        })
                self._axis_touch_watermark(
                    conn, owner_key, channel, delivery, turn_id, observed_at)
        except _AxisTxAbort as abort:
            return abort.payload
        return {
            "ok": True, "recorded": True, "mention_id": mention_id,
            "event_id": event_id, "stage": stage,
            "promoted": bool(promotion.get("promoted")),
            "promotion_reason": str(promotion.get("reason") or ""),
        }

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
    ) -> Dict[str, Any]:
        """Record one fully delivered private turn and promote on the third sleep day.

        ``delivered_at`` is mandatory (epoch seconds or ISO-8601).  Missing delivery,
        empty text, an untrusted owner or an unreadable turn id is a real failure and
        leaves the watermark untouched.
        """
        channel = "delivered_remention"
        owner = self.trusted_owner(owner_key)
        text = _normalize(user_text)
        answer = _normalize(assistant_text)
        turn = _normalize(turn_id)
        now = shanghai_datetime()
        if not self._sqlite.is_open or not owner or not text or not answer or not turn:
            reason = ("not_initialized" if not self._sqlite.is_open else
                      "untrusted_owner" if not owner else
                      "empty_text" if not text or not answer else "turn_id_required")
            self._axis_note_failure(owner, channel, reason, now)
            return {"ok": False, "recorded": False, "reason": reason}
        delivered: datetime | None = None
        try:
            if isinstance(delivered_at, datetime):
                delivered = shanghai_datetime(delivered_at)
            elif isinstance(delivered_at, (int, float)) and not isinstance(delivered_at, bool):
                delivered = shanghai_datetime(float(delivered_at))
            elif isinstance(delivered_at, str) and delivered_at.strip():
                delivered = shanghai_datetime(datetime.fromisoformat(delivered_at.strip()))
            else:
                raise ValueError("delivery_time_required")
            if delivered > now + timedelta(minutes=5):
                raise ValueError("delivery_time_in_future")
            event = self._axis_find_event(
                owner, text, answer, delivered,
                recalled_event_ids=recalled_event_ids, prefer_prior=True,
            )
            event_id = int(event["id"]) if event is not None else None
            stage = "instant"
            if event_id is not None:
                stage = self._sqlite.read(
                    lambda conn: self._axis_stage(
                        owner, event_id, channel, sleep_day_iso(delivered), conn
                    )
                )
            evidence: Dict[str, Any] = {"kind": "delivered_turn", "event_match": bool(event)}
            matched_proof = proof if event is not None else None
            if matched_proof is not None:
                evidence["private_exchange"] = {
                    "incoming_message_id": matched_proof.incoming_message_id,
                    "outgoing_message_id": matched_proof.outgoing_message_id,
                }
            result = self._axis_commit_mention(
                owner_key=owner, turn_id=turn, channel=channel, event=event,
                user_text=text, assistant_text=answer, delivered_at=delivered,
                observed_at=delivered,
                evidence=evidence,
                stage=stage, proof=matched_proof,
            )
            if not result.get("ok"):
                self._axis_note_failure(owner, channel, str(result.get("reason")), now, delivered_at=delivered)
            else:
                self._axis_note_success(channel, now)
            return result
        except (sqlite3.Error, RuntimeError, ValueError, OverflowError, OSError) as exc:
            logger.warning("sanae_mem: delivered remention write failed (%s)",
                           type(exc).__name__)
            self._axis_note_failure(owner, channel, f"{type(exc).__name__}:{exc}", now, delivered_at=delivered)
            return {"ok": False, "recorded": False,
                    "reason": f"{type(exc).__name__}:{exc}"}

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
    ) -> Dict[str, Any]:
        """Promote a marked mood transition with supporting evidence from the same owner."""
        channel = "inner_state_flash"
        owner = self.trusted_owner(owner_key)
        text = _normalize(user_text)
        answer = _normalize(assistant_text)
        turn = _normalize(turn_id)
        try:
            current_at = shanghai_datetime(
                now if isinstance(now, datetime)
                or (isinstance(now, (int, float)) and not isinstance(now, bool))
                else None
            )
        except (TypeError, ValueError, OverflowError, OSError):
            current_at = shanghai_datetime()
        if not self._sqlite.is_open or not owner or not turn or not (text or answer):
            reason = ("not_initialized" if not self._sqlite.is_open else
                      "untrusted_owner" if not owner else
                      "turn_id_required" if not turn else "empty_text")
            self._axis_note_failure(owner, channel, reason, current_at)
            return {"ok": False, "recorded": False, "reason": reason}
        if current_state is None:
            self._axis_note_failure(owner, channel, "state_axes_required", current_at, delivered_at=current_at)
            return {"ok": False, "recorded": False, "reason": "state_axes_required"}
        if now is None:
            current_at = shanghai_datetime(current_state.revision_at)
        previous_at = shanghai_datetime(previous_state.revision_at) if previous_state else current_at
        if current_at < previous_at:
            self._axis_note_failure(owner, channel, "state_time_reversed", current_at, delivered_at=current_at)
            return {"ok": False, "recorded": False, "reason": "state_time_reversed"}

        def processed() -> None:
            with self._sqlite.transaction() as conn:
                self._axis_touch_watermark(
                    conn, owner, channel, current_at, turn, current_at)
            self._axis_note_success(channel, current_at)

        try:
            if previous_state is None:
                processed()
                return {"ok": True, "recorded": False, "reason": "no_previous_state"}
            current = current_state.axes
            previous = previous_state.axes
            start = current.head.mood - current.delta
            start_label = label(start, MOOD)
            end_label = label(current.head.mood, MOOD)
            mood_bands = [name for _, name in MOOD]
            band_change = abs(mood_bands.index(end_label) - mood_bands.index(start_label))
            slept = sleep_day_iso(current_at) > sleep_day_iso(previous_at)
            direction = current.tags()["delta"]
            strong_shift = band_change > 0 and (
                direction in {"骤升", "骤降"} or (band_change >= 2 and direction != "平稳")
            )
            afterglow = (
                slept and bool(text) and previous.head.conflict
                and previous.private is not None and previous.private.conflict
                and start == round(previous.head.mood / 2)
                and previous.head.mood < current.head.mood <= -16
                and current.private is not None and current.private.conflict
            )
            peak_delta = abs(current.delta) / 100
            if not (strong_shift or afterglow):
                processed()
                return {"ok": True, "recorded": False, "reason": "no_strong_shift",
                        "delta": peak_delta, "slept": slept}
            query = text or answer
            event = self._axis_find_event(
                owner, query, answer, current_at,
                recalled_event_ids=recalled_event_ids, prefer_prior=False,
            )
            if event is None and strong_shift and turn_event_ids:
                event = self._axis_turn_event_fallback(owner, text, answer, turn_event_ids, current_at)
            if event is None:
                processed()
                return {"ok": True, "recorded": False, "reason": "no_event_evidence",
                        "delta": round(peak_delta, 4), "slept": slept}
            try:
                event_day = sleep_day_iso(datetime.fromisoformat(str(event["created_at"] or "")))
            except (TypeError, ValueError):
                event_day = sleep_day_iso(current_at)
            if afterglow and not strong_shift and event_day >= sleep_day_iso(current_at):
                processed()
                return {"ok": True, "recorded": False, "reason": "afterglow_without_prior_event",
                        "delta": round(peak_delta, 4), "slept": slept}
            conflict_evidence = int(event["a_conflict"] or 0) >= 2
            if conflict_evidence and current.private is not None and (
                current.private.conflict or current.private.defense >= 20
            ):
                processed()
                return {"ok": True, "recorded": False, "reason": "conflict_episode",
                        "delta": round(peak_delta, 4), "slept": slept}
            result = self._axis_commit_mention(
                owner_key=owner, turn_id=turn, channel=channel, event=event,
                user_text=text, assistant_text=answer, delivered_at=None,
                observed_at=current_at,
                evidence={"kind": "inner_state_flash", "delta": round(peak_delta, 4),
                          "slept": slept, "previous_mood": start_label, "current_mood": end_label,
                          "retained_afterglow": afterglow and not strong_shift,
                          "conflict_evidence": conflict_evidence},
                stage="instant",
            )
            if not result.get("ok"):
                self._axis_note_failure(owner, channel, str(result.get("reason")), current_at, delivered_at=current_at)
            else:
                self._axis_note_success(channel, current_at)
                result["delta"] = round(peak_delta, 4)
                result["slept"] = slept
            return result
        except (sqlite3.Error, RuntimeError, ValueError, OverflowError, OSError) as exc:
            logger.warning("sanae_mem: inner-state flash write failed (%s)",
                           type(exc).__name__)
            self._axis_note_failure(
                owner, channel, f"{type(exc).__name__}:{exc}", current_at, delivered_at=current_at,
            )
            return {"ok": False, "recorded": False,
                    "reason": f"{type(exc).__name__}:{exc}"}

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
            self._axis_note_failure("", "explicit_save", "not_initialized", shanghai_datetime(now))
            return {"ok": False, "promoted": False, "reason": "not_initialized"}
        owner = self.trusted_owner(owner_key if owner_key is not None else self._scope.owner_key)
        if not owner:
            self._axis_note_failure("", "explicit_save", "untrusted_owner", shanghai_datetime(now))
            return {"ok": False, "promoted": False, "reason": "untrusted_owner"}
        stamp = shanghai_datetime(now)
        try:
            try:
                with self._sqlite.transaction() as conn:
                    result = self._axis_promote_locked(
                        owner, int(event_id), "explicit_save", None, stamp, conn, reason=reason)
                    if not result.get("ok"):
                        raise _AxisTxAbort(result)
                    conn.execute(
                        """INSERT INTO memory_axis_watermarks
                           (owner_key, channel, last_delivered_at, last_turn_id,
                            last_sleep_day, last_error, failed_count, updated_at)
                           VALUES (?, 'explicit_save', ?, '', ?, '', 0, ?)
                           ON CONFLICT(owner_key, channel) DO UPDATE SET
                             last_delivered_at=excluded.last_delivered_at,
                             last_sleep_day=excluded.last_sleep_day,
                             last_error='', updated_at=excluded.updated_at""",
                        (owner, stamp.isoformat(timespec="seconds"),
                         sleep_day_iso(stamp), stamp.isoformat(timespec="seconds")),
                    )
            except _AxisTxAbort as abort:
                result = abort.payload
            if not result.get("ok"):
                self._axis_note_failure(owner, "explicit_save",
                                        str(result.get("reason")), stamp)
                return {**result, "promoted": False}
            self._axis_note_success("explicit_save", stamp)
            return result
        except (sqlite3.Error, RuntimeError, TypeError, ValueError, OverflowError, OSError) as exc:
            logger.warning("sanae_mem: explicit-save promotion failed (%s)",
                           type(exc).__name__)
            self._axis_note_failure(owner, "explicit_save", f"{type(exc).__name__}:{exc}", stamp)
            return {"ok": False, "promoted": False,
                    "reason": f"{type(exc).__name__}:{exc}"}

    @staticmethod
    def _latest_event_review(conn: sqlite3.Connection, event_id: int) -> Optional[sqlite3.Row]:
        """Select the true chronologically latest review across mixed ISO timezone offsets."""
        rows = conn.execute(
            """SELECT rowid, event_sha256, duty, target, reviewed_text, reviewed_at
               FROM event_reviews
               WHERE event_id=?""",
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
        owner = self.trusted_owner(owner_key if owner_key is not None else self._scope.owner_key)
        if not owner:
            return {"ok": False, "promoted_ids": [], "reason": "untrusted_owner"}
        cap = max(0, int(limit))
        if cap == 0:
            return {"ok": True, "promoted_ids": [], "checked": 0}
        stamp = shanghai_datetime(now)
        allowed = self._read_owner_keys(owner)
        placeholders = ",".join("?" for _ in allowed)

        def _load_candidate_ids(conn: sqlite3.Connection) -> list[int]:
            rows = conn.execute(
                f"""SELECT DISTINCT e.id, e.importance, e.affect, e.recall_count
                    FROM events e
                    JOIN event_reviews r ON r.event_id = e.id
                    WHERE e.tier = 'short'
                      AND e.blacklist = 0
                      AND e.expired_at IS NULL
                      AND COALESCE(e.a_conflict, 0) < 2
                      AND {exclude_group_rows("e.owner_key")}
                      AND e.owner_key IN ({placeholders})
                    ORDER BY e.importance DESC, e.affect DESC, e.recall_count DESC, e.id DESC""",
                tuple(allowed),
            ).fetchall()
            return [int(row["id"]) for row in rows]

        try:
            candidate_ids = self._sqlite.read(_load_candidate_ids)
        except sqlite3.Error as exc:
            logger.warning("sanae_mem: nightly reviewed promotion query failed (%s)",
                           type(exc).__name__)
            return {"ok": False, "promoted_ids": [], "reason": f"{type(exc).__name__}:{exc}"}

        promoted_ids: list[int] = []
        aborted: list[dict[str, Any]] = []
        checked = 0
        for event_id in candidate_ids:
            if len(promoted_ids) >= cap:
                break
            checked += 1
            promoted_this = False
            try:
                with self._sqlite.transaction() as conn:
                    row = conn.execute(
                        f"""SELECT id, owner_key, raw, tier, importance, affect, recall_count,
                                   a_conflict, blacklist, expired_at
                            FROM events
                            WHERE id=?
                              AND tier='short'
                              AND blacklist=0
                              AND expired_at IS NULL
                              AND COALESCE(a_conflict, 0) < 2
                              AND {exclude_group_rows("owner_key")}
                              AND owner_key IN ({placeholders})""",
                        (event_id, *allowed),
                    ).fetchone()
                    if row is None:
                        continue
                    latest_review = self._latest_event_review(conn, event_id)
                    if latest_review is None:
                        continue
                    if (
                        str(latest_review["duty"] or "") not in ("user", "memory")
                        or str(latest_review["target"] or "") not in ("user", "memory")
                        or not str(latest_review["reviewed_text"] or "").strip()
                    ):
                        continue
                    raw_sha = hashlib.sha256(str(row["raw"] or "").encode("utf-8")).hexdigest()
                    if str(latest_review["event_sha256"] or "") != raw_sha:
                        continue
                    remention_row = conn.execute(
                        """SELECT COUNT(DISTINCT sleep_day) AS days
                           FROM memory_axis_mentions
                           WHERE owner_key=? AND event_id=? AND channel='delivered_remention'""",
                        (owner, event_id),
                    ).fetchone()
                    remention_days = int(remention_row["days"] or 0) if remention_row is not None else 0
                    if not (
                        float(row["importance"] or 0.0) >= _NIGHTLY_REVIEW_MIN_IMPORTANCE
                        or int(row["affect"] or 0) >= _NIGHTLY_REVIEW_MIN_AFFECT
                        or int(row["recall_count"] or 0) >= _NIGHTLY_REVIEW_MIN_RECALLS
                        or remention_days >= _NIGHTLY_REVIEW_MIN_REMENTION_DAYS
                    ):
                        continue
                    result = self._axis_promote_locked(
                        owner, event_id, "explicit_save", None, stamp, conn,
                        reason="nightly_review",
                    )
                    if not result.get("ok"):
                        raise _AxisTxAbort(result)
                    if aborted:
                        conn.execute(
                            """INSERT INTO memory_axis_watermarks
                               (owner_key, channel, last_delivered_at, last_turn_id,
                                last_sleep_day, last_error, failed_count, updated_at)
                               VALUES (?, 'explicit_save', ?, '', ?, '', 0, ?)
                               ON CONFLICT(owner_key, channel) DO UPDATE SET
                                 last_delivered_at=excluded.last_delivered_at,
                                 last_sleep_day=excluded.last_sleep_day,
                                 updated_at=excluded.updated_at""",
                            (owner, stamp.isoformat(timespec="seconds"),
                             sleep_day_iso(stamp), stamp.isoformat(timespec="seconds")),
                        )
                    else:
                        conn.execute(
                            """INSERT INTO memory_axis_watermarks
                               (owner_key, channel, last_delivered_at, last_turn_id,
                                last_sleep_day, last_error, failed_count, updated_at)
                               VALUES (?, 'explicit_save', ?, '', ?, '', 0, ?)
                               ON CONFLICT(owner_key, channel) DO UPDATE SET
                                 last_delivered_at=excluded.last_delivered_at,
                                 last_sleep_day=excluded.last_sleep_day,
                                 last_error='', updated_at=excluded.updated_at""",
                            (owner, stamp.isoformat(timespec="seconds"),
                             sleep_day_iso(stamp), stamp.isoformat(timespec="seconds")),
                        )
                    promoted_this = bool(result.get("promoted"))
            except _AxisTxAbort as abort:
                abort_reason = str(abort.payload.get("reason") or "promote_aborted")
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
                logger.warning("sanae_mem: nightly reviewed promotion write failed (%s)",
                               type(exc).__name__)
                self._axis_note_failure(owner, "explicit_save", f"{type(exc).__name__}:{exc}", stamp)
                return {"ok": False, "promoted_ids": promoted_ids,
                        "reason": f"{type(exc).__name__}:{exc}"}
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
