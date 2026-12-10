from __future__ import annotations

import json
import logging
import re
import sqlite3
from datetime import date, datetime, timedelta
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Protocol, Tuple

from ..infra.clock import shanghai_datetime
from ..storage.sqlite_facade import SqliteFacade

logger = logging.getLogger(__name__)

from .daily_inputs import (
    _is_question_clause, _is_second_person_clause, _is_system_injection,
    _looks_secret, _scrub_face_tags, _split_clauses,
    is_short_lived_daily_activity,
    KIND_CONSTRAINT, KIND_FACT, KIND_THREAD,
    MAX_BASIS_CHARS, MAX_BLOCK_TEXT_CHARS, MAX_OPEN_THREADS,
    SHORT_LIVED_DAILY_TTL_SECONDS,
    SOURCE_INFERENCE, SOURCE_STATEMENT, STALE_TTL_DAYS, STALE_TTL_MAX_DAYS, THREAD_TTL_DAYS,
    _CHAT_META, _Decision,
    _ROUTINE, _SUSTAINED_HORIZON,
    _TRANSIENT_STATE,
    _norm_text, _now_iso,
)
from ..infra.textutil import _tokens

KIND_PRIVATE_NOTE = "PRIVATE_NOTE"
KIND_PRIVATE_SHARE = "PRIVATE_SHARE"
PRIVATE_CUE_TTL_DAYS = 4


def private_topics(values: object) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 3:
        return ()
    if any(not isinstance(value, str) or not 2 <= len(value.strip()) <= 20
           or not any(char.isalpha() for char in value) or _looks_secret(value)
           for value in values):
        return ()
    return tuple(dict.fromkeys(value.strip() for value in values))


@dataclass(frozen=True)
class PrivateShareSeed:
    owner_key: str
    profile_key: str
    source_turn: str
    text: str
    source_quote: str
    source_ref: str
    topics: tuple[str, ...]
    today: str
    material_kind: Literal["finding", "thought"]


def _row_source(row: Any) -> str:
    try:
        value = str(row["source_kind"] or "").strip()
    except (IndexError, KeyError):
        return SOURCE_STATEMENT
    return value or SOURCE_STATEMENT


def _sustained_horizon(text: str) -> bool:
    return _SUSTAINED_HORIZON.search(str(text or "")) is not None


def _default_ttl(today: str, sustained: bool = False) -> Optional[str]:
    days = STALE_TTL_MAX_DAYS if sustained else STALE_TTL_DAYS
    try:
        return (date.fromisoformat(today) + timedelta(days=days)).isoformat()
    except ValueError:
        return None


def _shares_content(left: str, right: str, min_len: int = 3) -> bool:
    a, b = _norm_text(left), _norm_text(right)
    if len(a) < min_len or len(b) < min_len:
        return False
    return any(a[index:index + min_len] in b for index in range(len(a) - min_len + 1))


def _is_transient_state(text: str) -> bool:
    return _TRANSIENT_STATE.search(str(text or "")) is not None


_THREAD_COMMON_WORDS = (
    "好奇", "随口", "提到", "提起", "那个", "什么", "怎么", "到底", "为什么", "一下",
    "了解", "琢磨", "查查", "看看", "自己", "今天", "最近", "觉得", "打算",
    "回头", "细聊", "说的",
)


def _thread_core_text(text: str) -> str:
    value = str(text or "")
    for word in _THREAD_COMMON_WORDS:
        value = value.replace(word, " ")
    return value


def _thread_core_tokens(text: str) -> set[str]:
    value = _thread_core_text(text)
    tokens = set(_tokens(value))
    for run in re.findall(r"[\u4e00-\u9fff]+", value):
        tokens.update(run[index:index + 2] for index in range(len(run) - 1))
        tokens.update(run[index:index + 3] for index in range(len(run) - 2))
    return {token for token in tokens if len(token) >= 2}


def _thread_same_topic(thread_text: str, target_text: str) -> bool:
    left_tokens = _thread_core_tokens(thread_text)
    right_text = _thread_core_text(target_text)
    shared = left_tokens & _thread_core_tokens(target_text)
    if not shared:
        return False
    if any(len(token) >= 3 and not token.isascii() and token in right_text for token in shared):
        return True
    non_ascii_shared = [token for token in shared if not token.isascii() and len(token) == 2]
    ascii_shared = [token for token in shared if token.isascii()]
    if len(ascii_shared) >= 2:
        return True
    if ascii_shared and (non_ascii_shared or len(left_tokens) <= 1):
        return True
    return len(non_ascii_shared) >= 2


def _resolve_daily_expiry(decision: "_Decision", row: Any, today: str) -> Optional[str]:
    existing = ""
    stored = ""
    if row is not None:
        try:
            existing = str(row["expires_on"] or "")
            stored = str(row["text"] or "")
        except (IndexError, KeyError):
            existing, stored = "", ""
    if str(decision.kind) == KIND_THREAD:
        if existing:
            return existing
        if decision.expires_on:
            return decision.expires_on
        try:
            return (date.fromisoformat(today) + timedelta(days=THREAD_TTL_DAYS)).isoformat()
        except ValueError:
            return None
    if decision.expires_on:
        return decision.expires_on
    if str(decision.kind) != KIND_CONSTRAINT:
        return existing or None
    quote = str(decision.quote or "")
    text = str(decision.text or "")
    if _is_transient_state(text or quote):
        return today
    if existing and existing > today and not _shares_content(quote, stored):
        return existing
    return _default_ttl(today, _sustained_horizon(quote or text or stored))


_QUOTED_ROW = re.compile(r'^[“"「『].*[”"」』]$', re.S)


def _view_noise(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return True
    if _QUOTED_ROW.match(value):
        return True
    clauses = _split_clauses(value) or [value]
    return (
        any(_CHAT_META.fullmatch(clause) for clause in clauses)
        or any(_is_question_clause(clause) for clause in clauses)
        or any(_is_second_person_clause(clause) for clause in clauses)
    )


def _fact_rank(row: Any) -> Tuple[int, int]:
    text = str(row["text"] or "")
    return (1 if _ROUTINE.search(text) else 0, -int(row["entry_id"]))


class DailyWriteRejected(RuntimeError):
    pass


class DailyAuthorScope(Protocol):
    @property
    def daily_owner_key(self) -> str: ...


class DailyState:
    def __init__(self, sqlite: SqliteFacade, *, scope: DailyAuthorScope) -> None:
        self._sqlite = sqlite
        self._scope = scope

    def record_private_share(self, share: PrivateShareSeed) -> bool:
        topics = private_topics(share.topics)
        if (
            not share.owner_key or share.owner_key != self._scope.daily_owner_key
            or not share.profile_key or not share.source_turn.strip() or not share.text.strip()
            or not share.source_quote.strip() or not share.source_ref.strip() or not topics
            or _looks_secret(share.text) or _looks_secret(share.source_quote) or _looks_secret(share.source_ref)
            or _is_system_injection(share.text)
        ):
            raise DailyWriteRejected("private share missing trusted scope or evidence")
        with self._sqlite.transaction() as conn:
            recorded = conn.execute(
                "SELECT 1 FROM daily_context WHERE owner_key=? AND profile_key=? "
                "AND kind=? AND source_turn=?",
                (share.owner_key, share.profile_key, KIND_PRIVATE_SHARE, share.source_turn),
            ).fetchone()
            if recorded is not None:
                return False
            entry_id = self.open_daily_entry(
                owner_key=share.owner_key, profile_key=share.profile_key, kind=KIND_PRIVATE_SHARE,
                slot=f"share:{share.material_kind}:{share.source_turn}", text=share.text.strip(),
                opened_on=share.today, now=_now_iso(),
                expires_on=(date.fromisoformat(share.today) + timedelta(days=PRIVATE_CUE_TTL_DAYS - 1)).isoformat(),
                source_quote=share.source_quote, source_turn=share.source_turn, source_ref=share.source_ref,
                source_kind=SOURCE_INFERENCE if share.material_kind == "thought" else SOURCE_STATEMENT,
                author_kind="self", topics=topics,
            )
            if entry_id is None:
                raise DailyWriteRejected("private share insert returned no id")
            return True

    def transaction(self) -> AbstractContextManager[sqlite3.Connection]:
        return self._sqlite.transaction()

    def apply(
        self, scope: Tuple[str, str], decisions: List[_Decision], today: str, session_id: str,
        *,
        expire_stale: bool = True,
        stale_slots: frozenset[tuple[str, str]] = frozenset(),
        turn_id: str = "",
    ) -> bool:
        owner, profile = scope
        now = _now_iso()
        written = False
        if expire_stale:
            self.expire_stale_daily_facts(
                owner_key=owner, profile_key=profile, today=today, now=now,
            )
        for decision in decisions:
            source_turn = turn_id if decision.kind == KIND_PRIVATE_NOTE else session_id
            if self._apply_one(owner, profile, decision, today, now, source_turn, stale_slots):
                written = True
        return written

    def _apply_one(
        self, owner: str, profile: str, decision: _Decision, today: str, now: str, source_turn: str,
        stale_slots: frozenset[tuple[str, str]] = frozenset(),
    ) -> bool:
        kind, slot, action = decision.kind, decision.slot, decision.action
        if (kind, slot) in stale_slots:
            return False
        if kind == KIND_PRIVATE_NOTE:
            if not source_turn:
                raise DailyWriteRejected("private note missing source turn")
            if self._sqlite.fetchone(
                "SELECT 1 FROM daily_context WHERE owner_key=? AND profile_key=? "
                "AND kind=? AND source_turn=? AND (slot=? OR ?)",
                (owner, profile, kind, source_turn, slot, action == "set"),
            ) is not None:
                return False
        if kind == KIND_THREAD and (action == "clear" or not decision.text):
            if action != "clear":
                return False
        if action == "clear":
            row = self.find_active_daily_entry(
                owner_key=owner, profile_key=profile, kind=kind, slot=slot,
            )
            if row is None:
                return False
            for _attempt in (0, 1):
                if self.cas_supersede_daily_entry(
                    owner_key=owner, profile_key=profile, entry_id=int(row["entry_id"]),
                    version=int(row["version"]), status="closed", now=now,
                ):
                    return True
                row = self.find_active_daily_entry(
                    owner_key=owner, profile_key=profile, kind=kind, slot=slot,
                )
                if row is None:
                    return False
            raise DailyWriteRejected("daily_context clear conflict")

        text = _scrub_face_tags(str(decision.text or "")).strip()
        quote = decision.quote if kind == KIND_PRIVATE_NOTE else _scrub_face_tags(str(decision.quote or ""))
        if kind == KIND_THREAD and _ROUTINE.search(text):
            return False
        if _looks_secret(text) or _looks_secret(quote):
            logger.info("sanae_mem: daily_context rejected (secret)")
            return False
        row = self.find_active_daily_entry(
            owner_key=owner, profile_key=profile, kind=kind, slot=slot,
        )
        if kind == KIND_PRIVATE_NOTE:
            if action == "set" and row is not None:
                return False
            if action == "update" and row is None:
                return False
        if kind == KIND_THREAD and row is None:
            for candidate in self.list_active_daily_entries(
                    owner_key=owner, profile_key=profile, today=today):
                if str(candidate["kind"]) != KIND_THREAD:
                    continue
                candidate_text = str(candidate["text"] or "")
                candidate_quote = str(candidate["source_quote"] or "")
                if (_shares_content(text, candidate_text)
                        or _shares_content(quote, candidate_quote)
                        or _thread_same_topic(
                            f"{text} {quote}", f"{candidate_text} {candidate_quote}")):
                    if (kind, str(candidate["slot"])) in stale_slots:
                        return False
                    row = candidate
                    slot = str(candidate["slot"])
                    break
        expires = _resolve_daily_expiry(decision, row, today)
        opened_on = str(row["opened_on"] or today) if (kind == KIND_THREAD and row is not None) else today
        if row is not None:
            if not text:
                raise DailyWriteRejected("daily_context update not storable")
            if (str(row["text"] or "") == text
                    and str(row["expires_on"] or "") == str(expires or "")
                    and (kind != KIND_PRIVATE_NOTE or tuple(json.loads(row["topics"])) == decision.topics)
                    and _row_source(row) == decision.source_kind):
                return False
        else:
            if not text:
                return False
            if kind == KIND_THREAD:
                stats = self.daily_active_stats(owner_key=owner, profile_key=profile)
                if stats["counts"].get(KIND_THREAD, 0) >= MAX_OPEN_THREADS:
                    logger.info("sanae_mem: daily_context rejected (%s quota)", kind)
                    return False
            author_kind = "maintainer" if self._scope.daily_owner_key else "unknown"
            try:
                entry_id = self.open_daily_entry(
                    owner_key=owner, profile_key=profile, kind=kind, slot=slot, text=text,
                    opened_on=today, now=now, expires_on=expires,
                    source_quote=quote, source_turn=source_turn,
                    source_kind=decision.source_kind,
                    author_kind=author_kind, topics=decision.topics,
                )
                if entry_id is None:
                    raise DailyWriteRejected("daily_context insert returned no id")
                return True
            except sqlite3.IntegrityError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                    raise
                row = self.find_active_daily_entry(
                    owner_key=owner, profile_key=profile, kind=kind, slot=slot,
                )
                if row is None:
                    raise
                expires = _resolve_daily_expiry(decision, row, today)
                if kind == KIND_THREAD:
                    opened_on = str(row["opened_on"] or today)
        if not self.cas_update_daily_entry(
            owner_key=owner, profile_key=profile, entry_id=int(row["entry_id"]),
            version=int(row["version"]), text=text, opened_on=opened_on,
            expires_on=expires, source_quote=quote,
            source_turn=source_turn, now=now, source_kind=decision.source_kind, topics=decision.topics,
        ):
            raise DailyWriteRejected("daily_context update conflict")
        return True

    def render(
        self, scope: Tuple[str, str], today: str, *, now: float | datetime | None = None,
    ) -> str:
        owner, profile = scope
        try:
            rows = self.list_active_daily_entries(
                owner_key=owner, profile_key=profile, today=today,
            )
        except sqlite3.OperationalError as exc:
            logger.warning("sanae_mem: daily_context read failed (%s)", type(exc).__name__)
            return ""

        now_dt = shanghai_datetime(now)

        def opened_today(row: Any) -> bool:
            opened = str(row["opened_on"] if "opened_on" in row.keys() else today or today)
            return opened == today

        def stale_short_lived(row: Any, text: str) -> bool:
            if not is_short_lived_daily_activity(text):
                return False
            keys = row.keys()
            stamp = str((row["updated_at"] if "updated_at" in keys else "")
                        or (row["created_at"] if "created_at" in keys else "") or "").strip()
            if not stamp:
                return False
            try:
                updated_dt = shanghai_datetime(datetime.fromisoformat(stamp.replace("Z", "+00:00")))
            except ValueError:
                return False
            return (now_dt - updated_dt).total_seconds() > SHORT_LIVED_DAILY_TTL_SECONDS

        lines: List[str] = []
        for row in rows:
            if str(row["kind"]) != KIND_CONSTRAINT or not opened_today(row):
                continue
            text = str(row["text"] or "").strip()
            if not text or _view_noise(text) or stale_short_lived(row, text):
                continue
            lines.append(f"· 眼下：{text}")
        fact_rows = [
            row for row in rows
            if str(row["kind"]) == KIND_FACT and _row_source(row) != SOURCE_INFERENCE
            and opened_today(row)
        ]
        fact_rows.sort(key=_fact_rank)
        for row in fact_rows:
            text = str(row["text"] or "").strip()
            if not text or _view_noise(text) or stale_short_lived(row, text):
                continue
            lines.append(f"· {text}")
        for row in rows:
            if str(row["kind"]) != KIND_FACT or _row_source(row) != SOURCE_INFERENCE:
                continue
            if not opened_today(row):
                continue
            text = str(row["text"] or "").strip()
            if not text or stale_short_lived(row, text):
                continue
            basis = str(row["source_quote"] or "").strip()[:MAX_BASIS_CHARS]
            if basis:
                lines.append(f"· {text}（未确认；依据「{basis}」）")
            else:
                lines.append(f"· {text}（未确认）")
        visible: list[str] = []
        remaining = MAX_BLOCK_TEXT_CHARS
        for line in lines:
            size = len(line) + bool(visible)
            if size <= remaining:
                visible.append(line)
                remaining -= size
        return "\n".join(visible)

    def open_daily_entry(
        self, *, owner_key: str, profile_key: str, kind: str, slot: str, text: str,
        opened_on: str, now: str, expires_on: Optional[str] = None,
        source_quote: str = "", source_turn: str = "", source_kind: str = "statement",
        author_kind: str = "unknown", topics: tuple[str, ...] = (), source_ref: str = "",
    ) -> Optional[int]:
        """插入一条新的 active 行；作用域缺失返回 None；同槽已 active 会抛 IntegrityError。"""
        assert self._sqlite.is_open
        if not (owner_key and profile_key):
            return None
        with self._sqlite.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO daily_context "
                "(owner_key, profile_key, kind, slot, text, opened_on, expires_on, "
                " source_quote, source_turn, source_kind, author_kind, topics, source_ref, "
                " status, version, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'active',1,?,?)",
                (owner_key, profile_key, kind, slot, text, opened_on, expires_on,
                 source_quote, source_turn, source_kind, author_kind, json.dumps(topics, ensure_ascii=False),
                 source_ref, now, now),
            )
            return int(cursor.lastrowid) if cursor.lastrowid is not None else None

    def find_active_daily_entry(
        self, *, owner_key: str, profile_key: str, kind: str, slot: str,
    ) -> Optional[sqlite3.Row]:
        assert self._sqlite.is_open
        if not (owner_key and profile_key):
            return None
        return self._sqlite.fetchone(
            "SELECT * FROM daily_context WHERE owner_key=? AND profile_key=? "
            "AND kind=? AND slot=? AND status='active'",
            (owner_key, profile_key, kind, slot),
        )

    def list_active_daily_entries(
        self, *, owner_key: str, profile_key: str, today: str,
    ) -> List[sqlite3.Row]:
        """本作用域的有效行；DAILY_FACT 只留当天（即使惰性清理还没跑到）。"""
        assert self._sqlite.is_open
        if not (owner_key and profile_key):
            return []
        return self._sqlite.fetchall(
            "SELECT * FROM daily_context WHERE owner_key=? AND profile_key=? AND status='active' "
            "AND (kind<>'DAILY_FACT' OR opened_on=?) AND kind NOT IN ('PRIVATE_NOTE','PRIVATE_SHARE') "
            "ORDER BY CASE kind WHEN 'ACTIVE_CONSTRAINT' THEN 0 "
            "WHEN 'OPEN_THREAD' THEN 1 ELSE 2 END, entry_id",
            (owner_key, profile_key, today),
        )

    def list_private_entries(
        self, *, owner_key: str, profile_key: str, today: str,
    ) -> list[sqlite3.Row]:
        return self._sqlite.fetchall(
            "SELECT * FROM daily_context WHERE owner_key=? AND profile_key=? AND status='active' "
            "AND kind IN ('PRIVATE_NOTE','PRIVATE_SHARE') AND expires_on>=? ORDER BY entry_id DESC",
            (owner_key, profile_key, today),
        )

    def read_active_thread_version(
        self, *, owner_key: str, profile_key: str, entry_id: int, version: int,
    ) -> sqlite3.Row | None:
        return self._sqlite.fetchone(
            "SELECT * FROM daily_context WHERE entry_id=? AND owner_key=? AND profile_key=? "
            "AND kind=? AND version=? AND status='active'",
            (entry_id, owner_key, profile_key, KIND_THREAD, version),
        )

    def list_daily_entries_for_day(
        self, *, owner_key: str, profile_key: str, day: str, kind: Optional[str] = None,
        include_statuses: Tuple[str, ...] = ("active",), source_kind: Optional[str] = None,
    ) -> List[sqlite3.Row]:
        """按 `opened_on` 取某一天的行（昨天概况用）。

        **不删不改**：`include_statuses` 只决定读哪些状态（跨日之后 DAILY_FACT 已是
        `expired`，记录仍在，所以昨天概况要连 `expired` 一起读）。
        """
        assert self._sqlite.is_open
        if not (owner_key and profile_key and day):
            return []
        clauses = ["owner_key=?", "profile_key=?", "opened_on=?",
                   "kind NOT IN ('PRIVATE_NOTE','PRIVATE_SHARE')"]
        params: List[Any] = [owner_key, profile_key, day]
        if kind:
            clauses.append("kind=?")
            params.append(kind)
        statuses = tuple(str(value) for value in (include_statuses or ()) if value)
        if statuses:
            clauses.append("status IN (%s)" % ",".join("?" * len(statuses)))
            params.extend(statuses)
        if source_kind:
            clauses.append("source_kind=?")
            params.append(source_kind)
        return self._sqlite.fetchall(
            "SELECT * FROM daily_context WHERE " + " AND ".join(clauses)
            + " ORDER BY entry_id",
            params,
        )

    def list_daily_entries_for_recall(
        self, *, owner_key: str, profile_key: str, since: str,
    ) -> List[sqlite3.Row]:
        """Read-only daily rows for association; scoped owner+profile required.

        Includes active/closed/expired rows (not the superseded old versions) so a
        closed exam or an old work state can still be understood as history. It
        never writes and never treats a daily row as a real-world ongoing state.
        `OPEN_THREAD` is her own first-person curiosity, not a fact about him, so it
        never enters association recall (read it via `active_curiosity_threads`).
        """
        assert self._sqlite.is_open
        if not (owner_key and profile_key and since):
            return []
        since_date = str(since)[:10]
        return self._sqlite.fetchall(
            "SELECT * FROM daily_context WHERE owner_key=? AND profile_key=? "
            "AND status<>'superseded' AND kind NOT IN ('OPEN_THREAD','PRIVATE_NOTE','PRIVATE_SHARE') "
            "AND (created_at>=? OR opened_on>=?) "
            "ORDER BY COALESCE(updated_at, created_at, opened_on) DESC, entry_id DESC",
            (owner_key, profile_key, str(since), since_date),
        )

    def daily_active_stats(
        self, *, owner_key: str, profile_key: str, exclude_entry_id: Optional[int] = None,
    ) -> dict:
        """准入用的有效条数/文本预算（可按 entry_id 排除一条，供原位更新重算）。"""
        assert self._sqlite.is_open
        if not (owner_key and profile_key):
            return {"counts": {}, "chars": 0}
        clauses = ["owner_key=?", "profile_key=?", "status='active'",
                   "kind NOT IN ('PRIVATE_NOTE','PRIVATE_SHARE')"]
        params: List[Any] = [owner_key, profile_key]
        if exclude_entry_id is not None:
            clauses.append("entry_id<>?")
            params.append(int(exclude_entry_id))
        rows = self._sqlite.fetchall(
            "SELECT kind, text FROM daily_context WHERE " + " AND ".join(clauses), params
        )
        counts: Dict[str, int] = {}
        chars = 0
        for row in rows:
            counts[str(row["kind"])] = counts.get(str(row["kind"]), 0) + 1
            chars += len(str(row["text"] or ""))
        return {"counts": counts, "chars": chars}

    def cas_supersede_daily_entry(
        self, *, owner_key: str, profile_key: str, entry_id: int, version: int, status: str, now: str,
    ) -> int:
        """版本条件关闭（superseded/closed/expired）：rowcount==0 ⇒ 目标已变，调用方重读再决。"""
        assert self._sqlite.is_open
        if not (owner_key and profile_key):
            return 0
        with self._sqlite.transaction() as conn:
            cursor = conn.execute(
                "UPDATE daily_context SET status=?, version=version+1, updated_at=? "
                "WHERE entry_id=? AND owner_key=? AND profile_key=? AND version=? AND status='active'",
                (status, now, int(entry_id), owner_key, profile_key, int(version)),
            )
            return max(0, int(cursor.rowcount))

    def cas_update_daily_entry(
        self, *, owner_key: str, profile_key: str, entry_id: int, version: int, text: str,
        opened_on: str, expires_on: Optional[str], source_quote: str, source_turn: str, now: str,
        source_kind: str = "statement", topics: tuple[str, ...] = (),
    ) -> int:
        """同槽原位更新：先把**旧版本**留在本表的 superseded 行，再 CAS 更新当前行。

        旧行的 text/引文/来源轮次/创建时间原样复制，因此更新不会丢原始证据；
        快照与 CAS 更新在同一事务：版本冲突（rowcount==0）整体回滚，不留伪历史。
        返回 1＝更新成功，0＝版本已变/行不 active（调用方按冲突处理）。
        """
        assert self._sqlite.is_open
        if not (owner_key and profile_key):
            return 0
        with self._sqlite.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM daily_context WHERE entry_id=? AND owner_key=? "
                "AND profile_key=? AND version=? AND status='active'",
                (int(entry_id), owner_key, profile_key, int(version)),
            ).fetchone()
            if row is None:
                return 0
            conn.execute(
                "INSERT INTO daily_context "
                "(owner_key, profile_key, kind, slot, text, opened_on, expires_on, "
                " source_quote, source_turn, source_kind, author_kind, topics, source_ref, "
                " status, version, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'superseded',?,?,?)",
                (row["owner_key"], row["profile_key"], row["kind"], row["slot"],
                 row["text"], row["opened_on"], row["expires_on"], row["source_quote"],
                 row["source_turn"], row["source_kind"], row["author_kind"], row["topics"], row["source_ref"],
                 int(row["version"]), row["created_at"], row["updated_at"]),
            )
            cursor = conn.execute(
                "UPDATE daily_context SET text=?, opened_on=?, expires_on=?, source_quote=?, "
                "source_turn=?, source_kind=?, author_kind=?, topics=?, version=version+1, updated_at=? "
                "WHERE entry_id=? AND owner_key=? AND profile_key=? AND version=? "
                "AND status='active'",
                (text, opened_on, expires_on, source_quote, source_turn, source_kind,
                 row["author_kind"], json.dumps(topics, ensure_ascii=False), now,
                 int(entry_id), owner_key, profile_key, int(version)),
            )
            if max(0, int(cursor.rowcount)) != 1:
                raise DailyWriteRejected("daily_context cas_update conflict")
            return 1

    def expire_stale_daily_facts(self, *, owner_key: str, profile_key: str, today: str, now: str) -> int:
        """本表内的惰性清理：① 跨日的 DAILY_FACT ② 用户明确给过且已过期的行。

        只看这一张表；不动 events、不删行（改 status='expired'）。
        """
        assert self._sqlite.is_open
        if not (owner_key and profile_key):
            return 0
        with self._sqlite.transaction() as conn:
            cursor = conn.execute(
                "UPDATE daily_context SET status='expired', version=version+1, updated_at=? "
                "WHERE owner_key=? AND profile_key=? AND status='active' "
                "AND ( (kind='DAILY_FACT' AND opened_on<>?) "
                "      OR (expires_on IS NOT NULL AND expires_on<>'' AND expires_on<?) )",
                (now, owner_key, profile_key, today, today),
            )
            return max(0, int(cursor.rowcount))
