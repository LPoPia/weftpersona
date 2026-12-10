from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional, Protocol

from ..infra.status_store import StatusScope

from ..infra import host_bridge
from ..infra.atomic_io import _append_fsynced_jsonl, file_lock
from ..infra.clock import SHANGHAI_TZ, shanghai_datetime, sleep_day_iso
from ..infra.contracts import ViveMindError
from ..storage.curve import bounded_half_life, initial_half_life, terminal_ttl
from ..governance.resident import COLD_DAYS as JOURNAL_SINK_DAYS
from ..governance.source_context import in_public_interaction, self_attribution
from ..infra.textutil import (
    _embed, _fingerprint, _pack_vector,
)

logger = logging.getLogger(__name__)

JOURNAL_PREFIX = "【"
JOURNAL_MARK = " · 今日小记】"
JOURNAL_TARGET = "memory"
JOURNAL_CLOSE_HOUR = 23


def journal_entry_for(day: str, body: str) -> str:
    text = re.sub(r"\s+", " ", str(body or "")).strip()
    return f"{JOURNAL_PREFIX}{day}{JOURNAL_MARK}{text}"


def is_journal_entry(entry: str) -> bool:
    value = str(entry or "").strip()
    return value.startswith(JOURNAL_PREFIX) and JOURNAL_MARK in value


def journal_entry_day(entry: str) -> str:
    value = str(entry or "").strip()
    if not is_journal_entry(value):
        return ""
    head = value[len(JOURNAL_PREFIX):value.index(JOURNAL_MARK)]
    return head.strip()


def _journal_body(entry: str) -> str:
    return str(entry or "").split(JOURNAL_MARK, 1)[-1].strip()


def _entry_sha(entry: str) -> str:
    return hashlib.sha256(str(entry or "").encode("utf-8")).hexdigest()


if TYPE_CHECKING:
    from ..governance.resident_store import ResidentStore
    from ..storage.sqlite_facade import SqliteFacade
    from ..infra.status_store import StatusStore


@dataclass(frozen=True)
class NightlyJournalTarget:
    home: Path
    data_dir: Path
    persona_name: str
    agent_context: str


class NightlyJournalScope(StatusScope, Protocol):
    @property
    def daily_owner_key(self) -> str: ...

    @property
    def owner_key(self) -> str: ...

    def shadow_enabled(self) -> bool: ...


class NightlyJournal:
    def __init__(
        self, sqlite: SqliteFacade, target: NightlyJournalTarget, *,
        scope: NightlyJournalScope,
        trusted_owner: Callable[[str], str],
        status: StatusStore,
        curve_base_days: Callable[[str], float],
        keywords: Callable[[str], str],
        upsert_vector: Callable[[int, str, str, float, str, List[float]], None],
    ) -> None:
        self._sqlite = sqlite
        self._target = target
        self._scope = scope
        self._trusted_owner = trusted_owner
        self._status = status
        self._curve_base_days = curve_base_days
        self._keywords = keywords
        self._upsert_vector = upsert_vector

    def _nightly_journal_archive(self, records: List[dict]) -> bool:
        if not records:
            return True
        try:
            path = self._target.home / "memory-archive" / "journal.jsonl"
            _append_fsynced_jsonl(
                path, (json.dumps(record, ensure_ascii=False) for record in records),
            )
        except (OSError, UnicodeError) as exc:
            logger.warning("sanae_mem: nightly journal archive failed (%s)",
                           type(exc).__name__)
            return False
        return True

    def _journal_status(self, *, ok: bool, stage: str, day: str,
                        error: str = "", now: datetime) -> None:
        self._status.write_maintenance(
            "nightly_journal", ok=ok, stage=stage, error=error, now=now,
            data_dir=self._target.data_dir, details={"day": day},
        )

    def _journal_sink_event(self, owner_key: str, entry: str, *, now: datetime,
                            reason: str) -> Optional[int]:
        assert self._sqlite.is_open
        fingerprint = _fingerprint(_journal_body(entry))
        existing = self._sqlite.fetchone(
            """SELECT id FROM events
               WHERE owner_key=? AND promoted_reason=? AND original_fingerprint=?
                 AND blacklist=0 ORDER BY id DESC LIMIT 1""",
            (owner_key, "nightly_journal_sink", fingerprint),
        )
        if existing is not None:
            return int(existing["id"])
        stamp = now.isoformat(timespec="seconds")
        day = journal_entry_day(entry) or sleep_day_iso(now)
        ts = f"{day} 23:00"
        body = _journal_body(entry)
        summary = body
        vector = _embed(body, data_dir=self._target.data_dir)
        importance = 0.7
        half_life = bounded_half_life(
            initial_half_life(self._curve_base_days(body), importance), "short")
        try:
            anchor = datetime.fromisoformat(f"{day}T23:00:00").replace(tzinfo=SHANGHAI_TZ)
        except (TypeError, ValueError):
            anchor = now
        expire = terminal_ttl(anchor, half_life)
        subject, fact, involved, scope = self_attribution(owner_key, fact_subject="sanae")
        values = {
            "ts": ts, "raw": entry, "summary": summary,
            "summary_source": "original", "keywords": self._keywords(body),
            "importance": importance, "confidence": 0.6, "topic": "生活",
            "ttl_expire": expire.isoformat(), "created_at": stamp, "updated_at": stamp,
            "vec": _pack_vector(vector), "session_id": self._scope.session_id,
            "tier": "short", "promoted_at": "",
            "promoted_reason": "nightly_journal_sink",
            "owner_key": owner_key,
            "experience_subject": subject, "fact_subject": fact,
            "involved_owner_keys": involved, "read_scope": scope,
            "last_active_at": stamp, "recall_count": 0,
            "half_life_days": half_life, "curve_ttl": expire.isoformat(),
            "original_fingerprint": fingerprint,
            "candidate_reason": reason,
        }
        columns = list(values)
        cursor = self._sqlite.execute(
            "INSERT INTO events (%s) VALUES (%s)" % (
                ", ".join(columns), ", ".join("?" for _ in columns)),
            [values[name] for name in columns],
        )
        assert cursor.lastrowid is not None
        event_id = int(cursor.lastrowid)
        self._upsert_vector(event_id, body, "生活", importance, ts, vector)
        return event_id

    def _journal_sink(self, store: ResidentStore, entries: List[str], owner_key: str, *,
                      now: datetime, reason: str) -> dict:
        clean = [str(entry) for entry in entries if is_journal_entry(entry)]
        if not clean:
            return {"ok": True, "removed": 0}
        records = [{
            "archived_at": now.isoformat(timespec="seconds"),
            "reason": reason,
            "owner_key": owner_key,
            "entry": entry,
            "entry_sha256": _entry_sha(entry),
        } for entry in clean]
        if not self._nightly_journal_archive(records):
            return {"ok": False, "reason": "archive_failed", "removed": 0}
        event_ids = []
        try:
            for entry in clean:
                event_id = self._journal_sink_event(owner_key, entry, now=now, reason=reason)
                if event_id is None:
                    return {"ok": False, "reason": "event_write_failed",
                            "removed": 0, "event_ids": event_ids}
                event_ids.append(event_id)
        except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
            logger.warning("sanae_mem: nightly journal sink event failed (%s)",
                           type(exc).__name__)
            return {"ok": False, "reason": f"event_write_failed:{type(exc).__name__}",
                    "removed": 0, "event_ids": event_ids}
        removed = 0
        for entry in clean:
            try:
                result = store.remove(JOURNAL_TARGET, entry)
            except (OSError, UnicodeError, ViveMindError) as exc:
                logger.warning("sanae_mem: nightly journal MEMORY remove failed (%s)",
                               type(exc).__name__)
                return {"ok": False, "reason": "memory_remove_failed",
                        "removed": removed, "event_ids": event_ids}
            if not result.get("success"):
                return {"ok": False, "reason": "memory_remove_failed",
                        "removed": removed, "event_ids": event_ids}
            removed += 1
        return {"ok": True, "removed": removed, "event_ids": event_ids}

    def _journal_collapse(self, store: ResidentStore, owner_key: str, *, now: datetime) -> dict:
        entries = list(store.entries(JOURNAL_TARGET))
        by_day: dict[str, list[str]] = {}
        for entry in entries:
            if is_journal_entry(entry):
                day = journal_entry_day(entry)
                if day:
                    by_day.setdefault(day, []).append(entry)
        duplicates: List[str] = []
        for day in sorted(by_day):
            group = by_day[day]
            if len(group) > 1:
                duplicates.extend(group[:-1])
        if not duplicates:
            return {"ok": True, "removed": 0}
        return self._journal_sink(store, duplicates, owner_key, now=now,
                                  reason="journal_collapse")

    def _journal_expire(self, store: ResidentStore, owner_key: str, *, now: datetime) -> dict:
        cutoff = sleep_day_iso(shanghai_datetime(now) - timedelta(days=JOURNAL_SINK_DAYS))
        entries = [entry for entry in store.entries(JOURNAL_TARGET)
                   if is_journal_entry(entry) and journal_entry_day(entry)
                   and journal_entry_day(entry) < cutoff]
        if not entries:
            return {"ok": True, "removed": 0}
        return self._journal_sink(store, entries, owner_key, now=now,
                                  reason="journal_window")

    def maintain_history(self, *, now: datetime | None, owner_key: str | None) -> dict:
        now = shanghai_datetime(now)
        day = sleep_day_iso(now)
        if not self._sqlite.is_open:
            self._journal_status(ok=False, stage="init", day=day,
                                 error="not_initialized", now=now)
            return {"ok": False, "reason": "not_initialized"}
        if self._target.agent_context not in {"primary", "cron"}:
            return {"ok": False, "reason": "unsupported_context"}
        if self._scope.shadow_enabled():
            return {"ok": False, "reason": "shadow"}
        if in_public_interaction():
            return {"ok": False, "reason": "public_interaction"}
        owner = self._trusted_owner(owner_key or self._scope.daily_owner_key or self._scope.owner_key)
        if not owner:
            self._journal_status(ok=False, stage="identity", day=day,
                                 error="untrusted_owner", now=now)
            return {"ok": False, "reason": "untrusted_owner"}
        if now.hour < JOURNAL_CLOSE_HOUR:
            return {"ok": False, "reason": "before_close"}
        try:
            from ..governance.resident_store import ResidentStore
        except ModuleNotFoundError as exc:
            store_module = f"{__package__}".removesuffix(".cognitive") + ".governance.resident_store"
            if exc.name != store_module:
                raise
            self._journal_status(ok=False, stage="memory_store", day=day,
                                 error=f"memory_store_unavailable:{type(exc).__name__}",
                                 now=now)
            return {"ok": False, "reason": f"memory_store_unavailable:{type(exc).__name__}"}
        with file_lock(self._target.data_dir / "nightly_journal.lock"):
            try:
                store = ResidentStore(self._target.home / "memories")
                # ResidentStore.entries("memory") reads ONLY MEMORY.md and never touches USER.md.
                collapsed = self._journal_collapse(store, owner, now=now)
                if not collapsed.get("ok"):
                    self._journal_status(ok=False, stage="collapse", day=day,
                                         error=str(collapsed.get("reason")), now=now)
                    return {"ok": False, "reason": str(collapsed.get("reason")),
                            "day": day}
                expired = self._journal_expire(store, owner, now=now)
                if not expired.get("ok"):
                    self._journal_status(ok=False, stage="expire", day=day,
                                         error=str(expired.get("reason")), now=now)
                    return {"ok": False, "reason": str(expired.get("reason")),
                            "day": day}
                self._journal_status(ok=True, stage="history_maintenance", day=day, now=now)
                return {"ok": True, "day": day, "via": "history_maintenance",
                        "collapsed": collapsed.get("removed", 0),
                        "expired": expired.get("removed", 0)}
            except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
                logger.warning("sanae_mem: nightly journal failed (%s)", type(exc).__name__)
                self._journal_status(ok=False, stage="history_maintenance", day=day,
                                     error=type(exc).__name__, now=now)
                return {"ok": False, "reason": f"{type(exc).__name__}:{exc}",
                        "day": day}
