from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple

from ..infra.host_bridge import is_delegated_child_turn, is_test_isolated_turn
from ..infra.atomic_io import _append_fsynced_jsonl, atomic_json_write, file_lock
from .resident_store import (
    ENTRY_DELIMITER, ResidentStore, entry_hash, has_retention_mark, locate_entry,
)
from ..infra.textutil import _embed, _fingerprint, _pack_vector, _tokens, _unpack_vector

from .source_context import (
    current_chat_scope, in_public_interaction, self_attribution, source_json, user_fact_attribution,
)

from ..storage.event_store import SUMMARY_SOURCE_GIST_FADED, insert_event_columns

from ..infra.status_store import StatusScope

if TYPE_CHECKING:
    from ..infra.status_store import StatusStore
    from ..storage.sqlite_facade import SqliteFacade

logger = logging.getLogger(__name__)
_RESIDENT_TOUCH_LOCK = threading.RLock()

TOUCH_FILE = "resident_touch.json"
TOUCH_MIN_OVERLAP = 3
TOUCH_SHINGLE_RATIO = 0.25
COLD_DAYS = 45
DEMOTED_TIER = "long"
DEMOTED_IMPORTANCE = 0.75
DEMOTED_RECALL_COUNT = 3
DEMOTED_HALF_LIFE_DAYS = 60.0
DEMOTED_PROMOTED_REASON = "resident_demote"
DEMOTE_SOURCE_KIND = "resident_demote"


def _entry_sha(entry: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", entry).strip().encode("utf-8")).hexdigest()[:16]


def _entry_key(target: str, entry: str) -> str:
    return f"{target}:{_entry_sha(entry)}"


def _days_since(stamp: Any, now: datetime) -> Optional[float]:
    try:
        value = datetime.fromisoformat(str(stamp or ""))
    except (TypeError, ValueError):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=now.tzinfo)
    return max(0.0, (now - value).total_seconds() / 86400)


def _blocked(reason: str = "resident_write_blocked") -> dict:
    return {"ok": False, "demoted": False, "reason": reason}


@dataclass(frozen=True)
class ColdResidentCandidate:
    target: str
    entry_sha: str
    entry_sha256: str
    entry: str
    days_unmatched: int
    chars: int

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "entry_sha": self.entry_sha,
            "days_unmatched": self.days_unmatched,
            "chars": self.chars,
        }


@dataclass(frozen=True)
class ColdResidentReport:
    capacity: dict[str, int | float]
    candidates: tuple[ColdResidentCandidate, ...]
    error: str = ""


@dataclass(frozen=True)
class DemoteResidentResult:
    ok: bool
    demoted: bool
    target: str
    reason: str
    event_id: int | None = None
    removed: bool = False
    staged: bool = False
    chars: int = 0
    kind: str = ""
    message: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "demoted": self.demoted,
            "staged": self.staged,
            "target": self.target,
            "reason": self.reason,
        }
        if self.event_id is not None:
            payload["event_id"] = self.event_id
        if self.removed:
            payload["removed"] = True
        if self.chars:
            payload["chars"] = self.chars
        if self.kind:
            payload["kind"] = self.kind
        if self.message:
            payload["message"] = self.message
        if self.error:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class ResidentCapacityOutcome:
    result: str
    retry: bool = False


class _UserDemoteReview(Protocol):
    def __call__(
        self, candidates: list[tuple[int, str]], /, *, resident_user: str, now: datetime,
    ) -> dict[int, dict] | None: ...


class ResidentScope(StatusScope, Protocol):
    @property
    def owner_key(self) -> str: ...

    @property
    def daily_owner_key(self) -> str: ...

    @property
    def agent_context(self) -> str: ...

    def home_path(self) -> Path: ...
    def shadow_enabled(self) -> bool: ...
    def is_configured_private_owner(self) -> bool: ...


@dataclass(frozen=True)
class ResidentDependencies:
    sqlite: SqliteFacade
    scope: ResidentScope
    is_system_turn: Callable[[str], bool]
    review_user_demotion: _UserDemoteReview
    memory_capacity_snapshot: Callable[[], dict[str, int | float]]
    status: StatusStore
    topic: Callable[[str], str]
    keywords: Callable[[str], str]
    upsert_vector: Callable[[int, str, str, float, str, list[float]], None]


class ResidentTouchError(ValueError):
    pass


class ResidentMemory:
        def __init__(self, dependencies: ResidentDependencies) -> None:
            self._deps = dependencies
            self._sqlite = dependencies.sqlite

        def store(self) -> ResidentStore:
            return ResidentStore(self._deps.scope.home_path() / "memories")

        def can_review_private_user(self, *, require_message: bool = True) -> bool:
            scope = current_chat_scope()
            return bool(not self._deps.scope.shadow_enabled() and self._deps.scope.is_configured_private_owner()
                        and scope.session_id == self._deps.scope.session_id and (scope.message_id or not require_message)
                        and not is_delegated_child_turn() and not self._resident_writes_blocked())

        def _review_capacity_demotion(
            self, candidates: list[tuple[int, str]], entries: list[str], now: datetime,
        ) -> dict[int, dict] | None:
            try:
                decisions = self._deps.review_user_demotion(
                    candidates, resident_user=ENTRY_DELIMITER.join(entries), now=now)
            except (TimeoutError, OSError) as exc:
                logger.warning("sanae_mem: capacity demote review failed (%s)", type(exc).__name__)
                decisions = None
            if decisions is None:
                self._deps.status.write_maintenance(
                    "resident_demote", ok=False, stage="user_demote_review",
                    error="demote_review_unavailable", now=now)
            return decisions

        def apply_staged_user_capacity(
            self, edits: list[tuple[str, str, str]], baseline: str, now: datetime,
        ) -> ResidentCapacityOutcome:
            if not self._sqlite.is_open:
                raise RuntimeError("provider is not initialized")
            blocked = self._resident_writes_blocked(maintenance=True)
            if blocked:
                return ResidentCapacityOutcome(blocked, retry=True)
            store = self.store()
            try:
                with store.locked():
                    if store.baseline() != baseline:
                        return ResidentCapacityOutcome("joint_baseline_changed", retry=True)
                    entries = store.entries("user")
                    limit = store.char_limit("user")
                plan = store.project_review_batch(entries, edits)
                if plan.reason:
                    return ResidentCapacityOutcome(plan.reason)

                edited = {entry for _, old, text in edits for entry in (old, text)}
                candidates = [
                    (idx, entry) for idx, entry in enumerate(entries)
                    if entry not in edited and not has_retention_mark(entry)
                ]
                remaining = list(plan.entries)
                approved: list[tuple[str, dict]] = []
                for offset in range(0, len(candidates), 10):
                    batch = candidates[offset:offset + 10]
                    decisions = self._review_capacity_demotion(batch, entries, now)
                    if decisions is None:
                        return ResidentCapacityOutcome("demote_review_unavailable", retry=True)
                    for idx, entry in batch:
                        decision = decisions.get(idx)
                        if decision is None or not decision.get("allow_demote"):
                            continue
                        approved.append((entry, decision))
                        remaining.remove(entry)
                        if len(ENTRY_DELIMITER.join(remaining)) <= limit:
                            return self._write_staged_user_after_demotion(store, edits, baseline, approved, now)
                with store.locked():
                    if store.baseline() != baseline:
                        return ResidentCapacityOutcome("joint_baseline_changed", retry=True)
                return ResidentCapacityOutcome("resident_capacity_exceeded")
            except ResidentTouchError as exc:
                self._touch_failure("read", str(exc), now)
                return ResidentCapacityOutcome("resident_touch_unavailable", retry=True)
            except (OSError, UnicodeError) as exc:
                logger.warning("sanae_mem: capacity settlement failed (%s)", type(exc).__name__)
                return ResidentCapacityOutcome("resident_store_unavailable", retry=True)

        def _write_staged_user_after_demotion(
            self, store: ResidentStore, edits: list[tuple[str, str, str]], baseline: str,
            approved: list[tuple[str, dict]], now: datetime,
        ) -> ResidentCapacityOutcome:
            # First make every approved archive recoverable. Remove old entries
            # together with the grounded edits in a single resident-file write.
            with file_lock(self._resident_touch_path().with_suffix(".demote.lock")):
                archived: list[tuple[str, int]] = []
                for entry, decision in approved:
                    outcome = self._demote_locked(
                        "user", entry, now, _preverified_decision=decision,
                        expected_entry_hash=entry_hash(entry), prepare_against_baseline=baseline,
                    )
                    if not outcome.ok or outcome.event_id is None:
                        return ResidentCapacityOutcome(outcome.reason, retry=True)
                    archived.append((entry, outcome.event_id))
                with store.locked(), self._sqlite.transaction() as conn:
                    if not all(self._demoted_event_exists(conn, "user", entry, event_id)
                               for entry, event_id in archived):
                        return ResidentCapacityOutcome("archived_destination_unavailable", retry=True)
                    removals = [("remove", entry, "") for entry, _ in archived]
                    result = store.apply_review_batch_locked("user", [*edits, *removals], expected_baseline=baseline)
                if not result.get("success"):
                    return ResidentCapacityOutcome(str(result["reason"]), retry=True)
                try:
                    self._reconcile_resident_entries(store, now)
                except (ResidentTouchError, OSError, UnicodeError) as exc:
                    self._touch_failure("cleanup", type(exc).__name__, now)
                self._deps.status.write_maintenance("resident_demote", ok=True, stage="complete", now=now)
                return ResidentCapacityOutcome("written_after_capacity_demotion")

        def _resident_touch_path(self) -> Path:
            return self._deps.scope.data_dir / TOUCH_FILE

        def _read_resident_touch(self) -> dict:
            path = self._resident_touch_path()
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError as exc:
                try:
                    path.lstat()
                except FileNotFoundError:
                    return {"entries": {}, "demoted": {}}
                except OSError as stat_error:
                    raise ResidentTouchError(type(stat_error).__name__) from stat_error
                raise ResidentTouchError(type(exc).__name__) from exc
            except (OSError, ValueError, RecursionError) as exc:
                raise ResidentTouchError(type(exc).__name__) from exc
            if not isinstance(value, dict):
                raise ResidentTouchError("invalid_root")
            # Older touch files predate demotion receipts.
            entries = value.get("entries")
            receipts = value.setdefault("demoted", {})
            if not isinstance(entries, dict) or not isinstance(receipts, dict):
                raise ResidentTouchError("invalid_sections")
            now = datetime.now().astimezone()
            for record in entries.values():
                if (not isinstance(record, dict)
                        or type(record.get("match_count")) is not int or record["match_count"] < 0
                        or any(_days_since(record.get(name), now) is None
                               for name in ("first_seen_at", "last_matched_at"))):
                    raise ResidentTouchError("invalid_entry")
            for receipt in receipts.values():
                if not isinstance(receipt, dict):
                    raise ResidentTouchError("invalid_receipt")
                if ("attempt_id" not in receipt and "entry_sha256" not in receipt
                        and "review_approved" not in receipt and type(receipt.get("event_id")) is int
                        and receipt.get("target") in ("memory", "user")
                        and isinstance(receipt.get("entry_sha"), str) and type(receipt.get("removed")) is bool):
                    # Pre-approval receipts preserve no decision. A retry must review USER again.
                    continue
                if (not isinstance(receipt.get("attempt_id"), str) or not receipt["attempt_id"]
                        or not isinstance(receipt.get("entry_sha256"), str)
                        or len(receipt["entry_sha256"]) != 64
                        or type(receipt.get("review_approved")) is not bool
                        or any(type(receipt[key]) is not int or receipt[key] < 0
                               for key in ("archive_offset", "prev_event_id", "event_id") if key in receipt)):
                    raise ResidentTouchError("invalid_receipt")
            return value

        def _touch_failure(self, stage: str, error: str, now: datetime) -> None:
            logger.warning("sanae_mem: resident touch %s failed (%s)", stage, error)
            self._deps.status.write_maintenance(
                "resident_touch", ok=False, stage=stage, error=error, now=now,
            )

        def _write_resident_touch_locked(self, state: dict) -> None:
            path = self._resident_touch_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(path, state)

        def _resident_writes_blocked(self, session_id: str = "", *, maintenance: bool = False) -> str:
            nightly = maintenance and self._deps.scope.agent_context == "cron" and bool(self._deps.scope.daily_owner_key)
            if self._deps.scope.agent_context != "primary" and not nightly:
                return "non_primary_context"
            if in_public_interaction():
                return "public_interaction"
            bound = self._deps.scope.session_id
            session = str(session_id or bound)
            if is_test_isolated_turn(session) or is_test_isolated_turn(bound):
                return "test_session_isolated"
            if not nightly and (self._deps.is_system_turn(session) or self._deps.is_system_turn(bound)):
                return "system_turn"
            if not nightly and self._deps.scope.daily_owner_key and self._deps.scope.daily_owner_key != self._deps.scope.owner_key:
                return "different_owner"
            return ""

        @staticmethod
        def _resident_match(turn_tokens: set[str], compact_turn: str, entry: str) -> Tuple[bool, int]:
            overlap = len(turn_tokens & set(_tokens(entry)))
            if overlap >= TOUCH_MIN_OVERLAP:
                return True, overlap
            compact_entry = re.sub(r"\s+", "", str(entry or ""))
            if len(compact_entry) < 3:
                return False, overlap
            shingles = {compact_entry[i:i + 3] for i in range(len(compact_entry) - 2)}
            hit = sum(1 for shingle in shingles if shingle in compact_turn)
            return hit / len(shingles) >= TOUCH_SHINGLE_RATIO, overlap

        def update_touch(
            self, user_content: str, assistant_content: str, *,
            session_id: str = "", now: Optional[datetime] = None,
        ) -> int:
            now = now or datetime.now().astimezone()
            try:
                if self._resident_writes_blocked(session_id):
                    return 0
                store = self.store()
                text = f"{user_content or ''} {assistant_content or ''}"
                turn_tokens = set(_tokens(text))
                compact_turn = re.sub(r"\s+", "", text)
                _, matched = self._reconcile_resident_entries(store, now, turn_tokens, compact_turn)
                return matched
            except ResidentTouchError as exc:
                self._touch_failure("read", str(exc), now)
            except (OSError, UnicodeError) as exc:
                self._touch_failure("update", type(exc).__name__, now)
            return 0

        def _reconcile_resident_entries(
            self, store: ResidentStore, now: datetime, tokens: set[str] | None = None, turn: str = "",
        ) -> tuple[dict, int]:
            stamp = now.isoformat()
            matched = set()
            current = {}
            with _RESIDENT_TOUCH_LOCK, file_lock(self._resident_touch_path().with_suffix(".lock")):
                for target in ("memory", "user"):
                    for entry in store.entries(target):
                        key = _entry_key(target, entry)
                        current[key] = (target, entry[:40])
                        if tokens and self._resident_match(tokens, turn, entry)[0]:
                            matched.add(key)

                state = self._read_resident_touch()
                old = state["entries"]
                pending = state["demoted"]
                stale = pending.keys() - current.keys()
                for key in stale:
                    del pending[key]
                if not matched and not stale and current.keys() == old.keys():
                    return state, 0
                fresh = {}
                for key, (target, head) in current.items():
                    record = old.get(key) or dict(target=target, head=head, first_seen_at=stamp,
                                                  last_matched_at=stamp, match_count=0)
                    if key in matched:
                        record["last_matched_at"] = stamp
                        record["match_count"] = int(record.get("match_count", 0)) + 1
                    fresh[key] = record
                state["entries"] = fresh
                self._write_resident_touch_locked(state)
                return state, len(matched)

        @staticmethod
        def _cold_unmatched_days(record: Mapping[str, Any], now: datetime) -> Optional[float]:
            unmatched = _days_since(record.get("last_matched_at"), now)
            seen = _days_since(record.get("first_seen_at"), now)
            if unmatched is None or seen is None:
                return None
            if unmatched < COLD_DAYS or seen < COLD_DAYS:
                return None
            return unmatched

        def cold_candidates(self, now: datetime) -> ColdResidentReport:
            capacity = self._deps.memory_capacity_snapshot()
            candidates: list[ColdResidentCandidate] = []
            store = self.store()
            try:
                if self._resident_writes_blocked(maintenance=True):
                    state = self._read_resident_touch()
                else:
                    state, _ = self._reconcile_resident_entries(store, now)
            except ResidentTouchError as exc:
                self._touch_failure("read", str(exc), now)
                return ColdResidentReport(capacity, (), error="resident_touch_unavailable")
            except (OSError, UnicodeError) as exc:
                self._touch_failure("scan", type(exc).__name__, now)
                return ColdResidentReport(capacity, (), error="resident_touch_unavailable")
            for target in ("memory", "user"):
                for entry in store.entries(target):
                    if has_retention_mark(entry):
                        continue
                    digest = _entry_sha(entry)
                    record = state["entries"].get(f"{target}:{digest}") or {}
                    unmatched = self._cold_unmatched_days(record, now)
                    if unmatched is None:
                        continue
                    candidates.append(
                        ColdResidentCandidate(
                            target=target,
                            entry_sha=digest,
                            entry_sha256=entry_hash(entry),
                            entry=entry,
                            days_unmatched=int(unmatched),
                            chars=len(entry),
                        )
                    )
            candidates.sort(key=lambda item: (-item.days_unmatched, item.target))
            return ColdResidentReport(capacity=capacity, candidates=tuple(candidates))

        def cold_report(self, now: datetime) -> dict:
            report = self.cold_candidates(now)
            return {
                "capacity": report.capacity,
                **({"error": report.error} if report.error else {}),
                "cold_resident_entries": [
                    {
                        "target": item.target,
                        "entry_sha": item.entry_sha,
                        "entry_sha256": item.entry_sha256,
                        "entry": item.entry,
                        "days_unmatched": item.days_unmatched,
                        "chars": item.chars,
                    }
                    for item in report.candidates
                ],
            }

        def _archive_demoted_entry(
            self, path: Path, target: str, entry: str, sha: str, now: datetime,
            *, attempt_id: str, entry_sha256: str, offset: int | None,
        ) -> None:
            needs_newline = False
            try:
                archive = path.open("r+b")
            except FileNotFoundError:
                archive = None
            if archive is not None:
                with archive:
                    if archive.seek(0, os.SEEK_END):
                        archive.seek(-1, os.SEEK_END)
                        needs_newline = archive.read(1) != b"\n"
                    archive.seek(offset or 0)
                    for line in archive:
                        try:
                            previous = json.loads(line)
                        except (ValueError, RecursionError):
                            continue
                        if (isinstance(previous, dict) and previous.get("attempt_id") == attempt_id
                                and previous.get("entry") == entry):
                            os.fsync(archive.fileno())
                            return
            line = json.dumps({
                "archived_at": now.isoformat(),
                "target": target,
                "entry_sha": sha,
                "entry_sha256": entry_sha256,
                "attempt_id": attempt_id,
                "reason": DEMOTE_SOURCE_KIND,
                "entry": entry,
            }, ensure_ascii=False)
            _append_fsynced_jsonl(path, ("", line) if needs_newline else (line,))

        def _insert_demoted_event(self, target: str, entry: str, attempt_id: str,
                                  last_active: str, now: datetime) -> Optional[int]:
            assert self._sqlite.is_open
            body = re.sub(r"\s+", " ", entry).strip()
            if not body:
                return None
            attribution = user_fact_attribution if target == "user" else self_attribution
            owner = self._deps.scope.owner_key or self._deps.scope.daily_owner_key
            subject, fact, involved, scope = attribution(owner)
            topic = self._deps.topic(body)
            ts = now.strftime("%Y-%m-%d %H:%M")
            stamp = now.isoformat()
            summary = body[:150]
            vector = _embed(body, data_dir=self._deps.scope.data_dir)
            values: Dict[str, Any] = {
                "ts": ts, "raw": entry if target == "user" else f"[{ts}] {entry}",
                "summary": summary,
                "summary_source": SUMMARY_SOURCE_GIST_FADED,
                "keywords": self._deps.keywords(body), "importance": DEMOTED_IMPORTANCE,
                "confidence": 0.6, "topic": topic, "ttl_expire": None,
                "created_at": stamp, "updated_at": stamp, "vec": _pack_vector(vector),
                "session_id": self._deps.scope.session_id, "tier": DEMOTED_TIER,
                "promoted_at": stamp, "promoted_reason": DEMOTED_PROMOTED_REASON,
                "asked": 1, "asked_at": stamp, "owner_key": owner,
                "experience_subject": subject, "fact_subject": fact,
                "involved_owner_keys": involved, "read_scope": scope,
                "source_context": source_json({"kind": DEMOTE_SOURCE_KIND, "ref": attempt_id, "visibility": "private"}),
            }
            values.update(last_active_at=last_active or stamp, recall_count=DEMOTED_RECALL_COUNT,
                          half_life_days=DEMOTED_HALF_LIFE_DAYS, original_fingerprint=_fingerprint(body))
            with self._sqlite.transaction() as conn:
                if conn.execute(
                        "SELECT 1 FROM forgotten WHERE fingerprint=?", (_fingerprint(body),)).fetchone():
                    return None
                event_id = insert_event_columns(conn, values)
            self._deps.upsert_vector(event_id, summary, topic, DEMOTED_IMPORTANCE, ts, vector)
            return event_id

        @staticmethod
        def _locate_with_hash(
            entries: List[str], locator: str, expected_entry_hash: str,
        ) -> tuple[int | None, bool]:
            if expected_entry_hash:
                matches = [
                    idx for idx, text in enumerate(entries)
                    if entry_hash(text) == expected_entry_hash
                ]
                return ((matches[0], False) if len(matches) == 1 else (None, len(matches) > 1))
            return locate_entry(entries, str(locator or ""))

        def _demotion_receipt(self, record: Mapping[str, Any], expected_hash: str) -> str:
            if not record.get("removed") and record.get("entry_sha256") == expected_hash:
                if record.get("review_approved") is True:
                    return str(record.get("attempt_id") or "")
            return ""

        def _archived_event(
            self, target: str, entry: str, attempt_id: str, receipt: Mapping[str, Any],
        ) -> int | None:
            owner = self._deps.scope.owner_key or self._deps.scope.daily_owner_key
            fact_subject = "owner:" + owner if target == "user" else "sanae"
            source = source_json({"kind": DEMOTE_SOURCE_KIND, "ref": attempt_id, "visibility": "private"})
            raw_match = "raw=?" if target == "user" else "raw='[' || ts || '] ' || ?"
            # Legacy staged receipts may lack matching provenance, so use their saved event id
            # or the old post-baseline exact-entry lookup.
            row = self._sqlite.fetchone(
                "SELECT id, summary, topic, importance, ts, vec FROM events "
                f"WHERE owner_key=? AND fact_subject=? AND ({raw_match}) "
                "AND (source_context=? OR (? AND id>? AND (id=? OR promoted_reason=?) "
                "AND blacklist=0 AND tier IN ('long', 'dormant', 'important') "
                "AND (promoted_reason=? OR tier='important'))) "
                "ORDER BY (source_context=?) DESC, id DESC LIMIT 1",
                (owner, fact_subject, entry, source, "stage" in receipt, receipt.get("prev_event_id", 0),
                 receipt.get("event_id"), DEMOTED_PROMOTED_REASON, DEMOTED_PROMOTED_REASON, source),
            )
            if row is None:
                return None
            event_id = int(row["id"])
            summary = str(row["summary"] or "")
            raw_vec = row["vec"]
            if raw_vec:
                self._deps.upsert_vector(
                    event_id, summary, str(row["topic"] or ""), float(row["importance"] or DEMOTED_IMPORTANCE),
                    str(row["ts"] or ""), _unpack_vector(raw_vec),
                )
            return event_id

        def demote_resident_outcome(
            self,
            target: str,
            entry_text: str,
            now: Optional[datetime] = None,
            *,
            _preverified_decision: Optional[dict] = None,
            require_cold: bool = False,
            expected_entry_hash: str = "",
        ) -> DemoteResidentResult:
            """把一条常驻条目退居成事件库里的长期印象，再从常驻文件移除。"""
            if not self._sqlite.is_open:
                raise RuntimeError("provider is not initialized")
            target = str(target or "").strip().lower()
            if target not in ("memory", "user"):
                raise ValueError("target must be memory or user")
            current_now = now or datetime.now().astimezone()
            blocked = self._resident_writes_blocked(maintenance=True)
            if blocked:
                return DemoteResidentResult(ok=False, demoted=False, target=target, reason=blocked)
            try:
                with file_lock(self._resident_touch_path().with_suffix(".demote.lock")):
                    return self._demote_locked(
                        target,
                        entry_text,
                        current_now,
                        _preverified_decision=_preverified_decision,
                        require_cold=require_cold,
                        expected_entry_hash=expected_entry_hash,
                    )
            except ResidentTouchError as exc:
                self._touch_failure("read", str(exc), current_now)
                return DemoteResidentResult(
                    ok=False, demoted=False, target=target,
                    reason="resident_touch_unavailable", error=str(exc),
                )
            except (OSError, UnicodeError) as exc:
                error_code = type(exc).__name__
                logger.warning("sanae_mem: resident demote lock failed (%s)", error_code)
                self._deps.status.write_maintenance(
                    "resident_demote", ok=False, stage="lock", error=error_code, now=current_now,
                )
                return DemoteResidentResult(
                    ok=False, demoted=False, target=target,
                    reason="resident_store_unavailable", error=error_code,
                )

        def demote_resident_entry(
            self, target: str, entry_text: str, now: Optional[datetime] = None,
            *, _preverified_decision: Optional[dict] = None,
            require_cold: bool = False,
            expected_entry_hash: str = "",
        ) -> dict:
            return self.demote_resident_outcome(
                target,
                entry_text,
                now=now,
                _preverified_decision=_preverified_decision,
                require_cold=require_cold,
                expected_entry_hash=expected_entry_hash,
            ).to_dict()

        def _demote_locked(
            self, target: str, entry_text: str, now: datetime, *,
            _preverified_decision: Optional[dict] = None,
            require_cold: bool = False,
            expected_entry_hash: str = "",
            prepare_against_baseline: str | None = None,
        ) -> DemoteResidentResult:
            store = self.store()
            entries = list(store.entries(target))
            idx, ambiguous = self._locate_with_hash(entries, entry_text, expected_entry_hash)
            if idx is None:
                reason = (
                    "entry_baseline_changed" if expected_entry_hash
                    else ("entry_ambiguous" if ambiguous else "entry_not_found")
                )
                return DemoteResidentResult(ok=False, demoted=False, target=target, reason=reason)
            entry = entries[idx]
            if has_retention_mark(entry):
                return DemoteResidentResult(ok=False, demoted=False, target=target, reason="retention_protected")

            expected_hash = expected_entry_hash or entry_hash(entry)
            sha = _entry_sha(entry)
            key = f"{target}:{sha}"
            state = self._read_resident_touch()
            record = state["entries"].get(key) or {}
            receipt = dict(state["demoted"].get(key) or {})
            if require_cold and self._cold_unmatched_days(record, now) is None:
                return DemoteResidentResult(ok=False, demoted=False, target=target, reason="entry_recently_touched")

            attempt_id = self._demotion_receipt(receipt, expected_hash)
            review_kind = ""
            if target == "user" and not attempt_id:
                decision = _preverified_decision
                if decision is None:
                    try:
                        decisions = self._deps.review_user_demotion(
                            [(0, entry)], resident_user=ENTRY_DELIMITER.join(entries), now=now)
                    except (TimeoutError, OSError) as exc:
                        logger.warning("sanae_mem: user demote review failed (%s)", type(exc).__name__)
                        decisions = None
                    decision = decisions.get(0) if isinstance(decisions, dict) else None
                if decision is None:
                    self._deps.status.write_maintenance(
                        "resident_demote", ok=False, stage="user_demote_review",
                        error="demote_review_unavailable", now=now)
                    return DemoteResidentResult(
                        ok=False, demoted=False, target="user", reason="demote_review_unavailable",
                    )
                review_kind = str(decision.get("kind") or "")
                self._deps.status.write_maintenance(
                    "resident_demote", ok=True, stage="user_demote_review", now=now)
                if not decision.get("allow_demote"):
                    return DemoteResidentResult(
                        ok=False, demoted=False, target="user",
                        reason="user_entry_not_outdated", kind=review_kind,
                    )

            touch_path = self._resident_touch_path()
            try:
                lock_cm = store.locked()
                with lock_cm, _RESIDENT_TOUCH_LOCK, file_lock(touch_path.with_suffix(".lock")):
                    if prepare_against_baseline is not None and store.baseline() != prepare_against_baseline:
                        return DemoteResidentResult(
                            ok=False, demoted=False, target=target, reason="joint_baseline_changed",
                        )
                    fresh_entries = list(store.entries(target))
                    if entry not in fresh_entries or entry_hash(entry) != expected_hash:
                        return DemoteResidentResult(
                            ok=False, demoted=False, target=target, reason="entry_baseline_changed",
                        )
                    if has_retention_mark(entry):
                        return DemoteResidentResult(
                            ok=False, demoted=False, target=target, reason="retention_protected",
                        )

                    state = self._read_resident_touch()
                    record = state["entries"].get(key) or {}
                    receipt = dict(state["demoted"].get(key) or {})
                    if require_cold and self._cold_unmatched_days(record, now) is None:
                        return DemoteResidentResult(
                            ok=False, demoted=False, target=target, reason="entry_recently_touched",
                        )

                    archive_path = self._deps.scope.home_path() / "memory-archive" / f"{target}-demoted.jsonl"
                    resumed = bool(attempt_id)
                    if not resumed:
                        try:
                            archive_offset = archive_path.stat().st_size
                        except FileNotFoundError:
                            archive_offset = 0
                        except OSError as exc:
                            logger.warning("sanae_mem: resident demote archive unavailable (%s)", type(exc).__name__)
                            self._deps.status.write_maintenance(
                                "resident_demote", ok=False, stage="archive",
                                error="archive_failed", now=now,
                            )
                            return DemoteResidentResult(
                                ok=False, demoted=False, target=target, reason="archive_failed",
                            )
                        attempt_id = uuid.uuid4().hex
                        receipt = {
                            "entry_sha256": expected_hash,
                            "attempt_id": attempt_id,
                            "review_approved": True,
                            "archive_offset": archive_offset,
                        }
                        state["demoted"][key] = receipt
                        try:
                            self._write_resident_touch_locked(state)
                        except OSError as exc:
                            self._touch_failure("receipt", type(exc).__name__, now)
                            self._deps.status.write_maintenance(
                                "resident_demote", ok=False, stage="receipt",
                                error="receipt_write_failed", now=now,
                            )
                            return DemoteResidentResult(
                                ok=False, demoted=False, target=target, reason="receipt_write_failed",
                            )

                    try:
                        self._archive_demoted_entry(
                            archive_path, target, entry, sha, now, attempt_id=attempt_id,
                            entry_sha256=expected_hash, offset=receipt.get("archive_offset"),
                        )
                    except OSError as exc:
                        logger.warning("sanae_mem: resident demote archive failed (%s)", type(exc).__name__)
                        self._deps.status.write_maintenance(
                            "resident_demote", ok=False, stage="archive",
                            error="archive_failed", now=now,
                        )
                        return DemoteResidentResult(
                            ok=False, demoted=False, target=target, reason="archive_failed",
                        )

                    last_active = str(record.get("last_matched_at") or "") or now.isoformat()
                    try:
                        event_id = self._archived_event(target, entry, attempt_id, receipt) if resumed else None
                        if event_id is None:
                            event_id = self._insert_demoted_event(target, entry, attempt_id, last_active, now)
                    except (OSError, ValueError, sqlite3.Error) as exc:
                        logger.warning("sanae_mem: resident demote event write failed (%s)", type(exc).__name__)
                        event_id = None
                    if event_id is None:
                        self._deps.status.write_maintenance(
                            "resident_demote", ok=False, stage="event_write",
                            error="event_write_failed", now=now,
                        )
                        return DemoteResidentResult(
                            ok=False, demoted=False, target=target, reason="event_write_failed",
                        )

                    with self._sqlite.transaction() as conn:
                        if not self._demoted_event_exists(conn, target, entry, event_id):
                            self._deps.status.write_maintenance(
                                "resident_demote", ok=False, stage="verify_event",
                                error="archived_destination_unavailable", now=now,
                            )
                            return DemoteResidentResult(
                                ok=False, demoted=False, target=target, event_id=event_id,
                                reason="archived_destination_unavailable",
                            )
                        if prepare_against_baseline is not None:
                            return DemoteResidentResult(
                                ok=True, demoted=False, target=target, event_id=event_id, reason="archive_verified",
                            )
                        try:
                            removed = store.apply_locked(target, replaces=entry, expected_entry=expected_hash)
                        except (OSError, ValueError) as exc:
                            removed = {"success": False, "reason": type(exc).__name__}
                    if not removed.get("success"):
                        self._deps.status.write_maintenance(
                            "resident_demote", ok=False, stage="remove", error="source_retained", now=now,
                        )
                        label = "USER.md" if target == "user" else "MEMORY.md"
                        remove_err = str(removed.get("reason") or removed.get("error") or "remove_failed")[:80]
                        return DemoteResidentResult(
                            ok=False, demoted=False, target=target, event_id=event_id,
                            reason="source_retained",
                            message=(
                                "事件已写好（id=%d），但 %s 这条没能移除（%s）；"
                                "重跑一次只补删这一步，不会重复写事件。"
                                % (event_id, label, remove_err)
                            ),
                        )

                    state["demoted"].pop(key, None)
                    state["entries"].pop(key, None)
                    try:
                        self._write_resident_touch_locked(state)
                    except OSError as exc:
                        self._touch_failure("cleanup", type(exc).__name__, now)
                        return DemoteResidentResult(
                            ok=False, demoted=True, removed=True, target=target, event_id=event_id,
                            chars=len(entry), reason="receipt_write_failed", error=type(exc).__name__,
                        )
                    self._deps.status.write_maintenance(
                        "resident_demote", ok=True, stage="complete", now=now,
                    )
                    return DemoteResidentResult(
                        ok=True, demoted=True, removed=True, target=target,
                        event_id=event_id, chars=len(entry), reason="demoted",
                        kind=review_kind,
                        message=(
                            "这条过时近况已归档并退居长期事件库，已从 USER.md 移除。"
                            if target == "user" else
                            "这条已退居成事件库里的长期印象，常驻文件里删掉了。"
                        ),
                    )
            except OSError as exc:
                error_code = type(exc).__name__
                logger.warning("sanae_mem: resident demote commit failed (%s)", error_code)
                self._deps.status.write_maintenance(
                    "resident_demote", ok=False, stage="commit_lock", error=error_code, now=now,
                )
                return DemoteResidentResult(
                    ok=False, demoted=False, target=target,
                    reason="resident_store_unavailable", error=error_code,
                )

        def _demoted_event_exists(
            self, conn: sqlite3.Connection, target: str, entry: str, event_id: int,
        ) -> bool:
            owner = self._deps.scope.owner_key or self._deps.scope.daily_owner_key
            raw_match = "raw=?" if target == "user" else "raw='[' || ts || '] ' || ?"
            return conn.execute(
                "SELECT 1 FROM events WHERE id=? AND owner_key=? AND blacklist=0 "
                "AND tier IN ('long', 'dormant', 'important') "
                f"AND (promoted_reason=? OR tier='important') AND ({raw_match})",
                (event_id, owner, DEMOTED_PROMOTED_REASON, entry),
            ).fetchone() is not None
