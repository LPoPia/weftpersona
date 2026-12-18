from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Literal,
    Mapping,
    Optional,
)

from ..infra.atomic_io import (
    _append_fsynced_jsonl,
    atomic_json_write,
    file_lock,
)
from ..infra.chat_scope import is_system_turn
from ..infra.host_bridge import (
    is_test_isolated_turn,
)
from ..infra.textutil import (
    _embed,
    _fingerprint,
    _pack_vector,
    _tokens,
    _unpack_vector,
    event_keywords,
    event_topic,
)
from ..storage.event_store import SUMMARY_SOURCE_GIST_FADED, insert_event_columns
from .resident_files import (
    ENTRY_DELIMITER,
    ResidentStore,
    entry_hash,
    has_retention_mark,
    is_journal_entry,
    joint_baseline,
    locate_entry,
    parse_entries,
)
from .resident_files import INVISIBLE_CHARS as INVISIBLE_CHARS
from .resident_files import RETENTION_MARK as RETENTION_MARK
from .resident_files import RETENTION_MARKS as RETENTION_MARKS
from .resident_files import ResidentReviewPlan as ResidentReviewPlan
from .resident_files import scan_for_threats as scan_for_threats
from .resident_review import request_candidate_review, review_capacity_demotion
from .source_context import (
    current_chat_scope,
    in_public_interaction,
    parse_source,
    self_attribution,
    source_json,
    source_notice,
    user_fact_attribution,
)
from .turn_authority import delegated_turn

if TYPE_CHECKING:
    from ..runtime.provider import Runtime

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
    return hashlib.sha256(
        re.sub(r"\s+", " ", entry).strip().encode("utf-8")
    ).hexdigest()[:16]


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
    chars: int = 0
    kind: str = ""
    message: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "demoted": self.demoted,
            "staged": False,
            "target": self.target,
            "reason": self.reason,
        }
        if self.event_id is not None:
            payload["event_id"] = self.event_id
        payload.update(
            (name, value)
            for name, value in (
                ("removed", self.removed),
                ("chars", self.chars),
                ("kind", self.kind),
                ("message", self.message),
                ("error", self.error),
            )
            if value
        )
        return payload


@dataclass(frozen=True)
class ResidentEditOutcome:
    result: str
    retry: bool = False


class ResidentTouchError(ValueError):
    pass


class ResidentMemory:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    def store(self) -> ResidentStore:
        return ResidentStore(self._runtime.home / "memories")

    def can_review_private_user(self, *, require_message: bool = True) -> bool:
        scope = current_chat_scope()
        return bool(
            not self._runtime.shadow_enabled()
            and self._runtime.is_configured_private_owner()
            and scope.session_id == self._runtime.session_id
            and (scope.message_id or not require_message)
            and not delegated_turn()
            and not self._resident_writes_blocked()
        )

    def apply_staged_edits(
        self,
        target: Literal["user", "memory"],
        edits: list[tuple[str, str, str]],
        baseline: str,
        now: datetime,
    ) -> ResidentEditOutcome:
        if not edits:
            return ResidentEditOutcome("no_change")
        store = self.store()
        with store.locked():
            snapshot = store.entries_by_target()
            if store.baseline_from(snapshot) != baseline:
                return ResidentEditOutcome("joint_baseline_changed", retry=True)
            entries = snapshot[target]
            plan = store.project_review_batch(entries, edits)
            result = plan.reason or store.write_reviewed_locked(
                target, entries, plan.entries
            )
        if result != "resident_capacity_exceeded" or target != "user":
            return ResidentEditOutcome(result)

        if not self._runtime.sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        if blocked := self._resident_writes_blocked(maintenance=True):
            return ResidentEditOutcome(blocked, retry=True)
        try:
            limit = store.char_limit("user")
            edited = {entry for _, old, text in edits for entry in (old, text)}
            candidates = [
                (idx, entry)
                for idx, entry in enumerate(entries)
                if entry not in edited and not has_retention_mark(entry)
            ]
            remaining = list(plan.entries)
            approved: list[str] = []
            for offset in range(0, len(candidates), 10):
                batch = candidates[offset : offset + 10]
                decisions = review_capacity_demotion(self._runtime, batch, entries, now)
                if decisions is None:
                    return ResidentEditOutcome("demote_review_unavailable", retry=True)
                for idx, entry in batch:
                    decision = decisions.get(idx)
                    if decision is None or not decision.get("allow_demote"):
                        continue
                    approved.append(entry)
                    remaining.remove(entry)
                    if len(ENTRY_DELIMITER.join(remaining)) <= limit:
                        result = self._settle_demotion(
                            store,
                            "user",
                            approved,
                            now,
                            approved_by_review=True,
                            capacity=(baseline, tuple(remaining)),
                        )
                        return ResidentEditOutcome(
                            "written_after_capacity_demotion"
                            if result.ok
                            else result.reason,
                            retry=not result.ok,
                        )
            with store.locked():
                if store.baseline() != baseline:
                    return ResidentEditOutcome("joint_baseline_changed", retry=True)
            return ResidentEditOutcome("resident_capacity_exceeded")
        except ResidentTouchError as exc:
            self._touch_failure("read", str(exc), now)
            return ResidentEditOutcome("resident_touch_unavailable", retry=True)
        except (OSError, UnicodeError) as exc:
            logger.warning(
                "sanae_mem: capacity settlement failed (%s)", type(exc).__name__
            )
            return ResidentEditOutcome("resident_store_unavailable", retry=True)

    def _resident_touch_path(self) -> Path:
        return self._runtime.data_dir / TOUCH_FILE

    @contextmanager
    def _locked_touch(self):
        with (
            _RESIDENT_TOUCH_LOCK,
            file_lock(self._resident_touch_path().with_suffix(".lock")),
        ):
            yield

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
            if (
                not isinstance(record, dict)
                or type(record.get("match_count")) is not int
                or record["match_count"] < 0
                or any(
                    _days_since(record.get(name), now) is None
                    for name in ("first_seen_at", "last_matched_at")
                )
            ):
                raise ResidentTouchError("invalid_entry")
        for receipt in receipts.values():
            if not isinstance(receipt, dict):
                raise ResidentTouchError("invalid_receipt")
            if (
                "attempt_id" not in receipt
                and "entry_sha256" not in receipt
                and "review_approved" not in receipt
                and type(receipt.get("event_id")) is int
                and receipt.get("target") in ("memory", "user")
                and isinstance(receipt.get("entry_sha"), str)
                and type(receipt.get("removed")) is bool
            ):
                # Pre-approval receipts preserve no decision. A retry must review USER again.
                continue
            if (
                not isinstance(receipt.get("attempt_id"), str)
                or not receipt["attempt_id"]
                or not isinstance(receipt.get("entry_sha256"), str)
                or len(receipt["entry_sha256"]) != 64
                or type(receipt.get("review_approved")) is not bool
                or any(
                    type(receipt[key]) is not int or receipt[key] < 0
                    for key in ("archive_offset", "prev_event_id", "event_id")
                    if key in receipt
                )
            ):
                raise ResidentTouchError("invalid_receipt")
        return value

    def _touch_failure(self, stage: str, error: str, now: datetime) -> None:
        logger.warning("sanae_mem: resident touch %s failed (%s)", stage, error)
        self._runtime.status_store.write_maintenance(
            "resident_touch",
            ok=False,
            stage=stage,
            error=error,
            now=now,
        )

    def _write_resident_touch_locked(self, state: dict) -> None:
        path = self._resident_touch_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(path, state)

    def _resident_writes_blocked(
        self, session_id: str = "", *, maintenance: bool = False
    ) -> str:
        nightly = (
            maintenance
            and self._runtime.agent_context == "cron"
            and bool(self._runtime.daily_owner_key)
        )
        if self._runtime.agent_context != "primary" and not nightly:
            return "non_primary_context"
        if in_public_interaction():
            return "public_interaction"
        bound = self._runtime.session_id
        session = str(session_id or bound)
        if is_test_isolated_turn(session) or is_test_isolated_turn(bound):
            return "test_session_isolated"
        if not nightly and (is_system_turn(session) or is_system_turn(bound)):
            return "system_turn"
        if (
            not nightly
            and self._runtime.daily_owner_key
            and self._runtime.daily_owner_key != self._runtime.owner_key
        ):
            return "different_owner"
        return ""

    @staticmethod
    def _resident_match(turn_tokens: set[str], turn: str, entry: str) -> bool:
        if len(turn_tokens & set(_tokens(entry))) >= TOUCH_MIN_OVERLAP:
            return True
        compact = re.sub(r"\s+", "", entry)
        shingles = {compact[index : index + 3] for index in range(len(compact) - 2)}
        return bool(shingles) and sum(shingle in turn for shingle in shingles) >= (
            len(shingles) * TOUCH_SHINGLE_RATIO
        )

    def update_touch(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        now: Optional[datetime] = None,
    ) -> int:
        now = now or datetime.now().astimezone()
        try:
            if self._resident_writes_blocked(session_id):
                return 0
            store = self.store()
            text = f"{user_content or ''} {assistant_content or ''}"
            turn_tokens = set(_tokens(text))
            compact_turn = re.sub(r"\s+", "", text)
            with self._locked_touch():
                state = self._read_resident_touch()
                return self._reconcile_resident_ledger(
                    store.entries_by_target(), now, state, turn_tokens, compact_turn
                )
        except ResidentTouchError as exc:
            self._touch_failure("read", str(exc), now)
        except (OSError, UnicodeError) as exc:
            self._touch_failure("update", type(exc).__name__, now)
        return 0

    def _reconcile_resident_ledger(
        self,
        snapshot: Mapping[str, list[str]],
        now: datetime,
        state: dict,
        tokens: set[str] | None = None,
        turn: str = "",
    ) -> int:
        stamp = now.isoformat()
        matched = set()
        current = {}
        for target in ("memory", "user"):
            for entry in snapshot[target]:
                key = _entry_key(target, entry)
                current[key] = (target, entry[:40])
                if tokens and self._resident_match(tokens, turn, entry):
                    matched.add(key)

        old = state["entries"]
        pending = state["demoted"]
        stale = pending.keys() - current.keys()
        for key in stale:
            del pending[key]
        if not matched and not stale and current.keys() == old.keys():
            return 0
        fresh = {}
        for key, (target, head) in current.items():
            record = old.get(key) or dict(
                target=target,
                head=head,
                first_seen_at=stamp,
                last_matched_at=stamp,
                match_count=0,
            )
            if key in matched:
                record["last_matched_at"] = stamp
                record["match_count"] = int(record.get("match_count", 0)) + 1
            fresh[key] = record
        state["entries"] = fresh
        self._write_resident_touch_locked(state)
        return len(matched)

    @staticmethod
    def _cold_unmatched_days(
        record: Mapping[str, Any], now: datetime
    ) -> Optional[float]:
        unmatched = _days_since(record.get("last_matched_at"), now)
        seen = _days_since(record.get("first_seen_at"), now)
        if unmatched is None or seen is None:
            return None
        if unmatched < COLD_DAYS or seen < COLD_DAYS:
            return None
        return unmatched

    def cold_candidates(self, now: datetime) -> ColdResidentReport:
        capacity: dict[str, int | float] = {}
        candidates: list[ColdResidentCandidate] = []
        store = self.store()
        try:
            blocked = self._resident_writes_blocked(maintenance=True)
            with nullcontext() if blocked else self._locked_touch():
                snapshot = store.entries_by_target()
                capacity = store.capacity(snapshot)
                state = self._read_resident_touch()
                if not blocked:
                    self._reconcile_resident_ledger(snapshot, now, state)
        except ResidentTouchError as exc:
            self._touch_failure("read", str(exc), now)
            return ColdResidentReport(capacity, (), error="resident_touch_unavailable")
        except (OSError, UnicodeError) as exc:
            self._touch_failure("scan", type(exc).__name__, now)
            return ColdResidentReport(capacity, (), error="resident_touch_unavailable")
        for target, entries in snapshot.items():
            for entry in entries:
                if has_retention_mark(entry) or is_journal_entry(entry):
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

    def _archive_residents(
        self,
        target: str,
        entries: list[str],
        state: dict,
        now: datetime,
    ) -> tuple[dict[str, int], DemoteResidentResult | None]:
        path = self._runtime.home / "memory-archive" / f"{target}-demoted.jsonl"
        pending = state["demoted"]
        try:
            try:
                archive = path.open("r+b")
            except FileNotFoundError:
                archive = None
            with archive if archive is not None else nullcontext():
                size = archive.seek(0, os.SEEK_END) if archive is not None else 0
                receipts = {}
                prepared = False
                for entry in entries:
                    key = _entry_key(target, entry)
                    digest = entry_hash(entry)
                    receipt = pending.get(key, {})
                    if not self._demotion_receipt(receipt, digest):
                        receipt = pending[key] = {
                            "entry_sha256": digest,
                            "attempt_id": uuid.uuid4().hex,
                            "review_approved": True,
                            "archive_offset": size,
                        }
                        prepared = True
                    receipts[entry] = receipt
                if prepared:
                    try:
                        self._write_resident_touch_locked(state)
                    except OSError as exc:
                        self._touch_failure("receipt", type(exc).__name__, now)
                        return {}, self._demotion_failure(
                            target, now, "receipt", "receipt_write_failed"
                        )
                missing = {
                    entry: {
                        "archived_at": now.isoformat(),
                        "target": target,
                        "entry_sha": _entry_sha(entry),
                        "entry_sha256": receipt["entry_sha256"],
                        "attempt_id": receipt["attempt_id"],
                        "reason": DEMOTE_SOURCE_KIND,
                        "entry": entry,
                    }
                    for entry, receipt in receipts.items()
                }
                if archive is not None:
                    archive.seek(
                        min(r.get("archive_offset", 0) for r in receipts.values())
                    )
                    for line in archive:
                        try:
                            row = json.loads(line)
                        except (ValueError, RecursionError):
                            continue
                        if not isinstance(row, dict) or not isinstance(
                            row.get("entry"), str
                        ):
                            continue
                        entry = row["entry"]
                        if (
                            entry in missing
                            and row.get("attempt_id") == missing[entry]["attempt_id"]
                        ):
                            del missing[entry]
                    if len(missing) < len(receipts):
                        os.fsync(archive.fileno())
                if missing:
                    lines = []
                    if archive is not None and size:
                        archive.seek(-1, os.SEEK_END)
                        if archive.read(1) != b"\n":
                            lines.append("")
                    lines.extend(
                        json.dumps(row, ensure_ascii=False) for row in missing.values()
                    )
                    _append_fsynced_jsonl(path, lines)
        except OSError:
            return {}, self._demotion_failure(target, now, "archive", "archive_failed")

        destinations = {}
        vectors = []
        try:
            # The approved entries make space together. Commit every destination
            # before updating the index or removing the resident source.
            with self._runtime.sqlite.transaction() as conn:
                for entry, receipt in receipts.items():
                    row = self._archived_event(conn, target, entry, receipt)
                    if row is not None:
                        event_id = int(row["id"])
                        vector = _unpack_vector(row["vec"])
                    else:
                        touched = state["entries"].get(_entry_key(target, entry), {})
                        row, vector = self._demoted_event_values(
                            target,
                            entry,
                            receipt["attempt_id"],
                            str(touched.get("last_matched_at") or ""),
                            now,
                        )
                        if conn.execute(
                            "SELECT 1 FROM forgotten WHERE fingerprint=?",
                            (row["original_fingerprint"],),
                        ).fetchone():
                            raise ValueError("resident destination was forgotten")
                        event_id = insert_event_columns(conn, row)
                    destinations[entry] = event_id
                    if vector:
                        vectors.append(
                            (
                                event_id,
                                str(row["summary"] or ""),
                                str(row["topic"] or ""),
                                float(row["importance"] or DEMOTED_IMPORTANCE),
                                str(row["ts"] or ""),
                                vector,
                            )
                        )
            for indexed in vectors:
                self._runtime.event_store.upsert_vector(*indexed)
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.warning(
                "sanae_mem: resident demote event write failed (%s)", type(exc).__name__
            )
            return {}, self._demotion_failure(
                target, now, "event_write", "event_write_failed"
            )
        return destinations, None

    def _demoted_event_values(
        self, target: str, entry: str, attempt_id: str, last_active: str, now: datetime
    ) -> tuple[dict[str, Any], list[float] | None]:
        body = re.sub(r"\s+", " ", entry).strip()
        if not body:
            raise ValueError("resident entry has no persisted text")
        attribution = user_fact_attribution if target == "user" else self_attribution
        owner = self._runtime.owner_key or self._runtime.daily_owner_key
        subject, fact, involved, scope = attribution(owner)
        topic = event_topic(body)
        ts = now.strftime("%Y-%m-%d %H:%M")
        stamp = now.isoformat()
        summary = body[:150]
        vector = _embed(body, data_dir=self._runtime.data_dir)
        return {
            "ts": ts,
            "raw": entry if target == "user" else f"[{ts}] {entry}",
            "summary": summary,
            "summary_source": SUMMARY_SOURCE_GIST_FADED,
            "keywords": event_keywords(body),
            "importance": DEMOTED_IMPORTANCE,
            "confidence": 0.6,
            "topic": topic,
            "ttl_expire": None,
            "created_at": stamp,
            "updated_at": stamp,
            "vec": _pack_vector(vector),
            "session_id": self._runtime.session_id,
            "tier": DEMOTED_TIER,
            "promoted_at": stamp,
            "promoted_reason": DEMOTED_PROMOTED_REASON,
            "asked": 1,
            "asked_at": stamp,
            "owner_key": owner,
            "experience_subject": subject,
            "fact_subject": fact,
            "involved_owner_keys": involved,
            "read_scope": scope,
            "last_active_at": last_active or stamp,
            "recall_count": DEMOTED_RECALL_COUNT,
            "half_life_days": DEMOTED_HALF_LIFE_DAYS,
            "original_fingerprint": _fingerprint(body),
            "source_context": source_json(
                {"kind": DEMOTE_SOURCE_KIND, "ref": attempt_id, "visibility": "private"}
            ),
        }, vector

    @staticmethod
    def _locate_with_hash(
        entries: List[str],
        locator: str,
        expected_entry_hash: str,
    ) -> tuple[int | None, bool]:
        if expected_entry_hash:
            matches = [
                idx
                for idx, text in enumerate(entries)
                if entry_hash(text) == expected_entry_hash
            ]
            return (
                (matches[0], False) if len(matches) == 1 else (None, len(matches) > 1)
            )
        return locate_entry(entries, str(locator or ""))

    def _demotion_receipt(self, record: Mapping[str, Any], expected_hash: str) -> str:
        if (
            not record.get("removed")
            and record.get("entry_sha256") == expected_hash
            and record.get("review_approved") is True
        ):
            return record["attempt_id"]
        return ""

    def _archived_event(
        self,
        conn: sqlite3.Connection,
        target: str,
        entry: str,
        receipt: Mapping[str, Any],
    ) -> sqlite3.Row | None:
        owner = self._runtime.owner_key or self._runtime.daily_owner_key
        fact_subject = "owner:" + owner if target == "user" else "sanae"
        source = source_json(
            {
                "kind": DEMOTE_SOURCE_KIND,
                "ref": receipt["attempt_id"],
                "visibility": "private",
            }
        )
        raw_match = "raw=?" if target == "user" else "raw='[' || ts || '] ' || ?"
        # Legacy staged receipts may lack matching provenance, so use their saved event id
        # or the old post-baseline exact-entry lookup.
        return conn.execute(
            "SELECT id, summary, topic, importance, ts, vec FROM events "
            f"WHERE owner_key=? AND fact_subject=? AND ({raw_match}) "
            "AND (source_context=? OR (? AND id>? AND (id=? OR promoted_reason=?) "
            "AND blacklist=0 AND tier IN ('long', 'dormant', 'important') "
            "AND (promoted_reason=? OR tier='important'))) "
            "ORDER BY (source_context=?) DESC, id DESC LIMIT 1",
            (
                owner,
                fact_subject,
                entry,
                source,
                "stage" in receipt,
                receipt.get("prev_event_id", 0),
                receipt.get("event_id"),
                DEMOTED_PROMOTED_REASON,
                DEMOTED_PROMOTED_REASON,
                source,
            ),
        ).fetchone()

    def demote_resident_outcome(
        self,
        target: str,
        entry_text: str,
        now: Optional[datetime] = None,
        *,
        require_cold: bool = False,
        expected_entry_hash: str = "",
    ) -> DemoteResidentResult:
        """把一条常驻条目退居成事件库里的长期印象，再从常驻文件移除。"""
        if not self._runtime.sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        target = str(target or "").strip().lower()
        if target not in ("memory", "user"):
            raise ValueError("target must be memory or user")
        current_now = now or datetime.now().astimezone()
        blocked = self._resident_writes_blocked(maintenance=True)
        if blocked:
            return DemoteResidentResult(
                ok=False, demoted=False, target=target, reason=blocked
            )
        try:
            return self._review_demotion(
                target,
                entry_text,
                current_now,
                require_cold=require_cold,
                expected_entry_hash=expected_entry_hash,
            )
        except ResidentTouchError as exc:
            self._touch_failure("read", str(exc), current_now)
            return DemoteResidentResult(
                ok=False,
                demoted=False,
                target=target,
                reason="resident_touch_unavailable",
                error=str(exc),
            )
        except (OSError, UnicodeError) as exc:
            error_code = type(exc).__name__
            logger.warning("sanae_mem: resident demote lock failed (%s)", error_code)
            self._runtime.status_store.write_maintenance(
                "resident_demote",
                ok=False,
                stage="lock",
                error=error_code,
                now=current_now,
            )
            return DemoteResidentResult(
                ok=False,
                demoted=False,
                target=target,
                reason="resident_store_unavailable",
                error=error_code,
            )

    def demote_resident_entry(
        self,
        target: str,
        entry_text: str,
        now: Optional[datetime] = None,
        *,
        require_cold: bool = False,
        expected_entry_hash: str = "",
    ) -> dict:
        return self.demote_resident_outcome(
            target,
            entry_text,
            now=now,
            require_cold=require_cold,
            expected_entry_hash=expected_entry_hash,
        ).to_dict()

    def _review_demotion(
        self,
        target: str,
        entry_text: str,
        now: datetime,
        *,
        require_cold: bool,
        expected_entry_hash: str,
    ) -> DemoteResidentResult:
        store = self.store()
        entries = store.entries(target)
        index, ambiguous = self._locate_with_hash(
            entries, entry_text, expected_entry_hash
        )
        if index is None:
            reason = (
                "entry_baseline_changed"
                if expected_entry_hash
                else "entry_ambiguous"
                if ambiguous
                else "entry_not_found"
            )
            return DemoteResidentResult(False, False, target, reason)
        entry = entries[index]
        if has_retention_mark(entry):
            return DemoteResidentResult(False, False, target, "retention_protected")
        if is_journal_entry(entry):
            return DemoteResidentResult(False, False, target, "journal_entry_protected")

        review_kind = ""
        reviewed = False
        if target == "user":
            state = self._read_resident_touch()
            key = _entry_key(target, entry)
            if (
                require_cold
                and self._cold_unmatched_days(state["entries"].get(key, {}), now)
                is None
            ):
                return DemoteResidentResult(
                    False, False, target, "entry_recently_touched"
                )
            if not self._demotion_receipt(
                state["demoted"].get(key, {}), entry_hash(entry)
            ):
                decisions = review_capacity_demotion(
                    self._runtime, [(0, entry)], entries, now
                )
                decision = decisions.get(0) if decisions is not None else None
                if decision is None:
                    return self._demotion_failure(
                        target, now, "user_demote_review", "demote_review_unavailable"
                    )
                review_kind = str(decision.get("kind") or "")
                self._runtime.status_store.write_maintenance(
                    "resident_demote", ok=True, stage="user_demote_review", now=now
                )
                if not decision.get("allow_demote"):
                    return DemoteResidentResult(
                        False,
                        False,
                        target,
                        "user_entry_not_outdated",
                        kind=review_kind,
                    )
                reviewed = True

        return self._settle_demotion(
            store,
            target,
            [entry],
            now,
            approved_by_review=reviewed,
            require_cold=require_cold,
            review_kind=review_kind,
        )

    def _settle_demotion(
        self,
        store: ResidentStore,
        target: str,
        entries: list[str],
        now: datetime,
        *,
        approved_by_review: bool,
        require_cold: bool = False,
        review_kind: str = "",
        capacity: tuple[str, tuple[str, ...]] | None = None,
    ) -> DemoteResidentResult:
        """After any external review, recheck the source before archiving and removing it."""
        touch = self._resident_touch_path()
        with (
            file_lock(touch.with_suffix(".demote.lock")),
            store.locked(),
            self._locked_touch(),
        ):
            blocked = self._resident_writes_blocked(maintenance=True)
            if blocked:
                return DemoteResidentResult(False, False, target, blocked)
            if capacity is None:
                current = store.entries(target)
                plan = store.project_review_batch(
                    current, [("remove", entry, "") for entry in entries]
                )
                if plan.reason:
                    return DemoteResidentResult(False, False, target, plan.reason)
                projected = plan.entries
            else:
                baseline, projected = capacity
                snapshot = store.entries_by_target()
                if store.baseline_from(snapshot) != baseline:
                    return DemoteResidentResult(
                        False, False, target, "joint_baseline_changed"
                    )
                current = snapshot[target]
            if any(is_journal_entry(entry) for entry in entries):
                return DemoteResidentResult(
                    False, False, target, "journal_entry_protected"
                )
            if any(entry not in current for entry in entries):
                return DemoteResidentResult(
                    False, False, target, "entry_baseline_changed"
                )
            state = self._read_resident_touch()
            for entry in entries:
                key = _entry_key(target, entry)
                if (
                    require_cold
                    and self._cold_unmatched_days(state["entries"].get(key, {}), now)
                    is None
                ):
                    return DemoteResidentResult(
                        False, False, target, "entry_recently_touched"
                    )
                if (
                    target == "user"
                    and not approved_by_review
                    and not self._demotion_receipt(
                        state["demoted"].get(key, {}), entry_hash(entry)
                    )
                ):
                    return self._demotion_failure(
                        target, now, "user_demote_review", "demote_review_unavailable"
                    )
            archived, failure = self._archive_residents(target, entries, state, now)
            if failure:
                return failure
            entry, event_id = next(iter(archived.items()))
            with self._runtime.sqlite.transaction() as conn:
                if not self._destinations_exist(conn, target, archived):
                    return self._demotion_failure(
                        target,
                        now,
                        "verify_event",
                        "archived_destination_unavailable",
                        event_id,
                    )
                try:
                    result = store.write_reviewed_locked(target, current, projected)
                except (OSError, ValueError) as exc:
                    if capacity is not None:
                        raise
                    result = type(exc).__name__
            if result not in ("written", "no_change"):
                if capacity is not None:
                    return DemoteResidentResult(False, False, target, result)
                label = "USER.md" if target == "user" else "MEMORY.md"
                return self._demotion_failure(
                    target,
                    now,
                    "remove",
                    "source_retained",
                    event_id,
                    message=f"事件已写好（id={event_id}），但 {label} 这条没能移除（{result[:80]}）。"
                    "重跑一次只补删这一步，不会重复写事件。",
                )
            try:
                if capacity is None:
                    key = _entry_key(target, entry)
                    state["demoted"].pop(key, None)
                    state["entries"].pop(key, None)
                    self._write_resident_touch_locked(state)
                else:
                    self._reconcile_resident_ledger(
                        store.entries_by_target(), now, state
                    )
            except (OSError, UnicodeError) as exc:
                error = type(exc).__name__
                self._touch_failure("cleanup", error, now)
                if capacity is None:
                    return DemoteResidentResult(
                        False,
                        True,
                        target,
                        "receipt_write_failed",
                        event_id,
                        removed=True,
                        chars=len(entry),
                        error=error,
                    )
            self._runtime.status_store.write_maintenance(
                "resident_demote", ok=True, stage="complete", now=now
            )
        return DemoteResidentResult(
            True,
            True,
            target,
            "demoted",
            event_id,
            removed=True,
            chars=len(entry),
            kind=review_kind,
            message=(
                "这条过时近况已归档并退居长期事件库，已从 USER.md 移除。"
                if target == "user"
                else "这条已退居成事件库里的长期印象，常驻文件里删掉了。"
            ),
        )

    def _demotion_failure(
        self,
        target: str,
        now: datetime,
        stage: str,
        reason: str,
        event_id: int | None = None,
        *,
        message: str = "",
    ) -> DemoteResidentResult:
        self._runtime.status_store.write_maintenance(
            "resident_demote", ok=False, stage=stage, error=reason, now=now
        )
        return DemoteResidentResult(
            False, False, target, reason, event_id, message=message
        )

    def _destinations_exist(
        self,
        conn: sqlite3.Connection,
        target: str,
        archived: Mapping[str, int],
    ) -> bool:
        owner = self._runtime.owner_key or self._runtime.daily_owner_key
        body = (
            "raw"
            if target == "user"
            else "CASE WHEN substr(raw,1,length(ts)+3)='['||ts||'] ' THEN substr(raw,length(ts)+4) END"
        )
        placeholders = ",".join("?" for _ in archived)
        rows = conn.execute(
            f"""SELECT id, {body} FROM events
                 WHERE id IN ({placeholders}) AND owner_key=? AND blacklist=0
                   AND tier IN ('long', 'dormant', 'important')
                   AND (promoted_reason=? OR tier='important')""",
            (*archived.values(), owner, DEMOTED_PROMOTED_REASON),
        )
        return {entry: event_id for event_id, entry in rows} == archived

    def _candidate_status(self, ok: bool, now: datetime, error: str = "") -> None:
        self._runtime.status_store.write_maintenance(
            "resident_review", ok=ok, stage="promotion_candidate", error=error, now=now
        )

    def note_candidate_call(
        self, now: datetime, *, maintenance: bool = True
    ) -> Literal["", "quota_exhausted", "quota_unavailable"]:
        """Charge actual attempts and reserve the shared foreground quota atomically."""
        status = self._runtime.status_store
        today = now.date().isoformat()
        field = "daily_candidate_reviews" if maintenance else "daily_resident_reviews"
        cap = max(0, int(self._runtime.settings.resident_review_daily_cap))
        reserved = None

        def record(payload: dict) -> dict:
            nonlocal reserved
            status.roll_date(payload, today)
            count = int(payload.get(field, 0))
            reserved = maintenance or count < cap
            if reserved:
                payload[field] = count + 1
            return payload

        try:
            status.mutate(record)
        except (OSError, ValueError) as exc:
            logger.warning(
                "sanae_mem: %s could not be recorded (%s)", field, type(exc).__name__
            )
            return "" if maintenance else "quota_unavailable"
        if reserved is None:
            return "" if maintenance else "quota_unavailable"
        return "" if reserved else "quota_exhausted"

    def review_tool_outcome(self, event_id: int) -> dict:
        review = self.review_promotion_candidate(event_id)
        if "resident_available" in review:
            review["proposal"] = {
                key: value
                for key, value in review.items()
                if key
                in (
                    "action",
                    "reason",
                    "target",
                    "text",
                    "significance",
                    "duty",
                    "covered_by",
                    "background",
                )
            }
        review["ok"] = bool(review.get("ok", review.get("resident_available", True)))
        return review

    def _resident_texts(self) -> tuple[str, str] | None:
        store = self.store()
        try:
            with store.locked():
                entries = store.entries_by_target()
            user = ENTRY_DELIMITER.join(entries["user"])
            memory = ENTRY_DELIMITER.join(entries["memory"])
        except (OSError, ValueError):
            return None
        return user, memory

    def _ask_candidate(
        self,
        raw: str,
        source_kind: str,
        resident: tuple[str, str],
        *,
        now: datetime,
        maintenance: bool,
        notice: str | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        llm = self._runtime.runtime_llm()
        if llm is None:
            logger.warning("sanae_mem: candidate review model unavailable")
            return None, "auxiliary_unavailable"
        if reason := self.note_candidate_call(now, maintenance=maintenance):
            return None, reason
        return request_candidate_review(
            self._runtime, llm, raw, source_kind, resident, notice=notice
        )

    @staticmethod
    def _reviewed_proposal(
        target: str,
        text: str,
        significance: str,
        covered: str,
        background: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "action": ("merge_evidence" if covered else "propose_new")
            if target
            else "none",
            "target": target,
            "text": text,
            "significance": significance,
            "background": background,
            **({"covered_by": covered} if covered else {}),
        }

    def review_promotion_candidate(
        self, event_id: int, now: datetime | None = None, *, maintenance: bool = False
    ) -> dict:
        """Review one visible event against the exact resident and event snapshots."""
        runtime = self._runtime
        if not runtime.sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        if is_test_isolated_turn(runtime.session_id):
            return {"action": "none", "ok": False, "reason": "test_session_isolated"}
        if in_public_interaction():
            return {
                "action": "none",
                "reason": "review_unavailable_in_public_interaction",
            }
        event_id = int(event_id)
        now = now or datetime.now().astimezone()

        row = runtime.event_store.review_source(event_id, maintenance=maintenance)
        if row is None:
            return {"action": "none", "reason": "event_not_found", "event_id": event_id}

        raw = str(row["raw"] or "")
        digest = entry_hash(raw)
        version = str(row["updated_at"] or row["created_at"] or "")
        resident = self._resident_texts()
        baseline = joint_baseline(*(resident or ("", "")))
        details = {
            "event_version": version,
            "baseline_sha256": baseline,
            "event_sha256": digest,
            "review_sha256": "",
            "parsed": False,
            "context_truncated": False,
            "resident_available": resident is not None,
        }
        if resident is None:
            return {**details, "action": "none", "reason": "resident_unavailable"}

        source = parse_source(row["source_context"])
        source_kind = str((source or {}).get("kind") or "unknown")
        common = {
            "event_id": event_id,
            "event_sha256": digest,
            "event_chars": len(raw),
            "ts": str(row["ts"] or "").strip()[:64],
            "source_kind": source_kind,
            "baseline_sha256": "",
            "review_sha256": "",
        }
        notice = (
            source_notice(
                {
                    **source,
                    **{
                        key: str(row[key])
                        for key in ("experience_subject", "fact_subject")
                        if row[key]
                    },
                },
                public=False,
            )
            if source
            else None
        )
        try:
            prior = runtime.event_store.get_event_review(event_id)
        except sqlite3.Error as exc:
            logger.warning(
                "sanae_mem: candidate review lookup failed (%s)", type(exc).__name__
            )
            return {
                **details,
                "action": "none",
                "reason": "review_storage_failed",
                "background": common,
            }
        if (
            prior is not None
            and prior["duty"] in ("user", "memory", "none")
            and prior["event_sha256"] == digest
            and prior["event_version"] == version
            and prior["baseline_sha256"] == baseline
        ):
            target = str(prior["target"] or "")
            text = str(prior["reviewed_text"] or "")
            covered_hash = prior["covered_sha256"]
            covered = ""
            if covered_hash:
                entries = parse_entries(
                    resident[0] if target == "user" else resident[1]
                )
                covered = next(
                    (entry for entry in entries if entry_hash(entry) == covered_hash),
                    "",
                )
            if (not covered_hash or covered) and (
                not notice or target != "memory" or not text.strip() or notice in text
            ):
                details.update(review_sha256=str(prior["review_sha256"]), parsed=True)
                proposal = self._reviewed_proposal(
                    target,
                    text,
                    str(prior["significance"] or ""),
                    covered,
                    dict(
                        common,
                        ts=str(row["ts"] or ""),
                        source_kind=str(prior["source_kind"] or "unknown"),
                        review_sha256=details["review_sha256"],
                        baseline_sha256=baseline,
                        event_version=version,
                    ),
                )
                if not target:
                    proposal["reason"] = "stored_review_no_long_term"
                return {**details, **proposal, "reused": True}

        candidate, skip = self._ask_candidate(
            raw, source_kind, resident, now=now, maintenance=maintenance, notice=notice
        )
        proposal: dict[str, Any] = {"action": "none", "background": common}
        if not raw:
            proposal.update(
                reason="no_event_evidence", background={"event_id": event_id}
            )
        elif candidate is None:
            proposal["reason"] = "candidate_parse_failed"
        elif not candidate["long_term"]:
            proposal.update(reason="not_long_term", duty=candidate["duty"])
        elif source and candidate["duty"] == "user" and source_kind != "maintainer":
            proposal["reason"] = "event_source_not_maintainer"
        else:
            text = candidate["summary"]
            if notice is not None and candidate["duty"] == "memory" and text:
                text += "\n" + notice
            proposal = self._reviewed_proposal(
                candidate["duty"],
                text,
                candidate["significance"],
                candidate["covered_by"],
                common,
            )

        if candidate is None:
            self._candidate_status(False, now, skip or "candidate_parse_failed")
        else:
            details["parsed"] = True
            status = (
                runtime.status_store.read()
                .get("components", {})
                .get("resident_review", {})
            )
            if status.get("ok") is False:
                self._candidate_status(True, now)
            try:
                sha = runtime.event_store.put_event_review(
                    event_id,
                    target=str(proposal.get("target") or ""),
                    duty=candidate["duty"],
                    baseline_sha256=baseline,
                    source_kind=source_kind,
                    significance=str(proposal.get("significance") or ""),
                    reviewed_text=str(proposal.get("text") or ""),
                    now=now.isoformat(),
                    covered_text=str(proposal.get("covered_by") or ""),
                    reviewed_event=row,
                    maintenance=maintenance,
                )
            except sqlite3.Error as exc:
                logger.warning(
                    "sanae_mem: candidate review could not be stored (%s)",
                    type(exc).__name__,
                )
                proposal = {
                    "action": "none",
                    "reason": "review_storage_failed",
                    "background": proposal["background"],
                }
            else:
                if not sha:
                    return {
                        "action": "none",
                        "reason": "event_version_changed",
                        "ok": False,
                        "event_id": event_id,
                        "parsed": False,
                    }
                details["review_sha256"] = sha
                if proposal["action"] == "propose_new":
                    proposal["background"] = dict(
                        common,
                        review_sha256=sha,
                        baseline_sha256=baseline,
                        event_version=version,
                    )

        def record(payload: dict) -> dict:
            payload["last_candidate_review_at"] = now.isoformat()
            payload["last_candidate_review"] = {
                "event_id": event_id,
                "action": proposal["action"],
                "duty": proposal.get("target", ""),
                "parsed": details["parsed"],
                "stored": bool(details["review_sha256"]),
            }
            return payload

        try:
            runtime.status_store.mutate(record)
        except (OSError, ValueError) as exc:
            logger.warning(
                "sanae_mem: last candidate review status not written (%s)",
                type(exc).__name__,
            )
        details["event_sha256"] = proposal["background"].get("event_sha256", "")
        return {**details, **proposal, "review_skip_reason": skip}

    def review_migration_text(
        self, text: str, target: str, now: datetime | None = None
    ) -> dict:
        runtime = self._runtime
        if not runtime.sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        if is_test_isolated_turn(runtime.session_id):
            return {"action": "none", "ok": False, "reason": "test_session_isolated"}
        now = now or datetime.now().astimezone()
        body = str(text or "")
        if not body.strip():
            return {"ok": False, "reason": "empty_text"}
        if target not in ("memory", "user"):
            return {"ok": False, "reason": "not_a_long_term_target"}

        def refused(reason: str, **extra: Any) -> dict:
            return {"ok": False, "reason": reason, "target": target, **extra}

        resident = self._resident_texts()
        if resident is None:
            return refused("resident_unavailable")
        candidate, reason = self._ask_candidate(
            body, "migration", resident, now=now, maintenance=False
        )
        if reason == "review_error":
            return {"ok": False, "reason": "review_failed"}
        if reason:
            return refused(reason)
        if candidate is None:
            return refused("candidate_parse_failed")
        if candidate["duty"] != target or not candidate["long_term"]:
            return refused(
                "not_a_long_term_candidate_for_target", duty=candidate["duty"]
            )
        digest = entry_hash(body)
        baseline = joint_baseline(*resident)
        binding_id = -(int(entry_hash(f"migration|{target}|{digest}")[:12], 16) + 2)
        sha = runtime.event_store.put_event_review(
            binding_id,
            target=target,
            duty=target,
            baseline_sha256=baseline,
            source_kind="migration",
            significance=candidate["significance"],
            reviewed_text=body,
            now=now.isoformat(),
        )
        return {
            "ok": True,
            "review_sha256": sha,
            "baseline_sha256": baseline,
            "content_sha256": digest,
            "target": target,
            "event_sha256": "",
            "event_version": "",
            "significance": candidate["significance"],
        }
