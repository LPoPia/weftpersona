from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import islice
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional

from ..domains.commitments import parse_aux_json
from ..infra.contracts import ViveMindError
from ..infra.host_bridge import is_test_isolated_turn
from ..infra.status_store import StatusStore
from ..infra.textutil import (
    _CONFIDENCE_DECAY_AFTER_DAYS,
    _CONFLICT_WORDS,
    _DISTILL_TOPICS,
    _EMOTION_WORDS,
    _RELATION_WORDS,
    _WRITE_IMPORTANCE_FLOOR,
    _has_system_meta,
    _noise_shape,
    _candidate_text, _embed, _pack_vector, event_keywords,
)

from . import group_ingest
from ..storage.impression_store import decay_stale_impressions_batch
from ..governance.source_context import source_identity

if TYPE_CHECKING:
    from ..governance.llm_guard import AuxiliaryModel
    from ..governance.memory_axis import MemoryAxis
    from ..governance.promotion_review import PromotionReview
    from ..governance.read_gate import ReadGate
    from ..governance.resident import ResidentMemory
    from ..storage.event_maintenance import EventMaintenance
    from ..storage.storage import Storage
    from .provider_wiring import ProviderScope
    from ..storage.sqlite_facade import SqliteFacade

logger = logging.getLogger(__name__)

_SOURCE_PROVENANCE_RE = re.compile(r"\n\[Source provenance:\s*\{[\s\S]*\}\]\s*$")


def _strip_source_provenance(text: str) -> str:
    return _SOURCE_PROVENANCE_RE.sub("", str(text or "")).strip()


_PROTECTED_MERGE_TIERS = ("long", "distilled", "important", "pending")
_DISTILL_HARD_FAILURE_REASONS = frozenset({
    "auxiliary_unavailable", "quota_unavailable", "resident_unavailable",
    "review_error", "review_storage_failed", "write_failed",
})
_DISTILL_PARSE_FAILURE_REASONS = frozenset({
    "parse_failed", "group_summary_missing",
})
_DISTILL_FAILURE_REASONS = _DISTILL_HARD_FAILURE_REASONS | _DISTILL_PARSE_FAILURE_REASONS


def classify_distill_error(distill_report: Dict[str, Any]) -> str:
    """Return fatal distill error label, allowing partial per-candidate parse misses."""
    raw_reasons = distill_report.get("zero_output_reasons")
    reasons = raw_reasons if isinstance(raw_reasons, dict) else {}
    hard = sorted(_DISTILL_HARD_FAILURE_REASONS.intersection(reasons))
    parse_keys = sorted(_DISTILL_PARSE_FAILURE_REASONS.intersection(reasons))
    if hard:
        return ", ".join(hard)
    if not parse_keys:
        return ""
    written = len(distill_report.get("items") or ())
    non_error_skips = sum(
        int(count) for key, count in reasons.items()
        if key not in _DISTILL_FAILURE_REASONS and isinstance(count, (int, float))
    )
    if written > 0 or non_error_skips > 0:
        failed_count = sum(
            int(reasons.get(key, 0)) for key in parse_keys
            if isinstance(reasons.get(key, 0), (int, float))
        )
        logger.warning(
            "sanae_mem: compact distill partial parse failure (failed=%d, written=%d, reviewed_skip=%d)",
            failed_count,
            written,
            non_error_skips,
        )
        return ""
    return ", ".join(parse_keys)
_RESIDENT_BLOCKED_REASONS = frozenset({
    "non_primary_context",
    "public_interaction",
    "test_session_isolated",
    "system_turn",
    "different_owner",
})
_RESIDENT_SKIP_REASONS = frozenset({
    "target_disabled",
    "retention_protected",
    "user_entry_not_outdated",
    "entry_recently_touched",
    "entry_not_found",
    "entry_baseline_changed",
})


@dataclass(frozen=True)
class CompactionRun:
    report: dict[str, Any]
    distill_error: str
    impression_decay_error: str = ""
    nightly_promotion_error: str = ""


class Lifecycle:
        def __init__(
            self, sqlite: SqliteFacade, *,
            scope: ProviderScope,
            current_model: Callable[[], AuxiliaryModel | None],
            memory_axis: MemoryAxis,
            events: EventMaintenance,
            promotion_review: PromotionReview,
            storage: Storage,
            resident: ResidentMemory,
            read_gate: ReadGate,
            status: StatusStore,
        ) -> None:
            self._sqlite = sqlite
            self._scope = scope
            self._current_model = current_model
            self._memory_axis = memory_axis
            self._events = events
            self._promotion_review = promotion_review
            self._storage = storage
            self._resident = resident
            self._read_gate = read_gate
            self._status = status

        def marked_promoted(self, ids: List[int], to: str) -> dict:
            if not self._sqlite.is_open:
                raise RuntimeError("provider is not initialized")
            if to not in {"long", "important"}:
                raise ValueError("to must be long or important")
            unique_ids = sorted({int(event_id) for event_id in ids})
            if not unique_ids:
                return {"ids": [], "to": to, "updated": 0}
            if self._scope.group_scene_active() or (
                self._scope.agent_context == "primary" and not self._scope.private_chat_owner()
            ):
                return {"ids": unique_ids, "to": to, "updated": 0}
            now = datetime.now().astimezone()
            owner = self._scope.owner_key or self._scope.daily_owner_key
            if to == "long" and owner:
                updated = 0
                for event_id in unique_ids:
                    if self._memory_axis.promote_explicit_save(event_id, owner_key=owner, now=now).get("ok"):
                        updated += 1
                return {"ids": unique_ids, "to": to, "updated": updated,
                        "channel": "explicit_save"}
            updated = self._events.promote_events(unique_ids, to, now.isoformat())
            return {"ids": unique_ids, "to": to, "updated": updated}

        def _remaining_distill_writes(self, now: datetime) -> int:
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            tomorrow = start + timedelta(days=1)
            already = self._events.count_distilled_between(start.isoformat(), tomorrow.isoformat())
            return max(0, self._scope.settings.distill_daily_cap - already)

        def _distill_candidates(self, now: datetime) -> Iterator[dict]:
            rows = self._events.list_distill_candidates(now.isoformat())
            for row in rows:
                text = _candidate_text(str(row["raw"]))
                topic = str(row["topic"] or "")
                if any(word in text for word in _CONFLICT_WORDS) or _has_system_meta(text) or _noise_shape(
                    text, relax_deictic=True
                ):
                    continue
                importance = float(row["importance"])
                emotional = any(word in text for word in _EMOTION_WORDS + _RELATION_WORDS)
                if importance < self._scope.settings.distill_threshold and not emotional and topic not in _DISTILL_TOPICS:
                    continue
                reason = "importance" if importance >= self._scope.settings.distill_threshold else "emotion" if emotional else "topic"
                session_id = str(row["session_id"] or "") if "session_id" in row.keys() else ""
                ts_value = str(row["ts"] or "") if "ts" in row.keys() else ""
                yield {
                    "id": int(row["id"]),
                    "raw": str(row["raw"]),
                    "text": text,
                    "ts": str(row["ts"] or ""),
                    "session_id": str(row["session_id"] or ""),
                    "source_kind": "unknown",
                    "importance": importance,
                    "topic": topic,
                    "reason": reason,
                }

        def _group_distill_candidates(self, now: datetime) -> List[sqlite3.Row]:
            owners = [str(owner) for owner in self._scope.group_maintenance_owners() if owner]
            if not owners:
                return []
            marks = ",".join("?" for _ in owners)
            return self._sqlite.fetchall(
                f"""SELECT id, raw, owner_key, source_context, importance, topic, ts
                   FROM events
                   WHERE blacklist=0 AND distilled_at IS NULL
                     AND (tier='short' OR (tier IN ('long','important') AND length(raw)>150))
                     AND COALESCE(summary_source,'') NOT IN ('gist_faded', 'distilled')
                     AND expired_at IS NULL
                     AND (ttl_expire IS NULL OR ttl_expire>?)
                     AND owner_key IN ({marks})
                   ORDER BY importance DESC, id DESC""",
                (now.isoformat(), *owners),
            )

        def distill(self, now: Optional[datetime] = None) -> dict:
            if not self._sqlite.is_open:
                raise RuntimeError("provider is not initialized")
            now = now or datetime.now().astimezone()
            items = []
            reasons: Dict[str, int] = {}
            remaining = self._remaining_distill_writes(now)
            candidate_count = 0
            candidates = self._distill_candidates(now) if remaining else ()
            for candidate in candidates:
                candidate_count += 1
                review = self._promotion_review.review_promotion_candidate(int(candidate["id"]), now, maintenance=True)
                proposal = review.get("proposal") or {}
                parsed = bool(review.get("parsed"))
                distilled = _strip_source_provenance(str(proposal.get("text") or "")) if parsed else ""
                if proposal.get("reason") == "review_storage_failed":
                    reasons["review_storage_failed"] = reasons.get("review_storage_failed", 0) + 1
                elif not parsed:
                    reason = str(review.get("review_skip_reason") or proposal.get("reason") or "parse_failed")
                    if reason == "candidate_parse_failed":
                        reason = "parse_failed"
                    reasons[reason] = reasons.get(reason, 0) + 1
                    if reason in {"auxiliary_unavailable", "resident_unavailable"}:
                        break
                elif not distilled.strip():
                    reasons["empty_text"] = reasons.get("empty_text", 0) + 1
                elif self.distill_promote(candidate["id"], distilled, now):
                    items.append({
                        "id": candidate["id"],
                        "text": distilled,
                        "topic": candidate["topic"],
                        "importance": candidate["importance"],
                        "candidate_action": proposal.get("action"),
                        "candidate_duty": proposal.get("target", ""),
                        "review_sha256": review.get("review_sha256", ""),
                        "context_truncated": review.get("context_truncated", False),
                        "resident_available": review.get("resident_available", False),
                        "event_chars": len(str(candidate.get("raw") or "")),
                        "source_kind": candidate.get("source_kind"),
                    })
                    if len(items) >= remaining:
                        break
                else:
                    reasons["write_failed"] = reasons.get("write_failed", 0) + 1

            remaining = self._remaining_distill_writes(now)
            group_candidates = (self._group_distill_candidates(now)
                                if remaining and "auxiliary_unavailable" not in reasons else [])
            group_written = 0
            for row in group_candidates:
                candidate_count += 1
                if self._events.get_distillable_event(
                        int(row["id"]), now.isoformat()) is None:
                    reasons["write_failed"] = reasons.get("write_failed", 0) + 1
                    continue
                model = self._current_model()
                if model is None:
                    logger.warning("sanae_mem: group distillation model unavailable")
                    reasons["auxiliary_unavailable"] = 1
                    break
                self._promotion_review.note_candidate_call(now)
                summary, reason = group_ingest.summarize_group_event(
                    row, now,
                    persona_name=self._scope.settings.persona_name,
                    model=model,
                    parse_json=parse_aux_json,
                    submit_summary=self.distill_promote,
                )
                if reason:
                    if reason == "empty_text":
                        reason = "group_summary_missing"
                    reasons[reason] = reasons.get(reason, 0) + 1
                    if reason == "auxiliary_unavailable":
                        break
                    continue
                items.append({
                    "id": int(row["id"]),
                    "text": summary,
                    "topic": str(row["topic"] or ""),
                    "importance": float(row["importance"] or 0),
                    "candidate_action": "summary",
                    "candidate_duty": "group",
                    "review_sha256": "",
                    "context_truncated": False,
                    "resident_available": False,
                    "event_chars": len(str(row["raw"] or "")),
                    "source_kind": "group",
                })
                group_written += 1
                if group_written >= remaining:
                    break

            result = {"items": items, "cap": self._scope.settings.distill_daily_cap,
                      "candidates": candidate_count, "zero_output_reasons": reasons}

            def record(status: dict) -> dict:
                status["last_distill_result"] = {
                    "candidates": candidate_count, "written": len(items),
                    "zero_output_reasons": reasons,
                }
                return status

            self._status.mutate(record)
            return result

        def distill_promote(self, event_id: int, text: str, now: Optional[datetime] = None) -> bool:
            if not self._sqlite.is_open:
                raise RuntimeError("provider is not initialized")
            now = now or datetime.now().astimezone()
            distilled = re.sub(r"\s+", " ", text).strip()[:120]
            if not distilled:
                return False
            row = self._events.get_distillable_event(int(event_id), now.isoformat())
            if row is None:
                return False
            vector = _embed(distilled, data_dir=self._scope.data_dir)
            with self._sqlite.transaction():
                if not self._remaining_distill_writes(now):
                    return False
                updated = self._events.promote_distilled_event(
                    int(event_id), distilled, event_keywords(distilled), _pack_vector(vector), now.isoformat()
                )
            if updated != 1:
                return False
            self._storage.upsert_vector(
                int(event_id), distilled, str(row["topic"] or ""), float(row["importance"]), str(row["ts"]), vector
            )
            return True

        def compact(self, now: Optional[datetime] = None) -> dict:
            return self.run_compaction(now, demote_cold=False).report

        def run_compaction(
            self,
            now: datetime | None = None,
            *,
            demote_cold: bool = True,
            promote_reviewed: bool = False,
        ) -> CompactionRun:
            if not self._sqlite.is_open:
                raise RuntimeError("provider is not initialized")
            now = now or datetime.now().astimezone()
            expired = self._events.expire_to_review(now.isoformat())
            forgotten_ids = self._events.review_expiring(
                now.isoformat(), self._scope.settings.expiry_review_days, _WRITE_IMPORTANCE_FLOOR
            )
            forgotten = self._events.purge_events(
                forgotten_ids, tombstone=True, protect_grounded=True)
            curve = self._events.collapse_forgetting_curve(now)
            natural_ids = self._events.review_expiring(
                now.isoformat(), self._scope.settings.expiry_review_days, _WRITE_IMPORTANCE_FLOOR, natural=True)
            forgotten += self._events.purge_events(natural_ids, tombstone=False, protect_grounded=True)
    
            cutoff = (now - timedelta(hours=24)).isoformat()
            rows = self._events.recent_merge_rows(cutoff)
            groups: Dict[tuple, List[sqlite3.Row]] = {}
            for row in rows:
                if row["keywords"]:
                    groups.setdefault(
                        (row["owner_key"], row["keywords"], source_identity(row["source_context"]),
                         row["experience_subject"], row["fact_subject"], row["involved_owner_keys"]),
                        []).append(row)
            grounded_pins = self._events.grounded_protected_ids()
            merged = 0
            merge_groups_skipped = 0
            for group in groups.values():
                if len(group) < 2 or any(r["id"] in grounded_pins for r in group):
                    continue
                protected = [
                    row for row in group if str(row["tier"] or "") in _PROTECTED_MERGE_TIERS
                    or int(row["id"]) in grounded_pins
                ]
                if len(protected) >= 2:
                    merge_groups_skipped += 1
                    continue
                if protected:
                    survivor = protected[0]
                else:
                    survivor = max(group, key=lambda row: (float(row["importance"]), int(row["id"])))
                duplicates = [int(row["id"]) for row in group if int(row["id"]) != int(survivor["id"])]
                merged += self._events.merge_duplicate_events(
                    int(survivor["id"]), duplicates,
                    max(float(row["importance"]) for row in group),
                    max(float(row["confidence"]) for row in group), now.isoformat())
    
            distill_candidates = list(islice(self._distill_candidates(now), self._remaining_distill_writes(now)))
            resident = self._resident.cold_candidates(now)
            cold_entries = resident.candidates
            resident_demoted = 0
            resident_demote_skipped: dict[str, int] = {}
            resident_demote_errors = {resident.error: 1} if resident.error else {}
            if demote_cold:
                for candidate in cold_entries:
                    try:
                        demote_res = self._resident.demote_resident_outcome(
                            candidate.target,
                            candidate.entry,
                            now=now,
                            require_cold=True,
                            expected_entry_hash=candidate.entry_sha256,
                        )
                    except (OSError, sqlite3.Error, ViveMindError) as exc:
                        err = type(exc).__name__
                        logger.warning("sanae_mem: resident cold demotion raised (%s)", err)
                        resident_demote_errors[err] = resident_demote_errors.get(err, 0) + 1
                        continue
                    if demote_res.demoted:
                        resident_demoted += 1
                        if not demote_res.ok:
                            resident_demote_errors[demote_res.reason] = (
                                resident_demote_errors.get(demote_res.reason, 0) + 1
                            )
                        continue
                    reason = demote_res.reason
                    if reason in _RESIDENT_BLOCKED_REASONS:
                        resident_demote_skipped[reason] = resident_demote_skipped.get(reason, 0) + 1
                        break
                    if reason in _RESIDENT_SKIP_REASONS:
                        resident_demote_skipped[reason] = resident_demote_skipped.get(reason, 0) + 1
                        continue
                    resident_demote_errors[reason] = resident_demote_errors.get(reason, 0) + 1
                if resident_demote_errors:
                    logger.warning(
                        "sanae_mem: resident cold demotion errors (%s)",
                        sorted(resident_demote_errors),
                    )
            resident_capacity = (
                self._resident.cold_candidates(now).capacity
                if resident_demoted > 0
                else resident.capacity
            )
            public_cold_entries = [candidate.to_public_dict() for candidate in cold_entries]

            impression_decayed = 0
            impression_decay_error = ""
            if demote_cold:
                try:
                    batch = decay_stale_impressions_batch(
                        self._scope.data_dir,
                        now=now.timestamp(),
                    )
                    impression_decayed = batch.decayed
                    impression_decay_error = batch.error
                except (OSError, sqlite3.Error, ViveMindError) as exc:
                    impression_decay_error = f"{type(exc).__name__}: {exc}"[:120]
                    logger.warning(
                        "sanae_mem: impression recent decay failed (%s)",
                        type(exc).__name__,
                    )

            status = self._status.read()
            today = now.date().isoformat()
            decayed = 0
            importance_decayed = 0
            if status.get("last_compactor_date") != today:
                self._read_gate.daily_rollover(today)
                old_cutoff = (now - timedelta(days=_CONFIDENCE_DECAY_AFTER_DAYS)).isoformat()
                decayed = self._events.decay_confidence(old_cutoff, 0.9, 0.1, now.isoformat())
                importance_decayed = self._events.decay_expiring_importance(
                    self._scope.settings.expiring_importance_decay, self._scope.settings.expiring_importance_floor, now.isoformat()
                )
            result: dict[str, Any] = {
                "expired": expired,
                "forgotten": forgotten,
                "merged": merged,
                "merge_groups_skipped": merge_groups_skipped,
                "decayed": decayed,
                "importance_decayed": importance_decayed,
                "faded": curve["faded"],
                "dormant": curve["dormant"],
                "distill_candidates": distill_candidates,
                "resident_capacity": resident_capacity,
                "cold_resident_entries": public_cold_entries,
                "resident_demoted": resident_demoted,
                "resident_demote_skipped": resident_demote_skipped,
                "resident_demote_errors": resident_demote_errors,
                "impression_recent_decayed": impression_decayed,
            }
            if impression_decay_error:
                result["impression_decay_error"] = impression_decay_error
            def record_compaction(status: dict) -> dict:
                self._status.roll_date(status, today)
                prior_runs = int(status.get("daily_compactor_runs", 0))
                status["last_compactor"] = result
                status["last_compactor_date"] = today
                status["last_compactor_at"] = now.isoformat()
                status["daily_compactor_runs"] = prior_runs + 1
                return status

            self._status.mutate(record_compaction)
            distill_error = "distill_aborted"
            try:
                distill_report = self.distill(now=now)
                distill_error = classify_distill_error(distill_report)
            except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
                distill_error = f"{type(exc).__name__}: {exc}"[:120]
            finally:
                def record_distillation(status: dict) -> dict:
                    if not distill_error:
                        status["last_distill_ok_at"] = now.isoformat()
                        return status
                    status["distill_errors_today"] = int(
                        status.get("distill_errors_today", 0)) + 1
                    status["last_distill_error_at"] = now.isoformat()
                    status["last_distill_error"] = distill_error
                    return status

                if distill_error:
                    logger.warning("sanae_mem: compact distill failed (%s)", distill_error.split(":", 1)[0])
                self._status.mutate(record_distillation)
            nightly_promotion_error = ""
            if promote_reviewed:
                owner = self._scope.owner_key or self._scope.daily_owner_key
                if owner:
                    promo = self._memory_axis.promote_nightly_reviewed(owner_key=owner, now=now)
                    promoted_count = len(promo.get("promoted_ids") or ())
                    result["nightly_reviewed_promoted"] = promoted_count
                    if not promo.get("ok"):
                        nightly_promotion_error = str(promo.get("reason") or "promotion_failed")[:120]

                    def record_nightly_promotion(status: dict) -> dict:
                        compactor = status.get("last_compactor")
                        if isinstance(compactor, dict):
                            compactor["nightly_reviewed_promoted"] = promoted_count
                        return status

                    self._status.mutate(record_nightly_promotion)
            return CompactionRun(
                result,
                distill_error,
                impression_decay_error=impression_decay_error,
                nightly_promotion_error=nightly_promotion_error,
            )

        def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
            if is_test_isolated_turn(self._scope.session_id):
                return ""
            del messages
            now = datetime.now().astimezone()
            today = now.date().isoformat()

            def record(status: dict) -> dict:
                previous = (int(status.get("pre_compress_count_today", 0))
                            if status.get("pre_compress_date") == today else 0)
                status["pre_compress_date"] = today
                status["last_pre_compress_at"] = now.isoformat()
                status["pre_compress_count_today"] = previous + 1
                return status

            self._status.mutate(record)
            return ""
