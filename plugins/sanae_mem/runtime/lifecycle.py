from __future__ import annotations

import logging
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import islice
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional

from ..domains.commitments import parse_aux_json
from ..governance.source_context import source_identity
from ..infra.contracts import ViveMindError
from ..infra.host_bridge import is_test_isolated_turn
from ..infra.textutil import (
    _CONFIDENCE_DECAY_AFTER_DAYS,
    _CONFLICT_WORDS,
    _DISTILL_TOPICS,
    _EMOTION_WORDS,
    _RELATION_WORDS,
    _WRITE_IMPORTANCE_FLOOR,
    _candidate_text,
    _embed,
    _has_system_meta,
    _noise_shape,
    _pack_vector,
    event_keywords,
)
from ..storage.impression_store import decay_stale_impressions_batch
from . import group_ingest

if TYPE_CHECKING:
    from .provider import Runtime

logger = logging.getLogger(__name__)

_SOURCE_PROVENANCE_RE = re.compile(r"\n\[Source provenance:\s*\{[\s\S]*\}\]\s*$")


def _strip_source_provenance(text: str) -> str:
    return _SOURCE_PROVENANCE_RE.sub("", str(text or "")).strip()


_PROTECTED_MERGE_TIERS = ("long", "distilled", "important", "pending")
_DISTILL_HARD_FAILURE_REASONS = frozenset(
    {
        "auxiliary_unavailable",
        "quota_unavailable",
        "resident_unavailable",
        "review_error",
        "review_storage_failed",
        "write_failed",
    }
)
_DISTILL_PARSE_FAILURE_REASONS = frozenset(
    {
        "parse_failed",
        "group_summary_missing",
    }
)
_DISTILL_FAILURE_REASONS = (
    _DISTILL_HARD_FAILURE_REASONS | _DISTILL_PARSE_FAILURE_REASONS
)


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
        int(count)
        for key, count in reasons.items()
        if key not in _DISTILL_FAILURE_REASONS and isinstance(count, (int, float))
    )
    if written > 0 or non_error_skips > 0:
        failed_count = sum(
            int(reasons.get(key, 0))
            for key in parse_keys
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


_RESIDENT_BLOCKED_REASONS = frozenset(
    {
        "non_primary_context",
        "public_interaction",
        "test_session_isolated",
        "system_turn",
        "different_owner",
    }
)
_RESIDENT_SKIP_REASONS = frozenset(
    {
        "target_disabled",
        "retention_protected",
        "user_entry_not_outdated",
        "entry_recently_touched",
        "entry_not_found",
        "entry_baseline_changed",
    }
)


@dataclass(frozen=True)
class CompactionRun:
    report: dict[str, Any]
    distill_error: str
    impression_decay_error: str = ""
    nightly_promotion_error: str = ""


class Lifecycle:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    def marked_promoted(self, ids: List[int], to: str) -> dict:
        if not self._runtime.sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        if to not in {"long", "important"}:
            raise ValueError("to must be long or important")
        unique_ids = sorted({int(event_id) for event_id in ids})
        if not unique_ids:
            return {"ids": [], "to": to, "updated": 0}
        if self._runtime.group_scene_active() or (
            self._runtime.agent_context == "primary"
            and not self._runtime.private_chat_owner()
        ):
            return {"ids": unique_ids, "to": to, "updated": 0}
        now = datetime.now().astimezone()
        owner = self._runtime.owner_key or self._runtime.daily_owner_key
        if to == "long" and owner:
            updated = 0
            for event_id in unique_ids:
                if self._runtime.memory_axis.promote_explicit_save(
                    event_id, owner_key=owner, now=now
                ).get("ok"):
                    updated += 1
            return {
                "ids": unique_ids,
                "to": to,
                "updated": updated,
                "channel": "explicit_save",
            }
        updated = self._runtime.event_store.promote_events(
            unique_ids, to, now.isoformat()
        )
        return {"ids": unique_ids, "to": to, "updated": updated}

    def _remaining_distill_writes(self, now: datetime) -> int:
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        tomorrow = start + timedelta(days=1)
        already = self._runtime.event_store.count_distilled_between(
            start.isoformat(), tomorrow.isoformat()
        )
        return max(0, self._runtime.settings.distill_daily_cap - already)

    def _distill_candidates(
        self, now: datetime
    ) -> Iterator[tuple[sqlite3.Row, str, str]]:
        threshold = self._runtime.settings.distill_threshold
        for row in self._runtime.event_store.list_distill_candidates(now.isoformat()):
            text = _candidate_text(str(row["raw"]))
            if (
                any(word in text for word in _CONFLICT_WORDS)
                or _has_system_meta(text)
                or _noise_shape(text, relax_deictic=True)
            ):
                continue
            if row["importance"] >= threshold:
                reason = "importance"
            elif any(word in text for word in _EMOTION_WORDS + _RELATION_WORDS):
                reason = "emotion"
            elif str(row["topic"] or "") in _DISTILL_TOPICS:
                reason = "topic"
            else:
                continue
            yield row, text, reason

    def distill(self, now: Optional[datetime] = None) -> dict:
        runtime = self._runtime
        if not runtime.sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        now = now or datetime.now().astimezone()
        store = runtime.event_store
        items = []
        reasons: Dict[str, int] = {}
        candidate_count = 0
        for group in (False, True):
            remaining = self._remaining_distill_writes(now)
            if not remaining or "auxiliary_unavailable" in reasons:
                continue
            target = len(items) + remaining
            candidates = (
                store.list_distill_candidates(
                    now.isoformat(), group_owners=runtime.group_maintenance_owners()
                )
                if group
                else (row for row, _, _ in self._distill_candidates(now))
            )
            for row in candidates:
                candidate_count += 1
                event_id = int(row["id"])
                if group:
                    current = store.get_distillable_event(event_id, now.isoformat())
                    model = runtime.runtime_llm() if current is not None else None
                    review = {}
                    if current is None:
                        reason, summary = "write_failed", ""
                    elif model is None:
                        logger.warning(
                            "sanae_mem: group distillation model unavailable"
                        )
                        reason, summary = "auxiliary_unavailable", ""
                    else:
                        row = current
                        runtime.resident.note_candidate_call(now)
                        summary, reason = group_ingest.summarize_group_event(
                            row,
                            persona_name=runtime.settings.persona.name,
                            model=model,
                            parse_json=parse_aux_json,
                        )
                        if reason == "empty_text":
                            reason = "group_summary_missing"
                    version = row["event_version"] if not reason else None
                else:
                    review = runtime.resident.review_promotion_candidate(
                        event_id, now, maintenance=True
                    )
                    proposal = review if "resident_available" in review else {}
                    summary = _strip_source_provenance(str(proposal.get("text") or ""))
                    if proposal.get("reason") == "review_storage_failed":
                        reason = "review_storage_failed"
                    elif not review.get("parsed"):
                        reason = str(
                            review.get("review_skip_reason")
                            or proposal.get("reason")
                            or "parse_failed"
                        )
                        if reason == "candidate_parse_failed":
                            reason = "parse_failed"
                    else:
                        reason = "" if summary else "empty_text"
                    version = review["event_version"] if not reason else None

                if not reason and not self.distill_promote(
                    event_id, summary, now, event_version=version
                ):
                    reason = "write_failed"
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
                    if reason == "auxiliary_unavailable" or (
                        not group and reason == "resident_unavailable"
                    ):
                        break
                    continue
                items.append(
                    {
                        "id": event_id,
                        "text": summary,
                        "topic": str(row["topic"] or "") if group else row["topic"],
                        "importance": float(row["importance"] or 0)
                        if group
                        else row["importance"],
                        "candidate_action": "summary"
                        if group
                        else review.get("action"),
                        "candidate_duty": "group"
                        if group
                        else review.get("target", ""),
                        "review_sha256": review.get("review_sha256", ""),
                        "context_truncated": review.get("context_truncated", False),
                        "resident_available": review.get("resident_available", False),
                        "event_chars": len(str(row["raw"] or "")),
                        "source_kind": "group" if group else "unknown",
                    }
                )
                if len(items) >= target:
                    break

        result = {
            "items": items,
            "cap": runtime.settings.distill_daily_cap,
            "candidates": candidate_count,
            "zero_output_reasons": reasons,
        }

        def record(status: dict) -> dict:
            status["last_distill_result"] = {
                "candidates": candidate_count,
                "written": len(items),
                "zero_output_reasons": reasons,
            }
            return status

        runtime.status_store.mutate(record)
        return result

    def distill_promote(
        self,
        event_id: int,
        text: str,
        now: Optional[datetime] = None,
        *,
        event_version: str | None = None,
    ) -> bool:
        if not self._runtime.sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        now = now or datetime.now().astimezone()
        distilled = re.sub(r"\s+", " ", text).strip()[:120]
        if not distilled:
            return False
        vector = _embed(distilled, data_dir=self._runtime.data_dir)
        with self._runtime.sqlite.transaction():
            if not self._remaining_distill_writes(now):
                return False
            row = self._runtime.event_store.promote_distilled_event(
                int(event_id),
                distilled,
                event_keywords(distilled),
                _pack_vector(vector),
                now.isoformat(),
                event_version=event_version,
            )
        if row is None:
            return False
        self._runtime.event_store.upsert_vector(
            int(event_id),
            distilled,
            str(row["topic"] or ""),
            float(row["importance"]),
            str(row["ts"]),
            vector,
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
        if not self._runtime.sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        now = now or datetime.now().astimezone()
        events = self._runtime.event_store
        expired = events.expire_to_review(now.isoformat())
        review_days = self._runtime.settings.expiry_review_days
        forgotten = events.purge_expiring(now, review_days, _WRITE_IMPORTANCE_FLOOR)
        curve = events.collapse_forgetting_curve(now)
        forgotten += events.purge_expiring(
            now, review_days, _WRITE_IMPORTANCE_FLOOR, natural=True
        )

        cutoff = (now - timedelta(hours=24)).isoformat()
        rows = self._runtime.event_store.recent_merge_rows(cutoff)
        groups: Dict[tuple, List[sqlite3.Row]] = {}
        for row in rows:
            if row["keywords"]:
                groups.setdefault(
                    (
                        row["owner_key"],
                        row["keywords"],
                        source_identity(row["source_context"]),
                        row["experience_subject"],
                        row["fact_subject"],
                        row["involved_owner_keys"],
                    ),
                    [],
                ).append(row)
        merged = 0
        merge_groups_skipped = 0
        for group in groups.values():
            if len(group) < 2 or any(row["grounded"] for row in group):
                continue
            protected = [
                row for row in group if str(row["tier"] or "") in _PROTECTED_MERGE_TIERS
            ]
            if len(protected) >= 2:
                merge_groups_skipped += 1
                continue
            if protected:
                survivor = protected[0]
            else:
                survivor = max(
                    group, key=lambda row: (float(row["importance"]), int(row["id"]))
                )
            duplicates = [
                int(row["id"]) for row in group if int(row["id"]) != int(survivor["id"])
            ]
            merged += self._runtime.event_store.merge_duplicate_events(
                int(survivor["id"]),
                duplicates,
                max(float(row["importance"]) for row in group),
                max(float(row["confidence"]) for row in group),
                now.isoformat(),
            )

        distill_candidates = [
            {
                "id": row["id"],
                "raw": row["raw"],
                "text": text,
                "ts": str(row["ts"] or ""),
                "session_id": str(row["session_id"] or ""),
                "source_kind": "unknown",
                "importance": float(row["importance"]),
                "topic": str(row["topic"] or ""),
                "reason": reason,
            }
            for row, text, reason in islice(
                self._distill_candidates(now), self._remaining_distill_writes(now)
            )
        ]
        resident = self._runtime.resident.cold_candidates(now)
        cold_entries = resident.candidates
        resident_demoted = 0
        resident_demote_skipped: Counter[str] = Counter()
        resident_demote_errors: Counter[str] = Counter(
            [resident.error] if resident.error else []
        )
        if demote_cold:
            for candidate in cold_entries:
                try:
                    outcome = self._runtime.resident.demote_resident_outcome(
                        candidate.target,
                        candidate.entry,
                        now=now,
                        require_cold=True,
                        expected_entry_hash=candidate.entry_sha256,
                    )
                except (OSError, sqlite3.Error, ViveMindError) as exc:
                    error = type(exc).__name__
                    logger.warning(
                        "sanae_mem: resident cold demotion raised (%s)", error
                    )
                    resident_demote_errors[error] += 1
                    continue
                if outcome.demoted:
                    resident_demoted += 1
                    if not outcome.ok:
                        resident_demote_errors[outcome.reason] += 1
                elif (
                    outcome.reason in _RESIDENT_SKIP_REASONS | _RESIDENT_BLOCKED_REASONS
                ):
                    resident_demote_skipped[outcome.reason] += 1
                    if outcome.reason in _RESIDENT_BLOCKED_REASONS:
                        break
                else:
                    resident_demote_errors[outcome.reason] += 1
            if resident_demote_errors:
                logger.warning(
                    "sanae_mem: resident cold demotion errors (%s)",
                    sorted(resident_demote_errors),
                )
        resident_capacity = (
            self._runtime.resident.cold_candidates(now).capacity
            if resident_demoted > 0
            else resident.capacity
        )
        public_cold_entries = [candidate.to_public_dict() for candidate in cold_entries]

        impression_decayed = 0
        impression_decay_error = ""
        if demote_cold:
            try:
                batch = decay_stale_impressions_batch(
                    self._runtime.data_dir,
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

        status = self._runtime.status_store.read()
        today = now.date().isoformat()
        decayed = 0
        importance_decayed = 0
        if status.get("last_compactor_date") != today:
            self._runtime.read_gate.daily_rollover(today)
            old_cutoff = (
                now - timedelta(days=_CONFIDENCE_DECAY_AFTER_DAYS)
            ).isoformat()
            decayed = self._runtime.event_store.decay_confidence(
                old_cutoff, 0.9, 0.1, now.isoformat()
            )
            importance_decayed = self._runtime.event_store.decay_expiring_importance(
                self._runtime.settings.expiring_importance_decay,
                self._runtime.settings.expiring_importance_floor,
                now.isoformat(),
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
            "resident_demote_skipped": dict(resident_demote_skipped),
            "resident_demote_errors": dict(resident_demote_errors),
            "impression_recent_decayed": impression_decayed,
        }
        if impression_decay_error:
            result["impression_decay_error"] = impression_decay_error

        def record_compaction(status: dict) -> dict:
            self._runtime.status_store.roll_date(status, today)
            prior_runs = int(status.get("daily_compactor_runs", 0))
            status["last_compactor"] = result
            status["last_compactor_date"] = today
            status["last_compactor_at"] = now.isoformat()
            status["daily_compactor_runs"] = prior_runs + 1
            return status

        self._runtime.status_store.mutate(record_compaction)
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
                status["distill_errors_today"] = (
                    int(status.get("distill_errors_today", 0)) + 1
                )
                status["last_distill_error_at"] = now.isoformat()
                status["last_distill_error"] = distill_error
                return status

            if distill_error:
                logger.warning(
                    "sanae_mem: compact distill failed (%s)",
                    distill_error.split(":", 1)[0],
                )
            self._runtime.status_store.mutate(record_distillation)
        nightly_promotion_error = ""
        if promote_reviewed:
            owner = self._runtime.owner_key or self._runtime.daily_owner_key
            if owner:
                promo = self._runtime.memory_axis.promote_nightly_reviewed(
                    owner_key=owner, now=now
                )
                promoted_count = len(promo.get("promoted_ids") or ())
                result["nightly_reviewed_promoted"] = promoted_count
                if not promo.get("ok"):
                    nightly_promotion_error = str(
                        promo.get("reason") or "promotion_failed"
                    )[:120]

                def record_nightly_promotion(status: dict) -> dict:
                    compactor = status.get("last_compactor")
                    if isinstance(compactor, dict):
                        compactor["nightly_reviewed_promoted"] = promoted_count
                    return status

                self._runtime.status_store.mutate(record_nightly_promotion)
        return CompactionRun(
            result,
            distill_error,
            impression_decay_error=impression_decay_error,
            nightly_promotion_error=nightly_promotion_error,
        )

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        if is_test_isolated_turn(self._runtime.session_id):
            return ""
        del messages
        now = datetime.now().astimezone()
        today = now.date().isoformat()

        def record(status: dict) -> dict:
            previous = (
                int(status.get("pre_compress_count_today", 0))
                if status.get("pre_compress_date") == today
                else 0
            )
            status["pre_compress_date"] = today
            status["last_pre_compress_at"] = now.isoformat()
            status["pre_compress_count_today"] = previous + 1
            return status

        self._runtime.status_store.mutate(record)
        return ""
