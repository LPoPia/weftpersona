from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Callable, List, Optional

from ..cognitive.daily_context import strip_self_rule_and_design_intent
from ..governance import memory_evidence as ms
from ..governance.shared_memory import (
    SHARED_VIEW_STATUS_COMPONENT,
    project_shared_view,
    should_project,
)
from ..governance.source_context import (
    ChatIdentity,
    current_source_record,
    self_attribution,
    source_identity,
    source_json,
)
from ..governance.turn_authority import TurnAuthority
from ..infra.textutil import (
    _APPRAISE_CONFLICT_WORDS,
    _APPRAISE_NEGATIVE_WORDS,
    _APPRAISE_POSITIVE_WORDS,
    _APPRAISE_STRONG_AFFECT_WORDS,
    _COMMAND_PREFIXES,
    _DEFAULT_EVENT_TTL_DAYS,
    _DUPLICATE_IMPORTANCE_INCREMENT,
    _EMOTION_WORDS,
    _IMPORTANCE_CEILING,
    _IMPORTANT_WORDS,
    _RELATION_WORDS,
    _SCHEDULE_TTL_DAYS,
    _SCHEDULE_WORDS,
    _TECH_WORDS,
    _TRUST_WORDS,
    _WRITE_IMPORTANCE_FLOOR,
    _embed,
    _fingerprint,
    _has_system_meta,
    _noise_shape,
    _pack_vector,
    event_keywords,
    event_topic,
)
from ..storage.event_store import (
    CURVE_BASE_DAYS,
    HISTORICAL_LIMIT_NOTICE,
    SUMMARY_SOURCE_HISTORICAL,
    SUMMARY_SOURCE_ORIGINAL,
    bounded_half_life,
    initial_half_life,
)

if TYPE_CHECKING:
    from ..governance.group_scope import GroupAccess
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)


def appraise_clause(text: str) -> dict[str, int]:
    def level(groups: Mapping[int, tuple[str, ...]]) -> int:
        return max(
            (
                value
                for value, words in groups.items()
                if any(word in text for word in words)
            ),
            default=0,
        )

    conflict = level(_APPRAISE_CONFLICT_WORDS)

    has_negative = any(word in text for word in _APPRAISE_NEGATIVE_WORDS)
    has_positive = any(word in text for word in _APPRAISE_POSITIVE_WORDS)
    affect = 2 if has_positive else 1 if has_negative else 0
    if affect and (
        any(word in text for word in _APPRAISE_STRONG_AFFECT_WORDS)
        or re.search(r"[！!？?]{2,}", text)
    ):
        affect = 3

    return {
        "a_conflict": conflict,
        "affect": affect,
    }


def event_time_anchor(now: datetime) -> str:
    hour = now.hour
    period = (
        "凌晨"
        if hour < 6
        else "早上"
        if hour < 9
        else "上午"
        if hour < 12
        else "下午"
        if hour < 18
        else "晚上"
    )
    return f"{now:%Y-%m-%d %H:%M}|今天{period}"


class Ingest:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    def record_private_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        current_message: dict[str, object] | None,
        platform: str,
        author_id: str,
        access: TurnAuthority,
        delivered_at: float | None = None,
    ) -> list[int]:
        chat = access.scope.chat
        owner = access.write_owner
        session_id = access.scope.session_id
        if not owner or chat.platform != self._runtime.platform:
            return []
        maintainer = access.scene == "private_maintainer"
        evidence = (
            ms.capture_private_turn(
                user_text,
                current_message=current_message,
                session_id=session_id,
                platform=platform,
                author_id=author_id,
                scope=chat,
                identity=ChatIdentity(private_owner_key=owner, maintainer=maintainer),
            )
            if access.can_stage_user
            else None
        )
        turn_source = (
            evidence.source_context
            if evidence is not None
            else current_source_record(maintainer=maintainer, scope=chat)
        )
        touch_resident = turn_source is None or turn_source.get("kind") == "maintainer"
        if touch_resident:
            self._runtime.status_store.record_user_active()
        event_ids: list[int] = []
        text = str(user_text or "").strip()
        for candidate in self._candidate_clauses(text):
            if not self._is_candidate(candidate):
                continue
            self._write_sample(candidate)
            event_id = self._sync_candidate(
                candidate,
                session_id,
                appraise_clause(candidate),
                owner_key=owner,
                source_evidence=evidence,
                source_context=turn_source,
            )
            if isinstance(event_id, int) and not isinstance(event_id, bool):
                event_ids.append(event_id)
        self.project_shared_views(event_ids, owner)
        if touch_resident:
            delivered = (
                None
                if delivered_at is None
                else datetime.fromtimestamp(delivered_at).astimezone()
            )
            self._runtime.resident.update_touch(
                text, assistant_text, session_id=session_id, now=delivered
            )
        return event_ids

    def _write_sample(self, text: str) -> None:
        date = datetime.now().astimezone().date().isoformat()
        path = self._runtime.data_dir / "sample.log"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            lines = []
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("sanae_mem: sample log read failed (%s)", type(exc).__name__)
            return
        if sum(1 for line in lines if line.startswith(date)) < 3:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(f"{date}\t{text[:80]}\n")

    def project_shared_views(self, event_ids: List[int], owner_key: str) -> None:
        owner = str(owner_key or "")
        if not owner or not event_ids or not self._runtime.sqlite.is_open:
            return
        llm = self._runtime.runtime_llm()
        attempted = 0
        failed = 0
        for event_id in sorted(
            {
                int(item)
                for item in event_ids
                if isinstance(item, int) and not isinstance(item, bool)
            }
        ):
            row = self._runtime.sqlite.fetchone(
                "SELECT raw, summary, shared_view, experience_subject, "
                "fact_subject, read_scope FROM events "
                "WHERE id=? AND owner_key=? AND blacklist=0",
                (event_id, owner),
            )
            if row is None:
                continue
            if not should_project(
                owner_key=owner,
                experience_subject=str(row["experience_subject"] or ""),
                fact_subject=str(row["fact_subject"] or ""),
                read_scope=row["read_scope"],
            ):
                continue
            text = re.sub(r"^\[[^\]]+\]\s*", "", str(row["raw"] or "")).strip()
            text = text or str(row["summary"] or "").strip()
            if not text:
                continue
            attempted += 1
            projection = project_shared_view(llm, text)
            if not projection.ok:
                failed += 1
                self._record_shared_view_failure(projection.error)
                continue
            if projection.view != str(row["shared_view"] or ""):
                self._runtime.event_store.set_shared_view(
                    event_id, owner, projection.view, evidence=row
                )
        if attempted and not failed:
            self._clear_shared_view_failure()

    def _shared_view_status(self) -> dict:
        components = self._runtime.status_store.read().get("components")
        current = (
            components.get(SHARED_VIEW_STATUS_COMPONENT)
            if isinstance(components, dict)
            else None
        )
        return current if isinstance(current, dict) else {}

    def _record_shared_view_failure(self, error: str) -> None:
        count = self._shared_view_status().get("failures")
        self._runtime.status_store.write_maintenance(
            SHARED_VIEW_STATUS_COMPONENT,
            ok=False,
            stage="projection",
            error=error,
            details={"failures": (count if type(count) is int else 0) + 1},
        )

    def _clear_shared_view_failure(self) -> None:
        current = self._shared_view_status()
        if current.get("ok") is not False:
            return
        count = current.get("failures")
        self._runtime.status_store.write_maintenance(
            SHARED_VIEW_STATUS_COMPONENT,
            ok=True,
            stage="projection",
            details={"failures": count if type(count) is int else 0},
        )

    def _is_candidate(self, text: str) -> bool:
        length = len(text)
        if length < 8 or length > 80:
            return False
        if any(text.startswith(prefix) for prefix in _COMMAND_PREFIXES):
            return False
        if _has_system_meta(text):
            return False
        from ..cognitive.daily_context import _DESIGN_INTENT_CLAUSE

        if _DESIGN_INTENT_CLAUSE.search(text):
            return False
        if _noise_shape(text):
            return False
        has_signal = any(
            word in text for word in _TRUST_WORDS + _EMOTION_WORDS + _RELATION_WORDS
        )
        if any(word in text for word in _TECH_WORDS) and not has_signal:
            return False
        return True

    def _importance(self, text: str) -> float:
        score = 0.2
        if any(word in text for word in _TRUST_WORDS) or any(
            word in text for word in _EMOTION_WORDS
        ):
            score += 0.3
        if any(word in text for word in _IMPORTANT_WORDS) or any(
            word in text for word in ("答应", "履行", "按时完成", "按时交付")
        ):
            score += 0.4
        if any(word in text for word in _RELATION_WORDS):
            score += 0.4
        return min(_IMPORTANCE_CEILING, score)

    def _candidate_clauses(self, text: str) -> List[str]:
        normalized = re.sub(r"[\t\r ]+", " ", text).strip()
        if not normalized:
            return []
        from ..cognitive.daily_context import _DESIGN_INTENT_CLAUSE

        sentences = (
            [normalized]
            if len(normalized) <= 80
            else [
                part.strip()
                for part in re.split(r"[。！？!?\n]+", normalized)
                if part.strip()
            ]
        )
        out: List[str] = []
        for sent in sentences:
            if _DESIGN_INTENT_CLAUSE.search(sent):
                sub = [
                    p.strip()
                    for p in re.split(r"[，,；;]+", sent)
                    if p.strip() and not _DESIGN_INTENT_CLAUSE.search(p)
                ]
                out.extend(sub)
            else:
                out.append(sent)
        return out

    def _sync_candidate(
        self,
        text: str,
        session_id: str,
        appraisal: dict,
        owner_key: str = "",
        source_evidence: ms.UserEvidence | None = None,
        source_context: Optional[Mapping[str, object]] = None,
    ) -> Optional[int]:
        fact_subject = f"owner:{owner_key}" if owner_key else ""
        subject, fact, involved, scope = self_attribution(
            owner_key, fact_subject=fact_subject
        )
        return self.write_event(
            text,
            session_id,
            importance=None,
            ttl_days=None,
            appraisal=appraisal,
            owner_key=owner_key,
            source="auto",
            source_evidence=source_evidence,
            source_context=source_context,
            experience_subject=subject,
            fact_subject=fact,
            involved_owner_keys=involved,
            read_scope=scope,
        )

    def _ttl_days_for(self, text: str, ttl_days: Any = None) -> int:
        topic = event_topic(text)
        if any(word in text for word in _SCHEDULE_WORDS):
            default_days = _SCHEDULE_TTL_DAYS
        elif topic in {"情绪", "关系"}:
            default_days = self._runtime.settings.emotion_ttl_days
        else:
            default_days = _DEFAULT_EVENT_TTL_DAYS
        if ttl_days is None:
            return default_days
        try:
            requested = int(ttl_days)
        except (TypeError, ValueError):
            return default_days
        return max(1, min(requested, default_days))

    def curve_base_days(self, text: str) -> float:
        if any(word in text for word in _SCHEDULE_WORDS):
            return float(_SCHEDULE_TTL_DAYS)
        if event_topic(text) in {"情绪", "关系"}:
            return float(self._runtime.settings.emotion_ttl_days)
        return CURVE_BASE_DAYS

    def _curve_write_timing(
        self,
        text: str,
        now: datetime,
        importance: float,
        appraisal: Optional[dict],
        ttl_days: Any = None,
        ttl_days_exact: Optional[int] = None,
    ) -> tuple[datetime, str, float]:
        affect = int((appraisal or {}).get("affect", 0))
        requested: Optional[int]
        try:
            requested = None if ttl_days is None else int(ttl_days)
        except (TypeError, ValueError):
            requested = None
        if ttl_days_exact is not None:
            days, explicit = int(ttl_days_exact), True
        else:
            days, explicit = self._ttl_days_for(text, requested), requested is not None
        if explicit:
            half_life = bounded_half_life(float(days), "short")
        else:
            half_life = bounded_half_life(
                initial_half_life(self.curve_base_days(text), importance, affect),
                "short",
            )
        expire = now + timedelta(days=days)
        return expire, "" if explicit else expire.isoformat(), half_life

    def tool_add(
        self, args: Mapping[str, object], *, access: TurnAuthority
    ) -> dict[str, object]:
        content = str(args.get("content") or "").strip()
        if not content:
            raise ValueError("content is required")
        content = strip_self_rule_and_design_intent(content)
        if not content:
            return {"id": None, "stored": False, "reason": "self_rule_or_meta_filtered"}
        session_id = access.scope.session_id
        requested = args.get("importance")
        importance = 0.7 if requested is None else requested
        if access.public_interaction:
            raise PermissionError("group chat cannot write memories in-turn")
        write_owner = self._runtime.owner_key
        if not access.local_maintenance and (
            write_owner != access.write_owner
            or not write_owner
            or access.scope.chat.session_id != session_id
            or self._runtime.session_id != session_id
        ):
            raise PermissionError("memory write requires the active private owner")
        subject, fact, involved, scope = self_attribution(write_owner)
        event_id = self.write_event(
            content,
            session_id,
            importance=importance,
            ttl_days=args.get("ttl_days"),
            appraisal=None,
            owner_key=write_owner,
            source="explicit",
            source_context=current_source_record(
                maintainer=access.scene == "private_maintainer",
                scope=access.scope.chat,
            ),
            experience_subject=subject,
            fact_subject=fact,
            involved_owner_keys=involved,
            read_scope=scope,
        )
        if event_id is not None:
            self.project_shared_views([event_id], write_owner)
        return {
            "id": event_id,
            "stored": event_id is not None,
            "reason": "stored" if event_id is not None else "duplicate_below_floor",
        }

    def write_event(
        self,
        text: str,
        session_id: str,
        *,
        importance: Any = None,
        ttl_days: Any = None,
        ttl_days_exact: Optional[int] = None,
        appraisal: Optional[dict] = None,
        owner_key: str = "",
        source: str = "auto",
        source_evidence: ms.UserEvidence | None = None,
        source_context: Optional[Mapping[str, object]] = None,
        experience_subject: str = "",
        fact_subject: str = "",
        involved_owner_keys: str = "",
        read_scope: str = "",
        fulfillment_commitment_id: Optional[int] = None,
        defer_post_commit: Optional[List[Callable[[], None]]] = None,
    ) -> Optional[int]:
        assert self._runtime.sqlite.is_open
        original = str(text or "").strip()
        body = re.sub(r"\s+", " ", original).strip()
        if not body:
            return None
        source_record_json = source_json(source_context)
        if importance is None:
            score = self._importance(body)
        else:
            try:
                score = float(importance)
            except (TypeError, ValueError):
                score = self._importance(body)
        score = max(0.0, min(_IMPORTANCE_CEILING, score))
        if source == "assistant_statement":
            score = max(score, _WRITE_IMPORTANCE_FLOOR)
        now = datetime.now().astimezone()
        keywords = event_keywords(body)
        snapshot_json = ""
        snapshot_sha = ""
        if (
            source == "auto"
            and source_evidence is not None
            and source_evidence.source_messages
            and ms.qualify_user_text(original, source_evidence).allowed
        ):
            snapshot_json = json.dumps(
                ms.snapshot_source_evidence(source_evidence),
                ensure_ascii=False,
                sort_keys=True,
            )
            snapshot_sha = hashlib.sha256(snapshot_json.encode("utf-8")).hexdigest()
        below_floor = score < _WRITE_IMPORTANCE_FLOOR
        topic = event_topic(body)
        ttl, curve_ttl, half_life = self._curve_write_timing(
            body, now, score, appraisal, ttl_days, ttl_days_exact
        )
        precomputed_vector = (
            _embed(original, data_dir=self._runtime.data_dir)
            if (not below_floor or source == "explicit")
            else None
        )
        post_commit: list[Callable[[], None]] = []
        store = self._runtime.event_store
        observed_at = now.isoformat()
        with self._runtime.sqlite.transaction() as conn:
            group = self._runtime.group_access(conn)
            duplicate = (
                None
                if fulfillment_commitment_id is not None
                else self._find_duplicate(
                    conn,
                    keywords,
                    session_id,
                    now,
                    source_record_json,
                    group=group,
                    owner_key=owner_key,
                    body=body,
                    experience_subject=experience_subject,
                    fact_subject=fact_subject,
                    involved_owner_keys=involved_owner_keys,
                    read_scope=read_scope,
                )
            )
            if duplicate:
                is_expiring = duplicate["expired_at"] is not None
                bumped = (
                    score
                    if importance is not None
                    else min(
                        _IMPORTANCE_CEILING, score + _DUPLICATE_IMPORTANCE_INCREMENT
                    )
                )
                if bumped < _WRITE_IMPORTANCE_FLOOR and not is_expiring:
                    return None
                bumped = min(
                    _IMPORTANCE_CEILING,
                    max(bumped, float(duplicate["importance"]) + 0.1),
                )
                ttl_days = (
                    _SCHEDULE_TTL_DAYS
                    if any(word in body for word in _SCHEDULE_WORDS)
                    else self._runtime.settings.emotion_ttl_days
                    if duplicate["topic"] in {"情绪", "关系"}
                    else _DEFAULT_EVENT_TTL_DAYS
                )
                event_id = int(duplicate["id"])
                changed = store.reinforce_ingested_event(
                    conn,
                    duplicate,
                    utterance=original,
                    body=body,
                    observed_at=observed_at,
                    importance=bumped,
                    source_snapshot=snapshot_json,
                    source_snapshot_sha256=snapshot_sha,
                    reactivate_until=(now + timedelta(days=ttl_days)).isoformat()
                    if is_expiring
                    else None,
                    now=now,
                )
                if changed is None:
                    return None
                post_commit.append(
                    lambda: self._runtime.event_store.upsert_vector(
                        event_id,
                        self.display_text(changed),
                        changed["topic"],
                        bumped,
                        changed["ts"],
                        _embed(body, data_dir=self._runtime.data_dir),
                    )
                )
            else:
                if below_floor and source != "explicit":
                    return None
                anchor = event_time_anchor(now)
                affect = (appraisal or {}) if source == "auto" else {}
                summary = body[:150]
                event_id = store.insert_event_row(
                    conn,
                    {
                        "ts": anchor,
                        "raw": f"[{anchor}] {original}",
                        "summary": summary,
                        "summary_source": SUMMARY_SOURCE_ORIGINAL,
                        "keywords": keywords,
                        "importance": score,
                        "confidence": 0.6,
                        "topic": topic,
                        "ttl_expire": ttl.isoformat(),
                        "created_at": observed_at,
                        "vec": _pack_vector(precomputed_vector),
                        "session_id": session_id,
                        "a_conflict": int(affect.get("a_conflict", 0)),
                        "affect": int(affect.get("affect", 0)),
                        "owner_key": owner_key,
                        "source_snapshot": snapshot_json,
                        "source_snapshot_sha256": snapshot_sha,
                        "source_context": source_record_json,
                        "experience_subject": experience_subject,
                        "fact_subject": fact_subject,
                        "involved_owner_keys": involved_owner_keys,
                        "read_scope": read_scope,
                        "last_active_at": observed_at,
                        "half_life_days": half_life,
                        "curve_ttl": curve_ttl,
                        "original_fingerprint": _fingerprint(body),
                    },
                    group=group,
                    utterance=original,
                    fulfillment_commitment_id=fulfillment_commitment_id,
                )
                if event_id is None:
                    return None
                if precomputed_vector is not None:
                    post_commit.append(
                        lambda: self._runtime.event_store.upsert_vector(
                            event_id,
                            summary,
                            topic,
                            score,
                            anchor,
                            precomputed_vector,
                        )
                    )
        if below_floor and not duplicate:
            post_commit.append(lambda: self._count_below_floor(now))
        else:
            post_commit.append(lambda: self._runtime.status_store.record_write(now))
        if defer_post_commit is None:
            for action in post_commit:
                action()
        else:
            defer_post_commit.extend(post_commit)
        return event_id

    def _count_below_floor(self, now: datetime) -> None:
        try:

            def record(status: dict) -> dict:
                status["events_kept_below_floor"] = (
                    int(status.get("events_kept_below_floor", 0)) + 1
                )
                status["last_below_floor_at"] = now.isoformat()
                return status

            self._runtime.status_store.mutate(record)
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            logger.warning(
                "sanae_mem: below-floor counter failed (%s)", type(exc).__name__
            )

    @staticmethod
    def display_text(row_or_item: sqlite3.Row | Mapping[str, object]) -> str:
        historical = False
        try:
            historical = (
                str(row_or_item["summary_source"] or "") == SUMMARY_SOURCE_HISTORICAL
            )
        except (IndexError, KeyError):
            historical = False
        try:
            value = row_or_item["summary"]
        except (IndexError, KeyError):
            value = None
        if value:
            return f"{HISTORICAL_LIMIT_NOTICE} {value}" if historical else str(value)
        try:
            raw = str(row_or_item["raw"])
            return f"{HISTORICAL_LIMIT_NOTICE} {raw}" if historical else raw
        except (IndexError, KeyError):
            return ""

    def _find_duplicate(
        self,
        conn: sqlite3.Connection,
        keywords: str,
        session_id: str,
        now: datetime,
        source_value: str = "",
        *,
        group: GroupAccess,
        owner_key: str = "",
        body: str = "",
        experience_subject: str = "",
        fact_subject: str = "",
        involved_owner_keys: str = "",
        read_scope: str = "",
    ):
        assert self._runtime.sqlite.is_open
        terms = set(keywords.split())
        if not terms:
            return None
        cutoff = (now - timedelta(hours=24)).isoformat()
        rows = self._runtime.event_store.find_duplicate_candidates(
            conn,
            session_id,
            cutoff,
            group=group,
            owner_key=owner_key,
            fingerprint=_fingerprint(body) if body else "",
            body=body,
            experience_subject=experience_subject,
            fact_subject=fact_subject,
            involved_owner_keys=involved_owner_keys,
            read_scope=read_scope,
        )
        wanted = source_identity(source_value)
        for row in rows:
            if source_identity(row["source_context"]) != wanted:
                continue
            other = set(row["keywords"].split())
            if len(terms & other) >= max(1, min(2, len(terms))):
                return row
        return None
