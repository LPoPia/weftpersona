"""Trusted recent private speech across short-lived session provider instances."""

from __future__ import annotations

import contextvars
import json
import logging
import sqlite3
import time
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from sanae_mem.governance.staging_review import StagingWriteRefused

from ..governance.account_binding import current_profile
from ..governance.source_context import ChatScope, current_source_record, source_json
from ..governance.staging_review import StagedEvidence
from ..governance.turn_authority import TurnAuthority
from ..infra.clock import shanghai_datetime
from ..infra.host_bridge import (
    hermes_home_scope,
    is_test_isolated_turn,
    turn_envelope_scope,
)
from ..storage.background_tasks import BackgroundTasks, submit_background_job
from ..storage.database import connect_readonly
from ..storage.previous_session import clean_stored_user_utterance

if TYPE_CHECKING:
    from ..cognitive.state.contracts import ChatDeliveryCompletion
    from .provider import Runtime

logger = logging.getLogger(__name__)
_WINDOW_SECONDS = 30 * 60
_MAX_TURNS = 10
_WORKER_SESSION = "vivemind:memory-staging"
_STAGING_TASKS = BackgroundTasks()
_EXCLUDED_DB_DISPLAY_KINDS = (
    "cron",
    "heartbeat",
    "internal",
    "wake",
    "system",
    "reminder",
    "process_complete",
    "async_delegation_complete",
    "daily_carryover",
)


@dataclass(frozen=True)
class StagingScene:
    home: Path
    owner_key: str
    session_id: str
    session_key: str
    platform: str
    scope_id: str
    author_id: str


@dataclass(frozen=True)
class StagingTurn:
    turn_id: str
    message_id: str
    evidence: StagedEvidence | None
    timestamp: float


_windows: OrderedDict[StagingScene, tuple[StagingTurn, ...]] = OrderedDict()
_lock = RLock()


def capture_authored_turn(text: str, *, turn_id: str, authority: TurnAuthority) -> None:
    scope = authority.scope.chat
    if not turn_id or not scope.session_key or not authority.can_stage_user:
        return
    owner_key = authority.write_owner
    record = current_source_record(maintainer=True, scope=scope)
    if record is None or not record.get("ref"):
        return
    evidence = (
        StagedEvidence(
            text=text,
            owner_key=owner_key,
            source_context=source_json(
                dict(
                    record,
                    session_key=scope.session_key,
                    chat_id=scope.chat_id,
                    chat_type=scope.chat_type,
                )
            ),
        )
        if text.strip()
        else None
    )
    ts = _parse_occurred_at_ts(scope.occurred_at)
    if ts <= 0:
        ts = time.time()
    scene = _scene(authority.scope.profile_home, owner_key, scope)
    with _lock:
        previous = tuple(
            turn
            for turn in _windows.get(scene, ())
            if turn.message_id != scope.message_id
        )
        _remember(
            scene,
            (*previous, StagingTurn(turn_id, scope.message_id, evidence, ts)),
            cutoff=ts - _WINDOW_SECONDS,
        )


def _parse_occurred_at_ts(raw: str) -> float:
    text = str(raw or "").strip()
    if text:
        try:
            dt = datetime.fromisoformat(text)
            return shanghai_datetime(dt).timestamp()
        except ValueError:
            pass
    return time.time()


def _prune_window(
    turns: tuple[StagingTurn, ...], *, cutoff: float
) -> tuple[StagingTurn, ...]:
    kept = [item for item in turns if item.timestamp <= 0 or item.timestamp >= cutoff]
    return tuple(kept[-_MAX_TURNS:])


def _recover_recent_turns_from_db(
    scene: StagingScene,
    *,
    cutoff: float,
    until: float,
    exclude_message_ids: frozenset[str],
    scope: ChatScope,
) -> tuple[StagingTurn, ...]:
    state_db = scene.home / "state.db"
    if (
        not state_db.is_file()
        or not scene.owner_key
        or not scene.platform
        or not scene.author_id
    ):
        return ()
    excluded_placeholders = ", ".join("?" for _ in _EXCLUDED_DB_DISPLAY_KINDS)
    try:
        with closing(connect_readonly(state_db)) as conn:
            rows = conn.execute(
                f"""
                SELECT m.id, m.content, m.timestamp, m.platform_message_id
                  FROM messages AS m
                  JOIN sessions AS s ON s.id = m.session_id
                 WHERE COALESCE(s.hidden, 0) = 0
                   AND COALESCE(s.archived, 0) = 0
                   AND s.id NOT LIKE 'T:%'
                   AND LTRIM(COALESCE(s.title, '')) NOT LIKE 'T:%'
                   AND s.session_key=? AND LOWER(COALESCE(s.source,''))=?
                   AND m.role = 'user'
                   AND COALESCE(m.active, 1) = 1
                   AND COALESCE(m._compressed_summary, 0) = 0
                   AND m.tool_call_id IS NULL
                   AND (m.tool_calls IS NULL OR m.tool_calls IN ('', '[]', 'null'))
                   AND LOWER(COALESCE(m.display_kind, '')) NOT IN ({excluded_placeholders})
                   AND m.timestamp >= ?
                   AND m.timestamp <= ?
                 ORDER BY m.timestamp DESC, m.id DESC
                 LIMIT ?
                """,
                (
                    scene.session_key,
                    scene.platform.lower(),
                    *_EXCLUDED_DB_DISPLAY_KINDS,
                    cutoff,
                    until,
                    _MAX_TURNS * 3,
                ),
            ).fetchall()
    except (sqlite3.Error, OSError) as exc:
        logger.warning(
            "sanae_mem: staging window state.db recovery failed (%s)",
            type(exc).__name__,
        )
        return ()
    recovered: list[StagingTurn] = []
    seen_ids = set(exclude_message_ids)
    for row in rows:
        msg_id = (
            str(row["platform_message_id"] or "").strip() or f"db-msg:{int(row['id'])}"
        )
        if msg_id in seen_ids:
            continue
        cleaned = clean_stored_user_utterance(row["content"])
        if not cleaned:
            continue
        ts = float(row["timestamp"])
        occurred_at = shanghai_datetime(ts).isoformat()
        seen_ids.add(msg_id)
        item = StagedEvidence(
            text=cleaned,
            owner_key=scene.owner_key,
            source_context=source_json(
                {
                    "kind": "maintainer",
                    "author_id": scene.author_id,
                    "platform": scene.platform,
                    "ref": msg_id,
                    "time": occurred_at,
                    "certainty": "verified",
                    "visibility": "private",
                    "scope_id": scene.scope_id,
                    "profile": scope.profile or "default",
                    "occurred_at": occurred_at,
                    "session_key": scene.session_key,
                    "chat_id": scope.chat_id,
                    "chat_type": scope.chat_type or "dm",
                }
            ),
        )
        recovered.append(StagingTurn("", msg_id, item, timestamp=ts))
        if len(recovered) >= _MAX_TURNS:
            break
    recovered.reverse()
    return tuple(recovered)


def _remember(
    scene: StagingScene, turns: tuple[StagingTurn, ...], *, cutoff: float
) -> tuple[StagingTurn, ...]:
    merged = _prune_window(turns, cutoff=cutoff)
    _windows[scene] = merged
    _windows.move_to_end(scene)
    if len(_windows) > 64:
        _windows.popitem(last=False)
    return merged


def _recent_turns(scene: StagingScene, scope: ChatScope) -> tuple[StagingTurn, ...]:
    with _lock:
        existing = _windows.get(scene, ())
    ref_ts = (
        _parse_occurred_at_ts(scope.occurred_at)
        if scope.occurred_at
        else max((item.timestamp for item in existing), default=time.time())
    )
    cutoff = ref_ts - _WINDOW_SECONDS
    in_memory = _prune_window(existing, cutoff=cutoff)
    if scene.session_key and not is_test_isolated_turn(scene.session_id):
        recovered = _recover_recent_turns_from_db(
            scene,
            cutoff=cutoff,
            until=ref_ts + 60.0,
            exclude_message_ids=frozenset(item.message_id for item in in_memory),
            scope=scope,
        )
        if recovered:
            with _lock:
                return _remember(scene, (*recovered, *in_memory), cutoff=cutoff)
    return in_memory


def _extract_self_note_text(note: str) -> str:
    raw = str(note or "").strip()
    if raw.startswith("{"):
        try:
            decoded = json.loads(raw)
        except ValueError:
            decoded = None
        if isinstance(decoded, dict):
            for key in ("content", "text"):
                val = decoded.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return raw


def append_staged_note(
    runtime: Runtime,
    *,
    note: str,
    target_hint: Literal["user", "memory"],
    session_id: str = "",
    turn_id: str = "",
) -> int:
    """Require target authority before collecting the corresponding evidence."""
    active_session = session_id or runtime.session_id
    authority = runtime.turn_authority(active_session, turn_id=turn_id or None)
    allowed = (
        authority.can_stage_user
        if target_hint == "user"
        else authority.can_stage_memory
    )
    if not allowed:
        raise StagingWriteRefused(authority.staging_refusal)
    owner_key = authority.write_owner
    review_ready_at = None
    if authority.cron_turn_id:
        note_text = _extract_self_note_text(note)
        if not note_text:
            raise StagingWriteRefused("empty_self_note")
        current_turn_id = turn_id.strip() or authority.cron_turn_id
        review_ready_at = time.time()
        target_hint = "memory"
        evidence = (
            StagedEvidence(
                text=note_text[:1200],
                owner_key=owner_key,
                source_context=source_json(
                    {
                        "kind": "self_activity",
                        "author_id": "self",
                        "platform": "cron",
                        "profile": current_profile(runtime.home),
                        "ref": f"free-think:{current_turn_id}:{uuid4().hex[:8]}",
                        "occurred_at": shanghai_datetime(review_ready_at).isoformat(),
                        "certainty": "verified",
                        "visibility": "private",
                        "material_kind": "raw",
                    }
                ),
            ),
        )
    else:
        scope = authority.scope.chat
        turns = _recent_turns(_scene(runtime.home, owner_key, scope), scope)
        current = turns[-1] if turns else None
        if (
            current is None
            or not scope.message_id
            or current.message_id != scope.message_id
            or not current.turn_id
        ):
            raise StagingWriteRefused("authored_turn_unavailable")
        current_turn_id = current.turn_id
        if turn_id and turn_id != current_turn_id:
            raise StagingWriteRefused("turn_mismatch")
        evidence = tuple(turn.evidence for turn in turns if turn.evidence is not None)
        image_records, _ = runtime.inbound_image_exclusions(
            authority.scope, current_turn_id
        )
        if image_records and current.evidence is not None:
            evidence = (
                *evidence[:-1],
                replace(evidence[-1], image_record_ids=tuple(sorted(image_records))),
            )
    row_id = runtime.memory_staging_store.append(
        note=note,
        owner_key=owner_key,
        session_id=active_session,
        turn_id=current_turn_id,
        evidence=evidence,
        target_hint=target_hint,
        review_ready_at=review_ready_at,
    )
    if review_ready_at is not None:
        runtime.queue_staging_review(session_id=active_session)
    return row_id


def _scene(home: Path, owner_key: str, scope: ChatScope) -> StagingScene:
    return StagingScene(
        home.resolve(),
        owner_key,
        scope.session_id,
        scope.session_key,
        scope.platform,
        scope.scope_id,
        scope.actor_alt or scope.actor,
    )


def confirm_staging_delivery(
    provider: Runtime, delivery: ChatDeliveryCompletion
) -> None:
    receipt = delivery.receipt
    owner = provider.private_chat_owner()
    if not owner or owner != provider.daily_owner_key:
        return
    if not receipt.message_id or not getattr(receipt, "incoming_message_id", ""):
        return
    if provider.memory_staging_store.confirm_delivery(
        owner_key=owner,
        session_id=receipt.session_id,
        turn_id=receipt.turn_id,
        at=receipt.delivered_at,
    ):
        provider.queue_staging_review(session_id=receipt.session_id)


def queue_staging_review(provider: Runtime, *, session_id: str) -> None:
    home, owner = provider.home, provider.daily_owner_key
    profile = current_profile(home)
    config = provider.runtime_config(home)
    runtime_llm = provider.runtime_llm()
    engine = provider.decision_engine
    confidence_floor = provider.decision_confidence_floor

    def settle() -> None:
        with (
            hermes_home_scope(home),
            turn_envelope_scope(
                platform="cron",
                session_id=_WORKER_SESSION,
                is_cron=True,
            ),
            provider.open_runtime(
                home,
                config,
                session_id=_WORKER_SESSION,
                platform="cron",
                agent_context="cron",
            ) as worker,
        ):
            worker.attach_runtime_llm(runtime_llm)
            worker.decision_engine = engine
            worker.decision_confidence_floor = confidence_floor
            if worker.memory_staging_store.drain(
                worker, owner=owner, profile=profile, now=datetime.now().astimezone()
            ):
                worker.status_store.write_maintenance(
                    "staging_router",
                    ok=True,
                    stage="settle",
                    track_recovery=True,
                    transport=True,
                )

    # The background queue inherits the caller's context. Review under a clean
    # context so a restricted wake cannot strip the isolated worker's authority.
    submit_background_job(
        _STAGING_TASKS,
        (provider.data_dir, f"{provider.daily_profile_key}:memory-staging", "private"),
        partial(contextvars.Context().run, settle),
        session_id=session_id,
    )
