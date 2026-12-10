"""Trusted recent private speech across short-lived session provider instances."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
import logging
from pathlib import Path
import sqlite3
from threading import RLock
import time
from typing import AbstractSet, Callable, Literal, Protocol

from sanae_mem.governance.source_context import ChatScope, source_json
from sanae_mem.governance.staging_store import MemoryStagingStore, StagedEvidence, StagingWriteRefused
from sanae_mem.infra.clock import shanghai_datetime
from sanae_mem.infra.host_bridge import (
    current_chat_fields,
    is_delegated_child_turn,
    is_test_isolated_turn,
)
from sanae_mem.storage.previous_session import clean_stored_user_utterance
from sanae_mem.storage.sqlite_facade import connect_readonly

logger = logging.getLogger(__name__)
_INTERACTIVE_WRITE_ORIGINS = frozenset({"foreground", "assistant_tool"})
_WINDOW_SECONDS = 30 * 60
_MAX_TURNS = 10
_EXCLUDED_DB_DISPLAY_KINDS = (
    "cron", "heartbeat", "internal", "wake", "system",
    "reminder", "process_complete", "async_delegation_complete", "daily_carryover",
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
    timestamp: float = 0.0


_windows: OrderedDict[StagingScene, tuple[StagingTurn, ...]] = OrderedDict()
_lock = RLock()


class StagingOwnerScope(Protocol):
    session_id: str

    def home_path(self) -> Path: ...

    def private_chat_owner(self) -> str: ...

    def is_configured_private_owner(self) -> bool: ...

    def inbound_image_exclusions(
        self, session_id: str, turn_id: str,
    ) -> tuple[AbstractSet[int], AbstractSet[str]]: ...


class SourceRecordFactory(Protocol):
    def __call__(self, *, maintainer: bool, scope: ChatScope) -> dict[str, str] | None: ...


class StagingWindow:
    def __init__(
        self, store: MemoryStagingStore, scope: StagingOwnerScope,
        current_scope: Callable[[], ChatScope], current_source: SourceRecordFactory,
    ) -> None:
        self._store = store
        self._scope = scope
        self._current_scope = current_scope
        self._current_source = current_source

    def append(
        self, *, note: str, target_hint: Literal["user", "memory"],
        session_id: str = "", turn_id: str = "",
    ) -> int:
        return append_staged_note(
            self._store, note=note, target_hint=target_hint,
            owner_key=self._scope.private_chat_owner(),
            configured_owner=self._scope.is_configured_private_owner(),
            provider_session_id=self._scope.session_id,
            session_id=session_id, turn_id=turn_id, home=self._scope.home_path(),
            image_exclusions=self._scope.inbound_image_exclusions,
            current_scope=self._current_scope,
        )

    def capture(
        self, *, text: str | None, session_id: str, turn_id: str, scope: ChatScope,
    ) -> None:
        capture_authored_turn(
            home=self._scope.home_path(), owner_key=self._scope.private_chat_owner(),
            configured_owner=self._scope.is_configured_private_owner(),
            provider_session_id=self._scope.session_id,
            text=text, session_id=session_id, turn_id=turn_id, scope=scope,
            current_source=self._current_source,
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


def _prune_window(turns: tuple[StagingTurn, ...], *, cutoff: float) -> tuple[StagingTurn, ...]:
    kept = [
        item for item in turns
        if item.timestamp <= 0 or item.timestamp >= cutoff
    ]
    return tuple(kept[-_MAX_TURNS:])


def _recover_recent_turns_from_db(
    scene: StagingScene,
    *,
    cutoff: float,
    until: float,
    exclude_message_ids: frozenset[str],
    profile: str,
    chat_type: str,
    chat_id: str,
) -> tuple[StagingTurn, ...]:
    state_db = scene.home / "state.db"
    if not state_db.is_file() or not scene.owner_key or not scene.platform or not scene.author_id:
        return ()
    if not scene.session_key and not scene.session_id:
        return ()
    excluded_placeholders = ", ".join("?" for _ in _EXCLUDED_DB_DISPLAY_KINDS)
    session_filter = (
        "s.session_key = ? AND LOWER(COALESCE(s.source, '')) = ?"
        if scene.session_key
        else "s.id = ?"
    )
    session_params: tuple[object, ...] = (
        (scene.session_key, scene.platform.lower()) if scene.session_key else (scene.session_id,)
    )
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
                   AND {session_filter}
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
                (*session_params, *_EXCLUDED_DB_DISPLAY_KINDS, cutoff, until, _MAX_TURNS * 3),
            ).fetchall()
    except (sqlite3.Error, OSError) as exc:
        logger.warning("sanae_mem: staging window state.db recovery failed (%s)", type(exc).__name__)
        return ()
    recovered: list[StagingTurn] = []
    seen_ids = set(exclude_message_ids)
    for row in rows:
        msg_id = str(row["platform_message_id"] or "").strip() or f"db-msg:{int(row['id'])}"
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
            source_context=source_json({
                "kind": "maintainer",
                "author_id": scene.author_id,
                "platform": scene.platform,
                "ref": msg_id,
                "time": occurred_at,
                "certainty": "verified",
                "visibility": "private",
                "scope_id": scene.scope_id,
                "profile": profile or "default",
                "occurred_at": occurred_at,
                "session_key": scene.session_key,
                "chat_id": chat_id,
                "chat_type": chat_type or "dm",
            }),
        )
        recovered.append(StagingTurn(f"db:{int(row['id'])}", msg_id, item, timestamp=ts))
        if len(recovered) >= _MAX_TURNS:
            break
    recovered.reverse()
    return tuple(recovered)


def capture_staging_turn(scene: StagingScene, turn: StagingTurn, *, now: float | None = None) -> None:
    ts = turn.timestamp if turn.timestamp > 0 else (now if now is not None else time.time())
    stamped = replace(turn, timestamp=ts)
    cutoff = ts - _WINDOW_SECONDS
    with _lock:
        previous = tuple(item for item in _windows.get(scene, ()) if item.message_id != stamped.message_id)
        _windows[scene] = _prune_window((*previous, stamped), cutoff=cutoff)
        _windows.move_to_end(scene)
        if len(_windows) > 64:
            _windows.popitem(last=False)


def staging_window(
    scene: StagingScene,
    *,
    now: float | None = None,
    recover_from_db: bool = True,
    scope: ChatScope | None = None,
) -> tuple[StagingTurn, ...]:
    with _lock:
        existing = _windows.get(scene, ())
    if now is not None:
        ref_ts = float(now)
    else:
        positive = [item.timestamp for item in existing if item.timestamp > 0]
        ref_ts = max(positive) if positive else time.time()
    cutoff = ref_ts - _WINDOW_SECONDS
    in_memory = _prune_window(existing, cutoff=cutoff)
    if recover_from_db and not is_test_isolated_turn(scene.session_id) and scene.session_key:
        recovered = _recover_recent_turns_from_db(
            scene,
            cutoff=cutoff,
            until=ref_ts + 60.0,
            exclude_message_ids=frozenset(item.message_id for item in in_memory if item.message_id),
            profile=scope.profile if scope is not None else "",
            chat_type=scope.chat_type if scope is not None else "dm",
            chat_id=scope.chat_id if scope is not None else "",
        )
        if recovered:
            merged = _prune_window((*recovered, *in_memory), cutoff=cutoff)
            with _lock:
                _windows[scene] = merged
                _windows.move_to_end(scene)
                if len(_windows) > 64:
                    _windows.popitem(last=False)
            return merged
    return in_memory


def capture_authored_turn(
    *, home: Path, owner_key: str, configured_owner: bool, provider_session_id: str,
    text: str | None, session_id: str, turn_id: str, scope: ChatScope,
    current_source: SourceRecordFactory,
) -> None:
    envelope = current_chat_fields()
    if (
        text is None or not turn_id or session_id != provider_session_id or not scope.session_key
        or envelope is None or envelope.write_origin not in _INTERACTIVE_WRITE_ORIGINS
        or envelope.is_delegated_child or not configured_owner
        or is_test_isolated_turn(session_id)
    ):
        return
    record = current_source(maintainer=True, scope=scope)
    if record is None or not record.get("ref"):
        return
    item = StagedEvidence(
        text=text, owner_key=owner_key,
        source_context=source_json({
            **record, "session_key": scope.session_key, "chat_id": scope.chat_id,
            "chat_type": scope.chat_type,
        }),
    ) if text.strip() else None
    ts = _parse_occurred_at_ts(scope.occurred_at)
    capture_staging_turn(_scene(home, owner_key, scope), StagingTurn(turn_id, scope.message_id, item, timestamp=ts))


def append_staged_note(
    store: MemoryStagingStore, *, note: str, target_hint: Literal["user", "memory"],
    owner_key: str, configured_owner: bool, provider_session_id: str,
    session_id: str, turn_id: str, home: Path,
    image_exclusions: Callable[[str, str], tuple[AbstractSet[int], AbstractSet[str]]],
    current_scope: Callable[[], ChatScope],
) -> int:
    """Validate the interactive turn and persist its recent verified evidence window."""
    envelope = current_chat_fields()
    active_session = session_id or provider_session_id
    if not owner_key or not configured_owner:
        raise StagingWriteRefused("verified_owner_required")
    if is_delegated_child_turn() or is_test_isolated_turn(active_session):
        raise StagingWriteRefused("isolated_turn")
    if envelope is None or envelope.write_origin not in _INTERACTIVE_WRITE_ORIGINS:
        raise StagingWriteRefused("foreground_context_required")
    if active_session != provider_session_id or active_session != envelope.session_id:
        raise StagingWriteRefused("session_mismatch")
    scope = current_scope()
    now_ts = _parse_occurred_at_ts(scope.occurred_at) if scope.occurred_at else None
    turns = staging_window(_scene(home, owner_key, scope), now=now_ts, scope=scope)
    if not turns or not scope.message_id or turns[-1].message_id != scope.message_id:
        raise StagingWriteRefused("authored_turn_unavailable")
    current = turns[-1]
    if turn_id and turn_id != current.turn_id:
        raise StagingWriteRefused("turn_mismatch")
    evidence = tuple(turn.evidence for turn in turns if turn.evidence is not None)
    image_records, _ = image_exclusions(active_session, current.turn_id)
    if image_records and evidence and current.evidence is not None:
        evidence = (*evidence[:-1], replace(evidence[-1], image_record_ids=tuple(sorted(image_records))))
    return store.append(
        note=note, owner_key=owner_key, session_id=active_session, turn_id=current.turn_id,
        evidence=evidence, target_hint=target_hint,
    )


def _scene(home: Path, owner_key: str, scope: ChatScope) -> StagingScene:
    return StagingScene(
        home.resolve(), owner_key, scope.session_id, scope.session_key,
        scope.platform, scope.scope_id, scope.actor_alt or scope.actor,
    )
