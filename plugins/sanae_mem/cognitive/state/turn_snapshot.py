"""Step-3 per-turn read-only TurnStateSnapshot bounded cache & fallback builders."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from sanae_mem.cognitive.state.contracts import (
    InboundMemeMatch,
    TurnScope,
    TurnStateSnapshot,
)

if TYPE_CHECKING:
    from ...infra.status_store import ComponentFailure


DEFAULT_SNAPSHOT_CACHE_TTL_SECONDS = 86400.0
DEFAULT_SNAPSHOT_CACHE_MAX_ENTRIES = 512

SnapshotKey = tuple[str, str, str]
MemeSourceKey = tuple[Path, Path, str, str, str, str]


@dataclass(frozen=True)
class CachedTurnSnapshot:
    """Thread-safe cache payload holding a Step-3 TurnStateSnapshot and collection flags."""

    snapshot: TurnStateSnapshot
    updated_at: float
    recall_collected: bool = False
    memes_collected: bool = False
    meme_source_key: MemeSourceKey | None = None
    heart_collected: bool = False
    group_delivered: bool = False
    meme_reminder_items: tuple[tuple[str, str], ...] = ()
    meme_suppressed_ids: tuple[int, ...] = ()
    scheduled_attempt: bool = False
    scheduled_ask: bool = False
    meme_context_error: str = ""
    read_failures: tuple[ComponentFailure, ...] = ()
    query_text: str = ""
    query_ambiguous: bool = False
    group_sender_name: str = ""


@dataclass(frozen=True)
class _ActiveTurn:
    turn_id: str
    started_at: float
    has_host_id: bool


class TurnSnapshotCache:
    """Bounded TTL + LRU cache keyed by ``(resolved_profile_home, session_id, turn_id)``.

    Zero mutable per-turn fields live on provider/gate/wiring instances; all per-turn
    state flows through immutable ``TurnStateSnapshot`` values inside this lock-guarded cache.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_SNAPSHOT_CACHE_TTL_SECONDS,
        max_entries: int = DEFAULT_SNAPSHOT_CACHE_MAX_ENTRIES,
    ) -> None:
        if ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be positive")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._ttl_seconds = float(ttl_seconds)
        self._max_entries = int(max_entries)
        self._lock = threading.RLock()
        self._entries: OrderedDict[SnapshotKey, CachedTurnSnapshot] = OrderedDict()
        self._active_turns: OrderedDict[tuple[str, str], _ActiveTurn] = OrderedDict()
        self._host_meme_notes: OrderedDict[tuple[MemeSourceKey, bool], dict[str, tuple[InboundMemeMatch, ...]]] = OrderedDict()

    @staticmethod
    def _norm_home(profile_home: Path | str) -> str:
        raw = str(profile_home or "").strip()
        if not raw:
            return ""
        return str(Path(raw).resolve())

    @classmethod
    def make_key(
        cls, profile_home: Path | str, session_id: str, turn_id: str,
    ) -> SnapshotKey | None:
        home = cls._norm_home(profile_home)
        sid = str(session_id or "").strip()
        tid = str(turn_id or "").strip()
        if not home or not sid or not tid:
            return None
        return (home, sid, tid)

    def _prune_locked(self, now_ts: float) -> None:
        cutoff = now_ts - self._ttl_seconds
        for key in list(self._entries.keys()):
            if self._entries[key].updated_at < cutoff:
                self._discard_locked(key)
        while len(self._entries) > self._max_entries:
            self._discard_locked(next(iter(self._entries)))

        for scope_key in list(self._active_turns.keys()):
            if self._active_turns[scope_key].started_at < cutoff:
                self._active_turns.pop(scope_key, None)
        while len(self._active_turns) > self._max_entries:
            self._active_turns.popitem(last=False)

    def _discard_locked(self, key: SnapshotKey) -> None:
        discarded = self._entries.pop(key, None)
        if discarded is not None and discarded.meme_source_key is not None:
            source = discarded.meme_source_key
            if not any(entry.meme_source_key == source for entry in self._entries.values()):
                self._host_meme_notes.pop((source, False), None)

    def _put_locked(self, key: SnapshotKey, entry: CachedTurnSnapshot) -> None:
        query = entry.query_text.strip()
        if query:
            for other_key, other in self._entries.items():
                if other_key != key and other_key[:2] == key[:2] and other.query_text.strip() == query:
                    self._entries[other_key] = replace(other, query_ambiguous=True)
                    entry = replace(entry, query_ambiguous=True)
        self._entries[key] = entry
        self._entries.move_to_end(key)
        self._prune_locked(entry.updated_at)

    def begin_turn(
        self,
        profile_home: Path | str,
        session_id: str,
        *,
        turn_id: str = "",
        now: float | None = None,
    ) -> str:
        """Select a new active turn without dropping earlier receipt snapshots."""
        home = self._norm_home(profile_home)
        sid = str(session_id or "").strip()
        if not home or not sid:
            return str(turn_id or "").strip()
        now_ts = time.time() if now is None else float(now)
        with self._lock:
            scope_key = (home, sid)
            host_id = turn_id.strip()
            effective = host_id or str(uuid4())
            self._active_turns[scope_key] = _ActiveTurn(effective, now_ts, bool(host_id))
            self._active_turns.move_to_end(scope_key)
            self._prune_locked(now_ts)
            return effective

    def bind_host_turn(self, profile_home: Path | str, session_id: str, turn_id: str) -> None:
        """Attach an explicit pre-LLM hook ID to an anonymous turn start."""
        key = self.make_key(profile_home, session_id, turn_id)
        if key is None:
            return
        with self._lock:
            active = self._active_turns.get((key[0], key[1]))
            if active is None or not active.has_host_id:
                self.begin_turn(key[0], key[1], turn_id=key[2])

    def on_session_switch(
        self,
        profile_home: Path | str,
        old_session_id: str,
        new_session_id: str,
    ) -> None:
        home = self._norm_home(profile_home)
        if not home:
            return
        now_ts = time.time()
        with self._lock:
            for sid in {old_session_id.strip(), new_session_id.strip()} - {""}:
                scope_key = (home, sid)
                self._active_turns.pop(scope_key, None)
                for key, entry in list(self._entries.items()):
                    if key[:2] == scope_key and entry.snapshot.scope.scene in {
                        "local_operator", "restricted_public", "maintenance_cron",
                    }:
                        self._discard_locked(key)
            self._prune_locked(now_ts)

    def effective_turn_id(
        self,
        profile_home: Path | str,
        session_id: str,
        turn_id: str = "",
    ) -> str:
        tid = str(turn_id or "").strip()
        if tid:
            return tid
        home = self._norm_home(profile_home)
        sid = str(session_id or "").strip()
        if not home or not sid:
            return ""
        with self._lock:
            scope_key = (home, sid)
            existing = self._active_turns.get(scope_key)
            if existing is not None:
                return existing.turn_id
            # Local hosts can collect before they supply a turn-start hook.
            return self.begin_turn(home, sid)

    def get(
        self,
        profile_home: Path | str,
        session_id: str,
        turn_id: str,
        *,
        now: float | None = None,
    ) -> CachedTurnSnapshot | None:
        key = self.make_key(profile_home, session_id, turn_id)
        if key is None:
            return None
        now_ts = time.time() if now is None else float(now)
        with self._lock:
            self._prune_locked(now_ts)
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(
        self,
        profile_home: Path | str,
        session_id: str,
        turn_id: str,
        entry: CachedTurnSnapshot,
    ) -> None:
        key = self.make_key(profile_home, session_id, turn_id)
        if key is None:
            return
        with self._lock:
            self._put_locked(key, entry)

    def update(
        self,
        profile_home: Path | str,
        session_id: str,
        turn_id: str,
        apply: Callable[[CachedTurnSnapshot | None], CachedTurnSnapshot],
        *,
        now: float | None = None,
    ) -> CachedTurnSnapshot:
        """Atomically merge into the LIVE entry under the cache lock (no stale read-modify-write).

        ``apply`` must be pure. An unkeyable scope (empty home/session/turn) is computed but
        not stored, exactly like ``put``.
        """
        key = self.make_key(profile_home, session_id, turn_id)
        now_ts = time.time() if now is None else float(now)
        with self._lock:
            live: CachedTurnSnapshot | None = None
            if key is not None:
                self._prune_locked(now_ts)
                live = self._entries.get(key)
            entry = apply(live)
            if key is not None:
                self._put_locked(key, entry)
            return entry

    def invalidate(
        self,
        profile_home: Path | str,
        session_id: str,
        turn_id: str = "",
    ) -> None:
        home = self._norm_home(profile_home)
        sid = str(session_id or "").strip()
        if not home or not sid:
            return
        with self._lock:
            tid = str(turn_id or "").strip()
            if tid:
                key = (home, sid, tid)
                self._discard_locked(key)
                existing_active = self._active_turns.get((home, sid))
                if existing_active is not None and existing_active.turn_id == tid:
                    self._active_turns.pop((home, sid), None)
                return
            for key in [k for k in self._entries if k[0] == home and k[1] == sid]:
                self._discard_locked(key)
            self._active_turns.pop((home, sid), None)

    def resolve_settlement_turn_id(
        self,
        profile_home: Path | str,
        session_id: str,
        *,
        env_turn_id: str = "",
        query_text: str = "",
        now: float | None = None,
    ) -> str:
        # A host-provided ID names the turn even after its snapshot was evicted.
        if env_turn_id.strip():
            return env_turn_id.strip()
        home = self._norm_home(profile_home)
        sid = session_id.strip()
        query = query_text.strip()
        if not home or not sid or not query:
            return ""
        now_ts = time.time() if now is None else float(now)
        with self._lock:
            self._prune_locked(now_ts)
            # An evicted same-query turn still makes this remaining snapshot ambiguous.
            matches = [
                (key[2], entry.query_ambiguous) for key, entry in self._entries.items()
                if key[:2] == (home, sid) and entry.query_text.strip() == query
            ]
            if len(matches) == 1 and not matches[0][1]:
                return matches[0][0]
            return ""

    def record_host_meme_notes(
        self, source: MemeSourceKey, notes: Mapping[str, tuple[InboundMemeMatch, ...]],
    ) -> None:
        if not notes:
            return
        with self._lock:
            # Inbound preprocessing for a queued follow-up can still see the prior
            # message's envelope. In that case the note belongs to the next message.
            for_followup = bool(source[-1]) and any(
                entry.meme_source_key == source for entry in self._entries.values()
            )
            record_key = (source, for_followup)
            bucket = self._host_meme_notes.setdefault(record_key, {})
            for note, items in notes.items():
                bucket[note] = tuple(dict.fromkeys((*bucket.get(note, ()), *items)))
            self._host_meme_notes.move_to_end(record_key)
            while len(self._host_meme_notes) > self._max_entries:
                self._host_meme_notes.popitem(last=False)

    def host_meme_notes_for_message(
        self, source: MemeSourceKey, lines: Sequence[str],
    ) -> Mapping[str, tuple[InboundMemeMatch, ...]]:
        notes: dict[str, tuple[InboundMemeMatch, ...]] = {}
        with self._lock:
            for key in tuple(self._host_meme_notes):
                issued, for_followup = key
                if issued[:-1] != source[:-1]:
                    continue
                if for_followup and (not source[-1] or source[-1] == issued[-1]):
                    continue
                if not for_followup and issued[-1] and source[-1] != issued[-1]:
                    continue
                bucket = self._host_meme_notes[key]
                for line in lines:
                    if line not in notes and line in bucket:
                        notes[line] = bucket[line]
                        if for_followup or not issued[-1]:
                            del bucket[line]
                if not bucket:
                    del self._host_meme_notes[key]
            if source[-1] and notes:
                # The same physical message can pass through more than one hook,
                # including after a runtime worker has recomputed the read grant.
                bound_key = (source, False)
                self._host_meme_notes.setdefault(bound_key, {}).update(notes)
                self._host_meme_notes.move_to_end(bound_key)
                while len(self._host_meme_notes) > self._max_entries:
                    self._host_meme_notes.popitem(last=False)
        return notes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._host_meme_notes.clear()
            self._active_turns.clear()


_TURN_SNAPSHOT_CACHE = TurnSnapshotCache()


def begin_turn_snapshot(
    profile_home: Path | str,
    session_id: str,
    *,
    turn_id: str = "",
) -> str:
    return _TURN_SNAPSHOT_CACHE.begin_turn(profile_home, session_id, turn_id=turn_id)


def bind_snapshot_turn(profile_home: Path | str, session_id: str, turn_id: str) -> None:
    _TURN_SNAPSHOT_CACHE.bind_host_turn(profile_home, session_id, turn_id)


def get_turn_snapshot(
    profile_home: Path | str,
    session_id: str,
    turn_id: str,
    *,
    now: float | None = None,
) -> CachedTurnSnapshot | None:
    return _TURN_SNAPSHOT_CACHE.get(profile_home, session_id, turn_id, now=now)


def get_scoped_turn_snapshot(scope: TurnScope) -> CachedTurnSnapshot | None:
    cached = get_turn_snapshot(scope.profile_home, scope.session_id, scope.turn_id)
    return cached if cached is not None and snapshot_scope_matches(cached.snapshot.scope, scope) else None


def update_turn_snapshot(
    scope: TurnScope,
    *,
    merge: Callable[[CachedTurnSnapshot], CachedTurnSnapshot],
) -> CachedTurnSnapshot:
    """Merge one collector's fields into the live entry under the cache lock."""
    now = time.time()

    def apply(live: CachedTurnSnapshot | None) -> CachedTurnSnapshot:
        base = (
            live if live is not None and snapshot_scope_matches(live.snapshot.scope, scope)
            else CachedTurnSnapshot(snapshot=TurnStateSnapshot(scope=scope), updated_at=now)
        )
        updated = merge(base)
        return replace(updated, updated_at=now) if updated is not base else base

    return _TURN_SNAPSHOT_CACHE.update(scope.profile_home, scope.session_id, scope.turn_id, apply, now=now)


def record_turn_read_failures(scope: TurnScope, failures: tuple[ComponentFailure, ...]) -> None:
    update_turn_snapshot(
        scope, merge=lambda entry: replace(
            entry, read_failures=tuple(
                {item.component: item for item in (*entry.read_failures, *failures)}.values()
            ),
        ),
    )


def record_turn_meme_error(scope: TurnScope, error: str) -> None:
    def record(entry: CachedTurnSnapshot) -> CachedTurnSnapshot:
        return replace(entry, meme_context_error=error)

    update_turn_snapshot(scope, merge=record)


def resolve_settlement_turn_id(
    profile_home: Path | str,
    session_id: str,
    *,
    env_turn_id: str = "",
    query_text: str = "",
    now: float | None = None,
) -> str:
    return _TURN_SNAPSHOT_CACHE.resolve_settlement_turn_id(
        profile_home,
        session_id,
        env_turn_id=env_turn_id,
        query_text=query_text,
        now=now,
    )


def invalidate_turn_snapshot(
    profile_home: Path | str,
    session_id: str,
    turn_id: str = "",
) -> None:
    _TURN_SNAPSHOT_CACHE.invalidate(profile_home, session_id, turn_id)


def on_snapshot_session_switch(
    profile_home: Path | str,
    old_session_id: str,
    new_session_id: str,
) -> None:
    _TURN_SNAPSHOT_CACHE.on_session_switch(profile_home, old_session_id, new_session_id)


def effective_snapshot_turn_id(
    profile_home: Path | str,
    session_id: str,
    turn_id: str = "",
) -> str:
    return _TURN_SNAPSHOT_CACHE.effective_turn_id(profile_home, session_id, turn_id)


def clear_turn_snapshots() -> None:
    _TURN_SNAPSHOT_CACHE.clear()


def record_host_meme_notes(
    source: MemeSourceKey, notes: Mapping[str, tuple[InboundMemeMatch, ...]],
) -> None:
    _TURN_SNAPSHOT_CACHE.record_host_meme_notes(source, notes)


def host_meme_notes_for_message(
    source: MemeSourceKey, lines: Sequence[str],
) -> Mapping[str, tuple[InboundMemeMatch, ...]]:
    return _TURN_SNAPSHOT_CACHE.host_meme_notes_for_message(source, lines)


def snapshot_scope_matches(prior: TurnScope, current: TurnScope) -> bool:
    """Check that frozen facts belong to the same turn and current read grant."""
    return (
        prior.profile_home == current.profile_home
        and prior.data_dir == current.data_dir
        and prior.profile_key == current.profile_key
        and prior.session_id == current.session_id
        and prior.turn_id == current.turn_id
        and prior.scene == current.scene
        and prior.is_maintainer == current.is_maintainer
        and prior.is_delegated_child == current.is_delegated_child
        and prior.write_owner_key == current.write_owner_key
        and set(prior.read_owner_keys) == set(current.read_owner_keys)
        and prior.platform == current.platform
        and prior.chat_id == current.chat_id
        and prior.thread_id == current.thread_id
        and (
            prior.scene != "managed_group"
            or (prior.sender_id, prior.sender_id_alt) == (current.sender_id, current.sender_id_alt)
        )
    )


def build_unavailable_fallback_snapshot(
    scope: TurnScope,
    *,
    inbound_memes: Sequence[InboundMemeMatch] = (),
    recalled_event_ids: Sequence[int] = (),
    recall_via: str = "",
    gap_continuation: bool = False,
    displayed_spark_id: str = "",
    self_utterances: Sequence[str] = (),
    captured_at: float = 0.0,
) -> TurnStateSnapshot:
    """Build a fallback snapshot after restart ONLY from pre-persisted receipt/completion facts.

    Never re-queries latest DB tables to fabricate an old turn's snapshot.
    """
    return TurnStateSnapshot(
        scope=scope,
        self_utterances=tuple(self_utterances),
        recalled_event_ids=tuple(recalled_event_ids),
        recall_via=str(recall_via or ""),
        gap_continuation=bool(gap_continuation),
        inbound_memes=tuple(inbound_memes),
        displayed_spark_id=str(displayed_spark_id or ""),
        captured_at=float(captured_at),
        snapshot_unavailable=True,
    )
