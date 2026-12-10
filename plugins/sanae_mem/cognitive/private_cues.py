from __future__ import annotations

import json
from math import isfinite
import sqlite3
from dataclasses import dataclass

from ..domains.commitments import Commitments
from ..infra.clock import shanghai_datetime, sleep_day_iso
from ..infra.mood_axes import live_axes
from ..storage.sqlite_facade import SqliteFacade
from .daily_inputs import _now_iso
from .daily_state import DailyState, KIND_PRIVATE_NOTE, _thread_same_topic, private_topics
from .state.contracts import ChatDeliveryCompletion, PrivateCue, TurnScope, TurnStateSnapshot

_INTERVENING_TURNS = 3


class PrivateCues:
    def __init__(self, sqlite: SqliteFacade, daily: DailyState, commitments: Commitments) -> None:
        self._sqlite = sqlite
        self._daily = daily
        self._commitments = commitments

    def prepare(
        self, snapshot: TurnStateSnapshot, authored_text: str | None, *, now: float, decision_enabled: bool,
    ) -> PrivateCueOptions:
        scope = snapshot.scope
        if (not _verified_scope(scope) or not authored_text or not authored_text.strip() or snapshot.spark is not None
                or snapshot.mood is None):
            return PrivateCueOptions()
        saved_axes = snapshot.mood.axes
        axes = live_axes(saved_axes.head, saved_axes.private, now)
        relaxed = (
            axes.private is not None and axes.private.defense < 20 and not axes.private.conflict
            and axes.head.mood >= -15 and axes.head.focus_out >= 35
            and axes.head.tension in {"relaxed", "play"}
        )
        if not (axes.private_recall_open if decision_enabled else relaxed):
            return PrivateCueOptions()
        candidates: list[PrivateCue] = []
        if scope.scene == "private_maintainer" and scope.is_maintainer:
            rows = self._daily.list_private_entries(
                owner_key=scope.write_owner_key, profile_key=scope.profile_key, today=sleep_day_iso(now),
            )
            for row in rows:
                if row["kind"] != KIND_PRIVATE_NOTE:
                    continue
                candidates.append(PrivateCue(
                    kind="note", entry_id=int(row["entry_id"]), version=int(row["version"]),
                    owner_key=scope.write_owner_key, text=str(row["text"]),
                    topics=private_topics(json.loads(row["topics"])),
                ))
        candidates.extend(self._commitments.private_probe_candidates(
            current_owner=scope.write_owner_key, now=shanghai_datetime(now),
        ))
        if not candidates:
            return PrivateCueOptions()
        worded = authored_text.casefold()
        literal_cue = next((cue for cue in candidates if (
            (cue.kind == "note" and any(topic.casefold() in worded for topic in cue.topics))
            or (cue.kind == "commitment" and _thread_same_topic(cue.text, authored_text))
        )), None)
        if literal_cue is not None:
            return PrivateCueOptions(literal=literal_cue)
        if not relaxed or axes.head.tension != "play" or axes.head.focus_out < 65:
            return PrivateCueOptions()
        try:
            spacing = self._sqlite.fetchone(
                "SELECT intervening_turns FROM private_cue_spacing WHERE profile_key=? AND owner_key=?",
                (scope.profile_key, scope.write_owner_key),
            )
        except sqlite3.OperationalError as exc:
            # A read-only worker can open v8 before the writable worker has migrated it.
            if exc.sqlite_errorcode == sqlite3.SQLITE_ERROR and "no such table: private_cue_spacing" in str(exc):
                return PrivateCueOptions()
            raise
        if spacing is None or len(json.loads(spacing["intervening_turns"])) >= _INTERVENING_TURNS:
            return PrivateCueOptions(fallback=candidates[0])
        return PrivateCueOptions()

    def settle(self, snapshot: TurnStateSnapshot, completion: ChatDeliveryCompletion) -> None:
        scope = snapshot.scope
        if (not _verified_scope(scope) or not completion.turn_id or completion.turn_id != scope.turn_id
                or not isfinite(completion.delivered_at) or completion.delivered_at <= 0
                or not completion.delivered_text.strip()):
            return
        cue = snapshot.private_cue
        shown = (
            cue is not None and not snapshot.snapshot_unavailable
            and 0 < snapshot.captured_at <= completion.delivered_at
        )
        owner, profile = scope.write_owner_key, scope.profile_key
        with self._sqlite.transaction() as conn:
            spacing = conn.execute(
                "SELECT turn_id, delivered_at, intervening_turns FROM private_cue_spacing "
                "WHERE profile_key=? AND owner_key=?", (profile, owner),
            ).fetchone()
            turn_id = completion.turn_id
            at = completion.delivered_at
            if spacing is not None and (at < spacing["delivered_at"] or turn_id == spacing["turn_id"]):
                return
            intervening = json.loads(spacing["intervening_turns"]) if spacing is not None else []
            if turn_id in intervening:
                return
            consumed = False
            if shown and cue is not None:
                if cue.kind == "commitment":
                    consumed = self._commitments.consume_private_probe(
                        cue, current_owner=owner, turn_id=turn_id,
                        delivered_at=shanghai_datetime(completion.delivered_at),
                    )
                elif scope.is_maintainer and cue.owner_key == owner:
                    consumed = bool(self._daily.cas_supersede_daily_entry(
                        owner_key=owner, profile_key=profile, entry_id=cue.entry_id,
                        version=cue.version, status="closed", now=_now_iso(),
                    ))
            if consumed:
                conn.execute(
                    "INSERT INTO private_cue_spacing(profile_key, owner_key, turn_id, delivered_at) VALUES(?,?,?,?) "
                    "ON CONFLICT(profile_key, owner_key) DO UPDATE SET turn_id=excluded.turn_id, "
                    "delivered_at=excluded.delivered_at, intervening_turns='[]'",
                    (profile, owner, turn_id, at),
                )
            elif spacing is not None and len(intervening) < _INTERVENING_TURNS:
                conn.execute(
                    "UPDATE private_cue_spacing SET intervening_turns=? WHERE profile_key=? AND owner_key=?",
                    (json.dumps([*intervening, turn_id]), profile, owner),
                )


def _verified_scope(scope: TurnScope) -> bool:
    return (
        scope.scene in {"private_maintainer", "private_external"} and not scope.is_delegated_child
        and bool(scope.profile_key and scope.write_owner_key)
        and bool(scope.platform and scope.chat_id and (scope.sender_id or scope.sender_id_alt))
        and scope.is_bot is not True
    )


@dataclass(frozen=True)
class PrivateCueOptions:
    literal: PrivateCue | None = None
    fallback: PrivateCue | None = None
