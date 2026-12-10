"""Replayable, physiology-only sleep and energy ledger."""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

from .clock import SHANGHAI_TZ, shanghai_datetime, sleep_day_iso

Load = Literal["light", "ordinary", "effortful", "energizing"]
ActivityLoad = Load
ActivityEventKind = Literal["chat", "image_gen", "video_watch", "deep_work"]
Stage = Literal["awake", "asleep", "disturbed", "wake_buffer"]
SleepKind = Literal["", "overnight", "nap", "deep_nap"]
WakeKind = Literal["", "overnight", "nap", "deep_nap", "disturbed"]
EnergyBandZh = Literal["睡得很足", "正常平稳", "有点乏", "疲惫", "深度疲惫"]

_NATURAL_WAKE_INERTIA = 15 * 60
_NAP_WAKE_INERTIA = 10 * 60
_DEEP_NAP_WAKE_INERTIA = 20 * 60
_AWAKE_DRAIN_PER_HOUR = 2.0
_QUIET_IDLE_DRAIN_PER_HOUR = 1.0
_QUIET_IDLE_THRESHOLD_SECONDS = 30 * 60
_GOODNIGHT_QUIET_SECONDS = 15 * 60
_NIGHT_IDLE_QUIET_SECONDS = 60 * 60
_NAP_INTENT_QUIET_SECONDS = 5 * 60
_NAP_FATIGUED_QUIET_SECONDS = 60 * 60
_DEEP_NAP_DURATION_SECONDS = 3 * 3600
_SHORT_NAP_DAILY_MAX_COUNT = 2
_SHORT_NAP_DAILY_REGEN_CAP = 14.0
_DEEP_NAP_DAILY_MAX_COUNT = 1
_BURST_BLOCK_SECONDS = 15 * 60

_CHAT_COSTS: dict[Load, float] = {
    "light": 0.1,
    "ordinary": 0.2,
    "effortful": 0.5,
    "energizing": 0.1,
}
_EVENT_BASE_COSTS: dict[ActivityEventKind, float] = {
    "chat": 0.2,
    "image_gen": 1.5,
    "video_watch": 1.2,
    "deep_work": 1.8,
}
_SOFT_CAP_TIERS: tuple[tuple[float, float], ...] = (
    (25.0, 1.0),
    (40.0, 0.5),
    (50.0, 0.2),
)

_DISTURBED_TURNS_LOCK = threading.Lock()
_DISTURBED_TURNS: dict[tuple[str, str], tuple[float, int]] = {}
_WAKE_FADE_TURNS: dict[tuple[str, str], tuple[float, SleepKind, int]] = {}
_DAYTIME_REST_LEDGER: dict[tuple[str, str], tuple[str, int, float, int]] = {}
_NAP_INTENTS: dict[tuple[str, str], float] = {}


def _db_identity(connection: sqlite3.Connection) -> str:
    rows = connection.execute("PRAGMA database_list").fetchall()
    for row in rows:
        name = row[1] if isinstance(row, tuple) else row["name"]
        path = row[2] if isinstance(row, tuple) else row["file"]
        if name == "main" and path:
            return str(Path(str(path)).resolve())
    return f"mem:{id(connection)}"


def _get_disturbed_completed(db_id: str, profile_key: str, state: SleepRhythmState) -> int:
    if state.stage != "disturbed":
        return 0
    episode = float(state.sleep_started_at or 0.0)
    with _DISTURBED_TURNS_LOCK:
        entry = _DISTURBED_TURNS.get((db_id, profile_key))
        if entry is not None and entry[0] == episode:
            return entry[1]
    if state.disturbed_since is not None and state.last_activity_at < state.disturbed_since:
        return 0
    return 1


def _set_disturbed_completed(db_id: str, profile_key: str, episode: float, completed: int) -> None:
    with _DISTURBED_TURNS_LOCK:
        _DISTURBED_TURNS[(db_id, profile_key)] = (episode, max(0, completed))


def _clear_disturbed_completed(db_id: str, profile_key: str) -> None:
    with _DISTURBED_TURNS_LOCK:
        _DISTURBED_TURNS.pop((db_id, profile_key), None)


def _get_wake_fade_completed(db_id: str, profile_key: str, state: SleepRhythmState) -> int:
    if state.stage != "awake" or state.wake_inertia_until is None:
        return 0
    episode = float(state.wake_inertia_until)
    with _DISTURBED_TURNS_LOCK:
        entry = _WAKE_FADE_TURNS.get((db_id, profile_key))
        if entry is not None and entry[0] == episode and entry[1] == state.sleep_kind:
            return entry[2]
    return 0


def _set_wake_fade_completed(
    db_id: str, profile_key: str, episode: float, kind: SleepKind, completed: int,
) -> None:
    with _DISTURBED_TURNS_LOCK:
        _WAKE_FADE_TURNS[(db_id, profile_key)] = (episode, kind, max(0, completed))


def _clear_wake_fade_completed(db_id: str, profile_key: str) -> None:
    with _DISTURBED_TURNS_LOCK:
        _WAKE_FADE_TURNS.pop((db_id, profile_key), None)


def _daytime_rest_stats(db_id: str, profile_key: str, day_iso: str) -> tuple[int, float, int]:
    with _DISTURBED_TURNS_LOCK:
        entry = _DAYTIME_REST_LEDGER.get((db_id, profile_key))
        if entry is not None and entry[0] == day_iso:
            return entry[1], entry[2], entry[3]
    return 0, 0.0, 0


def _record_daytime_rest_settlement(
    db_id: str, profile_key: str, day_iso: str, kind: SleepKind, regen_points: float,
) -> None:
    if kind not in ("nap", "deep_nap"):
        return
    with _DISTURBED_TURNS_LOCK:
        entry = _DAYTIME_REST_LEDGER.get((db_id, profile_key))
        short_count, short_regen, deep_count = (
            (entry[1], entry[2], entry[3]) if entry is not None and entry[0] == day_iso else (0, 0.0, 0)
        )
        if kind == "nap":
            short_count += 1
            short_regen = round(short_regen + max(0.0, regen_points), 2)
        else:
            deep_count += 1
        _DAYTIME_REST_LEDGER[(db_id, profile_key)] = (day_iso, short_count, short_regen, deep_count)


def _get_nap_intent(db_id: str, profile_key: str) -> float | None:
    with _DISTURBED_TURNS_LOCK:
        return _NAP_INTENTS.get((db_id, profile_key))


def _set_nap_intent(db_id: str, profile_key: str, timestamp: float) -> None:
    with _DISTURBED_TURNS_LOCK:
        _NAP_INTENTS[(db_id, profile_key)] = timestamp


def _clear_nap_intent(db_id: str, profile_key: str) -> None:
    with _DISTURBED_TURNS_LOCK:
        _NAP_INTENTS.pop((db_id, profile_key), None)


def _clear_runtime_trackers(db_id: str, profile_key: str) -> None:
    with _DISTURBED_TURNS_LOCK:
        _DISTURBED_TURNS.pop((db_id, profile_key), None)
        _WAKE_FADE_TURNS.pop((db_id, profile_key), None)
        _DAYTIME_REST_LEDGER.pop((db_id, profile_key), None)
        _NAP_INTENTS.pop((db_id, profile_key), None)


def _with_runtime_turns(state: SleepRhythmState, db_id: str, profile_key: str) -> SleepRhythmState:
    disturbed_turn = (
        _get_disturbed_completed(db_id, profile_key, state) + 1
        if state.stage == "disturbed"
        else 0
    )
    wake_fade_turn = (
        _get_wake_fade_completed(db_id, profile_key, state) + 1
        if state.stage == "awake" and state.wake_inertia_until is not None
        else 0
    )
    nap_intent_at = _get_nap_intent(db_id, profile_key) if state.stage == "awake" else None
    if (
        state.disturbed_turn == disturbed_turn
        and state.wake_fade_turn == wake_fade_turn
        and state.nap_intent_at == nap_intent_at
    ):
        return state
    return _replace(
        state,
        disturbed_turn=disturbed_turn,
        wake_fade_turn=wake_fade_turn,
        nap_intent_at=nap_intent_at,
    )


def compute_sleep_need(energy: float, sleep_debt_hours: float) -> float:
    """Compute smooth 1-decimal target sleep need (7.0-10.0h) from pre-sleep state."""
    debt = max(0.0, float(sleep_debt_hours))
    rested_relief = max(0.0, (float(energy) - 50.0) / 50.0) * max(0.0, 1.0 - debt)
    raw = min(10.0, 8.0 - rested_relief + 0.5 * debt)
    return round(max(7.0, raw), 1)


def _settle_overnight_energy(actual_hours: float, need_hours: float) -> float:
    raw = 80.0 + (max(0.0, actual_hours) - need_hours) * 10.0
    return round(max(20.0, min(100.0, raw)), 1)


@dataclass(frozen=True, slots=True)
class SleepRhythmState:
    updated_at: float
    stage: Stage
    energy: float
    sleep_debt_hours: float
    sleep_started_at: float | None
    sleep_hours_accumulated: float
    wake_target_at: float | None
    wake_buffer_minutes: int
    disturbed_since: float | None
    wake_inertia_until: float | None
    quiet_since: float
    goodnight_at: float | None
    last_activity_at: float
    load_today: float
    rhythm_offset_minutes: int
    sleep_kind: SleepKind = ""
    sleep_need_hours: float = 8.0
    disturbed_turn: int = 0
    wake_fade_turn: int = 0
    nap_intent_at: float | None = None

    @property
    def low_energy(self) -> bool:
        return self.energy <= 20.0

    @property
    def energy_band_zh(self) -> EnergyBandZh:
        if self.energy >= 90.0:
            return "睡得很足"
        if self.energy > 20.0:
            return "正常平稳"
        if self.energy > 0.0:
            return "有点乏"
        if self.sleep_debt_hours >= 2.0:
            return "深度疲惫"
        return "疲惫"

    @property
    def catchup_delay_minutes(self) -> float:
        return min(120.0, max(0.0, self.sleep_debt_hours) * 15.0)

    @property
    def is_nap(self) -> bool:
        return self.stage == "asleep" and self.sleep_kind in ("nap", "deep_nap")

    @property
    def is_overnight_sleep(self) -> bool:
        return self.stage in ("asleep", "disturbed", "wake_buffer") and self.sleep_kind == "overnight"

    def wake_message_threshold(self, arrived_at: float) -> int:
        if self.sleep_kind in ("nap", "deep_nap"):
            return 1
        if self.wake_target_at is not None and self.wake_target_at - arrived_at <= 60 * 60:
            return 2
        return 4

    @property
    def accepts_messages_at(self) -> float | None:
        """Earliest timestamp at which the sleep/wake buffer permits messages."""
        if self.stage == "asleep" and self.sleep_kind in ("nap", "deep_nap") and self.wake_target_at is not None:
            return self.wake_target_at
        if self.stage in ("asleep", "wake_buffer") and self.wake_target_at is not None:
            return self.wake_target_at + self.wake_buffer_minutes * 60
        return None

    @property
    def effective_disturbed_turn(self) -> int:
        if self.stage != "disturbed":
            return 0
        if self.disturbed_turn > 0:
            return self.disturbed_turn
        if self.disturbed_since is not None and self.last_activity_at < self.disturbed_since:
            return 1
        return 2

    @property
    def effective_wake_turn(self) -> int:
        return self.wake_fade_turn if self.wake_fade_turn > 0 else 1

    def wake_kind(self, now: float) -> WakeKind:
        if self.stage == "disturbed":
            if self.effective_disturbed_turn <= 2:
                return "disturbed"
            return ""
        if self.stage == "asleep" and self.sleep_kind == "nap":
            return ""
        if self.stage == "asleep" and self.sleep_kind == "deep_nap":
            return ""
        release_at = self.accepts_messages_at
        if release_at is not None and release_at <= now < release_at + _NATURAL_WAKE_INERTIA:
            return "overnight"
        if self.stage == "awake" and self.wake_inertia_until is not None and now < self.wake_inertia_until:
            if self.sleep_kind == "deep_nap":
                return "deep_nap" if self.effective_wake_turn <= 2 else ""
            if self.sleep_kind == "nap":
                return "nap" if self.effective_wake_turn <= 1 else ""
            return "overnight" if self.effective_wake_turn <= 1 else ""
        return ""

    def projected(self, now: float, *, busy: bool) -> SleepRhythmState:
        """Apply the live clock rules to an existing snapshot without recording a transition."""
        next_state = _advance_row(
            self, max(now, self.updated_at), responding=busy,
            unfinished_personal_work=busy, enable_sleep=True,
        )
        disturbed_turn = self.disturbed_turn if (next_state.stage == "disturbed" and self.stage == "disturbed") else 0
        wake_fade_turn = (
            self.wake_fade_turn
            if (next_state.stage == "awake" and next_state.wake_inertia_until is not None
                and next_state.wake_inertia_until == self.wake_inertia_until)
            else 0
        )
        if next_state.disturbed_turn != disturbed_turn or next_state.wake_fade_turn != wake_fade_turn:
            return _replace(next_state, disturbed_turn=disturbed_turn, wake_fade_turn=wake_fade_turn)
        return next_state


class SleepRhythmStore:
    """Owns one profile's physiology row; each public mutation is atomic."""

    def __init__(self, connection: sqlite3.Connection, profile_key: str) -> None:
        if not profile_key:
            raise ValueError("profile_key is required")
        self._connection = connection
        self._profile_key = profile_key
        self._db_id = _db_identity(connection)

    def view(self) -> SleepRhythmState | None:
        """Read the persisted snapshot without advancing time or changing state."""
        row = self._connection.execute(
            "SELECT * FROM sleep_rhythm_state WHERE profile_key=?", (self._profile_key,),
        ).fetchone()
        if row is None:
            return None
        return _with_runtime_turns(_from_row(row), self._db_id, self._profile_key)

    def advance(
        self,
        now: datetime | float,
        *,
        responding: bool,
        unfinished_personal_work: bool,
        enable_sleep: bool,
        ignore_stale_clock: bool = False,
    ) -> SleepRhythmState:
        timestamp = _timestamp(now)
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            row = _with_runtime_turns(self._get_or_create(timestamp), self._db_id, self._profile_key)
            if ignore_stale_clock and timestamp <= row.updated_at:
                return row
            rest_stats = _daytime_rest_stats(self._db_id, self._profile_key, sleep_day_iso(timestamp))
            state = _advance_row(
                row, timestamp, responding=responding,
                unfinished_personal_work=unfinished_personal_work,
                enable_sleep=enable_sleep, rest_stats=rest_stats,
            )
            if row.sleep_kind in ("nap", "deep_nap") and state.stage == "awake" and row.stage == "asleep":
                regen = max(0.0, state.energy - row.energy)
                _record_daytime_rest_settlement(
                    self._db_id, self._profile_key, sleep_day_iso(timestamp), row.sleep_kind, regen,
                )
            if state.stage != "disturbed":
                _clear_disturbed_completed(self._db_id, self._profile_key)
            if state.stage != "awake" or state.wake_inertia_until is None:
                _clear_wake_fade_completed(self._db_id, self._profile_key)
            self._sync_nap_intent(state)
            self._save(state)
            return _with_runtime_turns(state, self._db_id, self._profile_key)

    def observe_activity(
        self,
        now: datetime | float,
        *,
        load: Load,
        goodnight: bool = False,
        nap: bool = False,
        event_kind: ActivityEventKind = "chat",
        focus_minutes: float = 0.0,
    ) -> SleepRhythmState:
        timestamp = _timestamp(now)
        if load not in _CHAT_COSTS:
            raise ValueError(f"unsupported activity load: {load}")
        if event_kind not in _EVENT_BASE_COSTS:
            raise ValueError(f"unsupported activity event_kind: {event_kind}")
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            row = _with_runtime_turns(self._get_or_create(timestamp), self._db_id, self._profile_key)
            if timestamp < row.updated_at:
                state = self._apply_stale_activity(
                    row, timestamp, load=load, goodnight=goodnight, nap=nap,
                    event_kind=event_kind, focus_minutes=focus_minutes,
                )
                self._sync_nap_intent(state)
                self._save(state)
                return _with_runtime_turns(state, self._db_id, self._profile_key)

            rest_stats = _daytime_rest_stats(self._db_id, self._profile_key, sleep_day_iso(timestamp))
            state = _advance_row(
                row, timestamp, responding=False,
                unfinished_personal_work=False, enable_sleep=False, rest_stats=rest_stats,
            )
            prior_stage = state.stage
            prior_kind = state.sleep_kind
            prior_inertia = state.wake_inertia_until
            state = self._apply_live_activity(
                state, timestamp, load=load, goodnight=goodnight, nap=nap,
                event_kind=event_kind, focus_minutes=focus_minutes, rest_stats=rest_stats,
            )
            self._sync_disturbed_counter(prior_stage, state)
            state = self._sync_wake_fade(
                prior_stage=prior_stage, prior_kind=prior_kind,
                prior_inertia=prior_inertia, current=state, timestamp=timestamp,
            )
            self._sync_nap_intent(state)
            self._save(state)
            return _with_runtime_turns(state, self._db_id, self._profile_key)

    def _apply_stale_activity(
        self,
        row: SleepRhythmState,
        timestamp: float,
        *,
        load: Load,
        goodnight: bool,
        nap: bool,
        event_kind: ActivityEventKind,
        focus_minutes: float,
    ) -> SleepRhythmState:
        day = sleep_day_iso(timestamp)
        current_day = sleep_day_iso(row.updated_at)
        same_day = day == current_day
        load_base = row.load_today if same_day else 0.0
        applied_cost, overflow_debt = _compute_activity_impact(
            row.energy, load_base, load=load, event_kind=event_kind,
            focus_minutes=focus_minutes, since_last=abs(row.last_activity_at - timestamp),
        )
        load_today = round(row.load_today + applied_cost, 2) if same_day else row.load_today
        newer_activity = timestamp >= row.last_activity_at
        goodnight_at = _next_goodnight_at_stale(
            row.goodnight_at, timestamp, newer_activity=newer_activity, goodnight=goodnight,
        )
        nap_intent_at = _next_nap_intent_stale(
            row.nap_intent_at, timestamp, newer_activity=newer_activity, nap=nap,
        )
        quiet_since = row.quiet_since
        disturbed_since = row.disturbed_since
        if newer_activity and row.stage in ("awake", "disturbed"):
            quiet_since = timestamp
            if row.stage == "disturbed":
                disturbed_since = timestamp
        return _replace(
            row,
            energy=round(max(0.0, row.energy - applied_cost), 4),
            sleep_debt_hours=min(48.0, row.sleep_debt_hours + overflow_debt),
            last_activity_at=max(row.last_activity_at, timestamp),
            load_today=load_today,
            quiet_since=quiet_since,
            disturbed_since=disturbed_since,
            goodnight_at=goodnight_at,
            nap_intent_at=nap_intent_at,
        )

    def _apply_live_activity(
        self,
        state: SleepRhythmState,
        timestamp: float,
        *,
        load: Load,
        goodnight: bool,
        nap: bool,
        event_kind: ActivityEventKind,
        focus_minutes: float,
        rest_stats: tuple[int, float, int],
    ) -> SleepRhythmState:
        day = sleep_day_iso(timestamp)
        prior_day = sleep_day_iso(state.updated_at)
        load_base = state.load_today if day == prior_day else 0.0
        applied_cost, overflow_debt = _compute_activity_impact(
            state.energy, load_base, load=load, event_kind=event_kind,
            focus_minutes=focus_minutes, since_last=max(0.0, timestamp - state.last_activity_at),
        )
        load_today = round(load_base + applied_cost, 2)

        disturbed_first_delivery = (
            state.stage == "disturbed" and state.disturbed_since is not None
            and state.last_activity_at < state.disturbed_since
        )
        near_wake = state.wake_target_at is not None and timestamp >= state.wake_target_at - 60 * 60
        was_nap_kind = state.sleep_kind if (state.stage == "asleep" and state.sleep_kind in ("nap", "deep_nap")) else ""
        prior_energy = state.energy
        settled = _settle_on_activity_wake(
            state, timestamp, disturbed_first_delivery=disturbed_first_delivery,
            near_wake=near_wake, rest_stats=rest_stats,
        )
        if was_nap_kind:
            _record_daytime_rest_settlement(
                self._db_id, self._profile_key, day, was_nap_kind, max(0.0, settled.energy - prior_energy),
            )
        new_energy = round(max(0.0, settled.energy - applied_cost), 4)
        new_debt = min(48.0, settled.sleep_debt_hours + overflow_debt)
        goodnight_anchor = _resolve_goodnight_anchor(timestamp, goodnight=goodnight)
        nap_anchor = _resolve_nap_anchor(timestamp, nap=nap)
        return _replace(
            settled,
            energy=new_energy,
            sleep_debt_hours=new_debt,
            quiet_since=timestamp,
            last_activity_at=timestamp,
            load_today=load_today,
            goodnight_at=goodnight_anchor,
            nap_intent_at=nap_anchor,
        )

    def _sync_nap_intent(self, current: SleepRhythmState) -> None:
        if current.stage != "awake" or current.nap_intent_at is None:
            _clear_nap_intent(self._db_id, self._profile_key)
            return
        _set_nap_intent(self._db_id, self._profile_key, current.nap_intent_at)

    def _sync_disturbed_counter(self, prior_stage: Stage, current: SleepRhythmState) -> None:
        if current.stage != "disturbed":
            _clear_disturbed_completed(self._db_id, self._profile_key)
            return
        episode = float(current.sleep_started_at or 0.0)
        if prior_stage == "disturbed":
            completed = _get_disturbed_completed(self._db_id, self._profile_key, current) + 1
            _set_disturbed_completed(self._db_id, self._profile_key, episode, completed)

    def _sync_wake_fade(
        self,
        *,
        prior_stage: Stage,
        prior_kind: SleepKind,
        prior_inertia: float | None,
        current: SleepRhythmState,
        timestamp: float,
    ) -> SleepRhythmState:
        if prior_stage == "asleep" and prior_kind in ("nap", "deep_nap") and current.wake_inertia_until is not None:
            _set_wake_fade_completed(
                self._db_id, self._profile_key, current.wake_inertia_until, current.sleep_kind, 1,
            )
            if prior_kind == "nap":
                _clear_wake_fade_completed(self._db_id, self._profile_key)
                return _replace(current, wake_inertia_until=None, sleep_kind="")
            return current
        if (
            prior_stage == "awake"
            and prior_inertia is not None
            and timestamp < prior_inertia
            and current.stage == "awake"
            and current.wake_inertia_until is not None
        ):
            if current.sleep_kind == "deep_nap":
                completed = _get_wake_fade_completed(self._db_id, self._profile_key, current) + 1
                if completed >= 2:
                    _clear_wake_fade_completed(self._db_id, self._profile_key)
                    return _replace(current, wake_inertia_until=None, sleep_kind="")
                _set_wake_fade_completed(
                    self._db_id, self._profile_key, current.wake_inertia_until, "deep_nap", completed,
                )
                return current
            _clear_wake_fade_completed(self._db_id, self._profile_key)
            return _replace(current, wake_inertia_until=None, sleep_kind="")
        if current.stage != "awake" or current.wake_inertia_until is None:
            _clear_wake_fade_completed(self._db_id, self._profile_key)
        return current

    def disturb(self, now: datetime | float, *, kind: str) -> SleepRhythmState:
        if not kind:
            raise ValueError("disturbance kind is required")
        timestamp = _timestamp(now)
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            row = _with_runtime_turns(self._get_or_create(timestamp), self._db_id, self._profile_key)
            day = sleep_day_iso(timestamp)
            rest_stats = _daytime_rest_stats(self._db_id, self._profile_key, day)
            state = _advance_row(
                row, timestamp, responding=False,
                unfinished_personal_work=False, enable_sleep=False, rest_stats=rest_stats,
            )
            if state.stage == "asleep" and state.sleep_kind in ("nap", "deep_nap"):
                woke_kind = state.sleep_kind
                woke = _settle_nap_wake(state, timestamp, interrupted=True, rest_stats=rest_stats)
                _record_daytime_rest_settlement(
                    self._db_id, self._profile_key, day, woke_kind, max(0.0, woke.energy - state.energy),
                )
                state = _replace(
                    woke,
                    energy=max(0.0, round(woke.energy - 0.2, 4)),
                    last_activity_at=timestamp,
                    quiet_since=timestamp,
                )
                _clear_disturbed_completed(self._db_id, self._profile_key)
                if state.wake_inertia_until is not None:
                    _set_wake_fade_completed(
                        self._db_id, self._profile_key, state.wake_inertia_until, state.sleep_kind, 0,
                    )
            elif state.stage in ("asleep", "disturbed"):
                was_asleep = state.stage == "asleep"
                if was_asleep and state.sleep_started_at is not None:
                    slept_hours = max(0.0, (timestamp - state.updated_at) / 3600.0)
                    acc = state.sleep_hours_accumulated + slept_hours
                else:
                    acc = state.sleep_hours_accumulated
                state = _replace(
                    state,
                    stage="disturbed",
                    energy=max(0.0, state.energy - 0.5),
                    sleep_hours_accumulated=acc,
                    disturbed_since=timestamp,
                )
                if was_asleep:
                    _set_disturbed_completed(
                        self._db_id, self._profile_key, float(state.sleep_started_at or 0.0), 0,
                    )
                _clear_wake_fade_completed(self._db_id, self._profile_key)
            else:
                state = _replace(
                    state,
                    stage="awake",
                    energy=max(0.0, state.energy - 0.5),
                    last_activity_at=timestamp,
                    quiet_since=timestamp,
                )
                _clear_disturbed_completed(self._db_id, self._profile_key)
                _clear_wake_fade_completed(self._db_id, self._profile_key)
            state = _replace(state, nap_intent_at=None)
            self._sync_nap_intent(state)
            self._save(state)
            return _with_runtime_turns(state, self._db_id, self._profile_key)

    def _get_or_create(self, timestamp: float) -> SleepRhythmState:
        row = self._connection.execute(
            "SELECT * FROM sleep_rhythm_state WHERE profile_key=?", (self._profile_key,),
        ).fetchone()
        if row is not None:
            return _from_row(row)
        _clear_runtime_trackers(self._db_id, self._profile_key)
        offset = _daily_offset(sleep_day_iso(timestamp))
        initial = SleepRhythmState(
            timestamp, "awake", 75.0, 0.0, None, 0.0, None, 10, None, None,
            timestamp, None, timestamp, 0.0, offset, "", 8.0,
        )
        self._save(initial)
        return initial

    def _save(self, state: SleepRhythmState) -> None:
        self._connection.execute(
            """INSERT INTO sleep_rhythm_state
               (profile_key,updated_at,stage,energy,sleep_debt_hours,sleep_started_at,sleep_hours_accumulated,
                wake_target_at,wake_buffer_minutes,disturbed_since,wake_inertia_until,quiet_since,goodnight_at,
                last_activity_at,load_today,rhythm_offset_minutes,sleep_kind,sleep_need_hours)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(profile_key) DO UPDATE SET updated_at=excluded.updated_at,
                 stage=excluded.stage,energy=excluded.energy,sleep_debt_hours=excluded.sleep_debt_hours,
                 sleep_started_at=excluded.sleep_started_at,sleep_hours_accumulated=excluded.sleep_hours_accumulated,
                 wake_target_at=excluded.wake_target_at,wake_buffer_minutes=excluded.wake_buffer_minutes,
                 disturbed_since=excluded.disturbed_since,wake_inertia_until=excluded.wake_inertia_until,
                 quiet_since=excluded.quiet_since,goodnight_at=excluded.goodnight_at,
                 last_activity_at=excluded.last_activity_at,load_today=excluded.load_today,
                 rhythm_offset_minutes=excluded.rhythm_offset_minutes,
                 sleep_kind=excluded.sleep_kind,sleep_need_hours=excluded.sleep_need_hours""",
            (
                self._profile_key, state.updated_at, state.stage, state.energy,
                state.sleep_debt_hours, state.sleep_started_at, state.sleep_hours_accumulated,
                state.wake_target_at, state.wake_buffer_minutes,
                state.disturbed_since, state.wake_inertia_until, state.quiet_since,
                state.goodnight_at, state.last_activity_at,
                state.load_today, state.rhythm_offset_minutes,
                state.sleep_kind, state.sleep_need_hours,
            ),
        )


def _next_goodnight_at_stale(
    current: float | None, timestamp: float, *, newer_activity: bool, goodnight: bool,
) -> float | None:
    if not newer_activity:
        return current
    if goodnight:
        return timestamp
    if current is not None and timestamp >= current:
        return None
    return current


def _next_nap_intent_stale(
    current: float | None, timestamp: float, *, newer_activity: bool, nap: bool,
) -> float | None:
    if not newer_activity:
        return current
    if nap:
        return _resolve_nap_anchor(timestamp, nap=True)
    if current is not None and timestamp >= current:
        return None
    return current


def _resolve_goodnight_anchor(timestamp: float, *, goodnight: bool) -> float | None:
    return timestamp if goodnight else None


def _resolve_nap_anchor(timestamp: float, *, nap: bool) -> float | None:
    if not nap:
        return None
    local = shanghai_datetime(timestamp)
    sleep_day = _sleep_day_for_local(local, debt=0.0)
    local_bed, _ = night_sleep_bounds(sleep_day)
    if local.hour >= 21 or local >= local_bed - timedelta(hours=2):
        return None
    return timestamp


def _attenuate_daily_cost(load_today: float, raw_cost: float) -> float:
    if raw_cost <= 0.0:
        return 0.0
    remaining = raw_cost
    effective = 0.0
    cursor = max(0.0, load_today)
    for threshold, factor in _SOFT_CAP_TIERS:
        if cursor >= threshold:
            continue
        room = threshold - cursor
        take_raw = min(remaining, room / factor)
        effective += take_raw * factor
        cursor += take_raw * factor
        remaining -= take_raw
        if remaining <= 0.0:
            break
    return effective


def _compute_activity_impact(
    current_energy: float,
    load_today: float,
    *,
    load: Load,
    event_kind: ActivityEventKind,
    focus_minutes: float,
    since_last: float,
) -> tuple[float, float]:
    if event_kind == "chat":
        raw_cost = _CHAT_COSTS[load]
    else:
        raw_cost = _EVENT_BASE_COSTS[event_kind] + min(1.8, max(0.0, focus_minutes) * 0.03)
        if since_last < _BURST_BLOCK_SECONDS and load_today > 0.0:
            raw_cost *= 0.5
    applied = _attenuate_daily_cost(load_today, raw_cost)
    heavy = event_kind != "chat" or load == "effortful"
    overflow = max(0.0, applied - current_energy)
    if current_energy <= 0.0 and heavy:
        overflow = max(overflow, raw_cost * 0.25)
    multiplier = 1.35 if heavy else 1.0
    overflow_debt = (overflow * multiplier) / 10.0 if overflow > 0.0 else 0.0
    return applied, overflow_debt


def _settle_overnight_wake(state: SleepRhythmState, *, total_sleep_hours: float) -> tuple[float, float]:
    settled_energy = _settle_overnight_energy(total_sleep_hours, state.sleep_need_hours)
    return settled_energy, 0.0


def _settle_nap_wake(
    state: SleepRhythmState,
    now: float,
    *,
    interrupted: bool,
    rest_stats: tuple[int, float, int] = (0, 0.0, 0),
) -> SleepRhythmState:
    started = state.sleep_started_at if state.sleep_started_at is not None else state.updated_at
    cap = min(now, state.wake_target_at) if state.wake_target_at is not None else now
    nap_hours = max(0.0, (cap - started) / 3600.0)
    energy = state.energy
    debt = state.sleep_debt_hours
    is_deep = state.sleep_kind == "deep_nap"
    if nap_hours >= 5.0 / 60.0:
        if is_deep:
            gain = min(24.0, round(nap_hours * 8.0, 1))
            energy = min(45.0, round(energy + gain, 1))
            debt = max(0.0, round(debt - min(1.5, nap_hours * 0.5), 2))
        else:
            _, short_regen_used, _ = rest_stats
            remaining_cap = max(0.0, _SHORT_NAP_DAILY_REGEN_CAP - short_regen_used)
            gain = min(remaining_cap, round(nap_hours * 7.0, 1))
            energy = min(90.0, round(energy + gain, 1))
            debt = max(0.0, round(debt - min(0.5, nap_hours * 0.5), 2))
    woke_at = cap if not interrupted and state.wake_target_at is not None else now
    if not interrupted and now > woke_at:
        drain, extra_debt = _drain_awake_energy(
            energy, quiet_anchor=woke_at, start=woke_at, end=now, active=False,
        )
        energy = max(0.0, energy - drain)
        debt = min(48.0, debt + extra_debt)
    if interrupted:
        inertia = woke_at + (_DEEP_NAP_WAKE_INERTIA if is_deep else _NAP_WAKE_INERTIA)
        wake_kind_tag: SleepKind = "deep_nap" if is_deep else "nap"
    else:
        inertia = None
        wake_kind_tag = ""
    return _replace(
        state,
        stage="awake",
        updated_at=now,
        energy=energy,
        sleep_debt_hours=debt,
        sleep_started_at=None,
        sleep_hours_accumulated=0.0,
        wake_target_at=None,
        disturbed_since=None,
        wake_inertia_until=inertia,
        quiet_since=woke_at,
        sleep_kind=wake_kind_tag,
        sleep_need_hours=8.0,
    )


def _settle_on_activity_wake(
    state: SleepRhythmState,
    timestamp: float,
    *,
    disturbed_first_delivery: bool,
    near_wake: bool,
    rest_stats: tuple[int, float, int] = (0, 0.0, 0),
) -> SleepRhythmState:
    if state.stage == "asleep":
        if state.sleep_kind in ("nap", "deep_nap"):
            return _settle_nap_wake(state, timestamp, interrupted=True, rest_stats=rest_stats)
        slept_hours = max(0.0, (timestamp - state.updated_at) / 3600.0)
        total_hours = state.sleep_hours_accumulated + slept_hours
        energy, debt = _settle_overnight_wake(state, total_sleep_hours=total_hours)
        return _replace(
            state, stage="awake", energy=energy, sleep_debt_hours=debt,
            sleep_started_at=None, sleep_hours_accumulated=0.0,
            disturbed_since=None, wake_inertia_until=None, sleep_kind="",
        )
    if state.stage == "disturbed":
        if not disturbed_first_delivery and near_wake:
            energy, debt = _settle_overnight_wake(state, total_sleep_hours=state.sleep_hours_accumulated)
            return _replace(
                state, stage="awake", energy=energy, sleep_debt_hours=debt,
                sleep_started_at=None, sleep_hours_accumulated=0.0,
                disturbed_since=None, wake_inertia_until=None, sleep_kind="",
            )
        return _replace(
            state, stage="disturbed", disturbed_since=timestamp, wake_inertia_until=None,
        )
    return _replace(state, stage="awake", disturbed_since=None) if state.disturbed_since is not None else state


def _drain_awake_energy(
    energy: float,
    *,
    quiet_anchor: float,
    start: float,
    end: float,
    active: bool,
) -> tuple[float, float]:
    """Return (drain_points, overflow_debt_hours) over [start, end]."""
    if end <= start:
        return 0.0, 0.0
    if active:
        drain = ((end - start) / 3600.0) * _AWAKE_DRAIN_PER_HOUR
    else:
        idle_at = max(start, quiet_anchor + _QUIET_IDLE_THRESHOLD_SECONDS)
        active_end = min(end, idle_at)
        active_sec = max(0.0, active_end - start)
        idle_sec = max(0.0, end - active_end)
        drain = (active_sec / 3600.0) * _AWAKE_DRAIN_PER_HOUR + (idle_sec / 3600.0) * _QUIET_IDLE_DRAIN_PER_HOUR
    overflow = max(0.0, drain - energy)
    return drain, overflow / 10.0


def _sleep_day_for_local(local: datetime, *, debt: float) -> date:
    sleep_day = local.date() if local.hour >= 4 else local.date() - timedelta(days=1)
    if local.hour >= 4:
        prior_day = local.date() - timedelta(days=1)
        _, prior_natural = night_sleep_bounds(prior_day)
        prior_wake = prior_natural + timedelta(minutes=min(120.0, debt * 15.0))
        if local < prior_wake:
            sleep_day = prior_day
    return sleep_day


def _advance_row(
    state: SleepRhythmState,
    now: float,
    *,
    responding: bool,
    unfinished_personal_work: bool,
    enable_sleep: bool,
    rest_stats: tuple[int, float, int] = (0, 0.0, 0),
) -> SleepRhythmState:
    if now < state.updated_at:
        raise ValueError("sleep rhythm time cannot move backwards")
    if state.stage == "asleep":
        return _advance_asleep(state, now, rest_stats=rest_stats)
    if state.stage == "disturbed":
        return _advance_disturbed(
            state, now, responding=responding,
            unfinished_personal_work=unfinished_personal_work, enable_sleep=enable_sleep,
        )
    if state.stage == "wake_buffer":
        return _advance_wake_buffer(state, now)
    return _advance_awake(
        state, now, responding=responding,
        unfinished_personal_work=unfinished_personal_work,
        enable_sleep=enable_sleep, rest_stats=rest_stats,
    )


def _advance_asleep(
    state: SleepRhythmState,
    now: float,
    *,
    rest_stats: tuple[int, float, int] = (0, 0.0, 0),
) -> SleepRhythmState:
    if state.sleep_kind in ("nap", "deep_nap"):
        if state.wake_target_at is not None and now >= state.wake_target_at:
            return _settle_nap_wake(state, now, interrupted=False, rest_stats=rest_stats)
        return _replace(state, updated_at=now)

    asleep_until = min(now, state.wake_target_at) if state.wake_target_at is not None else now
    asleep_hours = max(0.0, (asleep_until - state.updated_at) / 3600.0)
    sleep_hours_accumulated = state.sleep_hours_accumulated + asleep_hours
    release_at = (
        state.wake_target_at + state.wake_buffer_minutes * 60
        if state.wake_target_at is not None else None
    )
    if release_at is not None and now >= release_at:
        settled_energy, settled_debt = _settle_overnight_wake(
            state, total_sleep_hours=sleep_hours_accumulated,
        )
        drain, extra_debt = _drain_awake_energy(
            settled_energy, quiet_anchor=release_at, start=release_at, end=now, active=False,
        )
        return _replace(
            state, stage="awake", sleep_started_at=None, sleep_hours_accumulated=0.0,
            updated_at=now, energy=max(0.0, settled_energy - drain),
            sleep_debt_hours=min(48.0, settled_debt + extra_debt),
            quiet_since=release_at, wake_inertia_until=release_at + _NATURAL_WAKE_INERTIA,
            sleep_kind="",
        )
    if state.wake_target_at is not None and now >= state.wake_target_at:
        settled_energy, settled_debt = _settle_overnight_wake(
            state, total_sleep_hours=sleep_hours_accumulated,
        )
        return _replace(
            state, stage="wake_buffer", sleep_started_at=None, sleep_hours_accumulated=0.0,
            updated_at=now, energy=settled_energy, sleep_debt_hours=settled_debt,
        )
    return _replace(state, updated_at=now, sleep_hours_accumulated=sleep_hours_accumulated)


def _advance_disturbed(
    state: SleepRhythmState,
    now: float,
    *,
    responding: bool,
    unfinished_personal_work: bool,
    enable_sleep: bool,
) -> SleepRhythmState:
    release_at = (
        state.wake_target_at + state.wake_buffer_minutes * 60
        if state.wake_target_at is not None else None
    )
    if state.wake_target_at is not None and now >= state.wake_target_at:
        settled_energy, settled_debt = _settle_overnight_wake(
            state, total_sleep_hours=state.sleep_hours_accumulated,
        )
        woke_at = release_at if (release_at is not None and now >= release_at) else now
        if release_at is not None and now >= release_at:
            drain, extra_debt = _drain_awake_energy(
                settled_energy, quiet_anchor=release_at, start=release_at, end=now, active=False,
            )
            settled_energy = max(0.0, settled_energy - drain)
            settled_debt = min(48.0, settled_debt + extra_debt)
        return _replace(
            state, stage="awake", updated_at=now,
            sleep_started_at=None, sleep_hours_accumulated=0.0,
            disturbed_since=None, wake_inertia_until=woke_at + _NATURAL_WAKE_INERTIA,
            energy=settled_energy, sleep_debt_hours=settled_debt,
            quiet_since=woke_at, last_activity_at=max(state.last_activity_at, woke_at),
            sleep_kind="",
        )
    if state.disturbed_since is not None and now - state.disturbed_since >= 18 * 60:
        near_wake = state.wake_target_at is not None and now >= state.wake_target_at - 60 * 60
        if near_wake:
            settled_energy, settled_debt = _settle_overnight_wake(
                state, total_sleep_hours=state.sleep_hours_accumulated,
            )
            return _replace(
                state, stage="awake", updated_at=now,
                sleep_started_at=None, sleep_hours_accumulated=0.0,
                disturbed_since=None, wake_inertia_until=now + _NATURAL_WAKE_INERTIA,
                energy=settled_energy, sleep_debt_hours=settled_debt,
                quiet_since=now, last_activity_at=now, sleep_kind="",
            )
        if not responding and not unfinished_personal_work and enable_sleep:
            return _replace(
                state, stage="asleep", updated_at=now,
                sleep_started_at=now, disturbed_since=None,
                sleep_kind="overnight",
            )
    return _replace(state, updated_at=now)


def _advance_wake_buffer(state: SleepRhythmState, now: float) -> SleepRhythmState:
    release_at = (
        state.wake_target_at + state.wake_buffer_minutes * 60
        if state.wake_target_at is not None else None
    )
    if release_at is not None and now >= release_at:
        drain, extra_debt = _drain_awake_energy(
            state.energy, quiet_anchor=release_at, start=release_at, end=now, active=False,
        )
        return _replace(
            state, stage="awake", updated_at=now,
            sleep_hours_accumulated=0.0,
            energy=max(0.0, state.energy - drain),
            sleep_debt_hours=min(48.0, state.sleep_debt_hours + extra_debt),
            quiet_since=release_at,
            wake_inertia_until=release_at + _NATURAL_WAKE_INERTIA,
            sleep_kind="",
        )
    return _replace(state, updated_at=now)


def _advance_awake(
    state: SleepRhythmState,
    now: float,
    *,
    responding: bool,
    unfinished_personal_work: bool,
    enable_sleep: bool,
    rest_stats: tuple[int, float, int] = (0, 0.0, 0),
) -> SleepRhythmState:
    local = shanghai_datetime(now)
    busy = responding or unfinished_personal_work
    drain, overflow_debt = _drain_awake_energy(
        state.energy, quiet_anchor=state.last_activity_at, start=state.updated_at, end=now, active=busy,
    )
    energy = max(0.0, state.energy - drain)
    sleep_day = _sleep_day_for_local(local, debt=state.sleep_debt_hours)
    sleep_day_id = sleep_day.isoformat()
    night_offset = _daily_offset(sleep_day_id)
    local_bed, natural_wake = night_sleep_bounds(sleep_day)
    same_night_already_slept = (
        state.wake_target_at is not None
        and shanghai_datetime(state.wake_target_at).date() == natural_wake.date()
    )
    overlap_hours = 0.0
    if not same_night_already_slept:
        overlap_start = max(state.updated_at, local_bed.timestamp())
        overlap_end = min(now, natural_wake.timestamp())
        overlap_hours = max(0.0, overlap_end - overlap_start) / 3600.0
    debt = min(48.0, state.sleep_debt_hours + max(overlap_hours, overflow_debt))

    if enable_sleep and not busy:
        overnight = _try_enter_overnight_sleep(
            state, now, local=local, local_bed=local_bed, natural_wake=natural_wake,
            sleep_day_id=sleep_day_id, night_offset=night_offset,
            same_night_already_slept=same_night_already_slept, energy=energy, debt=debt,
        )
        if overnight is not None:
            return overnight
        deep_nap_state = _try_enter_deep_nap(
            state, now, local=local, local_bed=local_bed, natural_wake=natural_wake,
            night_offset=night_offset, energy=energy, debt=debt, rest_stats=rest_stats,
        )
        if deep_nap_state is not None:
            return deep_nap_state
        nap_state = _try_enter_nap(
            state, now, local=local, local_bed=local_bed, natural_wake=natural_wake,
            night_offset=night_offset, energy=energy, debt=debt, rest_stats=rest_stats,
        )
        if nap_state is not None:
            return nap_state

    wake_inertia = state.wake_inertia_until if (state.wake_inertia_until is None or now < state.wake_inertia_until) else None
    sleep_kind = state.sleep_kind if wake_inertia is not None else ""
    nap_intent = state.nap_intent_at if (state.nap_intent_at is not None and now - state.nap_intent_at < 2 * 3600) else None
    return _replace(
        state, updated_at=now, energy=energy, sleep_debt_hours=debt,
        rhythm_offset_minutes=night_offset,
        wake_inertia_until=wake_inertia,
        sleep_kind=sleep_kind,
        nap_intent_at=nap_intent,
        load_today=state.load_today if sleep_day_iso(now) == sleep_day_iso(state.updated_at) else 0.0,
    )


def _try_enter_overnight_sleep(
    state: SleepRhythmState,
    now: float,
    *,
    local: datetime,
    local_bed: datetime,
    natural_wake: datetime,
    sleep_day_id: str,
    night_offset: int,
    same_night_already_slept: bool,
    energy: float,
    debt: float,
) -> SleepRhythmState | None:
    if same_night_already_slept:
        return None
    sleep_window_open = local_bed <= local < natural_wake
    goodnight_window_open = (local_bed - timedelta(hours=1)) <= local < natural_wake
    explicit_goodnight = (
        state.goodnight_at is not None
        and goodnight_window_open
        and _GOODNIGHT_QUIET_SECONDS <= now - state.goodnight_at < 2 * 3600
        and now - state.quiet_since >= _GOODNIGHT_QUIET_SECONDS
    )
    midnight = datetime.combine(date.fromisoformat(sleep_day_id) + timedelta(days=1), time(0, 0), SHANGHAI_TZ)
    quiet_anchor = max(state.quiet_since, midnight.timestamp())
    quiet_night = sleep_window_open and now - quiet_anchor >= _NIGHT_IDLE_QUIET_SECONDS
    if not (explicit_goodnight or quiet_night):
        return None
    need = compute_sleep_need(energy, debt)
    delay = timedelta(minutes=min(120.0, debt * 15.0))
    wake = natural_wake + delay
    return _replace(
        state, stage="asleep", updated_at=now, energy=energy,
        sleep_debt_hours=debt, sleep_started_at=now,
        sleep_hours_accumulated=0.0, wake_target_at=wake.timestamp(),
        wake_buffer_minutes=_daily_wake_buffer_minutes(sleep_day_id),
        disturbed_since=None, wake_inertia_until=None,
        rhythm_offset_minutes=night_offset, goodnight_at=None, nap_intent_at=None,
        sleep_kind="overnight", sleep_need_hours=need,
    )


def _try_enter_deep_nap(
    state: SleepRhythmState,
    now: float,
    *,
    local: datetime,
    local_bed: datetime,
    natural_wake: datetime,
    night_offset: int,
    energy: float,
    debt: float,
    rest_stats: tuple[int, float, int],
) -> SleepRhythmState | None:
    short_count, _, deep_count = rest_stats
    if deep_count >= _DEEP_NAP_DAILY_MAX_COUNT:
        return None
    if not (10 <= local.hour < 17) or local >= local_bed - timedelta(hours=4):
        return None
    if energy > 0.0 or (short_count < 1 and debt < 2.0):
        return None
    last_local = shanghai_datetime(state.last_activity_at)
    had_daytime_activity = (
        last_local.date() == local.date() and last_local.hour >= 8 and state.load_today > 0.0
    )
    if not (had_daytime_activity or debt >= 2.0):
        return None
    if now - state.quiet_since < _NAP_FATIGUED_QUIET_SECONDS:
        return None
    if state.wake_inertia_until is not None and now - state.wake_inertia_until < 3 * 3600:
        return None
    return _replace(
        state, stage="asleep", updated_at=now, energy=energy,
        sleep_debt_hours=debt, sleep_started_at=now,
        sleep_hours_accumulated=0.0, wake_target_at=now + _DEEP_NAP_DURATION_SECONDS,
        disturbed_since=None, wake_inertia_until=None,
        rhythm_offset_minutes=night_offset, goodnight_at=None, nap_intent_at=None,
        sleep_kind="deep_nap", sleep_need_hours=compute_sleep_need(energy, debt),
    )


def _try_enter_nap(
    state: SleepRhythmState,
    now: float,
    *,
    local: datetime,
    local_bed: datetime,
    natural_wake: datetime,
    night_offset: int,
    energy: float,
    debt: float,
    rest_stats: tuple[int, float, int],
) -> SleepRhythmState | None:
    short_count, short_regen_used, _ = rest_stats
    if short_count >= _SHORT_NAP_DAILY_MAX_COUNT or short_regen_used >= _SHORT_NAP_DAILY_REGEN_CAP:
        return None
    if local.hour >= 21 or local >= local_bed - timedelta(hours=2):
        return None
    explicit_nap = (
        state.nap_intent_at is not None
        and energy < 90.0
        and _NAP_INTENT_QUIET_SECONDS <= now - state.nap_intent_at < 2 * 3600
        and now - state.quiet_since >= _NAP_INTENT_QUIET_SECONDS
    )
    recent_nap_guard = (
        state.wake_inertia_until is None
        or (now - state.wake_inertia_until >= 3 * 3600 and state.last_activity_at >= state.wake_inertia_until)
    )
    last_local = shanghai_datetime(state.last_activity_at)
    had_daytime_activity = (
        last_local.date() == local.date() and last_local.hour >= 8 and state.load_today > 0.0
    )
    fatigued_quiet = (
        10 <= local.hour < 21
        and energy <= 25.0
        and had_daytime_activity
        and now - state.quiet_since >= _NAP_FATIGUED_QUIET_SECONDS
        and recent_nap_guard
    )
    if not (explicit_nap or fatigued_quiet):
        return None
    nap_minutes = 30 + min(30, int(round((25.0 - min(25.0, energy)) * 1.2)))
    return _replace(
        state, stage="asleep", updated_at=now, energy=energy,
        sleep_debt_hours=debt, sleep_started_at=now,
        sleep_hours_accumulated=0.0, wake_target_at=now + nap_minutes * 60,
        disturbed_since=None, wake_inertia_until=None,
        rhythm_offset_minutes=night_offset, goodnight_at=None, nap_intent_at=None,
        sleep_kind="nap", sleep_need_hours=compute_sleep_need(energy, debt),
    )


def night_sleep_bounds(day: date) -> tuple[datetime, datetime]:
    """The physiological bedtime (00:00 ± 45min) and natural wake (08:00 ± 45min) for the sleep day."""
    offset = timedelta(minutes=_daily_offset(day.isoformat()))
    anchor = datetime.combine(day + timedelta(days=1), time(0, 0), SHANGHAI_TZ) + offset
    return anchor, anchor + timedelta(hours=8)


def _daily_offset(day: str) -> int:
    """Stable daily variation in the approved ±45 minute range."""
    digest = hashlib.sha256(day.encode("ascii")).digest()
    return int.from_bytes(digest[:2], "big") % 91 - 45


def _daily_wake_buffer_minutes(sleep_day: str) -> int:
    """Choose a deterministic 5-15 minute buffer for a sleep day."""
    digest = hashlib.sha256(sleep_day.encode("ascii")).digest()
    return 5 + int.from_bytes(digest[2:4], "big") % 11


def _timestamp(value: datetime | float) -> float:
    if isinstance(value, datetime):
        return shanghai_datetime(value).timestamp()
    return float(value)


def _from_row(row: sqlite3.Row) -> SleepRhythmState:
    keys = set(row.keys())
    stage: Stage = row["stage"]
    raw_kind = str(row["sleep_kind"]) if "sleep_kind" in keys else ""
    if raw_kind in ("", "overnight", "nap", "deep_nap"):
        sleep_kind: SleepKind = raw_kind  # type: ignore[assignment]
    else:
        sleep_kind = "overnight" if stage in ("asleep", "disturbed", "wake_buffer") else ""
    if not sleep_kind and stage in ("asleep", "disturbed", "wake_buffer"):
        sleep_kind = "overnight"
    if stage == "awake" and row["wake_inertia_until"] is None and sleep_kind in ("nap", "deep_nap"):
        sleep_kind = ""
    raw_need = float(row["sleep_need_hours"]) if "sleep_need_hours" in keys and row["sleep_need_hours"] is not None else 8.0
    return SleepRhythmState(
        updated_at=float(row["updated_at"]), stage=stage, energy=float(row["energy"]),
        sleep_debt_hours=float(row["sleep_debt_hours"]), sleep_started_at=row["sleep_started_at"],
        sleep_hours_accumulated=float(row["sleep_hours_accumulated"]),
        wake_target_at=row["wake_target_at"], wake_buffer_minutes=int(row["wake_buffer_minutes"]),
        disturbed_since=row["disturbed_since"],
        wake_inertia_until=row["wake_inertia_until"],
        quiet_since=float(row["quiet_since"]),
        goodnight_at=row["goodnight_at"], last_activity_at=float(row["last_activity_at"]),
        load_today=float(row["load_today"]), rhythm_offset_minutes=int(row["rhythm_offset_minutes"]),
        sleep_kind=sleep_kind,
        sleep_need_hours=max(6.0, min(10.0, raw_need)),
    )


def _replace(state: SleepRhythmState, **changes: object) -> SleepRhythmState:
    return replace(state, **changes)
