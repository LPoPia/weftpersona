"""Replayable, physiology-only sleep and energy ledger."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from dataclasses import dataclass, fields, replace
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal

from .clock import SHANGHAI_TZ, shanghai_datetime, sleep_day_date, sleep_day_iso

ActivityLoad = Literal["light", "ordinary", "effortful", "energizing"]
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
_GOODNIGHT_CANCEL_TURNS = 10
_NIGHT_IDLE_QUIET_SECONDS = 60 * 60
_NAP_INTENT_QUIET_SECONDS = 5 * 60
_NAP_FATIGUED_QUIET_SECONDS = 60 * 60
_DEEP_NAP_DURATION_SECONDS = 3 * 3600
_SHORT_NAP_DAILY_MAX_COUNT = 2
_SHORT_NAP_DAILY_REGEN_CAP = 14.0
_DEEP_NAP_DAILY_MAX_COUNT = 1
_BURST_BLOCK_SECONDS = 15 * 60

_CHAT_COSTS: dict[ActivityLoad, float] = {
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


@dataclass(frozen=True, slots=True)
class _NapBudget:
    day: str = ""
    short_count: int = 0
    short_energy: float = 0.0
    deep_count: int = 0


_RHYTHM_LOCK = threading.Lock()
_RUNTIME: dict[tuple[str, str], SleepRhythmState] = {}


def _db_identity(connection: sqlite3.Connection) -> str:
    for _, name, path in connection.execute("PRAGMA database_list"):
        if name == "main" and path:
            return str(Path(path).resolve())
    return f"mem:{id(connection)}"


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
    quiet_since: float
    last_activity_at: float
    rhythm_offset_minutes: int
    stage: Stage = "awake"
    energy: float = 75.0
    sleep_debt_hours: float = 0.0
    sleep_started_at: float | None = None
    sleep_hours_accumulated: float = 0.0
    wake_target_at: float | None = None
    wake_buffer_minutes: int = 10
    disturbed_since: float | None = None
    wake_inertia_until: float | None = None
    goodnight_at: float | None = None
    goodnight_chat_turns: int = 0
    load_today: float = 0.0
    sleep_kind: SleepKind = ""
    sleep_need_hours: float = 8.0
    disturbed_turn: int = 0
    wake_fade_turn: int = 0
    nap_intent_at: float | None = None
    nap_budget: _NapBudget = _NapBudget()

    def restore_transient(self, last: SleepRhythmState | None) -> SleepRhythmState:
        if last is None:
            return self
        same_wake = (self.sleep_kind, self.wake_inertia_until) == (
            last.sleep_kind,
            last.wake_inertia_until,
        )
        return replace(
            self,
            nap_budget=last.nap_budget,
            nap_intent_at=last.nap_intent_at if self.stage == "awake" else None,
            wake_fade_turn=last.wake_fade_turn
            if self.stage == "awake" and same_wake
            else 0,
            disturbed_turn=last.disturbed_turn
            if (
                self.stage == last.stage == "disturbed"
                and self.sleep_started_at == last.sleep_started_at
            )
            else 0,
        )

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
        return min(120.0, max(0.0, self.sleep_debt_hours) * 30.0)

    @property
    def is_nap(self) -> bool:
        return self.stage == "asleep" and self.sleep_kind in ("nap", "deep_nap")

    def wake_message_threshold(self, arrived_at: float) -> int:
        if self.is_nap:
            return 1
        return 2 if _near_wake(self, arrived_at) else 4

    @property
    def accepts_messages_at(self) -> float | None:
        if self.wake_target_at is None or self.stage not in ("asleep", "wake_buffer"):
            return None
        return self.wake_target_at + (
            0 if self.is_nap else self.wake_buffer_minutes * 60
        )

    @property
    def disturbance_turn_guess(self) -> int:
        if self.stage != "disturbed":
            return 0
        return (
            1
            if self.disturbed_since is not None
            and self.last_activity_at < self.disturbed_since
            else 2
        )

    @property
    def effective_disturbed_turn(self) -> int:
        return (
            (self.disturbed_turn or self.disturbance_turn_guess)
            if self.stage == "disturbed"
            else 0
        )

    @property
    def effective_wake_turn(self) -> int:
        return self.wake_fade_turn or 1

    def wake_kind(self, now: float) -> WakeKind:
        if self.stage == "disturbed":
            return "disturbed" if self.effective_disturbed_turn <= 2 else ""
        if self.is_nap:
            return ""
        release = self.accepts_messages_at
        if release is not None and release <= now < release + _NATURAL_WAKE_INERTIA:
            return "overnight"
        if (
            self.stage != "awake"
            or self.wake_inertia_until is None
            or now >= self.wake_inertia_until
        ):
            return ""
        turns = self.effective_wake_turn
        if turns > (2 if self.sleep_kind == "deep_nap" else 1):
            return ""
        return self.sleep_kind or "overnight"

    def projected(self, now: float, *, busy: bool) -> SleepRhythmState:
        """Apply the live clock rules to an existing snapshot without recording a transition."""
        return _advance_row(
            self,
            max(now, self.updated_at),
            busy=busy,
            enable_sleep=True,
        )


@dataclass(frozen=True)
class ClockTick:
    now: datetime | float
    busy: bool
    enable_sleep: bool
    ignore_stale_clock: bool = False


@dataclass(frozen=True)
class DeliveredActivity:
    now: datetime | float
    load: ActivityLoad
    goodnight: bool = False
    nap: bool = False
    event_kind: ActivityEventKind = "chat"
    focus_minutes: float = 0.0
    interrupts_quiet: bool = True

    def __post_init__(self) -> None:
        if self.load not in _CHAT_COSTS:
            raise ValueError(f"unsupported activity load: {self.load}")
        if self.event_kind not in _EVENT_BASE_COSTS:
            raise ValueError(f"unsupported activity event_kind: {self.event_kind}")


@dataclass(frozen=True)
class InboundActivity:
    now: float
    busy: bool
    maintainer_message_id: str
    held_signals: tuple[tuple[str, float], ...]

    def interrupts(self, state: SleepRhythmState) -> bool:
        if (
            not self.maintainer_message_id
            or state.stage != "asleep"
            or state.sleep_started_at is None
            or state.wake_target_at is None
        ):
            return False
        floor = max(state.sleep_started_at, self.now - 150)
        signals = {
            message_id
            for message_id, arrived_at in self.held_signals
            if message_id and floor <= arrived_at <= self.now
        }
        # The current message can start a nap and immediately interrupt it.
        signals.add(self.maintainer_message_id)
        return len(signals) >= state.wake_message_threshold(self.now)


_PERSISTED_FIELDS = tuple(
    field.name
    for field in fields(SleepRhythmState)
    if field.name
    not in ("disturbed_turn", "wake_fade_turn", "nap_intent_at", "nap_budget")
)
_UPSERT = (
    f"INSERT INTO sleep_rhythm_state (profile_key, {', '.join(_PERSISTED_FIELDS)}) "
    f"VALUES ({', '.join('?' for _ in range(len(_PERSISTED_FIELDS) + 1))}) "
    "ON CONFLICT(profile_key) DO UPDATE SET "
    + ", ".join(f"{name}=excluded.{name}" for name in _PERSISTED_FIELDS)
)


class SleepRhythmStore:
    """Owns one profile's physiology row; each public mutation is atomic."""

    def __init__(self, connection: sqlite3.Connection, profile_key: str) -> None:
        if not profile_key:
            raise ValueError("profile_key is required")
        self._connection = connection
        self._profile_key = profile_key
        self._key = (_db_identity(connection), profile_key)

    def _read(self) -> SleepRhythmState | None:
        row = self._connection.execute(
            "SELECT * FROM sleep_rhythm_state WHERE profile_key=?", (self._profile_key,)
        ).fetchone()
        if row is None:
            return None
        keys = set(row.keys())
        values = {name: row[name] for name in _PERSISTED_FIELDS if name in keys}
        kind = values.get("sleep_kind")
        if values["stage"] in ("asleep", "disturbed", "wake_buffer"):
            if kind not in ("overnight", "nap", "deep_nap"):
                kind = "overnight"
        elif kind not in ("", "overnight", "nap", "deep_nap") or (
            values["wake_inertia_until"] is None and kind in ("nap", "deep_nap")
        ):
            kind = ""
        need = values.get("sleep_need_hours")
        values.update(
            sleep_kind=kind,
            sleep_need_hours=max(
                6.0, min(10.0, float(need) if need is not None else 8.0)
            ),
            goodnight_chat_turns=max(0, int(values.get("goodnight_chat_turns") or 0)),
        )
        return SleepRhythmState(**values)

    def view(self) -> SleepRhythmState | None:
        """Read the persisted snapshot without advancing time or changing state."""
        with _RHYTHM_LOCK:
            if state := self._read():
                return state.restore_transient(_RUNTIME.get(self._key))
            return None

    def apply(
        self, event: ClockTick | DeliveredActivity | InboundActivity
    ) -> SleepRhythmState:
        timestamp = _timestamp(event.now)
        with _RHYTHM_LOCK:
            with self._connection:
                self._connection.execute("BEGIN IMMEDIATE")
                stored = self._read()
                before = (
                    stored.restore_transient(_RUNTIME.get(self._key))
                    if stored is not None
                    else SleepRhythmState(
                        timestamp,
                        timestamp,
                        timestamp,
                        night_window(sleep_day_date(timestamp)).offset_minutes,
                    )
                )
                state = _transition(before, timestamp, event)
                changed = stored is None or state is not before
                if changed:
                    self._connection.execute(
                        _UPSERT,
                        (
                            self._profile_key,
                            *(getattr(state, name) for name in _PERSISTED_FIELDS),
                        ),
                    )
            if changed:
                _RUNTIME[self._key] = state
            if state.stage != "awake" and state.nap_intent_at is not None:
                return replace(state, nap_intent_at=None)
            return state


def _transition(
    before: SleepRhythmState,
    timestamp: float,
    event: ClockTick | DeliveredActivity | InboundActivity,
) -> SleepRhythmState:
    if isinstance(event, DeliveredActivity) and timestamp < before.updated_at:
        return _apply_delivery(before, before, timestamp, event)
    if (
        isinstance(event, ClockTick)
        and event.ignore_stale_clock
        and timestamp <= before.updated_at
    ):
        return before
    busy, enable_sleep = False, False
    if isinstance(event, ClockTick):
        busy, enable_sleep = event.busy, event.enable_sleep
    elif isinstance(event, InboundActivity):
        timestamp = max(timestamp, before.updated_at)
        busy, enable_sleep = event.busy, True

    delivered = isinstance(event, DeliveredActivity)
    advanced = _advance_row(
        before,
        timestamp,
        busy=busy,
        enable_sleep=enable_sleep,
        # Late delivery after a natural wake does not consume an additional clock slot.
        count_natural_nap=not delivered,
    )
    interrupted = isinstance(event, InboundActivity) and event.interrupts(advanced)
    state = (
        _settle_nap_wake(advanced, timestamp, interrupted=True, count_slot=True)
        if advanced.is_nap and (interrupted or delivered)
        else advanced
    )
    if isinstance(event, DeliveredActivity):
        state = _apply_delivery(
            advanced, _settle_on_activity_wake(state, timestamp), timestamp, event
        )
        if state.stage == "disturbed":
            return replace(state, disturbed_turn=state.effective_disturbed_turn + 1)
        return _finish_wake_fade(advanced, state, timestamp)
    elif interrupted:
        if advanced.is_nap:
            state = replace(
                state,
                energy=max(0.0, round(state.energy - 0.2, 4)),
                last_activity_at=timestamp,
                quiet_since=timestamp,
            )
        else:
            state = replace(
                state,
                stage="disturbed",
                energy=max(0.0, state.energy - 0.5),
                disturbed_since=timestamp,
                disturbed_turn=1,
            )
    return state


def _finish_wake_fade(
    before: SleepRhythmState,
    after: SleepRhythmState,
    timestamp: float,
) -> SleepRhythmState:
    if after.stage != "awake" or after.wake_inertia_until is None:
        return after
    if not (
        before.is_nap
        or (
            before.stage == "awake"
            and before.wake_inertia_until is not None
            and timestamp < before.wake_inertia_until
        )
    ):
        return after
    if after.sleep_kind == "deep_nap" and after.wake_fade_turn < 2:
        return replace(after, wake_fade_turn=2)
    return replace(after, wake_inertia_until=None, wake_fade_turn=0, sleep_kind="")


def _apply_delivery(
    before: SleepRhythmState,
    settled: SleepRhythmState,
    timestamp: float,
    event: DeliveredActivity,
) -> SleepRhythmState:
    live = timestamp >= before.updated_at
    current_day = live or sleep_day_iso(timestamp) == sleep_day_iso(before.updated_at)
    interval = timestamp - before.last_activity_at
    cost, debt = _compute_activity_impact(
        event,
        before.energy,
        before.load_today if current_day else 0.0,
        since_last=max(0.0, interval) if live else abs(interval),
    )
    state = replace(
        settled,
        energy=round(max(0.0, settled.energy - cost), 4),
        sleep_debt_hours=min(48.0, settled.sleep_debt_hours + debt),
        load_today=round(before.load_today + cost, 2)
        if current_day
        else before.load_today,
    )
    # A receipt for yesterday can still incur a cost, but today's clock and cues win.
    if not current_day or (not live and timestamp < before.last_activity_at):
        return state
    if not event.interrupts_quiet and not event.goodnight and not event.nap:
        return state
    goodnight = state.goodnight_at
    goodnight_turns = state.goodnight_chat_turns
    nap = state.nap_intent_at
    if event.goodnight:
        goodnight = timestamp
        goodnight_turns = 0
    elif event.interrupts_quiet and goodnight is not None and timestamp >= goodnight:
        next_turns = goodnight_turns + 1
        if next_turns >= _GOODNIGHT_CANCEL_TURNS:
            goodnight = None
            goodnight_turns = 0
        else:
            goodnight_turns = next_turns
    if event.nap or live or (nap is not None and timestamp >= nap):
        nap = _resolve_nap_anchor(timestamp) if event.nap else None
    return replace(
        state,
        last_activity_at=timestamp,
        quiet_since=timestamp
        if live or state.stage in ("awake", "disturbed")
        else state.quiet_since,
        disturbed_since=timestamp
        if not live and state.stage == "disturbed"
        else state.disturbed_since,
        goodnight_at=goodnight,
        goodnight_chat_turns=goodnight_turns,
        nap_intent_at=nap,
    )


def _resolve_nap_anchor(timestamp: float) -> float | None:
    local = shanghai_datetime(timestamp)
    return (
        timestamp
        if _short_nap_in_time(local, night_window_for(local, delay_minutes=0).bedtime)
        else None
    )


def _attenuate_daily_cost(load_today: float, raw_cost: float) -> float:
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
    event: DeliveredActivity,
    current_energy: float,
    load_today: float,
    *,
    since_last: float,
) -> tuple[float, float]:
    if event.event_kind == "chat":
        raw_cost = _CHAT_COSTS[event.load]
    else:
        raw_cost = _EVENT_BASE_COSTS[event.event_kind] + min(
            1.8, max(0.0, event.focus_minutes) * 0.03
        )
        if since_last < _BURST_BLOCK_SECONDS and load_today > 0.0:
            raw_cost *= 0.5
    applied = _attenuate_daily_cost(load_today, raw_cost)
    heavy = event.event_kind != "chat" or event.load == "effortful"
    overflow = max(0.0, applied - current_energy)
    if current_energy <= 0.0 and heavy:
        overflow = max(overflow, raw_cost * 0.25)
    multiplier = 1.35 if heavy else 1.0
    overflow_debt = (overflow * multiplier) / 10.0 if overflow > 0.0 else 0.0
    return applied, overflow_debt


def _settle_nap_wake(
    state: SleepRhythmState,
    now: float,
    *,
    interrupted: bool,
    count_slot: bool,
) -> SleepRhythmState:
    energy_before = state.energy
    budget = state.nap_budget
    start = (
        state.sleep_started_at
        if state.sleep_started_at is not None
        else state.updated_at
    )
    end = min(now, state.wake_target_at) if state.wake_target_at is not None else now
    hours = max(0.0, (end - start) / 3600)
    deep = state.sleep_kind == "deep_nap"
    if hours >= 5 / 60:
        gain_cap = (
            24.0 if deep else max(0.0, _SHORT_NAP_DAILY_REGEN_CAP - budget.short_energy)
        )
        gain = min(gain_cap, round(hours * (8 if deep else 7), 1))
        debt = min(1.5 if deep else 0.5, hours * 0.5)
        state = replace(
            state,
            energy=min(45.0 if deep else 90.0, round(state.energy + gain, 1)),
            sleep_debt_hours=max(0.0, round(state.sleep_debt_hours - debt, 2)),
        )
    inertia = (
        (_DEEP_NAP_WAKE_INERTIA if deep else _NAP_WAKE_INERTIA) if interrupted else 0
    )
    woke = _wake(
        replace(state, wake_target_at=None, sleep_need_hours=8.0),
        now,
        now if interrupted else end,
        inertia=inertia,
        kind=state.sleep_kind if interrupted else "",
    )
    if not count_slot:
        return woke
    if deep:
        budget = replace(budget, deep_count=budget.deep_count + 1)
    else:
        budget = replace(
            budget,
            short_count=budget.short_count + 1,
            short_energy=round(
                budget.short_energy + max(0.0, woke.energy - energy_before), 2
            ),
        )
    return replace(woke, nap_budget=budget)


def _wake(
    state: SleepRhythmState,
    now: float,
    woke_at: float,
    *,
    inertia: int,
    kind: SleepKind = "",
) -> SleepRhythmState:
    drain, debt = _drain_awake_energy(state.energy, woke_at, woke_at, now, busy=False)
    return replace(
        state,
        stage="awake",
        updated_at=now,
        energy=max(0.0, state.energy - drain),
        sleep_debt_hours=min(48.0, state.sleep_debt_hours + debt),
        sleep_started_at=None,
        sleep_hours_accumulated=0.0,
        disturbed_since=None,
        disturbed_turn=0,
        quiet_since=woke_at,
        wake_inertia_until=woke_at + inertia if inertia else None,
        wake_fade_turn=int(bool(inertia)),
        nap_intent_at=None,
        sleep_kind=kind,
    )


def _settle_on_activity_wake(
    state: SleepRhythmState,
    timestamp: float,
) -> SleepRhythmState:
    if state.stage == "disturbed" and (
        state.disturbance_turn_guess == 1 or not _near_wake(state, timestamp)
    ):
        return replace(state, disturbed_since=timestamp, wake_inertia_until=None)
    if state.stage in ("asleep", "disturbed"):
        return _wake(_overnight_recovery(state), timestamp, timestamp, inertia=0)
    return (
        replace(state, stage="awake", disturbed_since=None)
        if state.disturbed_since is not None
        else state
    )


def _drain_awake_energy(
    energy: float,
    anchor: float,
    start: float,
    end: float,
    *,
    busy: bool,
) -> tuple[float, float]:
    active_end = (
        end if busy else min(end, max(start, anchor + _QUIET_IDLE_THRESHOLD_SECONDS))
    )
    active = max(0.0, active_end - start)
    idle = max(0.0, end - active_end)
    drain = (active / 3600) * _AWAKE_DRAIN_PER_HOUR + (
        idle / 3600
    ) * _QUIET_IDLE_DRAIN_PER_HOUR
    return drain, max(0.0, drain - energy) / 10.0


def night_window_for(
    local: datetime,
    *,
    delay_minutes: float,
    energy: float | None = None,
    sleep_debt_hours: float = 0.0,
) -> NightWindow:
    prior = night_window(
        local.date() - timedelta(days=1),
        energy=energy,
        sleep_debt_hours=sleep_debt_hours,
    )
    if local < prior.wake + timedelta(minutes=delay_minutes):
        return prior
    return night_window(
        local.date(),
        energy=energy,
        sleep_debt_hours=sleep_debt_hours,
    )


def _advance_row(
    state: SleepRhythmState,
    now: float,
    *,
    busy: bool,
    enable_sleep: bool,
    count_natural_nap: bool = True,
) -> SleepRhythmState:
    if now < state.updated_at:
        raise ValueError("sleep rhythm time cannot move backwards")
    day = sleep_day_iso(now)
    if state.nap_budget.day != day:
        state = replace(state, nap_budget=_NapBudget(day))
    if state.stage == "awake":
        return _advance_awake(state, now, busy=busy, enable_sleep=enable_sleep)
    target = state.wake_target_at
    reached = target is not None and now >= target
    if state.is_nap:
        if reached:
            return _settle_nap_wake(
                state, now, interrupted=False, count_slot=count_natural_nap
            )
        return replace(state, updated_at=now)
    release = target + state.wake_buffer_minutes * 60 if target is not None else None
    ready_at = release if release is not None and now >= release else None
    if state.stage == "asleep":
        end = min(now, target) if target is not None else now
        hours = state.sleep_hours_accumulated + max(0.0, end - state.updated_at) / 3600
        state = replace(state, updated_at=now, sleep_hours_accumulated=hours)
        if not reached:
            return state
        state = replace(_overnight_recovery(state), stage="wake_buffer")
    if state.stage == "wake_buffer" and ready_at is not None:
        return _wake(state, now, ready_at, inertia=_NATURAL_WAKE_INERTIA)
    if state.stage == "wake_buffer":
        return replace(state, updated_at=now)
    quiet = state.disturbed_since is not None and now - state.disturbed_since >= 18 * 60
    if reached or (quiet and _near_wake(state, now)):
        woke_at = ready_at if ready_at is not None else now
        settled = replace(
            _overnight_recovery(state),
            last_activity_at=max(state.last_activity_at, woke_at),
        )
        return _wake(settled, now, woke_at, inertia=_NATURAL_WAKE_INERTIA)
    if quiet and enable_sleep and not busy:
        return replace(
            state,
            stage="asleep",
            updated_at=now,
            sleep_started_at=now,
            disturbed_since=None,
            disturbed_turn=0,
            nap_intent_at=None,
            sleep_kind="overnight",
        )
    return replace(state, updated_at=now)


def _near_wake(state: SleepRhythmState, now: float) -> bool:
    return state.wake_target_at is not None and now >= state.wake_target_at - 3600


def _overnight_recovery(state: SleepRhythmState) -> SleepRhythmState:
    return replace(
        state,
        energy=_settle_overnight_energy(
            state.sleep_hours_accumulated, state.sleep_need_hours
        ),
        sleep_debt_hours=0.0,
        sleep_started_at=None,
        sleep_hours_accumulated=0.0,
    )


def _advance_awake(
    state: SleepRhythmState,
    now: float,
    *,
    busy: bool,
    enable_sleep: bool,
) -> SleepRhythmState:
    local = shanghai_datetime(now)
    base_window = night_window_for(local, delay_minutes=state.catchup_delay_minutes)
    already_slept = (
        state.wake_target_at is not None
        and shanghai_datetime(state.wake_target_at).date() == base_window.wake.date()
    )
    # Anchor late-night debt accrual to the fixed daily baseline to prevent cliff slippage.
    missed_hours = (
        0.0
        if already_slept
        else max(
            0.0,
            min(now, base_window.wake.timestamp())
            - max(state.updated_at, base_window.bedtime.timestamp()),
        )
        / 3600
    )
    drain, debt = _drain_awake_energy(
        state.energy, state.last_activity_at, state.updated_at, now, busy=busy
    )
    next_energy = max(0.0, state.energy - drain)
    next_debt = min(48.0, state.sleep_debt_hours + max(missed_hours, debt))
    window = night_window(
        base_window.day, energy=next_energy, sleep_debt_hours=next_debt
    )
    bed, wake = window.bedtime, window.wake
    advanced = replace(
        state,
        updated_at=now,
        energy=next_energy,
        sleep_debt_hours=next_debt,
        rhythm_offset_minutes=window.offset_minutes,
    )
    if enable_sleep and not busy:
        quiet_for = now - state.quiet_since
        explicit_goodnight = (
            state.goodnight_at is not None
            and bed - timedelta(hours=1) <= local < wake
            and _GOODNIGHT_QUIET_SECONDS <= now - state.goodnight_at < 7200
            and quiet_for >= _GOODNIGHT_QUIET_SECONDS
        )
        # PR #170 contract: without an explicit goodnight, quiet-idle fallback
        # waits at least 60m after midnight (earliest 01:00) so it never swallows
        # a spoken/scheduled goodnight; dynamic bedtime shifts govern live
        # explicit-goodnight admission (bed - 1h .. wake) and rhythm_offset_minutes.
        quiet_night = (
            bed <= local < wake
            and now - max(state.quiet_since, window.midnight.timestamp())
            >= _NIGHT_IDLE_QUIET_SECONDS
        )
        if not already_slept and (explicit_goodnight or quiet_night):
            wake += timedelta(minutes=advanced.catchup_delay_minutes)
            # Hard-cap a single overnight sleep at 10 hours from actual sleep start
            # so an early goodnight plus high-debt catchup never exceeds ~10h.
            wake_at = min(wake.timestamp(), advanced.updated_at + 10 * 3600)
            return _enter_sleep(
                advanced,
                "overnight",
                wake_at,
                buffer=window.buffer_minutes,
            )
        if (nap := _nap_target(advanced, local, bed, quiet_for)) is not None:
            kind, ends = nap
            return _enter_sleep(advanced, kind, ends)
    inertia = state.wake_inertia_until
    if inertia is not None and now >= inertia:
        inertia = None
    nap_intent = state.nap_intent_at
    if nap_intent is not None and now - nap_intent >= 7200:
        nap_intent = None
    goodnight_at = state.goodnight_at
    goodnight_chat_turns = state.goodnight_chat_turns
    if goodnight_at is not None and now - goodnight_at >= 7200:
        goodnight_at = None
        goodnight_chat_turns = 0
    return replace(
        advanced,
        wake_inertia_until=inertia,
        wake_fade_turn=state.wake_fade_turn if inertia is not None else 0,
        sleep_kind=state.sleep_kind if inertia is not None else "",
        goodnight_at=goodnight_at,
        goodnight_chat_turns=goodnight_chat_turns,
        nap_intent_at=nap_intent,
        load_today=state.load_today
        if state.nap_budget.day == sleep_day_iso(state.updated_at)
        else 0.0,
    )


def _nap_target(
    state: SleepRhythmState,
    local: datetime,
    bed: datetime,
    quiet_for: float,
) -> tuple[SleepKind, float] | None:
    budget = state.nap_budget
    last_local = shanghai_datetime(state.last_activity_at)
    daytime_activity = (
        last_local.date() == local.date()
        and last_local.hour >= 8
        and state.load_today > 0
    )
    energy, debt, now = state.energy, state.sleep_debt_hours, state.updated_at
    rested = state.wake_inertia_until
    avoid_repeat = rested is None or now - rested >= 3 * 3600
    rested_hour = quiet_for >= _NAP_FATIGUED_QUIET_SECONDS and avoid_repeat
    if (
        budget.deep_count < _DEEP_NAP_DAILY_MAX_COUNT
        and 10 <= local.hour < 17
        and local < bed - timedelta(hours=4)
        and energy <= 0.0
        and (budget.short_count >= 1 or debt >= 2.0)
        and (daytime_activity or debt >= 2.0)
        and rested_hour
    ):
        return "deep_nap", now + _DEEP_NAP_DURATION_SECONDS
    if (
        budget.short_count >= _SHORT_NAP_DAILY_MAX_COUNT
        or budget.short_energy >= _SHORT_NAP_DAILY_REGEN_CAP
        or not _short_nap_in_time(local, bed)
    ):
        return None
    explicit = (
        state.nap_intent_at is not None
        and energy < 90.0
        and _NAP_INTENT_QUIET_SECONDS <= now - state.nap_intent_at < 7200
        and quiet_for >= _NAP_INTENT_QUIET_SECONDS
    )
    fatigued = (
        local.hour >= 10
        and energy <= 25.0
        and daytime_activity
        and rested_hour
        and (rested is None or state.last_activity_at >= rested)
    )
    if not (explicit or fatigued):
        return None
    minutes = 30 + min(30, int(round((25.0 - min(25.0, energy)) * 1.2)))
    return "nap", now + minutes * 60


def _short_nap_in_time(local: datetime, bed: datetime) -> bool:
    return local.hour < 21 and local < bed - timedelta(hours=2)


def _enter_sleep(
    state: SleepRhythmState,
    kind: SleepKind,
    wake_at: float,
    *,
    buffer: int | None = None,
) -> SleepRhythmState:
    return replace(
        state,
        stage="asleep",
        sleep_started_at=state.updated_at,
        sleep_hours_accumulated=0.0,
        wake_target_at=wake_at,
        wake_buffer_minutes=state.wake_buffer_minutes if buffer is None else buffer,
        disturbed_since=None,
        disturbed_turn=0,
        wake_inertia_until=None,
        wake_fade_turn=0,
        goodnight_at=None,
        goodnight_chat_turns=0,
        nap_intent_at=None,
        sleep_kind=kind,
        sleep_need_hours=compute_sleep_need(state.energy, state.sleep_debt_hours),
    )


@dataclass(frozen=True, slots=True)
class NightWindow:
    day: date
    midnight: datetime
    bedtime: datetime
    wake: datetime
    offset_minutes: int
    buffer_minutes: int


def state_bedtime_offset_minutes(energy: float, sleep_debt_hours: float) -> float:
    """Compute bounded [-20, +20] minute bedtime shift from energy and sleep debt."""
    current_energy = max(0.0, float(energy))
    debt = max(0.0, float(sleep_debt_hours))
    if debt > 0.0 or current_energy < 20.0:
        energy_term = -(20.0 - min(20.0, current_energy)) * 0.75
        debt_term = -debt * 10.0
        return max(-20.0, energy_term + debt_term)
    if current_energy >= 40.0:
        return min(20.0, (current_energy - 40.0) * 2.0)
    return 0.0


@lru_cache(maxsize=16)
def _base_night_window(day: date) -> NightWindow:
    """Stable daily baseline bedtime offset (±25 minutes) and wake buffer (5–15 minutes)."""
    digest = hashlib.sha256(day.isoformat().encode("ascii")).digest()
    offset = int.from_bytes(digest[:2], "big") % 51 - 25
    buffer = 5 + int.from_bytes(digest[2:4], "big") % 11
    midnight = datetime.combine(day + timedelta(days=1), time(), SHANGHAI_TZ)
    bedtime = midnight + timedelta(minutes=offset)
    return NightWindow(
        day, midnight, bedtime, bedtime + timedelta(hours=8), offset, buffer
    )


def night_window(
    day: date,
    *,
    energy: float | None = None,
    sleep_debt_hours: float = 0.0,
) -> NightWindow:
    """Bedtime window combining ±25m daily jitter with ±20m state shift, clamped to ±45m."""
    base = _base_night_window(day)
    if energy is None and sleep_debt_hours <= 0.0:
        return base
    state_offset = state_bedtime_offset_minutes(
        30.0 if energy is None else energy,
        sleep_debt_hours,
    )
    total_offset = max(-45.0, min(45.0, base.offset_minutes + state_offset))
    bedtime = base.midnight + timedelta(minutes=total_offset)
    return NightWindow(
        day,
        base.midnight,
        bedtime,
        bedtime + timedelta(hours=8),
        int(round(total_offset)),
        base.buffer_minutes,
    )


def _timestamp(value: datetime | float) -> float:
    if isinstance(value, datetime):
        return shanghai_datetime(value).timestamp()
    return float(value)
