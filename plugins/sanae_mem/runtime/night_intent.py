"""Eligibility and validation for the profile's quiet nightly planning turn."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import re

from ..infra.auxiliary import try_load_braced_json

from ..infra.clock import SHANGHAI_TZ, shanghai_datetime, sleep_day_date
from ..infra.sleep_rhythm import SleepRhythmState, night_sleep_bounds


@dataclass(frozen=True)
class NightEligibility:
    sleep_day: date
    asleep: bool


def night_eligibility(state: SleepRhythmState, now: float) -> NightEligibility | None:
    local = shanghai_datetime(now)
    if state.stage == "asleep" and state.sleep_kind == "overnight" and state.sleep_started_at is not None:
        if now - max(state.sleep_started_at, state.quiet_since) < 15 * 60:
            return None
        started = shanghai_datetime(state.sleep_started_at)
        day = sleep_day_date(started)
        if started.date() == day and state.wake_target_at is not None:
            prior_night = day - timedelta(days=1)
            _, natural_wake = night_sleep_bounds(prior_night)
            delayed_wake = natural_wake + timedelta(minutes=state.catchup_delay_minutes)
            if started < delayed_wake and shanghai_datetime(state.wake_target_at).date() == day:
                day = prior_night
        return NightEligibility(day, asleep=True)
    if state.stage == "awake" and time(3, 30) <= local.time() < time(4):
        return NightEligibility(sleep_day_date(local), asleep=False)
    return None


@dataclass(frozen=True)
class NightIntent:
    journal: str
    free_think: tuple[datetime, ...]
    public_browse: datetime | None
    defaulted: bool
    afterglow: str = ""


def _parse_time(day: date, raw: object) -> datetime:
    if not isinstance(raw, str) or len(raw) != 5 or raw[2] != ":":
        raise ValueError("Expected HH:MM")
    when = time.fromisoformat(raw)
    return datetime.combine(day, when, tzinfo=SHANGHAI_TZ)


def _decoded_payload(text: str) -> dict[str, object]:
    return try_load_braced_json(text) or {}


def _clean_afterglow(raw: object) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = re.sub(r"\s+", " ", raw).strip()
    if not cleaned:
        return ""
    return cleaned[:160]


def night_intent(
    text: str, eligibility: NightEligibility, state: SleepRhythmState, now: float,
) -> NightIntent:
    """Accept up to three quiet slots and one public slot safely inside the next awake window."""
    day = eligibility.sleep_day + timedelta(days=1)
    _, morning = night_sleep_bounds(eligibility.sleep_day)
    bedtime, _ = night_sleep_bounds(day)
    earliest = morning + timedelta(minutes=state.catchup_delay_minutes + 15)
    if eligibility.asleep and state.accepts_messages_at is not None:
        earliest = max(earliest, shanghai_datetime(state.accepts_messages_at))
    earliest = max(earliest, shanghai_datetime(now))

    payload = _decoded_payload(text)
    journal = payload.get("journal")
    note = journal.strip() if isinstance(journal, str) else ""
    afterglow = _clean_afterglow(payload.get("afterglow"))
    free_raw, browse_raw = payload.get("free_think"), payload.get("public_browse")
    try:
        if not isinstance(free_raw, list) or len(free_raw) > 3 or "public_browse" not in payload:
            raise ValueError("Missing or invalid time choices")
        free = tuple(sorted(_parse_time(day, choice) for choice in free_raw))
        browse = _parse_time(day, browse_raw) if browse_raw is not None else None
        points = list(free)
        if browse is not None:
            points.append(browse)
        ordered = sorted(points)
        if any(not earliest <= point < bedtime for point in ordered):
            raise ValueError("Time choice outside the awake window")
        if any(right - left < timedelta(minutes=30) for left, right in zip(ordered, ordered[1:])):
            raise ValueError("Activity slots must keep a half-hour gap")
        return NightIntent(note, free, browse, defaulted=False, afterglow=afterglow)
    except ValueError:
        default_free = tuple(
            point for hour in (10, 16, 22)
            if earliest <= (point := datetime.combine(day, time(hour), SHANGHAI_TZ)) < bedtime
        )
        default_browse = datetime.combine(day, time(14), SHANGHAI_TZ)
        return NightIntent(
            note, default_free, default_browse if earliest <= default_browse < bedtime else None,
            defaulted=True, afterglow=afterglow,
        )