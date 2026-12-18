"""Numeric settlement of the six backdrop axes on the frozen hundredth grid."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

from .clock import shanghai_datetime, sleep_day_date

Tension = Literal["play", "relaxed", "mild_tense", "mid_tense", "high_tense", "tired"]
TENSION_TAGS: dict[Tension, str] = {
    "play": "玩心高",
    "relaxed": "松弛、自在",
    "mild_tense": "略微局促、不自在",
    "mid_tense": "神经紧绷、悬着心",
    "high_tense": "高度紧绷、心里发慌",
    "tired": "困倦疲惫、没劲折腾",
}

MOOD = (
    (-100, "难过沉重"),
    (-75, "不快"),
    (-45, "微闷"),
    (-15, "平静"),
    (15, "微暖"),
    (50, "喜悦"),
)
DELTA = ((-200, "骤降"), (-59, "渐降"), (-19, "平稳"), (15, "渐升"), (45, "骤升"))
DOM = ((0, "处被动没底气"), (28, "略落下风"), (45, "平实对等"), (58, "占主动有底气"))
DEFENSE = ((0, "毫无防备"), (20, "微起防备"), (55, "高防备"))
FOCUS = ((0, "心思大半还在自己手头事上"), (35, "两边兼顾"), (65, "心思全在他身上"))
_FOUR_HOURS = 4 * 3600


@dataclass(frozen=True)
class GlobalMood:
    mood: int = 0
    focus_out: int = 50
    tension: Tension = "relaxed"
    at: float = 0.0
    conflict: bool = False


@dataclass(frozen=True)
class PrivateMood:
    dom: int = 55
    defense: int = 0
    at: float = 0.0
    conflict: bool = False


@dataclass(frozen=True)
class MoodAxes:
    head: GlobalMood = GlobalMood()
    private: PrivateMood | None = None
    delta: int = 0

    def assessment_values(self) -> dict[str, float | str]:
        values: dict[str, float | str] = {
            "mood": self.head.mood / 100,
            "focus_out": self.head.focus_out / 100,
            "tension": "relaxed" if self.head.tension == "tired" else self.head.tension,
        }
        if self.private is not None:
            values.update(
                dom=self.private.dom / 100, defense=self.private.defense / 100
            )
        return values

    def tags(self, *, include_change: bool = True) -> dict[str, str]:
        tags = {
            "mood": label(self.head.mood, MOOD),
            "focus_out": label(self.head.focus_out, FOCUS),
            "tension": TENSION_TAGS[self.head.tension],
        }
        if include_change:
            tags["delta"] = label(self.delta, DELTA)
        if self.private is not None:
            tags["dom"] = label(self.private.dom, DOM)
            tags["defense"] = label(self.private.defense, DEFENSE)
        return tags

    @property
    def spark_open(self) -> bool:
        return (
            self.private is not None
            and self.private.defense < 20
            and self.head.mood >= -75
            and self.head.tension not in {"mid_tense", "high_tense", "tired"}
        )

    @property
    def private_recall_open(self) -> bool:
        """Allow literal cues and shallow memories when the current mood and relationship permit them."""
        return (
            self.spark_open
            and self.private is not None
            and not self.private.conflict
            and not self.head.conflict
        )


def label(value: int, bands: tuple[tuple[int, str], ...]) -> str:
    return next(name for lower, name in reversed(bands) if lower <= value)


def _project(
    current: int,
    requested: object,
    bands: tuple[tuple[int, str], ...],
    up: int,
    down: int,
) -> int:
    for index, (lower, name) in enumerate(bands):
        if requested == name:
            upper = bands[index + 1][0] - 1 if index + 1 < len(bands) else 100
            nearest = max(lower, min(current, upper))
            return max(current - down, min(current + up, nearest))
    raise ValueError("unknown_mood_band")


def settle_axes(
    previous: MoodAxes, fields: Mapping[str, object], now: float
) -> MoodAxes:
    head, private = previous.head, previous.private
    mood = _project(head.mood, fields.get("mood"), MOOD, 45, 60)
    focus = _project(head.focus_out, fields.get("focus_out"), FOCUS, 20, 20)
    tension = fields.get("tension")
    if tension == "hold":
        tension = head.tension
    if tension == "tired":
        tension = "relaxed"
    if not isinstance(tension, str) or tension not in TENSION_TAGS:
        raise ValueError("unknown_tension_category")
    conflict = head.conflict and mood < -45
    if private is not None:
        dom = _project(private.dom, fields.get("dom"), DOM, 16, 16)
        defense_target = fields.get("defense")
        defense = _project(private.defense, defense_target, DEFENSE, 28, 28)
        # An unresolved conflict survives the sleep-day reduction even when its
        # numerical defense has moved down to the middle band.
        pending = (private.conflict and defense >= 20) or (mood < -45 and defense >= 55)
        private = PrivateMood(dom, defense, now, pending)
        conflict = pending and mood < -45
    return MoodAxes(
        GlobalMood(mood, focus, cast(Tension, tension), now, conflict),
        private,
        mood - head.mood,
    )


def _gap(at: float, now: float) -> tuple[bool, bool]:
    slept = bool(at) and sleep_day_date(now) > sleep_day_date(at)
    return slept, slept or now - at >= _FOUR_HOURS


def live_axes(head: GlobalMood, private: PrivateMood | None, now: float) -> MoodAxes:
    slept, gap = _gap(head.at, now)
    if gap:
        mood = round(head.mood / 2) if slept and head.mood < -45 else head.mood
        head = (
            GlobalMood(mood=mood, at=now, conflict=True)
            if head.conflict
            else GlobalMood()
        )
    if private is not None:
        slept, gap = _gap(private.at, now)
        if gap:
            defense = (
                round(private.defense / 2)
                if slept and private.defense >= 55
                else private.defense
            )
            private = (
                PrivateMood(defense=defense, at=now, conflict=True)
                if private.conflict
                else PrivateMood()
            )
    return MoodAxes(head, private)


def beijing_time(now: float) -> str:
    local = shanghai_datetime(now)
    hours = (
        (0, "凌晨"),
        (5, "清晨"),
        (8, "上午"),
        (11, "中午"),
        (13, "下午"),
        (18, "晚上"),
        (23, "深夜"),
    )
    period = next(name for start, name in reversed(hours) if start <= local.hour)
    return f"{local.isoformat(timespec='seconds')}（北京时间，{period}）"
