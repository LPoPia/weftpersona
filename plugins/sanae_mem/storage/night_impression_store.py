"""Private, grounded cross-night input and its independent impression contribution."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

from .impression_store import IMPRESSION_RECENT_TTL_DAYS, IMPRESSION_RECENT_TTL_SECONDS
from .sqlite_facade import connect_readonly, connect_readwrite

Perspective = Literal["personal", "relationship", "habit"]


@dataclass(frozen=True)
class NightEvidence:
    profile_key: str
    owner_key: str
    turn_id: str
    platform: str
    incoming_message_id: str
    delivered_at: float
    report_day: str
    episode: date
    perspective: Perspective
    topic: str
    quote: str
    reply_quote: str
    outgoing_message_id: str = ""
    reported_at: str = ""

    @property
    def occurrence_day(self) -> str:
        return self.report_day if self.perspective == "relationship" else self.episode.isoformat()


@dataclass(frozen=True)
class NightReview:
    profile_key: str
    owner_key: str
    reviewed_through: float
    candidates: tuple[NightEvidence, ...]
    habit: bool


@dataclass(frozen=True)
class SupersededRecent:
    revision: int
    text: str


@dataclass(frozen=True)
class NightRecent:
    text: str
    selected: tuple[NightEvidence, NightEvidence]
    superseded: SupersededRecent | None = None


def record_night_evidence(directory: Path, evidence: NightEvidence) -> None:
    habit = evidence.perspective == "habit"
    table = "impression_habit_evidence" if habit else "impression_night_evidence"
    extra_values = (evidence.reported_at,) if habit else ()
    with closing(connect_readwrite(directory / "sanae.db", create=False)) as conn, conn:
        conn.execute(
            f"""INSERT INTO {table}
               (profile_key, owner_key, turn_id, platform, incoming_message_id, delivered_at,
                report_day, episode, perspective, topic, quote, reply_quote, outgoing_message_id
                {", reported_at" if habit else ""})
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? {", ?" if habit else ""}) ON CONFLICT DO NOTHING""",
            (evidence.profile_key, evidence.owner_key, evidence.turn_id, evidence.platform,
             evidence.incoming_message_id, evidence.delivered_at, evidence.report_day,
             evidence.episode.isoformat(), evidence.perspective, evidence.topic, evidence.quote,
             evidence.reply_quote, evidence.outgoing_message_id, *extra_values),
        )


def expire_nightly_impression(directory: Path, profile_key: str, close: datetime, *, habit: bool) -> None:
    evidence_table = "impression_habit_evidence" if habit else "impression_night_evidence"
    recent_table = "impression_habit_recent" if habit else "impression_night_recent"
    cutoff = close.timestamp() - IMPRESSION_RECENT_TTL_SECONDS
    earliest_episode = (close.date() - timedelta(days=IMPRESSION_RECENT_TTL_DAYS)).isoformat()
    with closing(connect_readwrite(directory / "sanae.db", create=False)) as conn, conn:
        conn.execute(
            f"DELETE FROM {evidence_table} WHERE profile_key=? AND (delivered_at<=? OR episode<?)",
            (profile_key, cutoff, earliest_episode),
        )
        conn.execute(
            f"DELETE FROM {recent_table} "
            "WHERE profile_key=? AND published_at<=? AND reviewed_through<=?",
            (profile_key, cutoff, cutoff),
        )
        superseded = ", superseded_revision=0, superseded_text=''" if habit else ""
        conn.execute(
            f"""UPDATE {recent_table} SET episode='', text='', evidence='', published_at=0, perspective=''
               {superseded} WHERE profile_key=? AND published_at>0 AND published_at<=?""",
            (profile_key, cutoff),
        )


def find_night_reviews(
    directory: Path, profile_key: str, close: datetime, *, habit: bool,
) -> tuple[NightReview, ...]:
    evidence_table = "impression_habit_evidence" if habit else "impression_night_evidence"
    recent_table = "impression_habit_recent" if habit else "impression_night_recent"
    now = close.timestamp()
    with closing(connect_readonly(directory / "sanae.db")) as conn:
        rows = conn.execute(
            f"""SELECT e.* FROM {evidence_table} e
               WHERE e.profile_key=? AND e.delivered_at BETWEEN ? AND ?
                 AND (e.perspective='personal' OR e.outgoing_message_id <> '')
               ORDER BY e.delivered_at DESC, e.turn_id DESC""",
            (profile_key, now - IMPRESSION_RECENT_TTL_SECONDS, now),
        ).fetchall()
        reviewed = {
            str(row["owner_key"]): float(row["reviewed_through"]) for row in conn.execute(
                f"SELECT owner_key, reviewed_through FROM {recent_table} WHERE profile_key=?",
                (profile_key,),
            )
        }
    by_owner: dict[str, list[NightEvidence]] = {}
    for row in rows:
        evidence = NightEvidence(
            str(row["profile_key"]), str(row["owner_key"]), str(row["turn_id"]),
            str(row["platform"]), str(row["incoming_message_id"]), float(row["delivered_at"]),
            str(row["report_day"]), date.fromisoformat(row["episode"]), row["perspective"],
            str(row["topic"]), str(row["quote"]), str(row["reply_quote"]), str(row["outgoing_message_id"]),
            str(row["reported_at"]) if habit else "",
        )
        by_owner.setdefault(evidence.owner_key, []).append(evidence)
    reviews: list[NightReview] = []
    for owner, items in by_owner.items():
        items.sort(key=lambda item: item.occurrence_day, reverse=True)
        watermark = reviewed.get(owner, 0.0)
        perspectives = {item.perspective for item in items if item.delivered_at > watermark}
        qualified = {
            perspective for perspective in perspectives
            if len({item.occurrence_day for item in items if item.perspective == perspective}) >= 2
        }
        if qualified:
            reviews.append(NightReview(profile_key, owner, watermark, tuple(
                item for item in items if item.perspective in qualified
            ), habit))
    return tuple(reviews)


def write_night_review(
    directory: Path, review: NightReview, recent: NightRecent | None, close: datetime,
) -> None:
    if recent is None:
        episode, text, evidence, published_at = "", "", "", 0.0
        perspective = ""
    else:
        episode, text = max(item.occurrence_day for item in recent.selected), recent.text
        perspective = recent.selected[0].perspective
        evidence = json.dumps([
            {"turn_id": item.turn_id, "platform": item.platform, "message_id": item.incoming_message_id,
             "delivery_id": item.outgoing_message_id, "episode": item.episode.isoformat(),
             "sleep_day": item.report_day, "perspective": item.perspective}
            for item in sorted(recent.selected, key=lambda item: (item.occurrence_day, item.delivered_at))
        ], ensure_ascii=False, separators=(",", ":"))
        published_at = close.timestamp()
    watermark = max(item.delivered_at for item in review.candidates)
    table = "impression_habit_recent" if review.habit else "impression_night_recent"
    superseded = recent.superseded if recent is not None else None
    update_superseded = (
        """,
        superseded_revision=CASE WHEN excluded.episode<>'' AND excluded.episode>=episode
                                THEN excluded.superseded_revision ELSE superseded_revision END,
        superseded_text=CASE WHEN excluded.episode<>'' AND excluded.episode>=episode
                            THEN excluded.superseded_text ELSE superseded_text END"""
        if review.habit else ""
    )
    extra_values = (
        (superseded.revision, superseded.text) if superseded is not None else (0, "")
    ) if review.habit else ()
    with closing(connect_readwrite(directory / "sanae.db", create=False)) as conn, conn:
        conn.execute(
            f"""INSERT INTO {table}
               (profile_key, owner_key, episode, text, evidence, published_at, reviewed_through, perspective
                {", superseded_revision, superseded_text" if review.habit else ""})
               VALUES (?, ?, ?, ?, ?, ?, ?, ? {", ?, ?" if review.habit else ""})
               ON CONFLICT(profile_key, owner_key) DO UPDATE SET
                 episode=MAX(episode, excluded.episode),
                 text=CASE WHEN excluded.episode<>'' AND excluded.episode>=episode THEN excluded.text ELSE text END,
                 evidence=CASE WHEN excluded.episode<>'' AND excluded.episode>=episode
                               THEN excluded.evidence ELSE evidence END,
                 published_at=CASE WHEN excluded.episode<>'' AND excluded.episode>=episode
                                   THEN excluded.published_at ELSE published_at END,
                 perspective=CASE WHEN excluded.episode<>'' AND excluded.episode>=episode
                                  THEN excluded.perspective ELSE perspective END,
                 reviewed_through=excluded.reviewed_through{update_superseded}
               WHERE {table}.reviewed_through=?
                 AND {table}.reviewed_through < excluded.reviewed_through
                 AND (excluded.published_at=0 OR excluded.published_at>={table}.published_at)""",
            (review.profile_key, review.owner_key, episode, text, evidence, published_at, watermark, perspective,
             *extra_values, review.reviewed_through),
        )
