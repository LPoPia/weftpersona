"""SQLite revision storage and read projection for partner impressions."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal, Sequence

from ..infra.contracts import CasConflictError, Impression, ViveMindError
from .database import (
    SqliteFacade,
    connect_readonly,
    connect_readwrite,
    open_database,
    open_readonly_database,
    owner_predicate,
    table_exists,
)

logger = logging.getLogger(__name__)
_IMPRESSION_INIT_LOCK = threading.Lock()

ImpressionTarget = tuple[Path, str, str]
IMPRESSION_RECENT_TTL_DAYS = 14
IMPRESSION_RECENT_TTL_SECONDS = IMPRESSION_RECENT_TTL_DAYS * 86400.0


@dataclass(frozen=True)
class ImpressionHead:
    revision: int
    turn_id: str
    updated_at: float


@dataclass(frozen=True)
class ImpressionRead:
    impression: Impression | None
    write_head_revision: int = 0
    night_recent: str = ""
    habit_recent: str = ""
    projected_recent: str | None = None
    display_owner_key: str = ""


def parse_impression_sections(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    baseline, recent = "", ""
    if "【长期底色】" in text or "【阶段近况】" in text:
        b_idx = text.find("【长期底色】")
        r_idx = text.find("【阶段近况】")
        if b_idx != -1 and r_idx != -1:
            if b_idx < r_idx:
                baseline = text[b_idx + len("【长期底色】") : r_idx].strip()
                recent = text[r_idx + len("【阶段近况】") :].strip()
            else:
                recent = text[r_idx + len("【阶段近况】") : b_idx].strip()
                baseline = text[b_idx + len("【长期底色】") :].strip()
        elif b_idx != -1:
            baseline = text[b_idx + len("【长期底色】") :].strip()
        elif r_idx != -1:
            recent = text[r_idx + len("【阶段近况】") :].strip()
        return baseline, recent
    return text.strip(), ""


def impression_recent_fragments(recent: str) -> tuple[str, ...]:
    return tuple(
        fragment
        for sentence in re.split(r"(?<=[。！？!?；;])|[\r\n]+", recent)
        if (fragment := sentence.strip())
    )


def compose_impression_sections(baseline: str, recent: str, fallback: str = "") -> str:
    b, r = (baseline or "").strip(), (recent or "").strip()
    if b and r:
        return f"【长期底色】{b}\n【阶段近况】{r}"
    if b:
        return f"【长期底色】{b}"
    if r:
        return f"【阶段近况】{r}"
    return (fallback or "").strip()


def _extract_sections(
    text: object, baseline: object, recent: object
) -> tuple[str, str]:
    b = str(baseline or "").strip()
    r = str(recent or "").strip()
    raw_text = str(text or "")
    if not b and not r and raw_text:
        b, r = parse_impression_sections(raw_text)
    return b, r


def _read_impression_with_conn(
    conn: sqlite3.Connection,
    target: ImpressionTarget,
    *,
    as_of: float | None = None,
    owners: Sequence[str] = (),
) -> ImpressionRead:
    _, profile_key, owner_key = target
    keys = sorted(
        {str(owner_key or ""), *(str(value) for value in owners if str(value))}
    )
    columns = {
        str(col[1])
        for col in conn.execute("PRAGMA table_info(impression_revisions)").fetchall()
    }
    source_expr = (
        "source_context" if "source_context" in columns else "'' AS source_context"
    )
    owner_scope, owner_args = owner_predicate(keys)
    where = f"profile_key=? AND {owner_scope}" + (
        " AND recorded_at<=?" if as_of is not None else ""
    )
    params = (profile_key, *owner_args, *((as_of,) if as_of is not None else ()))
    columns = f"owner_key,revision,text,speaker,evidence,turn_id,updated_at,baseline,recent,{source_expr}"
    if len(keys) == 1:
        row = conn.execute(
            f"""SELECT {columns}, revision AS write_head_revision FROM impression_revisions
                WHERE {where} ORDER BY revision DESC LIMIT 1""",
            params,
        ).fetchone()
    else:
        row = conn.execute(
            f"""WITH ranked AS (
                    SELECT {columns},
                           ROW_NUMBER() OVER (PARTITION BY owner_key ORDER BY revision DESC) AS recency,
                           MAX(CASE WHEN turn_id <> 'maintenance:impression_recent_decay' THEN revision END)
                               OVER (PARTITION BY owner_key) AS last_substantive
                    FROM impression_revisions WHERE {where}
                )
                SELECT *, COALESCE((SELECT revision FROM ranked WHERE owner_key=? AND recency=1),0)
                           AS write_head_revision
                FROM ranked WHERE recency=1
                ORDER BY updated_at DESC, COALESCE(last_substantive,0) DESC,
                         (owner_key=?) DESC, owner_key ASC LIMIT 1""",
            (*params, owner_key, owner_key),
        ).fetchone()
    if row is None:
        return ImpressionRead(None)
    values = dict(row)
    b, r = _extract_sections(
        values["text"], values.get("baseline"), values.get("recent")
    )
    selected_owner_key = str(values["owner_key"] or "")
    winning_revision = int(values["revision"])
    winning_updated_at = float(values["updated_at"])
    recent_updated_at = 0.0
    if r and winning_updated_at > 0.0:
        history_sql = (
            "SELECT revision, text, baseline, recent, updated_at "
            "FROM impression_revisions "
            "WHERE profile_key=? AND owner_key=? AND revision<?"
        )
        history_params: list[object] = [
            profile_key,
            selected_owner_key,
            winning_revision,
        ]
        if as_of is not None:
            history_sql += " AND recorded_at<=?"
            history_params.append(as_of)
        history_sql += " ORDER BY revision DESC"
        run_timestamps = [winning_updated_at]
        for hist_row in conn.execute(history_sql, history_params):
            _, row_r = _extract_sections(
                hist_row["text"],
                hist_row["baseline"],
                hist_row["recent"],
            )
            if row_r != r:
                break
            row_ts = float(hist_row["updated_at"])
            if row_ts <= 0.0:
                break
            run_timestamps.append(row_ts)
        recent_updated_at = run_timestamps.pop()
        for ts in reversed(run_timestamps):
            if (ts - recent_updated_at) >= IMPRESSION_RECENT_TTL_SECONDS:
                recent_updated_at = ts
    impression = Impression(
        revision=winning_revision,
        text=str(values["text"] or ""),
        speaker=str(values["speaker"] or ""),
        evidence=str(values["evidence"] or ""),
        turn_id=str(values["turn_id"] or ""),
        updated_at=winning_updated_at,
        baseline=b,
        recent=r,
        source_context=str(values.get("source_context") or ""),
        recent_updated_at=recent_updated_at,
    )
    return ImpressionRead(
        impression,
        int(values["write_head_revision"]),
        display_owner_key=selected_owner_key,
    )


def _is_recent_stale(imp: Impression | None, check_now: float) -> bool:
    return bool(
        imp is not None
        and imp.recent
        and imp.recent_updated_at > 0.0
        and (check_now - imp.recent_updated_at) >= IMPRESSION_RECENT_TTL_SECONDS
    )


def effective_impression(
    imp: Impression | None,
    *,
    now: float | None = None,
) -> Impression | None:
    """Project read-side impression with stale `recent` (>= 14d) cleared and `text` rebuilt."""
    check_now = time.time() if now is None else float(now)
    if imp is not None and _is_recent_stale(imp, check_now):
        return replace(
            imp,
            text=compose_impression_sections(imp.baseline, ""),
            recent="",
            recent_updated_at=0.0,
        )
    return imp


def read_impression(
    target: ImpressionTarget,
    *,
    as_of: float | None = None,
    owners: Sequence[str] = (),
    now: float | None = None,
    raw: bool = False,
) -> Impression | None:
    """Read one person's impression; bound accounts' old rows stay readable where they are."""
    return read_impression_snapshot(
        target, as_of=as_of, owners=owners, now=now, raw=raw
    ).impression


def read_impression_snapshot(
    target: ImpressionTarget,
    *,
    as_of: float | None = None,
    owners: Sequence[str] = (),
    now: float | None = None,
    raw: bool = False,
    include_night_recent: bool = False,
) -> ImpressionRead:
    """Read the visible impression and this owner's CAS revision from the same selection."""
    db_path = target[0] / "sanae.db"
    if not db_path.exists():
        return ImpressionRead(None)
    with closing(connect_readonly(db_path)) as conn:
        conn.execute("BEGIN")
        if not table_exists(conn, "impression_revisions"):
            return ImpressionRead(None)
        result = _read_impression_with_conn(conn, target, as_of=as_of, owners=owners)
        check_now = as_of if now is None else now
        night_recent = ""
        habit_recent = ""
        replaced_recent: str | None = None
        if include_night_recent and not raw:
            ts = time.time() if check_now is None else check_now
            _, profile_key, owner_key = target
            args = (profile_key, owner_key, ts, ts - IMPRESSION_RECENT_TTL_SECONDS)
            for table in ("impression_night_recent", "impression_habit_recent"):
                if not table_exists(conn, table):
                    continue
                row = conn.execute(
                    f"""SELECT * FROM {table}
                        WHERE profile_key=? AND owner_key=? AND published_at<=? AND published_at>?""",
                    args,
                ).fetchone()
                if row is None:
                    continue
                if row["perspective"] == "habit":
                    habit_recent = "对方近来" + str(row["text"])
                    state = result.impression
                    if (
                        state is not None
                        and result.display_owner_key == owner_key
                        and state.revision == row["superseded_revision"]
                    ):
                        fragments = impression_recent_fragments(state.recent)
                        if fragments.count(row["superseded_text"]) == 1:
                            replaced_recent = "\n".join(
                                text
                                for text in fragments
                                if text != row["superseded_text"]
                            )
                elif row["perspective"] == "personal":
                    night_recent = "对方近来不止一次" + str(row["text"])
                elif row["perspective"] == "relationship":
                    night_recent = "近来和对方相处时，我不止一次" + str(row["text"])
    if raw:
        return result
    impression = effective_impression(result.impression, now=check_now)
    return ImpressionRead(
        impression,
        result.write_head_revision,
        night_recent,
        habit_recent,
        replaced_recent if impression is not None and impression.recent else None,
        result.display_owner_key,
    )


def _read_head(
    conn: sqlite3.Connection, target: ImpressionTarget
) -> ImpressionHead | None:
    _, profile_key, owner_key = target
    row = conn.execute(
        "SELECT revision, turn_id, updated_at FROM impression_revisions "
        "WHERE profile_key=? AND owner_key=? ORDER BY revision DESC LIMIT 1",
        (profile_key, owner_key),
    ).fetchone()
    return (
        ImpressionHead(int(row[0]), str(row[1] or ""), float(row[2]))
        if row is not None
        else None
    )


def read_impression_head(target: ImpressionTarget) -> ImpressionHead | None:
    """Read only the fields needed to reject stale or already-settled deliveries."""
    db_path = target[0] / "sanae.db"
    if not db_path.exists():
        return None
    with closing(connect_readonly(db_path)) as conn:
        return (
            _read_head(conn, target)
            if table_exists(conn, "impression_revisions")
            else None
        )


def _impression_writer(db_path: Path) -> sqlite3.Connection:
    if db_path.is_file():
        with closing(open_readonly_database(db_path)) as conn:
            if conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal" and any(
                row[1] == "source_context"
                for row in conn.execute("PRAGMA table_info(impression_revisions)")
            ):
                return connect_readwrite(db_path, create=False)
    with _IMPRESSION_INIT_LOCK:
        return open_database(db_path)


def _append_with_conn(
    conn: sqlite3.Connection,
    target: ImpressionTarget,
    impression: Impression,
) -> bool:
    _, profile_key, owner_key = target
    cursor = conn.execute(
        """INSERT INTO impression_revisions
           (profile_key,owner_key,revision,text,speaker,evidence,turn_id,updated_at,recorded_at,
            baseline,recent,source_context)
           SELECT ?,?,?,?,?,?,?,?,(julianday('now')-2440587.5)*86400.0,?,?,?
           WHERE COALESCE((SELECT MAX(revision) FROM impression_revisions
                           WHERE profile_key=? AND owner_key=?),0)=?""",
        (
            profile_key,
            owner_key,
            impression.revision,
            impression.text,
            impression.speaker,
            impression.evidence,
            impression.turn_id,
            impression.updated_at,
            impression.baseline,
            impression.recent,
            impression.source_context,
            profile_key,
            owner_key,
            impression.revision - 1,
        ),
    )
    return cursor.rowcount == 1


def append_impression(target: ImpressionTarget, impression: Impression) -> bool:
    directory, _, _ = target
    db_path = directory / "sanae.db"
    with closing(_impression_writer(db_path)) as conn, conn:
        return _append_with_conn(conn, target, impression)


def write_impression(
    target: ImpressionTarget, text: str, *, turn_id: str, source_context: str = ""
) -> Impression:
    directory, _, _ = target
    db_path = directory / "sanae.db"
    b, r = parse_impression_sections(text)
    cleaned_text = text.strip()
    cleaned_source = str(source_context or "")
    with closing(_impression_writer(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        base = _read_head(conn, target)
        state = Impression(
            revision=(base.revision if base else 0) + 1,
            text=cleaned_text,
            speaker="",
            evidence="",
            turn_id=turn_id,
            updated_at=time.time(),
            baseline=b,
            recent=r,
            source_context=cleaned_source,
        )
        if _append_with_conn(conn, target, state):
            return state
    raise CasConflictError("impression revision changed during manual write")


@dataclass(frozen=True)
class ImpressionDecayBatch:
    decayed: int
    error: str = ""


def decay_stale_impression_target(
    target: ImpressionTarget,
    *,
    now: float | None = None,
) -> bool:
    """Physically clear stale `recent` (>= 14d) for *target* via CAS and rebuild `text`."""
    directory, _, _ = target
    db_path = directory / "sanae.db"
    if not db_path.exists():
        return False
    check_now = time.time() if now is None else float(now)
    with closing(connect_readonly(db_path)) as ro_conn:
        if not table_exists(ro_conn, "impression_revisions"):
            return False
        preview = _read_impression_with_conn(ro_conn, target).impression
        if not _is_recent_stale(preview, check_now):
            return False
    with closing(_impression_writer(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        raw = _read_impression_with_conn(conn, target).impression
        if not _is_recent_stale(raw, check_now):
            return False
        assert raw is not None
        new_text = compose_impression_sections(raw.baseline, "")
        state = replace(
            raw,
            revision=raw.revision + 1,
            text=new_text,
            speaker="",
            evidence="",
            turn_id="maintenance:impression_recent_decay",
            recent="",
            recent_updated_at=0.0,
        )
        if _append_with_conn(conn, target, state):
            return True
    raise CasConflictError("impression revision changed during decay")


def _list_impression_targets(db_path: Path) -> list[ImpressionTarget]:
    if not db_path.exists():
        return []
    data_dir = db_path.parent
    with closing(connect_readonly(db_path)) as conn:
        if not table_exists(conn, "impression_revisions"):
            return []
        rows = conn.execute(
            "SELECT DISTINCT profile_key, owner_key FROM impression_revisions "
            "ORDER BY profile_key, owner_key"
        ).fetchall()
    return [(data_dir, str(row["profile_key"]), str(row["owner_key"])) for row in rows]


def decay_stale_impressions_batch(
    data_dir: Path,
    *,
    now: float | None = None,
) -> ImpressionDecayBatch:
    """Decay stale `recent` per target, isolating target errors so committed counts survive."""
    targets = _list_impression_targets(data_dir / "sanae.db")
    if not targets:
        return ImpressionDecayBatch(decayed=0)
    check_now = time.time() if now is None else float(now)
    decayed = 0
    first_error = ""
    for target in targets:
        try:
            if decay_stale_impression_target(target, now=check_now):
                decayed += 1
        except (OSError, sqlite3.Error, ViveMindError) as exc:
            err = f"{type(exc).__name__}: {exc}"[:120]
            if not first_error:
                first_error = err
            logger.warning(
                "sanae_mem: impression recent decay failed for %s (%s)",
                target[2],
                type(exc).__name__,
            )
    return ImpressionDecayBatch(decayed=decayed, error=first_error)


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
        return (
            self.report_day
            if self.perspective == "relationship"
            else self.episode.isoformat()
        )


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
    values = asdict(evidence)
    values["episode"] = evidence.episode.isoformat()
    if not habit:
        del values["reported_at"]
    columns = ",".join(values)
    marks = ",".join("?" for _ in values)
    with closing(connect_readwrite(directory / "sanae.db", create=False)) as conn, conn:
        conn.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({marks}) ON CONFLICT DO NOTHING",
            tuple(values.values()),
        )


def load_night_reviews(
    sqlite: SqliteFacade,
    profile_key: str,
    close: datetime,
    *,
    habit: bool,
) -> tuple[NightReview, ...]:
    evidence_table = (
        "impression_habit_evidence" if habit else "impression_night_evidence"
    )
    recent_table = "impression_habit_recent" if habit else "impression_night_recent"
    now = close.timestamp()
    cutoff = now - IMPRESSION_RECENT_TTL_SECONDS
    earliest = (close.date() - timedelta(days=IMPRESSION_RECENT_TTL_DAYS)).isoformat()
    with sqlite.transaction() as conn:
        conn.execute(
            f"DELETE FROM {evidence_table} WHERE profile_key=? AND (delivered_at<=? OR episode<?)",
            (profile_key, cutoff, earliest),
        )
        conn.execute(
            f"DELETE FROM {recent_table} WHERE profile_key=? AND published_at<=? AND reviewed_through<=?",
            (profile_key, cutoff, cutoff),
        )
        superseded = ", superseded_revision=0, superseded_text=''" if habit else ""
        conn.execute(
            f"""UPDATE {recent_table} SET episode='', text='', evidence='', published_at=0, perspective=''
               {superseded} WHERE profile_key=? AND published_at>0 AND published_at<=?""",
            (profile_key, cutoff),
        )
        rows = conn.execute(
            f"""SELECT e.*, COALESCE(r.reviewed_through, 0) AS watermark, CASE
                     WHEN e.perspective='relationship' THEN e.report_day ELSE e.episode
                   END AS occurrence
                   FROM {evidence_table} AS e
                   LEFT JOIN {recent_table} AS r USING (profile_key, owner_key)
                   WHERE e.profile_key=? AND e.delivered_at BETWEEN ? AND ?
                     AND (e.perspective='personal' OR e.outgoing_message_id <> '')
                   ORDER BY occurrence DESC, e.delivered_at DESC, e.turn_id DESC""",
            (profile_key, cutoff, now),
        ).fetchall()
    by_owner: dict[str, tuple[float, list[NightEvidence]]] = {}
    for row in rows:
        values = dict(row)
        values.pop("occurrence")
        watermark = values.pop("watermark")
        values["episode"] = date.fromisoformat(values["episode"])
        evidence = NightEvidence(**values)
        by_owner.setdefault(evidence.owner_key, (watermark, []))[1].append(evidence)

    reviews = []
    for owner, (watermark, items) in sorted(
        by_owner.items(),
        key=lambda pair: max((item.delivered_at, item.turn_id) for item in pair[1][1]),
        reverse=True,
    ):
        days: dict[Perspective, set[str]] = {}
        for item in items:
            days.setdefault(item.perspective, set()).add(item.occurrence_day)
        current = {
            item.perspective
            for item in items
            if item.delivered_at > watermark and len(days[item.perspective]) >= 2
        }
        if current:
            reviews.append(
                NightReview(
                    profile_key,
                    owner,
                    watermark,
                    tuple(item for item in items if item.perspective in current),
                    habit,
                )
            )
    return tuple(reviews)


def write_night_review(
    sqlite: SqliteFacade,
    review: NightReview,
    recent: NightRecent | None,
    close: datetime,
) -> None:
    if recent is None:
        episode, text, evidence, published_at = "", "", "", 0.0
        perspective = ""
    else:
        episode, text = (
            max(item.occurrence_day for item in recent.selected),
            recent.text,
        )
        perspective = recent.selected[0].perspective
        evidence = json.dumps(
            [
                {
                    "turn_id": item.turn_id,
                    "platform": item.platform,
                    "message_id": item.incoming_message_id,
                    "delivery_id": item.outgoing_message_id,
                    "episode": item.episode.isoformat(),
                    "sleep_day": item.report_day,
                    "perspective": item.perspective,
                }
                for item in sorted(
                    recent.selected,
                    key=lambda item: (item.occurrence_day, item.delivered_at),
                )
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        published_at = close.timestamp()
    watermark = max(item.delivered_at for item in review.candidates)
    table = "impression_habit_recent" if review.habit else "impression_night_recent"
    superseded = recent.superseded if recent is not None else None
    values = {
        "episode": episode,
        "text": text,
        "evidence": evidence,
        "published_at": published_at,
        "perspective": perspective,
    }
    if review.habit:
        values.update(
            superseded_revision=superseded.revision if superseded else 0,
            superseded_text=superseded.text if superseded else "",
        )
    columns = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    # A review may advance the watermark while an older accepted recent stays visible.
    replaces_recent = f"excluded.episode<>'' AND excluded.episode>={table}.episode"
    projected = ", ".join(
        f"{field}=CASE WHEN {replaces_recent} THEN excluded.{field} ELSE {table}.{field} END"
        for field in values
    )
    sqlite.execute(
        f"""INSERT INTO {table} (profile_key,owner_key,reviewed_through,{columns}) VALUES (?,?,?,{marks})
            ON CONFLICT(profile_key,owner_key) DO UPDATE
              SET reviewed_through=excluded.reviewed_through, {projected}
            WHERE {table}.reviewed_through=?
              AND excluded.reviewed_through>{table}.reviewed_through
              AND (excluded.published_at=0 OR excluded.published_at>={table}.published_at)""",
        (
            review.profile_key,
            review.owner_key,
            watermark,
            *values.values(),
            review.reviewed_through,
        ),
    )
