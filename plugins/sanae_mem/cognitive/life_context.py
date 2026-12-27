from __future__ import annotations

import json
import logging
import re
import sqlite3
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from ..config_schema import DEFAULT_PERSONA_NAME
from ..domains.video_memory import (
    VideoWatch,
    read_owned_video_history,
    read_public_video_watches,
)
from ..governance.account_binding import current_profile, read_owners
from ..governance.resident import COLD_DAYS as JOURNAL_SINK_DAYS
from ..governance.resident import ResidentStore, entry_hash, has_retention_mark
from ..governance.resident_files import JOURNAL_MARK, JOURNAL_PREFIX
from ..governance.source_context import (
    current_chat_scope,
    in_public_interaction,
    resolve_chat_identity,
    self_attribution,
)
from ..governance.turn_authority import current_personal_cron, delegated_turn
from ..infra.atomic_io import _append_fsynced_jsonl, file_lock
from ..infra.chat_scope import ChatScope
from ..infra.clock import SHANGHAI_TZ, shanghai_datetime, sleep_day_iso
from ..infra.contracts import ViveMindError
from ..infra.event_fields import SELF_SUBJECT, parse_source
from ..infra.host_bridge import (
    exclude_failed_cron_sends,
    get_hermes_home,
    hermes_home_scope,
    load_plugin_config,
    query_verified_cron_send_records,
)
from ..infra.source_descriptors import (
    BILIBILI_REPLY_TABLE,
    VideoOrigin,
    legacy_playback_mode,
    public_video_origin,
    video_origin,
    video_playback_label,
)
from ..infra.textutil import (
    _embed,
    _fingerprint,
    _pack_vector,
    event_keywords,
)
from ..storage.database import connect_readonly, owner_predicate, table_exists
from ..storage.event_store import (
    bounded_half_life,
    initial_half_life,
    insert_event_columns,
    terminal_ttl,
)

if TYPE_CHECKING:
    from ..infra.turn_scope import TurnScope
    from ..runtime.provider import Runtime


logger = logging.getLogger(__name__)


def collect_life_experiences(
    *,
    home,
    data_dir,
    owner_key,
    session_id,
    since,
    through,
    allow_trusted_cron=False,
    private_experience=True,
    read_owners=(),
    cron_scope: TurnScope | None = None,
    include_confirmed_words: bool = True,
) -> str:
    """Read facts in (since, through], scoped to the delivered private turn's profile.

    ``private_experience=False`` is the person-attributed path for someone other
    than the configured owner: it never reads her private cron
    activity. Only proved public videos (title and one sentence of
    gist) and her own delivered words to this same counterpart stay visible.
    """
    resolved_home = Path(home).resolve()
    if cron_scope is not None:
        if (
            cron_scope.scene != "personal_cron"
            or cron_scope.profile_home != resolved_home
            or cron_scope.data_dir != Path(data_dir).resolve()
            or cron_scope.write_owner_key != owner_key
            or cron_scope.session_id != session_id
            or not private_experience
        ):
            raise ValueError(
                "life experience read requires a matching personal cron scope"
            )
        route = None
    else:
        route = _private_receipt_route(owner_key, session_id, resolved_home)
        if route is None:
            if not allow_trusted_cron or resolved_home != get_hermes_home().resolve():
                return ""
            current = current_personal_cron(load_plugin_config(), session_id)
            if current is None or current.owner_key != owner_key:
                return ""

    lower = through - 24 * 60 * 60 if since is None else since
    if lower >= through:
        return ""
    directory = Path(data_dir).resolve()
    owners = _readable_owners(owner_key, directory, resolved_home, read_owners)
    db_path = directory / "sanae.db"
    rows = []
    if db_path.is_file() and owners:
        with closing(connect_readonly(db_path)) as conn:
            rows = _watch_rows(
                conn, owners, lower, through, public_brief=not private_experience
            )
            if private_experience:
                rows.extend(_autonomous_event_rows(conn, owners, lower, through))
    if include_confirmed_words and route is not None:
        rows.extend(
            _self_utterance_rows(
                owners,
                home=resolved_home,
                route=route,
                data_dir=data_dir,
                since=lower,
                through=through,
                strict=True,
            )
        )
    lines = _format_experience_rows(rows, datetime.now().astimezone().tzinfo)
    if include_confirmed_words and route is None:
        lines = chain(
            lines,
            _cron_self_utterance_lines(
                owner_key, resolved_home, directory, lower, through, owners
            ),
        )
    return "\n".join(lines)


def _stamp(value: str, *, allow_shanghai_naive: bool = False) -> float | None:
    try:
        observed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if observed.tzinfo is not None or allow_shanghai_naive:
        return shanghai_datetime(observed).timestamp()
    return None


def _extract_brief_summary(summary: str) -> str:
    if not summary:
        return ""
    part = summary.strip()
    first_sentence = re.split(r"[。！？\n]", part)[0].strip()
    return first_sentence[:80] if first_sentence else part[:80]


def _configured_persona_name() -> str:
    try:
        cfg = load_plugin_config()
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        logger.warning(
            "sanae_mem: life_context persona_name config load failed (%s)",
            type(exc).__name__,
        )
        cfg = {}
    name = (
        str((cfg or {}).get("persona_name") or "").strip()
        if isinstance(cfg, dict)
        else ""
    )
    return name or DEFAULT_PERSONA_NAME


def _watch_text(
    origin: VideoOrigin,
    title: str,
    mode: str,
    brief: str,
    *,
    actor: str,
    audio_verified: bool | None = None,
    source_note: str = "",
) -> str:
    identity = " · ".join(
        dict.fromkeys(part for part in (origin.object_id, origin.ref) if part)
    )
    experience = video_playback_label(mode, audio_verified=audio_verified)
    lead = f"{actor}在{origin.label}{experience}：" if experience else ""
    if source_note:
        lead = f"〔{source_note}〕{lead}"
    text = f"{lead}《{title}》" + (f"（{identity}）" if identity else "")
    return f"{text}。{brief}" if brief else text


def _watch_rows(
    conn: sqlite3.Connection,
    owners: tuple[str, ...],
    since: float,
    through: float,
    *,
    public_brief: bool,
) -> list[tuple[float, str, str]]:
    ev_clause, ev_params = owner_predicate(owners, column="e.owner_key")
    actor = _configured_persona_name()
    rows: list[tuple[float, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(watch: VideoWatch, brief: str) -> None:
        stamp = _stamp(watch.watched_at)
        if (
            not watch.title
            or stamp is None
            or not since < stamp <= through
            or (public_brief and watch.origin.key in seen)
        ):
            return
        if public_brief:
            seen.add(watch.origin.key)
        rows.append(
            (
                stamp,
                watch.origin.label + ("视频" if public_brief else "观看"),
                _watch_text(
                    watch.origin,
                    watch.title,
                    watch.mode,
                    _extract_brief_summary(brief),
                    actor=actor,
                    audio_verified=watch.audio_verified,
                    source_note=watch.source_note,
                ),
            )
        )

    has_video_watches = table_exists(conn, "video_watches")
    if has_video_watches:
        for watch in read_owned_video_history(
            conn, owners, since, through, public_brief=public_brief
        ):
            add(watch, watch.public_excerpt if public_brief else watch.private_summary)

    if (
        not public_brief
        and int(
            conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('events','event_occurrences')"
            ).fetchone()[0]
        )
        == 2
    ):
        legacy_rows = conn.execute(
            f"""
            SELECT o.observed_at, o.raw, e.source_context
              FROM events AS e JOIN event_occurrences AS o ON o.event_id=e.id
             WHERE {ev_clause} AND e.experience_subject=? AND e.fact_subject=?
               AND e.blacklist=0 AND e.expired_at IS NULL AND e.source_context<>''
               AND CASE WHEN json_valid(e.read_scope)
                        THEN json_extract(e.read_scope, '$.kind') = 'self' ELSE 0 END
               AND CAST(strftime('%s', o.observed_at) AS INTEGER) BETWEEN ? AND ?
        """,
            (*ev_params, SELF_SUBJECT, SELF_SUBJECT, int(since), int(through) + 1),
        )
        for observed_at, raw, source_json in legacy_rows:
            source = parse_source(source_json) or {}
            origin = video_origin(source)
            stamp = _stamp(observed_at)
            if (
                origin is not None
                and source.get("kind") == "self"
                and public_video_origin(source, origin)
                and stamp is not None
                and since < stamp <= through
                and legacy_playback_mode(origin, raw)
            ):
                rows.append((stamp, origin.label + "观看", raw))

    if has_video_watches:
        for row in read_public_video_watches(
            conn,
            owners=owners,
            since=since,
            through=through,
            ownerless_only=not public_brief,
        ):
            add(row, row.public_excerpt)
    return rows


def _autonomous_event_rows(
    conn: sqlite3.Connection,
    owners: tuple[str, ...],
    since: float,
    through: float,
) -> list[tuple[float, str, str]]:
    owner_clause, owner_params = owner_predicate(owners)
    # SQLite interprets naive timestamps as UTC. Compare exactly in Shanghai time below.
    coarse_pad = 14 * 3600
    rows = conn.execute(
        f"""
        SELECT created_at, COALESCE(NULLIF(summary, ''), raw)
          FROM events
         WHERE {owner_clause} AND experience_subject=? AND fact_subject=?
           AND blacklist=0 AND expired_at IS NULL
           AND CASE WHEN json_valid(read_scope)
                    THEN json_extract(read_scope, '$.kind') IN ('self', 'owner')
                    ELSE read_scope='' END
           AND (CASE WHEN json_valid(read_scope)
                     THEN json_extract(read_scope, '$.kind')='self' ELSE 0 END
                OR CASE WHEN json_valid(source_context)
                        THEN json_extract(source_context, '$.kind')='self' ELSE 0 END)
           AND CAST(strftime('%s', created_at) AS INTEGER) BETWEEN ? AND ?
         ORDER BY created_at, id
    """,
        (
            *owner_params,
            SELF_SUBJECT,
            SELF_SUBJECT,
            int(since) - coarse_pad,
            int(through) + coarse_pad + 1,
        ),
    ).fetchall()
    return [
        (stamp, "自己的经历", str(text))
        for created_at, text in rows
        if text
        and (stamp := _stamp(str(created_at), allow_shanghai_naive=True)) is not None
        and since < stamp <= through
    ]


SELF_UTTERANCE_HEADER = "[我刚才在别处说过]"
_SEPARATOR = "｜"
_CONTINUATION = "> "


_SILENCE_TOKENS: frozenset[str] = frozenset(
    {
        "[SILENT]",
        "SILENT",
        "NO_REPLY",
        "NO REPLY",
        "HEARTBEAT_OK",
        "[静默]",
        "静默",
        "[沉默]",
        "沉默",
    }
)
_BRACKETED_SILENCE_PREFIXES: tuple[str, ...] = tuple(
    sorted(token for token in _SILENCE_TOKENS if token.startswith("["))
)
_MARKER_LENGTH_CAP = 64
_DIAGNOSTIC_ACTIVITY_CLASSES: frozenset[str] = frozenset(
    {
        "failure",
        "error",
        "diagnostic",
        "alert",
        "cron_failure",
    }
)
_CRON_WRAPPER_FOOTER_PREFIX = "To stop or manage this job, send me a new message"
_FAILURE_NOTICE_PREFIXES: tuple[str, ...] = (
    "⚠️ Cron ",
    "⛔ Cron ",
    "[CRON_FAILURE]",
    "[blocked_config]",
    "[blocked_config:silent]",
)


def _unwrap_cron_response_body(text: str) -> str:
    raw_lines = text.splitlines()
    if (
        len(raw_lines) >= 3
        and raw_lines[0].startswith("Cronjob Response:")
        and raw_lines[1].startswith("(job_id:")
        and raw_lines[2].strip() == "-------------"
    ):
        inner_lines = raw_lines[3:]
        while inner_lines and not inner_lines[0].strip():
            inner_lines.pop(0)
        while inner_lines and not inner_lines[-1].strip():
            inner_lines.pop()
        if inner_lines and inner_lines[-1].startswith(_CRON_WRAPPER_FOOTER_PREFIX):
            inner_lines.pop()
            while inner_lines and not inner_lines[-1].strip():
                inner_lines.pop()
        return "\n".join(inner_lines).strip()
    return text


def _is_failure_notice_text(text: str) -> bool:
    if text.startswith(_FAILURE_NOTICE_PREFIXES):
        return True
    if text.startswith("Cron '") and any(
        marker in text for marker in ("failed:", "did not run:")
    ):
        return True
    return False


def _canonical_silence_candidate(text: str) -> str:
    return " ".join(text.strip().upper().split())


def _is_edge_silence_punct(ch: str) -> bool:
    return ch not in "[]" and unicodedata.category(ch).startswith("P")


def _strip_edge_silence_punctuation(text: str) -> str:
    start, end = 0, len(text)
    while start < end and _is_edge_silence_punct(text[start]):
        start += 1
    while end > start and _is_edge_silence_punct(text[end - 1]):
        end -= 1
    return text[start:end].strip()


def _is_silence_token(text: str) -> bool:
    stripped = text.strip()
    if not 0 < len(stripped) <= _MARKER_LENGTH_CAP:
        return False
    depunctuated = _strip_edge_silence_punctuation(stripped)
    forms = (stripped,) if depunctuated == stripped else (stripped, depunctuated)
    return any(_canonical_silence_candidate(form) in _SILENCE_TOKENS for form in forms)


def cron_speech(text: str, *, activity_class: str) -> str:
    """Return spoken text from a confirmed send, with its original line boundaries."""
    if activity_class.strip().lower() in _DIAGNOSTIC_ACTIVITY_CLASSES:
        return ""
    text = _unwrap_cron_response_body(text.strip())
    if (
        not text
        or text.upper().startswith(_BRACKETED_SILENCE_PREFIXES)
        or _is_silence_token(text)
    ):
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if _is_failure_notice_text(lines[0]):
        return ""
    while lines and _is_silence_token(lines[0]):
        lines.pop(0)
    while lines and _is_silence_token(lines[-1]):
        lines.pop()
    collapsed = " ".join(" ".join(lines).split())
    if (
        collapsed == "(No response generated)"
        or _is_silence_token(collapsed)
        or _is_failure_notice_text(collapsed)
    ):
        return ""
    return "\n".join(lines)


def _readable_owners(
    owner: str, directory: Path, home: Path, requested: Sequence[str] = ()
) -> tuple[str, ...]:
    if requested:
        return tuple(sorted(set(requested)))
    path = directory / "sanae.db"
    with hermes_home_scope(home):
        config = {**load_plugin_config(), "data_dir": str(directory)}
        profile = current_profile(home)
        if not path.is_file():
            return read_owners(owner, config=config, profile=profile)
        try:
            with closing(connect_readonly(path)) as conn:
                return read_owners(
                    owner, config=config, connection=conn, profile=profile
                )
        except sqlite3.Error as exc:
            logger.warning("Could not read historical owners (%s)", type(exc).__name__)
            return (owner,) if owner else ()


def _previous_reply_time(
    owners: tuple[str, ...], session_id: str, platform: str, path: Path
) -> float | None:
    if not owners or not path.is_file():
        return None
    owner_clause, owner_params = owner_predicate(owners)
    with closing(connect_readonly(path)) as conn:
        row = conn.execute(
            f"SELECT delivered_at FROM session_reply_watermarks WHERE {owner_clause} "
            "AND (session_id=? OR (?<>'' AND platform=?)) "
            "ORDER BY (session_id=?) DESC, delivered_at DESC LIMIT 1",
            (*owner_params, session_id, platform, platform, session_id),
        ).fetchone()
    return float(row[0]) if row is not None else None


def _private_receipt_route(
    owner_key: str, session_id: str, home: Path
) -> ChatScope | None:
    scope = current_chat_scope()
    if (
        not owner_key
        or not session_id
        or scope.session_id != session_id
        or scope.visibility != "private"
        or delegated_turn()
    ):
        return None
    if home != get_hermes_home().resolve():
        return None
    config = load_plugin_config()
    identity = resolve_chat_identity(scope, config)
    if identity.private_owner_key != owner_key:
        if not (
            scope.owner == owner_key
            and not config.get("memory_identity")
            and not config.get("maintainer_account_bindings")
        ):
            return None
    return scope


def recent_self_utterances(
    owner_key: str,
    session_id: str,
    *,
    home: Path | None = None,
    data_dir: Path | None = None,
    since: float | None = None,
    unconsumed_only: bool = False,
    read_owners: Sequence[str] = (),
) -> str:
    resolved_home = (
        get_hermes_home().resolve() if home is None else Path(home).resolve()
    )
    route = _private_receipt_route(owner_key, session_id, resolved_home)
    if route is None:
        return ""
    directory = _receipt_directory(data_dir, resolved_home)
    owners = _readable_owners(owner_key, directory, resolved_home, read_owners)
    clock = datetime.now().astimezone()
    window_floor = clock.timestamp() - 12 * 60 * 60
    if since is None and unconsumed_only:
        try:
            since = _previous_reply_time(
                owners, session_id, route.platform, directory / "sanae.db"
            )
        except (sqlite3.Error, OSError, ViveMindError) as exc:
            logger.warning(
                "Could not read previous reply time (%s)", type(exc).__name__
            )
    lower = window_floor if since is None else max(window_floor, since)
    rows = _self_utterance_rows(
        owners,
        home=resolved_home,
        route=route,
        data_dir=directory,
        since=lower,
        through=clock.timestamp(),
    )
    if not rows:
        return ""
    return "\n".join(
        [SELF_UTTERANCE_HEADER, *_format_experience_rows(rows, clock.tzinfo)]
    )


def _self_utterance_rows(
    owners: tuple[str, ...],
    *,
    home: Path,
    data_dir: Path | str | None,
    since: float,
    through: float,
    route: ChatScope | None = None,
    strict: bool = False,
    exclude_execution_id: str = "",
    exclude_route: ChatScope | None = None,
) -> list[tuple[float, str, str]]:
    if not owners:
        return []
    rows = []
    with hermes_home_scope(home):
        try:
            records = query_verified_cron_send_records(
                bound_owners=owners,
                platform=route.platform if route else "",
                chat_id=route.chat_id if route else "",
                thread_id=route.thread_id if route else None,
                since_ts=since,
                until_ts=through,
                raise_on_error=strict,
            )
            if records:
                records = exclude_failed_cron_sends(records)
            exclude = exclude_execution_id.strip()
            for record in records:
                if (
                    exclude_route is not None
                    and record.platform == exclude_route.platform
                    and record.chat_id == exclude_route.chat_id
                    and (record.thread_id or "") == (exclude_route.thread_id or "")
                ):
                    continue
                if (
                    record.delivered_at > 0
                    and since < record.delivered_at <= through
                    and (not exclude or record.execution_id != exclude)
                    and (
                        speech := cron_speech(
                            record.text, activity_class=record.activity_class
                        )
                    )
                ):
                    rows.append((record.delivered_at, "定时主动发言", speech))
        except (sqlite3.Error, OSError, ViveMindError) as exc:
            if strict:
                raise
            logger.warning("Could not read cron send receipts (%s)", type(exc).__name__)
        try:
            if (
                data_dir is not None
                and (path := Path(data_dir).resolve() / "sanae.db").is_file()
            ):
                owner_clause, owner_params = owner_predicate(owners)
                with closing(connect_readonly(path)) as conn:
                    if table_exists(conn, BILIBILI_REPLY_TABLE):
                        rows.extend(
                            [
                                (stamp, label, text)
                                for stamp, label, text in conn.execute(
                                    f"""SELECT at, CASE WHEN visibility='private' THEN 'B站私信' ELSE 'B站回复（平台已受理）' END, text
                                     FROM {BILIBILI_REPLY_TABLE} WHERE {owner_clause} AND at>? AND at<=?""",
                                    (*owner_params, since, through),
                                )
                                if text and text.strip()
                            ]
                        )
        except (
            OSError,
            RuntimeError,
            sqlite3.Error,
            TypeError,
            ValueError,
            ViveMindError,
        ) as exc:
            if strict:
                raise
            logger.warning(
                "Could not read external source send receipts (%s)", type(exc).__name__
            )
    return rows


def _receipt_directory(data_dir: Path | None, home: Path) -> Path:
    if data_dir is None:
        with hermes_home_scope(home):
            data_dir = Path(load_plugin_config().get("data_dir") or home / "sanae-mem")
    return data_dir.expanduser().resolve()


def _cron_self_utterance_lines(
    owner: str,
    home: Path,
    data_dir: Path,
    since: float | None,
    through: float,
    read_owners: Sequence[str],
    exclude_execution_id: str = "",
    exclude_route: ChatScope | None = None,
) -> tuple[str, ...]:
    lower = (
        max(since, through - 12 * 60 * 60)
        if since is not None
        else through - 12 * 60 * 60
    )
    if not owner or lower >= through:
        return ()
    authorized = set(_readable_owners(owner, data_dir, home))
    if read_owners:
        authorized.intersection_update(read_owners)
    rows = _self_utterance_rows(
        tuple(sorted(authorized)),
        home=home,
        data_dir=data_dir,
        since=lower,
        through=through,
        exclude_execution_id=exclude_execution_id,
        exclude_route=exclude_route,
    )
    return tuple(_format_experience_rows(rows, datetime.now().astimezone().tzinfo))


def render_cron_self_utterances(
    owner_key: str,
    *,
    home: Path | None = None,
    data_dir: Path | None = None,
    since: float | None = None,
    through: float | None = None,
    read_owners: Sequence[str] = (),
    exclude_execution_id: str = "",
    exclude_route: ChatScope | None = None,
) -> str:
    """Render the ``[我刚才在别处说过]`` block for a verified personal cron turn."""
    resolved_home = Path(home or get_hermes_home()).expanduser().resolve()
    lines = _cron_self_utterance_lines(
        owner_key.strip(),
        resolved_home,
        _receipt_directory(data_dir, resolved_home),
        since,
        through if through is not None else datetime.now().timestamp(),
        read_owners,
        exclude_execution_id,
        exclude_route,
    )
    if not lines:
        return ""
    return "\n".join((SELF_UTTERANCE_HEADER, *lines))


def _format_experience_rows(
    rows: Sequence[tuple[float, str, str]],
    tz: tzinfo | None,
) -> Iterator[str]:
    for stamp, label, text in sorted(rows, key=lambda row: row[0]):
        timestamp = datetime.fromtimestamp(stamp, tz=tz).strftime("%Y-%m-%d %H:%M")
        first, *tail = text.split("\n")
        yield _SEPARATOR.join((timestamp, label, first))
        yield from (_CONTINUATION + line for line in tail)


JOURNAL_TARGET = "memory"
JOURNAL_CLOSE_HOUR = 23


@dataclass(frozen=True)
class JournalEntry:
    text: str
    day: str
    body: str

    @classmethod
    def parse(cls, text: str) -> JournalEntry | None:
        header, marker, body = text.partition(JOURNAL_MARK)
        if not marker or not header.startswith(JOURNAL_PREFIX):
            return None
        if not (day := header.removeprefix(JOURNAL_PREFIX).strip()):
            return None
        return cls(text, day, body.strip())


def maintain_journal(runtime: Runtime, *, now: datetime) -> dict:
    home, data_dir = runtime.home, runtime.data_dir
    sqlite = runtime.sqlite
    close = shanghai_datetime(now)
    day = sleep_day_iso(close)

    def finish(stage: str, error: str = "", **details: object) -> dict:
        runtime.status_store.write_maintenance(
            "nightly_journal",
            ok=not error,
            stage=stage,
            error=error,
            now=close,
            data_dir=data_dir,
            details={"day": day},
        )
        result: dict[str, object] = {"ok": not error, "day": day}
        if error:
            result["reason"] = error
        return {**result, **details}

    if not sqlite.is_open:
        finish("init", "not_initialized")
        return {"ok": False, "reason": "not_initialized"}
    if runtime.agent_context not in {"primary", "cron"}:
        return {"ok": False, "reason": "unsupported_context"}
    if runtime.shadow_enabled():
        return {"ok": False, "reason": "shadow"}
    if in_public_interaction():
        return {"ok": False, "reason": "public_interaction"}
    owner = runtime.memory_axis.trusted_owner(
        runtime.daily_owner_key or runtime.owner_key
    )
    if not owner:
        finish("identity", "untrusted_owner")
        return {"ok": False, "reason": "untrusted_owner"}
    if close.hour < JOURNAL_CLOSE_HOUR:
        return {"ok": False, "reason": "before_close"}

    store = ResidentStore(home / "memories")
    with file_lock(data_dir / "nightly_journal.lock"):
        stage = "history_maintenance"
        try:
            journal = [
                entry
                for raw in store.entries(JOURNAL_TARGET)
                if (entry := JournalEntry.parse(raw))
            ]
            by_day: dict[str, list[JournalEntry]] = {}
            for entry in journal:
                by_day.setdefault(entry.day, []).append(entry)
            collapsed = sum(len(entries) - 1 for entries in by_day.values())
            cutoff = sleep_day_iso(close - timedelta(days=JOURNAL_SINK_DAYS))
            archive = [
                (entry, "collapse", "journal_collapse")
                for day in sorted(by_day)
                for entry in by_day[day][:-1]
            ]
            expired = [
                (entry, "expire", "journal_window")
                for entry in journal
                if entry.day <= cutoff and by_day[entry.day][-1] == entry
            ]
            archive.extend(expired)
            if archive:
                first_stage = stage = archive[0][1]
                stamp = close.isoformat(timespec="seconds")
                try:
                    _append_fsynced_jsonl(
                        home / "memory-archive" / "journal.jsonl",
                        (
                            json.dumps(
                                {
                                    "archived_at": stamp,
                                    "reason": reason,
                                    "owner_key": owner,
                                    "entry": entry.text,
                                    "entry_sha256": entry_hash(entry.text),
                                },
                                ensure_ascii=False,
                            )
                            for entry, _, reason in archive
                        ),
                    )
                except (OSError, UnicodeError) as exc:
                    logger.warning(
                        "sanae_mem: nightly journal archive failed (%s)",
                        type(exc).__name__,
                    )
                    return finish(stage, "archive_failed")

                removable: set[str] = set()
                error = ""
                for entry, candidate_stage, reason in archive:
                    stage = candidate_stage
                    try:
                        _sink_journal_entry(runtime, owner, entry, close, reason)
                    except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
                        logger.warning(
                            "sanae_mem: nightly journal sink event failed (%s)",
                            type(exc).__name__,
                        )
                        error = f"event_write_failed:{type(exc).__name__}"
                        break
                    if has_retention_mark(entry.text):
                        error = "memory_remove_failed"
                        break
                    removable.add(entry.text)
                if removable:
                    try:
                        removed = store.remove_exact_entries(JOURNAL_TARGET, removable)
                    except (OSError, UnicodeError, ViveMindError):
                        removed = False
                    if not removed and not error:
                        stage, error = first_stage, "memory_remove_failed"
                if error:
                    return finish(stage, error)
            return finish(
                "history_maintenance",
                via="history_maintenance",
                collapsed=collapsed,
                expired=len(expired),
            )
        except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
            logger.warning("sanae_mem: nightly journal failed (%s)", type(exc).__name__)
            return finish(
                stage, type(exc).__name__, reason=f"{type(exc).__name__}:{exc}"
            )


def _sink_journal_entry(
    runtime: Runtime, owner: str, entry: JournalEntry, now: datetime, reason: str
) -> None:
    sqlite = runtime.sqlite
    fingerprint = _fingerprint(entry.body)
    existing = sqlite.fetchone(
        """SELECT 1 FROM events
           WHERE owner_key=? AND promoted_reason='nightly_journal_sink'
             AND blacklist=0 AND original_fingerprint=? ORDER BY id DESC LIMIT 1""",
        (owner, fingerprint),
    )
    if existing is not None:
        return
    stamp = now.isoformat(timespec="seconds")
    ts = f"{entry.day} 23:00"
    vector = _embed(entry.body, data_dir=runtime.data_dir)
    importance = 0.7
    half_life = bounded_half_life(
        initial_half_life(runtime.ingest.curve_base_days(entry.body), importance),
        "short",
    )
    try:
        anchor = datetime.fromisoformat(f"{entry.day}T23:00:00").replace(
            tzinfo=SHANGHAI_TZ
        )
    except (TypeError, ValueError):
        anchor = now
    expires_at = terminal_ttl(anchor, half_life).isoformat()
    subject, fact, involved, scope = self_attribution(owner, fact_subject=SELF_SUBJECT)
    values = {
        "ts": ts,
        "raw": entry.text,
        "summary": entry.body,
        "summary_source": "original",
        "keywords": event_keywords(entry.body),
        "importance": importance,
        "confidence": 0.6,
        "topic": "生活",
        "ttl_expire": expires_at,
        "created_at": stamp,
        "updated_at": stamp,
        "vec": _pack_vector(vector),
        "session_id": runtime.session_id,
        "tier": "short",
        "promoted_at": "",
        "promoted_reason": "nightly_journal_sink",
        "owner_key": owner,
        "experience_subject": subject,
        "fact_subject": fact,
        "involved_owner_keys": involved,
        "read_scope": scope,
        "last_active_at": stamp,
        "recall_count": 0,
        "half_life_days": half_life,
        "curve_ttl": expires_at,
        "original_fingerprint": fingerprint,
        "candidate_reason": reason,
    }
    sqlite.write(lambda conn: insert_event_columns(conn, values))
