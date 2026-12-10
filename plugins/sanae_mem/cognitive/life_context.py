from __future__ import annotations

from contextlib import closing
from datetime import datetime
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING

from ..governance.free_think_state import current_personal_cron
from ..infra.defaults import DEFAULT_PERSONA_NAME
from ..infra.host_bridge import get_hermes_home
from ..infra.clock import shanghai_datetime
from .self_utterances import (
    _format_experience_rows, _owner_sql, _private_receipt_route, _readable_owners,
    _self_utterance_rows,
    cron_self_utterance_lines,
)
from ..infra.event_fields import SELF_SUBJECT, parse_source
from ..infra.host_bridge import load_plugin_config
from ..domains.video_memory import read_public_video_watches
from ..infra.source_descriptors import (
    observation_audio_verified, video_playback_label,
    VideoOrigin, legacy_playback_mode, public_video_origin, video_origin, watch_row_origin,
)
from ..storage.sqlite_facade import connect_readonly

if TYPE_CHECKING:
    from sanae_mem.cognitive.state.contracts import TurnScope


logger = logging.getLogger(__name__)


def collect_life_experiences(*, home, data_dir, owner_key, session_id, since, through,
                             allow_trusted_cron=False, private_experience=True,
                             read_owners=(), cron_scope: TurnScope | None = None) -> str:
    """Read facts in (since, through], scoped to the delivered private turn's profile.

    ``private_experience=False`` is the person-attributed path for someone other
    than the configured owner: it never reads her private cron
    activity. Only proved public videos (title and one sentence of
    gist) and her own delivered words to this same counterpart stay visible.
    """
    resolved_home = Path(home).resolve()
    if cron_scope is not None:
        if (cron_scope.scene != "personal_cron" or cron_scope.profile_home != resolved_home
                or cron_scope.data_dir != Path(data_dir).resolve() or cron_scope.write_owner_key != owner_key
                or cron_scope.session_id != session_id or not private_experience):
            raise ValueError("life experience read requires a matching personal cron scope")
        route = None
    else:
        route = _private_receipt_route(owner_key, session_id, home)
        if route is not None:
            resolved_home = route[0]
        elif not allow_trusted_cron or _trusted_cron_home(home, owner_key, session_id) is None:
            return ""

    lower = through - 24 * 60 * 60 if since is None else since
    if lower >= through:
        return ""
    owners = _readable_owners(read_owners or owner_key, data_dir=data_dir, home=resolved_home)
    db_path = Path(data_dir).resolve() / "sanae.db"
    rows = _watch_rows(db_path, owners, lower, through, public_brief=not private_experience)
    if private_experience:
        rows.extend(_autonomous_event_rows(db_path, owners, lower, through))
    if route is not None:
        rows.extend(_self_utterance_rows(owner_key, route, data_dir=data_dir, since=lower,
                                         through=through, strict=True, read_owners=owners))
    lines = list(_format_experience_rows(rows, datetime.now().astimezone().tzinfo))
    if route is None:
        lines.extend(cron_self_utterance_lines(
            owner_key, home=resolved_home, data_dir=data_dir, since=lower,
            through=through, read_owners=owners,
        ))
    return "\n".join(lines)


def collect_recent_activities(*, home, data_dir, owner_key, session_id, since, through,
                              allow_trusted_cron=False, private_experience=True,
                              read_owners=()) -> str:
    """Read facts in (since, through] for the next private turn: only what she did alone.

    Outbound words (scheduled proactive messages, source replies) belong to the receipt block
    `[我刚才在别处说过]` and are never repeated here. The caller's visibility decides what is
    read at all: an outsider gets proved public videos only, never her private cron activity.
    """
    route = _private_receipt_route(owner_key, session_id, home)
    cron_home = _trusted_cron_home(home, owner_key, session_id) if route is None and allow_trusted_cron else None
    if route is None and cron_home is None:
        return ""
    lower = through - 24 * 60 * 60 if since is None else since
    if lower >= through:
        return ""
    resolved_home = route[0] if route else cron_home
    owners = _readable_owners(read_owners or owner_key, data_dir=data_dir, home=resolved_home)
    rows = _watch_rows(Path(data_dir).resolve() / "sanae.db", owners, lower, through,
                       public_brief=not private_experience)
    if private_experience:
        rows.extend(_autonomous_event_rows(Path(data_dir).resolve() / "sanae.db", owners, lower, through))
    return "\n".join(_format_experience_rows(rows, datetime.now().astimezone().tzinfo))


def _verified_public_video(source_context, *, row_owner="", owner_key="") -> bool:
    source = parse_source(source_context) or {}
    return (public_video_origin(source, video_origin(source))
            or (bool(owner_key) and str(row_owner or "") == str(owner_key)))


def _trusted_cron_home(home, owner_key, session_id):
    active = get_hermes_home().resolve()
    current = current_personal_cron(load_plugin_config(), session_id)
    return active if current and current.owner_key == owner_key and Path(home).resolve() == active else None


def _stamp(value):
    try:
        date = datetime.fromisoformat(value)
        return date.timestamp() if date.tzinfo is not None else None
    except (TypeError, ValueError):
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
        logger.warning("sanae_mem: life_context persona_name config load failed (%s)", type(exc).__name__)
        cfg = {}
    name = str((cfg or {}).get("persona_name") or "").strip() if isinstance(cfg, dict) else ""
    return name or DEFAULT_PERSONA_NAME


def _watch_text(origin: VideoOrigin, title: str, mode: str, brief: str, *, actor: str,
                audio_verified: bool | None = None) -> str:
    identity = " · ".join(dict.fromkeys(part for part in (origin.object_id, origin.ref) if part))
    experience = video_playback_label(mode, audio_verified=audio_verified)
    lead = f"{actor}在{origin.label}{experience}：" if experience else ""
    text = f"{lead}《{title}》" + (f"（{identity}）" if identity else "")
    return f"{text}。{brief}" if brief else text


def _watch_rows(path: Path, owners: tuple[str, ...], since: float, through: float,
                *, public_brief: bool) -> list[tuple[float, str, str]]:
    if not path.is_file() or not owners:
        return []
    vw_clause, vw_params = _owner_sql("owner_key", owners)
    ev_clause, ev_params = _owner_sql("e.owner_key", owners)
    actor = _configured_persona_name()
    rows: list[tuple[float, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(stamp: float | None, origin: VideoOrigin, title: str, mode: str, brief: str,
            *, audio_verified: bool | None = None) -> None:
        if not title or stamp is None or not since < stamp <= through or origin.key in seen:
            return
        seen.add(origin.key)
        label = origin.label + ("视频" if public_brief else "观看")
        rows.append((stamp, label, _watch_text(origin, title, mode, brief, actor=actor,
                                               audio_verified=audio_verified)))

    with closing(connect_readonly(path)) as conn:
        has_video_watches = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='video_watches'"
        ).fetchone() is not None
        if has_video_watches:
            db_rows = conn.execute(f"""
                SELECT watched_at, title, summary, bvid, mode, source_context,
                       platform, source_object_id, public_excerpt,
                       CASE WHEN json_valid(raw_observation)
                            THEN json_extract(raw_observation, '$.platform') END,
                       CASE WHEN json_valid(raw_observation)
                            THEN json_extract(raw_observation, '$.source_object_id') END,
                       CASE WHEN json_valid(raw_observation)
                            THEN json_extract(raw_observation, '$.mode') END,
                       raw_observation
                  FROM video_watches
                 WHERE {vw_clause}
                   AND CASE WHEN read_scope = '' THEN 1 WHEN json_valid(read_scope)
                       THEN json_extract(read_scope, '$.kind') IN ('self', 'owner')
                       ELSE 0 END
                   AND CAST(strftime('%s', watched_at) AS INTEGER) BETWEEN ? AND ?
                 ORDER BY watched_at ASC
            """, (*vw_params, int(since), int(through) + 1))
            for (watched_at, title, summary, old_id, mode, source_json, platform, object_id,
                 excerpt, raw_platform, raw_id, raw_mode, raw_obs) in db_rows:
                source = parse_source(source_json) or {}
                origin = watch_row_origin(source_json, platform or raw_platform, object_id or raw_id, old_id)
                if origin is None or (public_brief and not public_video_origin(source, origin)):
                    continue
                body = excerpt if public_brief else summary
                add(_stamp(watched_at), origin, title, mode or raw_mode or "",
                    _extract_brief_summary(body),
                    audio_verified=observation_audio_verified(raw_obs))

        if not public_brief and int(conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('events','event_occurrences')"
        ).fetchone()[0]) == 2:
            legacy_rows = conn.execute(f"""
                SELECT o.observed_at, o.raw, e.source_context
                  FROM events AS e JOIN event_occurrences AS o ON o.event_id=e.id
                 WHERE {ev_clause} AND e.experience_subject=? AND e.fact_subject=?
                   AND e.blacklist=0 AND e.expired_at IS NULL AND e.source_context<>''
                   AND CASE WHEN json_valid(e.read_scope)
                            THEN json_extract(e.read_scope, '$.kind') = 'self' ELSE 0 END
                   AND CAST(strftime('%s', o.observed_at) AS INTEGER) BETWEEN ? AND ?
            """, (*ev_params, SELF_SUBJECT, SELF_SUBJECT, int(since), int(through) + 1))
            for observed_at, raw, source_json in legacy_rows:
                source = parse_source(source_json) or {}
                origin = video_origin(source)
                stamp = _stamp(observed_at)
                if (origin is not None and source.get("kind") == "self" and public_video_origin(source, origin)
                        and stamp is not None and since < stamp <= through and legacy_playback_mode(origin, raw)):
                    rows.append((stamp, origin.label + "观看", raw))

        if has_video_watches:
            for row in read_public_video_watches(
                    conn, owners=owners, since=since, through=through,
                    ownerless_only=not public_brief):
                add(_stamp(row.watched_at), row.origin, row.title, row.mode,
                    _extract_brief_summary(row.public_excerpt),
                    audio_verified=row.audio_verified)
    return rows


def _autonomous_event_rows(
    path: Path, owners: tuple[str, ...], since: float, through: float,
) -> list[tuple[float, str, str]]:
    if not path.is_file() or not owners:
        return []
    owner_clause, owner_params = _owner_sql("owner_key", owners)
    # SQLite interprets naive timestamps as UTC. Compare exactly in Shanghai time below.
    coarse_pad = 14 * 3600
    with closing(connect_readonly(path)) as conn:
        rows = conn.execute(f"""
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
        """, (*owner_params, SELF_SUBJECT, SELF_SUBJECT,
              int(since) - coarse_pad, int(through) + coarse_pad + 1)).fetchall()
    experiences: list[tuple[float, str, str]] = []
    for created_at, text in rows:
        try:
            date = datetime.fromisoformat(str(created_at))
            stamp = shanghai_datetime(date).timestamp()
        except ValueError:
            continue
        if text and since < stamp <= through:
            experiences.append((stamp, "自己的经历", str(text)))
    return experiences
