from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
)

from ..infra.contracts import thaw_json
from ..infra.event_fields import parse_source
from ..infra.source_descriptors import (
    VIDEO_MODE_MIXED as VIDEO_MODE_MIXED,
)
from ..infra.source_descriptors import (
    VideoOrigin,
    observation_audio_verified,
    public_video_origin,
    video_caption_items,
    video_origin,
    video_playback_label,
    video_scope_value,
    video_storage_key,
)
from ..infra.textutil import _tokens
from ..source_intake import SourceIntakeVerdict, SourceMaterial
from ..storage.database import owner_predicate, table_exists

if TYPE_CHECKING:
    from ..runtime.provider import Runtime


@dataclass(frozen=True)
class VideoWatch:
    watched_at: str
    title: str
    mode: str
    public_excerpt: str
    origin: VideoOrigin
    visibility: str
    storage_key: str
    audio_verified: bool | None = None
    private_summary: str = ""
    channel: str = "unknown"

    @property
    def source_note(self) -> str:
        return {
            "private_share": "对方在私聊里分享",
            "private_chat": "私聊时看到",
            "public_autonomous_browse": "自己浏览时看到",
            "personal_cron": "定时活动中看到",
        }.get(self.channel, "")


def _watch_evidence(
    row: sqlite3.Row,
    observation: dict[str, Any] | None = None,
) -> tuple[dict[str, str], VideoOrigin | None]:
    source = parse_source(row["source_context"]) or {}
    legacy = observation or {}
    return source, video_origin(
        source,
        platform=str(row["platform"] or legacy.get("platform") or ""),
        object_id=str(row["source_object_id"] or legacy.get("source_object_id") or ""),
        legacy_id=str(row["bvid"] or ""),
        watch_row=True,
    )


def read_sleep_video_watches(
    conn: sqlite3.Connection,
    *,
    owner: str,
    since: float,
    through: float,
    limit: int = 12,
    newest_first: bool = True,
) -> list[VideoWatch]:
    if not owner:
        return []
    if limit <= 0:
        raise ValueError("limit must be positive")
    result = []
    rows = _dated_watch_rows(
        conn, "owner_key IN ('', ?)", (owner,), since, through, newest_first
    )
    for row in rows:
        source, origin = _watch_evidence(row)
        if origin is None:
            continue
        scope_json = row["read_scope"]
        try:
            scope = json.loads(scope_json)
        except (TypeError, ValueError):
            scope = {} if scope_json == "" else None
        if not isinstance(scope, dict):
            continue
        owned = row["owner_key"] == owner
        public = public_video_origin(source, origin) and (
            scope.get("kind") == "self" or (not owned and row["read_scope"] == "")
        )
        private = (
            owned
            and source.get("visibility") == "private"
            and origin.object_id
            and scope.get("kind") == "owner"
            and scope.get("owner") == owner
        )
        if (public or private) and (not owned or origin.object_id):
            result.append(
                VideoWatch(
                    watched_at=row["watched_at"],
                    title=row["title"],
                    mode=row["mode"],
                    public_excerpt=(row["public_excerpt"] or "") if public else "",
                    origin=origin,
                    visibility="private" if owned else "public",
                    storage_key=row["bvid"],
                    channel=row["channel"],
                )
            )
            if len(result) == limit:
                break
    return result


def _dated_watch_rows(
    conn: sqlite3.Connection,
    owner_clause: str,
    owners: tuple[str, ...],
    since: float,
    through: float,
    newest_first: bool,
    *,
    public_only: bool = False,
    limit: int | None = None,
    verified_only: bool = True,
    include_experiences: bool = True,
):
    visibility = (
        "AND json_extract(source_context, '$.visibility') = 'public'"
        if public_only
        else ""
    )
    verification = (
        f"""AND CASE WHEN json_valid(source_context) THEN
               json_extract(source_context, '$.certainty') = 'observed' {visibility}
             ELSE 0 END"""
        if verified_only
        else ""
    )
    join = ""
    observed = "w.watched_at"
    channel = "'unknown'"
    if include_experiences and table_exists(conn, "source_experiences"):
        join = """LEFT JOIN source_experiences e ON e.store_kind='video' AND e.target_id=w.id
                     AND e.source_plugin=w.source_plugin
                     AND e.platform=w.platform AND e.source_object_id=w.source_object_id
                     AND e.owner_key=w.owner_key AND e.read_scope=w.read_scope"""
        observed = "COALESCE(e.observed_at, w.watched_at)"
        channel = """CASE
             WHEN w.owner_key='' AND e.channel<>'public_autonomous_browse' THEN 'unknown'
             WHEN e.channel='private_share' THEN 'unknown'
             WHEN e.channel='private_chat' AND e.recommended_by=w.owner_key
                 AND w.owner_key<>'' THEN 'private_share'
             ELSE COALESCE(e.channel, 'unknown') END"""
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return cursor.execute(
        f"""
        SELECT {observed} AS watched_at, w.title, w.bvid, w.mode, w.public_excerpt,
               w.platform, w.source_object_id, w.source_context, w.raw_observation,
               w.read_scope, w.owner_key, w.summary, {channel} AS channel
          FROM (SELECT * FROM video_watches WHERE {owner_clause} {verification}) w
          {join}
         WHERE CAST(strftime('%s', {observed}) AS INTEGER) BETWEEN ? AND ?
         ORDER BY julianday({observed}) {"DESC" if newest_first else "ASC"},
                  (w.owner_key = '') ASC
         {"LIMIT ?" if limit is not None else ""}
        """,
        (
            *owners,
            int(since),
            int(through) + 1,
            *((limit,) if limit is not None else ()),
        ),
    )


def read_owned_video_history(
    conn: sqlite3.Connection,
    owners: tuple[str, ...],
    since: float,
    through: float,
    *,
    public_brief: bool,
) -> list[VideoWatch]:
    owner_clause, parameters = owner_predicate(owners)
    rows = _dated_watch_rows(
        conn,
        f"""{owner_clause} AND CASE
              WHEN read_scope='' THEN 1
              WHEN json_valid(read_scope) THEN json_extract(read_scope, '$.kind') IN ('self', 'owner')
              ELSE 0 END""",
        tuple(parameters),
        since,
        through,
        newest_first=False,
        verified_only=False,
        include_experiences=not public_brief,
    )
    watches = []
    for row in rows:
        try:
            observation = json.loads(row["raw_observation"] or "{}")
        except (TypeError, ValueError):
            observation = {}
        if not isinstance(observation, dict):
            observation = {}
        source, origin = _watch_evidence(row, observation)
        if origin is None or (public_brief and not public_video_origin(source, origin)):
            continue
        watches.append(
            VideoWatch(
                row["watched_at"],
                row["title"],
                row["mode"] or observation.get("mode") or "",
                row["public_excerpt"] or "",
                origin,
                source.get("visibility", ""),
                row["bvid"],
                observation_audio_verified(observation),
                private_summary="" if public_brief else row["summary"] or "",
                channel=row["channel"],
            )
        )
    return watches


def read_public_video_watches(
    conn: sqlite3.Connection,
    *,
    owners: tuple[str, ...],
    since: float,
    through: float,
    ownerless_only: bool = False,
    limit: int | None = None,
    newest_first: bool = False,
) -> list[VideoWatch]:
    if not owners:
        return []
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    placeholders = ",".join("?" for _ in owners)
    owner_clause = (
        "owner_key=''"
        if ownerless_only
        else f"(owner_key = '' OR owner_key NOT IN ({placeholders}))"
    )
    rows = _dated_watch_rows(
        conn,
        f"""{owner_clause}
            AND (read_scope='' OR ({_SELF_SCOPE}))""",
        () if ownerless_only else owners,
        since,
        through,
        newest_first,
        public_only=True,
        include_experiences=ownerless_only,
        limit=limit,
    )
    result = []
    for row in rows:
        source, origin = _watch_evidence(row)
        if origin is not None and public_video_origin(source, origin):
            result.append(
                VideoWatch(
                    watched_at=row["watched_at"],
                    title=row["title"],
                    mode=row["mode"],
                    public_excerpt=row["public_excerpt"] or "",
                    origin=origin,
                    visibility="public",
                    storage_key=row["bvid"],
                    audio_verified=observation_audio_verified(row["raw_observation"]),
                    channel=row["channel"],
                )
            )
    return result


_SELF_SCOPE = """CASE WHEN json_valid(read_scope)
    THEN json_extract(read_scope, '$.kind')='self' ELSE 0 END"""


def _visible_video(
    row: sqlite3.Row, source: dict[str, str], origin: VideoOrigin | None
) -> bool:
    scope = _watch_metadata(row["read_scope"])
    if scope.get("kind") == "self":
        # Some v8 private rows have the old self scope. Keep those bound to their original owner.
        if (
            row["owner_key"]
            and source.get("kind") == "self"
            and source.get("visibility") == "private"
        ):
            return origin is not None
        return public_video_origin(source, origin)
    return bool(
        origin is not None
        and row["owner_key"]
        and source.get("visibility") in ("private", "restricted")
        and scope.get("kind") == "owner"
        and scope.get("owner") == row["owner_key"]
    )


def _merge_captions(
    entries: list[dict[str, object]], *legacy_columns: object
) -> list[dict[str, object]]:
    seen = {json.dumps(item, sort_keys=True, ensure_ascii=False) for item in entries}
    for column in legacy_columns:
        for item in video_caption_items(column):
            key = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                entries.append(item)
    return entries


def _video_modes(modes: set[str]) -> str:
    return (
        VIDEO_MODE_MIXED
        if {"video_analysis", "captions_only"} <= modes
        else "+".join(sorted(modes))
    )


def _watch_metadata(value: str) -> dict[str, Any]:
    try:
        raw = json.loads(value or "{}")
    except (ValueError, TypeError):
        return {}
    if isinstance(raw, dict):
        return raw
    return {"legacy_raw_observation": raw} if raw else {}


def _merge_watch_evidence(
    previous: sqlite3.Row, mode: str, analysis: str, summary: str
) -> tuple[str, str, str]:
    segments = [
        part for part in str(previous["analysis"] or "").split("\n\n") if part.strip()
    ]
    for part in analysis.split("\n\n"):
        if part.strip() and part not in segments:
            segments.append(part)
    earlier_summary = str(previous["summary"] or "")
    if earlier_summary:
        summary = (
            f"{earlier_summary}\n{summary}"
            if summary and summary not in earlier_summary
            else earlier_summary
        )
    modes = {part for part in str(previous["mode"] or "").split("+") if part}
    return _video_modes(modes | {mode}), "\n\n".join(segments), summary


class VideoMemory:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    def store_material(
        self,
        material: SourceMaterial,
        *,
        owner_key: str,
        public_excerpt: str,
        observed_at: str,
        post_commit: list[Callable[[], None]],
    ) -> SourceIntakeVerdict:
        """Store reusable video material in the permanent video-only database."""

        session_id = self._runtime.session_id
        source = {
            "kind": "video",
            "platform": material.platform,
            "source_object_id": material.source_object_id,
            "ref": material.raw_locator or "",
            "time": observed_at,
            "certainty": "observed",
            "visibility": material.privacy_scope,
            "processing_version": material.processing_version or "",
            "author_id": material.author or "",
        }
        origin = video_origin(source)
        mode = material.processing_type
        if not origin or not mode or material.material_kind != "processed":
            return SourceIntakeVerdict(False, "invalid_video_material")
        metadata = thaw_json(material.extra_metadata)
        captions = video_caption_items(metadata.get("captions"))
        analysis = str(metadata.get("analysis") or "")
        if not analysis and mode == "video_analysis":
            analysis = material.content
        summary = str(metadata.get("summary") or material.content)
        scope = video_scope_value(
            {"kind": "self"}
            if material.privacy_scope == "public"
            else {"kind": "owner", "owner": owner_key}
        )
        with self._runtime.sqlite.transaction() as conn:
            previous = conn.execute(
                """SELECT * FROM video_watches
                   WHERE source_plugin=? AND platform=? AND source_object_id=? AND cid=?
                     AND owner_key=? AND read_scope=?""",
                (
                    material.source_plugin,
                    material.platform,
                    material.source_object_id,
                    material.segment_id,
                    owner_key,
                    scope,
                ),
            ).fetchone()
            observation = (
                _watch_metadata(previous["raw_observation"]) if previous else {}
            )
            if previous and (
                observation.get("_video_version_ambiguous") is True
                or not _visible_video(previous, *_watch_evidence(previous))
                or (parse_source(previous["source_context"]) or {}).get("visibility")
                != material.privacy_scope
            ):
                # Never fold an unverified version or a different audience into the new material.
                conn.execute(
                    "UPDATE video_watches SET cid=? WHERE id=?",
                    (
                        f"legacy-ambiguous:{material.segment_id}:{previous['id']}",
                        previous["id"],
                    ),
                )
                previous = None
                observation = {}
            if isinstance(metadata.get("audio_verified"), bool):
                observation["audio_verified"] = metadata["audio_verified"]
            if previous:
                mode, analysis, summary = _merge_watch_evidence(
                    previous, mode, analysis, summary
                )
                _merge_captions(captions, previous["captions"])
            fields = {
                "title": material.title,
                "mode": mode,
                "analysis": analysis,
                "captions": json.dumps(captions, ensure_ascii=False),
                "summary": summary,
                "public_excerpt": public_excerpt
                or (previous["public_excerpt"] if previous else ""),
                "source_context": json.dumps(source, ensure_ascii=False),
                "raw_observation": json.dumps(observation, ensure_ascii=False),
                "session_id": session_id,
                "watched_at": observed_at,
                "updated_at": observed_at,
            }
            if previous:
                target_id = int(previous["id"])
                assignments = ", ".join(f"{key}=?" for key in fields)
                conn.execute(
                    f"UPDATE video_watches SET {assignments} WHERE id=?",
                    (*fields.values(), target_id),
                )
            else:
                fields.update(
                    source_plugin=material.source_plugin,
                    bvid=video_storage_key(origin),
                    platform=material.platform,
                    source_object_id=material.source_object_id,
                    owner_key=owner_key,
                    cid=material.segment_id,
                    read_scope=scope,
                    created_at=observed_at,
                )
                names = ", ".join(fields)
                marks = ", ".join("?" for _ in fields)
                cursor = conn.execute(
                    f"INSERT INTO video_watches ({names}) VALUES ({marks})",
                    tuple(fields.values()),
                )
                assert cursor.lastrowid is not None
                target_id = cursor.lastrowid
        if owner_key and owner_key == self._runtime.daily_owner_key:
            post_commit.append(
                lambda: self._runtime.daily_context.record_video_curiosity(
                    material.title, material.content, session_id=session_id
                )
            )
        elif not owner_key and public_excerpt:
            from ..cognitive.public_aftertaste import record_public_watch_aftertaste

            post_commit.append(
                lambda: record_public_watch_aftertaste(
                    self._runtime,
                    material.title,
                    public_excerpt,
                    source=source,
                    session_id=session_id,
                )
            )
        return SourceIntakeVerdict(
            True,
            reason="stored",
            deduplicated=previous is not None,
            credibility="derived_processed",
            store_kind="video",
            target_id=target_id,
        )

    def lookup_material(
        self,
        platform: str,
        source_object_id: str,
        *,
        plugin: str,
        owner_key: str,
        segment_id: str | None = None,
    ) -> dict[str, Any] | None:
        result = self._read_material(
            plugin,
            owner_key,
            platform=platform,
            object_id=source_object_id,
            segment_id=segment_id,
        )
        if (
            result
            or segment_id is not None
            or not self._runtime.sqlite.is_open
            or not plugin
        ):
            return result
        # Other audiences can receive only an approved public passage, without a detail handle.
        rows = self._runtime.sqlite.fetchall(
            f"""SELECT source_context, platform,source_object_id,bvid,public_excerpt
                  FROM video_watches WHERE source_plugin=? AND platform=? AND source_object_id=?
                    AND public_excerpt<>'' AND ({_SELF_SCOPE})
                  ORDER BY id DESC""",
            (plugin, platform, source_object_id),
        )
        for row in rows:
            if public_video_origin(*_watch_evidence(row)):
                return {
                    "store_kind": "video",
                    "extra_metadata": {"public_excerpt": row["public_excerpt"][:900]},
                }
        return None

    def material_detail(
        self, target_id: int, *, plugin: str, owner_key: str
    ) -> dict[str, Any] | None:
        return self._read_material(plugin, owner_key, target_id=target_id)

    def _read_material(
        self,
        plugin: str,
        owner_key: str,
        *,
        target_id: int | None = None,
        platform: str = "",
        object_id: str = "",
        segment_id: str | None = None,
    ) -> dict[str, Any] | None:
        if not self._runtime.sqlite.is_open or not plugin:
            return None
        owners = self._runtime.event_store.read_owner_keys_for(owner_key)
        if owner_key == "" or (
            self._runtime.agent_context == "primary"
            and owner_key == self._runtime.daily_owner_key
        ):
            owners.append("")
        owner_clause, params = owner_predicate(owners)
        conditions = ["source_plugin=?", owner_clause]
        values: list[Any] = [plugin, *params]
        if target_id is not None:
            conditions.append("id=?")
            values.append(target_id)
        else:
            conditions.append("platform=? AND source_object_id=?")
            values.extend([platform, object_id])
            if segment_id is not None:
                conditions.append("cid=?")
                values.append(segment_id)
        rows = self._runtime.sqlite.fetchall(
            f"""SELECT * FROM video_watches
                WHERE {" AND ".join(conditions)}
                ORDER BY (owner_key=''), julianday(watched_at) DESC,id DESC""",
            tuple(values),
        )
        for row in rows:
            source, origin = _watch_evidence(row)
            if not _visible_video(row, source, origin):
                continue
            metadata = _watch_metadata(row["raw_observation"])
            if metadata.get("_video_version_ambiguous") is True:
                continue
            return {
                "store_kind": "video",
                "target_id": int(row["id"]),
                "platform": row["platform"],
                "source_object_id": row["source_object_id"],
                "segment_id": row["cid"],
                "processing_type": row["mode"],
                "processing_version": source.get("processing_version") or "v1",
                "material_kind": "processed",
                "title": row["title"],
                "author": source.get("author_id", ""),
                "raw_locator": source.get("ref", ""),
                "content": row["analysis"] or row["summary"],
                "privacy_scope": source["visibility"],
                "observed_at": row["watched_at"],
                "extra_metadata": {
                    "summary": row["summary"],
                    "analysis": row["analysis"],
                    "captions": video_caption_items(row["captions"]),
                    "audio_verified": observation_audio_verified(metadata),
                    "public_excerpt": row["public_excerpt"]
                    if source["visibility"] == "public"
                    else "",
                },
            }
        return None

    @staticmethod
    def _video_brief(summary: str) -> str:
        text = str(summary or "").strip()
        first = re.split(r"[。！？\n]", text)[0].strip()
        return (first or text)[:80]

    def video_memory_items(
        self, query: str, *, owners: tuple[str, ...], limit: int = 3
    ) -> list[dict[str, Any]]:
        if not self._runtime.sqlite.is_open:
            return []
        text = str(query or "").strip()
        if not text:
            return []
        if not owners:
            return []
        owner_clause, owner_params = owner_predicate(owners)
        rows = self._runtime.sqlite.fetchall(
            f"""SELECT id, bvid, platform, source_object_id, title,
                       CASE WHEN owner_key = '' THEN public_excerpt ELSE summary END AS summary,
                       watched_at, source_context, mode, owner_key, read_scope, public_excerpt
                  FROM video_watches WHERE ({owner_clause} OR owner_key='')
                 ORDER BY watched_at DESC""",
            tuple(owner_params),
        )
        tokens = set(_tokens(text))
        hits = []
        for row in rows:
            source, origin = _watch_evidence(row)
            if not origin or not _visible_video(row, source, origin):
                continue
            if origin.object_id and origin.object_id in text:
                score = 1.0
            else:
                shared = len(
                    tokens
                    & set(_tokens(f"{row['title'] or ''} {row['summary'] or ''}"))
                )
                if shared < 2:
                    continue
                score = shared / len(tokens)
            hits.append((score, row, origin, source))

        hits.sort(key=lambda hit: (hit[0], hit[1]["watched_at"]), reverse=True)
        items = []
        seen = set()
        for _, row, origin, source in hits:
            if origin is not None:
                if origin.object_id and origin.key in seen:
                    continue
                if origin.object_id:
                    seen.add(origin.key)
                source.update(
                    kind="video",
                    platform=origin.platform,
                    source_object_id=origin.object_id,
                    ref=origin.ref,
                )
            title = str(row["title"] or "").strip()
            brief = self._video_brief(str(row["summary"] or ""))
            playback = video_playback_label(str(row["mode"] or "")) or "观看了"
            body = "：".join(
                part
                for part in (f"{playback}：《{title}》" if title else "", brief)
                if part
            )
            items.append(
                {
                    "id": "video:%d" % int(row["id"]),
                    "raw": body,
                    "summary": body,
                    "topic": "视频",
                    "importance": 0.7,
                    "ts": str(row["watched_at"] or ""),
                    "created_at": str(row["watched_at"] or ""),
                    "session_id": "",
                    "experience_subject": "sanae",
                    "fact_subject": "sanae",
                    "attribution": "self",
                    "source_context": source,
                    "source_table": "video",
                    "bvid": str(row["bvid"] or ""),
                    "occurrences": [],
                    "keywords": "",
                    "asked": 0,
                    "asked_at": "",
                    "tier": "",
                    "summary_source": "",
                    "relevance": 1.0,
                    "semantic": 0.0,
                    "embedding_real": False,
                }
            )
            if len(items) == max(1, int(limit)):
                break
        return items
