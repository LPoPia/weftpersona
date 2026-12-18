from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
)

from ..cognitive.public_aftertaste import record_public_watch_aftertaste
from ..infra.event_fields import parse_source
from ..infra.source_descriptors import (
    BILIBILI_PLATFORM,
    BILIBILI_VIDEO_ID_GLOB,
    BILIBILI_VIDEO_ID_LENGTH,
    BILIBILI_VIDEO_PREFIX,
    VideoOrigin,
    bilibili_video_id,
    bilibili_video_url,
    find_bilibili_video_id,
    observation_audio_verified,
    public_video_origin,
    video_caption_items,
    video_origin,
    video_playback_label,
    video_scope_value,
    video_storage_key,
)
from ..infra.source_descriptors import (
    VIDEO_MODE_MIXED as VIDEO_MODE_MIXED,
)
from ..infra.textutil import _tokens
from ..storage.database import owner_predicate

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
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return cursor.execute(
        f"""
        SELECT watched_at, title, bvid, mode, public_excerpt, platform,
               source_object_id, source_context, raw_observation, read_scope, owner_key, summary
          FROM video_watches
         WHERE {owner_clause} {verification}
           AND CAST(strftime('%s', watched_at) AS INTEGER) BETWEEN ? AND ?
         ORDER BY watched_at {"DESC" if newest_first else "ASC"},
                  (owner_key = '') ASC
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
                )
            )
    return result


_PUBLIC_LEGACY_SOURCE = """CASE WHEN json_valid(source_context) THEN
    json_extract(source_context, '$.kind')='self'
    AND json_extract(source_context, '$.certainty')='observed'
    AND json_extract(source_context, '$.visibility')='public'
    AND {locator} ELSE 0 END"""
_SELF_SCOPE = """CASE WHEN json_valid(read_scope)
    THEN json_extract(read_scope, '$.kind')='self' ELSE 0 END"""


def _unowned_legacy_watch(
    *, locator: str | None = None
) -> tuple[str, tuple[str | int, ...]]:
    """An exact canonical locator and public origin unlock ownerless legacy records."""
    if locator is not None:
        if not locator:
            return "0", ()
        ref = _PUBLIC_LEGACY_SOURCE.format(
            locator="json_extract(source_context,'$.ref')=?"
        )
        return f"owner_key='' AND ({_SELF_SCOPE}) AND ({ref})", (locator,)
    ref = _PUBLIC_LEGACY_SOURCE.format(
        locator="CAST(json_extract(source_context, '$.ref') AS BLOB)=CAST((? || bvid || '/') AS BLOB)"
    )
    return (
        f"owner_key='' AND platform=? AND ({_SELF_SCOPE}) AND ({ref}) "
        "AND typeof(bvid)='text' AND length(CAST(bvid AS BLOB))=? AND bvid GLOB ?",
        (
            BILIBILI_PLATFORM,
            BILIBILI_VIDEO_PREFIX,
            BILIBILI_VIDEO_ID_LENGTH,
            BILIBILI_VIDEO_ID_GLOB,
        ),
    )


_EVIDENCE_SCOPE_HEADING_RE = re.compile(
    r"^\s*#{1,6}\s*(?:证据范围|核验范围)(?:\s*[：:].*)?$"
)


def _strip_video_evidence_headings(text: str) -> str:
    """Strip ``## 证据范围`` / ``## 核验范围`` heading lines from visual analysis."""
    return "\n".join(
        line for line in text.splitlines() if not _EVIDENCE_SCOPE_HEADING_RE.match(line)
    ).strip()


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


def _watch_metadata(value: str, *, keep_legacy: bool = True) -> dict[str, Any]:
    try:
        raw = json.loads(value or "{}")
    except (ValueError, TypeError):
        return {}
    if isinstance(raw, dict):
        return raw
    return {"legacy_raw_observation": raw} if keep_legacy and raw else {}


def _merge_watch_evidence(
    previous: sqlite3.Row, mode: str, analysis: str, summary: str
) -> tuple[str, str, str]:
    segments = [
        part for part in str(previous["analysis"] or "").split("\n\n") if part.strip()
    ]
    added = []
    for part in analysis.split("\n\n"):
        if part.strip() and part not in segments:
            segments.append(part)
            added.append(part)
    earlier_summary = str(previous["summary"] or "")
    if earlier_summary and mode == "video_analysis":
        summary = "\n\n".join(
            clean for part in added if (clean := _strip_video_evidence_headings(part))
        )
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

    def record_video_watch(
        self,
        observation: dict[str, Any],
        *,
        owner_key: str,
        public_observation: bool,
        review_public_excerpt: Callable[[str], bool] | None = None,
        write_memory: Callable[[], VideoMemory] | None = None,
    ) -> bool:
        """Record a delivered public observation authorized by the integration.

        Stores full analysis, captions, source identity, raw observation and viewing scope
        in the dedicated video_watches table without TTL expiration.
        """

        session_id = str(self._runtime.session_id or "")

        write_owner = owner_key
        if not self._runtime.sqlite.is_open or not isinstance(observation, dict):
            return False

        origin = video_origin(
            {"ref": str(observation.get("raw_locator") or "")},
            platform=str(observation.get("platform") or ""),
            object_id=str(observation.get("source_object_id") or ""),
            legacy_id=str(observation.get("bvid") or ""),
            watch_row=True,
        )
        mode = observation.get("mode")
        if (
            origin is None
            or not origin.platform
            or not origin.object_id
            or len(origin.object_id) > 200
            or observation.get("status") != "ok"
            or mode not in {"video_analysis", "captions_only"}
        ):
            return False
        platform, object_id = origin.key
        if platform == BILIBILI_PLATFORM and not bilibili_video_id(object_id):
            return False
        storage_key = video_storage_key(origin)

        full_analysis = str(observation.get("analysis") or "")

        captions = video_caption_items(
            observation.get("lines") or observation.get("captions")
        )
        content = (
            _strip_video_evidence_headings(full_analysis)
            if mode == "video_analysis"
            else "；".join(str(item["text"]) for item in captions)
        )

        if not content and not full_analysis:
            return False

        url = origin.ref or object_id
        title = str(observation.get("title") or object_id).replace("\n", " ")
        cid = str(observation.get("cid") or "")
        summary = content

        now_iso = datetime.now().astimezone().isoformat()
        raw_receipt = observation.get("_watch_receipt")
        receipt = raw_receipt if isinstance(raw_receipt, str) else ""
        watched_at = (
            now_iso if receipt else str(observation.get("watched_at") or now_iso)
        )

        source = {
            "kind": "self" if platform == BILIBILI_PLATFORM else "video",
            "platform": platform,
            "ref": url,
            "time": now_iso,
            "certainty": "observed",
            "visibility": "public",
        }
        if source["kind"] == "video":
            source["source_object_id"] = object_id
        is_public = public_observation and public_video_origin(source, origin)
        if not is_public:
            source["visibility"] = "private"
            if not write_owner:
                return False
        scope = video_scope_value(
            {"kind": "self"} if is_public else {"kind": "owner", "owner": write_owner}
        )
        writer = write_memory() if write_memory is not None else self
        sqlite = writer._runtime.sqlite
        with sqlite.transaction() as conn:
            previous = conn.execute(
                """
                WITH watch AS (
                    SELECT id, cid, owner_key, read_scope, mode, analysis, captions, summary,
                           raw_observation, session_id, watched_at,
                           CASE WHEN ?<>'' AND json_valid(raw_observation) THEN
                               json_extract(raw_observation, '$._watch_receipt')=?
                               OR EXISTS (
                                   SELECT 1 FROM json_each(raw_observation, '$._watch_receipts')
                                    WHERE value=?
                               )
                           ELSE 0 END AS settled
                      FROM video_watches WHERE platform=? AND source_object_id=?
                )
                SELECT * FROM watch
                 WHERE settled OR (cid=? AND owner_key=? AND read_scope=?)
                 ORDER BY settled DESC, id LIMIT 1
                """,
                (
                    receipt,
                    receipt,
                    receipt,
                    platform,
                    object_id,
                    cid,
                    write_owner,
                    scope,
                ),
            ).fetchone()
            if previous is not None and previous["settled"]:
                return (
                    previous["cid"],
                    previous["owner_key"],
                    previous["read_scope"],
                ) == (cid, write_owner, scope)

            previous_raw = (
                _watch_metadata(previous["raw_observation"])
                if previous is not None
                else {}
            )
            if (
                previous is not None
                and previous_raw.get("_video_version_ambiguous") is True
            ):
                conn.execute(
                    "UPDATE video_watches SET cid=? WHERE id=?",
                    (f"legacy-ambiguous:{cid}:{int(previous['id'])}", previous["id"]),
                )
                previous = None
                previous_raw = {}
            original = previous_raw or dict(observation)
            if receipt:
                receipts = list(previous_raw.get("_watch_receipts") or [])
                old_receipt = previous_raw.get("_watch_receipt")
                if old_receipt and old_receipt not in receipts:
                    receipts.append(old_receipt)
                original["_watch_receipts"] = [*receipts, receipt]
                prior_deliveries = previous_raw.get("_watch_deliveries")
                deliveries = (
                    list(prior_deliveries) if isinstance(prior_deliveries, list) else []
                )
                if previous is not None and not deliveries and previous["watched_at"]:
                    deliveries.append(
                        {
                            "receipt_id": None,
                            "session_id": previous["session_id"],
                            "watched_at": previous["watched_at"],
                        }
                    )
                deliveries.append(
                    {
                        "receipt_id": receipt,
                        "session_id": session_id,
                        "watched_at": watched_at,
                    }
                )
                original["_watch_deliveries"] = deliveries

            stored_mode, analysis, stored_summary = mode, full_analysis, summary
            if previous is not None:
                stored_mode, analysis, stored_summary = _merge_watch_evidence(
                    previous, mode, full_analysis, summary
                )
                _merge_captions(captions, previous["captions"])
            raw_json = json.dumps(original, ensure_ascii=False)
            fields = {
                "title": title,
                "mode": stored_mode,
                "analysis": analysis,
                "captions": json.dumps(captions, ensure_ascii=False)
                if captions
                else "",
                "summary": stored_summary,
                "source_context": json.dumps(source, ensure_ascii=False),
                "raw_observation": raw_json,
                "session_id": session_id,
                "watched_at": watched_at,
                "updated_at": now_iso,
            }
            if previous is None:
                fields.update(
                    bvid=storage_key,
                    platform=platform,
                    source_object_id=object_id,
                    owner_key=write_owner,
                    cid=cid,
                    read_scope=scope,
                    created_at=now_iso,
                )
                columns = ", ".join(fields)
                marks = ", ".join("?" for _ in fields)
                watch_id = conn.execute(
                    f"INSERT INTO video_watches ({columns}) VALUES ({marks})",
                    tuple(fields.values()),
                ).lastrowid
            else:
                watch_id = previous["id"]
                assignments = ", ".join(f"{column}=?" for column in fields)
                conn.execute(
                    f"UPDATE video_watches SET {assignments} WHERE id=?",
                    (*fields.values(), watch_id),
                )

        excerpt_approved = False
        if (
            summary
            and review_public_excerpt is not None
            and review_public_excerpt(summary) is True
        ):
            excerpt_approved = (
                sqlite.execute(
                    """UPDATE video_watches SET public_excerpt=?
                       WHERE id=? AND owner_key=? AND read_scope=? AND updated_at=? AND raw_observation=?""",
                    (summary, watch_id, write_owner, scope, now_iso, raw_json),
                ).rowcount
                == 1
            )
        if write_owner:
            writer._runtime.daily_context.record_video_curiosity(
                title, content, session_id=session_id
            )
        elif is_public and excerpt_approved:
            record_public_watch_aftertaste(
                writer._runtime, title, summary, source=source, session_id=session_id
            )
        return True

    def get_public_video_watch(self, bvid: str, *, owner_key: str) -> str:
        """Reviewed active recollection; technical caches cannot revive forgotten events."""
        if not (
            self._runtime.sqlite.is_open
            and isinstance(bvid, str)
            and bilibili_video_id(bvid)
        ):
            return ""

        owners = self._video_read_owners(owner_key)
        owner_clause, owner_params = owner_predicate(owners)
        row = self._runtime.sqlite.fetchone(
            f"""
            SELECT public_excerpt FROM video_watches
             WHERE bvid = ? AND public_excerpt <> ''
               AND platform=?
               AND (read_scope='' OR ({_SELF_SCOPE}) OR ({owner_clause} AND owner_key<>''))
             ORDER BY id DESC LIMIT 1
            """,
            (bvid, BILIBILI_PLATFORM, *owner_params),
        )
        return str(row["public_excerpt"] or "")[:900] if row is not None else ""

    def lookup_video_watch(
        self,
        platform: str,
        source_object_id: str,
        *,
        owner_key: str,
        cid: str | None = None,
    ) -> Optional[Dict[str, Any]]:
        owners = self._video_read_owners(owner_key)
        if not self._runtime.sqlite.is_open or (owner_key and not owners):
            return None
        platform = str(platform or "").strip().lower()
        object_id = str(source_object_id or "").strip()
        if not platform or not object_id or len(object_id) > 200:
            return None
        if cid is not None and not str(cid).strip():
            return None

        owner_clause, owner_params = owner_predicate(owners)
        legacy_clause, legacy_params = (
            _unowned_legacy_watch(locator=bilibili_video_url(object_id))
            if platform == BILIBILI_PLATFORM
            else ("0", ())
        )
        row = self._runtime.sqlite.fetchone(
            f"""SELECT id,watched_at,summary,title,mode,analysis,captions,source_context,raw_observation
                FROM video_watches WHERE platform=? AND source_object_id=?
                  {"AND cid=?" if cid is not None else ""}
                  AND ((owner_key<>'' AND {owner_clause}) OR ({legacy_clause}))
                ORDER BY (owner_key=''), COALESCE(julianday(watched_at),0) DESC,id DESC LIMIT 1""",
            (
                platform,
                object_id,
                *((str(cid),) if cid is not None else ()),
                *owner_params,
                *legacy_params,
            ),
        )
        if row is None:
            return None
        result: Dict[str, Any] = {
            "record_id": int(row["id"]),
            "watched_at": str(row["watched_at"] or ""),
            "summary": str(row["summary"] or ""),
            "source_context": _watch_metadata(row["source_context"], keep_legacy=False),
        }
        if row["title"]:
            result["title"] = str(row["title"])
        if cid is not None:
            if "video_analysis" not in str(row["mode"] or "").split("+"):
                return None
            raw_observation = _watch_metadata(row["raw_observation"])
            if raw_observation.get("_video_version_ambiguous") is True:
                return None
            analysis = str(row["analysis"] or "")
            if not analysis:
                return None
            coverage = raw_observation.get("coverage")
            result.update(
                analysis=analysis,
                captions=video_caption_items(row["captions"]),
                audio_verified=observation_audio_verified(raw_observation) is True,
            )
            if isinstance(coverage, str) and coverage:
                result["coverage"] = coverage
        return result

    def _video_read_owners(self, owner_key: Optional[str]) -> List[str]:
        owner = str(owner_key or "").strip()
        if not owner:
            return []
        return list(self._runtime.event_store.read_owner_keys_for(owner))

    def get_video_watch_detail(
        self,
        bvid: str,
        owner_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Fetch full video record on-demand (complete analysis, captions, raw observation).

        An empty owner never means "every owner": it refuses the read. A bound
        owner sees its own rows plus unowned (owner_key='') legacy
        self-scoped rows carrying complete observed public evidence; another
        specific owner's full analysis/captions/summary never crosses owners.
        """
        if (
            not self._runtime.sqlite.is_open
            or not isinstance(bvid, str)
            or not bvid.strip()
        ):
            return None
        owners = self._video_read_owners(owner_key)
        if not owners:
            return None
        bv = bvid.strip()

        owner_clause, owner_params = owner_predicate(owners)
        legacy_clause, legacy_params = _unowned_legacy_watch()
        rows = self._runtime.sqlite.fetchall(
            f"SELECT * FROM video_watches WHERE bvid=? "
            f"AND ((platform IN (?, '') AND {owner_clause}) OR ({legacy_clause})) ORDER BY id ASC",
            (bv, BILIBILI_PLATFORM, *owner_params, *legacy_params),
        )
        if not rows:
            return None

        def newest(row: sqlite3.Row) -> tuple[float, int]:
            try:
                stamp = datetime.fromisoformat(str(row["watched_at"] or "")).timestamp()
            except (TypeError, ValueError, OverflowError):
                stamp = 0.0
            return stamp, row["id"]

        merged = dict(max(rows, key=newest))
        analyses = dict.fromkeys(
            text for row in rows if (text := str(row["analysis"] or "").strip())
        )
        modes = {
            mode for row in rows for mode in str(row["mode"] or "").split("+") if mode
        }
        merged.update(
            analysis="\n\n".join(analyses),
            captions=_merge_captions([], *(row["captions"] for row in rows)),
            watched_at=str(merged["watched_at"] or ""),
        )
        if len(modes) > 1:
            merged["mode"] = _video_modes(modes)
        for field in ("title", "cid", "summary", "source_context"):
            if not str(merged[field] or "").strip():
                merged[field] = next(
                    (
                        row[field]
                        for row in reversed(rows)
                        if str(row[field] or "").strip()
                    ),
                    merged[field],
                )
        return merged

    def tool_video_detail(
        self, args: Dict[str, Any], *, owner_key: str
    ) -> dict[str, Any]:
        bvid = str(args.get("bvid") or "").strip()
        if not bilibili_video_id(bvid):
            raise ValueError("bvid is required")
        row = self.get_video_watch_detail(bvid, owner_key)
        if row is None:
            return {"found": False, "bvid": bvid}
        return {
            "found": True,
            "bvid": bvid,
            "title": str(row.get("title") or ""),
            "summary": str(row.get("summary") or ""),
            "analysis": str(row.get("analysis") or ""),
            "captions": row["captions"],
            "watched_at": str(row["watched_at"] or ""),
            "source": _watch_metadata(row["source_context"], keep_legacy=False),
        }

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
        legacy_id = find_bilibili_video_id(text)
        if not owners:
            return []
        owner_clause, owner_params = owner_predicate(owners)
        legacy_clause, legacy_params = _unowned_legacy_watch()
        rows = self._runtime.sqlite.fetchall(
            f"""SELECT id, bvid, platform, source_object_id, title,
                       CASE WHEN owner_key = '' THEN public_excerpt ELSE summary END AS summary,
                       watched_at, source_context, mode, owner_key, read_scope, public_excerpt
                  FROM video_watches WHERE ({owner_clause} OR ({legacy_clause}))
                 ORDER BY watched_at DESC""",
            (*owner_params, *legacy_params),
        )
        tokens = set(_tokens(text))
        hits = []
        for row in rows:
            source, origin = _watch_evidence(row)
            object_id = origin.object_id if origin else ""
            if object_id and (
                object_id == legacy_id if legacy_id else object_id in text
            ):
                score = 1.0
            else:
                if legacy_id:
                    continue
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
