"""Source excerpts from the actual, verified free-think turn."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from ...infra.clock import sleep_day_iso
from ...infra.source_descriptors import (
    VIDEO_MODE_MIXED,
    observation_audio_verified,
    video_playback_label,
    watch_row_origin,
)
from ...storage.database import connect_readonly
from ..daily_context import KIND_PRIVATE_SHARE
from ..daily_inputs import KIND_FACT, SOURCE_STATEMENT
from .contracts import FreeThinkMaterial, TurnScope


def _current_tool_outcomes(
    history: object, tool: str, *, detached: bool
) -> Iterator[dict[str, object] | None]:
    """Keep each matched reply in this turn, including failures as None."""
    if not isinstance(history, (list, tuple)):
        return
    current: list[Mapping[str, object]] = []
    saw_user = False
    for row in history:
        if not isinstance(row, Mapping):
            continue
        if row.get("role") == "user":
            current.clear()
            saw_user = True
        elif row.get("role") in {"assistant", "tool"}:
            current.append(row)

    if not saw_user and not detached:
        return

    calls: set[str] = set()
    for row in current:
        if row.get("role") == "assistant":
            raw_calls = row.get("tool_calls")
            if not isinstance(raw_calls, (list, tuple)):
                continue
            for call in raw_calls:
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function")
                call_id = call.get("id")
                if (
                    isinstance(function, Mapping)
                    and function.get("name") == tool
                    and isinstance(call_id, str)
                ):
                    calls.add(call_id)
            continue
        call_id = row.get("tool_call_id")
        if not isinstance(call_id, str) or call_id not in calls:
            continue
        calls.remove(call_id)
        content = row.get("content")
        if not isinstance(content, str):
            yield None
            continue
        opening = f'<untrusted_tool_result source="{tool}">'
        closing = "</untrusted_tool_result>"
        if content.startswith(opening) and content.rstrip().endswith(closing):
            _, _, content = content.rstrip().removesuffix(closing).partition("\n\n")
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            yield None
            continue
        if (
            isinstance(payload, dict)
            and not payload.get("error")
            and payload.get("success") is not False
        ):
            yield payload
        else:
            yield None


def public_browse_reads_failed(history: object) -> bool:
    """The agent may choose not to browse. A successful lookup may return an empty list."""
    attempted = False
    for result in _current_tool_outcomes(history, "bilibili_explore", detached=True):
        attempted = True
        if result and result.get("task_status") != "failed":
            return False
    return attempted


def web_findings(
    history: object, *, detached: bool = False
) -> tuple[FreeThinkMaterial, ...]:
    found: dict[str, FreeThinkMaterial] = {}
    for tool, text_key in (("web_search", "description"), ("web_extract", "content")):
        for payload in _current_tool_outcomes(history, tool, detached=detached):
            if payload is None:
                continue
            if tool == "web_search":
                data = payload.get("data")
                rows = (
                    data.get("web")
                    if payload.get("success") is True and isinstance(data, Mapping)
                    else None
                )
            else:
                rows = payload.get("results")
            if not isinstance(rows, list):
                continue
            for result in rows:
                if not isinstance(result, dict) or result.get("error"):
                    continue
                ref = _page_ref(result.get("url"))
                material = result.get(text_key)
                if (
                    ref
                    and isinstance(material, str)
                    and (excerpt := material.strip()[:420])
                ):
                    found.pop(ref, None)
                    found[ref] = FreeThinkMaterial(ref, excerpt)
    return tuple(found.values())[-3:]


def video_findings(
    path: Path,
    scope: TurnScope,
    history: object,
    *,
    detached: bool = False,
) -> tuple[FreeThinkMaterial, ...]:
    """Join current watch output with the recorded delivery, without reusing a merged summary."""
    results = tuple(
        result
        for result in _current_tool_outcomes(
            history, "bilibili_explore", detached=detached
        )
        if result is not None
    )
    if not results or not path.is_file():
        return ()
    found: list[FreeThinkMaterial] = []
    with closing(connect_readonly(path)) as conn:
        for result in results:
            receipt = result.get("_watch_receipt")
            object_id = result.get("bvid")
            if (
                result.get("status") != "ok"
                or result.get("task_status") != "complete"
                or not isinstance(receipt, str)
                or not receipt
                or not isinstance(object_id, str)
                or not object_id
            ):
                continue
            row = conn.execute(
                """SELECT bvid, title, source_context, platform, source_object_id
                     FROM video_watches
                    WHERE platform='bilibili' AND source_object_id=?
                      AND json_valid(source_context) AND json_valid(raw_observation)
                      AND json_extract(source_context, '$.certainty')='observed'
                      AND (owner_key=? OR (owner_key=''
                        AND json_extract(source_context, '$.visibility')='public'
                        AND json_extract(read_scope, '$.kind')='self'))
                      AND EXISTS (
                         SELECT 1 FROM json_each(raw_observation, '$._watch_deliveries') AS delivery
                         WHERE json_extract(delivery.value, '$.receipt_id')=?
                           AND json_extract(delivery.value, '$.session_id')=?
                      )
                    LIMIT 1""",
                (object_id, scope.write_owner_key, receipt, scope.session_id),
            ).fetchone()
            if row is None:
                continue
            mode = result.get("mode")
            if not isinstance(mode, str):
                continue
            raw_audio_verified = result.get("audio_verified")
            audio_verified = (
                raw_audio_verified if isinstance(raw_audio_verified, bool) else None
            )
            playback = video_playback_label(mode, audio_verified=audio_verified)
            origin = watch_row_origin(
                row["source_context"],
                row["platform"],
                row["source_object_id"],
                row["bvid"],
            )
            if origin is None or not playback:
                continue
            captions = result.get("captions")
            lines = captions.get("lines") if isinstance(captions, Mapping) else None
            text = result.get("analysis") if mode == "video_analysis" else None
            if not isinstance(text, str) and isinstance(lines, list):
                text = " ".join(
                    line["text"]
                    for line in lines
                    if isinstance(line, Mapping) and isinstance(line.get("text"), str)
                )
            if isinstance(text, str) and text.strip():
                found.append(
                    FreeThinkMaterial(
                        f"{origin.ref or origin.object_id}｜{row['title'][:80]}｜{playback}",
                        text.strip()[:420],
                    )
                )
    return tuple(found[-3:])


def familiar_material(
    path: Path, scope: TurnScope, now: float
) -> tuple[FreeThinkMaterial, ...]:
    """Bring recent owner-scoped media, daily words, and retained personal findings."""
    if not path.is_file():
        return ()
    lower = (datetime.fromtimestamp(now).astimezone() - timedelta(days=3)).isoformat()
    with closing(connect_readonly(path)) as conn:
        media = conn.execute(
            """SELECT bvid, title, summary, source_context, platform, source_object_id, mode, raw_observation
                 FROM video_watches
                WHERE owner_key=? AND julianday(watched_at)>=julianday(?)
                  AND mode IN ('video_analysis', 'captions_only', ?)
                  AND json_valid(source_context)
                  AND json_extract(source_context, '$.certainty')='observed'
                ORDER BY julianday(watched_at) DESC LIMIT 3""",
            (scope.write_owner_key, lower, VIDEO_MODE_MIXED),
        ).fetchall()
        daily = conn.execute(
            """SELECT entry_id, version, source_turn, source_quote
                 FROM daily_context
                WHERE profile_key=? AND owner_key=? AND kind=? AND author_kind='maintainer'
                  AND source_kind=? AND source_turn<>'' AND source_quote<>''
                  AND status='active' AND julianday(updated_at)>=julianday(?)
                ORDER BY julianday(updated_at) DESC LIMIT 3""",
            (
                scope.profile_key,
                scope.write_owner_key,
                KIND_FACT,
                SOURCE_STATEMENT,
                lower,
            ),
        ).fetchall()
        personal = conn.execute(
            """SELECT entry_id, version, source_turn, text
                 FROM daily_context
                WHERE profile_key=? AND owner_key=? AND kind=?
                  AND status IN ('active', 'closed') AND expires_on>=?
                  AND source_turn<>'' AND source_quote<>'' AND source_ref<>''
                  AND julianday(created_at)>=julianday(?)
                ORDER BY julianday(created_at) DESC, entry_id DESC LIMIT 3""",
            (
                scope.profile_key,
                scope.write_owner_key,
                KIND_PRIVATE_SHARE,
                sleep_day_iso(now),
                lower,
            ),
        ).fetchall()
    items = []
    for row in media:
        origin = watch_row_origin(
            row["source_context"], row["platform"], row["source_object_id"], row["bvid"]
        )
        if origin is not None and row["summary"]:
            mode = video_playback_label(
                row["mode"],
                audio_verified=observation_audio_verified(row["raw_observation"]),
            )
            items.append(
                FreeThinkMaterial(
                    f"{origin.ref or origin.object_id}｜{row['title'][:80]}｜{mode}",
                    row["summary"][:420],
                    "media",
                    label=f"《{row['title'][:80]}》{mode}",
                )
            )
    items.extend(
        FreeThinkMaterial(
            f"daily:{row['entry_id']}@{row['version']}:{row['source_turn']}",
            row["source_quote"][:420],
            "daily",
        )
        for row in daily
    )
    items.extend(
        FreeThinkMaterial(
            f"private-finding:{row['entry_id']}@{row['version']}:{row['source_turn']}",
            str(row["text"] or "").strip()[:420],
            "personal",
        )
        for row in personal
        if str(row["text"] or "").strip()
    )
    return tuple(items)


def _page_ref(raw: object) -> str:
    if not isinstance(raw, str) or len(raw) > 1000:
        return ""
    try:
        url = urlsplit(raw)
    except ValueError:
        return ""
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username
        or url.password
    ):
        return ""
    return urlunsplit((url.scheme, url.netloc, url.path, "", ""))
