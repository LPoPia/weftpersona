"""Source excerpts from the actual, verified free-think turn."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit, urlunsplit

from ...governance.source_context import self_attribution
from ...infra.clock import sleep_day_iso
from ...infra.event_fields import SELF_SUBJECT
from ...infra.source_descriptors import (
    VIDEO_MODE_MIXED,
    observation_audio_verified,
    video_playback_label,
    video_scope_value,
    watch_row_origin,
)
from ...storage.database import SOURCE_MATERIAL_CID_SQL, connect_readonly, table_exists
from ..daily_context import KIND_PRIVATE_SHARE
from ..daily_inputs import KIND_FACT, SOURCE_STATEMENT
from .contracts import FreeThinkMaterial, TurnScope


def _current_tool_outcomes(
    history: object, tool: str, *, detached: bool
) -> Iterator[tuple[str, dict[str, object] | None]]:
    """Keep each matched reply in this turn, including failures as None."""
    if not isinstance(history, (list, tuple)):
        return
    saw_user = detached
    calls: set[str] = set()
    results: list[tuple[str, object]] = []

    def call(cid: object, name: object) -> None:
        if isinstance(cid, str) and cid and name == tool:
            calls.add(cid)

    def reply(cid: object, value: object) -> None:
        if isinstance(cid, str) and cid in calls:
            calls.remove(cid)
            results.append((cid, value))

    for row in history:
        if not isinstance(row, Mapping):
            continue
        role, content = row.get("role"), row.get("content")
        if role == "user":
            # Anthropic merges consecutive user messages. A real user block
            # after tool results starts another turn and retires those results.
            if (
                isinstance(content, list)
                and content
                and all(
                    isinstance(part, Mapping) and part.get("type") == "tool_result"
                    for part in content
                )
            ):
                for part in content:
                    reply(
                        part.get("tool_use_id"),
                        None if part.get("is_error") else part.get("content"),
                    )
            else:
                saw_user = True
                calls.clear()
                results.clear()
        elif role == "assistant":
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping) and part.get("type") == "tool_use":
                        call(part.get("id"), part.get("name"))
            raw_calls = row.get("tool_calls")
            if isinstance(raw_calls, (list, tuple)):
                for item in raw_calls:
                    if isinstance(item, Mapping) and isinstance(
                        fn := item.get("function"), Mapping
                    ):
                        call(item.get("id"), fn.get("name"))
        elif role == "tool":
            reply(
                row.get("tool_call_id"),
                content if row.get("name") in (None, "", "tool_call", tool) else None,
            )
        elif role is None and row.get("type") == "function_call":
            call(row.get("call_id"), row.get("name"))
        elif role is None and row.get("type") == "function_call_output":
            reply(row.get("call_id"), row.get("output"))

    if not saw_user:
        return
    for call_id, content in results:
        if isinstance(content, list):
            content = "".join(
                part["text"]
                for part in content
                if isinstance(part, Mapping)
                and part.get("type") in ("text", "input_text")
                and isinstance(part.get("text"), str)
            )
        if not isinstance(content, str):
            yield call_id, None
            continue
        closing = "</untrusted_tool_result>"
        opening = f'<untrusted_tool_result source="{tool}">'
        if content.startswith(opening) and content.rstrip().endswith(closing):
            _, _, content = content.rstrip().removesuffix(closing).partition("\n\n")
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            yield call_id, None
            continue
        if (
            isinstance(payload, dict)
            and not payload.get("error")
            and payload.get("success") is not False
        ):
            yield call_id, payload
        else:
            yield call_id, None


def public_browse_reads_failed(history: object) -> bool:
    """The agent may choose not to browse. A successful lookup may return an empty list."""
    attempted = False
    for _, result in _current_tool_outcomes(history, "bilibili_explore", detached=True):
        attempted = True
        if result and result.get("task_status") != "failed":
            return False
    return attempted


def web_read_items(
    history: object, *, detached: bool = False
) -> Iterator[tuple[str, str, str, bool, FreeThinkMaterial]]:
    indexed: set[str] = set()
    for tool, text_key in (("web_search", "description"), ("web_extract", "content")):
        for call_id, payload in _current_tool_outcomes(
            history, tool, detached=detached
        ):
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
                    url = str(result["url"])
                    if tool == "web_search" and url == ref:
                        indexed.add(url)
                    public = url in indexed
                    identity = (
                        ref if public else hashlib.sha256(url.encode()).hexdigest()
                    )
                    yield (
                        call_id,
                        tool,
                        identity,
                        public,
                        FreeThinkMaterial(ref, excerpt),
                    )


def web_findings(
    history: object, *, detached: bool = False
) -> tuple[FreeThinkMaterial, ...]:
    """Historical tool output can supply a passage, never an experience ID."""
    found: dict[str, FreeThinkMaterial] = {}
    for _, _, _, _, item in web_read_items(history, detached=detached):
        found.pop(item.ref, None)
        found[item.ref] = item
    return tuple(found.values())[-3:]


# A watch can merge older segments. Only the delivered passage belongs to this turn.
_video_lock = Lock()
_passages: OrderedDict[
    tuple[Path, str],
    dict[tuple[str, str, str, int, str], tuple[FreeThinkMaterial, Callable[[], bool]]],
] = OrderedDict()


def remember_video_passage(
    data_dir: Path,
    turn_id: str,
    *,
    session_id: str,
    owner: str,
    plugin: str,
    target_id: int,
    receipt: str,
    excerpt: str,
    title: str,
    locator: str,
    mode: str,
    audio_verified: bool,
    is_active: Callable[[], bool],
) -> None:
    playback = video_playback_label(mode, audio_verified=audio_verified)
    if not playback or not excerpt:
        return
    item = FreeThinkMaterial(f"{locator}｜{title[:80]}｜{playback}", excerpt[:420])
    with _video_lock:
        current = _passages.setdefault((data_dir, turn_id), {})
        current[session_id, owner, plugin, target_id, receipt] = item, is_active
        if len(current) > 3:
            current.pop(next(iter(current)))
        if len(_passages) > 32:
            _passages.popitem(last=False)


def discard_passages(data_dir: Path, turn_id: str) -> None:
    with _video_lock:
        _passages.pop((data_dir, turn_id), None)


def source_findings(scope: TurnScope) -> tuple[FreeThinkMaterial, ...]:
    """Resolve real contacts against the original audience and each independent store."""
    path = scope.data_dir / "sanae.db"
    owner = scope.write_owner_key
    if not owner or not scope.session_id or not scope.turn_id or not path.is_file():
        return ()
    with _video_lock:
        passages = dict(_passages.get((scope.data_dir, scope.turn_id), {}))
    _, _, _, read_scope = self_attribution(owner)
    found: dict[tuple[str, str, str, str, str], FreeThinkMaterial] = {}
    with closing(connect_readonly(path)) as conn:
        if not table_exists(conn, "source_experiences"):
            return ()
        contacts = conn.execute(
            """SELECT id,store_kind,target_id,source_plugin,platform,source_object_id,cid,
                      read_scope,receipt FROM source_experiences
                 WHERE session_id=? AND turn_id=? AND owner_key=? AND actor=?
                   AND source_plugin<>'' AND receipt<>''
                 ORDER BY id""",
            (scope.session_id, scope.turn_id, owner, SELF_SUBJECT),
        ).fetchall()
        for row in contacts:
            plugin, platform, object_id = (
                row["source_plugin"],
                row["platform"],
                row["source_object_id"],
            )
            target = row["target_id"]
            identity = (target, owner, plugin, platform, object_id, row["cid"])
            if row["store_kind"] == "material" and row["read_scope"] == read_scope:
                data = conn.execute(
                    f"""SELECT title,content,raw_locator FROM source_materials
                        WHERE id=? AND owner_key=? AND source_plugin=? AND platform=?
                          AND source_object_id=? AND {SOURCE_MATERIAL_CID_SQL}=?""",
                    identity,
                ).fetchone()
                if not data or not data["content"].strip():
                    continue
                item = FreeThinkMaterial(
                    data["raw_locator"] or object_id,
                    data["content"].strip()[:420],
                    label=str(data["title"] or "")[:80],
                )
            elif row["store_kind"] == "video":
                staged = passages.get(
                    (scope.session_id, owner, plugin, target, row["receipt"])
                )
                if staged is None or not staged[1]():
                    continue
                data = conn.execute(
                    """SELECT source_context FROM video_watches
                        WHERE id=? AND owner_key=? AND source_plugin=? AND platform=?
                          AND source_object_id=? AND cid=? AND read_scope=?""",
                    (*identity, row["read_scope"]),
                ).fetchone()
                if not data or row["read_scope"] not in (
                    video_scope_value({"kind": "self"}),
                    video_scope_value({"kind": "owner", "owner": owner}),
                ):
                    continue
                item = staged[0]
            else:
                continue
            key = row["store_kind"], plugin, platform, object_id, row["cid"]
            found.pop(key, None)
            found[key] = replace(item, experience_id=row["id"])
    return tuple(found.values())[-3:]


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
