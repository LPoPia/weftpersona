"""External source capabilities shared by intake, history, and provenance rendering."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Callable, Mapping
from urllib.parse import urlsplit

from .event_fields import parse_source

BILIBILI_PLATFORM = "bilibili"
BILIBILI_PLUGIN = "bilibili_public"
BILIBILI_REPLY_TABLE = "bilibili_reply_receipts"
_NON_CONVERSATION_SOURCES = frozenset(
    {"subagent", "tool", "system", "background_review", BILIBILI_PLATFORM}
)


def record_bilibili_reply(
    conn: sqlite3.Connection,
    *,
    owner: str,
    receipt_id: str,
    at: float,
    text: str,
    visibility: str,
) -> bool:
    conn.execute(f"""CREATE TABLE IF NOT EXISTS {BILIBILI_REPLY_TABLE} (
        owner_key TEXT NOT NULL, receipt_id TEXT NOT NULL, at REAL NOT NULL,
        text TEXT NOT NULL, visibility TEXT NOT NULL, PRIMARY KEY (owner_key, receipt_id)
    )""")
    cursor = conn.execute(
        f"INSERT OR IGNORE INTO {BILIBILI_REPLY_TABLE} VALUES (?, ?, ?, ?, ?)",
        (owner, receipt_id, at, text, visibility),
    )
    return cursor.rowcount == 1


REPLY_RECEIPT_RECORDERS: dict[str, Callable[..., bool]] = {
    BILIBILI_PLUGIN: record_bilibili_reply,
}


def record_plugin_reply(
    conn: sqlite3.Connection,
    *,
    plugin_id: str,
    owner: str,
    receipt_id: str,
    at: float,
    text: str,
    visibility: str,
) -> bool:
    recorder = REPLY_RECEIPT_RECORDERS.get(plugin_id)
    if recorder is None:
        return False
    return recorder(
        conn,
        owner=owner,
        receipt_id=receipt_id,
        at=at,
        text=text,
        visibility=visibility,
    )


def source_label(platform: str) -> str:
    return "B站" if platform == BILIBILI_PLATFORM else platform


def is_non_conversation_source(platform: str) -> bool:
    return platform in _NON_CONVERSATION_SOURCES


def web_locator(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.username is None
        )
    except ValueError:
        return False


@dataclass(frozen=True)
class VideoOrigin:
    platform: str
    object_id: str
    ref: str

    @property
    def key(self) -> tuple[str, str]:
        return self.platform, self.object_id

    @property
    def label(self) -> str:
        return source_label(self.platform) or "平台"


def video_origin(
    source: Mapping[str, str],
    *,
    platform: str = "",
    object_id: str = "",
    legacy_id: str = "",
    watch_row: bool = False,
) -> VideoOrigin | None:
    """Decode a typed video source, with narrow compatibility for old Bilibili rows."""
    stored_platform = platform.strip().lower()
    stated_platform = source.get("platform", "").strip().lower()
    if stored_platform and stated_platform and stored_platform != stated_platform:
        return None
    platform = stated_platform or stored_platform
    stored_object_id = object_id.strip()
    stated_object_id = source.get("source_object_id", "").strip()
    if stored_object_id and stated_object_id and stored_object_id != stated_object_id:
        return None
    object_id = stated_object_id or stored_object_id
    ref = source.get("ref", "")
    kind = source.get("kind", "")
    if watch_row and platform and object_id and not ref:
        # A legacy local row can be familiar to its owner without a public locator.
        return VideoOrigin(platform, object_id, "")
    if kind == "video":
        if not platform or not object_id or not ref or not web_locator(ref):
            return None
        return VideoOrigin(platform, object_id, ref)

    old_id = _legacy_bilibili_id(legacy_id or object_id)
    if not old_id and kind == "self" and not object_id:
        old_id = _legacy_bilibili_id(ref.rstrip("/").rsplit("/", 1)[-1])
    if (watch_row or kind == "self") and old_id:
        if platform and platform != BILIBILI_PLATFORM:
            return None
        if ref and not _legacy_bilibili_ref_matches(ref, old_id):
            return None
        return VideoOrigin(BILIBILI_PLATFORM, old_id, ref)
    return None


def public_video_origin(source: Mapping[str, str], origin: VideoOrigin | None) -> bool:
    if (
        origin is None
        or not origin.platform
        or not origin.object_id
        or source.get("visibility") != "public"
        or source.get("certainty") != "observed"
    ):
        return False
    return (
        source.get("kind") == "video"
        and source.get("platform") == origin.platform
        and (
            not source.get("source_object_id")
            or source.get("source_object_id") == origin.object_id
        )
        and source.get("ref") == origin.ref
        and bool(origin.ref)
        and web_locator(origin.ref)
    ) or (
        source.get("kind") == "self"
        and origin.platform == BILIBILI_PLATFORM
        and _legacy_bilibili_ref_matches(source.get("ref", ""), origin.object_id)
        and source.get("ref") == origin.ref
    )


def watch_row_origin(
    source_context: object, platform: object, object_id: object, legacy_id: object = ""
) -> VideoOrigin | None:
    return video_origin(
        parse_source(source_context) or {},
        platform=str(platform or ""),
        object_id=str(object_id or ""),
        legacy_id=str(legacy_id or ""),
        watch_row=True,
    )


def video_storage_key(origin: VideoOrigin) -> str:
    return f"{origin.platform}:{origin.object_id}"


def legacy_event_origin(source: Mapping[str, str], raw: str) -> VideoOrigin | None:
    origin = video_origin(source)
    if origin and origin.object_id:
        return origin
    if source.get("platform") or source.get("kind") not in (None, "", "self"):
        return None
    if _legacy_bilibili_playback(raw) and (
        object_id := _legacy_bilibili_id_in_text(raw)
    ):
        return video_origin(
            source, platform=BILIBILI_PLATFORM, object_id=object_id, watch_row=True
        )
    return None


def _legacy_bilibili_id(value: str) -> str:
    """Recognize the old standalone BV identifier only while reading legacy rows."""
    candidate = value.strip()
    if len(candidate) != 12 or not candidate.startswith("BV"):
        return ""
    return candidate if candidate[2:].isalnum() and candidate[2:].isascii() else ""


def _legacy_bilibili_id_in_text(value: str) -> str:
    start = value.find("BV")
    while start >= 0:
        candidate = value[start : start + 12]
        if _legacy_bilibili_id(candidate):
            return candidate
        start = value.find("BV", start + 2)
    return ""


def _legacy_bilibili_ref_matches(ref: str, object_id: str) -> bool:
    return ref.rstrip("/") == f"https://www.bilibili.com/video/{object_id}"


def _legacy_bilibili_playback(raw: str) -> str:
    if "在B站收到该视频的抽样画面分析，音轨未核验：" in raw:
        return "video_analysis"
    if "在B站阅读了该视频的字幕，未观看画面：" in raw:
        return "captions_only"
    return ""


def legacy_playback_mode(origin: VideoOrigin, raw: str) -> str:
    return (
        _legacy_bilibili_playback(raw) if origin.platform == BILIBILI_PLATFORM else ""
    )


VIDEO_MODE_MIXED = "video_analysis+captions_only"

_PLAYBACK_LABELS = {
    "video_analysis": "收到该视频的抽样画面分析，音轨未核验",
    "captions_only": "阅读了该视频的字幕，未观看画面",
    VIDEO_MODE_MIXED: "收到该视频的抽样画面分析并阅读了字幕",
}

_AUDIO_VERIFIED_PLAYBACK_LABELS = {
    "video_analysis": "观看了该视频",
    VIDEO_MODE_MIXED: "观看了该视频并阅读了字幕",
}


def observation_audio_verified(raw_observation: object) -> bool | None:
    """Read explicit audio_verified flag from a video observation dict or JSON string."""
    parsed: object = raw_observation
    if isinstance(raw_observation, str):
        text = raw_observation.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            return None
    if isinstance(parsed, dict) and isinstance(parsed.get("audio_verified"), bool):
        return parsed["audio_verified"]
    return None


def video_playback_label(mode: str, *, audio_verified: bool | None = None) -> str:
    if audio_verified is True and mode in _AUDIO_VERIFIED_PLAYBACK_LABELS:
        return _AUDIO_VERIFIED_PLAYBACK_LABELS[mode]
    return _PLAYBACK_LABELS.get(mode, "")


def video_scope_value(value: object) -> str:
    if isinstance(value, dict):
        parsed = value
    else:
        text = str(value or "").strip()
        if not text:
            return ""
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            return text
    if isinstance(parsed, dict):
        return json.dumps(
            parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    return str(value or "").strip()


def video_caption_items(value: object) -> list[dict[str, object]]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value or "[]")
        except (TypeError, ValueError):
            return []
    else:
        parsed = value
    if isinstance(parsed, dict):
        parsed = parsed.get("lines") or []
    if not isinstance(parsed, list):
        return []
    items: list[dict[str, object]] = []
    for entry in parsed:
        if isinstance(entry, str):
            item: dict[str, object] = {"text": entry}
        elif isinstance(entry, dict):
            item = dict(entry)
            if not str(item.get("text") or "").strip() and item.get("raw"):
                item["text"] = str(item.get("raw") or "")
        else:
            continue
        if str(item.get("text") or "").strip():
            items.append(item)
    return items
