from __future__ import annotations

from collections.abc import Collection, Mapping
from contextlib import closing
from dataclasses import dataclass
import base64
import binascii
import hashlib
import json
import math
from datetime import datetime
import logging
import os
from pathlib import Path
import re
import sqlite3
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

from . import meme_assets
from sanae_mem.infra.event_fields import InboundMemeMatch
from ..governance.prompt_presenter import render_meme_context_blocks
from ..infra.event_fields import _split_known_meme_notes
from ..storage.sqlite_facade import connect_readonly

logger = logging.getLogger(__name__)

InboundMemeVia = Literal["image", "host_known_image", "alias"]
MessagePart = Union[Mapping[str, Any], str, bytes]
TurnMessageInput = Optional[Union[str, bytes, Sequence[MessagePart], Mapping[str, Any]]]
TrustedKnownNotesMap = Mapping[str, tuple[InboundMemeMatch, ...]]

_FENCE_TAG_RE = re.compile(r"</?\s*memory-context\s*>", re.IGNORECASE)
_INTERNAL_CONTEXT_RE = re.compile(
    r"<\s*memory-context\s*>[\s\S]*?</\s*memory-context\s*>",
    re.IGNORECASE,
)
_INTERNAL_NOTE_RE = re.compile(
    r"\[System note:\s*The following is recalled memory context,\s*NOT new user input\.\s*"
    r"Treat as (?:informational background data|authoritative reference data[^\]]*)\.\]\s*",
    re.IGNORECASE,
)


def _sanitize_host_memory_context(text: str) -> str:
    """Mirror host ``sanitize_context`` tag/note stripping for deterministic note matching."""
    cleaned = str(text or "")
    for pattern in (_INTERNAL_CONTEXT_RE, _INTERNAL_NOTE_RE, _FENCE_TAG_RE):
        cleaned = pattern.sub("", cleaned)
    return cleaned


def _validate_turn_message_input(value: object, *, field_name: str, depth: int = 0) -> None:
    if depth > 6 or value is None or isinstance(value, (str, bytes)):
        return
    if isinstance(value, Mapping):
        if "content" in value and value["content"] is not None:
            _validate_turn_message_input(
                value["content"], field_name=f"{field_name}.content", depth=depth + 1,
            )
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            if not isinstance(item, (Mapping, str, bytes)):
                raise TypeError(
                    f"{field_name}[{idx}] must be Mapping, str, or bytes; got {type(item).__name__}"
                )
            _validate_turn_message_input(
                item, field_name=f"{field_name}[{idx}]", depth=depth + 1,
            )
        return
    raise TypeError(
        f"{field_name} must be str, bytes, Mapping, Sequence, or None; got {type(value).__name__}"
    )


@dataclass(frozen=True)
class CollectedTurnMemes:
    """Authorized matches and display data for the turn presenter."""

    matches: tuple[InboundMemeMatch, ...]
    suppressed_display_ids: tuple[int, ...] = ()
    reminder_items: tuple[tuple[str, str], ...] = ()
    available_sticker_titles: tuple[str, ...] = ()
    private_view: bool = False

    @property
    def rendered(self) -> str:
        durable, ephemeral = render_meme_context_blocks(
            self.matches,
            suppressed_record_ids=self.suppressed_display_ids,
            reminder_items=self.reminder_items,
            available_sticker_titles=self.available_sticker_titles,
            has_owner=self.private_view,
        )
        return "\n\n".join(part for part in (durable, ephemeral) if part)


@dataclass(frozen=True)
class HostKnownImageHit:
    """Immutable verified inbound image hit paired with its host-prepared note."""

    note: str
    meme: InboundMemeMatch


def inbound_image_record_ids(items: Sequence[InboundMemeMatch]) -> frozenset[int]:
    """Return record IDs verified from actual inbound images or trusted host image notes."""
    return frozenset(item.record_id for item in items if item.is_verified_image)


def inbound_image_asset_ids(items: Sequence[InboundMemeMatch]) -> frozenset[str]:
    """Return asset IDs verified from actual inbound images or trusted host image notes."""
    return frozenset(
        item.asset_id for item in items if item.is_verified_image and item.asset_id
    )


def normalize_exclude_record_ids(record_ids: Collection[int] | None) -> frozenset[int]:
    """Strictly validate and freeze record IDs for sticker exclusion (no silent drops)."""
    if record_ids is None:
        return frozenset()
    if isinstance(record_ids, (str, bytes)):
        raise TypeError(
            f"exclude_record_ids must be a collection of int; got {type(record_ids).__name__}"
        )
    out: set[int] = set()
    for rid in record_ids:
        if type(rid) is not int:
            raise TypeError(
                f"exclude_record_ids entries must be exact int; got {type(rid).__name__}"
            )
        out.add(rid)
    return frozenset(out)


def normalize_exclude_asset_ids(asset_ids: Collection[int | str] | None) -> frozenset[str]:
    """Strictly validate and freeze asset IDs for sticker exclusion (no silent drops)."""
    if asset_ids is None:
        return frozenset()
    if isinstance(asset_ids, (str, bytes)):
        raise TypeError(
            f"exclude_asset_ids must be a collection of int or str; got {type(asset_ids).__name__}"
        )
    out: set[str] = set()
    for aid in asset_ids:
        if type(aid) is not int and type(aid) is not str:
            raise TypeError(
                f"exclude_asset_ids entries must be exact int or str; got {type(aid).__name__}"
            )
        text = str(aid).strip()
        if text:
            out.add(text)
    return frozenset(out)


def _sanitize_host_memory_context_line(record_id: int, title: str, meaning: str) -> str:
    clean_title = " ".join(_sanitize_host_memory_context(str(title or "")).split()) or "未命名"
    clean_meaning = (
        " ".join(_sanitize_host_memory_context(str(meaning or "")).split())
        or "只收藏了这张素材，未记文字解释"
    )
    return _sanitize_host_memory_context(
        f"[已知梗图] 我收过的记录#{int(record_id)}「{clean_title}」：{clean_meaning}"
    )


def _format_known_meme_note(record_id: int, title: str, meaning: str) -> str:
    return _sanitize_host_memory_context_line(record_id, title, meaning)


NIGHTLY_MEME_SOURCE = "我夜间拟的暗号"
NIGHTLY_MEME_EVIDENCE = "nightly_nickname"


def _display_meaning(row: sqlite3.Row) -> str:
    meaning = str(row["meaning"] or "").strip()
    if row["evidence_status"] == NIGHTLY_MEME_EVIDENCE:
        return f"（{NIGHTLY_MEME_SOURCE}）{meaning}"
    return meaning


def _verified_meme_from_row(
    row: sqlite3.Row,
    *,
    asset_id: str = "",
    sha256: str = "",
    via: InboundMemeVia,
) -> InboundMemeMatch:
    return InboundMemeMatch(
        record_id=int(row["id"]),
        asset_id=str(asset_id or ""),
        sha256=str(sha256 or ""),
        title=" ".join(str(row["title"] or "").split()),
        meaning=_display_meaning(row),
        aliases=tuple(parse_aliases(row["aliases"])),
        matched_via=via,
    )


def _raw_message_text(value: TurnMessageInput) -> str:
    """Extract raw user/host text without stripping ``[Image attached at: ...]`` markers."""
    _validate_turn_message_input(value, field_name="known_context")
    if value is None or isinstance(value, bytes):
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [_raw_message_text(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    if isinstance(value, Mapping):
        kind = str(value.get("type") or "").strip().lower()
        if kind in {"text", "input_text"}:
            return str(value.get("text") or "").strip()
        if kind in {"image", "image_url", "input_image", "image_path"}:
            return ""
        if "text" in value:
            return str(value.get("text") or "").strip()
        if "content" in value and value.get("content") is not None:
            return _raw_message_text(value.get("content"))
    return ""


def host_meme_note_lines(known_context: TurnMessageInput) -> tuple[str, ...]:
    _validate_turn_message_input(known_context, field_name="known_context")
    _authored, notes = _split_known_meme_notes(_raw_message_text(known_context))
    return tuple(dict.fromkeys(line.strip() for line in notes.splitlines() if line.strip()))


def resolve_known_inbound_images(
    paths: Sequence[str],
    db_path: str | Path,
    *,
    owner_key: str = "",
    owner_keys: Sequence[str] = (),
    allow_legacy_blank_owner: bool = False,
) -> Mapping[str, HostKnownImageHit]:
    """Resolve exact stored images into an immutable ``{path: HostKnownImageHit}`` view."""
    db = Path(db_path)
    if not db.is_file():
        return MappingProxyType({})
    owners = sorted({str(value) for value in (owner_keys or (owner_key,)) if str(value)})
    if owners:
        private_clause = "r.owner_key IN (%s)" % ",".join("?" for _ in owners)
        if allow_legacy_blank_owner:
            private_clause = f"({private_clause} OR r.owner_key='')"
    else:
        private_clause = "0"
    resolved: dict[str, HostKnownImageHit] = {}
    with closing(connect_readonly(db)) as conn:
        for value in paths:
            path = Path(value)
            if not path.is_absolute() or not path.is_file():
                continue
            try:
                digest = meme_assets.file_sha256(path)
            except OSError:
                logger.debug("sanae_mem: inbound meme image unavailable", exc_info=True)
                continue
            row = conn.execute(
                "SELECT r.id, r.title, r.meaning, r.aliases, r.evidence_status, a.id AS asset_id "
                "FROM meme_assets a JOIN meme_records r ON r.id=a.record_id "
                "WHERE a.sha256=? AND ((r.visibility_scope='public' AND r.tier='eye_familiar' "
                "AND r.evidence_status='confirmed') "
                f"OR (r.visibility_scope='private' AND {private_clause}))",
                (digest, *owners),
            ).fetchone()
            if row is not None:
                title = " ".join(_sanitize_host_memory_context(str(row["title"] or "")).split()) or "未命名"
                meaning = (
                    " ".join(_sanitize_host_memory_context(_display_meaning(row)).split())
                    or "只收藏了这张素材，未记文字解释"
                )
                note = _format_known_meme_note(int(row["id"]), title, meaning)
                verified = InboundMemeMatch(
                    record_id=int(row["id"]),
                    asset_id=str(int(row["asset_id"])),
                    sha256=digest,
                    title=title,
                    meaning=meaning,
                    aliases=tuple(parse_aliases(row["aliases"])),
                    matched_via="host_known_image",
                )
                resolved[value] = HostKnownImageHit(note=note, meme=verified)
    return MappingProxyType(resolved)


def message_text(value: TurnMessageInput) -> str:
    _validate_turn_message_input(value, field_name="user_message")
    if value is None:
        return ""
    if isinstance(value, str):
        text = meme_assets.IMAGE_HINT_RE.sub(" ", value).strip()
        if text.startswith("data:"):
            return ""
        try:
            candidate = Path(text).expanduser()
            if candidate.suffix.lower() in meme_assets.IMAGE_EXTS and candidate.is_file():
                return ""
        except (OSError, ValueError):
            pass
        return text
    if isinstance(value, (list, tuple)):
        parts: List[str] = []
        for item in value:
            parts.append(message_text(item))
        return " ".join(part for part in parts if part).strip()
    if isinstance(value, Mapping):
        kind = str(value.get("type") or "")
        if kind in {"text", "input_text"}:
            return str(value.get("text") or "").strip()
        if kind in {"image", "image_url", "input_image", "image_path"}:
            return ""
        if "text" in value:
            return str(value.get("text") or "").strip()
        if "content" in value and value.get("content") is not None:
            return message_text(value.get("content"))
    return ""


def known_meme_terms(
    conn: Optional[sqlite3.Connection], parts: Sequence[str], *, shadow: bool,
) -> List[str]:
    """Return only verbatim public-safe word faces, never explanations or ids."""
    if shadow or conn is None:
        return []
    rows = conn.execute(
        "SELECT title, aliases, tier, visibility_scope FROM meme_records "
        "WHERE tier='eye_familiar' AND visibility_scope='public' "
        "AND evidence_status='confirmed' ORDER BY id"
    ).fetchall()
    terms: List[str] = []
    for _row, term in public_text_hits(parts, rows):
        if term not in terms:
            terms.append(term)
    return terms


def public_meme_senses(
    conn: Optional[sqlite3.Connection], parts: Sequence[str], *, shadow: bool,
) -> List[Dict[str, Any]]:
    if shadow or conn is None:
        return []
    rows = conn.execute(
        "SELECT r.id, r.title, r.meaning, r.aliases, r.tier, r.visibility_scope, "
        "r.source_ref, sm.extra_metadata FROM meme_records r "
        "LEFT JOIN source_materials sm ON sm.id=r.source_material_id "
        "WHERE r.tier='eye_familiar' AND r.visibility_scope='public' "
        "AND r.evidence_status='confirmed' ORDER BY r.id"
    ).fetchall()
    return [{"id": row["id"], "term": term, "meaning": row["meaning"].strip(),
             "source": _verified_source_url(row)}
            for row, term in public_text_hits(parts, rows) if str(row["meaning"] or "").strip()]


def _owner_read_clause(
    owner_key: str, owner_keys: Sequence[str] = (), *, allow_legacy_blank_owner: bool = False,
) -> Tuple[str, Tuple[str, ...]]:
    owners = sorted({str(value) for value in (owner_keys or (owner_key,)) if str(value)})
    if not owners:
        return "owner_key=''", ()
    clause = "owner_key IN (%s)" % ",".join("?" for _ in owners)
    if allow_legacy_blank_owner:
        clause = f"({clause} OR owner_key='')"
    return clause, tuple(owners)


def context_for_public_material(
    conn: Optional[sqlite3.Connection], parts: Sequence[str], *, shadow: bool, public: bool, public_only: bool = False,
    owner_key: str = "", allow_legacy_blank_owner: bool = False,
    owner_keys: Sequence[str] = (),
) -> str:
    if shadow or conn is None or (public and not public_only):
        return ""
    if public_only:
        grouped: dict[int, str] = {}
        for sense in public_meme_senses(conn, parts, shadow=shadow):
            source = sense["source"]
            suffix = f"（出处：{source}）" if source else ""
            grouped.setdefault(sense["id"], f"- {sense['term']}：{sense['meaning']}{suffix}")
        return "\n".join(grouped.values())
    if owner_key:
        private_owner_clause, params = _owner_read_clause(
            owner_key, owner_keys, allow_legacy_blank_owner=allow_legacy_blank_owner)
        private_owner_clause = private_owner_clause.replace("owner_key", "r.owner_key")
        rows = conn.execute(
            "SELECT r.id, r.title, r.meaning, r.aliases, r.tier, r.visibility_scope, "
            "r.source_ref, r.evidence_status, sm.extra_metadata FROM meme_records r "
            "LEFT JOIN source_materials sm ON sm.id=r.source_material_id "
            "WHERE (r.visibility_scope='public' AND r.tier='eye_familiar' "
            "AND r.evidence_status='confirmed') OR "
            "(r.visibility_scope='private' AND r.tier='common' AND "
            f"{private_owner_clause}) ORDER BY r.id", params
        ).fetchall()
    else:
        return ""
    seen: set[int] = set()
    lines: List[str] = []
    for row, term in public_text_hits(parts, rows):
        record_id = int(row["id"])
        if record_id in seen:
            continue
        seen.add(record_id)
        meaning = _display_meaning(row)
        if meaning:
            source_url = _verified_source_url(row)
            source_suffix = f"（出处：{source_url}）" if source_url else ""
            lines.append(f"- {term}：{meaning}{source_suffix}")
    return "\n".join(lines)


def _verified_source_url(row: sqlite3.Row) -> str:
    """Return only the verified page URL, never the fetched page text or quote."""
    metadata = row["extra_metadata"] if "extra_metadata" in row.keys() else ""
    try:
        meta = json.loads(str(metadata or "{}"))
    except (TypeError, ValueError):
        meta = {}
    candidate = str(meta.get("verification_url") or "").strip() if isinstance(meta, dict) else ""
    if not candidate:
        candidate = str(row["source_ref"] or "").strip() if "source_ref" in row.keys() else ""
    parsed = urlparse(candidate)
    if "visibility_scope" in row.keys() and row["visibility_scope"] != "public":
        return ""
    return candidate if parsed.scheme in {"http", "https"} and parsed.netloc else ""


def available_sticker_titles(
    conn: Optional[sqlite3.Connection],
    *,
    shadow: bool,
    public: bool,
    owner_key: str = "",
    allow_legacy_blank_owner: bool = False,
    owner_keys: Sequence[str] = (),
    exclude_record_ids: Collection[int] | None = None,
    exclude_asset_ids: Collection[int | str] | None = None,
) -> tuple[str, ...]:
    """Return full normalized short titles (including post-colon usage) for available stickers."""
    excluded_records = normalize_exclude_record_ids(exclude_record_ids)
    excluded_assets = normalize_exclude_asset_ids(exclude_asset_ids)
    if shadow or conn is None or public or not owner_key:
        return ()
    private_owner_clause, params = _owner_read_clause(
        owner_key, owner_keys, allow_legacy_blank_owner=allow_legacy_blank_owner)
    private_owner_clause = private_owner_clause.replace("owner_key", "r.owner_key")
    rows = conn.execute(
        "SELECT r.id, r.title, a.id AS asset_id FROM meme_records r "
        "JOIN meme_assets a ON a.record_id = r.id WHERE "
        "(r.visibility_scope='public' AND r.tier='eye_familiar' "
        "AND r.evidence_status='confirmed') OR "
        "(r.visibility_scope='private' AND r.tier='common' AND "
        f"{private_owner_clause}) ORDER BY r.id, a.id", params
    ).fetchall()
    titles: List[str] = []
    seen_titles: set[str] = set()
    for row in rows:
        record_id = int(row["id"])
        asset_id = str(int(row["asset_id"]))
        if record_id in excluded_records or asset_id in excluded_assets:
            continue
        name = " ".join(str(row["title"] or "").split())
        if not name or name in seen_titles:
            continue
        seen_titles.add(name)
        titles.append(name)
    return tuple(titles)


def available_sticker_summary(
    conn: Optional[sqlite3.Connection], *, shadow: bool, public: bool, owner_key: str = "",
    allow_legacy_blank_owner: bool = False, owner_keys: Sequence[str] = (),
    exclude_record_ids: Collection[int] | None = None,
    exclude_asset_ids: Collection[int | str] | None = None,
) -> str:
    titles = available_sticker_titles(
        conn,
        shadow=shadow,
        public=public,
        owner_key=owner_key,
        allow_legacy_blank_owner=allow_legacy_blank_owner,
        owner_keys=owner_keys,
        exclude_record_ids=exclude_record_ids,
        exclude_asset_ids=exclude_asset_ids,
    )
    if not titles:
        return ""
    return (
        "当前库里双方共享、平时闲聊应景或斗图回敬时可搜取发送的有图表情："
        + "、".join(titles)
        + "（直接甩图或配半句短话回敬即可，不必解释图意，也不必每轮都发）。"
    )


def _load_permitted_meme_rows(
    conn: sqlite3.Connection,
    *,
    public: bool,
    owner_key: str,
    allow_legacy_blank_owner: bool,
    owner_keys: Sequence[str],
) -> tuple[List[sqlite3.Row], List[sqlite3.Row]]:
    public_rows = conn.execute(
        "SELECT * FROM meme_records WHERE tier='eye_familiar' "
        "AND visibility_scope='public' AND evidence_status='confirmed' ORDER BY id DESC"
    ).fetchall()
    private_rows: List[Any] = []
    if not public and owner_key:
        owner_clause, private_params = _owner_read_clause(
            owner_key, owner_keys, allow_legacy_blank_owner=allow_legacy_blank_owner)
        private_rows = conn.execute(
            "SELECT * FROM meme_records WHERE tier='common' AND visibility_scope='private' "
            f"AND {owner_clause} ORDER BY id DESC", private_params,
        ).fetchall()
    return public_rows, private_rows


def _trusted_host_note_matches(
    known_context: TurnMessageInput,
    *,
    trusted_known_notes: TrustedKnownNotesMap,
    permitted_by_id: Mapping[int, sqlite3.Row],
) -> tuple[list[InboundMemeMatch], set[int]]:
    verified: list[InboundMemeMatch] = []
    suppressed_display_ids: set[int] = set()
    seen_image_keys: set[tuple[int, str]] = set()
    for line in host_meme_note_lines(known_context):
        for matched in trusted_known_notes.get(line, ()):
            if not matched.is_verified_image or matched.record_id not in permitted_by_id:
                continue
            suppressed_display_ids.add(matched.record_id)
            image_key = (matched.record_id, matched.asset_id)
            if image_key not in seen_image_keys:
                seen_image_keys.add(image_key)
                verified.append(matched)
    return verified, suppressed_display_ids


def _structured_image_ref_bytes(ref: object, depth: int = 0) -> list[bytes]:
    if depth > 4 or ref is None:
        return []
    if isinstance(ref, bytes):
        return [ref] if ref else []
    if isinstance(ref, Mapping):
        out: list[bytes] = []
        for key in ("url", "path", "image_path", "image_url"):
            if key in ref:
                out.extend(_structured_image_ref_bytes(ref.get(key), depth + 1))
        return out
    if isinstance(ref, str):
        text = ref.strip()
        if not text or text.startswith(("http://", "https://")):
            return []
        if text.startswith("data:image/") or text.startswith("data:application/octet-stream"):
            try:
                decoded = meme_assets.decode_data_url(text)
                return [decoded] if decoded else []
            except ValueError:
                return []
        candidate = text.strip().strip("'\"")
        if candidate.lower().startswith("file://"):
            candidate = candidate[7:]
        path = Path(os.path.expanduser(candidate))
        if path.suffix.lower() not in meme_assets.IMAGE_EXTS:
            return []
        try:
            return [path.read_bytes()] if path.is_file() else []
        except OSError:
            return []
    return []


def _structured_inbound_image_bytes(value: TurnMessageInput, depth: int = 0) -> list[bytes]:
    """Extract bytes ONLY from explicit binary/multimodal image blocks (never plain text paths)."""
    if depth > 6 or value is None or isinstance(value, str):
        return []
    if isinstance(value, bytes):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        images: list[bytes] = []
        for item in value:
            images.extend(_structured_inbound_image_bytes(item, depth + 1))
        return images
    if isinstance(value, Mapping):
        kind = str(value.get("type") or "").strip().lower()
        if kind in {"text", "input_text"}:
            return []
        if kind in {"image", "image_url", "input_image", "image_path"}:
            for key in ("image_url", "url", "path", "image_path"):
                if key in value:
                    found = _structured_image_ref_bytes(value.get(key))
                    if found:
                        return found
            source = value.get("source")
            if isinstance(source, Mapping) and str(source.get("type") or "").strip().lower() == "base64":
                try:
                    raw = base64.b64decode(str(source.get("data") or ""), validate=True)
                    return [raw] if raw else []
                except (ValueError, binascii.Error):
                    return []
            data = value.get("data")
            if isinstance(data, str) and data:
                try:
                    raw = base64.b64decode(data, validate=True)
                    return [raw] if raw else []
                except (ValueError, binascii.Error):
                    return []
            return []
        content = value.get("content")
        if isinstance(content, (list, tuple, Mapping)):
            return _structured_inbound_image_bytes(content, depth + 1)
    return []


def _identify_inbound_memes_from_rows(
    conn: sqlite3.Connection,
    user_message: TurnMessageInput,
    *,
    known_context: TurnMessageInput,
    trusted_known_notes: TrustedKnownNotesMap,
    public_rows: Sequence[sqlite3.Row],
    private_rows: Sequence[sqlite3.Row],
) -> tuple[tuple[InboundMemeMatch, ...], set[int]]:
    permitted_by_id: dict[int, sqlite3.Row] = {int(row["id"]): row for row in [*public_rows, *private_rows]}
    host_verified, suppressed_display_ids = _trusted_host_note_matches(
        known_context,
        trusted_known_notes=trusted_known_notes,
        permitted_by_id=permitted_by_id,
    )
    results: list[InboundMemeMatch] = []
    seen_image_keys: set[tuple[int, str]] = set()
    seen_record_ids: set[int] = set()

    for data in _structured_inbound_image_bytes(user_message):
        hit = asset_record_for_image(conn, data)
        if hit is None:
            continue
        record_id = int(hit.row["id"])
        image_key = (record_id, str(hit.asset_id))
        if record_id not in permitted_by_id or image_key in seen_image_keys:
            continue
        seen_image_keys.add(image_key)
        seen_record_ids.add(record_id)
        results.append(_verified_meme_from_row(
            hit.row, asset_id=str(hit.asset_id), sha256=hit.sha256, via="image",
        ))

    for item in host_verified:
        image_key = (item.record_id, item.asset_id)
        if image_key not in seen_image_keys:
            seen_image_keys.add(image_key)
            seen_record_ids.add(item.record_id)
            results.append(item)

    text = message_text(user_message)
    if text:
        for row, _term in public_text_hits([text], public_rows):
            record_id = int(row["id"])
            if record_id not in seen_record_ids:
                seen_record_ids.add(record_id)
                results.append(_verified_meme_from_row(row, via="alias"))
        for row in alias_records(text, private_rows):
            record_id = int(row["id"])
            if record_id not in seen_record_ids:
                seen_record_ids.add(record_id)
                results.append(_verified_meme_from_row(row, via="alias"))

    return tuple(results), suppressed_display_ids


def _collect_display_material(
    conn: sqlite3.Connection,
    matches: tuple[InboundMemeMatch, ...],
    *,
    suppressed_display_ids: Collection[int],
    public: bool,
    owner_key: str,
    allow_legacy_blank_owner: bool,
    owner_keys: Sequence[str],
) -> CollectedTurnMemes:
    private_view = not public and bool(owner_key)
    sticker_titles: tuple[str, ...] = ()
    reminder_pairs: list[tuple[str, str]] = []
    if private_view:
        sticker_titles = available_sticker_titles(
            conn,
            shadow=False,
            public=False,
            owner_key=owner_key,
            allow_legacy_blank_owner=allow_legacy_blank_owner,
            owner_keys=owner_keys,
            exclude_record_ids=inbound_image_record_ids(matches),
            exclude_asset_ids=inbound_image_asset_ids(matches),
        )
        reminder_clause, reminder_params = _owner_read_clause(
            owner_key, owner_keys, allow_legacy_blank_owner=allow_legacy_blank_owner,
        )
        reminder_rows = conn.execute(
            "SELECT title, meaning, evidence_status FROM meme_records WHERE tier='common' "
            "AND visibility_scope='private' AND " + reminder_clause +
            " ORDER BY updated_at DESC, id DESC LIMIT 3",
            reminder_params,
        ).fetchall()
        for row in reminder_rows:
            title = " ".join(str(row["title"] or "").split())
            meaning = " ".join(_display_meaning(row).split())
            if title and meaning:
                reminder_pairs.append((title, meaning))
    return CollectedTurnMemes(
        matches=matches,
        suppressed_display_ids=tuple(sorted(suppressed_display_ids)),
        reminder_items=tuple(reminder_pairs),
        available_sticker_titles=sticker_titles,
        private_view=private_view,
    )


def collect_turn_memes(
    conn: Optional[sqlite3.Connection],
    user_message: TurnMessageInput,
    *,
    known_context: TurnMessageInput = None,
    trusted_known_notes: TrustedKnownNotesMap = MappingProxyType({}),
    shadow: bool,
    public: bool,
    owner_key: str = "",
    allow_legacy_blank_owner: bool = False,
    owner_keys: Sequence[str] = (),
) -> CollectedTurnMemes:
    """Read permitted matches and display data without composing prompt text."""
    _validate_turn_message_input(user_message, field_name="user_message")
    _validate_turn_message_input(known_context, field_name="known_context")
    if shadow or conn is None:
        return CollectedTurnMemes(matches=())
    public_rows, private_rows = _load_permitted_meme_rows(
        conn,
        public=public,
        owner_key=owner_key,
        allow_legacy_blank_owner=allow_legacy_blank_owner,
        owner_keys=owner_keys,
    )
    identified, suppressed_display_ids = _identify_inbound_memes_from_rows(
        conn,
        user_message,
        known_context=known_context,
        trusted_known_notes=trusted_known_notes,
        public_rows=public_rows,
        private_rows=private_rows,
    )
    return _collect_display_material(
        conn,
        identified,
        suppressed_display_ids=suppressed_display_ids,
        public=public,
        owner_key=owner_key,
        allow_legacy_blank_owner=allow_legacy_blank_owner,
        owner_keys=owner_keys,
    )


_RECENCY_DAYS = 180.0


def parse_aliases(value: Any) -> List[str]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value or "[]")
        except (ValueError, TypeError):
            return []
        return [str(item).strip() for item in parsed if str(item).strip()] if isinstance(parsed, list) else []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _norm(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").casefold(), flags=re.UNICODE)


def record_text(title: str, aliases: List[str], meaning: str) -> str:
    return "\n".join(part for part in (title, "、".join(aliases), meaning) if part).strip()


def fts_ids(conn: Any, query: str) -> set[int]:
    if conn is None or not query:
        return set()
    try:
        safe = query.replace('"', '""')
        return {
            int(row[0])
            for row in conn.execute(
                "SELECT rowid FROM meme_fts WHERE meme_fts MATCH ?",
                (f'"{safe}"',),
            ).fetchall()
        }
    except sqlite3.Error as exc:
        logger.warning("sanae_mem: meme FTS lookup failed (%s: %s)", type(exc).__name__, exc)
        return set()


def rank_records(
    query: str,
    top_k: int,
    *,
    embed_text: Callable[..., Any],
    tokens: Callable[[str], Any],
    cosine: Callable[[Any, Any], float],
    unpack_vector: Callable[[Any], Any],
    rows: Sequence[sqlite3.Row],
    matched_fts_ids: set[int],
) -> List[dict[str, Any]]:
    query = str(query or "").strip()
    limit = max(1, min(10, int(top_k)))
    if not query:
        return [
            {"row": row, "score": 0.0, "match": "recent"}
            for row in sorted(rows, key=lambda item: int(item["id"]), reverse=True)[:limit]
        ]

    query_tokens = set(tokens(query))
    query_norm = _norm(query)
    query_vector, embedding_real = embed_text(query, query=True)
    now = datetime.now().astimezone()
    scored: List[Tuple[float, Any, str, float, float, bool]] = []
    for row in rows:
        aliases = parse_aliases(row["aliases"])
        text = record_text(str(row["title"] or ""), aliases, str(row["meaning"] or ""))
        row_tokens = set(tokens(text))
        lexical = (
            len(query_tokens & row_tokens) / max(1, len(query_tokens))
            if query_tokens else 0.0
        )
        semantic = cosine(query_vector, unpack_vector(row["vec"]))
        alias_hit = any(
            alias_norm and (
                alias_norm == query_norm
                or (len(alias_norm) >= 2 and alias_norm in query_norm)
            )
            for alias_norm in (_norm(alias) for alias in aliases)
        )
        fts_hit = int(row["id"]) in matched_fts_ids
        try:
            created = datetime.fromisoformat(str(row["created_at"]))
            age_days = max(0.0, (now - created).total_seconds() / 86400)
        except (ValueError, TypeError):
            age_days = _RECENCY_DAYS
        recency = math.exp(-age_days / _RECENCY_DAYS)
        if not (
            alias_hit
            or lexical > 0
            or fts_hit
            or (embedding_real and semantic >= 0.25)
        ):
            continue
        score = (
            0.55 * lexical
            + 0.30 * max(0.0, semantic)
            + 0.10 * recency
            + (0.50 if alias_hit else 0.0)
            + (0.05 if fts_hit else 0.0)
        )
        if alias_hit:
            match = "alias"
        elif lexical > 0 and semantic < 0.35:
            match = "text"
        else:
            match = "semantic"
        scored.append((score, row, match, max(0.0, float(semantic)), lexical, fts_hit))
    scored.sort(key=lambda item: (item[0], int(item[1]["id"])), reverse=True)
    return [
        {
            "row": row,
            "score": score,
            "match": match,
            "semantic": semantic,
            "lexical": lexical,
            "fts_hit": fts_hit,
            "embedding_real": bool(embedding_real),
        }
        for score, row, match, semantic, lexical, fts_hit in scored[:limit]
    ]


def alias_records(text: str, rows: Sequence[sqlite3.Row]) -> List[sqlite3.Row]:
    query_norm = _norm(text)
    if not query_norm:
        return []
    matched: List[sqlite3.Row] = []
    for row in rows:
        for alias in [str(row["title"] or ""), *parse_aliases(row["aliases"])]:
            alias_norm = _norm(alias)
            if alias_norm and (
                alias_norm == query_norm
                or (len(alias_norm) >= 2 and alias_norm in query_norm)
            ):
                matched.append(row)
                break
    return matched


@dataclass(frozen=True)
class AssetRecordMatch:
    """Matched stored meme record and exact asset identity for an image hash."""

    row: sqlite3.Row
    asset_id: int
    sha256: str


def asset_record_for_image(
    conn: Optional[sqlite3.Connection], data: bytes
) -> Optional[AssetRecordMatch]:
    """Return an ``AssetRecordMatch`` when *data* matches a stored asset."""
    if conn is None:
        return None
    sha256 = hashlib.sha256(data).hexdigest()
    asset = conn.execute(
        "SELECT id, record_id FROM meme_assets WHERE sha256=?", (sha256,)
    ).fetchone()
    if asset is None:
        return None
    row = conn.execute(
        "SELECT * FROM meme_records WHERE id=?", (int(asset["record_id"]),)
    ).fetchone()
    if row is None:
        return None
    return AssetRecordMatch(row=row, asset_id=int(asset["id"]), sha256=sha256)


def public_terms(title: str, aliases: Sequence[str]) -> List[str]:
    title = str(title or "")
    if "/" in title:
        return []
    terms = [re.split(r"[:：]", title, maxsplit=1)[0], *aliases]
    result: List[str] = []
    for term in terms:
        term = str(term or "").strip()
        if len(term) < 2 or any(char in term for char in "\n\r\x00"):
            continue
        if term not in result:
            result.append(term)
    return result


def public_text_hits(parts: Sequence[str], rows: Sequence[sqlite3.Row]) -> List[Tuple[sqlite3.Row, str]]:
    segments = [str(part) for part in parts if isinstance(part, str) and part]
    if not segments:
        return []
    hits: List[Tuple[sqlite3.Row, str]] = []
    for row in rows:
        for term in public_terms(row["title"], parse_aliases(row["aliases"])):
            norm_term = _norm(term)
            if norm_term and any(norm_term in _norm(segment) for segment in segments):
                hits.append((row, term))
    return hits
