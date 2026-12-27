"""Resolve visible meme and sticker context from authorized records."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import math
import os
import re
import sqlite3
from collections.abc import Collection, Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from urllib.parse import urlparse

from ..governance.prompt_presenter import render_meme_context_blocks
from ..infra.event_fields import InboundMemeMatch, _split_known_meme_notes
from ..infra.textutil import _cosine, _embed_text, _tokens, _unpack_vector
from ..storage.database import connect_readonly
from .meme_media import IMAGE_EXTS, decode_data_url, file_sha256

if TYPE_CHECKING:
    from ..governance.turn_authority import TurnAuthority


logger = logging.getLogger(__name__)


InboundMemeVia = Literal["image", "host_known_image", "alias"]
MessagePart = Union[Mapping[str, Any], str, bytes]
TurnMessageInput = Optional[Union[str, bytes, Sequence[MessagePart], Mapping[str, Any]]]
TrustedKnownNotesMap = Mapping[str, tuple[InboundMemeMatch, ...]]

_IMAGE_HINT_RE = re.compile(r"\[Image attached at:\s*([^\]]+)\]")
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


def _validate_turn_message_input(
    value: object, *, field_name: str, depth: int = 0
) -> None:
    if depth > 6 or value is None or isinstance(value, (str, bytes)):
        return
    if isinstance(value, Mapping):
        if "content" in value and value["content"] is not None:
            _validate_turn_message_input(
                value["content"],
                field_name=f"{field_name}.content",
                depth=depth + 1,
            )
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            if not isinstance(item, (Mapping, str, bytes)):
                raise TypeError(
                    f"{field_name}[{idx}] must be Mapping, str, or bytes; got {type(item).__name__}"
                )
            _validate_turn_message_input(
                item,
                field_name=f"{field_name}[{idx}]",
                depth=depth + 1,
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
    def prompt_blocks(self) -> tuple[str, str]:
        return render_meme_context_blocks(
            self.matches,
            suppressed_record_ids=self.suppressed_display_ids,
            reminder_items=self.reminder_items,
            available_sticker_titles=self.available_sticker_titles,
            has_owner=self.private_view,
        )


@dataclass(frozen=True)
class HostKnownImageHit:
    """Immutable verified inbound image hit paired with its host-prepared note."""

    note: str
    meme: InboundMemeMatch


def inbound_image_record_ids(items: Sequence[InboundMemeMatch]) -> frozenset[int]:
    """Return record IDs verified from actual inbound images or trusted host image notes."""
    return frozenset(
        item.record_id
        for item in items
        if item.is_verified_image and item.record_id > 0
    )


def inbound_image_asset_ids(items: Sequence[InboundMemeMatch]) -> frozenset[str]:
    """Return asset IDs verified from actual inbound images or trusted host image notes."""
    return frozenset(
        asset_id
        for item in items
        if item.is_verified_image and (asset_id := item.asset_id.strip())
    )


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


def host_meme_note_lines(known_context: TurnMessageInput) -> tuple[str, ...]:
    _validate_turn_message_input(known_context, field_name="known_context")
    _authored, notes = _split_known_meme_notes(
        _turn_text(known_context, host_note=True)
    )
    return tuple(
        dict.fromkeys(line.strip() for line in notes.splitlines() if line.strip())
    )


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
    clause, owners = meme_read_filter(
        owner_key,
        owner_keys,
        allow_legacy_blank_owner=allow_legacy_blank_owner,
        host_image=True,
    )
    digests = {}
    for value in paths:
        path = Path(value)
        if path.is_absolute() and path.is_file():
            try:
                digests[value] = file_sha256(path)
            except OSError:
                logger.debug("sanae_mem: inbound meme image unavailable", exc_info=True)
    if not digests:
        return MappingProxyType({})
    with closing(connect_readonly(db)) as conn:
        allowed = {
            row["sha256"]: row
            for row in conn.execute(
                f"""SELECT r.id,r.title,r.meaning,r.aliases,r.evidence_status,a.id AS asset_id,a.sha256
                     FROM meme_assets a JOIN meme_records r ON r.id=a.record_id
                    WHERE a.sha256 IN (SELECT value FROM json_each(?)) AND ({clause})""",
                (json.dumps(list(digests.values())), *owners),
            )
        }
    resolved = {}
    for value, digest in digests.items():
        if (row := allowed.get(digest)) is None:
            continue
        matched = _verified_meme_from_row(
            row, asset_id=str(row["asset_id"]), sha256=digest, via="host_known_image"
        )
        title = (
            " ".join(_sanitize_host_memory_context(matched.title).split()) or "未命名"
        )
        meaning = (
            " ".join(_sanitize_host_memory_context(matched.meaning).split())
            or "只收藏了这张素材，未记文字解释"
        )
        resolved[value] = HostKnownImageHit(
            note=_sanitize_host_memory_context(
                f"[已知梗图] 我收过的记录#{matched.record_id}「{title}」：{meaning}"
            ),
            meme=replace(matched, title=title, meaning=meaning),
        )
    return MappingProxyType(resolved)


_TEXT_BLOCK = {"text", "input_text"}
_IMAGE_BLOCK = {"image", "image_url", "input_image", "image_path"}


def _turn_text(value: TurnMessageInput, *, host_note: bool = False) -> str:
    if isinstance(value, str):
        if host_note:
            return value.strip()
        text = _IMAGE_HINT_RE.sub(" ", value).strip()
        if text.startswith("data:"):
            return ""
        try:
            candidate = Path(text).expanduser()
            if candidate.suffix.lower() in IMAGE_EXTS and candidate.is_file():
                return ""
        except (OSError, ValueError):
            pass
        return text
    if isinstance(value, (list, tuple)):
        separator = "\n" if host_note else " "
        return separator.join(
            filter(None, (_turn_text(item, host_note=host_note) for item in value))
        )
    if isinstance(value, Mapping):
        kind = str(value.get("type") or "")
        if host_note:
            kind = kind.strip().lower()
        if kind in _IMAGE_BLOCK:
            return ""
        if kind in _TEXT_BLOCK or "text" in value:
            return str(value.get("text") or "").strip()
        return _turn_text(value.get("content"), host_note=host_note)
    return ""


def public_meme_senses(
    conn: Optional[sqlite3.Connection],
    parts: Sequence[str],
    *,
    shadow: bool,
) -> List[Dict[str, Any]]:
    if shadow or conn is None:
        return []
    rows = _material_rows(conn, _PUBLIC_RECORD, ())
    return [
        {
            "id": row["id"],
            "term": term,
            "meaning": row["meaning"].strip(),
            "source": _verified_source_url(row),
        }
        for row, term in public_text_hits(parts, rows)
        if str(row["meaning"] or "").strip()
    ]


_PUBLIC_RECORD = "r.visibility_scope='public' AND r.tier='eye_familiar' AND r.evidence_status='confirmed'"


def confirm_public_sense(
    proposed: Mapping[str, Any],
    current: Iterable[Mapping[str, Any]],
) -> bool:
    """A suggestion from an earlier read must still be public and unchanged."""
    return any(sense == proposed for sense in current)


def meme_read_filter(
    owner_key: str,
    owner_keys: Sequence[str] = (),
    *,
    allow_legacy_blank_owner: bool = False,
    host_image: bool = False,
) -> tuple[str, tuple[str, ...]]:
    owners = tuple(
        sorted({str(value) for value in (owner_keys or (owner_key,)) if str(value)})
    )
    if not owners:
        return _PUBLIC_RECORD, ()
    scope = f"r.owner_key IN ({','.join('?' for _ in owners)})"
    if allow_legacy_blank_owner:
        scope = f"({scope} OR r.owner_key='')"
    # Host notes historically accept any private tier for an exact image match.
    tier = "" if host_image else "AND r.tier='common'"
    return (
        f"({_PUBLIC_RECORD}) OR (r.visibility_scope='private' {tier} AND {scope})",
        owners,
    )


def _authorized_meme_filter(access: TurnAuthority) -> tuple[str, tuple[str, ...]]:
    cron_owner = access.search_owner
    owner = cron_owner or (
        access.write_owner if access.scope.chat.visibility == "private" else ""
    )
    return meme_read_filter(
        owner,
        access.read_owners if owner else (),
        allow_legacy_blank_owner=access.scope.is_maintainer or bool(cron_owner),
    )


def _material_rows(
    conn: sqlite3.Connection, clause: str, params: tuple[str, ...]
) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT r.id, r.title, r.meaning, r.aliases, r.tier, r.visibility_scope, "
        "r.source_ref, r.evidence_status, sm.extra_metadata FROM meme_records r "
        "LEFT JOIN source_materials sm ON sm.id=r.source_material_id "
        f"WHERE {clause} ORDER BY r.id",
        params,
    ).fetchall()


def _verified_source_url(row: sqlite3.Row) -> str:
    """Return only the verified page URL, never the fetched page text or quote."""
    if row["visibility_scope"] != "public":
        return ""
    try:
        meta = json.loads(str(row["extra_metadata"] or "{}"))
    except (TypeError, ValueError):
        meta = {}
    verified = meta.get("verification_url") if isinstance(meta, dict) else ""
    candidate = str(verified or "").strip() or str(row["source_ref"] or "").strip()
    parsed = urlparse(candidate)
    return candidate if parsed.scheme in {"http", "https"} and parsed.netloc else ""


_STICKER_ASSETS = (
    "(SELECT GROUP_CONCAT(a.id) FROM meme_assets a WHERE a.record_id=r.id) AS asset_ids"
)


def _sticker_titles(
    rows: Iterable[sqlite3.Row],
    excluded_records: Collection[int] = (),
    excluded_assets: Collection[str] = (),
) -> tuple[str, ...]:
    titles = {}
    for row in rows:
        if int(row["id"]) in excluded_records or not row["asset_ids"]:
            continue
        if any(
            asset_id not in excluded_assets for asset_id in row["asset_ids"].split(",")
        ):
            name = " ".join(str(row["title"] or "").split())
            if name:
                titles[name] = None
    return tuple(titles)


def _structured_image_ref_bytes(ref: object, depth: int = 0) -> list[bytes]:
    if depth > 4 or not ref:
        return []
    if isinstance(ref, bytes):
        return [ref]
    if isinstance(ref, Mapping):
        return [
            data
            for key in ("url", "path", "image_path", "image_url")
            if key in ref
            for data in _structured_image_ref_bytes(ref[key], depth + 1)
        ]
    if isinstance(ref, str):
        text = ref.strip()
        if not text or text.startswith(("http://", "https://")):
            return []
        if text.startswith("data:image/") or text.startswith(
            "data:application/octet-stream"
        ):
            try:
                decoded = decode_data_url(text)
                return [decoded] if decoded else []
            except ValueError:
                return []
        candidate = text.strip().strip("'\"")
        if candidate.lower().startswith("file://"):
            candidate = candidate[7:]
        path = Path(os.path.expanduser(candidate))
        if path.suffix.lower() not in IMAGE_EXTS:
            return []
        try:
            return [path.read_bytes()] if path.is_file() else []
        except OSError:
            return []
    return []


def _structured_inbound_image_bytes(
    value: TurnMessageInput, depth: int = 0
) -> list[bytes]:
    """Extract bytes ONLY from explicit binary/multimodal image blocks (never plain text paths)."""
    if depth > 6 or value is None or isinstance(value, str):
        return []
    if isinstance(value, bytes):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [
            data
            for item in value
            for data in _structured_inbound_image_bytes(item, depth + 1)
        ]
    if isinstance(value, Mapping):
        kind = str(value.get("type") or "").strip().lower()
        if kind in _TEXT_BLOCK:
            return []
        if kind in _IMAGE_BLOCK:
            for key in ("image_url", "url", "path", "image_path"):
                if key in value:
                    found = _structured_image_ref_bytes(value.get(key))
                    if found:
                        return found
            source = value.get("source")
            if (
                isinstance(source, Mapping)
                and str(source.get("type") or "").strip().lower() == "base64"
            ):
                data = str(source.get("data") or "")
            else:
                data = value.get("data")
            if not isinstance(data, str) or not data:
                return []
            try:
                raw = base64.b64decode(data, validate=True)
                return [raw] if raw else []
            except (ValueError, binascii.Error):
                return []
        content = value.get("content")
        if isinstance(content, (list, tuple, Mapping)):
            return _structured_inbound_image_bytes(content, depth + 1)
    return []


def _identify_inbound_memes(
    conn: sqlite3.Connection,
    text: str,
    digests: tuple[str, ...],
    notes: tuple[str, ...],
    *,
    trusted_known_notes: TrustedKnownNotesMap,
    rows: list[sqlite3.Row],
) -> tuple[tuple[InboundMemeMatch, ...], set[int]]:
    permitted = {row["id"]: row for row in rows}
    images: dict[tuple[int, str], InboundMemeMatch] = {}
    if digests:
        for row in conn.execute(
            """SELECT a.id,a.record_id,a.sha256 FROM json_each(?) AS wanted
                 JOIN meme_assets a ON a.sha256=wanted.value ORDER BY wanted.key""",
            (json.dumps(digests),),
        ):
            if row["record_id"] in permitted:
                key = (row["record_id"], str(row["id"]))
                images[key] = _verified_meme_from_row(
                    permitted[key[0]],
                    asset_id=key[1],
                    sha256=row["sha256"],
                    via="image",
                )

    suppressed = set()
    for note in notes:
        for match in trusted_known_notes.get(note, ()):
            if match.is_verified_image and match.record_id in permitted:
                suppressed.add(match.record_id)
                images.setdefault((match.record_id, match.asset_id), match)

    results = list(images.values())
    seen = {item.record_id for item in results}
    if text:
        public_rows = [row for row in rows if row["visibility_scope"] == "public"]
        private_rows = [row for row in rows if row["visibility_scope"] == "private"]
        hits = [
            *(row for row, _ in public_text_hits([text], public_rows)),
            *alias_records(text, private_rows),
        ]
        for row in hits:
            if row["id"] not in seen:
                results.append(_verified_meme_from_row(row, via="alias"))
                seen.add(row["id"])
    return tuple(results), suppressed


def _collect_turn_memes(
    conn: Optional[sqlite3.Connection],
    text: str,
    image_digests: tuple[str, ...],
    notes: tuple[str, ...],
    *,
    trusted_known_notes: TrustedKnownNotesMap,
    private_view: bool,
    clause: str,
    params: tuple[str, ...],
) -> CollectedTurnMemes:
    """Read permitted matches and display data without composing prompt text."""
    if conn is None:
        return CollectedTurnMemes(matches=())
    assets = f", {_STICKER_ASSETS}" if private_view else ""
    rows = conn.execute(
        f"SELECT r.id, r.title, r.meaning, r.aliases, r.tier, r.visibility_scope, r.source_ref, "
        f"r.evidence_status, r.updated_at{assets} FROM meme_records r "
        f"WHERE {clause} ORDER BY r.id DESC",
        params,
    ).fetchall()
    identified, suppressed = _identify_inbound_memes(
        conn,
        text,
        image_digests,
        notes,
        trusted_known_notes=trusted_known_notes,
        rows=rows,
    )
    sticker_titles = ()
    reminders = []
    if private_view:
        sticker_titles = _sticker_titles(
            reversed(rows),
            inbound_image_record_ids(identified),
            inbound_image_asset_ids(identified),
        )
        for row in sorted(
            (row for row in rows if row["visibility_scope"] == "private"),
            key=lambda row: (row["updated_at"], row["id"]),
            reverse=True,
        )[:3]:
            title = " ".join(str(row["title"] or "").split())
            meaning = " ".join(_display_meaning(row).split())
            if title and meaning:
                reminders.append((title, meaning))
    return CollectedTurnMemes(
        matches=identified,
        suppressed_display_ids=tuple(sorted(suppressed)),
        reminder_items=tuple(reminders),
        available_sticker_titles=sticker_titles,
        private_view=private_view,
    )


_RECENCY_DAYS = 180.0


def parse_aliases(value: Any) -> List[str]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value or "[]")
        except (ValueError, TypeError):
            return []
        return (
            [str(item).strip() for item in parsed if str(item).strip()]
            if isinstance(parsed, list)
            else []
        )
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _norm(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").casefold(), flags=re.UNICODE)


def record_text(title: str, aliases: List[str], meaning: str) -> str:
    return "\n".join(
        part for part in (title, "、".join(aliases), meaning) if part
    ).strip()


def rank_records(
    query: str,
    limit: int,
    rows: Sequence[sqlite3.Row],
    *,
    data_dir: str | Path,
) -> list[tuple[sqlite3.Row, float, str]]:
    if not query:
        return [(row, 0.0, "recent") for row in rows]

    query_tokens = set(_tokens(query))
    query_norm = _norm(query)
    query_vector, embedding_real = _embed_text(query, query=True, data_dir=data_dir)
    now = datetime.now().astimezone()
    scored = []
    for row in rows:
        aliases = parse_aliases(row["aliases"])
        text = record_text(str(row["title"] or ""), aliases, str(row["meaning"] or ""))
        row_tokens = set(_tokens(text))
        lexical = (
            len(query_tokens & row_tokens) / max(1, len(query_tokens))
            if query_tokens
            else 0.0
        )
        semantic = _cosine(query_vector, _unpack_vector(row["vec"], len(query_vector)))
        alias_hit = any(
            alias_norm
            and (
                alias_norm == query_norm
                or (len(alias_norm) >= 2 and alias_norm in query_norm)
            )
            for alias_norm in (_norm(alias) for alias in aliases)
        )
        fts_hit = bool(row["fts_hit"])
        try:
            created = datetime.fromisoformat(str(row["created_at"]))
            age_days = max(0.0, (now - created).total_seconds() / 86400)
        except (ValueError, TypeError):
            age_days = _RECENCY_DAYS
        recency = math.exp(-age_days / _RECENCY_DAYS)
        if not (
            alias_hit or lexical > 0 or fts_hit or (embedding_real and semantic >= 0.25)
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
        scored.append((row, score, match))
    scored.sort(key=lambda item: (item[1], int(item[0]["id"])), reverse=True)
    return scored[:limit]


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


def public_text_hits(
    parts: Sequence[str], rows: Sequence[sqlite3.Row]
) -> List[Tuple[sqlite3.Row, str]]:
    segments = [_norm(part) for part in parts if isinstance(part, str) and part]
    if not segments:
        return []
    hits: List[Tuple[sqlite3.Row, str]] = []
    for row in rows:
        for term in public_terms(row["title"], parse_aliases(row["aliases"])):
            norm_term = _norm(term)
            if norm_term and any(norm_term in segment for segment in segments):
                hits.append((row, term))
    return hits
