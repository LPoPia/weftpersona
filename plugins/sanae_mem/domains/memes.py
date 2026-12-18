"""Persist confirmed meme records and expose their conversation tools."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from ..infra.atomic_io import _append_fsynced_jsonl
from ..infra.textutil import _embed_text, _fingerprint, _pack_vector
from ..storage.database import owner_predicate
from .meme_context import (
    _PUBLIC_RECORD,
    _STICKER_ASSETS,
    _authorized_meme_filter,
    _collect_turn_memes,
    _display_meaning,
    _material_rows,
    _sticker_titles,
    _structured_inbound_image_bytes,
    _turn_text,
    _validate_turn_message_input,
    _verified_source_url,
)
from .meme_context import NIGHTLY_MEME_EVIDENCE as NIGHTLY_MEME_EVIDENCE
from .meme_context import NIGHTLY_MEME_SOURCE as NIGHTLY_MEME_SOURCE
from .meme_context import CollectedTurnMemes as CollectedTurnMemes
from .meme_context import HostKnownImageHit as HostKnownImageHit
from .meme_context import InboundMemeVia as InboundMemeVia
from .meme_context import MessagePart as MessagePart
from .meme_context import TrustedKnownNotesMap as TrustedKnownNotesMap
from .meme_context import TurnMessageInput as TurnMessageInput
from .meme_context import alias_records as alias_records
from .meme_context import confirm_public_sense as confirm_public_sense
from .meme_context import host_meme_note_lines as host_meme_note_lines
from .meme_context import inbound_image_asset_ids as inbound_image_asset_ids
from .meme_context import inbound_image_record_ids as inbound_image_record_ids
from .meme_context import meme_read_filter as meme_read_filter
from .meme_context import parse_aliases as parse_aliases
from .meme_context import public_meme_senses as public_meme_senses
from .meme_context import public_terms as public_terms
from .meme_context import public_text_hits as public_text_hits
from .meme_context import rank_records as rank_records
from .meme_context import record_text as record_text
from .meme_context import resolve_known_inbound_images as resolve_known_inbound_images
from .meme_media import CHAT_STICKER_COPY_VERSION as CHAT_STICKER_COPY_VERSION
from .meme_media import CHAT_STICKER_MAX_EDGE as CHAT_STICKER_MAX_EDGE
from .meme_media import FORMAT_TO_MIME as FORMAT_TO_MIME
from .meme_media import IMAGE_EXTS as IMAGE_EXTS
from .meme_media import MAX_IMAGE_BYTES as MAX_IMAGE_BYTES
from .meme_media import MemeChatCopyError as MemeChatCopyError
from .meme_media import _asset_metadata
from .meme_media import asset_path as asset_path
from .meme_media import asset_root as asset_root
from .meme_media import chat_copy as chat_copy
from .meme_media import chat_size as chat_size
from .meme_media import chat_target as chat_target
from .meme_media import copy_asset as copy_asset
from .meme_media import decode_data_url as decode_data_url
from .meme_media import file_sha256 as file_sha256
from .meme_media import read_source as read_source
from .meme_media import remove_chat_copy as remove_chat_copy
from .meme_media import remove_file as remove_file
from .meme_media import store_file as store_file
from .meme_media import validate_image as validate_image

if TYPE_CHECKING:
    from ..governance.turn_authority import TurnAuthority
    from ..runtime.provider import Runtime


logger = logging.getLogger(__name__)


def _meme_now() -> str:
    return datetime.now().astimezone().isoformat()


_FORGOTTEN_RESPONSE = {
    "stored": False,
    "reason": "forgotten",
    "message": (
        "内容曾被整条删除；默认不写回。若确实要重新收藏/恢复，"
        "调用 sanae_meme_save 并传 restore_deleted=true。"
    ),
}


class MemeStore:
    def __init__(self, runtime: Runtime) -> None:
        self._scope = runtime
        self._sqlite = runtime.sqlite

    @staticmethod
    def _meme_aliases(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw = [value]
        elif isinstance(value, (list, tuple, set)):
            raw = list(value)
        else:
            raise ValueError("aliases must be a string or a list of strings")
        aliases: List[str] = []
        for item in raw:
            text = str(item or "").strip()
            if text and text not in aliases:
                aliases.append(text)
        return aliases

    @staticmethod
    def _meme_text_fingerprint(title: str, aliases: List[str], meaning: str) -> str:
        text = record_text(title, aliases, meaning)
        return _fingerprint(text) if text else ""

    @staticmethod
    def _meme_text_identity(
        title: str, aliases: List[str], meaning: str
    ) -> tuple[str, str | tuple[str, ...], str]:
        def normalize(value: str) -> str:
            return str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()

        title, meaning = normalize(title), normalize(meaning)
        if title:
            return "title", title, meaning
        return (
            "aliases",
            tuple(sorted({text for alias in aliases if (text := normalize(alias))})),
            meaning,
        )

    @classmethod
    def identity_fingerprint(cls, title: str, aliases: List[str], meaning: str) -> str:
        identity = cls._meme_text_identity(title, aliases, meaning)
        if not (identity[1] or identity[2]):
            return ""
        encoded = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
        return "text-id:" + _fingerprint(encoded)

    def _insert_record(
        self,
        conn: sqlite3.Connection,
        record: Mapping[str, Any],
        owner: str,
        now: str,
        *,
        evidence: str = "uncertain",
    ) -> int:
        row = conn.execute(
            """INSERT INTO meme_records
               (title, meaning, aliases, source, source_ref, source_time, vec,
                created_at, updated_at, owner_key, session_id, evidence_status)
               VALUES (:title,:meaning,:aliases,:source,:source_ref,:source_time,:vec,
                       :now,:now,:owner,:session,:evidence)
               RETURNING id""",
            {
                **record,
                "now": now,
                "owner": owner,
                "session": self._scope.session_id,
                "evidence": evidence,
            },
        ).fetchone()
        assert row is not None
        return int(row["id"])

    def _record_fields(
        self, args: Mapping[str, Any], *, row: sqlite3.Row | None = None
    ) -> dict[str, Any]:
        defaults = (
            row
            if row is not None
            else {
                "title": "",
                "meaning": "",
                "aliases": "[]",
                "source": "unknown",
                "source_ref": "",
                "source_time": _meme_now(),
            }
        )
        fields = {
            field: str(args[field] or "").strip()
            if field in args
            else str(defaults[field] or "")
            for field in ("title", "meaning", "source", "source_ref", "source_time")
        }
        if row is None:
            fields["source"] = fields["source"] or "unknown"
            fields["source_time"] = fields["source_time"] or defaults["source_time"]
            if not fields["meaning"]:
                raise ValueError(
                    "meaning is required: give the full explanation, including a visual "
                    "description/use for an ordinary image"
                )
        elif "meaning" in args and not fields["meaning"]:
            raise ValueError(
                "meaning cannot be cleared; omit it to keep the current explanation"
            )
        if (
            row is not None
            and row["evidence_status"] == NIGHTLY_MEME_EVIDENCE
            and any(
                fields[field] != str(row[field] or "")
                for field in ("source", "source_ref", "source_time")
            )
        ):
            raise ValueError("夜间拟写的出处来自已确认送达的对话，请保留这些来源字段。")
        aliases = (
            self._meme_aliases(args["aliases"])
            if "aliases" in args
            else parse_aliases(defaults["aliases"])
        )
        return {**fields, "aliases": json.dumps(aliases, ensure_ascii=False)}

    def _meme_archived_deleted_fingerprints(
        self, title: str, aliases: List[str], meaning: str
    ) -> List[str]:
        wanted = self._meme_text_identity(title, aliases, meaning)
        try:
            path = self._meme_archive_root() / "memes-archived.jsonl"
            with path.open("rb") as archive:
                lines = archive.readlines()
        except OSError:
            return []

        fingerprints = set()
        for line in lines:
            try:
                payload = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                continue
            if not isinstance(payload, dict) or payload.get("kind") != "record_deleted":
                continue
            record = payload.get("record")
            if not isinstance(record, dict):
                continue
            archived_title = str(record.get("title") or "")
            archived_meaning = str(record.get("meaning") or "")
            archived_aliases = parse_aliases(record.get("aliases"))
            if (
                self._meme_text_identity(
                    archived_title, archived_aliases, archived_meaning
                )
                == wanted
            ):
                fingerprint = self._meme_text_fingerprint(
                    archived_title, archived_aliases, archived_meaning
                )
                if fingerprint:
                    fingerprints.add(fingerprint)
        return sorted(fingerprints)

    def _text_fingerprints(
        self, title: str, aliases: List[str], meaning: str
    ) -> tuple[str, str]:
        return self._meme_text_fingerprint(
            title, aliases, meaning
        ), self.identity_fingerprint(title, aliases, meaning)

    def _record_vector(
        self, title: str, aliases: List[str], meaning: str
    ) -> bytes | None:
        return _pack_vector(
            _embed_text(
                record_text(title, aliases, meaning),
                data_dir=self._scope.data_dir,
            )[0]
        )

    def _store_text_record(
        self,
        conn: sqlite3.Connection,
        record: dict[str, Any],
        *,
        owner_key: str,
        allow_legacy_blank_owner: bool,
        historical_owner_keys: Sequence[str] = (),
        evidence_status: str = "uncertain",
        restore_deleted: bool = False,
        now: str | None = None,
    ) -> tuple[int | None, bool, list[str]]:
        title, meaning, aliases = (
            record["title"],
            record["meaning"],
            parse_aliases(record["aliases"]),
        )
        fingerprints = self._text_fingerprints(title, aliases, meaning)
        forgotten = self._forgotten_fingerprints(conn, fingerprints)
        if forgotten and not restore_deleted:
            return None, False, []
        owners = [owner_key, *historical_owner_keys]
        if allow_legacy_blank_owner:
            owners.append("")
        clause, params = owner_predicate(owners)
        identity = self._meme_text_identity(title, aliases, meaning)
        rows = conn.execute(
            f"""SELECT id, title, aliases, meaning FROM meme_records
                WHERE visibility_scope='private' AND tier='common' AND {clause} ORDER BY id""",
            params,
        )
        record_id = next(
            (
                int(row["id"])
                for row in rows
                if self._meme_text_identity(
                    row["title"], parse_aliases(row["aliases"]), row["meaning"]
                )
                == identity
            ),
            None,
        )
        created = record_id is None
        if created:
            record["vec"] = self._record_vector(title, aliases, meaning)
            record_id = self._insert_record(
                conn,
                record,
                owner_key,
                now or _meme_now(),
                evidence=evidence_status,
            )
        restored = []
        if forgotten:
            restored = sorted(
                self._forgotten_fingerprints(
                    conn,
                    (
                        *fingerprints,
                        *self._meme_archived_deleted_fingerprints(
                            title, aliases, meaning
                        ),
                    ),
                )
            )
            self._restore_fingerprints(conn, restored)
        return record_id, created, restored

    def save_verified_text(
        self,
        conn: sqlite3.Connection,
        *,
        owner_key: str,
        title: str,
        meaning: str,
        source: str,
        source_ref: str,
        source_time: str,
        evidence_status: str,
        historical_owner_keys: Sequence[str] = (),
        created_at: str | None = None,
    ) -> bool:
        """Attach private text to its already verified source in the caller's transaction."""
        if not conn.in_transaction:
            raise RuntimeError("verified meme save requires the source transaction")
        owner_key, title, meaning = owner_key.strip(), title.strip(), meaning.strip()
        if not owner_key or not meaning:
            return False
        record_id, _, _ = self._store_text_record(
            conn,
            {
                "title": title,
                "meaning": meaning,
                "aliases": "[]",
                "source": source,
                "source_ref": source_ref,
                "source_time": source_time,
            },
            allow_legacy_blank_owner=True,
            owner_key=owner_key,
            evidence_status=evidence_status,
            historical_owner_keys=historical_owner_keys,
            now=created_at,
        )
        return record_id is not None

    @staticmethod
    def _forgotten_fingerprints(
        conn: sqlite3.Connection, fingerprints: Iterable[str]
    ) -> set[str]:
        keys = tuple(dict.fromkeys(fp for fp in fingerprints if fp))
        if not keys:
            return set()
        placeholders = ",".join("?" for _ in keys)
        return {
            row[0]
            for row in conn.execute(
                f"SELECT fingerprint FROM meme_forgotten WHERE fingerprint IN ({placeholders})",
                keys,
            )
        }

    @staticmethod
    def _mark_forgotten(conn: sqlite3.Connection, fingerprints: Iterable[str]) -> None:
        now = _meme_now()
        conn.executemany(
            "INSERT OR IGNORE INTO meme_forgotten(fingerprint, created_at) VALUES (?, ?)",
            ((fp, now) for fp in fingerprints if fp),
        )

    @staticmethod
    def _restore_fingerprints(
        conn: sqlite3.Connection, fingerprints: Iterable[str]
    ) -> None:
        conn.executemany(
            "DELETE FROM meme_forgotten WHERE fingerprint=?",
            ((fp,) for fp in sorted({item for item in fingerprints if item})),
        )

    def _meme_archive_root(self) -> Path:
        return self._scope.home / "memory-archive"

    def _meme_append_archive(self, payload: Dict[str, Any]) -> None:
        path = self._meme_archive_root() / "memes-archived.jsonl"
        _append_fsynced_jsonl(path, (json.dumps(payload, ensure_ascii=False),))

    def _archive_assets(
        self,
        record_id: int,
        assets: Sequence[sqlite3.Row],
        *,
        record: sqlite3.Row | None = None,
    ) -> list[str]:
        archived = []
        for asset in assets:
            copy = copy_asset(
                self._scope.data_dir, self._meme_archive_root(), record_id, asset
            )
            if record is None:
                self._meme_append_archive(
                    {
                        "archived_at": _meme_now(),
                        "kind": "asset_deleted",
                        "record_id": record_id,
                        "asset": copy,
                    }
                )
            archived.append(copy)
        if record is not None:
            self._meme_append_archive(
                {
                    "archived_at": _meme_now(),
                    "kind": "record_deleted",
                    "record": {"id": record_id, **self._metadata(record)},
                    "assets": archived,
                }
            )
        return [item["archived_path"] for item in archived]

    def _editable_records(self, owner_key: str) -> tuple[str, tuple[str, bool]]:
        # Mutation stays on the current write anchor. Historical accounts are read-only.
        return (
            "visibility_scope='private' AND tier='common' AND (owner_key=? OR (? AND owner_key=''))",
            (owner_key, self._scope.is_configured_private_owner()),
        )

    @staticmethod
    def _asset_rows(conn: sqlite3.Connection, record_id: int) -> list[sqlite3.Row]:
        return conn.execute(
            "SELECT * FROM meme_assets WHERE record_id=? ORDER BY id", (record_id,)
        ).fetchall()

    def _assets_by_hash(
        self, conn: sqlite3.Connection, owner: str, images: Sequence[Mapping[str, Any]]
    ) -> dict[str, sqlite3.Row]:
        if not images:
            return {}
        editable, params = self._editable_records(owner)
        marks = ",".join("?" for _ in images)
        return {
            row["sha256"]: row
            for row in conn.execute(
                f"""SELECT a.id AS asset_id,a.sha256,a.record_id,r.id AS found,
                           r.title,r.meaning,({editable}) AS editable
                    FROM meme_assets a LEFT JOIN meme_records r ON r.id=a.record_id
                    WHERE a.sha256 IN ({marks})""",
                (*params, *(image["sha256"] for image in images)),
            )
        }

    @staticmethod
    def _metadata(row: sqlite3.Row) -> dict[str, Any]:
        return {
            **{
                name: str(row[name] or "")
                for name in (
                    "title",
                    "meaning",
                    "source",
                    "source_ref",
                    "source_time",
                    "created_at",
                    "updated_at",
                )
            },
            "aliases": parse_aliases(row["aliases"]),
        }

    def _meme_asset_payload(
        self, row: sqlite3.Row | Mapping[str, Any], *, purpose: str = "original"
    ) -> Dict[str, Any]:
        original = str(asset_path(self._scope.data_dir, str(row["path"])))
        payload: Dict[str, Any] = {
            "asset_id": int(row["id"]),
            "path": original,
            "original_path": original,
            **_asset_metadata(row),
        }
        if purpose == "original":
            return payload
        if purpose != "chat_sticker":
            raise ValueError(f"unsupported meme purpose: {purpose}")
        try:
            chat_path, send_width, send_height = chat_copy(self._scope.data_dir, row)
        except MemeChatCopyError as exc:
            raise MemeChatCopyError(
                f"cannot prepare chat_sticker copy for asset {int(row['id'])}: {exc}. "
                "Use purpose='original' or fix/replace the source image."
            ) from exc
        payload.update(
            {
                "path": str(chat_path),
                "chat_path": str(chat_path),
                "send_width": int(send_width),
                "send_height": int(send_height),
                "send_bytes": int(chat_path.stat().st_size),
            }
        )
        return payload

    def _meme_payload(
        self,
        row: sqlite3.Row,
        assets: Sequence[sqlite3.Row | Mapping[str, Any]],
        *,
        score: Optional[float] = None,
        match: str = "",
        purpose: str = "original",
    ) -> Dict[str, Any]:
        payload = {
            "record_id": int(row["id"]),
            **self._metadata(row),
            "purpose": purpose,
            "assets": [
                self._meme_asset_payload(asset, purpose=purpose) for asset in assets
            ],
        }
        if score is not None:
            payload["score"] = round(float(score), 4)
            payload["match"] = match
        return payload

    @staticmethod
    def _prepare_images(value: Any, field: str) -> list[dict[str, Any]]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{field} must be a list of paths or URLs")
        prepared = {}
        for item in value:
            src = str(item or "").strip()
            if src:
                data = read_source(src)
                fingerprint = hashlib.sha256(data).hexdigest()
                if fingerprint not in prepared:
                    prepared[fingerprint] = {
                        "data": data,
                        "sha256": fingerprint,
                        **validate_image(data),
                    }
        return list(prepared.values())

    def _attach_images(
        self,
        conn: sqlite3.Connection,
        record_id: int,
        entries: list[dict[str, Any]],
        now: str,
        created_files: list[str],
    ) -> None:
        root = asset_root(self._scope.data_dir)
        for entry in entries:
            rel, created = store_file(
                root, entry["data"], entry["sha256"], entry["ext"]
            )
            if created:
                created_files.append(rel)
            conn.execute(
                "INSERT INTO meme_assets "
                "(record_id, path, sha256, mime, bytes, width, height, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record_id,
                    rel,
                    entry["sha256"],
                    entry["mime"],
                    len(entry["data"]),
                    entry["width"],
                    entry["height"],
                    now,
                ),
            )

    @contextmanager
    def _asset_write(
        self, owner: str
    ) -> Iterator[tuple[sqlite3.Connection, list[str], list[sqlite3.Row]]]:
        created_files: list[str] = []
        removed_assets: list[sqlite3.Row] = []
        data_dir = self._scope.data_dir
        committed = False
        try:
            with self._sqlite.transaction() as conn:
                if self._scope.private_chat_owner() != owner:
                    raise PermissionError("meme write authority changed")
                yield conn, created_files, removed_assets
            committed = True
        finally:
            assets = removed_assets if committed else []
            paths = (
                {str(asset["path"]) for asset in assets}
                if committed
                else set(created_files)
            )
            if paths:
                with self._sqlite.transaction() as conn:
                    for asset in assets:
                        remove_chat_copy(data_dir, asset)
                    for path in paths:
                        if not conn.execute(
                            "SELECT 1 FROM meme_assets WHERE path=?", (path,)
                        ).fetchone():
                            remove_file(data_dir, path)

    def _detach_images(
        self,
        conn: sqlite3.Connection,
        record_id: int,
        assets: Sequence[sqlite3.Row],
        removed_assets: list[sqlite3.Row],
    ) -> list[str]:
        paths = self._archive_assets(record_id, assets)
        conn.executemany(
            "DELETE FROM meme_assets WHERE id=?", ((asset["id"],) for asset in assets)
        )
        removed_assets.extend(assets)
        return paths

    def save(self, args: Dict[str, Any]) -> Dict[str, Any]:
        owner_key = self._scope.private_chat_owner()
        if not owner_key:
            raise PermissionError("meme save requires the verified private owner")
        record = self._record_fields(args)
        prepared = self._prepare_images(args.get("images"), "images")

        restore = args.get("restore_deleted") is True
        if not prepared and self._sqlite.tx_depth:
            raise RuntimeError("meme save must start its own write transaction")
        with self._asset_write(owner_key) as (conn, created_files, _):
            if prepared:
                result = self._save_images(
                    conn,
                    prepared,
                    created_files,
                    owner_key=owner_key,
                    record=record,
                    restore=restore,
                )
                if isinstance(result, dict):
                    return result
                record_id, changes = result
            else:
                record_id, created, restored = self._store_text_record(
                    conn,
                    record,
                    owner_key=owner_key,
                    allow_legacy_blank_owner=self._scope.is_configured_private_owner(),
                    restore_deleted=restore,
                )
                if record_id is None:
                    return {**_FORGOTTEN_RESPONSE, "text_forgotten": True}
                changes = {
                    "stored": created,
                    "reason": "created" if created else "duplicate_text",
                }
                if not created:
                    changes.update(
                        duplicate_record_id=record_id,
                        message="完全相同的文字梗已存在；未新建，也未改写原记录。"
                        f"如需增补别名，请用 sanae_meme_update 明确更新记录 #{record_id}。",
                    )
                if restored:
                    changes.update(restored=True, restored_fingerprints=restored)
            row = conn.execute(
                "SELECT * FROM meme_records WHERE id=?", (record_id,)
            ).fetchone()
            if row is None:
                raise RuntimeError("meme save points to a missing record")
            assets = self._asset_rows(conn, record_id)
        return {**self._meme_payload(row, assets), **changes}

    def _save_images(
        self,
        conn: sqlite3.Connection,
        prepared: list[dict[str, Any]],
        created_files: list[str],
        *,
        owner_key: str,
        record: dict[str, Any],
        restore: bool,
    ) -> tuple[int, dict[str, Any]] | dict[str, Any]:
        title, meaning, aliases = (
            record["title"],
            record["meaning"],
            parse_aliases(record["aliases"]),
        )
        text_fp = self._meme_text_fingerprint(title, aliases, meaning)
        image_fps = {entry["sha256"]: f"image:{entry['sha256']}" for entry in prepared}
        forgotten = self._forgotten_fingerprints(conn, (text_fp, *image_fps.values()))
        text_forgotten = text_fp in forgotten
        if forgotten and not restore:
            refused = dict(_FORGOTTEN_RESPONSE)
            digest = next(
                (digest for digest, fp in image_fps.items() if fp in forgotten), ""
            )
            if digest:
                refused["sha256"] = digest
            if text_forgotten:
                refused["text_forgotten"] = True
            return refused

        shared = self._assets_by_hash(conn, owner_key, prepared)
        duplicates, by_record, new_images = [], {}, []
        for image in prepared:
            asset = shared.get(image["sha256"])
            if asset is None:
                new_images.append(image)
                continue
            if asset["found"] is None:
                raise RuntimeError("meme asset points to a missing record")
            if not asset["editable"]:
                return {"stored": False, "reason": "asset_in_other_scope"}
            info = {
                "record_id": asset["record_id"],
                "title": str(asset["title"] or ""),
                "meaning": str(asset["meaning"] or ""),
            }
            by_record.setdefault(info["record_id"], info)
            duplicates.append(
                {**info, "asset_id": asset["asset_id"], "sha256": asset["sha256"]}
            )

        result: dict[str, Any] = {
            "stored": bool(new_images),
            "reason": "created" if new_images else "duplicate_image",
        }
        if duplicates:
            result.update(
                duplicates=duplicates,
                duplicate_records=list(by_record.values()),
                duplicate_record_id=next(iter(by_record)),
            )
        if not new_images:
            result["message"] = (
                "全部图片已在梗与表情记忆区；未新建记录，也未改写原有解释。"
            )
            if text_forgotten:
                result["text_forgotten"] = True
            return int(result["duplicate_record_id"]), result

        now = _meme_now()
        record["vec"] = self._record_vector(title, aliases, meaning)
        record_id = self._insert_record(conn, record, owner_key, now)
        self._attach_images(conn, record_id, new_images, now, created_files)
        restored = [
            fp
            for image in new_images
            if (fp := image_fps[image["sha256"]]) in forgotten
        ]
        if text_forgotten:
            restored.append(text_fp)
        if restored:
            self._restore_fingerprints(conn, restored)
            result.update(restored=True, restored_fingerprints=restored)
        return record_id, result

    def update(self, args: Dict[str, Any]) -> Dict[str, Any]:
        owner_key = self._scope.private_chat_owner()
        if not owner_key:
            raise PermissionError("meme update requires the verified private owner")
        record_id = int(args.get("record_id") or 0)
        raw_remove = args.get("remove_asset_ids") or []
        if not isinstance(raw_remove, (list, tuple)):
            raise ValueError("remove_asset_ids must be a list")
        remove_ids = dict.fromkeys(int(value) for value in raw_remove)
        editable, params = self._editable_records(owner_key)
        if (
            args.get("add_images")
            and self._sqlite.fetchone(
                f"SELECT 1 FROM meme_records WHERE id=? AND {editable}",
                (record_id, *params),
            )
            is None
        ):
            raise ValueError(
                "meme record not found or not editable in this private scope"
            )
        candidates = self._prepare_images(args.get("add_images") or [], "add_images")
        with self._asset_write(owner_key) as (conn, created_files, removed_assets):
            clause, params = self._editable_records(owner_key)
            row = conn.execute(
                f"SELECT * FROM meme_records WHERE id=? AND {clause}",
                (record_id, *params),
            ).fetchone()
            if row is None:
                raise ValueError(
                    "meme record not found or not editable in this private scope"
                )
            record = self._record_fields(args, row=row)
            current_assets = {
                int(asset["id"]): asset for asset in self._asset_rows(conn, record_id)
            }
            for asset_id in remove_ids:
                if asset_id not in current_assets:
                    raise ValueError(
                        f"asset {asset_id} does not belong to record {record_id}"
                    )
            if self._forgotten_fingerprints(
                conn, (f"image:{entry['sha256']}" for entry in candidates)
            ):
                raise ValueError(
                    "image was deleted and is tombstoned; update does not silently restore it. "
                    "Use sanae_meme_save with restore_deleted=true and the original image + explanation."
                )
            known = self._assets_by_hash(conn, owner_key, candidates)
            if any(asset["record_id"] != record_id for asset in known.values()):
                raise ValueError("image already belongs to another meme record")
            prepared = [entry for entry in candidates if entry["sha256"] not in known]

            now = _meme_now()
            record["vec"] = self._record_vector(
                record["title"], parse_aliases(record["aliases"]), record["meaning"]
            )
            updated = conn.execute(
                """UPDATE meme_records SET title=:title, meaning=:meaning, aliases=:aliases,
                   source=:source, source_ref=:source_ref, source_time=:source_time,
                   updated_at=:now, vec=:vec WHERE id=:id RETURNING *""",
                {**record, "now": now, "id": record_id},
            ).fetchone()
            archived_assets = self._detach_images(
                conn,
                record_id,
                [current_assets[asset_id] for asset_id in remove_ids],
                removed_assets,
            )
            self._attach_images(conn, record_id, prepared, now, created_files)
            assets = self._asset_rows(conn, record_id)
        assert updated is not None
        payload = self._meme_payload(updated, assets=assets)
        payload.update(stored=True, reason="updated", archived_assets=archived_assets)
        return payload

    def delete(self, args: Dict[str, Any]) -> Dict[str, Any]:
        owner_key = self._scope.private_chat_owner()
        if not owner_key:
            raise PermissionError("meme delete requires the verified private owner")
        asset_id = args.get("asset_id")
        record_id = args.get("record_id")
        with self._asset_write(owner_key) as (conn, _, removed_assets):
            clause, params = self._editable_records(owner_key)
            if asset_id not in (None, ""):
                asset = conn.execute(
                    f"SELECT a.* FROM meme_assets a WHERE a.id=? AND a.record_id IN "
                    f"(SELECT id FROM meme_records WHERE {clause})",
                    (int(asset_id), *params),
                ).fetchone()
                if asset is None:
                    raise ValueError("meme asset not found in this private scope")
                asset_record = int(asset["record_id"])
                if record_id not in (None, "") and int(record_id) != asset_record:
                    raise ValueError("asset does not belong to the given record")
                (archived_path,) = self._detach_images(
                    conn, asset_record, [asset], removed_assets
                )
                return {
                    "deleted_asset": int(asset_id),
                    "record_id": asset_record,
                    "archived_path": archived_path,
                    "reason": "deleted_asset",
                }
            if record_id in (None, ""):
                raise ValueError("record_id or asset_id is required")
            record_id = int(record_id)
            row = conn.execute(
                f"SELECT * FROM meme_records WHERE id=? AND {clause}",
                (record_id, *params),
            ).fetchone()
            if row is None:
                raise ValueError(
                    "meme record not found or not deletable in this private scope"
                )
            assets = self._asset_rows(conn, record_id)
            archived = self._archive_assets(record_id, assets, record=row)
            text_fp, identity_fp = self._text_fingerprints(
                str(row["title"] or ""),
                parse_aliases(row["aliases"]),
                str(row["meaning"] or ""),
            )
            fingerprints = [text_fp, *(f"image:{asset['sha256']}" for asset in assets)]
            if not assets:
                fingerprints.append(identity_fp)
            self._mark_forgotten(conn, fingerprints)
            conn.execute("DELETE FROM meme_records WHERE id=?", (record_id,))
            removed_assets.extend(assets)
        return {
            "deleted_record": record_id,
            "deleted_assets": len(assets),
            "archived_assets": archived,
            "reason": "deleted_record",
        }

    def available_sticker_summary(self, access: TurnAuthority) -> str:
        if (
            self._scope.shadow_enabled()
            or not self._sqlite.is_open
            or access.scope.chat.visibility != "private"
            or not access.write_owner
        ):
            return ""
        clause, params = _authorized_meme_filter(access)
        rows = self._sqlite.fetchall(
            f"SELECT r.id,r.title,{_STICKER_ASSETS} FROM meme_records r WHERE {clause} ORDER BY r.id",
            params,
        )
        names = _sticker_titles(rows)
        return (
            (
                "当前库里双方共享、平时闲聊应景或斗图回敬时可搜取发送的有图表情："
                + "、".join(names)
                + "（直接甩图或配半句短话回敬即可，不必解释图意，也不必每轮都发）。"
            )
            if names
            else ""
        )

    def known_meme_terms(self, parts: List[str]) -> List[str]:
        if self._scope.shadow_enabled() or not self._sqlite.is_open:
            return []
        rows = self._sqlite.fetchall(
            f"SELECT title,aliases FROM meme_records r WHERE {_PUBLIC_RECORD} ORDER BY id"
        )
        return list(dict.fromkeys(term for _, term in public_text_hits(parts, rows)))

    def public_meme_senses(self, parts: List[str]) -> List[Dict[str, Any]]:
        return self._sqlite.read_optional(
            lambda conn: public_meme_senses(
                conn, parts, shadow=self._scope.shadow_enabled()
            )
        )

    def meme_context_for_public_material(
        self, parts: List[str], *, public_only: bool = False
    ) -> str:
        if self._scope.shadow_enabled():
            return ""
        if public_only:
            clause, params = _PUBLIC_RECORD, ()
        else:
            access = self._scope.turn_authority()
            if access.scope.chat.visibility != "private" or not access.write_owner:
                return ""
            clause, params = _authorized_meme_filter(access)
        with self._sqlite.read_connection() as conn:
            if conn is None:
                return ""
            rows = _material_rows(conn, clause, params)
        lines: dict[int, str] = {}
        for row, term in public_text_hits(parts, rows):
            if row["id"] in lines or not (meaning := _display_meaning(row)):
                continue
            url = _verified_source_url(row)
            lines[row["id"]] = f"- {term}：{meaning}" + (
                f"（出处：{url}）" if url else ""
            )
        return "\n".join(lines.values())

    def collect_turn_memes(
        self,
        user_message: TurnMessageInput,
        *,
        notes: tuple[str, ...],
        trusted_notes: TrustedKnownNotesMap,
        access: TurnAuthority,
    ) -> CollectedTurnMemes:
        owner = access.write_owner if access.scope.chat.visibility == "private" else ""
        if owner and self._scope.owner_key != owner:
            owner = ""
        _validate_turn_message_input(user_message, field_name="user_message")
        if not self._sqlite.is_open:
            return CollectedTurnMemes(matches=())
        text = _turn_text(user_message)
        digests = tuple(
            dict.fromkeys(
                hashlib.sha256(data).hexdigest()
                for data in _structured_inbound_image_bytes(user_message)
            )
        )
        private_view = bool(owner) and not access.public_interaction
        clause, params = meme_read_filter(
            owner if private_view else "",
            access.read_owners if private_view else (),
            allow_legacy_blank_owner=private_view and access.scope.is_maintainer,
        )
        with self._sqlite.read_connection() as conn:
            return _collect_turn_memes(
                conn,
                text,
                digests,
                notes,
                trusted_known_notes=trusted_notes,
                private_view=private_view,
                clause=clause,
                params=params,
            )

    def search(
        self,
        args: Dict[str, Any],
        *,
        access: TurnAuthority,
        turn_id: str,
    ) -> List[Dict[str, Any]]:
        if self._scope.shadow_enabled() or not self._sqlite.is_open:
            return []
        query = str(args.get("query") or "").strip()
        top_k = max(1, min(10, int(args.get("top_k", 5))))
        purpose = str(args.get("purpose") or "chat_sticker").strip().lower()
        if purpose not in {"chat_sticker", "original"}:
            raise ValueError("purpose must be 'chat_sticker' or 'original'")
        if purpose == "chat_sticker":
            excluded_records, excluded_assets = self._scope.inbound_image_exclusions(
                access.scope, turn_id
            )
        else:
            excluded_records = frozenset()
            excluded_assets = frozenset()
        clause, params = _authorized_meme_filter(access)

        # Search only includes records with a sendable asset, or true text-only
        # records. Keep the allowed asset list with the scored row until rendering.
        snapshot = f"""WITH omitted_assets AS (SELECT value FROM json_each(?)),
            records AS (
                SELECT r.*,
                    (SELECT json_group_array(json_object(
                       'id',a.id,'path',a.path,'sha256',a.sha256,'mime',a.mime,
                       'bytes',a.bytes,'width',a.width,'height',a.height
                    )) FROM (
                        SELECT * FROM meme_assets WHERE record_id=r.id
                        AND CAST(id AS TEXT) NOT IN omitted_assets ORDER BY id
                    ) a) AS assets
                FROM meme_records r WHERE ({clause}) AND r.id NOT IN (SELECT value FROM json_each(?))
            )
            SELECT r.*, {{fts}} AS fts_hit FROM records r
            WHERE r.assets<>'[]' OR NOT EXISTS (SELECT 1 FROM meme_assets WHERE record_id=r.id)
            ORDER BY r.id DESC {{page}}"""
        snapshot_params = (
            json.dumps(list(excluded_assets)),
            *params,
            json.dumps(list(excluded_records)),
        )
        if not query:
            rows = self._sqlite.fetchall(
                snapshot.format(fts="0", page="LIMIT ?"), (*snapshot_params, top_k)
            )
        else:
            phrase = '"' + query.replace('"', '""') + '"'
            try:
                rows = self._sqlite.fetchall(
                    snapshot.format(
                        fts="r.id IN (SELECT rowid FROM meme_fts WHERE meme_fts MATCH ?)",
                        page="",
                    ),
                    (*snapshot_params, phrase),
                )
            except sqlite3.Error as exc:
                logger.warning(
                    "sanae_mem: meme FTS lookup failed (%s: %s)",
                    type(exc).__name__,
                    exc,
                )
                rows = self._sqlite.fetchall(
                    snapshot.format(fts="0", page=""), snapshot_params
                )
        return [
            self._meme_payload(
                row,
                json.loads(row["assets"]),
                score=score,
                match=match,
                purpose=purpose,
            )
            for row, score, match in rank_records(
                query, top_k, rows, data_dir=self._scope.data_dir
            )
        ]


MEME_SAVE_SCHEMA = {
    "name": "sanae_meme_save",
    "description": (
        "把文字梗/黑话、别名、完整解释和 0 到多张普通图片/GIF 收进我自己的‘梗与表情记忆区’。"
        "这不是普通事件，不写 events。解释必须非空：普通图片也要写视觉描述和用途，不要为了凑梗"
        "强行编造含义，也不要把给自己的说话规矩写进解释里。保存前可先用现有 web_search/web_extract 找到原图 URL，必要时用现有"
        "vision_analyze 理解图片，再把原图和解释一起保存；我可以自己决定收藏，不要求对方逐次批准。"
        "同一张图按原始字节 SHA-256 去重；多图保存只写入非重复图，重复素材通过 duplicates 返回"
        "所属记录，不搬走或改写原记录。没有有效图片时，完全相同的文字梗按标题（有标题时）或别名集合"
        "（空标题时）加完整解释去重，返回 duplicate_text 和原记录；别名增减、换序或来源/会话不同"
        "不新建，增补别名请调用 sanae_meme_update。整条删除后默认拒绝写回；只有我主动决定恢复或"
        "对方明确要求时才传 restore_deleted=true，成功后只清理本次实际恢复内容的墓碑，归档原文件"
        "继续保留。图片可以是本地路径、http(s) URL 或 data: URL；原文件会复制到持久素材目录，"
        "不引用临时 cache。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "短名称，例如‘无语’、‘猫猫震惊’；可空",
            },
            "meaning": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "必填且非空：完整解释，写清实际意思/解压缩内容、语气、适用场景、必要来历。"
                    "普通图片也要写视觉描述和用途，不强行编造梗含义。"
                ),
            },
            "aliases": {
                "type": "array",
                "items": {"type": "string"},
                "description": "同一梗的多文字形式/别名/黑话，越多越利于收到文字时自动关联",
            },
            "images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "0 到多张图片：本地路径、http(s) URL 或 data: URL；GIF 保留原文件",
            },
            "restore_deleted": {
                "type": "boolean",
                "default": False,
                "description": (
                    "默认 false：曾被整条删除的内容不写回。只有她主动决定恢复或用户明确要求时传 true；"
                    "成功后才移除本次实际恢复文字/素材的墓碑，不影响其他墓碑或归档。"
                ),
            },
            "source": {
                "type": "string",
                "description": "来源：qq_favorite / local / web / unknown 等自由文本",
            },
            "source_ref": {
                "type": "string",
                "description": "来源定位：原消息、网页 URL、本地文件名等，可空",
            },
            "source_time": {
                "type": "string",
                "description": "来源时间（ISO 8601）；缺省为保存时间",
            },
        },
        "required": ["meaning"],
    },
}

MEME_SEARCH_SCHEMA = {
    "name": "sanae_meme_search",
    "description": (
        "按意思、语气、场景、别名或文字梗反向查找她的梗与表情记忆。默认 purpose=chat_sticker："
        "这是本次作为聊天表情使用，返回的 path 已由代码准备为最长边 300 的发送副本，"
        "无需模型自己缩放或转换；同时返回 original_path、原 width/height 和 sha256。"
        "普通照片、截图、正式图片交付必须传 purpose=original，path 直接返回原图原字节，"
        "不要用聊天表情副本冒充正式交付。发送时在最终回复里使用 MEDIA:<path>，"
        "由现有 QQ 图片发送链路处理；不要另造发送工具或通道。query 为空时按最近记录返回。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "想表达的意思、场景、情绪或梗的文字形式；可空",
            },
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            "purpose": {
                "type": "string",
                "enum": ["chat_sticker", "original"],
                "default": "chat_sticker",
                "description": (
                    "chat_sticker（默认）：本次作为聊天表情发送，path 自动指最长边 300 的发送副本；"
                    "original：普通照片/截图/正式交付，path 返回原图原字节。"
                ),
            },
        },
        "required": ["query"],
    },
}

MEME_UPDATE_SCHEMA = {
    "name": "sanae_meme_update",
    "description": (
        "修改一条梗/表情记录：改名称、完整解释、别名、来源，追加图片或删除单张素材。"
        "解释不得清空；不需要改解释时不要传 meaning。add_images 遇到已删除的墓碑图会明确拒绝，"
        "不会静默跳过；要恢复请用 sanae_meme_save 并传 restore_deleted=true。"
        "删除整条记录请用 sanae_meme_delete。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "record_id": {"type": "integer", "minimum": 1},
            "title": {"type": "string"},
            "meaning": {"type": "string", "minLength": 1},
            "aliases": {"type": "array", "items": {"type": "string"}},
            "add_images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "追加的图片：本地路径、http(s) URL 或 data: URL",
            },
            "remove_asset_ids": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1},
                "description": "要删除的素材 id（只删图，不删整条记录）",
            },
            "source": {"type": "string"},
            "source_ref": {"type": "string"},
            "source_time": {"type": "string"},
        },
        "required": ["record_id"],
    },
}

MEME_DELETE_SCHEMA = {
    "name": "sanae_meme_delete",
    "description": (
        "删除梗/表情记忆：给 asset_id 只删单张素材；给 record_id 删整条（先归档再删，"
        "并阻止同内容被自动写回）。两者只给一个。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "record_id": {"type": "integer", "minimum": 1},
            "asset_id": {"type": "integer", "minimum": 1},
        },
        "anyOf": [{"required": ["record_id"]}, {"required": ["asset_id"]}],
    },
}
