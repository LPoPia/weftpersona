from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING, Any, Literal, Mapping, cast

from ..cognitive.impression import IMPRESSION_SCHEMA
from ..cognitive.turn import INNER_STATE_SCHEMA, turn_tool
from ..domains.memes import (
    MEME_DELETE_SCHEMA,
    MEME_SAVE_SCHEMA,
    MEME_SEARCH_SCHEMA,
    MEME_UPDATE_SCHEMA,
)
from .manual_maintenance import (
    DemoteRequest,
    DistillRequest,
    accept_private_maintenance,
)
from .schemas import (
    _PRIVATE_REVIEW_SCHEMA,
    ADD_SCHEMA,
    COMPACT_SCHEMA,
    DISTILL_SCHEMA,
    FALSE_TRIGGER_SCHEMA,
    FORGET_SCHEMA,
    MARKED_PROMOTED_SCHEMA,
    SEARCH_SCHEMA,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from .provider import Runtime


def tool_schemas(runtime: Runtime) -> list[dict[str, Any]]:
    authority = runtime.turn_authority(discover=True)
    if not authority.allowed_tools:
        return []
    search_schema = SEARCH_SCHEMA
    if authority.group is not None:
        search_schema = {
            **SEARCH_SCHEMA,
            "parameters": {
                **SEARCH_SCHEMA["parameters"],
                "properties": {
                    key: value
                    for key, value in SEARCH_SCHEMA["parameters"]["properties"].items()
                    if key != "scheduled"
                },
            },
        }
    elif (
        authority.scene in {"restricted_public", "managed_group"}
        and not authority.read_only_search
    ):
        search_schema = {
            **SEARCH_SCHEMA,
            "description": "搜索经审核可公开的记忆摘录。",
        }
    meme_search_schema = MEME_SEARCH_SCHEMA
    if authority.scene in {
        "private_maintainer",
        "private_external",
        "local_operator",
    }:
        meme_search_schema = dict(MEME_SEARCH_SCHEMA)
        try:
            summary = runtime.memes.available_sticker_summary(authority)
        except sqlite3.Error as exc:
            logger.warning(
                "sanae_mem: sticker summary read failed (%s)", type(exc).__name__
            )
            if not authority.isolated:
                runtime.status_store.write_maintenance(
                    "meme_context",
                    ok=False,
                    stage="sticker_summary",
                    error=type(exc).__name__,
                )
        else:
            if summary:
                meme_search_schema["description"] = (
                    f"{MEME_SEARCH_SCHEMA['description']} {summary}"
                )
    review_available = "sanae_mem_review" in authority.allowed_tools
    local_maintenance = authority.local_maintenance
    distill_schema = (
        DISTILL_SCHEMA
        if local_maintenance
        else {
            **DISTILL_SCHEMA,
            "description": "请后台蒸馏近24小时的高价值短期事件。这轮回复确认送达后开始，受理不表示已写摘要。",
        }
    )
    compact_schema = (
        COMPACT_SCHEMA
        if local_maintenance or review_available
        else {
            "name": COMPACT_SCHEMA["name"],
            "description": "整理小事记忆事件流，处理已过期事件和重复条目。",
            "parameters": {"type": "object", "properties": {}},
        }
    )
    if review_available:
        compact_schema = {
            **COMPACT_SCHEMA,
            "description": COMPACT_SCHEMA["description"]
            + "指定常驻条目的退居请求在这轮回复确认送达后执行。",
        }
    schemas = [
        ADD_SCHEMA,
        search_schema,
        FORGET_SCHEMA,
        compact_schema,
        MARKED_PROMOTED_SCHEMA,
        distill_schema,
        FALSE_TRIGGER_SCHEMA,
        INNER_STATE_SCHEMA,
        IMPRESSION_SCHEMA,
        MEME_SAVE_SCHEMA,
        meme_search_schema,
        MEME_UPDATE_SCHEMA,
        MEME_DELETE_SCHEMA,
        _PRIVATE_REVIEW_SCHEMA,
    ]
    return [schema for schema in schemas if schema["name"] in authority.allowed_tools]


def dispatch(
    runtime: Runtime,
    tool_name: str,
    args: dict[str, object],
    *,
    session_id: str,
    turn_id: str,
    synthetic: bool,
) -> Mapping[str, object] | list[dict[str, object]]:
    effective_session = str(session_id or runtime.session_id)
    authority = runtime.turn_authority(effective_session, turn_id=turn_id or None)
    authority.require_tool(tool_name, initialized=runtime.sqlite.is_open)
    if authority.isolated_write(tool_name):
        return {"stored": False, "reason": "test_session_isolated"}
    if tool_name == "sanae_mem_add":
        return runtime.ingest.tool_add(args, access=authority)
    if tool_name == "sanae_mem_search":
        return runtime.event_store.tool_search(
            args,
            authority=authority,
        )
    if tool_name == "sanae_mem_forget":
        return runtime.event_store.tool_forget(args)
    if tool_name == "sanae_mem_compact":
        target = str(args.get("demote_target") or "").strip()
        if not target:
            return runtime.lifecycle.compact()
        entry = str(args.get("demote_entry") or "").strip()
        if authority.local_maintenance:
            if not entry:
                return {
                    "ok": False,
                    "demoted": False,
                    "reason": "demote_entry_required",
                }
            return runtime.resident.demote_resident_entry(target, entry)
        if not runtime.resident.can_review_private_user():
            return {
                "ok": False,
                "reason": "verified_maintainer_private_chat_required",
            }
        if not entry:
            return {"ok": False, "reason": "demote_entry_required"}
        if target not in ("user", "memory"):
            return {"ok": False, "reason": "invalid_demote_target"}
        typed_target = cast(Literal["user", "memory"], target)
        return accept_private_maintenance(
            runtime,
            DemoteRequest(typed_target, entry),
            effective_session,
            authority.scope.chat,
        )
    if tool_name == "sanae_mem_marked_promoted":
        return runtime.lifecycle.marked_promoted(
            cast(list[int], args.get("ids") or []), str(args.get("to") or "")
        )
    if tool_name == "sanae_mem_distill":
        if authority.local_maintenance:
            return runtime.lifecycle.distill()
        return accept_private_maintenance(
            runtime, DistillRequest(), effective_session, authority.scope.chat
        )
    if tool_name == "sanae_mem_review":
        return _tool_review(runtime, args, local=authority.local_maintenance)
    if tool_name == "sanae_mem_report_false_trigger":
        return {
            "weekly_count": runtime.read_gate.record_false_trigger(),
            "shadow": runtime.shadow_enabled(),
        }
    if tool_name in {"sanae_inner_state", "sanae_impression"}:
        return turn_tool(
            runtime,
            authority,
            tool_name,
            operation=args.get("operation"),
            text=args.get("text"),
            session_id=session_id,
            turn_id=turn_id,
            synthetic=synthetic,
        )
    if tool_name == "sanae_meme_save":
        return runtime.memes.save(args)
    if tool_name == "sanae_meme_search":
        return runtime.memes.search(args, access=authority, turn_id=turn_id)
    if tool_name == "sanae_meme_update":
        return runtime.memes.update(args)
    if tool_name == "sanae_meme_delete":
        return runtime.memes.delete(args)
    raise ValueError(f"unknown tool: {tool_name}")


def _tool_review(
    runtime: Runtime, args: dict[str, object], *, local: bool
) -> dict[str, object]:
    mode = str(args.get("mode") or "").strip()
    if (
        mode in {"grounded_user", "stage"}
        and not runtime.resident.can_review_private_user()
    ):
        return {"ok": False, "reason": "verified_maintainer_private_chat_required"}
    if mode == "grounded_user":
        note = str(args.get("text") or "").strip()
        target_hint = str(args.get("target_hint") or "user")
        if not note or target_hint not in {"user", "memory"}:
            return {"ok": False, "reason": "staging_note_and_valid_target_required"}
        typed_target = cast(Literal["user", "memory"], target_hint)
        # evidence_ids are compatibility input only. Evidence is attached from trusted
        # source intake, never selected by model-provided IDs.
        try:
            item_id = runtime.stage_resident_note(note=note, target_hint=typed_target)
        except (
            OSError,
            RuntimeError,
            ValueError,
            PermissionError,
            sqlite3.Error,
        ) as exc:
            logger.warning(
                "sanae_mem: private note staging failed (%s)", type(exc).__name__
            )
            return {"ok": False, "reason": "staging_failed"}
        return {"ok": True, "staged": True, "id": item_id}
    if mode == "migration":
        if not local:
            return {
                "ok": False,
                "reason": "migration_review_requires_local_maintenance",
            }
        text = str(args.get("text") or "")
        target = str(args.get("target") or "")
        if not text.strip() or target not in ("memory", "user"):
            return {"ok": False, "reason": "migration_review_needs_text_and_target"}
        return runtime.resident.review_migration_text(text, target)
    raw_id = args.get("event_id")
    if isinstance(raw_id, bool) or raw_id is None:
        return {"ok": False, "reason": "event_id_required"}
    try:
        event_id = int(cast(int | str, raw_id))
    except (TypeError, ValueError):
        return {"ok": False, "reason": "event_id_required"}
    if mode == "stage":
        return {"ok": False, "reason": "event_promotion_is_background_only"}
    return runtime.resident.review_tool_outcome(event_id)
