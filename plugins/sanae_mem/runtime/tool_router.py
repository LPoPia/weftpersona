from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING, Any, Literal, Mapping, Protocol, cast

from ..cognitive.impression import IMPRESSION_SCHEMA
from ..cognitive.inner_wiring import INNER_STATE_SCHEMA, InnerWiring
from ..domains.memes import (
    MEME_DELETE_SCHEMA, MEME_SAVE_SCHEMA, MEME_SEARCH_SCHEMA, MEME_UPDATE_SCHEMA,
)
from ..governance.free_think_state import current_personal_cron
from ..governance.group_scope import GROUP_TOOL_NAMES
from ..governance.source_context import resolve_chat_identity
from ..infra.chat_scope import ChatScope, current_chat_scope
from ..infra.host_bridge import current_cron_binding, current_restricted_audience, is_test_isolated_turn
from ..storage.sqlite_facade import SqliteFacade
from sanae_mem.runtime.manual_maintenance import DemoteRequest, DistillRequest, ManualMaintenance
from .schemas import (
    ADD_SCHEMA, COMPACT_SCHEMA, DISTILL_SCHEMA, FALSE_TRIGGER_SCHEMA,
    FORGET_SCHEMA, MARKED_PROMOTED_SCHEMA, SEARCH_SCHEMA, _PRIVATE_REVIEW_SCHEMA,
)

logger = logging.getLogger(__name__)


class StagedNoteAppender(Protocol):
    def __call__(self, *, note: str, target_hint: Literal["user", "memory"]) -> int: ...


class PrivateMaintenanceQueue(Protocol):
    def __call__(self, action: ManualMaintenance, session_id: str, scope: ChatScope, /) -> dict[str, object]: ...


if TYPE_CHECKING:
    from ..domains.memes import MemeStore
    from ..governance.promotion_review import PromotionReview
    from ..governance.read_gate import ReadGate
    from ..governance.resident import ResidentMemory
    from ..infra.status_store import StatusStore
    from ..storage.retrieval import Retrieval
    from .ingest import Ingest
    from .lifecycle import Lifecycle
    from .provider_wiring import ProviderScope


class ToolRouter:
    def __init__(
        self,
        *,
        sqlite: SqliteFacade,
        scope: ProviderScope,
        memes: MemeStore,
        resident: ResidentMemory,
        ingest: Ingest,
        retrieval: Retrieval,
        lifecycle: Lifecycle,
        promotion_review: PromotionReview,
        read_gate: ReadGate,
        inner_wiring: InnerWiring,
        status: StatusStore,
        append_staged_note: StagedNoteAppender,
        accept_private_maintenance: PrivateMaintenanceQueue,
    ) -> None:
        self._sqlite = sqlite
        self._scope = scope
        self._memes = memes
        self._resident = resident
        self._ingest = ingest
        self._retrieval = retrieval
        self._lifecycle = lifecycle
        self._promotion_review = promotion_review
        self._read_gate = read_gate
        self._inner_wiring = inner_wiring
        self._status = status
        self._append_staged_note = append_staged_note
        self._accept_private_maintenance = accept_private_maintenance

    def tool_schemas(self) -> list[dict[str, Any]]:
        session_id = self._scope.session_id
        if self._scope.authorized_personal_cron_owner("") or self._scope.authorized_restricted_wake_owner(""):
            return [SEARCH_SCHEMA, MEME_SEARCH_SCHEMA]
        if not session_id and not self._scope.shadow_enabled():
            if current_restricted_audience() in {"public_clean", "no_outbound"}:
                return [SEARCH_SCHEMA, MEME_SEARCH_SCHEMA]
            # Hermes registers tool names before it initializes the provider.
            binding = current_cron_binding()
            if binding and current_personal_cron(self._scope.runtime_config(), binding[0]):
                return [SEARCH_SCHEMA, MEME_SEARCH_SCHEMA]
        scope = current_chat_scope()
        visibility = scope.visibility
        if visibility == "public":
            if self._scope.group_scope_grant() is not None:
                return [{
                    **SEARCH_SCHEMA,
                    "parameters": {
                        **SEARCH_SCHEMA["parameters"],
                        "properties": {
                            key: value
                            for key, value in SEARCH_SCHEMA["parameters"]["properties"].items()
                            if key != "scheduled"
                        },
                    },
                }]
            return [{**SEARCH_SCHEMA, "description": "搜索经审核可公开的记忆摘录。"}]
        if visibility == "unknown" or (
            visibility == "private" and session_id and not self._scope.private_chat_owner()
        ):
            return []
        meme_search_schema = dict(MEME_SEARCH_SCHEMA)
        try:
            summary = self._memes.available_sticker_summary(
                exclude_record_ids=(),
                exclude_asset_ids=(),
            )
        except sqlite3.Error as exc:
            logger.warning("sanae_mem: sticker summary read failed (%s)", type(exc).__name__)
            if not is_test_isolated_turn(session_id):
                self._status.write_maintenance(
                    "meme_context",
                    ok=False,
                    stage="sticker_summary",
                    error=type(exc).__name__,
                )
            summary = ""
        if summary:
            meme_search_schema["description"] = f"{MEME_SEARCH_SCHEMA['description']} {summary}"
        identity = self._sqlite.read_optional(
            lambda conn: resolve_chat_identity(scope, self._scope.config, connection=conn)
        )
        review_available = bool(identity.maintainer and identity.private_owner_key)
        local_maintenance = scope.visibility == "local"
        private_maintenance = scope.visibility == "private"
        distill_schema = DISTILL_SCHEMA if local_maintenance else {
            **DISTILL_SCHEMA,
            "description": "请后台蒸馏近24小时的高价值短期事件。这轮回复确认送达后开始，受理不表示已写摘要。",
        }
        compact_schema = COMPACT_SCHEMA if local_maintenance or review_available else {
            "name": COMPACT_SCHEMA["name"],
            "description": "整理小事记忆事件流，处理已过期事件和重复条目。",
            "parameters": {"type": "object", "properties": {}},
        }
        if private_maintenance and review_available:
            compact_schema = {
                **COMPACT_SCHEMA,
                "description": COMPACT_SCHEMA["description"] + "指定常驻条目的退居请求在这轮回复确认送达后执行。",
            }
        return [
            ADD_SCHEMA,
            SEARCH_SCHEMA,
            FORGET_SCHEMA,
            compact_schema,
            MARKED_PROMOTED_SCHEMA,
            *([distill_schema] if local_maintenance or private_maintenance else []),
            FALSE_TRIGGER_SCHEMA,
            INNER_STATE_SCHEMA,
            IMPRESSION_SCHEMA,
            MEME_SAVE_SCHEMA,
            meme_search_schema,
            MEME_UPDATE_SCHEMA,
            MEME_DELETE_SCHEMA,
            *([_PRIVATE_REVIEW_SCHEMA] if review_available else []),
        ]

    def dispatch(
        self, tool_name: str, args: dict[str, object], *,
        session_id: str, turn_id: str, synthetic: bool,
    ) -> Mapping[str, object] | list[dict[str, object]]:
        scope = current_chat_scope()
        effective_session = str(session_id or self._scope.session_id)
        free_think_owner = (
            self._scope.authorized_personal_cron_owner(effective_session)
            if effective_session == self._scope.session_id else ""
        )
        wake_read_owner = (
            self._scope.authorized_restricted_wake_owner(effective_session)
            if effective_session == self._scope.session_id else ""
        )
        read_only_owner = free_think_owner or wake_read_owner
        if not read_only_owner and (scope.visibility == "unknown" or (
            scope.visibility == "private" and not self._scope.private_chat_owner()
        )):
            raise PermissionError("tool requires a verified conversation scope")
        if read_only_owner and tool_name not in {"sanae_mem_search", "sanae_meme_search"}:
            raise PermissionError("personal cron can only search memories")
        has_group_grant = self._scope.group_scope_grant() is not None
        if has_group_grant and tool_name not in GROUP_TOOL_NAMES:
            raise PermissionError("this group chat can only search group memories")
        if not has_group_grant and scope.visibility == "public" and tool_name != "sanae_mem_search":
            raise PermissionError("only approved public memories can be searched in this chat")
        if not self._sqlite.is_open:
            raise RuntimeError("provider is not initialized")
        if is_test_isolated_turn(effective_session) and tool_name in {
            "sanae_mem_add", "sanae_mem_forget", "sanae_mem_compact",
            "sanae_mem_marked_promoted", "sanae_mem_distill", "sanae_mem_review",
            "sanae_mem_report_false_trigger",
        }:
            return {"stored": False, "reason": "test_session_isolated"}
        if tool_name == "sanae_mem_add":
            return self._ingest.tool_add(args)
        if tool_name == "sanae_mem_search":
            return self._retrieval.tool_search(
                args, read_gate=self._read_gate, session_id=effective_session,
                free_think_owner=read_only_owner, read_only=bool(wake_read_owner),
            )
        if tool_name == "sanae_mem_forget":
            return self._retrieval.tool_forget(args)
        if tool_name == "sanae_mem_compact":
            target = str(args.get("demote_target") or "").strip()
            if not target or scope.visibility == "local":
                return self._tool_compact(args)
            if not self._resident.can_review_private_user():
                return {"ok": False, "reason": "verified_maintainer_private_chat_required"}
            entry = str(args.get("demote_entry") or "").strip()
            if not entry:
                return {"ok": False, "reason": "demote_entry_required"}
            if target not in ("user", "memory"):
                return {"ok": False, "reason": "invalid_demote_target"}
            typed_target = cast(Literal["user", "memory"], target)
            return self._accept_private_maintenance(DemoteRequest(typed_target, entry), effective_session, scope)
        if tool_name == "sanae_mem_marked_promoted":
            return self._lifecycle.marked_promoted(cast(list[int], args.get("ids") or []), str(args.get("to") or ""))
        if tool_name == "sanae_mem_distill":
            if scope.visibility == "local":
                return self._lifecycle.distill()
            return self._accept_private_maintenance(DistillRequest(), effective_session, scope)
        if tool_name == "sanae_mem_review":
            return self._tool_review(args)
        if tool_name == "sanae_mem_report_false_trigger":
            return {"weekly_count": self._read_gate.record_false_trigger(), "shadow": self._scope.shadow_enabled()}
        if tool_name in {"sanae_inner_state", "sanae_impression"}:
            handle_turn_tool = (
                self._inner_wiring.tool_inner_state if tool_name == "sanae_inner_state"
                else self._inner_wiring.tool_impression
            )
            return handle_turn_tool(
                operation=args.get("operation"), text=args.get("text"),
                session_id=session_id, turn_id=turn_id, synthetic=synthetic,
            )
        if tool_name == "sanae_meme_save":
            return self._memes.save(args)
        if tool_name == "sanae_meme_search":
            exclude_records, exclude_assets = self._memes.inbound_image_exclusions(
                session_id=effective_session, turn_id=turn_id,
            )
            return self._memes.search(
                args,
                exclude_record_ids=exclude_records,
                exclude_asset_ids=exclude_assets,
                personal_cron_owner=read_only_owner,
            )
        if tool_name == "sanae_meme_update":
            return self._memes.update(args)
        if tool_name == "sanae_meme_delete":
            return self._memes.delete(args)
        raise ValueError(f"unknown tool: {tool_name}")

    def _tool_compact(self, args: dict[str, object]) -> dict[str, object]:
        target = str(args.get("demote_target") or "").strip()
        if not target:
            return self._lifecycle.compact()
        entry = str(args.get("demote_entry") or "").strip()
        if not entry:
            return {"ok": False, "demoted": False, "reason": "demote_entry_required"}
        return self._resident.demote_resident_entry(target, entry)

    def _tool_review(self, args: dict[str, object]) -> dict[str, object]:
        mode = str(args.get("mode") or "").strip()
        if mode in {"grounded_user", "stage"} and not self._resident.can_review_private_user():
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
                item_id = self._append_staged_note(note=note, target_hint=typed_target)
            except (OSError, RuntimeError, ValueError, PermissionError, sqlite3.Error) as exc:
                logger.warning("sanae_mem: private note staging failed (%s)", type(exc).__name__)
                return {"ok": False, "reason": "staging_failed"}
            return {"ok": True, "staged": True, "id": item_id}
        if mode == "migration":
            if current_chat_scope().visibility != "local":
                return {"ok": False, "reason": "migration_review_requires_local_maintenance"}
            text = str(args.get("text") or "")
            target = str(args.get("target") or "")
            if not text.strip() or target not in ("memory", "user"):
                return {"ok": False, "reason": "migration_review_needs_text_and_target"}
            return self._promotion_review.review_migration_text(text, target)
        raw_id = args.get("event_id")
        if isinstance(raw_id, bool) or raw_id is None:
            return {"ok": False, "reason": "event_id_required"}
        try:
            event_id = int(cast(int | str, raw_id))
        except (TypeError, ValueError):
            return {"ok": False, "reason": "event_id_required"}
        if mode == "stage":
            return {"ok": False, "reason": "event_promotion_is_background_only"}
        return self._promotion_review.review_tool_outcome(event_id)
