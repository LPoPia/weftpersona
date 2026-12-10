"""PartnerDailyStateSlot: Layer-3A state slot for maintainer daily facts & constraints."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from ...governance.prompt_presenter import render_partner_daily_block
from .contracts import (
    ChatDeliveryCompletion,
    RenderedBlock,
    SlotSettleOutcome,
    StateRenderContext,
    TurnCompletion,
    TurnScene,
    TurnScope,
    TurnStateSnapshot,
)

if TYPE_CHECKING:
    from ...infra.status_store import StatusStore
    from ..daily_context import DailyContext

logger = logging.getLogger(__name__)

_READABLE_SCENES: frozenset[TurnScene] = frozenset({"private_maintainer"})
_SETTLEABLE_SCENES: frozenset[TurnScene] = frozenset({"private_maintainer"})


class PartnerDailySlot:
    """StateSlot managing maintainer-only daily facts and constraints."""

    def __init__(self, daily_context: DailyContext, status: StatusStore) -> None:
        self._daily = daily_context
        self._status = status

    @property
    def slot_name(self) -> str:
        return "partner_daily"

    @property
    def readable_scenes(self) -> frozenset[TurnScene]:
        return _READABLE_SCENES

    @property
    def settleable_scenes(self) -> frozenset[TurnScene]:
        return _SETTLEABLE_SCENES

    def collect(self, scope: TurnScope, snapshot: TurnStateSnapshot) -> TurnStateSnapshot:
        if scope.scene not in _READABLE_SCENES or not scope.is_maintainer:
            return snapshot
        try:
            raw = self._daily.render_maintainer_daily_facts().strip()
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: partner_daily slot collect failed (%s)", type(exc).__name__)
            raw = ""
        return replace(snapshot, maintainer_daily_facts=(raw,) if raw else ())

    def render(
        self, snapshot: TurnStateSnapshot, view: StateRenderContext,
    ) -> tuple[RenderedBlock, ...]:
        scope = snapshot.scope
        if scope.scene not in _READABLE_SCENES:
            return ()
        if not view.is_maintainer:
            return ()
        display_name = view.partner_name or view.sender_label or view.partner_role
        content = render_partner_daily_block(snapshot.maintainer_daily_facts, display_name)
        if not content:
            return ()
        return (RenderedBlock(self.slot_name, "tier2", "world", content, order=40),)

    def settle(
        self,
        scope: TurnScope,
        snapshot: TurnStateSnapshot,
        completion: TurnCompletion,
        extracted: Mapping[str, object],
    ) -> SlotSettleOutcome:
        if scope.scene not in _SETTLEABLE_SCENES or not scope.is_maintainer:
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="skipped",
                detail="scene_not_settleable",
            )
        if not isinstance(completion, ChatDeliveryCompletion):
            return SlotSettleOutcome(self.slot_name, "skipped", detail="daily_skipped")
        raw_context = extracted.get("_plugin_user_context")
        daily = self._daily.record_completed_turn_result(
            completion.session_id,
            completion.assistant_response,
            completion.transcript,
            sender_id=completion.sender_id,
            platform=completion.platform,
            user_message=completion.user_message,
            turn_id=completion.turn_id,
            plugin_user_context=raw_context if isinstance(raw_context, str) else "",
            inbound_memes=completion.inbound_memes,
            delivered_at=completion.delivered_at,
            authored_user_message=completion.authored_user_message,
        )
        detail = "daily_failed" if daily.error else ("" if daily.recorded else "daily_noop")
        if daily.error or daily.checked:
            self._status.write_maintenance(
                "daily_context",
                ok=not daily.error,
                stage=detail or "daily_recorded",
                error=daily.error,
                track_recovery=True,
            )
        if daily.error:
            return SlotSettleOutcome(
                self.slot_name, "rejected" if daily.error == "identity_rejected" else "failed",
                error_code=daily.error, detail=detail, partial_write=daily.recorded,
            )
        return SlotSettleOutcome(
            self.slot_name, "applied" if daily.recorded else "noop", detail=detail,
        )
