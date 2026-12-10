"""CommitmentStateSlot: Layer-3A state slot for pending commitments."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from ...governance.prompt_presenter import render_commitment_block
from ..daily_inputs import delivered_user_input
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
    from ...domains.commitments import Commitments

logger = logging.getLogger(__name__)

_READABLE_SCENES: frozenset[TurnScene] = frozenset({
    "private_maintainer",
    "private_external",
    "managed_group",
    "personal_cron",
})
_SETTLEABLE_SCENES: frozenset[TurnScene] = frozenset({
    "private_maintainer",
    "private_external",
    "managed_group",
})


class CommitmentSlot:
    """StateSlot managing pending commitments collect, render, and settle delegation."""

    def __init__(self, commitments: Commitments) -> None:
        self._commitments = commitments

    @property
    def slot_name(self) -> str:
        return "commitment"

    @property
    def readable_scenes(self) -> frozenset[TurnScene]:
        return _READABLE_SCENES

    @property
    def settleable_scenes(self) -> frozenset[TurnScene]:
        return _SETTLEABLE_SCENES

    def collect(
        self, scope: TurnScope, snapshot: TurnStateSnapshot, *, authored_user_message: str = "",
    ) -> TurnStateSnapshot:
        if scope.scene not in _READABLE_SCENES or not scope.write_owner_key:
            return snapshot
        try:
            raw = self._commitments.render_pending_commitments(
                scope.write_owner_key, authored_user_message=authored_user_message,
                platform=scope.platform, is_maintainer=scope.is_maintainer,
            ).strip()
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: commitment slot collect failed (%s)", type(exc).__name__)
            raw = ""
        return replace(snapshot, pending_commitments=(raw,) if raw else ())

    def render(
        self, snapshot: TurnStateSnapshot, _view: StateRenderContext,
    ) -> tuple[RenderedBlock, ...]:
        scope = snapshot.scope
        if scope.scene not in _READABLE_SCENES:
            return ()
        content = render_commitment_block(snapshot.pending_commitments, group=scope.scene == "managed_group")
        if not content:
            return ()
        return (RenderedBlock(self.slot_name, "tier2", "world", content, order=30),)

    def settle(
        self,
        scope: TurnScope,
        snapshot: TurnStateSnapshot,
        completion: TurnCompletion,
        extracted: Mapping[str, object],
    ) -> SlotSettleOutcome:
        if scope.scene not in _SETTLEABLE_SCENES:
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="skipped",
                detail="scene_not_settleable",
            )
        if not isinstance(completion, ChatDeliveryCompletion):
            return SlotSettleOutcome(self.slot_name, "skipped", detail="non_chat_completion")
        raw_clean = extracted.get("_clean_user_text")
        if isinstance(raw_clean, str):
            user_text = raw_clean
        else:
            user_text, _ = delivered_user_input(
                completion.user_message,
                has_native_image=completion.has_native_image,
            )
        raw_tools = extracted.get("_tool_results")
        authored_private = completion.authored_user_message if scope.scene != "managed_group" else None
        result = self._commitments.settle_delivered_turn(
            (user_text if authored_private is None else authored_private).strip(),
            completion.assistant_response,
            owner_key=scope.write_owner_key,
            turn_id=completion.turn_id,
            tool_results=raw_tools if isinstance(raw_tools, tuple) else (),
            delivered_at=completion.delivered_at,
            authored_user_message=authored_private,
        )
        return SlotSettleOutcome(
            self.slot_name,
            "failed" if result.error else ("rejected" if result.rejected else "applied"),
            error_code=result.error or ("commitments_not_updated" if result.rejected else ""),
        )
