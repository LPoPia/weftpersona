"""Strong-typed contracts for ViveMind's single-turn cognitive state pipeline."""

from __future__ import annotations

from sanae_mem.cognitive.inner_state import InnerStatePersona
from sanae_mem.cognitive.state.activity_slot import ActivitySlot
from sanae_mem.cognitive.state.commitment_slot import CommitmentSlot
from sanae_mem.cognitive.state.contracts import (
    ChatDeliveryCompletion,
    CronRunCompletion,
    CuriosityThreadItem,
    ImpressionSnapshot,
    InboundMemeMatch,
    MoodSnapshot,
    RenderedBlock,
    SettleStatus,
    SlotSettleOutcome,
    SourceActionCompletion,
    SourceActionKind,
    SparkCandidate,
    StateRenderContext,
    StateSlot,
    TurnCompletion,
    TurnScene,
    TurnScope,
    TurnStateSnapshot,
    VALID_SETTLE_STATUSES,
    VALID_TURN_SCENES,
)
from sanae_mem.cognitive.state.curiosity_slot import CuriositySlot, CuriositySlotDependencies
from sanae_mem.cognitive.state.hub import StateHub, StateHubSettleResult
from sanae_mem.cognitive.state.impression_slot import ImpressionSlot, ImpressionSlotDependencies
from sanae_mem.cognitive.state.mood_slot import (
    MoodSlot,
    MoodSlotDependencies,
)
from sanae_mem.cognitive.state.partner_daily_slot import (
    PartnerDailySlot,
)

__all__ = [
    "ActivitySlot",
    "ChatDeliveryCompletion",
    "CommitmentSlot",
    "CronRunCompletion",
    "CuriositySlot",
    "CuriositySlotDependencies",
    "CuriosityThreadItem",
    "ImpressionSlot",
    "ImpressionSlotDependencies",
    "ImpressionSnapshot",
    "InboundMemeMatch",
    "InnerStatePersona",
    "MoodSlot",
    "MoodSlotDependencies",
    "MoodSnapshot",
    "PartnerDailySlot",
    "RenderedBlock",
    "SettleStatus",
    "SlotSettleOutcome",
    "SourceActionCompletion",
    "SourceActionKind",
    "SparkCandidate",
    "StateHub",
    "StateHubSettleResult",
    "StateRenderContext",
    "StateSlot",
    "TurnCompletion",
    "TurnScene",
    "TurnScope",
    "TurnStateSnapshot",
    "VALID_SETTLE_STATUSES",
    "VALID_TURN_SCENES",
]
