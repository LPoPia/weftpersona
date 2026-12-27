"""Frozen, strong-typed contracts for ViveMind's 5-step cognitive state pipeline.

Zero SQLite/storage imports and zero mutable cross-layer bags.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from sanae_mem.infra.event_fields import InboundMemeMatch as InboundMemeMatch
from sanae_mem.infra.turn_scope import (
    TurnScene as TurnScene,
)
from sanae_mem.infra.turn_scope import (
    TurnScope as TurnScope,
)

from ...infra.contracts import Impression
from ...infra.mood_axes import MoodAxes

if TYPE_CHECKING:
    from hermes_host_contracts import DeliveryReceipt

    from .bridge_recall import BridgeRecallCandidate


@dataclass(frozen=True)
class SparkCandidate:
    """Structured distant-memory spark candidate sampled during Step 3 snapshot."""

    spark_id: str
    text: str


@dataclass(frozen=True)
class ImpressionSnapshot:
    """Read-only impression snapshot separating display vs write-owner CAS revision."""

    owner_key: str
    write_owner_head_revision: int
    record: Impression
    ordinary_recent: str | None = None
    habit_recent: str = ""


@dataclass(frozen=True)
class MoodSnapshot:
    """Read-only snapshot of visible inner text and authorized axes."""

    revision: int
    text: str
    axes: MoodAxes = MoodAxes()
    processed_at: float | None = None


@dataclass(frozen=True)
class CuriosityThreadItem:
    """Structured curiosity thread item for Step-3 snapshot and Step-5 settlement."""

    thread_id: str
    version: int
    text: str
    opened_on: str = ""
    expires_on: str = ""
    status: str = "open"


@dataclass(frozen=True)
class PublicAftertasteView:
    turn_id: str
    delivered_at: float
    text: str
    faded: bool


@dataclass(frozen=True)
class FreeThinkMaterial:
    ref: str
    excerpt: str
    kind: Literal["finding", "media", "daily", "personal"] = "finding"
    label: str = ""
    experience_id: int | None = None


@dataclass(frozen=True)
class FreeThinkSettlement:
    silent: bool
    findings: tuple[FreeThinkMaterial, ...]
    familiar: tuple[FreeThinkMaterial, ...]


@dataclass(frozen=True)
class PrivateCue:
    kind: Literal["note", "commitment"]
    entry_id: int
    version: int
    owner_key: str
    text: str
    topics: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnStateSnapshot:
    """Immutable per-turn read-only snapshot collected once at Step 3."""

    scope: TurnScope
    mood: MoodSnapshot | None = None
    impression: ImpressionSnapshot | None = None
    recent_activities: tuple[str, ...] = ()
    self_utterances: tuple[str, ...] = ()
    image_status: str = ""
    pending_commitments: tuple[str, ...] = ()
    maintainer_daily_facts: tuple[str, ...] = ()
    curiosity_threads: tuple[CuriosityThreadItem, ...] = ()
    previous_session_tail: str = ""
    recalled_events_text: str = ""
    recalled_event_ids: tuple[int, ...] = ()
    recall_via: str = ""
    gap_continuation: bool = False
    inbound_memes: tuple[InboundMemeMatch, ...] = ()
    spark: SparkCandidate | None = None
    captured_at: float = 0.0
    snapshot_unavailable: bool = False
    free_think_familiar: tuple[FreeThinkMaterial, ...] = ()
    public_aftertaste: PublicAftertasteView | None = None
    private_cue: PrivateCue | None = None
    bridge_recall: BridgeRecallCandidate | None = None


@dataclass(frozen=True)
class ChatDeliveryCompletion:
    """Native confirmed delivery and the memory facts used to settle its turn."""

    profile_home: Path
    receipt: DeliveryReceipt
    plugin_user_context: str = ""
    self_initiated: bool = False

    @property
    def authored_user_message(self) -> str | None:
        if self.self_initiated:
            return None
        text = getattr(self.receipt, "authored_user_message", None)
        return text if isinstance(text, str) else None


@dataclass(frozen=True)
class CronRunCompletion:
    """A completed personal run and any outbound text verified for this occurrence."""

    confirmed_outbound: str
    free_think: FreeThinkSettlement | None
    interrupts_quiet: bool = True


@dataclass(frozen=True)
class PublicMoodUpdate:
    turn_id: str
    delivered_at: float
    mood: str
    tension: str


TurnCompletion = ChatDeliveryCompletion | CronRunCompletion


@dataclass(frozen=True)
class MoodWrite:
    written: bool = False
    error_code: str = ""
    rejected: bool = False
