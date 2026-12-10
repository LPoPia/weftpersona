"""Frozen, strong-typed contracts for ViveMind's 5-step cognitive state pipeline.

Zero SQLite/storage imports and zero mutable cross-layer bags.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from sanae_mem.infra.event_fields import InboundMemeMatch as InboundMemeMatch

from ...infra.mood_axes import MoodAxes
from ...infra.contracts import empty_mapping, freeze_mapping

if TYPE_CHECKING:
    from .bridge_recall import BridgeRecallCandidate

TurnScene = Literal[
    "private_maintainer",
    "private_external",
    "managed_group",
    "restricted_public",
    "personal_cron",
    "maintenance_cron",
    "local_operator",
]

VALID_TURN_SCENES: frozenset[TurnScene] = frozenset({
    "private_maintainer",
    "private_external",
    "managed_group",
    "restricted_public",
    "personal_cron",
    "maintenance_cron",
    "local_operator",
})

SettleStatus = Literal["applied", "noop", "skipped", "rejected", "failed"]

VALID_SETTLE_STATUSES: frozenset[SettleStatus] = frozenset({
    "applied",
    "noop",
    "skipped",
    "rejected",
    "failed",
})

SourceActionKind = Literal["video_watch", "source_reply", "manual_turn"]

@dataclass(frozen=True)
class TurnScope:
    """Step-2 verified turn scope passed to Step-3 read, Step-4 render, and Step-5 settle."""

    profile_home: Path
    data_dir: Path
    profile_key: str
    session_id: str
    turn_id: str
    scene: TurnScene
    read_owner_keys: tuple[str, ...] = ()
    write_owner_key: str = ""
    commitment_owner_keys: tuple[str, ...] = ()
    is_maintainer: bool = False
    is_test_isolated: bool = False
    is_delegated_child: bool = False
    durable_native_thread: bool = False
    cron_job_id: str = ""
    cron_execution_id: str = ""
    platform: str = ""
    chat_type: str = ""
    chat_id: str = ""
    thread_id: str = ""
    scope_id: str = ""
    session_key: str = ""
    sender_id: str = ""
    sender_id_alt: str = ""
    message_id: str = ""
    parent_chat_id: str = ""
    reply_to_message_id: str = ""
    occurred_at: str = ""
    inbound_coverage: str = "unknown"
    thread_visibility: str = "unknown"
    is_bot: bool | None = None
    synthetic_reply_thread: bool = False
    profile: str = ""


@dataclass(frozen=True)
class SparkCandidate:
    """Structured distant-memory spark candidate sampled during Step 3 snapshot."""

    spark_id: str
    text: str
    attribution: str = ""
    topic: str = ""
    source_table: str = ""
    source_id: str = ""
    created_at: float = 0.0


@dataclass(frozen=True)
class ImpressionSnapshot:
    """Read-only impression snapshot separating display vs write-owner CAS revision."""

    owner_key: str
    display_revision: int
    write_owner_head_revision: int
    text: str = ""
    baseline: str = ""
    recent: str = ""
    recent_updated_at: float = 0.0
    updated_at: float = 0.0
    speaker: str = ""
    evidence: str = ""
    turn_id: str = ""
    source_context: str = ""
    ordinary_recent: str | None = None
    habit_recent: str = ""


@dataclass(frozen=True)
class MoodSnapshot:
    """Read-only snapshot of visible inner text and authorized axes."""

    revision: int
    text: str
    shared_text: str = ""
    private_text: str = ""
    recent_words: str = ""
    recent_words_at: float | None = None
    axes: MoodAxes = MoodAxes()
    felt_at: float = 0.0
    updated_at: float = 0.0
    processed_at: float | None = None
    source: str = ""
    thought_source: str = ""
    turn_id: str = ""
    owner_key: str = ""
    text_kind: str = "legacy"
    last_spark_at: float = 0.0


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
class StateRenderContext:
    """Display options captured by the caller before pure render."""

    is_maintainer: bool = False
    partner_name: str = ""
    partner_role: str = ""
    sender_label: str = ""
    include_impression: bool = True


@dataclass(frozen=True)
class RenderedBlock:
    """Pure display text emitted by a state slot."""

    slot_name: str
    tier: Literal["tier0", "tier2"]
    section: Literal["world", "inner", "system"]
    content: str
    ephemeral: bool = True
    order: int = 0


@dataclass(frozen=True)
class PublicAftertasteView:
    turn_id: str
    delivered_at: float
    text: str
    faded: bool


FreeThinkMode = Literal["quiet", "explore", "wander"]


@dataclass(frozen=True)
class FreeThinkMaterial:
    ref: str
    excerpt: str
    kind: Literal["finding", "media", "daily", "personal"] = "finding"
    label: str = ""


@dataclass(frozen=True)
class FreeThinkSettlement:
    mode: FreeThinkMode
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
    inbound_image_record_ids: tuple[int, ...] = ()
    inbound_image_asset_ids: tuple[str, ...] = ()
    available_sticker_titles: tuple[str, ...] = ()
    spark: SparkCandidate | None = None
    displayed_spark_id: str = ""
    captured_at: float = 0.0
    snapshot_unavailable: bool = False
    free_think_mode: FreeThinkMode | None = None
    free_think_familiar: tuple[FreeThinkMaterial, ...] = ()
    public_aftertaste: PublicAftertasteView | None = None
    private_cue: PrivateCue | None = None
    bridge_recall: BridgeRecallCandidate | None = None
    low_energy: bool = False


@dataclass(frozen=True)
class ChatDeliveryCompletion:
    """Verified platform chat delivery completion credential from Step 4."""

    profile_home: Path
    session_id: str
    turn_id: str
    platform: str
    chat_type: str
    chat_id: str
    sender_id: str
    user_message: str
    assistant_response: str
    delivered_at: float
    sender_id_alt: str = ""
    message_id: str = ""
    incoming_message_id: str = ""
    scope_id: str = ""
    session_key: str = ""
    thread_id: str = ""
    parent_chat_id: str = ""
    thread_visibility: str = ""
    occurred_at: str = ""
    reply_to_message_id: str = ""
    inbound_coverage: str = ""
    synthetic_reply_thread: bool = False
    is_bot: bool | None = None
    profile: str = ""
    has_native_image: bool = False
    user_message_authored: bool = False
    delivered_text: str = ""
    transcript: tuple[Mapping[str, object], ...] = ()
    inbound_memes: tuple[InboundMemeMatch, ...] = ()
    kind: Literal["chat_delivery"] = "chat_delivery"
    authored_user_message: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "transcript", tuple(freeze_mapping(row) for row in self.transcript))


@dataclass(frozen=True)
class CronRunCompletion:
    """Verified cron execution completion credential from Step 4."""

    profile_home: Path
    job_id: str
    job_name: str
    execution_id: str
    session_id: str
    status: str
    delivery_outcome: str
    final_response: str = ""
    error: str = ""
    finished_at: str = ""
    activity_class: str = ""
    job_spec: Mapping[str, object] = field(default_factory=empty_mapping)
    free_think: FreeThinkSettlement | None = None
    kind: Literal["cron_run"] = "cron_run"

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_spec", freeze_mapping(self.job_spec))


@dataclass(frozen=True)
class SourceActionCompletion:
    """Verified source-plugin action completion credential (watch, reply, manual_turn)."""

    profile_home: Path
    action_kind: SourceActionKind
    session_id: str
    turn_id: str
    platform: str = ""
    receipt_id: str = ""
    owner_key: str = ""
    visibility: str = ""
    target_id: str = ""
    summary: str = ""
    occurred_at: float = 0.0
    metadata: Mapping[str, object] = field(default_factory=empty_mapping)
    kind: Literal["source_action"] = "source_action"

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))


@dataclass(frozen=True)
class PublicMoodUpdate:
    turn_id: str
    delivered_at: float
    mood: str
    tension: str


TurnCompletion = ChatDeliveryCompletion | CronRunCompletion | SourceActionCompletion


@dataclass(frozen=True)
class SlotSettleOutcome:
    """Isolated Step-5 settlement result for one StateSlot."""

    slot_name: str
    status: SettleStatus
    revision: int | None = None
    error_code: str = ""
    detail: str = ""
    partial_write: bool = False


class StateSlot(Protocol):
    """Unified contract implemented by each cognitive state slot."""

    @property
    def slot_name(self) -> str: ...

    @property
    def readable_scenes(self) -> frozenset[TurnScene]: ...

    @property
    def settleable_scenes(self) -> frozenset[TurnScene]: ...

    def collect(self, scope: TurnScope, snapshot: TurnStateSnapshot) -> TurnStateSnapshot: ...

    def render(
        self, snapshot: TurnStateSnapshot, view: StateRenderContext, /,
    ) -> tuple[RenderedBlock, ...]: ...

    def settle(
        self,
        scope: TurnScope,
        snapshot: TurnStateSnapshot,
        completion: TurnCompletion,
        extracted: Mapping[str, object],
    ) -> SlotSettleOutcome: ...
