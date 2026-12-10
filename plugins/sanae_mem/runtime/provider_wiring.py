from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
import sqlite3
import threading
import time
from typing import TYPE_CHECKING, Any, Mapping

from sanae_mem.governance.runtime_registry import (
    reconcile_registered_schedule,
    resolve_active_provider,
)

from ..cognitive.association import Association, AssociationDependencies
from ..cognitive.daily_context import DailyBinding, DailyContext
from ..cognitive.daily_inputs import delivered_user_input
from ..infra.event_fields import _without_known_meme_notes
from sanae_mem.infra.auxiliary import configured_decision_engine
from sanae_mem.infra.decision_client import decision_config_from_mapping
from ..cognitive.daily_state import DailyState
from ..cognitive.inner_state import InnerStatePersona, InnerStateService
from ..storage.inner_state_store import InnerStateTarget
from ..storage.sqlite_facade import SqliteFacade
from ..cognitive.inner_wiring import InnerWiring
from sanae_mem.cognitive.state.mood_slot import MoodSlot, MoodSlotDependencies
from ..cognitive.nightly_journal import NightlyJournal, NightlyJournalTarget
from sanae_mem.cognitive.state.contracts import (
    ImpressionSnapshot,
    TurnScene,
    StateRenderContext,
    TurnScope,
    TurnStateSnapshot,
)
from sanae_mem.cognitive.state.turn_snapshot import (
    CachedTurnSnapshot,
    MemeSourceKey,
    begin_turn_snapshot,
    bind_snapshot_turn,
    effective_snapshot_turn_id,
    get_scoped_turn_snapshot,
    get_turn_snapshot,
    host_meme_notes_for_message,
    invalidate_turn_snapshot,
    on_snapshot_session_switch,
    record_host_meme_notes,
    record_turn_read_failures,
    record_turn_meme_error,
    resolve_settlement_turn_id,
    snapshot_scope_matches,
    update_turn_snapshot,
)
from ..domains.commitments import (
    CommitmentContext,
    CommitmentGroup,
    Commitments,
)
from ..domains import meme_context
from ..domains.memes import MemeRuntime, MemeStore
from sanae_mem.infra.event_fields import InboundMemeMatch
from ..domains.video_memory import VideoMemory, VideoMemoryDependencies
from ..governance.account_binding import owner_decision
from ..governance.association_state import AssociationHookRequest, AssociationState
from ..governance.group_scope import GroupGrant
from ..governance.llm_guard import LlmGuard
from ..governance.memory_axis import MemoryAxis
from ..governance.promotion_review import PromotionReview, PromotionReviewDependencies
from ..governance.prompt_presenter import render_group_turn, render_meme_context_blocks
from ..governance.read_gate import (
    HookRecall,
    ReadGate,
    ReadGateDependencies,
    ReadGateOptions,
    ReadRecallOutcome,
)
from ..governance.resident import ResidentDependencies, ResidentMemory
from ..governance.shared_memory import SHARED_TOPIC_LABEL
from ..governance.source_context import (
    ChatIdentity,
    ChatScope,
    current_chat_scope,
    current_source_record,
    in_public_interaction,
    resolve_chat_identity,
)
from ..governance.source_intake import SourceIntakeContext
from ..infra.chat_scope import is_system_turn
from ..infra.defaults import DEFAULT_PARTNER_ROLE, DEFAULT_PERSONA_NAME
from ..infra.host_bridge import (
    CronExecutionIdentity,
    current_restricted_audience,
    current_turn_envelope,
    current_turn_is_messaging_surface,
    get_hermes_home,
    get_host_runtime_home,
    hermes_home_scope,
    is_delegated_child_turn,
    is_test_isolated_turn,
    load_plugin_config,
    verified_cron_envelope,
)
from ..infra.status_store import StatusStore, defer_read_failures, write_read_failures
from ..infra.textutil import _bool, _candidate_text, event_keywords, _GAP_INJECT_MAX_CHARS
from ..storage.event_maintenance import EventMaintenance
from ..storage.event_store import EventReviewStore, EventStore
from ..storage.retrieval import Retrieval, RetrievalDependencies
from ..storage.storage import Storage
from .group_ingest import GroupDeliveryContext
from ..governance.group_scope import (
    current_group_grant,
    enabled_group_owners,
    group_write_owner,
    is_managed_group_scene,
)
from .ingest import Ingest, IngestDependencies, event_topic
from .lifecycle import Lifecycle
from .private_delivery_settler import PrivateDeliveryRoute
from ..governance.free_think_state import current_personal_cron
from sanae_mem.runtime.manual_maintenance import accept_private_maintenance
from .tool_router import ToolRouter

if TYPE_CHECKING:
    from .provider import SanaeMemProvider

logger = logging.getLogger(__name__)


def live_plugin_config(home: Path, *, defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The bound HOME overrides explicit constructor defaults; missing keys keep those defaults."""
    return {**(defaults or {}), **load_plugin_config(home)}


@dataclass(frozen=True)
class _ProviderSettings:
    read_gate_options: ReadGateOptions
    inject_max_chars: int
    distill_threshold: float
    distill_daily_cap: int
    resident_review_daily_cap: int
    emotion_ttl_days: int
    expiry_review_days: int
    expiring_importance_decay: float
    expiring_importance_floor: float
    chroma_enabled: bool
    chroma_site_packages: str
    persona_name: str
    partner_name: str
    partner_role: str
    partner_pronoun: str


def _parse_provider_settings(config: Mapping[str, Any]) -> _ProviderSettings:
    gate = str(config.get("read_gate", "explicit")).lower()
    inject_max_chars = max(1, min(400, int(config.get("inject_max_chars", 400))))
    partner_name = str(config.get("partner_name") or "").strip()
    pronoun = str(config.get("partner_pronoun") or "他").strip()
    requested = str(config.get("semantic_backend", "chroma")).lower()
    return _ProviderSettings(
        read_gate_options=ReadGateOptions(
            scheduled=gate == "scheduled",
            inject_max_chars=inject_max_chars,
            daily_scheduled_asks=max(0, int(config.get("daily_scheduled_asks", 2))),
            gap_continue=_bool(config.get("gap_continue"), True),
            gap_threshold_hours=max(0.0, float(config.get("gap_threshold_hours", 2))),
            partner_name=partner_name,
        ),
        inject_max_chars=inject_max_chars,
        distill_threshold=max(0.0, min(1.0, float(config.get("distill_threshold", 0.6)))),
        distill_daily_cap=max(0, int(config.get("distill_daily_cap", 2))),
        resident_review_daily_cap=max(0, int(config.get("resident_review_daily_cap", 60))),
        emotion_ttl_days=max(1, int(config.get("emotion_ttl_days", 90))),
        expiry_review_days=max(1, int(config.get("expiry_review_days", 30))),
        expiring_importance_decay=max(
            0.0, min(1.0, float(config.get("expiring_importance_decay", 0.9)))
        ),
        expiring_importance_floor=max(
            0.0, min(1.0, float(config.get("expiring_importance_floor", 0.4)))
        ),
        chroma_enabled=requested != "sqlite",
        chroma_site_packages=str(config.get("chroma_site_packages") or ""),
        persona_name=(
            str(config.get("persona_name") or DEFAULT_PERSONA_NAME).strip()
            or DEFAULT_PERSONA_NAME
        ),
        partner_name=partner_name,
        partner_role=str(config.get("partner_role") or "").strip() or DEFAULT_PARTNER_ROLE,
        partner_pronoun=pronoun if pronoun in {"他", "她"} else "他",
    )


class ProviderScope:
    """Identity and profile state replaced at lifecycle boundaries."""

    def __init__(
        self, sqlite: SqliteFacade, association_state: AssociationState, home: str,
        config: dict[str, Any], *, explicit_config: bool,
    ) -> None:
        self.sqlite = sqlite
        self.association_state = association_state
        self.hermes_home = home
        self.config = config
        self.explicit_config = explicit_config
        self.settings = _parse_provider_settings(config)
        self.session_id = ""
        self.agent_context = "primary"
        self.owner_key = ""
        self.read_owner_keys: tuple[str, ...] = ()
        self.platform = ""
        self.daily_profile_key = ""
        self.daily_owner_key = ""
        self.daily_owner_platform = ""
        self.daily_identity: tuple[str, ...] = ()
        self.maintainer_id = ""
        self.data_dir = self.configured_data_dir()
        self.ingest: Ingest

    def configured_data_dir(self) -> Path:
        configured = self.config.get("data_dir")
        return Path(configured).expanduser() if configured else Path(self.hermes_home) / "sanae-mem"

    def is_cron(self) -> bool:
        return self.agent_context == "cron"

    def home_path(self) -> Path:
        return Path(self.hermes_home)

    def inner_state_target(self) -> InnerStateTarget:
        return self.data_dir.resolve(), self.daily_profile_key

    def inner_persona(self) -> InnerStatePersona:
        return InnerStatePersona(
            self.settings.persona_name,
            self.settings.partner_name,
            self.settings.partner_role,
            self.settings.partner_pronoun,
        )

    def write_owner(self) -> str:
        return self.association_state.write_owner(self.owner_key)

    def association_read_owner(self) -> str:
        return self.association_state.read_owner(self.owner_key)

    def association_read_valid(self) -> bool:
        return self.association_state.validate_read(self.owner_key)

    def resolve_identity(self, chat: ChatScope, *, require_connection: bool = False) -> ChatIdentity:
        with self.sqlite.read_connection(required=require_connection) as conn:
            return resolve_chat_identity(chat, self.config, connection=conn)

    def apply_private_identity(self, scope: ChatScope | None = None) -> None:
        self._apply_private_identity(current_chat_scope() if scope is None else scope)

    def _apply_private_identity(self, current: ChatScope) -> ChatIdentity:
        if self.agent_context != "primary":
            return ChatIdentity()
        self.read_owner_keys = ()
        if current.platform and self.platform and current.platform != self.platform:
            self.owner_key = ""
            return ChatIdentity()
        identity = self.resolve_identity(current)
        self.owner_key = identity.private_owner_key
        self.read_owner_keys = identity.private_read_owner_keys
        return identity

    def _private_identity_matches(self, chat: ChatScope, identity: ChatIdentity) -> bool:
        return bool(
            chat.visibility == "private" and self.platform and chat.platform == self.platform
            and identity.private_owner_key and identity.private_owner_key == self.owner_key
        )

    def _current_private_identity(self) -> ChatIdentity:
        chat = current_chat_scope()
        if chat.visibility != "private" or not self.platform or chat.platform != self.platform:
            return ChatIdentity()
        identity = self.resolve_identity(chat)
        return identity if self._private_identity_matches(chat, identity) else ChatIdentity()

    def private_chat_owner(self) -> str:
        return self._current_private_identity().private_owner_key

    def is_configured_private_owner(self) -> bool:
        return self._current_private_identity().maintainer

    def live_group_config(self) -> dict[str, Any] | None:
        if get_hermes_home().resolve() != Path(self.hermes_home).resolve():
            return None
        return self.runtime_config()

    def group_scope_grant(self) -> GroupGrant | None:
        if self.agent_context != "primary" or self.shadow_enabled():
            return None
        config = self.live_group_config()
        if config is None:
            return None
        with self.sqlite.read_connection() as conn:
            return current_group_grant(config, connection=conn)

    def group_resolution_owners(self) -> tuple[str, ...]:
        grant = self.group_scope_grant()
        return grant.resolution_owners if grant is not None else ()

    def authorized_personal_cron_owner(self, session_id: str = "") -> str:
        if self.agent_context != "cron" or not self.daily_owner_key:
            return ""
        session_id = session_id or self.session_id
        if session_id != self.session_id:
            return ""
        if get_host_runtime_home().resolve() != Path(self.hermes_home).resolve():
            return ""
        active = current_personal_cron(self.runtime_config(), session_id)
        return active.owner_key if active and active.owner_key == self.daily_owner_key else ""

    def authorized_restricted_wake_owner(self, session_id: str = "") -> str:
        if self.agent_context != "cron" or not self.daily_owner_key or self.shadow_enabled():
            return ""
        session_id = session_id or self.session_id
        if not session_id or session_id != self.session_id:
            return ""
        if get_host_runtime_home().resolve() != Path(self.hermes_home).resolve():
            return ""
        if current_chat_scope().visibility not in {"unknown", "local"}:
            return ""
        audience = current_restricted_audience()
        if audience == "no_outbound":
            return self.daily_owner_key if session_id.startswith("vivemind:sleep-note:") else ""
        if audience == "public_clean":
            env = verified_cron_envelope()
            if env is None or (
                not env.verified or env.cancelled or not env.is_runnable
                or env.session_id != session_id or env.bound_owner
            ):
                return ""
            return self.daily_owner_key
        return ""

    def resolve_integration_owner(
        self,
        *,
        home: Path,
        allow_cron: bool,
        write: bool,
        cron: CronExecutionIdentity | None,
        video_watch: bool,
    ) -> str | None:
        if not self.session_id or Path(self.hermes_home).resolve() != home:
            return None
        scope = current_chat_scope()
        priv = self.private_chat_owner() if self.agent_context == "primary" else ""
        if (
            self.agent_context == "primary"
            and scope.visibility == "private"
            and scope.session_id == self.session_id
            and priv
        ):
            expected: str | None = priv
        elif allow_cron and self.agent_context == "cron" and cron is not None:
            if video_watch:
                envelope = verified_cron_envelope()
                if (
                    envelope is None or not envelope.verified or envelope.cancelled or not envelope.is_runnable
                    or envelope.activity_class != "action"
                    or envelope.session_id != self.session_id
                    or (scope.session_id and scope.session_id != envelope.session_id)
                    or (scope.profile and scope.profile != envelope.profile)
                    or not envelope.profile_home or Path(envelope.profile_home).resolve() != home
                    or not envelope.job_id or envelope.job_id != cron.job_id
                    or not envelope.execution_id or envelope.execution_id != cron.execution_id
                    or not envelope.profile or envelope.profile != cron.profile
                ):
                    return None
                return envelope.bound_owner
            expected = None
        else:
            return None
        try:
            owner = self.write_owner() if write else self.association_read_owner()
        except PermissionError:
            return None
        return owner if expected is None or owner == expected else None

    def resolve_private_delivery_route(self) -> PrivateDeliveryRoute:
        if self.agent_context != "primary":
            return PrivateDeliveryRoute(
                is_primary=False,
                owner_key="",
                is_configured_private_owner=False,
            )
        chat = current_chat_scope()
        identity = self._apply_private_identity(chat)
        if not self._private_identity_matches(chat, identity):
            return PrivateDeliveryRoute(
                is_primary=True,
                owner_key="",
                is_configured_private_owner=False,
            )
        return PrivateDeliveryRoute(
            is_primary=True,
            owner_key=identity.private_owner_key,
            is_configured_private_owner=identity.maintainer,
        )

    def group_delivery_context(self) -> GroupDeliveryContext:
        return GroupDeliveryContext(
            grant=self.group_scope_grant(),
            session_id=self.session_id,
            persona_name=self.settings.persona_name,
        )

    def group_scene_active(self) -> bool:
        if self.agent_context != "primary" or self.shadow_enabled():
            return False
        return is_managed_group_scene(current_chat_scope())

    def group_read_owners(self) -> list[str]:
        grant = self.group_scope_grant()
        return list(grant.read_owners) if grant else []

    def group_write_owner_key(self) -> str:
        return group_write_owner(self.group_scope_grant())

    def group_maintenance_owners(self) -> list[str]:
        if self.agent_context != "cron":
            return []
        config = self.live_group_config()
        if config is None:
            return []
        with self.sqlite.read_connection() as conn:
            return list(enabled_group_owners(config, connection=conn))

    def daily_binding(self) -> DailyBinding:
        return DailyBinding(
            session_id=self.session_id,
            agent_context=self.agent_context,
            platform=self.platform,
            owner_key=self.daily_owner_key,
            profile_key=self.daily_profile_key,
            owner_platform=self.daily_owner_platform,
            owner_accounts=self.daily_identity,
        )

    def private_inner_turn_owner(self, session_id: str) -> str:
        scope = current_chat_scope()
        if (
            self.shadow_enabled()
            or self.agent_context != "primary"
            or session_id != scope.session_id
            or session_id != self.session_id
        ):
            return ""
        return self.private_chat_owner()

    def commitment_context(self) -> CommitmentContext:
        raw_config = self.config.get("memory_identity")
        configured_ids = (
            tuple(str(raw_config.get(key) or "").strip() for key in ("user_id", "user_id_alt"))
            if isinstance(raw_config, dict) else ()
        )
        return CommitmentContext(
            home=Path(self.hermes_home),
            session_id=self.session_id,
            platform=self.platform,
            partner_name=self.settings.partner_name,
            persona_name=self.settings.persona_name,
            identity_tokens=(
                self.owner_key,
                self.daily_owner_key,
                self.maintainer_id,
                *self.daily_identity,
                *configured_ids,
            ),
        )

    def commitment_group(self) -> CommitmentGroup:
        active = self.group_scene_active()
        return CommitmentGroup(active=active, grant=self.group_scope_grant() if active else None)

    def record_private_turn_events(
        self, user_text: str, *, current_message: dict[str, object] | None,
        session_id: str, platform: str, author_id: str,
    ) -> tuple[list[int], bool]:
        scope = current_chat_scope()
        identity = self.resolve_identity(scope, require_connection=True)
        if (not identity.private_owner_key or identity.private_owner_key != self.owner_key
                or scope.platform != self.platform):
            return [], False
        return self.ingest.record_private_turn(
            user_text, current_message=current_message, session_id=session_id,
            platform=platform, author_id=author_id, scope=scope, identity=identity,
        )

    def is_grounded_evidence_owner(
        self, profile: str, platform: str, actor: str, scope_id: str, anchor: str,
    ) -> bool:
        with self.sqlite.read_connection() as conn:
            decision = owner_decision(
                profile, platform, actor, "", scope_id,
                config=self.config, connection=conn, anchor=anchor,
            )
        return decision.owner == anchor and not decision.blocked

    def consume_prefetch_recall(self, query: str, session_id: str, public: bool) -> HookRecall:
        return self.association_state.consume_prefetch_hook_recall(
            query, session_id, public, validate_read=self.association_read_valid,
        )

    def inbound_image_exclusions(
        self, session_id: str, turn_id: str,
    ) -> tuple[frozenset[int], frozenset[str]]:
        home = self.home_path()
        chat = current_chat_scope()
        sid = session_id or self.session_id
        native_id = _resolve_turn_id(turn_id)
        effective_id = effective_snapshot_turn_id(home, sid, native_id)
        scope = chat_snapshot_scope(self, home, sid, effective_id, chat)
        cached = get_scoped_turn_snapshot(scope)
        source = _meme_source_key(home, self.data_dir / "sanae.db", chat, sid, native_id)
        if cached is None or cached.meme_source_key != source:
            return frozenset(), frozenset()
        return (
            frozenset(cached.snapshot.inbound_image_record_ids),
            frozenset(cached.snapshot.inbound_image_asset_ids),
        )


    def runtime_config(self, home: Path | None = None) -> dict[str, Any]:
        return live_plugin_config(
            Path(self.hermes_home) if home is None else home,
            defaults=self.config if self.explicit_config else None,
        )

    def shadow_enabled(self) -> bool:
        return _bool(self.runtime_config().get("shadow"), False)


def refresh_provider_config(provider: SanaeMemProvider, new_config: Mapping[str, Any]) -> None:
    provider.scope.config.clear()
    provider.scope.config.update(new_config)
    settings = _parse_provider_settings(provider.scope.config)
    provider.scope.settings = settings
    provider.storage.reconfigure(
        chroma_enabled=settings.chroma_enabled,
        chroma_site_packages=settings.chroma_site_packages,
    )
    provider.ingest.reconfigure(emotion_ttl_days=settings.emotion_ttl_days)
    provider.daily_context.reconfigure(
        config=provider.scope.config,
        persona_name=settings.persona_name,
    )
    provider.read_gate.reconfigure(settings.read_gate_options)


def refresh_provider_decision(provider: SanaeMemProvider) -> None:
    """Bind decision traffic and status to the provider's current home/configuration."""
    decision_config = decision_config_from_mapping(provider.scope.config)
    engine = (
        configured_decision_engine(decision_config, data_dir=provider.scope.data_dir)
        if decision_config is not None else None
    )
    confidence_floor = decision_config.confidence_floor if decision_config is not None else 0.55
    provider.decision_engine = engine
    provider.decision_confidence_floor = confidence_floor
    provider.association.reconfigure_decision_engine(engine, confidence_floor=confidence_floor)
    provider.inner_wiring.reconfigure_decision_engine(
        engine,
        confidence_floor=confidence_floor,
    )


_NON_TEXT_PART_TYPES = frozenset({"image", "image_url", "input_image", "audio", "input_audio"})
_TEXT_KEYS = ("text", "content", "input_text", "output_text", "summary_text")


def _message_part_text(part: Any) -> str:
    if isinstance(part, str):
        return part
    if isinstance(part, Mapping):
        part_type = str(part.get("type") or "").strip().lower()
        if part_type in _NON_TEXT_PART_TYPES:
            return ""
        for key in _TEXT_KEYS:
            text = part.get(key)
            if isinstance(text, str) and text:
                return text
    return ""


def association_query_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return _message_part_text(value).strip()
    if isinstance(value, list):
        # Match host flatten_message_text: skip empty chunks and accept plain string parts.
        chunks = [text for part in value if (text := _message_part_text(part))]
        return "\n".join(chunks).strip()
    return ""


def build_source_intake_context(provider: SanaeMemProvider) -> SourceIntakeContext:
    return SourceIntakeContext(
        session_id=provider.scope.session_id,
        agent_context=provider.scope.agent_context,
        shadow=provider.scope.shadow_enabled(),
        daily_owner_key=provider.scope.daily_owner_key,
        daily_owner_platform=provider.scope.daily_owner_platform,
        daily_profile_key=provider.scope.daily_profile_key,
        private_chat_owner=provider.scope.private_chat_owner(),
        is_configured_private_owner=provider.scope.is_configured_private_owner(),
        open_daily_entry=provider.daily_state.open_daily_entry,
    )


def _meme_source_key(
    home: Path, database: Path, chat: ChatScope, session_id: str, turn_id: str,
) -> MemeSourceKey | None:
    session = chat.session_key or chat.session_id or session_id
    if not session:
        return None
    return (home.resolve(), database.resolve(), session, chat.visibility,
            chat.owner or chat.actor, chat.message_id or turn_id)


def known_inbound_images(paths: list[str]) -> dict[str, str]:
    """Resolve exact known images without opening a writable store or invoking a model."""
    config = load_plugin_config()
    if in_public_interaction() or _bool(config.get("shadow"), False):
        return {}
    root = Path(config.get("data_dir") or get_hermes_home() / "sanae-mem").expanduser()
    scope = current_chat_scope()
    if scope.visibility == "private":
        identity = resolve_chat_identity(scope, config)
        owner_key = identity.private_owner_key
        read_owners = identity.private_read_owner_keys
        allow_legacy_blank = bool(identity.maintainer and owner_key)
    else:
        owner_key = ""
        read_owners = ()
        allow_legacy_blank = False
    db_path = root / "sanae.db"
    resolved = meme_context.resolve_known_inbound_images(
        paths, db_path, owner_key=owner_key,
        owner_keys=read_owners, allow_legacy_blank_owner=allow_legacy_blank,
    )
    source = _meme_source_key(get_hermes_home(), db_path, scope, scope.session_id, _resolve_turn_id())
    if source is not None:
        notes: dict[str, list[InboundMemeMatch]] = {}
        for hit in resolved.values():
            notes.setdefault(hit.note, []).append(hit.meme)
        record_host_meme_notes(source, {note: tuple(items) for note, items in notes.items()})
    return {path: hit.note for path, hit in resolved.items()}


def _resolve_turn_id(turn_id: str = "") -> str:
    explicit = str(turn_id or "").strip()
    if explicit:
        return explicit
    env = current_turn_envelope()
    if env is None:
        return ""
    return str(env.turn_id or "").strip()


def begin_provider_turn(provider: SanaeMemProvider, *, turn_id: str = "") -> None:
    begin_turn_snapshot(
        Path(provider.scope.hermes_home),
        provider.scope.session_id,
        turn_id=_resolve_turn_id(turn_id),
    )


def reset_provider_snapshots(
    home: Path | str,
    *,
    home_changed: bool = False,
    old_session_id: str = "",
    new_session_id: str = "",
) -> None:
    if home_changed:
        on_snapshot_session_switch(home, old_session_id, "")
    elif old_session_id != new_session_id:
        on_snapshot_session_switch(home, old_session_id, new_session_id)


@contextmanager
def collect_turn_read_failures(scope: TurnScope) -> Iterator[None]:
    with defer_read_failures() as collected:
        yield
    failures = tuple(value for (path, _), value in collected.copy().items() if path == scope.data_dir)
    if failures:
        record_turn_read_failures(scope, failures)


def collect_and_record_turn_memes(
    provider: SanaeMemProvider,
    *,
    home: Path,
    session_id: str,
    turn_id: str,
    user_message: Any,
    authored_message: Any,
    public: bool,
    owner_key: str,
) -> tuple[str, str]:
    effective_tid = effective_snapshot_turn_id(home, session_id, turn_id)
    chat = current_chat_scope()
    turn_scope = chat_snapshot_scope(provider.scope, home, session_id, effective_tid, chat)
    source = _meme_source_key(home, provider.scope.data_dir / "sanae.db", chat, session_id, turn_id)
    cached = get_scoped_turn_snapshot(turn_scope)
    if cached is not None and cached.memes_collected and cached.meme_source_key == source:
        return render_meme_context_blocks(
            cached.snapshot.inbound_memes,
            available_sticker_titles=cached.snapshot.available_sticker_titles,
            suppressed_record_ids=cached.meme_suppressed_ids,
            reminder_items=cached.meme_reminder_items,
            public=public,
            has_owner=bool(owner_key),
        )
    notes = host_meme_notes_for_message(source, meme_context.host_meme_note_lines(user_message)) if source else {}
    with collect_turn_read_failures(turn_scope):
        meme_result = provider.memes.collect_turn_memes(
            authored_message, known_context=user_message, trusted_notes=notes,
        )
    matches = meme_result.matches
    image_record_ids = tuple(dict.fromkeys(
        item.record_id for item in matches if item.is_verified_image and item.record_id > 0
    ))
    image_asset_ids = tuple(dict.fromkeys(
        item.asset_id for item in matches if item.is_verified_image and item.asset_id
    ))
    def publish_memes(entry: CachedTurnSnapshot) -> CachedTurnSnapshot:
        if entry.memes_collected and entry.meme_source_key == source:
            return entry
        return replace(
            entry,
            snapshot=replace(
                entry.snapshot,
                inbound_memes=matches,
                inbound_image_record_ids=image_record_ids,
                inbound_image_asset_ids=image_asset_ids,
                available_sticker_titles=meme_result.available_sticker_titles,
                captured_at=time.time(),
            ),
            memes_collected=True,
            meme_source_key=source,
            meme_reminder_items=meme_result.reminder_items,
            meme_suppressed_ids=meme_result.suppressed_display_ids,
        )

    merged = update_turn_snapshot(turn_scope, merge=publish_memes)
    return render_meme_context_blocks(
        merged.snapshot.inbound_memes,
        available_sticker_titles=merged.snapshot.available_sticker_titles,
        suppressed_record_ids=merged.meme_suppressed_ids,
        reminder_items=merged.meme_reminder_items,
        public=public,
        has_owner=bool(owner_key) and meme_result.private_view,
    )


def chat_snapshot_scope(
    scope: ProviderScope, home: Path, session_id: str, turn_id: str, chat: ChatScope,
) -> TurnScope:
    identity = scope.resolve_identity(chat) if chat.visibility == "private" and chat.session_id == session_id else None
    is_maintainer = bool(identity and identity.private_owner_key and identity.maintainer)
    scene: TurnScene
    if chat.visibility == "private":
        scene = "private_maintainer" if is_maintainer else "private_external"
    elif is_managed_group_scene(chat):
        scene = "managed_group"
    else:
        scene = "local_operator" if chat.visibility == "local" else "restricted_public"
    return TurnScope(
        profile_home=home.resolve(),
        data_dir=scope.data_dir.resolve(),
        profile_key=scope.daily_profile_key,
        session_id=session_id,
        turn_id=turn_id,
        scene=scene,
        read_owner_keys=identity.private_read_owner_keys if identity else (),
        write_owner_key=identity.private_owner_key if identity else "",
        is_maintainer=is_maintainer,
        is_delegated_child=is_delegated_child_turn(),
        platform=chat.platform,
        chat_type=chat.chat_type,
        chat_id=chat.chat_id,
        thread_id=chat.thread_id,
        sender_id=chat.actor,
        sender_id_alt=chat.actor_alt,
    )


def group_turn_context_for_provider(
    provider: SanaeMemProvider,
    query: str,
    *,
    session_id: str = "",
    turn_id: str = "",
    meme_durable: str = "",
    meme_ephemeral: str = "",
) -> str:
    home = Path(provider.scope.hermes_home).resolve()
    sid = str(session_id or provider.scope.session_id)
    effective_tid = effective_snapshot_turn_id(home, sid, turn_id)
    turn_scope = chat_snapshot_scope(provider.scope, home, sid, effective_tid, current_chat_scope())
    cached = get_scoped_turn_snapshot(turn_scope)
    if cached is not None and cached.group_delivered:
        return ""
    with collect_turn_read_failures(turn_scope):
        parts = provider.read_gate.group_snapshot_parts(query, session_id=sid)
    if parts is None:
        return ""
    imp_snap = (
        ImpressionSnapshot(
            owner_key=parts.impression_write_owner,
            display_revision=parts.impression.revision,
            write_owner_head_revision=parts.impression_write_head_revision,
            text=parts.impression.text,
            baseline=parts.impression.baseline,
            recent=parts.impression.recent,
            recent_updated_at=parts.impression.recent_updated_at,
        )
        if parts.impression is not None
        else None
    )
    hub = provider.inner_wiring.state_hub
    mood_snap = hub.mood.collect(turn_scope, TurnStateSnapshot(scope=turn_scope)).mood
    envelope = current_turn_envelope()
    group_sender_name = envelope.sender_name if envelope is not None else ""

    accepted = False

    def publish(entry: CachedTurnSnapshot) -> CachedTurnSnapshot:
        nonlocal accepted
        if entry.group_delivered:
            return entry
        accepted = True
        return replace(
            entry,
            snapshot=replace(
                entry.snapshot,
                mood=mood_snap,
                impression=imp_snap,
                recalled_events_text=parts.recalled_events_text,
                recalled_event_ids=parts.recalled_event_ids,
                pending_commitments=parts.pending_commitments,
                captured_at=time.time(),
            ),
            recall_collected=True,
            group_delivered=True,
            group_sender_name=group_sender_name,
        )

    merged = update_turn_snapshot(turn_scope, merge=publish).snapshot
    if not accepted:
        return ""
    slot_blocks = hub.render_blocks(merged, StateRenderContext())
    return render_group_turn(
        merged, slot_blocks, meme_durable=meme_durable, meme_ephemeral=meme_ephemeral,
    )


def prefetch_for_provider(
    provider: SanaeMemProvider,
    query: str,
    *,
    session_id: str = "",
    scheduled: bool = False,
) -> str:
    home = Path(provider.scope.hermes_home).resolve()
    sid = str(session_id or provider.scope.session_id)
    effective_tid = effective_snapshot_turn_id(home, sid, _resolve_turn_id())
    scope = current_chat_scope()
    turn_scope = chat_snapshot_scope(provider.scope, home, sid, effective_tid, scope)
    cached_before = get_scoped_turn_snapshot(turn_scope)
    if cached_before is not None and cached_before.group_delivered:
        return ""
    if not scheduled and not in_public_interaction() and cached_before is not None and cached_before.recall_collected:
        clean_q = _without_known_meme_notes(query)
        if (
            not provider.scope.shadow_enabled()
            and provider.sqlite.is_open
            and scope.visibility == "private"
            and bool(provider.scope.private_chat_owner())
            and not provider.scope.is_cron()
            and bool(clean_q.strip())
        ):
            provider.scope.consume_prefetch_recall(clean_q, sid, False)
            return ""
    with collect_turn_read_failures(turn_scope):
        outcome = provider.read_gate.prefetch_outcome(
            query,
            check_hook_recall=provider.scope.consume_prefetch_recall,
            session_id=sid,
            scheduled=scheduled,
        )
    if outcome.is_group:
        return group_turn_context_for_provider(provider, query, session_id=sid, turn_id=effective_tid)
    cached_after = get_scoped_turn_snapshot(turn_scope)
    failures = cached_after.read_failures if cached_after is not None else ()
    collected = bool(
        outcome.context
        or outcome.recalled_event_ids
        or outcome.scheduled_attempt
        or outcome.scheduled_ask
        or any(item.component == "association" for item in failures)
    )
    if collected or failures:
        _record_turn_recall(
            turn_scope, query=str(query or ""), outcome=outcome, prefetch=True, collected=collected,
        )
    return outcome.context


def _record_turn_recall(
    scope: TurnScope, *, query: str, outcome: ReadRecallOutcome | None, prefetch: bool = False,
    collected: bool = True,
) -> None:
    def publish(entry: CachedTurnSnapshot) -> CachedTurnSnapshot:
        snapshot = entry.snapshot
        if outcome is not None:
            snapshot = replace(
                snapshot,
                recalled_events_text=outcome.context,
                recalled_event_ids=outcome.recalled_event_ids,
                recall_via=outcome.recall_via,
                gap_continuation=outcome.gap_continuation,
                captured_at=time.time(),
            )
        return replace(
            entry, snapshot=snapshot, recall_collected=entry.recall_collected or collected, query_text=query,
            scheduled_attempt=outcome.scheduled_attempt if prefetch and outcome else entry.scheduled_attempt,
            scheduled_ask=outcome.scheduled_ask if prefetch and outcome else entry.scheduled_ask,
        )

    update_turn_snapshot(scope, merge=publish)


def run_pre_llm_call(provider: SanaeMemProvider, *args: Any, **kwargs: Any) -> dict:
    home = get_hermes_home().resolve()
    if home != Path(provider.scope.hermes_home).resolve():
        return {}
    session_id = str(kwargs.get("session_id") or provider.scope.session_id)
    scope = current_chat_scope()
    if session_id and scope.session_id == session_id and not is_delegated_child_turn():
        reconcile_registered_schedule(home)
    if not provider.scope.shadow_enabled() and (
        not provider.sqlite.is_open or (session_id and provider.scope.session_id != session_id)
    ):
        active = resolve_active_provider(home, session_id) if session_id else None
        if active is not None and active is not provider:
            return active.handle_pre_llm_call(*args, **kwargs)
    provider.scope.apply_private_identity(scope)
    if session_id == provider.scope.session_id and not provider.scope.shadow_enabled():
        turn_id = _resolve_turn_id(str(kwargs.get("turn_id") or ""))
        bind_snapshot_turn(home, session_id, turn_id)
        authored = kwargs.get("authored_user_message")
        if isinstance(authored, str):
            provider.staging_window.capture(
                text=authored, session_id=session_id, turn_id=turn_id, scope=scope,
            )
    if (
        provider.scope.agent_context == "primary"
        and not provider.scope.shadow_enabled()
        and scope.visibility == "public"
    ):
        if scope.session_id and scope.session_id == session_id == provider.scope.session_id:
            authored = _without_known_meme_notes(kwargs.get("user_message"))
            turn_id = str(kwargs.get("turn_id") or "")
            meme_durable, meme_ephemeral = "", ""
            try:
                meme_durable, meme_ephemeral = collect_and_record_turn_memes(
                    provider,
                    home=home,
                    session_id=session_id,
                    turn_id=turn_id,
                    user_message=kwargs.get("user_message"),
                    authored_message=authored,
                    public=True,
                    owner_key="",
                )
            except (sqlite3.Error, OSError) as exc:
                logger.warning(
                    "sanae_mem: group meme context lookup skipped (%s)",
                    type(exc).__name__,
                    exc_info=True,
                )
                err_tid = effective_snapshot_turn_id(home, session_id, turn_id)
                err_scope = chat_snapshot_scope(provider.scope, home, session_id, err_tid, scope)
                record_turn_meme_error(err_scope, type(exc).__name__)
            group_context = group_turn_context_for_provider(
                provider,
                association_query_text(authored),
                session_id=session_id,
                turn_id=turn_id,
                meme_durable=meme_durable,
                meme_ephemeral=meme_ephemeral,
            )
            if group_context:
                return {"context": group_context, "ephemeral": True}
            out: dict[str, str] = {}
            if meme_durable:
                out["context"] = meme_durable
            if meme_ephemeral:
                out["ephemeral_context"] = meme_ephemeral
            return out
        return {}
    priv_owner = provider.scope.private_chat_owner()
    if (
        not priv_owner
        or provider.scope.agent_context != "primary"
        or provider.scope.shadow_enabled()
    ):
        return {}
    authored_message = _without_known_meme_notes(kwargs.get("user_message"))
    query = association_query_text(authored_message)
    turn_id = str(kwargs.get("turn_id") or "")
    effective_tid = effective_snapshot_turn_id(home, session_id, turn_id)
    state = provider.association_state
    request = state.begin_hook_recall(session_id, provider.scope.session_id, query)
    provider.daily_context.check_pre_llm_identity(
        session_id=str(kwargs.get("session_id") or ""),
        platform=str(kwargs.get("platform") or ""),
        sender_id=str(kwargs.get("sender_id") or ""),
    )
    base: dict[str, str] = {}
    if not state.hook_active(request, binding_session_id=provider.scope.session_id):
        return base
    if query:
        session_id = str(kwargs.get("session_id") or provider.scope.session_id)
        effective_tid = effective_snapshot_turn_id(home, session_id, turn_id)
        turn_scope = chat_snapshot_scope(provider.scope, home, session_id, effective_tid, scope)
        cached_pre = get_scoped_turn_snapshot(turn_scope)
        if cached_pre is not None and cached_pre.recall_collected and bool(turn_id):
            recalled_text = cached_pre.snapshot.recalled_events_text
            if recalled_text:
                base["ephemeral_context"] = recalled_text.strip()
        else:
            gap = provider.read_gate.begin_hook_recall(query, session_id)
            explicit = ReadGate.triggers_explicit_past(query)
            with collect_turn_read_failures(turn_scope):
                result = associate_context(
                    provider,
                    query,
                    conversation_history=kwargs.get("conversation_history"),
                    purpose="chat",
                    session_id=session_id,
                    max_chars=_GAP_INJECT_MAX_CHARS if gap else provider.scope.settings.inject_max_chars,
                    gap_continuation=gap,
                    hot_path=True,
                    _hook_request=request,
                )

            def _apply_hook_delivery() -> None:
                delivered = result.get("status") == "ok" and bool(result.get("context"))
                via = "gap" if gap else "explicit_past" if explicit else "chat"
                outcome = ReadRecallOutcome(
                    context=str(result["context"]),
                    recalled_event_ids=ReadGate.extract_recalled_event_ids(result["items"], exclude_shared=True),
                    recall_via=via,
                    gap_continuation=gap,
                ) if delivered else None
                _record_turn_recall(turn_scope, query=query, outcome=outcome)
                if delivered:
                    base["ephemeral_context"] = str(result["context"]).strip()

            if not state.mark_hook_delivered(
                request,
                result,
                binding_session_id=provider.scope.session_id,
                on_deliver=_apply_hook_delivery,
            ):
                return base
    try:
        meme_context, meme_ephemeral = collect_and_record_turn_memes(
            provider,
            home=home,
            session_id=session_id,
            turn_id=turn_id,
            user_message=kwargs.get("user_message"),
            authored_message=authored_message,
            public=False,
            owner_key=priv_owner,
        )
        if meme_context:
            prior = str(base.get("context") or "")
            base["context"] = (prior + "\n\n" + meme_context).strip()
        if meme_ephemeral:
            prior_eph = str(base.get("ephemeral_context") or "")
            base["ephemeral_context"] = (prior_eph + "\n\n" + meme_ephemeral).strip()
    except (sqlite3.Error, OSError) as exc:
        # Step 3 is read-only: log and record fault code in TurnSnapshotCache; Step 5 flushes status.json.
        logger.warning(
            "sanae_mem: meme context lookup skipped (%s)",
            type(exc).__name__,
            exc_info=True,
        )
        err_tid = effective_snapshot_turn_id(home, session_id, turn_id)
        err_scope = chat_snapshot_scope(provider.scope, home, session_id, err_tid, scope)
        record_turn_meme_error(err_scope, type(exc).__name__)
    return base


def sync_provider_turn(
    provider: SanaeMemProvider,
    user_content: str,
    assistant_content: str,
    *,
    session_id: str = "",
    messages: list[dict[str, Any]] | None = None,
    turn_author: dict[str, Any] | None = None,
) -> None:
    if is_test_isolated_turn(session_id or provider.scope.session_id):
        return
    active_session = session_id or provider.scope.session_id
    if current_turn_is_messaging_surface():
        return
    if in_public_interaction() or (
        provider.scope.agent_context == "primary" and not provider.scope.private_chat_owner()
    ):
        return
    if provider.scope.agent_context != "primary" or not provider.sqlite.is_open:
        return
    provider.scope.apply_private_identity()
    if is_system_turn(active_session):
        return
    author = turn_author if isinstance(turn_author, dict) else {}
    if author.get("is_bot"):
        return
    if not str(assistant_content or "").strip():
        return
    current_message = next(
        (msg for msg in reversed(messages or []) if isinstance(msg, dict) and msg.get("role") == "user"),
        None,
    )
    _, touch_resident = provider.scope.record_private_turn_events(
        user_content,
        current_message=current_message,
        session_id=active_session,
        platform=provider.scope.platform,
        author_id=str(author.get("id") or ""),
    )
    if touch_resident:
        provider.resident.update_touch(
            str(user_content or "").strip(),
            assistant_content,
            session_id=active_session,
        )
    home = Path(provider.scope.hermes_home).resolve()
    effective_tid = resolve_settlement_turn_id(
        home,
        active_session,
        env_turn_id=_resolve_turn_id(""),
        query_text=association_query_text(user_content),
    )
    cached_snap = get_turn_snapshot(home, active_session, effective_tid) if effective_tid else None
    if cached_snap is None:
        return
    snapshot = cached_snap.snapshot
    current = chat_snapshot_scope(provider.scope, home, active_session, effective_tid, current_chat_scope())
    if not snapshot_scope_matches(snapshot.scope, current):
        return
    try:
        _settle_cli_recall(provider, active_session, cached_snap)
    finally:
        invalidate_turn_snapshot(home, active_session, effective_tid)


def _settle_cli_recall(
    provider: SanaeMemProvider, active_session: str, cached_snap: CachedTurnSnapshot,
) -> None:
    snapshot = cached_snap.snapshot
    write_read_failures(cached_snap.read_failures, data_dir=snapshot.scope.data_dir, session_id=active_session)
    if cached_snap.meme_context_error:
        provider.status_store.write_maintenance(
            "meme_context",
            ok=False,
            stage="pre_llm_call",
            error=cached_snap.meme_context_error,
        )
    if (
        snapshot.recalled_event_ids or snapshot.gap_continuation
        or cached_snap.scheduled_attempt or cached_snap.scheduled_ask
    ):
        recall_failed = provider.read_gate.settle_delivered_recall(
            event_ids=snapshot.recalled_event_ids,
            via=snapshot.recall_via,
            session_id=active_session,
            gap_continuation=snapshot.gap_continuation,
            scheduled_attempt=cached_snap.scheduled_attempt,
            scheduled_ask=cached_snap.scheduled_ask,
        )
        provider.status_store.write_maintenance(
            "recall_settlement",
            ok=not recall_failed,
            stage="recall_failed" if recall_failed else "recall_settled",
            error=",".join(sorted(recall_failed)),
            track_recovery=True,
        )


def run_provider_nightly_journal(
    provider: SanaeMemProvider,
    *,
    now: datetime | None = None,
    owner_key: str | None = None,
    force: bool = False,
) -> dict:
    # Keep the compatibility argument; history maintenance never bypasses its clock gate.
    del force
    with provider.background_tasks.track() as active:
        if not active:
            return {"ok": False, "reason": "shutdown"}
        target = NightlyJournalTarget(
            home=Path(provider.scope.hermes_home),
            data_dir=provider.scope.data_dir,
            persona_name=provider.scope.settings.persona_name,
            agent_context=provider.scope.agent_context,
        )
        journal = NightlyJournal(
            provider.sqlite,
            target,
            scope=provider.scope,
            trusted_owner=provider.memory_axis.trusted_owner,
            status=provider.status_store,
            curve_base_days=provider.ingest.curve_base_days,
            keywords=event_keywords,
            upsert_vector=provider.storage.upsert_vector,
        )
        with hermes_home_scope(target.home):
            return journal.maintain_history(now=now, owner_key=owner_key)


def associate_context(
    provider: SanaeMemProvider,
    query: str,
    *,
    conversation_history: list[Any] | None = None,
    purpose: str = "chat",
    session_id: str = "",
    max_chars: int | None = None,
    gap_continuation: bool = False,
    hot_path: bool = False,
    _hook_request: AssociationHookRequest | None = None,
) -> dict:
    return provider.association.associate_current_turn(
        query, conversation_history=conversation_history, purpose=purpose, session_id=session_id,
        max_chars=max_chars, gap_continuation=gap_continuation, hot_path=hot_path,
        hook_request=_hook_request,
    )


def wire_provider_components(provider: SanaeMemProvider, lock: threading.RLock) -> None:
    scope = provider.scope
    sqlite = provider.sqlite
    settings = scope.settings
    model = provider.runtime_llm

    from ..governance.staging_store import MemoryStagingStore
    provider.memory_staging_store = MemoryStagingStore(sqlite)
    from sanae_mem.runtime.staging_window import StagingWindow
    provider.staging_window = StagingWindow(
        provider.memory_staging_store, scope, current_chat_scope, current_source_record,
    )

    event_review_store = provider.event_review_store = EventReviewStore(sqlite)
    event_store = provider.event_store = EventStore(sqlite, scope=scope)
    status = provider.status_store = StatusStore(scope)
    storage = provider.storage = Storage(
        sqlite, lock, scope=scope, chroma_enabled=settings.chroma_enabled,
        chroma_site_packages=settings.chroma_site_packages,
    )
    event_maintenance = provider.event_maintenance = EventMaintenance(
        sqlite, scopes=event_store, scope=scope,
        upsert_chroma=storage.upsert_vector, ensure_vectors=storage.ensure_vectors,
    )
    ingest = provider.ingest = scope.ingest = Ingest(sqlite, IngestDependencies(
        scope=scope, events=event_store, maintenance=event_maintenance, storage=storage,
        emotion_ttl_days=settings.emotion_ttl_days, current_model=model, status=status,
    ))
    guard = provider.llm_guard = LlmGuard(scope=scope, current_llm=model, candidate_text=_candidate_text)
    promotion_review = provider.promotion_review = PromotionReview(PromotionReviewDependencies(
        sqlite=sqlite, scope=scope, read_scope_clause=event_store.read_scope_clause,
        event_source_context=event_store.event_source_context, get_event_review=event_review_store.get_event_review,
        put_event_review=event_review_store.put_event_review, guard=guard, status=status,
    ))

    from ..cognitive.public_aftertaste import PublicWatchAftertasteRecorder
    daily_state = provider.daily_state = DailyState(sqlite, scope=scope)
    daily_context = provider.daily_context = DailyContext(
        sqlite, daily_state, config=scope.config, current_binding=scope.daily_binding,
        current_model=model, persona_name=settings.persona_name,
    )
    memory_axis = provider.memory_axis = MemoryAxis(
        sqlite, scope=scope, read_owner_keys=event_store.read_owner_keys_for,
        current_recall_event_ids=scope.association_state.current_recall_event_ids, status=status,
    )
    mood = MoodSlot(MoodSlotDependencies(
        current_persona=scope.inner_persona, status=status, memory_axis=memory_axis,
    ))
    watch_aftertaste = PublicWatchAftertasteRecorder(
        sqlite=sqlite, scope=scope, current_model=model, status=status,
        settle_public_mood=mood.settle_public,
    )
    video_memory = provider.video_memory = VideoMemory(VideoMemoryDependencies(
        sqlite=sqlite, scope=scope, read_owner_keys=event_store.read_owner_keys_for,
        mutate_status=status.mutate, record_curiosity=daily_context.record_video_curiosity,
        record_public_aftertaste=watch_aftertaste.record,
    ))
    retrieval = provider.retrieval = Retrieval(RetrievalDependencies(
        sqlite=sqlite, scope=scope, current_collection=storage.current_collection, events=event_store,
        relative_date=ReadGate.relative_date, shared_topic_label=SHARED_TOPIC_LABEL, keywords=event_keywords,
        display_text=ingest.display_text, delete_events=event_maintenance.delete_events,
        video_memory_items=video_memory.video_memory_items, write_group_event=ingest.write_event,
    ))
    provider.association_state = scope.association_state
    association = provider.association = Association(sqlite, scope.association_state, AssociationDependencies(
        search=retrieval.search, public_search=retrieval.public_search,
        daily_recall=daily_state.list_daily_entries_for_recall, scope=scope, current_model=model,
        read_owner_keys=event_store.read_owner_keys_for, relative_date=ReadGate.relative_date,
        triggers_explicit_past=ReadGate.triggers_explicit_past, is_trivial_message=ReadGate.is_trivial_message,
        is_busy_context=ReadGate.is_busy_context,
    ))
    memes = provider.memes = MemeStore(sqlite, MemeRuntime(scope, event_store.read_owner_keys_for))
    commitments = provider.commitments = Commitments(
        sqlite, current_context=scope.commitment_context, current_group=scope.commitment_group,
        read_owner_keys=event_store.read_owner_keys_for, write_fulfillment=ingest.write_event,
        status=status, current_model=model,
    )
    read_gate = provider.read_gate = ReadGate(sqlite, status, settings.read_gate_options, ReadGateDependencies(
        scope=scope, events=event_store, retrieval=retrieval, commitments=commitments,
        curiosity_threads=daily_context.active_curiosity_threads, association=association,
    ))
    resident = provider.resident = ResidentMemory(ResidentDependencies(
        sqlite=sqlite, scope=scope, is_system_turn=is_system_turn,
        review_user_demotion=guard.review_user_demotion,
        memory_capacity_snapshot=read_gate.memory_capacity_snapshot, status=status,
        topic=event_topic, keywords=event_keywords, upsert_vector=storage.upsert_vector,
    ))
    inner_state = provider.inner_state = InnerStateService(scope.inner_state_target, status)
    inner_wiring = provider.inner_wiring = InnerWiring(
        sqlite, scope=scope, inner_state=inner_state, memory_axis=memory_axis, mood=mood,
        current_model=model, status=status, daily_state=daily_state, daily_context=daily_context, commitments=commitments,
    )
    lifecycle = provider.lifecycle = Lifecycle(
        sqlite, scope=scope, current_model=model, memory_axis=memory_axis, events=event_maintenance,
        promotion_review=promotion_review, storage=storage, resident=resident, read_gate=read_gate, status=status,
    )
    provider.tool_router = ToolRouter(
        sqlite=sqlite, scope=scope, memes=memes, resident=resident, ingest=ingest, retrieval=retrieval,
        lifecycle=lifecycle, promotion_review=promotion_review, read_gate=read_gate, inner_wiring=inner_wiring, status=status,
        append_staged_note=provider.staging_window.append,
        accept_private_maintenance=lambda action, session_id, chat: accept_private_maintenance(
            provider, action, session_id, chat,
        ),
    )
