from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional

from sanae_mem.cognitive.state.contracts import (
    ImpressionSnapshot,
    TurnScope,
    TurnStateSnapshot,
)
from sanae_mem.cognitive.state.turn_snapshot import (
    CachedTurnSnapshot,
    MemeSourceKey,
    get_scoped_turn_snapshot,
    record_turn_meme_error,
    record_turn_read_failures,
    snapshot_scope_matches,
    turn_snapshots,
    update_turn_snapshot,
)
from sanae_mem.governance.runtime_registry import (
    reconcile_registered_schedule,
    register_active_provider,
    resolve_active_provider,
    resolve_home_runtime_llm,
)
from sanae_mem.infra.auxiliary import configured_decision_engine
from sanae_mem.infra.decision_client import decision_config_from_mapping
from sanae_mem.infra.event_fields import InboundMemeMatch

from ..cognitive import turn
from ..cognitive.association import Association
from ..cognitive.daily_context import DailyContext
from ..cognitive.inner_state import InnerStatePersona
from ..config_schema import (
    DEFAULT_PARTNER_ROLE,
    DEFAULT_PERSONA_NAME,
    PROVIDER_CONFIG_SCHEMA,
)
from ..domains.commitments import (
    Commitments,
)
from ..domains.memes import (
    MemeStore,
    host_meme_note_lines,
    inbound_image_asset_ids,
    inbound_image_record_ids,
    resolve_known_inbound_images,
)
from ..domains.video_memory import VideoMemory
from ..governance import turn_authority as authority
from ..governance.account_binding import (
    MemoryIdentity,
    confirm_bindings,
    current_profile,
    owner_decision,
    read_memory_identity,
    read_owners,
)
from ..governance.association_state import AssociationState
from ..governance.group_scope import (
    GroupAccess,
    enabled_group_owners,
    is_managed_group_scene,
    member_impression_read_owners,
)
from ..governance.memory_axis import MemoryAxis
from ..governance.prompt_presenter import render_group_turn
from ..governance.read_gate import ReadGate
from ..governance.resident import ResidentMemory
from ..governance.source_context import (
    ChatIdentity,
    ChatScope,
    current_chat_scope,
    daily_profile_key,
    resolve_chat_identity,
)
from ..governance.staging_review import MemoryStagingStore
from ..infra.chat_scope import chat_scope_for, is_system_turn
from ..infra.decision_client import DecisionEngine
from ..infra.event_fields import _without_known_meme_notes
from ..infra.host_bridge import (
    MemoryProvider,
    RecallStatus,
    current_chat_fields,
    current_turn_envelope,
    get_hermes_home,
    hermes_home_scope,
    load_plugin_config,
)
from ..infra.status_store import StatusStore, defer_read_failures
from ..infra.textutil import (
    _bool,
    hermes_home,
    record_home_resolution,
)
from ..storage.background_tasks import BackgroundTasks
from ..storage.database import SqliteFacade, open_database, open_readonly_database
from ..storage.event_store import EventStore
from ..storage.impression_store import read_impression_snapshot
from .ingest import Ingest
from .lifecycle import Lifecycle
from .private_delivery_settler import settle_confirmed_recall
from .staging_window import (
    append_staged_note,
    capture_authored_turn,
    confirm_staging_delivery,
    queue_staging_review,
)
from .tool_router import dispatch, tool_schemas

logger = logging.getLogger(__name__)


class _ProviderSettings:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.scheduled_recall = (
            str(config.get("read_gate", "explicit")).lower() == "scheduled"
        )
        self.daily_scheduled_asks = max(0, int(config.get("daily_scheduled_asks", 2)))
        self.gap_continue = _bool(config.get("gap_continue"), True)
        self.gap_threshold_hours = max(0.0, float(config.get("gap_threshold_hours", 2)))
        self.inject_max_chars = max(
            1, min(400, int(config.get("inject_max_chars", 400)))
        )
        self.distill_threshold = max(
            0.0, min(1.0, float(config.get("distill_threshold", 0.6)))
        )
        self.distill_daily_cap = max(0, int(config.get("distill_daily_cap", 2)))
        self.resident_review_daily_cap = max(
            0, int(config.get("resident_review_daily_cap", 60))
        )
        self.emotion_ttl_days = max(1, int(config.get("emotion_ttl_days", 90)))
        self.expiry_review_days = max(1, int(config.get("expiry_review_days", 30)))
        self.expiring_importance_decay = max(
            0.0, min(1.0, float(config.get("expiring_importance_decay", 0.9)))
        )
        self.expiring_importance_floor = max(
            0.0, min(1.0, float(config.get("expiring_importance_floor", 0.4)))
        )
        self.chroma_enabled = (
            str(config.get("semantic_backend", "chroma")).lower() != "sqlite"
        )
        self.chroma_site_packages = str(config.get("chroma_site_packages") or "")
        pronoun = str(config.get("partner_pronoun") or "").strip()
        self.persona = InnerStatePersona(
            str(config.get("persona_name") or "").strip() or DEFAULT_PERSONA_NAME,
            str(config.get("partner_name") or "").strip(),
            str(config.get("partner_role") or "").strip() or DEFAULT_PARTNER_ROLE,
            pronoun if pronoun in {"他", "她"} else "他",
        )


class Runtime:
    """Profile resources and the session bound to them."""

    # The host can load the session provider and discovery hooks from separate packages.
    # Bind resolution to the provider's package so its trusted ChatScope type is preserved.
    turn_authority = authority.turn_authority
    capture_staging_turn = staticmethod(capture_authored_turn)
    stage_resident_note = append_staged_note
    confirm_staging_delivery = confirm_staging_delivery
    queue_staging_review = queue_staging_review

    def __init__(
        self, home: Path, config: dict[str, Any], *, explicit_config: bool
    ) -> None:
        self.home = home
        self.config = config
        self.explicit_config = explicit_config
        self._apply_configuration()
        self.session_id = ""
        self.agent_context = "primary"
        self.owner_key = ""
        self.read_owner_keys: tuple[str, ...] = ()
        self.platform = ""
        self.daily_profile_key = ""
        self.daily_owner_key = ""
        self.memory_identity = MemoryIdentity("", "", "", "")
        self._llm: Any = None
        self.sqlite = SqliteFacade()
        self.background_tasks = BackgroundTasks()
        self.association_state = AssociationState()
        self.status_store = StatusStore(self)
        self.event_store = EventStore(self)
        self.memory_staging_store = MemoryStagingStore(self.sqlite)
        self.ingest = Ingest(self)
        self.daily_context = DailyContext(self)
        self.memory_axis = MemoryAxis(
            self.sqlite,
            scope=self,
            read_owner_keys=self.event_store.read_owner_keys_for,
            current_recall_event_ids=self.association_state.current_recall_event_ids,
            status=self.status_store,
        )
        self.video_memory = VideoMemory(self)
        self.association = Association(self)
        self.memes = MemeStore(self)
        self.commitments = Commitments(self)
        self.read_gate = ReadGate(self)
        self.resident = ResidentMemory(self)
        self.lifecycle = Lifecycle(self)

    def configured_data_dir(self) -> Path:
        configured = self.config.get("data_dir")
        return Path(configured).expanduser() if configured else self.home / "sanae-mem"

    def apply_private_identity(
        self,
        current: ChatScope | None = None,
        *,
        config: Mapping[str, Any] | None = None,
    ) -> ChatIdentity:
        current = current_chat_scope() if current is None else current
        if self.agent_context != "primary":
            return ChatIdentity()
        self.read_owner_keys = ()
        if current.platform and self.platform and current.platform != self.platform:
            self.owner_key = ""
            return ChatIdentity()
        identity = authority.resolve_runtime_identity(self, current, config=config)
        self.owner_key = identity.private_owner_key
        self.read_owner_keys = identity.private_read_owner_keys
        return identity

    def private_chat_owner(self) -> str:
        return authority.private_identity(self, current_chat_scope()).private_owner_key

    def is_configured_private_owner(self) -> bool:
        return authority.private_identity(self, current_chat_scope()).maintainer

    def live_group_config(self) -> dict[str, Any] | None:
        if get_hermes_home().resolve() != self.home.resolve():
            return None
        return self.runtime_config()

    def group_access(self, connection: sqlite3.Connection | None = None) -> GroupAccess:
        return authority.group_access(self, current_chat_scope(), connection=connection)

    def group_scene_active(self) -> bool:
        return (
            self.agent_context == "primary"
            and is_managed_group_scene(current_chat_scope())
            and not self.shadow_enabled()
        )

    def group_maintenance_owners(self) -> list[str]:
        if self.agent_context != "cron":
            return []
        config = self.live_group_config()
        if config is None:
            return []
        with self.sqlite.read_connection() as conn:
            return list(enabled_group_owners(config, connection=conn))

    def is_grounded_evidence_owner(
        self,
        profile: str,
        platform: str,
        actor: str,
        scope_id: str,
        anchor: str,
    ) -> bool:
        with self.sqlite.read_connection() as conn:
            decision = owner_decision(
                profile,
                platform,
                actor,
                "",
                scope_id,
                config=self.config,
                connection=conn,
                anchor=anchor,
            )
        return decision.owner == anchor and not decision.blocked

    def inbound_image_exclusions(
        self,
        scope: TurnScope,
        turn_id: str,
    ) -> tuple[frozenset[int], frozenset[str]]:
        native_id = _resolve_turn_id(turn_id)
        if not scope.cron_execution_id:
            scope = replace(
                scope,
                turn_id=turn_snapshots.effective_turn_id(
                    scope.profile_home, scope.session_id, native_id
                ),
            )
        cached = get_scoped_turn_snapshot(scope)
        source = _meme_source_key(
            scope.profile_home,
            scope.data_dir / "sanae.db",
            scope.chat,
            scope.session_id,
            native_id,
        )
        if cached is None or cached.meme_source_key != source:
            return frozenset(), frozenset()
        matches = cached.snapshot.inbound_memes
        return inbound_image_record_ids(matches), inbound_image_asset_ids(matches)

    def runtime_config(
        self, home: Path | None = None, *, live: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """The bound HOME overrides explicit constructor defaults."""
        if live is None:
            live = load_plugin_config(home or self.home)
        return {**self.config, **live} if self.explicit_config else live

    def shadow_enabled(self, *, live: dict[str, Any] | None = None) -> bool:
        return _bool(self.runtime_config(live=live).get("shadow"), False)

    def current_turn_context(
        self,
        *,
        session_id: str = "",
        turn_id: str = "",
        synthetic: bool = False,
        durable_native_thread: bool = False,
        authored_user_message: str | None = None,
        **_: object,
    ) -> str:
        if synthetic or not session_id:
            return ""
        effective = turn_snapshots.effective_turn_id(self.home, session_id, turn_id)
        access = self.turn_authority(
            session_id,
            turn_id=effective,
            durable_native_thread=durable_native_thread,
            refresh_private=True,
        )
        if access.scene != "personal_cron" and turn_id in {"", "system-prompt"}:
            return ""
        return turn.render_current_turn(
            self,
            access,
            authored_user_message=authored_user_message,
        )

    def attach_runtime_llm(self, llm: Any) -> None:
        self._llm = llm

    def runtime_llm(self) -> Any:
        return self._llm

    def open_runtime(
        self,
        home: Path,
        config: dict[str, Any],
        *,
        session_id: str,
        platform: str,
        agent_context: str = "primary",
        read_only: bool = False,
    ) -> AbstractContextManager[Runtime]:
        return open_runtime(
            home,
            config,
            self.runtime_llm(),
            session_id=session_id,
            platform=platform,
            agent_context=agent_context,
            read_only=read_only,
        )

    def is_active_session(self, session_id: str) -> bool:
        return self.sqlite.is_open and self.session_id == session_id

    def close_profile(self) -> None:
        try:
            self.sqlite.close()
        finally:
            self.event_store.close()

    def shutdown(self) -> None:
        self.background_tasks.seal_and_wait()
        self.close_profile()

    def bind_session(
        self,
        session_id: str,
        *,
        platform: str,
        agent_context: str,
        read_only: bool,
        requested_home: str | None = None,
    ) -> bool:
        self.__dict__.pop("decision_engine", None)
        self.session_id = str(session_id or "")
        self.agent_context = agent_context
        self.platform = platform.lower()
        fields = current_chat_fields()
        scope = chat_scope_for(fields)
        self.owner_key = ""
        self.read_owner_keys = ()
        self.association_state.switch_session()
        identity = self.memory_identity = read_memory_identity(self.config, os.environ)
        self.daily_owner_key = identity.owner_key
        self.daily_profile_key = daily_profile_key(self.home)
        restricted_wake = self.agent_context == "cron" and authority.restricted_wake(
            fields
        )
        if self.agent_context == "cron":
            access = self.turn_authority(fields=fields)
            if (
                access.scene == "personal_cron"
                and access.read_only_search == restricted_wake
            ):
                self.owner_key = access.scope.write_owner_key
        read_only = read_only or restricted_wake
        if not read_only:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        path = self.data_dir / "sanae.db"
        if read_only:
            conn = open_readonly_database(path)
            self.sqlite.attach(conn, db_path=path if path.is_file() else None)
        else:
            conn = open_database(path, archive_dir=self.home / "memory-archive")
            self.sqlite.attach(conn, db_path=path)
        active_profile = current_profile(self.home, scope)
        if not read_only:
            with self.sqlite.transaction() as connection:
                confirm_bindings(connection, self.config, profile=active_profile)
        self.apply_private_identity(scope)
        if self.agent_context == "cron" and self.owner_key:
            self.read_owner_keys = self.sqlite.read(
                lambda conn: read_owners(
                    self.owner_key,
                    config=self.config,
                    connection=conn,
                    profile=active_profile,
                )
            )
        if not read_only:
            record_home_resolution(requested_home, self.home, log_dir=self.data_dir)
        return restricted_wake

    def _apply_configuration(self) -> None:
        self.settings = _ProviderSettings(self.config)
        self.data_dir = self.configured_data_dir()
        self._decision_config = decision_config_from_mapping(self.config)
        self.decision_confidence_floor = (
            self._decision_config.confidence_floor if self._decision_config else 0.55
        )

    @cached_property
    def decision_engine(self) -> DecisionEngine | None:
        config = self._decision_config
        return (
            configured_decision_engine(config, data_dir=self.data_dir)
            if config
            else None
        )


_NON_TEXT_PART_TYPES = frozenset(
    {"image", "image_url", "input_image", "audio", "input_audio"}
)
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


def _meme_source_key(
    home: Path,
    database: Path,
    chat: ChatScope,
    session_id: str,
    turn_id: str,
) -> MemeSourceKey | None:
    session = chat.session_key or chat.session_id or session_id
    if not session:
        return None
    return (
        home.resolve(),
        database.resolve(),
        session,
        chat.visibility,
        chat.owner or chat.actor,
        chat.message_id or turn_id,
    )


def known_inbound_images(paths: list[str]) -> dict[str, str]:
    """Resolve exact known images without opening a writable store or invoking a model."""
    home = get_hermes_home()
    config = load_plugin_config(home)
    scope = current_chat_scope()
    if scope.visibility in {"unknown", "public"} or _bool(config.get("shadow"), False):
        return {}
    root = Path(config.get("data_dir") or home / "sanae-mem").expanduser()
    identity = (
        resolve_chat_identity(scope, config)
        if scope.visibility == "private"
        else ChatIdentity()
    )
    db_path = root / "sanae.db"
    resolved = resolve_known_inbound_images(
        paths,
        db_path,
        owner_key=identity.private_owner_key,
        owner_keys=identity.private_read_owner_keys,
        allow_legacy_blank_owner=bool(
            identity.maintainer and identity.private_owner_key
        ),
    )
    source = _meme_source_key(
        home, db_path, scope, scope.session_id, _resolve_turn_id()
    )
    if source is not None:
        notes: dict[str, list[InboundMemeMatch]] = {}
        for hit in resolved.values():
            notes.setdefault(hit.note, []).append(hit.meme)
        turn_snapshots.record_host_meme_notes(
            source, {note: tuple(items) for note, items in notes.items()}
        )
    return {path: hit.note for path, hit in resolved.items()}


def _resolve_turn_id(turn_id: str = "") -> str:
    explicit = str(turn_id or "").strip()
    if explicit:
        return explicit
    env = current_turn_envelope()
    if env is None:
        return ""
    return str(env.turn_id or "").strip()


@contextmanager
def collect_turn_read_failures(scope: TurnScope) -> Iterator[None]:
    with defer_read_failures() as collected:
        yield
    failures = tuple(
        value for (path, _), value in collected.copy().items() if path == scope.data_dir
    )
    if failures:
        record_turn_read_failures(scope, failures)


def _turn_memes(
    provider: Runtime,
    access: authority.TurnAuthority,
    native_turn_id: str,
    user_message: Any,
    authored_message: Any,
) -> tuple[str, str]:
    scope = access.scope
    source = _meme_source_key(
        scope.profile_home,
        scope.data_dir / "sanae.db",
        access.scope.chat,
        scope.session_id,
        native_turn_id,
    )
    cached = get_scoped_turn_snapshot(scope)
    if (
        cached is not None
        and cached.memes_collected
        and cached.meme_source_key == source
    ):
        return cached.meme_context
    notes = host_meme_note_lines(user_message)
    with collect_turn_read_failures(scope):
        result = provider.memes.collect_turn_memes(
            authored_message,
            notes=notes,
            trusted_notes=turn_snapshots.host_meme_notes_for_message(source, notes)
            if source
            else {},
            access=access,
        )

    def publish(entry: CachedTurnSnapshot) -> CachedTurnSnapshot:
        if entry.memes_collected and entry.meme_source_key == source:
            return entry
        return replace(
            entry,
            snapshot=replace(
                entry.snapshot,
                inbound_memes=result.matches,
                captured_at=time.time(),
            ),
            memes_collected=True,
            meme_source_key=source,
            meme_context=result.prompt_blocks,
        )

    return update_turn_snapshot(scope, merge=publish).meme_context


def _prepare_group_context(
    provider: Runtime,
    access: authority.TurnAuthority,
    query: str,
    *,
    memes: tuple[str, str] = ("", ""),
    sender_name: str = "",
) -> str:
    scope = access.scope
    grant = access.group
    if grant is None or not provider.sqlite.is_open:
        return ""
    cached = get_scoped_turn_snapshot(scope)
    if cached is not None and cached.group_delivered:
        return ""
    with collect_turn_read_failures(scope):
        recall = provider.read_gate.prepare_recall(query, access)
    impression = None
    if target := turn.group_impression_target(scope, grant):
        head = read_impression_snapshot(
            target, owners=member_impression_read_owners(grant)[1:]
        )
        if head.impression is not None:
            impression = ImpressionSnapshot(
                target[2], head.write_head_revision, head.impression
            )
    try:
        promises = provider.commitments.render_pending_commitments(
            "", group_grant=grant
        )
    except sqlite3.OperationalError as exc:
        logger.warning("sanae_mem: group commitments skipped (%s)", type(exc).__name__)
        promises = ""
    mood = turn.collect_mood(provider, scope, TurnStateSnapshot(scope=scope)).mood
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
                mood=mood,
                impression=impression,
                recalled_events_text=recall["context"],
                recalled_event_ids=recall["event_ids"],
                pending_commitments=tuple(
                    line for line in promises.splitlines() if line.strip()
                ),
                captured_at=time.time(),
            ),
            recall_collected=True,
            group_delivered=True,
            group_sender_name=sender_name,
        )

    snapshot = update_turn_snapshot(scope, merge=publish).snapshot
    return (
        render_group_turn(
            snapshot,
            meme_durable=memes[0],
            meme_ephemeral=memes[1],
        )
        if accepted
        else ""
    )


def _record_turn_recall(
    scope: TurnScope,
    *,
    query: str,
    result: dict,
    scheduled: bool = False,
) -> None:
    context = result["context"]
    via = result.get("via", "")

    def publish(entry: CachedTurnSnapshot) -> CachedTurnSnapshot:
        return replace(
            entry,
            snapshot=replace(
                entry.snapshot,
                recalled_events_text=context,
                recalled_event_ids=result["event_ids"],
                recall_via=via,
                gap_continuation=via == "gap",
                captured_at=time.time(),
            ),
            recall_collected=True,
            query_text=query,
            scheduled_attempt=entry.scheduled_attempt or scheduled,
            scheduled_ask=entry.scheduled_ask or (scheduled and bool(context)),
        )

    update_turn_snapshot(scope, merge=publish)


def _prepare_turn_recall(
    provider: Runtime,
    access: authority.TurnAuthority,
    query: str,
    *,
    mode: Literal["hook", "prefetch", "scheduled"],
    native_turn: str = "",
    conversation_history: list[Any] | None = None,
) -> str | None:
    scope = access.scope
    state = provider.association_state
    request = None
    cached = get_scoped_turn_snapshot(scope) if mode != "scheduled" else None
    if mode == "hook":
        request = state.begin_hook_recall(scope.session_id, provider.session_id, query)
        if not state.hook_active(request, binding_session_id=provider.session_id):
            return None
        if query and native_turn and cached is not None and cached.recall_collected:
            return cached.snapshot.recalled_events_text.strip()
    elif mode == "prefetch" and query.strip():
        if not access.public_interaction and provider.agent_context == "cron":
            return ""
        if state.hook_takes_prefetch(
            query, scope.session_id, access.public_interaction
        ) or (
            cached is not None
            and cached.recall_collected
            and scope.scene in {"private_maintainer", "private_external"}
        ):
            return ""
    if not query.strip():
        return ""

    scheduled = mode == "scheduled"
    if scheduled and not provider.read_gate.scheduled_allowed(access, readonly=True):
        return ""
    with collect_turn_read_failures(scope):
        result = provider.read_gate.prepare_recall(
            query,
            access,
            scheduled=scheduled,
            conversation_history=conversation_history,
            hook_request=request,
        )
    if request is not None:
        accepted = state.mark_hook_delivered(
            request,
            result,
            binding_session_id=provider.session_id,
            on_deliver=lambda: _record_turn_recall(scope, query=query, result=result),
        )
        return result["context"].strip() if accepted else None

    cached = get_scoped_turn_snapshot(scope)
    if (
        result["context"]
        or scheduled
        or cached
        and any(failure.component == "association" for failure in cached.read_failures)
    ):
        _record_turn_recall(scope, query=query, result=result, scheduled=scheduled)
    return result["context"]


@contextmanager
def open_runtime(
    home: Path,
    config: dict[str, Any],
    llm: Any,
    *,
    session_id: str,
    platform: str,
    agent_context: str,
    read_only: bool,
) -> Iterator[Runtime]:
    home = Path(hermes_home(home))
    with hermes_home_scope(home):
        runtime = Runtime(home, config, explicit_config=True)
        runtime.attach_runtime_llm(llm)
        try:
            runtime.bind_session(
                session_id,
                platform=platform,
                agent_context=agent_context,
                read_only=read_only,
            )
            yield runtime
        finally:
            runtime.shutdown()


class SanaeMemProvider(Runtime, MemoryProvider):
    sync_after_delivery = True

    def __init__(self, config: Optional[dict] = None):
        home = Path(hermes_home())
        settings = load_plugin_config(home) if config is None else dict(config)
        super().__init__(home, settings, explicit_config=config is not None)
        self._lifecycle_lock = threading.Lock()
        self._release_active_provider: Callable[[], None] | None = None
        self._release_runtime_hooks: Callable[[], None] | None = None

    def _bind_active(self) -> None:
        if self.session_id and self.sqlite.is_open:
            self._release_active_provider = register_active_provider(
                self.home,
                self.session_id,
                self,
            )

    def _unbind_active(self) -> None:
        release = self._release_active_provider
        self._release_active_provider = None
        if release is not None:
            release()

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        return self.lifecycle.on_pre_compress(messages)

    def runtime_llm(self) -> Any:
        if self._llm is None and self._release_active_provider:
            return resolve_home_runtime_llm(self.home)
        return self._llm

    def own_runtime_registration(self, release: Callable[[], None]) -> None:
        self._release_runtime_hooks = release

    @property
    def name(self) -> str:
        return "sanae_mem"

    def backup_paths(self) -> List[str]:
        return self.event_store.backup_paths(self.data_dir)

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        with self._lifecycle_lock, self.background_tasks.pause(unseal_on_exit=True):
            self._unbind_active()
            if self.sqlite.is_open:
                self.close_profile()
            requested_home = kwargs.get("hermes_home")
            home = Path(hermes_home(requested_home))
            home_changed = home.resolve() != self.home.resolve()
            if home_changed:
                self.read_gate.reset_home()
            if home_changed or session_id != self.session_id:
                turn_snapshots.on_session_switch(
                    self.home,
                    self.session_id,
                    "" if home_changed else str(session_id or ""),
                )
            self.home = home
            if home_changed and not self.explicit_config:
                config = load_plugin_config(home)
                self.config.clear()
                self.config.update(config)
                self._apply_configuration()
            else:
                self.data_dir = self.configured_data_dir()
            restricted_wake = self.bind_session(
                session_id,
                platform=str(kwargs.get("platform") or ""),
                agent_context=str(kwargs.get("agent_context") or "primary"),
                read_only=bool(kwargs.get("step3_read_only")),
                requested_home=requested_home,
            )
            if not restricted_wake:
                self.event_store.ensure_vectors()
                turn_snapshots.begin_turn(
                    self.home, self.session_id, turn_id=_resolve_turn_id()
                )
                self._bind_active()

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            self._unbind_active()
            release = self._release_runtime_hooks
            self._release_runtime_hooks = None
            try:
                if release is not None:
                    release()
            finally:
                super().shutdown()

    def on_session_switch(self, new_session_id: str, **_: Any) -> None:
        if not new_session_id:
            return
        with self._lifecycle_lock:
            previous = self.session_id
            registered = self._release_active_provider is not None
            self._unbind_active()
            with self.association_state.lock:
                self.session_id = str(new_session_id)
                self.association_state.switch_session()
            if previous != self.session_id:
                turn_snapshots.on_session_switch(self.home, previous, self.session_id)
            if registered:
                self._bind_active()

    def system_prompt_block(self) -> str:
        return self.read_gate.system_prompt_block()

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        self.apply_private_identity()
        turn_id = kwargs.get("turn_id")
        turn_snapshots.begin_turn(
            self.home,
            self.session_id,
            turn_id=_resolve_turn_id(turn_id if isinstance(turn_id, str) else ""),
        )

    def recall_status(self):
        """Host recall indicator: only a delivered ``ok`` association counts."""
        state = self.association_state.current_recall()
        if state is not None and state["count"]:
            return RecallStatus("sanae_mem", state["count"])
        return None

    def handle_tool_call(
        self, tool_name: str, args: Dict[str, Any], **kwargs: Any
    ) -> str:
        try:
            result = dispatch(
                self,
                tool_name,
                args,
                session_id=kwargs.get("session_id", ""),
                turn_id=kwargs.get("turn_id", ""),
                synthetic=kwargs.get("synthetic", False),
            )
            return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return tool_schemas(self)

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return PROVIDER_CONFIG_SCHEMA

    def run_installed_nightly_journal(self, *, now: datetime | None = None) -> dict:
        from .scheduled import run_installed_nightly_journal

        return run_installed_nightly_journal(self, now=now)

    def prefetch(
        self, query: str, *, session_id: str = "", scheduled: bool = False
    ) -> str:
        if not self.sqlite.is_open:
            return ""
        config = self.runtime_config()
        if _bool(config.get("shadow"), False):
            return ""
        query = _without_known_meme_notes(query)
        sid = session_id or self.session_id
        fields = current_chat_fields()
        native_id = fields.turn_id.strip() if fields and fields.turn_id else ""
        tid = turn_snapshots.effective_turn_id(self.home, sid, native_id)
        cached = turn_snapshots.get(self.home, sid, tid)
        if cached is not None and cached.group_delivered:
            return ""
        access = self.turn_authority(sid, turn_id=tid, config=config, fields=fields)
        if access.scope.chat.visibility == "unknown" or access.private_unbound:
            return ""
        if access.group is not None and not scheduled:
            return _prepare_group_context(
                self,
                access,
                query.strip(),
                sender_name=fields.sender_name if fields is not None else "",
            )
        return (
            _prepare_turn_recall(
                self,
                access,
                query,
                mode="scheduled" if scheduled else "prefetch",
            )
            or ""
        )

    def handle_pre_llm_call(
        self,
        *,
        session_id: str = "",
        turn_id: str = "",
        platform: str = "",
        user_message: Any = None,
        authored_user_message: str | None = None,
        conversation_history: list[Any] | None = None,
        private_heart: bool = False,
        **_: Any,
    ) -> dict[str, Any]:
        home = get_hermes_home().resolve()
        if home != self.home.resolve():
            return {}
        session_id = session_id or self.session_id
        fields = current_chat_fields()
        bound_turn = (turn_id or (fields.turn_id if fields else "")).strip()
        live = None
        if (
            session_id
            and fields is not None
            and fields.session_id == session_id
            and not fields.is_delegated_child
        ):
            live = reconcile_registered_schedule(home)
        if live is None:
            live = load_plugin_config(home)
        config = self.runtime_config(live=live)
        if _bool(config.get("shadow"), False):
            return {}
        provider = (
            self
            if self.is_active_session(session_id)
            else resolve_active_provider(home, session_id, live=live)
        )
        if provider is None:
            chat = chat_scope_for(fields)
            if (
                not private_heart
                or chat.visibility != "private"
                or chat.session_id != session_id
                or chat.platform != platform
                or not turn_id
            ):
                return {}
            with self.open_runtime(
                home,
                config,
                session_id=session_id,
                platform=chat.platform,
                read_only=True,
            ) as worker:
                heart = worker.current_turn_context(
                    session_id=session_id,
                    turn_id=turn_id,
                    authored_user_message=authored_user_message,
                )
            return {"ephemeral_context": heart} if heart else {}
        if provider.agent_context != "primary":
            return {}
        if provider is not self:
            config = provider.runtime_config(live=live)
        access = provider.turn_authority(
            session_id,
            turn_id=turn_snapshots.effective_turn_id(
                home, session_id, bound_turn, bind_host=True
            ),
            refresh_private=True,
            fields=fields,
            config=config,
        )
        chat = access.scope.chat
        if authored_user_message is not None:
            provider.capture_staging_turn(
                authored_user_message, turn_id=bound_turn, authority=access
            )
        public = chat.visibility == "public"
        if public and (not session_id or chat.session_id != session_id):
            return {}
        if not public and (chat.visibility != "private" or not access.write_owner):
            return {}

        authored = _without_known_meme_notes(user_message)
        query = association_query_text(authored)
        recalled = ""
        if not public:
            recalled = _prepare_turn_recall(
                provider,
                access,
                query,
                mode="hook",
                native_turn=bound_turn,
                conversation_history=conversation_history,
            )
            if recalled is None:
                return {}

        durable, ephemeral = "", ""
        try:
            durable, ephemeral = _turn_memes(
                provider,
                access,
                bound_turn,
                user_message,
                authored,
            )
        except (sqlite3.Error, OSError) as exc:
            logger.warning(
                "sanae_mem: meme context lookup skipped (%s)",
                type(exc).__name__,
                exc_info=True,
            )
            record_turn_meme_error(access.scope, type(exc).__name__)
        if public and access.group is not None:
            context = _prepare_group_context(
                provider,
                access,
                query.strip(),
                memes=(durable, ephemeral),
                sender_name=fields.sender_name if fields is not None else "",
            )
            if context:
                return {"context": context, "ephemeral": True}
        heart = ""
        if (
            private_heart
            and not public
            and chat.platform == platform
            and turn_id not in {"", "system-prompt"}
        ):
            try:
                with provider.sqlite.thread_readonly():
                    heart = turn.render_current_turn(
                        provider,
                        access,
                        authored_user_message=authored_user_message,
                    )
            except (OSError, sqlite3.Error, RuntimeError) as exc:
                logger.warning(
                    "sanae_mem: private context skipped (%s)", type(exc).__name__
                )
        transient = "\n\n".join(filter(None, (recalled, ephemeral, heart)))
        return {
            key: value
            for key, value in (("context", durable), ("ephemeral_context", transient))
            if value
        }

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: list[dict[str, Any]] | None = None,
        turn_author: dict[str, Any] | None = None,
    ) -> None:
        active_session = session_id or self.session_id
        fields = current_chat_fields()
        if (
            (fields is not None and fields.is_messaging_surface)
            or self.agent_context != "primary"
            or not self.sqlite.is_open
            or is_system_turn(active_session)
        ):
            return
        access = self.turn_authority(active_session, fields=fields)
        if access.isolated or not access.write_owner or access.public_interaction:
            return
        author = turn_author if isinstance(turn_author, dict) else {}
        if author.get("is_bot"):
            return
        if not str(assistant_content or "").strip():
            return
        current_message = next(
            (
                msg
                for msg in reversed(messages or [])
                if isinstance(msg, dict) and msg.get("role") == "user"
            ),
            None,
        )
        self.ingest.record_private_turn(
            user_content,
            assistant_content,
            access=access,
            current_message=current_message,
            platform=self.platform,
            author_id=str(author.get("id") or ""),
        )
        home = self.home.resolve()
        effective_tid = turn_snapshots.resolve_settlement_turn_id(
            home,
            active_session,
            env_turn_id=fields.turn_id if fields else "",
            query_text=association_query_text(user_content),
        )
        cached_snap = (
            turn_snapshots.get(home, active_session, effective_tid)
            if effective_tid
            else None
        )
        if cached_snap is None:
            return
        snapshot = cached_snap.snapshot
        current = self.turn_authority(active_session, turn_id=effective_tid).scope
        if not snapshot_scope_matches(snapshot.scope, current):
            return
        try:
            settle_confirmed_recall(self, cached_snap)
        finally:
            turn_snapshots.invalidate(home, active_session, effective_tid)
