from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..cognitive.association import Association
from ..cognitive.daily_context import DailyContext, daily_memory_identity, daily_profile_key
from ..cognitive.daily_state import DailyState
from ..cognitive.inner_state import InnerStateService
from ..cognitive.inner_wiring import InnerWiring
from ..domains.commitments import Commitments
from ..domains.memes import MemeStore
from ..domains.video_memory import VideoMemory
from ..governance.account_binding import confirm_bindings, current_profile, maintainer_anchor, read_owners
from ..governance.association_state import AssociationState
from sanae_mem.governance.staging_store import MemoryStagingStore
from ..governance.llm_guard import LlmGuard
from ..governance.memory_axis import MemoryAxis
from ..governance.promotion_review import PromotionReview
from ..governance.read_gate import ReadGate
from ..governance.resident import ResidentMemory
from ..governance.source_context import current_chat_scope
from ..governance.source_intake import SourceIntakeContext
from ..infra.decision_client import DecisionEngine
from ..infra.host_bridge import MemoryProvider, RecallStatus, current_restricted_audience, hermes_home_scope
from ..infra.status_store import StatusStore
from ..infra.textutil import _configure_embedding, hermes_home, record_home_resolution
from ..storage.background_tasks import BackgroundTasks
from ..storage.event_maintenance import EventMaintenance
from ..storage.event_store import EventReviewStore, EventStore
from ..storage.retrieval import Retrieval
from ..storage.sqlite_facade import SqliteFacade
from ..storage.storage import Storage
from .config_schema import CONFIG_SCHEMA
from .ingest import Ingest
from sanae_mem.governance.runtime_registry import register_active_provider, resolve_home_runtime_llm
from .lifecycle import Lifecycle
from .provider_wiring import (
    ProviderScope,
    begin_provider_turn,
    build_source_intake_context,
    group_turn_context_for_provider,
    live_plugin_config,
    prefetch_for_provider,
    refresh_provider_config,
    refresh_provider_decision,
    reset_provider_snapshots,
    run_pre_llm_call,
    sync_provider_turn,
    wire_provider_components,
)
from .scheduled import run_installed_nightly_journal
from .schemas import _PRIVATE_REVIEW_SCHEMA as _PRIVATE_REVIEW_SCHEMA
from sanae_mem.runtime.staging_window import StagingWindow
from .tool_router import ToolRouter

logger = logging.getLogger(__name__)
_active_provider_lock = threading.RLock()


class SanaeMemProvider(MemoryProvider):
    sync_after_delivery = True

    def __init__(self, config: Optional[dict] = None):
        self._conn: Optional[sqlite3.Connection] = None
        self._lock: threading.RLock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self.background_tasks = BackgroundTasks()
        self.sqlite: SqliteFacade = SqliteFacade(
            lock=self._lock,
            conn_getter=lambda: self._conn,
            conn_setter=self._set_sqlite_conn,
        )
        home = hermes_home()
        settings = live_plugin_config(Path(home)) if config is None else dict(config)
        self.scope = ProviderScope(
            self.sqlite, AssociationState(), home, settings, explicit_config=config is not None,
        )
        self.runtime_config = self.scope.runtime_config
        self.shadow_enabled = self.scope.shadow_enabled
        self.event_review_store: EventReviewStore
        self.event_store: EventStore
        self.video_memory: VideoMemory
        self._release_active_provider: Callable[[], None] | None = None
        self._active_provider_desired = False
        self._release_source_sink: Callable[[], None] | None = None
        self._llm: Any = None
        self.storage: Storage
        self.event_maintenance: EventMaintenance
        self.status_store: StatusStore
        self.ingest: Ingest
        self.promotion_review: PromotionReview
        self.llm_guard: LlmGuard
        self.daily_state: DailyState
        self.daily_context: DailyContext
        self.association_state: AssociationState
        self.memory_axis: MemoryAxis
        self.inner_state: InnerStateService
        self.association: Association
        self.memes: MemeStore
        self.commitments: Commitments
        self.read_gate: ReadGate
        self.memory_staging_store: MemoryStagingStore
        self.decision_engine: DecisionEngine | None = None
        self.decision_confidence_floor = 0.55
        self.resident: ResidentMemory
        self.inner_wiring: InnerWiring
        self.retrieval: Retrieval
        self.lifecycle: Lifecycle
        self.tool_router: ToolRouter
        self.staging_window: StagingWindow
        wire_provider_components(self, self._lock)

    def _bind_active(self) -> None:
        if self.scope.session_id and self.sqlite.is_open:
            self._release_active_provider = register_active_provider(
                self.scope.home_path(), self.scope.session_id, self,
            )

    def _unbind_active(self) -> None:
        release = self._release_active_provider
        self._release_active_provider = None
        if release is not None:
            release()

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        return self.lifecycle.on_pre_compress(messages)

    def current_turn_context(
        self, *, session_id: str = "", turn_id: str = "", synthetic: bool = False,
        sender_id: str = "", sender_id_alt: str = "", durable_native_thread: bool = False,
        authored_user_message: str | None = None,
        **_: object,
    ) -> str:
        self.scope.apply_private_identity()
        return self.inner_wiring.current_turn_context(
            session_id=session_id, turn_id=turn_id, synthetic=synthetic, sender_id=sender_id,
            sender_id_alt=sender_id_alt, durable_native_thread=durable_native_thread,
            authored_user_message=authored_user_message,
        )

    def _set_sqlite_conn(self, conn: Optional[sqlite3.Connection]) -> None:
        self._conn = conn

    def attach_runtime_llm(self, llm: Any) -> None:
        self._llm = llm

    def runtime_llm(self) -> Any:
        return self._llm if self._llm is not None else (resolve_home_runtime_llm(self.scope.hermes_home) if self._active_provider_desired else None)

    def own_runtime_registration(self, release: Callable[[], None]) -> None:
        self._release_source_sink = release

    def open_runtime_worker(
        self, home: Path, config: dict[str, Any], *, session_id: str,
        platform: str, agent_context: str = "primary", read_only: bool = False,
    ) -> SanaeMemProvider:
        with hermes_home_scope(home):
            worker = SanaeMemProvider(config=config)
            worker.attach_runtime_llm(self.runtime_llm())
            try:
                worker.initialize(session_id, hermes_home=str(home), platform=platform,
                                  agent_context=agent_context, hook_worker=True,
                                  step3_read_only=read_only)
            except BaseException:
                worker.shutdown()
                raise
            return worker

    def source_intake_context(self) -> SourceIntakeContext:
        return build_source_intake_context(self)

    @property
    def name(self) -> str:
        return "sanae_mem"

    def backup_paths(self) -> List[str]:
        return self.storage.backup_paths(self.scope.data_dir)

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        with self._lifecycle_lock, self.background_tasks.pause(unseal_on_exit=True):
            self._initialize(session_id, **kwargs)

    def _initialize(self, session_id: str, **kwargs) -> None:
        with _active_provider_lock:
            self._active_provider_desired = False
            self._unbind_active()
        if self.sqlite.is_open:
            self.storage.close()
        home = hermes_home(kwargs.get("hermes_home"))
        home_changed = Path(home).resolve() != Path(self.scope.hermes_home).resolve()
        if home_changed:
            self.read_gate.reset_home()
        if not kwargs.get("hook_worker"):
            reset_provider_snapshots(self.scope.hermes_home, home_changed=home_changed, old_session_id=self.scope.session_id, new_session_id=str(session_id or ""))
        self.scope.hermes_home = home
        if home_changed and not self.scope.explicit_config:
            refresh_provider_config(self, live_plugin_config(Path(home)))
        self.scope.data_dir = self.scope.configured_data_dir()
        refresh_provider_decision(self)
        self.scope.session_id = str(session_id or "")
        self.scope.agent_context = str(kwargs.get("agent_context") or "primary")
        self.scope.platform = str(kwargs.get("platform") or "").lower()
        scope = current_chat_scope()
        self.scope.owner_key = ""
        self.scope.read_owner_keys = ()
        self.association_state.reset()
        fixed_platform, fixed_user, fixed_alt = daily_memory_identity(self.scope.config)
        self.scope.maintainer_id = fixed_user or fixed_alt
        self.scope.daily_owner_key = maintainer_anchor(self.scope.config)
        restricted_audience = current_restricted_audience()
        restricted_wake = self.scope.agent_context == "cron" and restricted_audience in {"public_clean", "no_outbound"}
        if self.scope.agent_context == "cron":
            self.scope.owner_key = (
                self.scope.authorized_restricted_wake_owner()
                if restricted_wake
                else self.scope.authorized_personal_cron_owner()
            )
        self.scope.daily_owner_platform = fixed_platform if self.scope.daily_owner_key else ""
        self.scope.daily_identity = tuple(
            value for value in (fixed_user, fixed_alt) if value
        ) if self.scope.daily_owner_key else ()
        self.scope.daily_profile_key = daily_profile_key(self.scope.hermes_home)
        read_only = bool(kwargs.get("step3_read_only")) or restricted_wake  # Step-3 & restricted wakes: 0 writes
        if not read_only:
            self.scope.data_dir.mkdir(parents=True, exist_ok=True)
        _configure_embedding(self.scope.data_dir)
        self.storage.open_sqlite(self.scope.data_dir, archive_dir=Path(self.scope.hermes_home) / "memory-archive", read_only=read_only)
        if not self.sqlite.is_open:
            raise RuntimeError("ViveMind SQLite connection was not opened")
        active_profile = current_profile(self.scope.hermes_home, scope)
        if not read_only:
            with self.sqlite.transaction() as connection:
                confirm_bindings(connection, self.scope.config, profile=active_profile)
        self.scope.apply_private_identity(scope)
        if self.scope.agent_context == "cron" and self.scope.owner_key:
            self.scope.read_owner_keys = self.sqlite.read(
                lambda conn: read_owners(
                    self.scope.owner_key, config=self.scope.config, connection=conn,
                    profile=active_profile,
                )
            )
        if not kwargs.get("hook_worker") and not restricted_wake:
            self.storage.ensure_vectors()
        if not read_only:
            record_home_resolution(kwargs.get("hermes_home"), self.scope.hermes_home, log_dir=self.scope.data_dir)
        if not kwargs.get("hook_worker") and not restricted_wake:
            begin_provider_turn(self)
            with _active_provider_lock:
                if self.scope.session_id and self.sqlite.is_open:
                    self._active_provider_desired = True
                    self._bind_active()

    def is_active_session(self, session_id: str) -> bool:
        return self.sqlite.is_open and self.scope.session_id == session_id

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            with _active_provider_lock:
                self._active_provider_desired = False
                self._unbind_active()
                if self._release_source_sink is not None:
                    self._release_source_sink()
                    self._release_source_sink = None
            self.background_tasks.seal_and_wait()
            self.storage.close()

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        """会话中途改绑（`/new`、`/resume`、`/branch`、压缩）：把 `_session_id` 跟过去。

        宿主不重建 provider 就改 session_id；不跟过去，工具写入会落到旧会话 id。

        `parent_session_id` / `reset` / `rewound` 本插件暂不使用（保留形参以对齐契约）。
        """
        if not new_session_id:
            return
        old_session_id = self.scope.session_id
        target_session_id = str(new_session_id)
        try:
            with _active_provider_lock:
                old_session_id = self.scope.session_id
                self._unbind_active()
                with self.association_state.lock:
                    self.scope.session_id = target_session_id
                    self.association_state.switch_session()
                if target_session_id != old_session_id:
                    reset_provider_snapshots(self.scope.hermes_home, old_session_id=old_session_id, new_session_id=target_session_id)
                if self._active_provider_desired:
                    self._bind_active()
        except Exception:
            logger.exception(
                "sanae_mem: session switch rebind failed (old=%r, new=%r)",
                old_session_id,
                target_session_id,
            )
            raise

    def system_prompt_block(self) -> str:
        return self.read_gate.system_prompt_block()

    def group_turn_context(self, query: str, *, session_id: str = "", turn_id: str = "") -> str:
        return group_turn_context_for_provider(self, query, session_id=session_id, turn_id=turn_id)

    def prefetch(self, query: str, *, session_id: str = "", scheduled: bool = False) -> str:
        return prefetch_for_provider(self, query, session_id=session_id, scheduled=scheduled)

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        self.scope.apply_private_identity()
        turn_id = kwargs.get("turn_id")
        begin_provider_turn(self, turn_id=turn_id if isinstance(turn_id, str) else "")

    def handle_pre_llm_call(self, *args: Any, **kwargs: Any) -> dict:
        """Existing host hook: deliver shared association before memory prefetch."""
        return run_pre_llm_call(self, *args, **kwargs)

    def recall_status(self):
        """Host recall indicator: only a delivered ``ok`` association counts."""
        state = self.association_state.current_recall()
        if not state or state.get("status") != "ok" or not state.get("items"):
            return None
        return RecallStatus("sanae_mem", len(state["items"]))

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        turn_author: Optional[Dict[str, Any]] = None,
    ) -> None:
        sync_provider_turn(
            self, user_content, assistant_content,
            session_id=session_id, messages=messages, turn_author=turn_author,
        )

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs: Any) -> str:
        try:
            result = self.tool_router.dispatch(
                tool_name, args, session_id=kwargs.get("session_id", ""),
                turn_id=kwargs.get("turn_id", ""), synthetic=kwargs.get("synthetic", False),
            )
            return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return self.tool_router.tool_schemas()

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return CONFIG_SCHEMA

    def run_installed_nightly_journal(self, *, now: datetime | None = None) -> dict:
        return run_installed_nightly_journal(self, now=now)
