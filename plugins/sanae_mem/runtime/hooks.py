from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, Optional, Protocol, TypeVar

from sanae_mem.cognitive.state.turn_snapshot import effective_snapshot_turn_id, record_turn_meme_error
from sanae_mem.governance.runtime_registry import (
    has_discovered_plugin_home,
    reconcile_registered_schedule,
    register_discovered_plugin_home,
    register_home_runtime_llm,
    register_schedule,
    register_source_intake_sink,
    resolve_active_provider,
    resolve_home_runtime_llm,
)

from ..infra import auxiliary
from ..governance.cognitive_context import (
    ViveMindCognitivePromptPolicy, ViveMindInboundMergePolicy,
    gate_proactive_cron_delivery, prepare_proactive_cron_prompt,
)
from ..governance.group_scope import ViveMindGroupContextPolicy, ViveMindGroupReplyPolicy
from sanae_mem.governance.staging_store import StagingWriteRefused
from ..infra.event_fields import _without_known_meme_notes
from ..infra.host_bridge import (
    PluginRegistration, VerifiedCronEnvelope, cron_profile_home, get_hermes_home, has_native_turn_context,
    hermes_home_scope, is_delegated_child_turn, plugin_unload_registrar,
    register_cron_hooks, register_delivery_receipt_handler, unregister_cron_hooks,
    unregister_delivery_receipt_handler,
    current_cron_binding, group_reply_decision,
    get_cognitive_prompt_policy, register_cognitive_prompt_policy, unregister_cognitive_prompt_policy,
    get_group_context_policy, register_group_context_policy, unregister_group_context_policy,
    get_group_reply_policy, register_group_reply_policy, unregister_group_reply_policy,
    get_inbound_merge_policy, register_inbound_merge_policy, unregister_inbound_merge_policy,
    get_memory_mutation_gate, register_memory_mutation_gate, unregister_memory_mutation_gate,
)
from ..governance.memory_guard import (
    guard_builtin_memory_prompt, guard_controlled_memory_write, guard_memory_write,
    guard_public_local_references, guard_public_memory_tool, remind_memory_result,
    StagingWriteResult, ViveMindMemoryMutationGate, skill_review_unavailable,
)
from .provider import SanaeMemProvider
from .provider_wiring import chat_snapshot_scope, collect_and_record_turn_memes
from .scheduled import _owned_free_think_job, current_free_think, register_free_think_hooks, sync_scheduled_jobs
from ..governance.source_context import ChatScope, current_chat_scope
from ..governance.source_intake import SourceIntakeVerdict, SourceMaterialPacket, ingest_source_material
from ..infra.textutil import _bool
from .delivery import DeliveryRouter
from .sleep_cron_policy import register_sleep_cron
from .sleep_policy import SleepClockObserver, register_sleep_clock, register_sleep_ingress
from .internal_wake import PrivateWakeQueue, register_private_wakes
from .image_wake import register_image_receipt, register_image_wakes
from .night_wake import register_night_wake

logger = logging.getLogger(__name__)


def _private_hook_scope(session_id: str, turn_id: str, platform: str) -> ChatScope | None:
    scope = current_chat_scope()
    if (scope.visibility == "private" and scope.owner and scope.session_id
            and scope.session_id == session_id and turn_id
            and scope.platform == platform and not is_delegated_child_turn()):
        return scope
    return None


def register_private_heart_hooks(
    ctx: PluginRegistration[SanaeMemProvider], prototype: SanaeMemProvider,
) -> Callable[[], None]:
    registered_home = get_hermes_home().resolve()
    router = DeliveryRouter(registered_home, prototype, discovery=plugin_unload_registrar(ctx) is not None)

    def append_private_heart(
        *, session_id="", turn_id="", platform="", user_message=None,
        authored_user_message: str | None = None, **_,
    ):
        home = get_hermes_home().resolve()
        if Path(home).resolve() != registered_home:
            return None
        scope = _private_hook_scope(session_id, turn_id, platform)
        if scope is None or _bool(prototype.runtime_config(home).get("shadow"), False):
            return None
        worker = prototype.open_runtime_worker(
            home, prototype.runtime_config(home), session_id=scope.session_id,
            platform=scope.platform, read_only=True,
        )
        try:
            block = worker.current_turn_context(
                session_id=session_id, turn_id=turn_id, platform=platform, sender_id=scope.actor,
                sender_id_alt=scope.actor_alt, authored_user_message=authored_user_message,
            )
            if user_message is not None:
                active = resolve_active_provider(home, session_id)
                if active is not None and type(active) is not SanaeMemProvider:
                    authored = _without_known_meme_notes(user_message)
                    try:
                        collect_and_record_turn_memes(
                            worker,
                            home=home,
                            session_id=session_id,
                            turn_id=turn_id,
                            user_message=user_message,
                            authored_message=authored,
                            public=False,
                            owner_key=scope.owner,
                        )
                    except (sqlite3.Error, OSError) as exc:
                        logger.warning(
                            "sanae_mem: fallback meme context read failed (%s)",
                            type(exc).__name__,
                        )
                        err_tid = effective_snapshot_turn_id(home, session_id, turn_id)
                        record_turn_meme_error(
                            chat_snapshot_scope(worker.scope, home, session_id, err_tid, scope),
                            type(exc).__name__,
                        )
            return {"context": block, "ephemeral": True} if block else None
        finally:
            worker.shutdown()

    def observe_final_text(
        *, session_id="", turn_id="", platform="", user_message=None, assistant_response=None, model="", **_,
    ):
        home = get_hermes_home()
        if Path(home).resolve() != registered_home:
            return
        scope = _private_hook_scope(session_id, turn_id, platform)
        has_user_message = (
            (isinstance(user_message, str) and bool(user_message.strip()))
            or (isinstance(user_message, (list, tuple)) and bool(user_message))
        )
        if (scope is None or _bool(prototype.runtime_config(home).get("shadow"), False)
                or not scope.message_id or not scope.session_key
                or not has_user_message
                or not isinstance(assistant_response, str) or not assistant_response.strip()):
            return
        router.observe(session_id, turn_id, scope.message_id, assistant_response)

    if not has_native_turn_context():
        ctx.register_hook("pre_llm_call", append_private_heart)
    ctx.register_hook("post_llm_call", observe_final_text)
    handler = router.on_transport_receipt
    if register_delivery_receipt_handler(handler):
        release_owner = router.attach()

        def release() -> None:
            release_owner()
            unregister_delivery_receipt_handler(handler)

        return release
    logger.warning("sanae_mem: host does not expose register_delivery_receipt_handler; delivery receipt hook skipped")
    return lambda: None


def _register_cron(home: Path, provider: SanaeMemProvider) -> Callable[[], None]:
    def prepare(job: Mapping[str, Any], prompt: str, envelope: VerifiedCronEnvelope | None = None) -> str | None:
        if cron_profile_home(envelope) != home:
            return None
        config = provider.runtime_config(home)
        if _bool(config.get("shadow"), False):
            return None
        return prepare_proactive_cron_prompt(job, prompt, envelope, config=config)

    def gate(job: Mapping[str, Any], response_text: str, envelope: VerifiedCronEnvelope | None = None) -> dict[str, Any] | bool | None:
        if cron_profile_home(envelope) != home:
            return None
        config = provider.runtime_config(home)
        if _bool(config.get("shadow"), False) and not _owned_free_think_job(dict(job)):
            return None
        return gate_proactive_cron_delivery(job, response_text, envelope, config=config)

    def release() -> None:
        unregister_cron_hooks(prompt_preparer=prepare, pre_delivery_gate=gate)

    try:
        if register_cron_hooks(prompt_preparer=prepare, pre_delivery_gate=gate):
            return release
    except BaseException:
        release()
        raise
    logger.warning("sanae_mem: host does not expose cron hook registration; cron hooks skipped")
    return lambda: None


def _register_intake(home: Path, provider: SanaeMemProvider) -> Callable[[], None]:
    def intake(
        prototype: SanaeMemProvider, material: SourceMaterialPacket | Mapping[str, Any], *,
        session_id: str, create_memory_event: bool, importance: float | None,
    ) -> dict[str, Any]:
        with hermes_home_scope(home):
            config = prototype.runtime_config(home)
            if _bool(config.get("shadow"), False):
                return SourceIntakeVerdict(False, reason="provider_shadow_mode").to_dict()
            scope = current_chat_scope()
            worker = prototype.open_runtime_worker(
                home, config, session_id=session_id or "source-intake", platform=scope.platform or "cron",
                agent_context="primary" if scope.owner else "cron",
            )
            try:
                return ingest_source_material(
                    worker, material, create_memory_event=create_memory_event, importance=importance,
                    allow_configured_owner_fallback=True,
                ).to_dict()
            finally:
                worker.shutdown()

    return register_source_intake_sink(home, provider, intake)


def register_runtime_hooks(
    ctx: PluginRegistration[SanaeMemProvider], provider: SanaeMemProvider,
    register_policies: Callable[[Path, SanaeMemProvider], Callable[[], None]],
) -> None:
    home = get_hermes_home().resolve()
    for hook, callback in (
        ("post_gateway_admission", guard_public_local_references),
        ("pre_llm_call", guard_builtin_memory_prompt),
        ("pre_tool_call", guard_public_memory_tool),
        ("pre_tool_call", guard_memory_write),
        ("pre_tool_call", guard_controlled_memory_write),
        ("transform_tool_result", remind_memory_result),
        ("pre_llm_call", provider.handle_pre_llm_call),
    ):
        try:
            ctx.register_hook(hook, callback)
        except Exception:
            logger.exception("sanae_mem: failed to register core hook %s (%s)", hook, callback.__name__)
            raise
    releases: list[Callable[[], None]] = []
    on_unload = plugin_unload_registrar(ctx)
    fallback_under_discovered = on_unload is None and has_discovered_plugin_home(home)

    if fallback_under_discovered:
        existing_llm = resolve_home_runtime_llm(home)
        if existing_llm is not None:
            provider.attach_runtime_llm(existing_llm)
    else:
        try:
            llm = auxiliary.register(ctx)
            provider.attach_runtime_llm(llm)
            releases.append(register_home_runtime_llm(home, llm))
        except Exception as exc:
            logger.warning("sanae_mem: auxiliary registration skipped (%s)", type(exc).__name__)
        try:
            auxiliary.register_daily(ctx)
        except Exception as exc:
            logger.warning("sanae_mem: daily Flash registration skipped (%s)", type(exc).__name__)

    def release_all() -> None:
        for release in reversed(releases):
            release()
        releases.clear()

    try:
        if not fallback_under_discovered:
            if on_unload is not None:
                releases.append(register_discovered_plugin_home(home, provider))
            releases.append(register_free_think_hooks(ctx, provider, native_turn_context=has_native_turn_context()))
            private_wake_queue = PrivateWakeQueue()
            releases.append(register_private_wakes(home, provider, private_wake_queue))
            image_tick, release_images = register_image_wakes(home, provider, private_wake_queue)
            releases.append(release_images)
            releases.append(register_policies(home, provider))
            releases.append(register_sleep_ingress(home, provider.runtime_config))
            releases.append(register_sleep_cron(home, provider.runtime_config))
            night_tick, release_night = register_night_wake(home, provider)
            releases.append(release_night)
            releases.append(register_sleep_clock(
                home, provider.runtime_config,
                observers=(SleepClockObserver("image_completion", image_tick), SleepClockObserver("internal_night", night_tick)),
            ))
            releases.append(_register_cron(home, provider))
            releases.append(_register_intake(home, provider))
        else:
            releases.append(register_image_receipt(home))
        releases.append(register_private_heart_hooks(ctx, provider))
        releases.append(register_schedule(home, provider.runtime_config, sync_scheduled_jobs))
        if on_unload is None:
            provider.own_runtime_registration(release_all)
        else:
            on_unload(release_all)
    except BaseException:
        release_all()
        raise
    reconcile_registered_schedule(home)


_home_policy_lock = threading.RLock()


class _HomeRegistry:
    def __init__(self) -> None:
        self.stacks: dict[Path, list[SanaeMemProvider]] = {}

    def current(self, home: Path) -> SanaeMemProvider | None:
        with _home_policy_lock:
            stack = self.stacks.get(home)
            return stack[-1] if stack else None

    def config(self) -> dict[str, Any]:
        home = get_hermes_home().resolve()
        provider = self.current(home)
        return provider.runtime_config(home) if provider is not None else {}

    def active(self) -> SanaeMemProvider | None:
        home = get_hermes_home().resolve()
        provider = self.current(home)
        if provider is not None and not _bool(provider.runtime_config(home).get("shadow"), False):
            return provider
        return None


class _HomeRoutedCognitivePromptPolicy(ViveMindCognitivePromptPolicy):
    def __init__(self, registry: _HomeRegistry):
        self._home_registry = registry
        super().__init__(self._load_current_config)

    def _active(self) -> SanaeMemProvider | None:
        return self._home_registry.active()

    def covers_builtin_memory_for_current_home(self) -> bool:
        return self._active() is not None

    def _load_current_config(self) -> dict[str, Any]:
        return self._home_registry.config()

    def resolve_turn_policy(self, envelope: Any) -> Any:
        return None if self._active() is None else super().resolve_turn_policy(envelope)

    def assemble_system_prompt_parts(
        self, agent: Any, parts_bundle: Any, system_message: Any, envelope: Any,
    ):
        if not self.covers_builtin_memory_for_current_home():
            return None
        return super().assemble_system_prompt_parts(agent, parts_bundle, system_message, envelope)

    def is_skill_allowed(
        self,
        skill_name: str,
        category: str,
        description: str,
        envelope: Any = None,
    ) -> bool:
        if self._active() is None:
            return True
        return super().is_skill_allowed(
            skill_name, category, description, envelope=envelope,
        )

    def format_skills_index_prompt(
        self, default_rendered: str, skills_by_category: Any,
        available_tools: Any, envelope: Any, **kwargs: Any,
    ):
        if self._active() is None:
            return None
        return super().format_skills_index_prompt(
            default_rendered, skills_by_category, available_tools, envelope, **kwargs,
        )

    def format_inbound_turn_timestamp(
        self, clean_content: str, event_epoch: Any, envelope: Any, tz: Any, **kwargs: Any,
    ):
        if self._active() is None:
            return None
        return super().format_inbound_turn_timestamp(
            clean_content, event_epoch, envelope, tz, **kwargs,
        )

    def compaction_config_overrides(
        self, session_id: str, platform: str, envelope: Any, **kwargs: Any,
    ):
        if self._active() is None:
            return None
        return super().compaction_config_overrides(session_id, platform, envelope, **kwargs)

    def compaction_summary_prompt(
        self, default_prompt: str, session_id: str, platform: str, envelope: Any, **kwargs: Any,
    ):
        if self._active() is None:
            return None
        return super().compaction_summary_prompt(
            default_prompt, session_id, platform, envelope, **kwargs,
        )


class _HomeRoutedMemoryMutationGate(ViveMindMemoryMutationGate):
    def __init__(self, registry: _HomeRegistry):
        self._home_registry = registry
        super().__init__(
            llm_getter=self._resolve_llm,
            on_review_status=self._write_status,
            resident_write_router=self._route_resident_write,
            cron_free_think_authorizer=self._is_authorized_free_think,
        )

    def _active(self) -> SanaeMemProvider | None:
        return self._home_registry.active()

    def _resolve_llm(self) -> Any:
        entry = self._active()
        return entry.runtime_llm() if entry is not None else None

    def _is_authorized_free_think(self, session_id: str = "") -> bool:
        binding = current_cron_binding()
        if not binding:
            return False
        return bool(current_free_think(self._home_registry.config(), session_id or binding[0]))

    def _route_resident_write(
        self,
        *,
        action: str,
        target: str,
        content: Any = None,
        old_text: Any = None,
        operations: Any = None,
        envelope: Any = None,
    ) -> StagingWriteResult:
        entry = self._active()
        if entry is None:
            return StagingWriteResult(
                accepted=False,
                message="暂存服务当前不可用，常驻记忆未修改；请稍后重试。",
            )
        home = get_hermes_home().resolve()
        session_id = str(envelope.session_id or "") if envelope is not None else ""
        turn_id = str(envelope.turn_id or "") if envelope is not None else ""
        active_provider = resolve_active_provider(home, session_id) if session_id else None
        if active_provider is None:
            logger.warning(
                "sanae_mem: no active session provider for resident memory gate "
                "(home=%s session_id=%s); blocking resident mutation",
                home,
                session_id or "<empty>",
            )
            return StagingWriteResult(
                accepted=False,
                message="暂存服务当前不可用，常驻记忆未修改；请稍后重试。",
            )
        payload: dict[str, Any] = {"action": action}
        if content is not None:
            payload["content"] = content
        if old_text is not None:
            payload["old_text"] = old_text
        if operations is not None:
            payload["operations"] = operations
        target_hint: Literal["user", "memory"] = "user" if target == "user" else "memory"
        try:
            active_provider.staging_window.append(
                note=json.dumps(payload, ensure_ascii=False, sort_keys=True),
                target_hint=target_hint,
                session_id=session_id,
                turn_id=turn_id,
            )
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            error = str(exc) if isinstance(exc, StagingWriteRefused) else type(exc).__name__
            logger.warning("sanae_mem: resident mutation staging failed (%s)", error)
            active_provider.status_store.write_maintenance(
                "staging_router", ok=False, stage="append", error=error,
            )
            return StagingWriteResult(
                accepted=False,
                message="暂存失败，常驻记忆未修改；请稍后重试。",
            )
        return StagingWriteResult(accepted=True, message="已记入待整理缓冲区。")

    def _write_status(self, **status: Any) -> None:
        entry = self._active()
        if entry is None:
            return
        home = get_hermes_home().resolve()
        cfg = entry.runtime_config(home)
        configured_dir = cfg.get("data_dir")
        data_dir = (
            Path(configured_dir).expanduser()
            if configured_dir
            else home / "sanae-mem"
        )
        ok = status.pop("ok")
        stage = status.pop("stage")
        error = status.pop("error", "")
        entry.status_store.write_maintenance(
            "skill_mutation_review", ok=ok, stage=stage, error=error,
            data_dir=data_dir, details=status,
        )

    def evaluate_memory_mutation(
        self, *, action: str, target: str, content: Any = None, old_text: Any = None,
        operations: Any = None, envelope: Any = None,
    ):
        if self._active() is None:
            return None
        return super().evaluate_memory_mutation(
            action=action, target=target, content=content, old_text=old_text,
            operations=operations, envelope=envelope,
        )

    def evaluate_skill_mutation(self, *args: Any, **kwargs: Any):
        try:
            if self._active() is None:
                return None
            return super().evaluate_skill_mutation(*args, **kwargs)
        except Exception:
            # The host treats an escaped policy exception as no verdict.
            logger.exception("sanae_mem: host skill mutation gate failed")
            return skill_review_unavailable("skill_gate_internal_error")


class _HomeRoutedInboundMergePolicy(ViveMindInboundMergePolicy):
    def __init__(self, registry: _HomeRegistry):
        self._home_registry = registry
        super().__init__()

    def _active(self) -> SanaeMemProvider | None:
        return self._home_registry.active()

    def debounce_window_seconds(self, platform: str, chat_type: str, *, busy: bool):
        if self._active() is None:
            return None
        return super().debounce_window_seconds(platform, chat_type, busy=busy)

    def should_debounce_event(self, event: Any, platform: str, chat_type: str, *, busy: bool):
        if self._active() is None:
            return None
        return super().should_debounce_event(event, platform, chat_type, busy=busy)

    def can_merge_events(
        self, existing: Any, incoming: Any, platform: str, chat_type: str, *, busy: bool,
    ):
        if self._active() is None:
            return None
        return super().can_merge_events(existing, incoming, platform, chat_type, busy=busy)

    def merge_texts(self, texts: Any, platform: str, chat_type: str):
        if self._active() is None:
            return None
        return super().merge_texts(texts, platform, chat_type)


class _HomeRoutedGroupContextPolicy(ViveMindGroupContextPolicy):
    def __init__(self, registry: _HomeRegistry):
        self._home_registry = registry
        super().__init__(self._load_current_config)

    def _load_current_config(self) -> dict[str, Any]:
        return self._home_registry.config()

    def __call__(self, source: Any, *, profile: Optional[str] = None) -> Optional[bool]:
        if self._home_registry.active() is None:
            return None
        return super().__call__(source, profile=profile)


class _HomeRoutedGroupReplyPolicy(ViveMindGroupReplyPolicy):
    def __init__(self, registry: _HomeRegistry):
        self._home_registry = registry
        super().__init__(self._load_current_config, group_reply_decision)

    def _load_current_config(self) -> dict[str, Any]:
        return self._home_registry.config()

    def __call__(self, source: Any, *, profile: Optional[str] = None) -> Any:
        if self._home_registry.active() is None:
            return None
        return super().__call__(source, profile=profile)


class _RoutedPolicy(Protocol):
    def __init__(self, registry: _HomeRegistry) -> None: ...
    @property
    def _home_registry(self) -> _HomeRegistry: ...


_Policy = TypeVar("_Policy", bound=_RoutedPolicy)


def _register_home_policy(
    home: Path, provider: SanaeMemProvider, policy_type: type[_Policy],
    getter: Callable[[], object], register: Callable[[_Policy], bool],
    unregister: Callable[[_Policy], None],
) -> Callable[[], None] | None:
    with _home_policy_lock:
        existing = getter()
        policy = existing if isinstance(existing, policy_type) else policy_type(_HomeRegistry())
        registry = policy._home_registry
        registry.stacks.setdefault(home, []).append(provider)

        def release() -> None:
            with _home_policy_lock:
                stack = registry.stacks.get(home)
                if stack is None or provider not in stack:
                    return
                stack.remove(provider)
                if not stack:
                    del registry.stacks[home]
                if not registry.stacks and getter() is policy:
                    unregister(policy)

        try:
            if register(policy):
                return release
        except BaseException:
            release()
            raise
        release()
        logger.warning("sanae_mem: host does not expose %s registration seam; skipped", policy_type.__name__)
        return None


def register_home_policies(home: Path, provider: SanaeMemProvider) -> Callable[[], None]:
    releases: list[Callable[[], None]] = []

    def release_all() -> None:
        for release in reversed(releases):
            release()

    def add(release: Callable[[], None] | None) -> None:
        if release is not None:
            releases.append(release)

    try:
        add(_register_home_policy(home, provider, _HomeRoutedCognitivePromptPolicy,
                                 get_cognitive_prompt_policy, register_cognitive_prompt_policy, unregister_cognitive_prompt_policy))
        add(_register_home_policy(home, provider, _HomeRoutedInboundMergePolicy,
                                 get_inbound_merge_policy, register_inbound_merge_policy, unregister_inbound_merge_policy))
        add(_register_home_policy(home, provider, _HomeRoutedGroupContextPolicy,
                                 get_group_context_policy, register_group_context_policy, unregister_group_context_policy))
        add(_register_home_policy(home, provider, _HomeRoutedGroupReplyPolicy,
                                 get_group_reply_policy, register_group_reply_policy, unregister_group_reply_policy))
        add(_register_home_policy(home, provider, _HomeRoutedMemoryMutationGate,
                                 get_memory_mutation_gate, register_memory_mutation_gate, unregister_memory_mutation_gate))
    except BaseException:
        release_all()
        raise
    return release_all
