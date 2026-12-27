from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Literal

from sanae_mem.governance.runtime_registry import (
    has_discovered_plugin_home,
    reconcile_registered_schedule,
    register_discovered_plugin_home,
    register_home_runtime_llm,
    register_schedule,
    resolve_active_provider,
    resolve_home_runtime_llm,
)
from sanae_mem.governance.staging_review import StagingWriteRefused
from sanae_mem.source_reads import observe_source_request
from sanae_mem.web_source import register_web_reads

from ..governance.cognitive_context import (
    ViveMindCognitivePromptPolicy,
    ViveMindInboundMergePolicy,
    gate_proactive_cron_delivery,
    prepare_proactive_cron_prompt,
)
from ..governance.group_scope import (
    ViveMindGroupContextPolicy,
    ViveMindGroupReplyPolicy,
)
from ..governance.memory_guard import (
    StagingWriteResult,
    ViveMindMemoryMutationGate,
    guard_builtin_memory_prompt,
    guard_controlled_memory_write,
    guard_memory_write,
    guard_public_local_references,
    guard_public_memory_tool,
    remind_memory_result,
)
from ..governance.source_context import current_chat_scope
from ..governance.turn_authority import (
    live_cron_binding,
)
from ..infra import auxiliary
from ..infra.host_bridge import (
    PluginRegistration,
    VerifiedCronEnvelope,
    bind_host_callbacks,
    cron_profile_home,
    get_hermes_home,
    host_function,
)
from ..infra.textutil import _bool
from .delivery import DeliveryRouter
from .internal_wake import (
    PrivateWakeQueue,
    register_image_wakes,
    register_private_wakes,
)
from .provider import SanaeMemProvider
from .scheduled import (
    _owned_free_think_job,
    cron_data_dir,
    register_free_think_hooks,
    sync_scheduled_jobs,
)
from .sleep_policy import (
    install_sleep_policies,
    register_night_wake,
)

logger = logging.getLogger(__name__)


def _register_delivery(
    ctx: PluginRegistration[SanaeMemProvider],
    prototype: SanaeMemProvider,
    *,
    home: Path,
    discovery: bool,
    releases: list[Callable[[], None]],
) -> None:
    router = DeliveryRouter(home, prototype, discovery=discovery)

    def observe_final_text(
        *,
        session_id="",
        turn_id="",
        platform="",
        user_message=None,
        assistant_response=None,
        **_,
    ):
        if get_hermes_home().resolve() != home:
            return
        scope = current_chat_scope()
        has_user_message = (
            isinstance(user_message, str) and bool(user_message.strip())
        ) or (isinstance(user_message, (list, tuple)) and bool(user_message))
        if (
            scope.visibility != "private"
            or not scope.owner
            or not session_id
            or scope.session_id != session_id
            or scope.platform != platform
            or not turn_id
            or not scope.message_id
            or not scope.session_key
            or _bool(prototype.runtime_config(home).get("shadow"), False)
            or not has_user_message
            or not isinstance(assistant_response, str)
            or not assistant_response.strip()
        ):
            return
        router.observe(session_id, turn_id, scope.message_id, assistant_response)

    release_host = bind_host_callbacks(
        ("delivery_receipt_handler", router.on_transport_receipt)
    )
    if release_host is None:
        logger.warning(
            "sanae_mem: host does not expose register_delivery_receipt_handler; delivery receipt hook skipped"
        )
        return
    releases.append(release_host)
    ctx.register_hook("post_llm_call", observe_final_text)
    releases.append(router.attach())


def _register_cron(
    home: Path, provider: SanaeMemProvider, releases: list[Callable[[], None]]
) -> None:
    def policy(
        job: Mapping[str, Any],
        text: str,
        envelope: VerifiedCronEnvelope | None = None,
        *,
        delivery: bool,
    ) -> str | dict[str, Any] | bool | None:
        if cron_profile_home(envelope) != home:
            return None
        config = provider.runtime_config(home)
        if _bool(config.get("shadow"), False) and not (
            delivery and _owned_free_think_job(job)
        ):
            return None
        apply = (
            gate_proactive_cron_delivery if delivery else prepare_proactive_cron_prompt
        )
        return apply(job, text, envelope, config=config)

    release = bind_host_callbacks(
        ("cron_prompt_preparer", partial(policy, delivery=False)),
        ("cron_pre_delivery_gate", partial(policy, delivery=True)),
    )
    if release is not None:
        releases.append(release)
    else:
        logger.warning(
            "sanae_mem: host does not expose cron hook registration; cron hooks skipped"
        )


def register_runtime_hooks(
    ctx: PluginRegistration[SanaeMemProvider],
    provider: SanaeMemProvider,
) -> None:
    # Directory-discovered copies share the process-wide policy with the public package.
    from sanae_mem.runtime.hooks import register_home_policies

    home = get_hermes_home().resolve()
    try:
        from agent.memory_manager import MemoryManager
    except ImportError:
        native_turn_context = False
    else:
        native_turn_context = callable(
            getattr(MemoryManager, "current_turn_context", None)
        )
    for hook, callback in (
        ("post_gateway_admission", guard_public_local_references),
        ("pre_llm_call", guard_builtin_memory_prompt),
        ("pre_tool_call", guard_public_memory_tool),
        ("pre_tool_call", guard_memory_write),
        ("pre_tool_call", guard_controlled_memory_write),
        ("transform_tool_result", remind_memory_result),
        (
            "pre_llm_call",
            partial(
                provider.handle_pre_llm_call, private_heart=not native_turn_context
            ),
        ),
    ):
        try:
            ctx.register_hook(hook, callback)
        except Exception:
            logger.exception(
                "sanae_mem: failed to register core hook %s",
                hook,
            )
            raise
    releases: list[Callable[[], None]] = []
    on_unload = getattr(ctx, "on_unload", None)
    discovery = callable(on_unload)
    fallback_under_discovered = not discovery and has_discovered_plugin_home(home)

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
            logger.warning(
                "sanae_mem: auxiliary registration skipped (%s)", type(exc).__name__
            )
        try:
            auxiliary.register_daily(ctx)
        except Exception as exc:
            logger.warning(
                "sanae_mem: daily Flash registration skipped (%s)", type(exc).__name__
            )

    def release_all() -> None:
        for release in reversed(releases):
            release()
        releases.clear()

    try:
        _register_delivery(
            ctx, provider, home=home, discovery=discovery, releases=releases
        )
        if not fallback_under_discovered:
            ctx.register_hook("pre_api_request", partial(observe_source_request, home))
            releases.append(register_web_reads(ctx, home))
            if discovery:
                releases.append(register_discovered_plugin_home(home, provider))
            releases.append(
                register_free_think_hooks(
                    ctx, provider, native_turn_context=native_turn_context
                )
            )
            private_wake_queue = PrivateWakeQueue()
            releases.append(register_private_wakes(home, provider, private_wake_queue))
            image_tick, release_images = register_image_wakes(
                home, provider, private_wake_queue
            )
            releases.append(release_images)
            releases.append(register_home_policies(home, provider))
            night_tick, release_night = register_night_wake(home, provider)
            releases.append(release_night)
            install_sleep_policies(
                home,
                provider.runtime_config,
                image_tick=image_tick,
                night_tick=night_tick,
                releases=releases,
            )
            _register_cron(home, provider, releases)
        releases.append(register_schedule(home, provider, sync_scheduled_jobs))
        if not discovery:
            provider.own_runtime_registration(release_all)
        else:
            on_unload(release_all)
    except BaseException:
        release_all()
        raise
    reconcile_registered_schedule(home)


_home_policy_lock = threading.RLock()
_policy_homes: dict[Path, list[SanaeMemProvider]] = {}


def _current_home_policy() -> tuple[SanaeMemProvider, dict[str, Any]] | None:
    home = get_hermes_home().resolve()
    with _home_policy_lock:
        stack = _policy_homes.get(home)
        if not stack:
            return None
        provider = stack[-1]
    config = provider.runtime_config(home)
    return None if _bool(config.get("shadow"), False) else (provider, config)


def _home_policy_config() -> dict[str, Any] | None:
    current = _current_home_policy()
    return current[1] if current is not None else None


def _route_resident_write(
    *,
    action: str,
    target: str,
    content: Any = None,
    old_text: Any = None,
    operations: Any = None,
    envelope: Any = None,
) -> StagingWriteResult:
    home = get_hermes_home().resolve()
    session_id = str(envelope.session_id or "") if envelope is not None else ""
    turn_id = str(envelope.turn_id or "") if envelope is not None else ""
    if not session_id:
        binding = live_cron_binding()
        if binding:
            session_id = str(binding.session_id or "")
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
        active_provider.stage_resident_note(
            note=json.dumps(payload, ensure_ascii=False, sort_keys=True),
            target_hint=target_hint,
            session_id=session_id,
            turn_id=turn_id,
        )
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        error = str(exc) if isinstance(exc, StagingWriteRefused) else type(exc).__name__
        logger.warning("sanae_mem: resident mutation staging failed (%s)", error)
        active_provider.status_store.write_maintenance(
            "staging_router",
            ok=False,
            stage="append",
            error=error,
        )
        return StagingWriteResult(
            accepted=False,
            message="暂存失败，常驻记忆未修改；请稍后重试。",
        )
    return StagingWriteResult(accepted=True, message="已记入待整理缓冲区。")


def _write_skill_review_status(*, ok: bool, stage: str, error: str = "") -> None:
    current = _current_home_policy()
    if current is None:
        return
    provider, config = current
    provider.status_store.write_maintenance(
        "skill_mutation_review",
        ok=ok,
        stage=stage,
        error=error,
        data_dir=cron_data_dir(get_hermes_home(), config),
    )


def _active_policy_llm() -> Any:
    current = _current_home_policy()
    return current[0].runtime_llm() if current is not None else None


_release_host_policies: Callable[[], None] | None = None


def register_home_policies(
    home: Path, provider: SanaeMemProvider
) -> Callable[[], None]:
    global _release_host_policies

    def active() -> bool:
        return _current_home_policy() is not None

    def release() -> None:
        global _release_host_policies
        with _home_policy_lock:
            stack = _policy_homes[home]
            stack.remove(provider)
            if not stack:
                del _policy_homes[home]
            if not _policy_homes and _release_host_policies is not None:
                _release_host_policies()
                _release_host_policies = None

    with _home_policy_lock:
        first = not _policy_homes
        _policy_homes.setdefault(home, []).append(provider)
        if first:
            try:
                _release_host_policies = bind_host_callbacks(
                    (
                        "cognitive_prompt_policy",
                        ViveMindCognitivePromptPolicy(_home_policy_config),
                    ),
                    ("inbound_merge_policy", ViveMindInboundMergePolicy(active=active)),
                    (
                        "group_context_policy",
                        ViveMindGroupContextPolicy(_home_policy_config),
                    ),
                    (
                        "group_reply_policy",
                        ViveMindGroupReplyPolicy(
                            _home_policy_config,
                            host_function("GroupReplyDecision") or (lambda **_: None),
                        ),
                    ),
                    (
                        "memory_mutation_gate",
                        ViveMindMemoryMutationGate(
                            llm_getter=_active_policy_llm,
                            on_review_status=_write_skill_review_status,
                            resident_write_router=_route_resident_write,
                            active=active,
                        ),
                    ),
                    policies=True,
                )
            except BaseException:
                release()
                raise
    return release
