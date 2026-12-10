"""Private autonomous turns on the host's detached Gateway runtime."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import logging
import sqlite3
from pathlib import Path
from threading import Condition
from time import monotonic, time
from typing import TYPE_CHECKING, Any, Callable, Iterator

from ..cognitive.state.contracts import StateRenderContext, TurnScope, TurnStateSnapshot
from ..governance.account_binding import maintainer_anchor, read_memory_identity
from ..governance.free_think_state import (
    PRIVATE_EXECUTOR, VerifiedPersonalCron, current_personal_cron,
    is_bedtime_goodnight_job, is_private_wake_job, private_wake_script_facts,
)
from ..governance.prompt_presenter import render_private_or_cron_turn
from ..governance.source_context import daily_profile_key
from sanae_mem.governance.runtime_registry import register_managed_wake_binding, wake_watch_writer_scope
from ..infra import host_bridge
from ..infra.clock import sleep_day_date
from datetime import timedelta
from ..infra.textutil import _bool
from ..storage.sleep_rhythm_store import read_sleep_rhythm
from .scheduled import (
    CronSettlementKey, PRIVATE_MEME_TOOL, PRIVATE_MEME_TOOLSET, capture_cron_snapshot, cron_data_dir,
)
if TYPE_CHECKING:
    from hermes_host_contracts import ConversationSnapshot, ManagedCronResult, ManagedCronTurn
    from .provider import SanaeMemProvider


logger = logging.getLogger(__name__)
_NOTEBOOK_TOOL = "sanae_notebook_read"
_PRIVATE_TOOLSETS = ("web", "skills", "vision", "image_gen", "bilibili_explore", "sanae_free_think_diary", PRIVATE_MEME_TOOLSET)
_PRIVATE_TOOLS = frozenset({
    "web_search", "web_extract", "skills_list", "skill_view", "vision_analyze", "image_generate",
    "bilibili_explore", "sanae_free_think_diary", _NOTEBOOK_TOOL, PRIVATE_MEME_TOOL,
})


@dataclass(frozen=True)
class AutonomousImageAuthority:
    parent: ConversationSnapshot
    owner: str


_autonomous_image: ContextVar[AutonomousImageAuthority | None] = ContextVar("vivemind_autonomous_image", default=None)


def current_autonomous_image_authority() -> AutonomousImageAuthority | None:
    return _autonomous_image.get()


@contextmanager
def _autonomous_image_scope(parent: ConversationSnapshot, owner: str) -> Iterator[None]:
    token = _autonomous_image.set(AutonomousImageAuthority(parent, owner))
    try:
        yield
    finally:
        _autonomous_image.reset(token)


class PrivateWakeQueue:
    """Give finished artifacts first claim when a private wake finishes."""

    def __init__(self) -> None:
        self._condition = Condition()
        self._running = False
        self._callbacks = 0

    @contextmanager
    def enter(self, *, callback: bool, should_stop: Callable[[], bool]) -> Iterator[bool]:
        deadline = monotonic() + 8 * 60
        acquired = False
        with self._condition:
            if callback:
                self._callbacks += 1
            try:
                while self._running or (not callback and self._callbacks):
                    remaining = deadline - monotonic()
                    if should_stop() or remaining <= 0:
                        break
                    self._condition.wait(min(remaining, 1.0))
                else:
                    acquired = not should_stop()
                    if acquired:
                        self._running = True
            finally:
                if callback:
                    self._callbacks -= 1
                    self._condition.notify_all()
        try:
            yield acquired
        finally:
            if acquired:
                with self._condition:
                    self._running = False
                    self._condition.notify_all()


@contextmanager
def wake_watch_receipts(
    provider: SanaeMemProvider, home: Path, config: dict[str, Any], *, session_id: str, enabled: bool,
) -> Iterator[None]:
    if not enabled:
        yield
        return
    execution = host_bridge.verified_cron_envelope()
    if (
        execution is None or not execution.verified or execution.cancelled or not execution.is_runnable
        or execution.session_id != session_id or execution.activity_class != "action"
        or not execution.profile_home or Path(execution.profile_home).resolve() != home.resolve()
    ):
        raise PermissionError("Wake watch receipts require the current verified execution")
    worker = provider.open_runtime_worker(home, config, session_id=session_id, platform="cron", agent_context="cron")
    try:
        with wake_watch_writer_scope(home, session_id, worker):
            yield
    finally:
        worker.shutdown()


def _notebook_schema() -> dict[str, Any]:
    return {
        "name": _NOTEBOOK_TOOL,
        "description": "看看自己的专题笔记和参考图。缺省 path 时列目录。",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "专题笔记本下的相对路径"}},
        },
    }


def _notebook_reader(home: Path, options: dict[str, Any]) -> dict[str, Any]:
    root = home / "memories" / "notebook"
    if root.resolve() != root:
        return {"error": "笔记本目录不在此档案里"}
    relative = options.get("path", "")
    if not isinstance(relative, str) or Path(relative).is_absolute():
        return {"error": "请使用笔记本内的相对路径"}
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        return {"error": "路径不在此笔记本内"}
    if path.is_dir():
        entries = sorted(
            str(child.relative_to(root)) for child in path.iterdir()
            if not child.name.startswith(".") and not child.is_symlink()
        )
        return {"entries": entries[:50]}
    if path.suffix.lower() != ".md" or not path.is_file():
        return {"error": "没有找到可读的笔记"}
    with path.open(encoding="utf-8") as stream:
        return {"text": stream.read(6000)}


def _sleeping(data_dir: Path, profile_key: str) -> bool:
    rhythm = read_sleep_rhythm(data_dir, profile_key)
    return rhythm is not None and rhythm.accepts_messages_at is not None


def _sanae_state_view(
    worker: SanaeMemProvider, scope: TurnScope, *, free_think: bool = False,
) -> tuple[TurnStateSnapshot, str]:
    hub = worker.inner_wiring.state_hub
    initial = TurnStateSnapshot(scope=scope, captured_at=time())
    snapshot = hub.collect_snapshot(scope, initial)
    if free_think:
        snapshot = worker.inner_wiring.collect_free_think(snapshot)
    private = replace(scope, scene="private_maintainer")
    companion = hub.partner_daily.collect(private, replace(initial, scope=private))
    companion = hub.impression.collect(private, companion)
    persona = worker.scope.inner_persona()
    view = StateRenderContext(
        is_maintainer=True, partner_name=persona.partner_name, partner_role=persona.partner_role,
    )
    slots = (
        *hub.render_blocks(snapshot, view), *hub.partner_daily.render(companion, view),
        *hub.impression.render(companion, view),
    )
    blocks = render_private_or_cron_turn(snapshot, slots, view, include_previous_tail=False)
    return snapshot, "\n\n".join(blocks)


def private_wake_prefix(worker: SanaeMemProvider, home: Path) -> str:
    """Assemble the static Sanae base prefix (active personality, USER/MEMORY/BEHAVIOR, SOUL at tail)."""
    resident_parts: list[str] = []
    personality = host_bridge.load_profile_personality_prompt(home)
    if personality:
        resident_parts.append(personality)
    body = worker.read_gate.sanae_wake_resident_and_behavior()
    if body.strip():
        resident_parts.append(body)
    soul = host_bridge.load_profile_soul_prompt(home)
    if soul:
        resident_parts.append(soul)
    if not resident_parts:
        resident_parts.append(f"你是{worker.scope.inner_persona().name}。")
    return "\n\n".join(resident_parts)


def build_sanae_wake_base(
    worker: SanaeMemProvider,
    home: Path,
    *,
    owner: str,
    session_id: str,
    profile: str,
    turn_id: str = "",
    free_think: bool = False,
) -> tuple[TurnStateSnapshot | None, str, str]:
    """Build ONE unified Sanae base (static base + [我眼中的世界] + [我内心的感受] with impression)."""
    prefix = private_wake_prefix(worker, home)
    if not owner:
        return None, prefix, ""
    data_dir = cron_data_dir(home, worker.runtime_config(home))
    scope = TurnScope(
        profile_home=home,
        data_dir=data_dir,
        profile_key=daily_profile_key(home),
        session_id=session_id,
        turn_id=turn_id,
        scene="personal_cron",
        read_owner_keys=(owner,),
        write_owner_key=owner,
        commitment_owner_keys=(owner,),
        is_maintainer=True,
        profile=profile,
    )
    snapshot, view = _sanae_state_view(worker, scope, free_think=free_think)
    return snapshot, prefix, view


def _private_wake_instructions(
    execution: Any,
    context: Any,
    identity: Any,
    *,
    bedtime_goodnight: bool,
    view: str,
) -> str:
    if bedtime_goodnight:
        instructions = (
            "快到这一天歇下睡觉的点了。前情是回想，眼下没有人刚向你开口。"
            "如果今晚还没道过晚安、想轻声跟对方说句晚安或收个尾，就直接说那句；"
            "如果已经说过、对方在忙或自己想直接安静歇着，回应 [SILENT]。"
        )
    else:
        instructions = (
            "现在是你自己的片刻。前情是回想，眼下没有人刚向你开口。顺着当下的兴致过。"
            "想对熟人说什么，就直接说那句。想自己待一会儿，回应 [SILENT]。"
        )
        if identity.is_free_think:
            instructions += (
                "想逛逛、翻翻笔记、画张小画或者单纯发会儿呆都行，不必特意做什么；"
                "想弄清的事查明白就可以放下，见闻留给自己也好。"
            )
        else:
            facts = private_wake_script_facts(execution.job_spec, context)
            if facts:
                instructions += "\n\n定时脚本记录。没有观察到消息，不能由此判断对方睡了或醒了。\n" + "\n".join(facts)
    return f"{instructions}\n\n{view}" if view else instructions


def _run_private_wake(home: Path, provider: SanaeMemProvider, turn: ManagedCronTurn) -> ManagedCronResult:
    from os import environ

    execution = turn.execution
    config = provider.runtime_config(home)
    owner = maintainer_anchor(config)
    if (
        Path(execution.profile_home).resolve() != home or _bool(config.get("shadow"), False)
        or not is_private_wake_job(execution.job_spec, owner)
    ):
        return host_bridge.wake_cron_result("failed", "private_wake_unverified")
    identity = current_personal_cron(config, execution.session_id)
    if identity is None:
        return host_bridge.wake_cron_result("failed", "private_wake_owner_unverified")
    related = read_memory_identity(config, environ)
    actors = frozenset(actor for actor in (related.user_id, related.user_id_alt) if actor)
    if not actors or not related.platform:
        return host_bridge.wake_cron_result("failed", "private_wake_route_unconfigured")
    parent = host_bridge.wake_parent(
        home, profile=execution.profile, platform=related.platform, actor_ids=actors,
        scope_id=related.scope_id, session_key=execution.bound_session_key, session_id=execution.bound_session_id,
    )
    if parent is None:
        return host_bridge.wake_cron_result("deferred", "private_wake_parent_unavailable")

    route = parent.route
    data_dir = cron_data_dir(home, config)
    key = CronSettlementKey(home, data_dir, execution.job_id, execution.execution_id)
    if _sleeping(data_dir, key.params[0]) or turn.should_stop():
        return host_bridge.wake_cron_result("deferred", "private_wake_sleeping")
    scope = TurnScope(
        home, data_dir, key.params[0], execution.session_id, key.turn_id, "personal_cron",
        read_owner_keys=(owner,), write_owner_key=owner, commitment_owner_keys=(owner,),
        is_maintainer=True, cron_job_id=execution.job_id, cron_execution_id=execution.execution_id,
        platform=route.platform, session_key=route.session_key, chat_id=route.chat_id,
        chat_type="dm", sender_id=route.sender_id, sender_id_alt=route.sender_id_alt,
        scope_id=route.scope_id, thread_id=route.thread_id, profile=route.profile,
    )

    worker = provider.open_runtime_worker(home, config, session_id=execution.session_id,
                                          platform="cron", agent_context="cron", read_only=True)
    try:
        author = route.sender_id_alt or route.sender_id
        if not worker.scope.is_grounded_evidence_owner(route.profile, route.platform, author, route.scope_id, owner):
            return host_bridge.wake_cron_result("failed", "private_wake_binding_changed")
        if identity.is_free_think and not execution.job_metadata.get("night_plan_day"):
            prior = (sleep_day_date(time()) - timedelta(days=1)).isoformat()
            plan = worker.sqlite.fetchone(
                "SELECT 1 FROM sleep_wake_claims WHERE profile=? AND owner_key=? AND sleep_day=? "
                "AND (status='completed' OR (status='failed' AND last_error<>'' AND last_error NOT LIKE 'schedule:%'))",
                (execution.profile, owner, prior),
            )
            if plan is not None:
                return host_bridge.wake_cron_result("deferred", "day_already_planned")
        snapshot, view = _sanae_state_view(worker, scope, free_think=identity.is_free_think)
        prefix = private_wake_prefix(worker, home)
    finally:
        worker.shutdown()

    bedtime_goodnight = is_bedtime_goodnight_job(execution.job_spec, owner)
    instructions = _private_wake_instructions(
        execution, turn.context, identity, bedtime_goodnight=bedtime_goodnight, view=view,
    )
    use_free_think_tools = identity.is_free_think and not bedtime_goodnight
    tools = _PRIVATE_TOOLS if use_free_think_tools else frozenset()
    with (
        _autonomous_image_scope(parent, owner),
        wake_watch_receipts(provider, home, config, session_id=execution.session_id, enabled="bilibili_explore" in tools),
    ):
        result = host_bridge.run_wake_model(home, host_bridge.WakeModelInput(
            "private_owner", execution.session_id, f"cron:{execution.job_id}:{execution.execution_id}",
            instructions, prefix, tools, _PRIVATE_TOOLSETS if use_free_think_tools else (), parent,
            _notebook_schema() if use_free_think_tools else None,
            (lambda args, _: _notebook_reader(home, args)) if use_free_think_tools else None,
        ))

    def still_allowed() -> bool:
        current = host_bridge.verified_cron_envelope()
        return bool(
            not turn.should_stop() and current is not None and current.verified
            and current.execution_id == execution.execution_id and current.bound_owner == owner
            and maintainer_anchor(provider.runtime_config(home)) == owner
            and not _sleeping(data_dir, key.params[0])
        )

    text = result.text.strip()
    if not text:
        return host_bridge.wake_cron_result("failed", "private_wake_empty_response", agent_started=True)
    if text.partition("\n")[0].strip() == "[CRON_FAILURE]":
        return host_bridge.wake_cron_result("failed", "private_wake_model_reported_failure", agent_started=True)

    capture_cron_snapshot(
        provider, key, identity, assistant_response=result.text,
        conversation_history=list(result.messages), observed_snapshot=snapshot,
    )
    if result.text.strip() == "[SILENT]":
        return host_bridge.wake_cron_result("silent", agent_started=True)
    sent = host_bridge.send_wake_message(
        home, parent, delivery_id=key.turn_id, text=result.text,
        still_allowed=still_allowed, reasoning=host_bridge.extract_detached_reasoning(result.messages),
    )
    if sent.status == "delivered":
        host_bridge.record_wake_cron_delivery(turn, parent, sent)
        return host_bridge.wake_cron_result("completed", agent_started=True)
    if sent.status == "stale":
        return _recheck_once_after_watermark_advance(
            home, provider, turn, parent=parent, snapshot=snapshot, key=key,
            identity=identity, prefix=prefix, view=view, draft=text,
            actors=actors, platform=related.platform, still_allowed=still_allowed,
        )
    return host_bridge.wake_cron_result("failed", sent.error or sent.status, agent_started=True)


def _recheck_once_after_watermark_advance(
    home: Path,
    provider: SanaeMemProvider,
    turn: ManagedCronTurn,
    *,
    parent: ConversationSnapshot,
    snapshot: TurnStateSnapshot,
    key: CronSettlementKey,
    identity: VerifiedPersonalCron,
    prefix: str,
    view: str,
    draft: str,
    actors: frozenset[str],
    platform: str,
    still_allowed: Callable[[], bool],
) -> ManagedCronResult:
    """Do at most one lightweight recheck when maintainer messages advance parent watermark."""
    if not still_allowed():
        return host_bridge.wake_cron_result("silent", agent_started=True)
    execution = turn.execution
    fresh_parent = host_bridge.wake_parent(
        home, profile=execution.profile, platform=platform, actor_ids=actors,
        scope_id=parent.route.scope_id, session_key=parent.route.session_key, session_id=parent.route.session_id,
    )
    if (
        fresh_parent is None
        or fresh_parent.route != parent.route
        or fresh_parent.watermark == parent.watermark
    ):
        return host_bridge.wake_cron_result("silent", agent_started=True)

    recheck_instructions = (
        f"刚才你原本想发一句：「{draft[:300]}」。就在刚才对方发来了新消息（见下方最新对话）。"
        "轻看一眼现在的新对话：如果自然顺着接得上，就回一句新的；觉得不合适或不用再提，就只回复 [SILENT]。"
    )
    if view:
        recheck_instructions += "\n\n" + view
    try:
        recheck = host_bridge.run_wake_model(home, host_bridge.WakeModelInput(
            "private_owner", execution.session_id, f"cron:{execution.job_id}:{execution.execution_id}:recheck",
            recheck_instructions, prefix, frozenset(), (), fresh_parent, max_iterations=2,
        ))
    except (PermissionError, RuntimeError) as exc:
        logger.warning("sanae_mem: private wake recheck failed (%s)", type(exc).__name__)
        return host_bridge.wake_cron_result("failed", f"recheck:{type(exc).__name__}", agent_started=True)

    recheck_text = recheck.text.strip()
    if recheck_text == "[SILENT]":
        return host_bridge.wake_cron_result("silent", agent_started=True)
    if not recheck_text or recheck_text.partition("\n")[0].strip() == "[CRON_FAILURE]":
        logger.warning("sanae_mem: private wake recheck returned empty or failure marker")
        return host_bridge.wake_cron_result("failed", "recheck_invalid_output", agent_started=True)

    capture_cron_snapshot(
        provider, key, identity, assistant_response=recheck.text,
        conversation_history=list(recheck.messages), observed_snapshot=snapshot,
    )
    recheck_sent = host_bridge.send_wake_message(
        home, fresh_parent, delivery_id=key.turn_id, text=recheck.text, still_allowed=still_allowed,
        reasoning=host_bridge.extract_detached_reasoning(recheck.messages),
    )
    if recheck_sent.status == "delivered":
        host_bridge.record_wake_cron_delivery(turn, fresh_parent, recheck_sent)
        return host_bridge.wake_cron_result("completed", agent_started=True)
    if recheck_sent.status == "stale":
        return host_bridge.wake_cron_result("silent", agent_started=True)
    return host_bridge.wake_cron_result("failed", recheck_sent.error or recheck_sent.status, agent_started=True)


def register_private_wakes(
    home: Path, provider: SanaeMemProvider, queue: PrivateWakeQueue,
) -> Callable[[], None]:
    def run(turn: ManagedCronTurn) -> ManagedCronResult:
        def _status_dir() -> Path:
            try:
                return cron_data_dir(home, provider.runtime_config(home))
            except (OSError, RuntimeError, ValueError):
                return home / "sanae-mem"

        with queue.enter(callback=False, should_stop=turn.should_stop) as active:
            if not active:
                return host_bridge.wake_cron_result("deferred", "private_wake_busy")
            try:
                verdict = _run_private_wake(home, provider, turn)
            except (PermissionError, OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                logger.warning("sanae_mem: private wake failed (%s)", type(exc).__name__)
                provider.status_store.write_maintenance(
                    "internal_wake", ok=False, stage="run", error=type(exc).__name__,
                    data_dir=_status_dir(), track_recovery=True, transport=True,
                )
                return host_bridge.wake_cron_result("failed", type(exc).__name__)
            if verdict.outcome in {"completed", "silent"}:
                provider.status_store.write_maintenance(
                    "internal_wake", ok=True, stage="run",
                    data_dir=_status_dir(), track_recovery=True, transport=True,
                )
            elif verdict.outcome == "failed":
                provider.status_store.write_maintenance(
                    "internal_wake", ok=False, stage="run",
                    error=verdict.detail or "private_wake_failed",
                    data_dir=_status_dir(), track_recovery=True, transport=True,
                )
            return verdict

    return register_managed_wake_binding(home, PRIVATE_EXECUTOR, run)
