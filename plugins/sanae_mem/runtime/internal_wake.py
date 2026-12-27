"""Private autonomous turns on the host's detached Gateway runtime."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from functools import partial
from os import environ
from pathlib import Path
from threading import Condition, Lock
from time import monotonic, time
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal

from sanae_mem.governance.runtime_registry import (
    register_managed_wake_binding,
    wake_watch_writer_scope,
)

from ..cognitive.state.contracts import TurnStateSnapshot
from ..cognitive.state.impressions import collect_impression
from ..cognitive.turn import (
    collect_daily,
    collect_free_think,
    collect_snapshot,
)
from ..domains.commitments import extract_delivered_tool_results
from ..governance.account_binding import (
    MemoryIdentity,
    maintainer_anchor,
    read_memory_identity,
)
from ..governance.free_think_state import (
    PRIVATE_EXECUTOR,
    is_bedtime_goodnight_job,
    private_wake_script_facts,
)
from ..governance.prompt_presenter import render_private_or_cron_turn
from ..governance.source_context import daily_profile_key, self_attribution
from ..governance.turn_authority import (
    NOTEBOOK_TOOL,
    TurnAuthority,
    current_personal_cron,
    image_wake_authority,
    live_execution,
    private_wake_authority,
    private_wake_eligible,
    silent_wake_authority,
    wake_base_scope,
)
from ..infra import host_bridge
from ..infra.atomic_io import file_lock
from ..infra.chat_scope import ChatScope
from ..infra.clock import shanghai_datetime, sleep_day_date, sleep_day_iso
from ..infra.status_store import write_component_status
from ..infra.textutil import _bool
from ..storage.background_tasks import BackgroundTasks, submit_background_job
from ..storage.database import connect_readonly, read_sleep_rhythm
from .scheduled import (
    CronOccurrence,
    bound_runtime_config,
    capture_cron_snapshot,
    cron_data_dir,
)

if TYPE_CHECKING:
    from hermes_host_contracts import (
        BackgroundImageGrant,
        BackgroundImageTask,
        BoundDeliveryResult,
        ConversationSnapshot,
        DeliveryReceipt,
        DetachedTurnResult,
        DirectConversationIdentity,
        DirectConversationRoute,
        ManagedCronResult,
        ManagedCronTurn,
        Prelude,
        TurnEnvelope,
    )

    from .provider import Runtime, SanaeMemProvider


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AutonomousImageAuthority:
    parent: ConversationSnapshot
    owner: str


_autonomous_image: ContextVar[AutonomousImageAuthority | None] = ContextVar(
    "vivemind_autonomous_image", default=None
)

_DETACHED_HANDOFF_TTL_SECONDS = 3600.0


@dataclass
class _DetachedHandoff:
    tools: tuple[dict[str, Any], ...]
    claimed: bool = False


_handoff_lock = Lock()
_detached_handoffs: dict[tuple[Path, str, str], _DetachedHandoff] = {}
_delivery_owned_turns: dict[tuple[Path, str], float] = {}


def _prune_delivery_owned_turns(now: float) -> None:
    cutoff = now - _DETACHED_HANDOFF_TTL_SECONDS
    for key, stamp in list(_delivery_owned_turns.items()):
        if stamp < cutoff:
            del _delivery_owned_turns[key]


def begin_detached_handoff(
    home: Path,
    session_id: str,
    delivery_id: str,
    tool_results: Sequence[Mapping[str, Any]],
) -> None:
    """Attach verified tool/image evidence for a synchronous detached receipt."""
    if not session_id or not delivery_id:
        return
    key = (home.resolve(), session_id, delivery_id)
    frozen = tuple(dict(item) for item in tool_results)
    with _handoff_lock:
        _detached_handoffs[key] = _DetachedHandoff(frozen)


def peek_detached_evidence(
    home: Path, session_id: str, delivery_id: str
) -> tuple[dict[str, Any], ...]:
    key = (home.resolve(), session_id, delivery_id)
    with _handoff_lock:
        handoff = _detached_handoffs.get(key)
        return tuple(dict(item) for item in handoff.tools) if handoff else ()


def mark_detached_claimed(home: Path, session_id: str, delivery_id: str) -> None:
    resolved = home.resolve()
    now = monotonic()
    with _handoff_lock:
        _prune_delivery_owned_turns(now)
        if delivery_id:
            _delivery_owned_turns[(resolved, delivery_id)] = now
        if session_id and delivery_id:
            if handoff := _detached_handoffs.get((resolved, session_id, delivery_id)):
                handoff.claimed = True


def finish_detached_handoff(home: Path, session_id: str, delivery_id: str) -> bool:
    key = (home.resolve(), session_id, delivery_id)
    with _handoff_lock:
        handoff = _detached_handoffs.pop(key, None)
        return handoff.claimed if handoff is not None else False


def is_delivery_owned_turn(home: Path, turn_id: str) -> bool:
    if not turn_id:
        return False
    now = monotonic()
    with _handoff_lock:
        _prune_delivery_owned_turns(now)
        return (home.resolve(), turn_id) in _delivery_owned_turns


def is_detached_delivery_turn(
    home: Path,
    turn_id: str,
    *,
    message_ids: Collection[str] = (),
) -> bool:
    """Return True when the host detached_delivery ledger records *turn_id* as claimed or delivered."""
    if not turn_id:
        return False
    db_path = home.resolve() / "detached_delivery.db"
    if not db_path.is_file():
        return False
    try:
        with closing(connect_readonly(db_path)) as conn:
            row = conn.execute(
                "SELECT status, message_id FROM detached_delivery WHERE delivery_id=?",
                (turn_id,),
            ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return False
        logger.warning(
            "sanae_mem: detached_delivery ledger read failed (%s)", type(exc).__name__
        )
        return False
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "sanae_mem: detached_delivery ledger read failed (%s)", type(exc).__name__
        )
        return False
    if row is None:
        return False
    status = str(row["status"] or "")
    if status in {"sending", "unknown"}:
        return True
    if status == "delivered":
        recorded_id = str(row["message_id"] or "")
        return not (message_ids and recorded_id and recorded_id not in message_ids)
    return False


def detached_image_evidence(home: Path, delivery_id: str) -> tuple[dict[str, Any], ...]:
    """Read persisted image metadata when a detached receipt arrives without an active handoff."""
    if not delivery_id.startswith("image:"):
        return ()
    from hermes_host_contracts import get_background_image

    task = get_background_image(home, delivery_id.removeprefix("image:"))
    if task is None or not task.path:
        return ()
    return (_image_tool_evidence(task, delivery_id),)


def _image_tool_evidence(task: BackgroundImageTask, delivery_id: str) -> dict[str, Any]:
    return {
        "name": "image_generate",
        "tool_call_id": delivery_id,
        "turn_id": delivery_id,
        "ok": True,
        "success": True,
        "status": "delivered",
        "content": json.dumps(
            {
                "ok": True,
                "success": True,
                "status": "delivered",
                "image": task.path,
                "summary": f"后台画图已完成并已实际送达对方。题意：{task.prompt[:400]}",
            },
            ensure_ascii=False,
        ),
    }


def merge_wake_messages(
    first: Sequence[Mapping[str, Any]],
    recheck: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    """Preserve first-pass tool calls/evidence when a zero-tool recheck rewrites the draft."""
    if not recheck:
        return tuple(first)
    start = next(
        (
            index + 1
            for index in range(len(recheck) - 1, -1, -1)
            if recheck[index].get("role") == "user"
        ),
        0,
    )
    tail = tuple(
        row
        for row in recheck[start:]
        if isinstance(row, Mapping) and row.get("role") in {"assistant", "tool"}
    )
    return (*first, *tail)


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
    def enter(
        self, *, callback: bool, should_stop: Callable[[], bool]
    ) -> Iterator[bool]:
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


def run_detached_wake(
    authority: TurnAuthority,
    instructions: str,
    system_prompt: str,
    *,
    parent: ConversationSnapshot | None = None,
    prelude: Prelude | None = None,
    watch_reader: Runtime | None = None,
    max_iterations: int = 12,
) -> DetachedTurnResult:
    from hermes_host_contracts import RestrictedTurnPolicy, run_profile_restricted_turn

    scope = authority.scope
    audience = authority.wake_audience
    notebook = NOTEBOOK_TOOL in authority.allowed_tools
    if audience == "private_owner":
        if parent is None:
            raise PermissionError("Private wake requires a verified parent")
    elif (
        audience not in {"public_clean", "no_outbound"}
        or parent is not None
        or notebook
        or prelude is not None
    ):
        raise PermissionError(
            "Independent wake requires a public context without custom actions"
        )

    authority.validate_wake(audience)
    home = scope.profile_home
    policy = RestrictedTurnPolicy(
        audience=audience,
        system_prompt=system_prompt,
        override_system_prompt=parent is None,
        allowed_tools=authority.allowed_tools,
        action_tool_name=NOTEBOOK_TOOL if notebook else "",
        action_tool_schema=_notebook_schema() if notebook else None,
        action_dispatcher=(lambda args, _: _notebook_reader(home, args))
        if notebook
        else None,
        child_tools_by_parent_tool=authority.child_tools_by_parent_tool,
        enable_memory_provider=authority.enable_memory_provider,
    )

    def run() -> DetachedTurnResult:
        return run_profile_restricted_turn(
            home,
            instructions=instructions,
            policy=policy,
            session_id=scope.session_id,
            task_id=scope.turn_id,
            toolsets=authority.toolsets,
            parent=parent,
            max_iterations=max_iterations,
            prelude=prelude,
        )

    if watch_reader is None:
        return run()
    owner = maintainer_anchor(watch_reader.config)
    live = live_execution(home, scope.session_id)
    if live is None:
        raise PermissionError(
            "Wake watch receipts require the current verified execution"
        )
    # The receipt writer opens under the occurrence's authority. The restricted model
    # never receives these capabilities, including when its tools only search or browse.
    context = copy_context()
    stack = ExitStack()
    writer = None

    def open_writer() -> Runtime:
        nonlocal writer
        if writer is None:
            config_now = bound_runtime_config(
                watch_reader, home, owner, watch_reader.data_dir
            )
            if config_now is None:
                raise PermissionError("Wake watch profile changed before receipt")
            writer = context.run(
                stack.enter_context,
                watch_reader.open_runtime(
                    home,
                    config_now,
                    session_id=live.session_id,
                    platform="cron",
                    agent_context="cron",
                ),
            )
        return writer

    try:
        with wake_watch_writer_scope(
            home, live.session_id, live.bound_owner, watch_reader, open_writer
        ):
            return run()
    finally:
        context.run(stack.close)


def _notebook_schema() -> dict[str, Any]:
    return {
        "name": NOTEBOOK_TOOL,
        "description": "看看自己的专题笔记和参考图。缺省 path 时列目录。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "专题笔记本下的相对路径"}
            },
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
            str(child.relative_to(root))
            for child in path.iterdir()
            if not child.name.startswith(".") and not child.is_symlink()
        )
        return {"entries": entries[:50]}
    if path.suffix.lower() != ".md" or not path.is_file():
        return {"error": "没有找到可读的笔记"}
    with path.open(encoding="utf-8") as stream:
        return {"text": stream.read(6000)}


def profile_hold_until(
    data_dir: Path,
    profile_key: str,
    *,
    now: float | None = None,
    busy: bool | Callable[[], bool] = False,
) -> float | None:
    rhythm = read_sleep_rhythm(data_dir, profile_key)
    if rhythm is None:
        return None
    if now is not None:
        rhythm = rhythm.projected(now, busy=busy() if callable(busy) else busy)
    return rhythm.accepts_messages_at


def _wake_can_send(
    provider: SanaeMemProvider,
    home: Path,
    data_dir: Path,
    owner: str,
    *,
    allowed: Callable[[Mapping[str, object]], bool] | None = None,
) -> bool:
    config = bound_runtime_config(provider, home, owner, data_dir)
    return (
        config is not None
        and (allowed is None or allowed(config))
        and profile_hold_until(data_dir, daily_profile_key(home)) is None
    )


def wake_parent_identity(
    binding: MemoryIdentity,
    profile: str,
    *,
    session_key: str = "",
    session_id: str = "",
) -> DirectConversationIdentity | None:
    from hermes_host_contracts import DirectConversationIdentity

    actors = frozenset(filter(None, (binding.user_id, binding.user_id_alt)))
    if not binding.platform or not actors:
        return None
    return DirectConversationIdentity(
        profile, binding.platform, actors, binding.scope_id, session_key, session_id
    )


def build_sanae_wake_base(
    worker: Runtime,
    authority: TurnAuthority,
    *,
    free_think: bool = False,
) -> tuple[TurnStateSnapshot | None, str, str]:
    scope = authority.scope
    home = scope.profile_home
    personality = host_bridge.host_function("load_profile_personality_prompt")
    soul = host_bridge.host_function("load_profile_soul_prompt")
    prefix = (
        "\n\n".join(
            part
            for part in (
                personality(home) if personality else None,
                worker.read_gate.system_prompt_block(wake=authority),
                soul(home) if soul else None,
            )
            if isinstance(part, str) and part.strip()
        )
        or f"你是{worker.settings.persona.name}。"
    )
    if not scope.write_owner_key:
        return None, prefix, ""
    initial = TurnStateSnapshot(scope=scope, captured_at=time())
    snapshot = collect_snapshot(worker, initial)
    if free_think:
        snapshot = collect_free_think(worker, snapshot)
    persona = worker.settings.persona
    # Companion blocks are display-only. Keep them out of the settlement snapshot.
    blocks = render_private_or_cron_turn(
        snapshot,
        partner_name=persona.partner_name,
        partner_role=persona.partner_role,
        companion=collect_impression(scope, collect_daily(worker, initial)),
    )
    return snapshot, prefix, "\n\n".join(blocks)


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
            "现在是你自己的片刻。前情是回想，眼下没有人刚向你开口，顺着当下的兴致自己安排。"
            "有话想对熟人说，就直接说那句；不想发消息，回应 [SILENT]。"
            "前情或稍早已经提过的同一句玩笑，隔几小时不必再拿出来重复说。"
            "只说自己真做过、真看过或眼下真正在想的事，"
            "没实际看过的视频、番剧或作品别顺口编出观看进度，也别把没聊过的事说成对方提过。"
        )
        if identity.is_free_think:
            instructions += (
                "想逛逛 B 站、上网查点好奇的事、翻翻笔记、画张小画、写两句日记，"
                "或者单纯歇会儿，都由你自己定。"
                "查到的东西和刷到的见闻本来就是满足自己的，看完弄明白、收进心里，"
                "直接回应 [SILENT] 就行。"
                "真碰到特别好玩、眼下开口也自然的事想拉熟人一起看时，"
                "顺着那股兴致只抛出最反常识、最让人好奇的那一点（或顺手带链接一起看），"
                "把背后的原理和来龙去脉留白，等对方接茬再细聊。"
            )
        else:
            facts = private_wake_script_facts(execution.job_spec, context)
            if facts:
                instructions += (
                    "\n\n定时脚本记录。没有观察到消息，不能由此判断对方睡了或醒了。\n"
                    + "\n".join(facts)
                )
    return f"{instructions}\n\n{view}" if view else instructions


def _run_private_wake(
    home: Path, provider: SanaeMemProvider, turn: ManagedCronTurn
) -> ManagedCronResult:
    from hermes_host_contracts import (
        ManagedCronResult,
        deliver_bound_direct_message,
        detached_delivery_status,
        find_bound_direct_conversation,
    )

    execution = turn.execution
    config = provider.runtime_config(home)
    owner = maintainer_anchor(config)
    if not private_wake_eligible(
        home, execution.profile_home, config, execution.job_spec, owner
    ):
        return ManagedCronResult("failed", "private_wake_unverified")
    identity = current_personal_cron(config, execution.session_id)
    if identity is None:
        return ManagedCronResult("failed", "private_wake_owner_unverified")
    bedtime_goodnight = is_bedtime_goodnight_job(execution.job_spec, owner)
    binding = wake_parent_identity(
        read_memory_identity(config, environ),
        execution.profile,
        session_key=execution.bound_session_key,
        session_id=execution.bound_session_id,
    )
    if binding is None:
        return ManagedCronResult("failed", "private_wake_route_unconfigured")
    parent = find_bound_direct_conversation(home, binding)
    if parent is None:
        return ManagedCronResult("deferred", "private_wake_parent_unavailable")

    route = parent.route
    data_dir = cron_data_dir(home, config)
    key = CronOccurrence(home, data_dir, execution.job_id, execution.execution_id)
    settle = partial(
        _settle_wake_delivery,
        provider,
        home,
        data_dir,
        owner,
        route,
        key.turn_id,
        record_activity=partial(_record_cron_send, key, owner, route),
    )
    if profile_hold_until(data_dir, key.profile_key) is not None or turn.should_stop():
        return ManagedCronResult("deferred", "private_wake_sleeping")
    scope = replace(
        wake_base_scope(
            home,
            data_dir,
            owner=owner,
            session_id=identity.session_id,
            profile=route.profile,
            turn_id=key.turn_id,
        ),
        cron_job_id=identity.job_id,
        cron_execution_id=identity.execution_id,
        chat=ChatScope(
            "private",
            platform=route.platform,
            actor=route.sender_id,
            actor_alt=route.sender_id_alt,
            session_key=route.session_key,
            chat_id=route.chat_id,
            chat_type="dm",
            session_id=execution.bound_session_id,
            scope_id=route.scope_id,
            thread_id=route.thread_id,
            profile=route.profile,
        ),
    )
    authority = private_wake_authority(
        identity,
        bedtime_goodnight=bedtime_goodnight,
        scope=scope,
    )

    with provider.open_runtime(
        home,
        config,
        session_id=execution.session_id,
        platform="cron",
        agent_context="cron",
        read_only=True,
    ) as worker:
        author = route.sender_id_alt or route.sender_id
        if not worker.is_grounded_evidence_owner(
            route.profile, route.platform, author, route.scope_id, owner
        ):
            return ManagedCronResult("failed", "private_wake_binding_changed")
        previous = detached_delivery_status(home, route, key.turn_id)
        if previous and previous.status == "delivered":
            settle(previous)
            return ManagedCronResult("completed", agent_started=True)
        if previous and (
            previous.status == "unknown"
            or (previous.status == "failed" and previous.retry_caption is None)
        ):
            return ManagedCronResult(
                "failed", previous.error or previous.status, agent_started=True
            )
        if identity.is_free_think and not execution.job_metadata.get("night_plan_day"):
            prior = (sleep_day_date(time()) - timedelta(days=1)).isoformat()
            plan = worker.sqlite.fetchone(
                "SELECT 1 FROM sleep_wake_claims WHERE profile=? AND owner_key=? AND sleep_day=? "
                "AND (status='completed' OR (status='failed' AND last_error<>'' AND last_error NOT LIKE 'schedule:%'))",
                (execution.profile, owner, prior),
            )
            if plan is not None:
                return ManagedCronResult("deferred", "day_already_planned")
        snapshot, prefix, view = build_sanae_wake_base(
            worker, authority, free_think=identity.is_free_think
        )
        instructions = _private_wake_instructions(
            execution,
            turn.context,
            identity,
            bedtime_goodnight=bedtime_goodnight,
            view=view,
        )
        with _autonomous_image_scope(parent, owner):
            result = run_detached_wake(
                authority,
                instructions,
                prefix,
                parent=parent,
                watch_reader=worker
                if "bilibili_explore" in authority.allowed_tools
                else None,
            )

    def still_allowed() -> bool:
        return not turn.should_stop() and _wake_can_send(
            provider,
            home,
            data_dir,
            owner,
            allowed=lambda current: (
                current_personal_cron(current, execution.session_id) == identity
            ),
        )

    first_result = result
    evidence_text = result.text
    evidence_messages: Sequence[Mapping[str, Any]] = result.messages

    def capture() -> None:
        capture_cron_snapshot(
            provider,
            key,
            identity,
            assistant_response=evidence_text,
            conversation_history=evidence_messages,
            observed_snapshot=snapshot,
        )

    def record_wake_activity(*, delivered: bool) -> None:
        _record_wake_activity(
            provider,
            key,
            owner=owner,
            session_id=execution.session_id,
            job_spec=execution.job_spec,
            bedtime_goodnight=bedtime_goodnight,
            messages=evidence_messages,
            delivered=delivered,
        )

    for attempt in (0, 1):
        text = result.text.strip()
        if error := _model_reply_error(text):
            return ManagedCronResult(
                "failed",
                "recheck_invalid_output" if attempt else f"private_wake_{error}",
                agent_started=True,
            )
        if text == "[SILENT]":
            evidence_text = result.text
            if attempt:
                evidence_messages = merge_wake_messages(
                    first_result.messages, result.messages
                )
            capture()
            record_wake_activity(delivered=False)
            return ManagedCronResult("silent", agent_started=True)
        evidence_text = result.text
        evidence_messages = (
            merge_wake_messages(first_result.messages, result.messages)
            if attempt
            else first_result.messages
        )
        tools = extract_delivered_tool_results(evidence_messages, turn_id=key.turn_id)
        begin_detached_handoff(home, route.session_id, key.turn_id, tools)
        try:
            sent = deliver_bound_direct_message(
                home,
                parent,
                delivery_id=key.turn_id,
                text=result.text,
                still_allowed=still_allowed,
                reasoning=host_bridge.extract_detached_reasoning(result.messages),
            )
        finally:
            claimed_by_delivery = finish_detached_handoff(
                home, route.session_id, key.turn_id
            )
        if sent.status == "delivered":
            capture()
            record_wake_activity(delivered=True)
            settle(sent, tools=tools, claimed_by_delivery=claimed_by_delivery)
            return ManagedCronResult("completed", agent_started=True)
        if sent.status != "stale":
            return ManagedCronResult(
                "failed", sent.error or sent.status, agent_started=True
            )
        if attempt or not still_allowed():
            break
        fresh = find_bound_direct_conversation(
            home,
            replace(
                binding,
                scope_id=route.scope_id,
                session_key=route.session_key,
                session_id=route.session_id,
            ),
        )
        if fresh is None or fresh.route != route or fresh.watermark == parent.watermark:
            break
        parent = fresh
        instructions = (
            f"刚才你原本想发一句：「{text[:300]}」。就在刚才对方发来了新消息（见下方最新对话）。"
            "轻看一眼现在的新对话：如果自然顺着接得上，就回一句新的；觉得不合适或不用再提，就只回复 [SILENT]。"
        )
        try:
            result = run_detached_wake(
                silent_wake_authority(
                    scope=replace(authority.scope, turn_id=f"{scope.turn_id}:recheck")
                ),
                f"{instructions}\n\n{view}" if view else instructions,
                prefix,
                parent=parent,
                max_iterations=2,
            )
        except (PermissionError, RuntimeError) as exc:
            return ManagedCronResult(
                "failed", f"recheck:{type(exc).__name__}", agent_started=True
            )
    capture()
    return ManagedCronResult("silent", agent_started=True)


_TOOL_ERROR_STATUSES = frozenset(
    {
        "error",
        "failed",
        "failure",
        "quota_reached",
        "denied",
        "rejected",
        "timeout",
        "timed_out",
        "unavailable",
        "blocked",
    }
)
_TOOL_ERROR_PREFIXES = ("Error:", "error:", "Exception:", "Traceback", "Failed")


def _unwrap_untrusted_tool_result(text: str) -> str:
    stripped = text.strip()
    while stripped.startswith("<untrusted_tool_result"):
        close_tag = stripped.find(">")
        if close_tag == -1:
            break
        inner = stripped[close_tag + 1 :]
        if inner.endswith("</untrusted_tool_result>"):
            inner = inner[: -len("</untrusted_tool_result>")]
        inner = inner.strip()
        if (
            inner.startswith(
                "The following content was retrieved from an external source."
            )
            and "\n\n" in inner
        ):
            _, inner = inner.split("\n\n", 1)
            inner = inner.strip()
        stripped = inner
    return stripped


def _parse_tool_payload(
    message: Mapping[str, Any],
) -> tuple[Mapping[str, Any] | None, str]:
    raw = message.get("content")
    if isinstance(raw, Mapping):
        return raw, ""
    if not isinstance(raw, str):
        return None, ""
    stripped = _unwrap_untrusted_tool_result(raw)
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return None, stripped
        if isinstance(parsed, Mapping):
            return parsed, stripped
    return None, stripped


def _tool_result_succeeded(
    message: Mapping[str, Any],
    payload: Mapping[str, Any] | None,
    text: str,
) -> bool:
    if (
        message.get("is_error") is True
        or message.get("ok") is False
        or message.get("success") is False
        or bool(message.get("error"))
    ):
        return False
    if payload is not None:
        if (
            payload.get("is_error") is True
            or payload.get("ok") is False
            or payload.get("success") is False
            or bool(payload.get("error"))
        ):
            return False
        status = payload.get("status")
        if isinstance(status, str) and status.strip().lower() in _TOOL_ERROR_STATUSES:
            return False
        results = payload.get("results")
        if isinstance(results, list):
            if not results:
                if payload.get("ok") is not True and payload.get("success") is not True:
                    return False
            elif all(
                isinstance(item, Mapping)
                and (
                    bool(item.get("error"))
                    or item.get("ok") is False
                    or item.get("success") is False
                )
                for item in results
            ):
                return False
        return True
    return bool(text) and not text.startswith(_TOOL_ERROR_PREFIXES)


def _image_generate_accepted(
    message: Mapping[str, Any],
    payload: Mapping[str, Any] | None,
) -> bool:
    if (
        message.get("is_error") is True
        or message.get("ok") is False
        or message.get("success") is False
        or bool(message.get("error"))
    ):
        return False
    source = payload if payload is not None else message
    return (
        source.get("status") == "accepted"
        and source.get("success") is True
        and not source.get("error")
    )


def _extract_verified_wake_actions(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    start = next(
        (
            index + 1
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], Mapping)
            and messages[index].get("role") == "user"
        ),
        0,
    )
    browsed = False
    image_started = False
    wrote_diary = False
    for message in messages[start:]:
        if not isinstance(message, Mapping) or message.get("role") != "tool":
            continue
        name = str(message.get("name") or message.get("tool_name") or "").strip()
        if not name:
            continue
        payload, text = _parse_tool_payload(message)
        if name.startswith("bilibili_") or name in {"web_search", "web_extract"}:
            if _tool_result_succeeded(message, payload, text):
                browsed = True
        elif name == "image_generate":
            if _image_generate_accepted(message, payload):
                image_started = True
        elif name == "sanae_free_think_diary":
            if _tool_result_succeeded(message, payload, text):
                wrote_diary = True
    actions: list[str] = []
    if browsed:
        actions.append("自己逛了会儿")
    if image_started:
        actions.append("在后台起了张画")
    if wrote_diary:
        actions.append("顺手写了两句日记")
    return tuple(actions)


def summarize_wake_activity(
    *,
    now_dt: datetime,
    job_spec: Mapping[str, Any],
    bedtime_goodnight: bool,
    messages: Sequence[Mapping[str, Any]],
    delivered: bool,
) -> str:
    stamp = now_dt.strftime("%H:%M")
    script = job_spec.get("script")
    if bedtime_goodnight:
        scene = "睡前"
    elif isinstance(script, str) and Path(script).name == "sanae_morning_facts.py":
        scene = "早间醒来"
    else:
        scene = "自己放空时"
    actions = _extract_verified_wake_actions(messages)
    if delivered:
        outcome = "给对方发了晚安" if bedtime_goodnight else "给对方发了消息"
        if actions:
            return f"{stamp} {scene}，{'、'.join(actions)}，{outcome}。"
        return f"{stamp} {scene}，{outcome}。"
    actions_text = "、".join(actions) if actions else "安静歇了会儿"
    return f"{stamp} {scene}，{actions_text}，没发消息打扰。"


def summarize_silent_wake_activity(
    *,
    now_dt: datetime,
    job_spec: Mapping[str, Any],
    bedtime_goodnight: bool,
    messages: Sequence[Mapping[str, Any]],
) -> str:
    return summarize_wake_activity(
        now_dt=now_dt,
        job_spec=job_spec,
        bedtime_goodnight=bedtime_goodnight,
        messages=messages,
        delivered=False,
    )


def _record_wake_activity(
    provider: SanaeMemProvider,
    key: CronOccurrence,
    *,
    owner: str,
    session_id: str,
    job_spec: Mapping[str, Any],
    bedtime_goodnight: bool,
    messages: Sequence[Mapping[str, Any]],
    delivered: bool,
) -> None:
    try:
        config_now = bound_runtime_config(provider, key.home, owner, key.data_dir)
        if config_now is None:
            return
        now_ts = time()
        now_dt = shanghai_datetime(now_ts)
        summary = summarize_wake_activity(
            now_dt=now_dt,
            job_spec=job_spec,
            bedtime_goodnight=bedtime_goodnight,
            messages=messages,
            delivered=delivered,
        )
        with provider.open_runtime(
            key.home,
            config_now,
            session_id=session_id,
            platform="cron",
            agent_context="cron",
        ) as writer:
            writer.daily_context.record_self_activity(
                owner_key=owner,
                profile_key=key.profile_key,
                slot=f"self_wake:{key.execution_id}",
                text=summary,
                day=sleep_day_iso(now_ts),
                now=now_dt.isoformat(timespec="seconds"),
                source_turn=key.turn_id,
            )
    except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
        logger.warning(
            "sanae_mem: wake self-activity record failed (%s)",
            type(exc).__name__,
        )


def _record_cron_send(
    key: CronOccurrence,
    owner: str,
    route: DirectConversationRoute,
    receipt: BoundDeliveryResult,
    stamp: float,
) -> None:
    from hermes_host_contracts import record_verified_cron_send

    with (
        file_lock(key.data_dir / "cron-state-settlement.lock"),
        host_bridge.hermes_home_scope(key.home),
    ):
        recorded = host_bridge.query_verified_cron_send_records(
            bound_owners=(owner,),
            activity_class="action",
            execution_id=key.execution_id,
            job_id=key.job_id,
            platform=route.platform,
            chat_id=route.chat_id,
            thread_id=route.thread_id,
            since_ts=stamp,
        )
        if not any(row.message_id == receipt.message_id for row in recorded):
            record_verified_cron_send(
                execution_id=key.execution_id,
                job_id=key.job_id,
                activity_class="action",
                bound_owner=owner,
                platform=route.platform,
                target=route.chat_id,
                chat_id=route.chat_id,
                thread_id=route.thread_id,
                delivered_at=stamp,
                delivered_text=receipt.delivered_text,
                message_id=receipt.message_id,
            )


def _model_reply_error(text: str) -> str:
    if not text:
        return "empty_response"
    return (
        "model_reported_failure"
        if text.split("\n", 1)[0].strip() == "[CRON_FAILURE]"
        else ""
    )


def register_private_wakes(
    home: Path,
    provider: SanaeMemProvider,
    queue: PrivateWakeQueue,
) -> Callable[[], None]:
    from hermes_host_contracts import ManagedCronResult

    def run(turn: ManagedCronTurn) -> ManagedCronResult:
        with queue.enter(callback=False, should_stop=turn.should_stop) as active:
            if not active:
                return ManagedCronResult("deferred", "private_wake_busy")
            try:
                verdict = _run_private_wake(home, provider, turn)
            except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                verdict = ManagedCronResult("failed", type(exc).__name__)
            if verdict.outcome != "deferred":
                error = (
                    (verdict.detail or "private_wake_failed")
                    if verdict.outcome == "failed"
                    else ""
                )
                _wake_status(provider, home, "internal_wake", "run", error)
            return verdict

    return register_managed_wake_binding(home, PRIVATE_EXECUTOR, run)


def _wake_status(
    provider: SanaeMemProvider,
    home: Path,
    component: str,
    stage: str,
    error: str = "",
    *,
    data_dir: Path | None = None,
) -> None:
    if error:
        logger.warning("sanae_mem: %s %s failed (%s)", component, stage, error)
    if data_dir is None:
        try:
            data_dir = cron_data_dir(home, provider.runtime_config(home))
        except (OSError, RuntimeError, ValueError):
            data_dir = home / "sanae-mem"
    write_component_status(
        data_dir,
        component,
        ok=not error,
        stage=stage,
        error=error,
        track_recovery=True,
        transport=True,
    )


def _confirmed_at(receipt: BoundDeliveryResult) -> float:
    stamp = receipt.delivered_at
    if (
        receipt.status != "delivered"
        or not receipt.message_id
        or stamp is None
        or stamp <= 0
    ):
        raise ValueError("Wake settlement requires a bound transport confirmation")
    return stamp


def _settle_wake_delivery(
    provider: SanaeMemProvider,
    home: Path,
    data_dir: Path,
    owner: str,
    route: DirectConversationRoute,
    turn_id: str,
    receipt: BoundDeliveryResult,
    *,
    tools: Sequence[Mapping[str, Any]] = (),
    image: BackgroundImageTask | None = None,
    record_activity: Callable[[BoundDeliveryResult, float], None] | None = None,
    claimed_by_delivery: bool = False,
) -> bool:
    stamp = _confirmed_at(receipt)
    if record_activity is not None:
        record_activity(receipt, stamp)
    # DeliveryRouter owns mood, physiology, and commitment settlement once it
    # claims the detached delivery receipt for this turn_id.
    if claimed_by_delivery or is_delivery_owned_turn(home, turn_id):
        return True
    if image is not None and not image.path:
        return True
    text = receipt.delivered_text.strip()
    if not text and not tools and image is None:
        return True

    def settle() -> None:
        live = bound_runtime_config(provider, home, owner, data_dir)
        if live is None:
            return
        with (
            host_bridge.hermes_home_scope(home),
            provider.open_runtime(
                home,
                live,
                session_id=route.session_id,
                platform=route.platform,
                agent_context="primary",
            ) as worker,
        ):
            if not worker.is_grounded_evidence_owner(
                route.profile,
                route.platform,
                route.sender_id_alt or route.sender_id,
                route.scope_id,
                owner,
            ):
                return
            already_settled = worker.sqlite.fetchone(
                """SELECT 1 FROM session_reply_watermarks
                    WHERE owner_key=? AND session_id=? AND turn_id=?
                   LIMIT 1""",
                (
                    owner,
                    route.session_id,
                    turn_id,
                ),
            )
            if already_settled is not None:
                return
            evidence = tuple(dict(tool) for tool in tools)
            if image is not None:
                image_row = _image_tool_evidence(image, turn_id)
                image_row["message_id"] = receipt.message_id
                image_row["delivered_at"] = stamp
                evidence = (image_row,)
            result = worker.commitments.settle_delivered_turn(
                "",
                text,
                owner_key=owner,
                turn_id=turn_id,
                tool_results=evidence,
                delivered_at=stamp,
                require_pending=image is not None and not text,
            )
            if result.error or result.rejected:
                _wake_status(
                    provider,
                    home,
                    "commitments",
                    "settle",
                    result.error or "turn_scope_rejected",
                    data_dir=data_dir,
                )

    return (
        submit_background_job(
            provider.background_tasks,
            (data_dir, daily_profile_key(home), "private"),
            settle,
            session_id=route.session_id,
        )
        is not None
    )


def _record_drawing(
    provider: SanaeMemProvider,
    config: dict[str, Any],
    home: Path,
    task: BackgroundImageTask,
) -> None:
    ref = f"image:{task.id}"
    with provider.open_runtime(
        home, config, session_id=ref, platform="cron", agent_context="cron"
    ) as worker:
        existing = worker.sqlite.fetchone(
            """SELECT 1 FROM events WHERE owner_key=? AND blacklist=0
               AND json_valid(source_context) AND json_extract(source_context, '$.ref')=? LIMIT 1""",
            (task.owner, ref),
        )
        if existing is not None:
            return
        experience, subject, involved, read_scope = self_attribution(task.owner)
        worker.ingest.write_event(
            f"画了一张画。题意：{task.prompt[:180]}",
            ref,
            source="assistant_statement",
            owner_key=task.owner,
            experience_subject=experience,
            fact_subject=subject,
            involved_owner_keys=involved,
            read_scope=read_scope,
            importance=0.6,
            source_context={
                "kind": "self_activity",
                "author_id": "self",
                "platform": "cron",
                "profile": task.route.profile,
                "ref": ref,
                "certainty": "verified",
                "visibility": "private",
                "material_kind": "raw",
            },
        )


def _image_caption(
    provider: SanaeMemProvider,
    home: Path,
    config: dict[str, Any],
    data_dir: Path,
    task: BackgroundImageTask,
    parent: ConversationSnapshot,
    delivery_id: str,
) -> DetachedTurnResult:
    failed = not task.path
    if failed:
        instructions = f"刚才交给后台的画图没画成。已确认的失败原因：{task.error}。若这幅画是对方托付的，可以说一句实情。"
    else:
        instructions = (
            "刚画好的图在眼前。若是刚才答应对方的画，就顺着话头交给他；"
            "若是自己起兴画的，想留着就回应 [SILENT]，想给对方看看就说那句。"
            "图会直接随这条消息一起发出去，不用自己写文件路径。"
        )
    route = parent.route
    with host_bridge.turn_envelope_scope(
        platform=route.platform,
        chat_type="dm",
        chat_id=route.chat_id,
        sender_id=route.sender_id,
        sender_id_alt=route.sender_id_alt,
        scope_id=route.scope_id,
        thread_id=route.thread_id,
        session_key=route.session_key,
        session_id=delivery_id,
        profile=route.profile,
        is_cron=True,
    ):
        authority = image_wake_authority(
            failed=failed,
            scope=wake_base_scope(
                home,
                data_dir,
                owner=task.owner,
                session_id=delivery_id,
                profile=route.profile,
                turn_id=delivery_id,
            ),
        )
        with provider.open_runtime(
            home,
            config,
            session_id=delivery_id,
            platform=route.platform,
            agent_context="primary",
            read_only=True,
        ) as worker:
            _, prefix, view = build_sanae_wake_base(worker, authority)
    return run_detached_wake(
        authority,
        f"{view}\n\n{instructions}" if view else instructions,
        prefix,
        parent=parent,
        prelude=None if failed else _inspect_image(task.path),
    )


def _inspect_image(path: str) -> Prelude:
    yield (
        "",
        "vision_analyze",
        {"image_url": path, "question": "看看这张刚画好的图，描述看得到的内容。"},
    )


def _finish_image(
    home: Path, provider: SanaeMemProvider, task: BackgroundImageTask
) -> None:
    from hermes_host_contracts import (
        DirectConversationIdentity,
        background_image_delivery_status,
        deliver_bound_direct_message,
        find_bound_direct_conversation,
        image_artifact_root,
        settle_background_image,
    )

    config = bound_runtime_config(provider, home, task.owner)
    if config is None:
        return
    data_dir = cron_data_dir(home, config)
    delivery_id = f"image:{task.id}"
    failed = not task.path
    route = task.route

    def record_drawing() -> None:
        _record_drawing(provider, config, home, task)

    awake = partial(_wake_can_send, provider, home, data_dir, task.owner)

    def finish(
        status: Literal[
            "delivered", "reported", "retained", "delivery_failed", "generation_failed"
        ],
        *,
        error: str = "",
    ) -> None:
        updated = settle_background_image(
            home, task, status=status, error=error or None
        )
        if updated or error:
            _wake_status(
                provider,
                home,
                "image_completion",
                "transport" if error else "completed",
                error,
                data_dir=data_dir,
            )

    def reconcile(
        receipt: BoundDeliveryResult | None, *, claimed_by_delivery: bool = False
    ) -> bool:
        if receipt is None:
            return False
        if receipt.status == "unknown":
            if task.status != "unknown":
                settle_background_image(home, task, status="unknown")
        elif receipt.status == "delivered":
            if _settle_wake_delivery(
                provider,
                home,
                data_dir,
                task.owner,
                route,
                delivery_id,
                receipt,
                image=task,
                record_activity=None if failed else lambda _, __: record_drawing(),
                claimed_by_delivery=claimed_by_delivery,
            ):
                finish("reported" if failed else "delivered")
        elif receipt.status == "failed" and receipt.retry_caption is None:
            finish("delivery_failed", error=receipt.error or "delivery_failed")
        else:
            return False
        return True

    previous = background_image_delivery_status(home, task, delivery_id)
    if reconcile(previous) or task.status == "unknown":
        return

    live_work = host_bridge.host_function("profile_has_live_inbound_work")
    if not awake() or (live_work and live_work(home, include_background_images=False)):
        return
    parent = find_bound_direct_conversation(
        home,
        DirectConversationIdentity(
            route.profile,
            route.platform,
            frozenset(filter(None, (route.sender_id, route.sender_id_alt))),
            route.scope_id,
            route.session_key,
        ),
    )
    if parent is None or replace(parent.route, session_id=route.session_id) != route:
        return
    if failed and task.status != "failed":
        raise ValueError("An image completion has no verified path")

    caption = (
        previous.retry_caption if previous and previous.status == "failed" else None
    )
    reasoning = None
    if caption is None:
        result = _image_caption(
            provider, home, config, data_dir, task, parent, delivery_id
        )
        text = result.text.strip()
        if _model_reply_error(text) == "model_reported_failure":
            _wake_status(
                provider,
                home,
                "image_completion",
                "model",
                "image_wake_model_reported_failure",
                data_dir=data_dir,
            )
            if failed:
                settle_background_image(home, task, status="generation_failed")
            return
        if text == "[SILENT]" and (failed or task.kind == "autonomous"):
            if not awake():
                return
            if not failed:
                record_drawing()
            finish("generation_failed" if failed else "retained")
            return
        caption = "" if text == "[SILENT]" else result.text
        reasoning = host_bridge.extract_detached_reasoning(result.messages)
    image_evidence = () if failed else (_image_tool_evidence(task, delivery_id),)
    begin_detached_handoff(home, parent.route.session_id, delivery_id, image_evidence)
    try:
        sent = deliver_bound_direct_message(
            home,
            parent,
            delivery_id=delivery_id,
            text=caption,
            still_allowed=awake,
            attachment=None if failed else Path(task.path),
            attachment_root=None if failed else image_artifact_root(home),
            image_task=task,
            reasoning=reasoning,
        )
    finally:
        claimed_by_delivery = finish_detached_handoff(
            home, parent.route.session_id, delivery_id
        )
    reconcile(sent, claimed_by_delivery=claimed_by_delivery)


def confirm_image_receipt(home: Path, receipt: DeliveryReceipt) -> None:
    metadata = receipt.metadata
    if not isinstance(metadata, Mapping):
        return
    delivery_id = metadata.get("detached_delivery_id")
    if not isinstance(delivery_id, str) or not delivery_id.startswith("image:"):
        return
    from hermes_host_contracts import (
        accept_background_image_delivery_receipt,
        get_background_image,
    )

    if task := get_background_image(home, delivery_id.removeprefix("image:")):
        if task.path and receipt.session_id:
            begin_detached_handoff(
                home,
                receipt.session_id,
                delivery_id,
                (_image_tool_evidence(task, delivery_id),),
            )
            try:
                accept_background_image_delivery_receipt(home, task, receipt)
            finally:
                finish_detached_handoff(home, receipt.session_id, delivery_id)
        else:
            accept_background_image_delivery_receipt(home, task, receipt)


def register_image_wakes(
    home: Path, provider: SanaeMemProvider, queue: PrivateWakeQueue
):
    clock_tasks = BackgroundTasks()
    lock = Lock()
    pending = None

    def grant(turn: TurnEnvelope) -> BackgroundImageGrant | None:
        from hermes_host_contracts import (
            BackgroundImageGrant,
            find_bound_direct_conversation,
        )

        config = provider.runtime_config(home)
        identity = read_memory_identity(config, environ)
        owner = identity.owner_key
        if _bool(config.get("shadow"), False) or not owner:
            return None
        active = _autonomous_image.get()
        if active is not None and active.owner == owner:
            autonomous = True
            parent = active.parent
        else:
            autonomous = False
            if (
                not turn.is_messaging_surface
                or turn.chat_type != "dm"
                or not turn.session_id
                or not turn.session_key
                or turn.platform != identity.platform
            ):
                return None
            binding = wake_parent_identity(
                identity,
                turn.profile or "default",
                session_key=turn.session_key,
                session_id=turn.session_id,
            )
            if binding is None or not binding.actor_ids.intersection(
                (turn.sender_id, turn.sender_id_alt)
            ):
                return None
            parent = find_bound_direct_conversation(home, binding)
            if parent is None:
                return None
        assets = home / "memories" / "notebook" / "assets"
        roots = (
            (assets,)
            if autonomous
            else (assets, home / "cache", home / "attachments", home / "image_cache")
        )
        return BackgroundImageGrant(
            parent.route,
            owner,
            "autonomous" if autonomous else "requested",
            quota_key=sleep_day_iso() if autonomous else "",
            daily_limit=5 if autonomous else 0,
            reference_roots=roots,
        )

    def complete(task: BackgroundImageTask) -> None:
        try:
            with queue.enter(callback=True, should_stop=lambda: False) as active:
                if active:
                    _finish_image(home, provider, task)
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            _wake_status(
                provider, home, "image_completion", "callback", type(exc).__name__
            )

    def tick(owner: str) -> None:
        nonlocal pending
        with lock:
            if pending is not None and not pending.wait(0):
                return
            tasks = tuple(
                task
                for task in host_bridge.host_background_images(home, owner)
                if task.status in {"ready", "failed", "unknown"}
                and task.error != "generation_interrupted"
            )
            if not tasks:
                return

            def drain() -> None:
                for task in tasks:
                    complete(task)

            pending = submit_background_job(
                clock_tasks, (home, f"{owner}:image", "cron"), drain
            )

    register_policy = host_bridge.host_function("register_background_image_policy")
    return tick, register_policy(home, grant) if register_policy else lambda: None
