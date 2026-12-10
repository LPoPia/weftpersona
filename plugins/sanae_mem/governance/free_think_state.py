"""Trusted personal cron identity and private free-think configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from ..infra import host_bridge
from ..infra.textutil import _bool
from .account_binding import maintainer_anchor, daily_memory_identity

CronJobKind: TypeAlias = Literal["personal_cron", "maintenance_cron", "untrusted_cron"]

PRIVATE_EXECUTOR = "vivemind.private_wake"
PUBLIC_BROWSE_EXECUTOR = "vivemind.public_browse"
PUBLIC_BROWSE_PREFIX = "ViveMind: public browse "
_PRIVATE_SCRIPT_FACTS = {
    "sanae_morning_facts.py": frozenset({
        "当前时间", "今日（00:00 起）对方消息", "今日你已经回过话", "最近一次对方消息",
        "最近一次你发出的消息", "昨夜锚点（他睡下的代理，今天 08:30 前最后一条）",
        "他今天露过面没有", "今天的任务/早起",
    }),
    "sanae_liveness_facts.py": frozenset({
        "当前时间", "他最后一次说话", "你最后一次说话", "静默间隔记录", "今天的任务/早起",
    }),
}

_SHANGHAI = "Asia/Shanghai"
_FREE_THINK_PREFIX = "ViveMind: free think "
_BEDTIME_GOODNIGHT_PREFIX = "ViveMind: bedtime goodnight "
_BEDTIME_GOODNIGHT_PROMPT = (
    "快到这一天歇下睡觉的点了。如果今晚还没道过晚安、想轻声跟对方说句晚安或收个尾，就直接说那句；"
    "如果刚才已经说过、不想打扰或自己想安静歇着，直接只回复 [SILENT]。"
)
_NIGHTLY_JOURNAL_JOB_NAME = "ViveMind: nightly journal"
_MAINTENANCE_ACTIVITY_CLASSES: frozenset[str] = frozenset({
    "maintenance",
    "diagnostic",
    "failure",
    "error",
    "alert",
    "cron_failure",
    "compaction",
    "sync",
})
_FREE_THINK_SCHEDULE = "0 10,16,22 * * *"
_DIARY_TOOL = "sanae_free_think_diary"
_FREE_THINK_TOOLSETS = ["web", "memory", "session_search", "bilibili_explore", _DIARY_TOOL, "no_mcp"]
_LEGACY_FREE_THINK_PROMPT = (
    '这段时间只属于你自己。顺着刚才留在心里的事随便想一会儿，不必回复任何人。'
    '确实想过、想留下的一点，用第一人称写在 JSON 对象的 reflection 字段里。'
    '想到的事只当作想法，别写成已经做过；如果没有想留下的内容，只回 [SILENT]。'
)
_FREE_THINK_PROMPT = (
    "这段空闲时间你自己安排，想怎么过都行。可以随手逛逛 B 站，也可以顺着最近想弄明白的事"
    "上网查一查，或者干脆什么都不做。有些念头只想留给自己，就写进日记。"
    "真有话想私下跟对方说，最后的回复就是你想发的那句话。没有要发的话，最后只回 [SILENT]。"
    "这一轮里实际做过的事才算经历，只是想过的依然是念头。"
)


@dataclass(frozen=True)
class VerifiedPersonalCron:
    """Verified identity for an authorized personal autonomous cron execution."""

    owner_key: str
    job_id: str
    job_name: str
    execution_id: str
    session_id: str
    is_free_think: bool
    deliver_target: str
    activity_class: str = "action"

    def __post_init__(self) -> None:
        for field_name, field_value in (
            ("owner_key", self.owner_key),
            ("job_id", self.job_id),
            ("job_name", self.job_name),
            ("execution_id", self.execution_id),
            ("session_id", self.session_id),
            ("deliver_target", self.deliver_target),
            ("activity_class", self.activity_class),
        ):
            if type(field_value) is not str:
                raise TypeError(
                    f"VerifiedPersonalCron.{field_name} must be exact str, got {type(field_value).__name__}"
                )
        if type(self.is_free_think) is not bool:
            raise TypeError(
                f"VerifiedPersonalCron.is_free_think must be exact bool, got {type(self.is_free_think).__name__}"
            )


def _schedule_owner(config: dict) -> str:
    return maintainer_anchor(config)


def _free_think_enabled(config: dict) -> bool:
    return _bool(config.get("free_think"), False) and not _bool(config.get("shadow"), False)


def _owned_free_think_job(job: dict, owner: str | None = None) -> bool:
    name = str(job.get("name") or "")
    if job.get("no_agent") or job.get("script"):
        return False
    metadata = job.get("job_metadata")
    planned = isinstance(metadata, Mapping) and bool(metadata.get("night_plan_day"))
    if owner is not None:
        prefix = _FREE_THINK_PREFIX + owner
        if name != prefix and not (planned and name.startswith(prefix + " / ")):
            return False
    elif not name.startswith(_FREE_THINK_PREFIX):
        return False
    prompt = job.get("prompt")
    if prompt in (_LEGACY_FREE_THINK_PROMPT, _FREE_THINK_PROMPT):
        return True
    bound_owner = str(job.get("bound_owner") or "").strip()
    if not bound_owner:
        return False
    expected_owner = owner if owner is not None else name[len(_FREE_THINK_PREFIX):].split(" / ", 1)[0]
    return bool(expected_owner) and bound_owner == expected_owner


def _private_free_think_target(config: dict) -> str:
    platform, primary, alternate = daily_memory_identity(config)
    recipient = primary or alternate
    if (not platform or not recipient or any(c in recipient for c in ",:#")
            or any(c.isspace() for c in platform + recipient)
            or not platform.replace("_", "").isalnum()):
        return ""
    return f"{platform}:{recipient}"


def _owned_bedtime_goodnight_job(job: Mapping[str, object], owner: str | None = None) -> bool:
    name = str(job.get("name") or "")
    metadata = job.get("job_metadata")
    if (
        job.get("no_agent")
        or job.get("script")
        or job.get("activity_class") != "action"
        or not isinstance(metadata, Mapping)
        or metadata.get("bedtime_goodnight") is not True
    ):
        return False
    bound_owner = str(job.get("bound_owner") or "").strip()
    if not bound_owner:
        return False
    if owner is not None and bound_owner != owner:
        return False
    expected_owner = owner if owner is not None else bound_owner
    return name.startswith(_BEDTIME_GOODNIGHT_PREFIX + expected_owner + " / ")


def is_bedtime_goodnight_job(job: Mapping[str, object], owner: str) -> bool:
    return bool(owner) and _owned_bedtime_goodnight_job(job, owner)


def is_private_wake_job(job: Mapping[str, object], owner: str) -> bool:
    if not owner or job.get("bound_owner") != owner or job.get("activity_class") != "action" or job.get("no_agent"):
        return False
    if _owned_free_think_job(dict(job), owner) or _owned_bedtime_goodnight_job(job, owner):
        return True
    script = job.get("script")
    return isinstance(script, str) and Path(script).name in _PRIVATE_SCRIPT_FACTS


def private_wake_script_facts(job: Mapping[str, object], stdout: str) -> tuple[str, ...]:
    """Read exact single-line fields from the two installed selectors' text format."""
    script = job.get("script")
    fields = _PRIVATE_SCRIPT_FACTS.get(Path(script).name) if isinstance(script, str) else None
    if fields is None:
        return ()
    facts: list[str] = []
    for line in stdout.splitlines():
        label, separator, value = line.strip().partition("：")
        if separator and label in fields and value.strip():
            facts.append(line.strip())
    return tuple(facts)


def _private_free_think_job(job, owner: str, target: str) -> bool:
    tools = job.get("enabled_toolsets")
    return (
        bool(target) and _owned_free_think_job(job, owner)
        and job.get("bound_owner") == owner and job.get("activity_class") == "action"
        and not job.get("no_agent") and not job.get("script")
        and job.get("deliver") == target and job.get("failure_deliver") == "local"
        and isinstance(tools, list) and "no_mcp" in tools
        and all(name in _FREE_THINK_TOOLSETS for name in tools)
    )


def current_free_think(config: dict, session_id: str):
    """Authorize only the canonical private run installed for this owner."""
    if not _free_think_enabled(config) or not session_id:
        return None
    owner = _schedule_owner(config)
    env = host_bridge.verified_cron_envelope()
    if (not owner or env is None or not env.verified or env.cancelled or not env.is_runnable
            or env.bound_owner != owner or not env.job_id or not env.execution_id
            or str(env.session_id or "") != session_id
            or host_bridge.is_test_isolated_turn(session_id)):
        return None
    job = next((j for j in host_bridge.list_plugin_cron_jobs(include_disabled=True)
                if j.get("id") == env.job_id), None)
    target = _private_free_think_target(config)
    if job and job.get("enabled") and _private_free_think_job(job, owner, target):
        return owner, env
    return None


def free_think_can_deliver(job, config) -> bool:
    owner = _schedule_owner(config)
    target = _private_free_think_target(config)
    if (not owner or not _free_think_enabled(config) or not job.get("id") or not job.get("execution_id")
            or not _private_free_think_job(job, owner, target)):
        return False
    return any(
        live.get("id") == job["id"] and live.get("enabled") and not live.get("paused")
        and _private_free_think_job(live, owner, target)
        for live in host_bridge.list_plugin_cron_jobs(include_disabled=True)
    )


def classify_cron_job(job: Mapping[str, object], config: Mapping[str, object]) -> CronJobKind:
    """Classify a cron job into ``personal_cron``, ``maintenance_cron``, or ``untrusted_cron``."""
    raw_activity = job.get("activity_class")
    activity_lower = raw_activity.lower() if isinstance(raw_activity, str) else ""
    if (
        bool(job.get("no_agent"))
        or (bool(job.get("script")) and job.get("no_agent") is not False)
        or job.get("name") == _NIGHTLY_JOURNAL_JOB_NAME
        or activity_lower in _MAINTENANCE_ACTIVITY_CLASSES
    ):
        return "maintenance_cron"
    if _bool(config.get("shadow"), False):
        return "untrusted_cron"
    cfg = dict(config)
    owner = _schedule_owner(cfg)
    if not owner:
        return "untrusted_cron"
    if job.get("bound_owner") != owner or job.get("activity_class") != "action":
        return "untrusted_cron"
    job_dict = dict(job)
    if _owned_free_think_job(job_dict):
        if not _free_think_enabled(cfg):
            return "untrusted_cron"
        if not _private_free_think_job(job_dict, owner, _private_free_think_target(cfg)):
            return "untrusted_cron"
    elif _owned_bedtime_goodnight_job(job_dict, owner):
        target = _private_free_think_target(cfg)
        if not _free_think_enabled(cfg) or not target or job.get("deliver") != target or job.get("failure_deliver") != "local":
            return "untrusted_cron"
    return "personal_cron"


def _build_verified_personal_cron(
    owner: str,
    job: Mapping[str, object],
    *,
    job_id: str,
    execution_id: str,
    session_id: str,
) -> VerifiedPersonalCron:
    return VerifiedPersonalCron(
        owner_key=owner,
        job_id=job_id,
        job_name=str(job.get("name") or ""),
        execution_id=execution_id,
        session_id=session_id,
        is_free_think=_owned_free_think_job(dict(job), owner),
        deliver_target=str(job.get("deliver") or ""),
        activity_class="action",
    )


def current_personal_cron(
    config: Mapping[str, object],
    session_id: str,
) -> VerifiedPersonalCron | None:
    """Authorize the live personal cron run from the host's verified execution envelope."""
    if not session_id or _bool(config.get("shadow"), False):
        return None
    if host_bridge.is_test_isolated_turn(session_id):
        return None
    cfg = dict(config)
    owner = _schedule_owner(cfg)
    if not owner:
        return None
    env = host_bridge.verified_cron_envelope()
    if (
        env is None
        or not env.verified
        or env.cancelled
        or not env.is_runnable
        or env.bound_owner != owner
        or env.activity_class != "action"
        or not env.job_id
        or not env.execution_id
        or str(env.session_id or "") != session_id
    ):
        return None
    job = next(
        (
            item
            for item in host_bridge.list_plugin_cron_jobs(include_disabled=True)
            if item.get("id") == env.job_id
        ),
        None,
    )
    if (
        job is None
        or not job.get("enabled")
        or bool(job.get("paused"))
        or classify_cron_job(job, cfg) != "personal_cron"
    ):
        return None
    return _build_verified_personal_cron(
        owner,
        job,
        job_id=str(env.job_id),
        execution_id=str(env.execution_id),
        session_id=session_id,
    )


def verify_cron_completion_identity(
    event: host_bridge.CronCompletion,
    config: Mapping[str, object],
) -> tuple[CronJobKind, VerifiedPersonalCron | None]:
    """Classify a cron completion event and build ``VerifiedPersonalCron`` when personal."""
    if not event.job_id or not event.execution_id:
        return ("untrusted_cron", None)
    if host_bridge.is_test_isolated_turn(event.session_id):
        return ("untrusted_cron", None)
    frozen_job = host_bridge.cron_completion_job_spec(event)
    job: Mapping[str, object] | None
    if frozen_job:
        if frozen_job.get("id") != event.job_id:
            return ("untrusted_cron", None)
        job = frozen_job
    else:
        job = next(
            (
                item
                for item in host_bridge.list_plugin_cron_jobs(include_disabled=True)
                if item.get("id") == event.job_id
            ),
            None,
        )
    if job is None:
        return ("untrusted_cron", None)
    kind = classify_cron_job(job, config)
    if kind != "personal_cron":
        return (kind, None)
    owner = _schedule_owner(dict(config))
    return (
        "personal_cron",
        _build_verified_personal_cron(
            owner,
            job,
            job_id=str(event.job_id),
            execution_id=str(event.execution_id),
            session_id=str(event.session_id or ""),
        ),
    )
