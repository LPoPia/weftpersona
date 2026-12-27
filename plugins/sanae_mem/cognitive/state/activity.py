"""ActivityStateSlot: Layer-3A state slot for recent autonomous activities and self utterances."""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import replace
from datetime import timedelta

from ...governance.turn_authority import live_cron_binding
from ...infra.clock import sleep_day_iso
from ...infra.host_bridge import host_background_images
from ..daily_context import read_recent_self_activities
from ..life_context import (
    SELF_UTTERANCE_HEADER,
    collect_life_experiences,
    recent_self_utterances,
    render_cron_self_utterances,
)
from .contracts import (
    TurnScene,
    TurnScope,
    TurnStateSnapshot,
)

logger = logging.getLogger(__name__)

_READABLE_SCENES: frozenset[TurnScene] = frozenset(
    {
        "private_maintainer",
        "private_external",
        "personal_cron",
    }
)
_IMAGE_RECENT_SECONDS = timedelta(hours=1).total_seconds()


def _image_status(scope: TurnScope) -> str:
    if (
        scope.scene != "private_maintainer"
        or not scope.is_maintainer
        or not scope.chat.session_key
    ):
        return ""
    tasks = host_background_images(scope.profile_home, scope.write_owner_key)
    for task in reversed(tasks):
        if (
            task.route.profile != scope.profile
            or task.route.session_key != scope.chat.session_key
            or task.route.platform != scope.chat.platform
            or task.route.chat_id != scope.chat.chat_id
            or task.route.scope_id != scope.chat.scope_id
            or task.route.thread_id != scope.chat.thread_id
        ):
            continue
        if task.status in {
            "generation_interrupted",
            "transport_unknown",
            "unknown",
            "failed",
        }:
            if time.time() - task.updated >= _IMAGE_RECENT_SECONDS:
                continue
        if task.status in {"queued", "running"}:
            return f"刚接下的图还在画（已过 {max(0, int(time.time() - task.created))} 秒），画好会自动送过去。"
        if task.status == "ready":
            return "刚接下的图已经画好了，另一个小脑袋瓜正准备自己送过去，这轮照常聊就行，不用去翻目录替它发。"
        if task.status == "failed":
            return f"刚接下的图没画成。后台给的原因是 {task.error}。"
        if task.status == "unknown":
            if task.error == "generation_interrupted":
                return "后台重启前没有确认这张图是否画成。"
            return "这张图的发送还没有拿到平台确认。"
    return ""


def collect_activity(
    scope: TurnScope, snapshot: TurnStateSnapshot
) -> TurnStateSnapshot:
    if scope.scene not in _READABLE_SCENES or not scope.write_owner_key:
        return snapshot
    is_cron = scope.scene == "personal_cron"
    since = snapshot.mood.processed_at if snapshot.mood is not None else None
    facts = ""
    try:
        facts = collect_life_experiences(
            include_confirmed_words=False,
            home=scope.profile_home,
            data_dir=scope.data_dir,
            owner_key=scope.write_owner_key,
            session_id=scope.session_id,
            since=since,
            through=time.time(),
            allow_trusted_cron=is_cron,
            private_experience=is_cron or scope.is_maintainer,
            read_owners=scope.read_owner_keys,
        )
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "sanae_mem: activity slot collect failed (%s)", type(exc).__name__
        )
        facts = ""
    activities: list[str] = [facts.strip()] if facts and facts.strip() else []
    if (
        scope.scene == "private_maintainer"
        and scope.is_maintainer
        and scope.profile_key
    ):
        try:
            self_items = read_recent_self_activities(
                scope.data_dir / "sanae.db",
                scope.write_owner_key,
                scope.profile_key,
                sleep_day_iso(time.time()),
                limit=8,
            )
        except (OSError, sqlite3.Error) as exc:
            logger.warning(
                "sanae_mem: activity slot self-activity read failed (%s)",
                type(exc).__name__,
            )
            self_items = ()
        seen = set(activities)
        for item in self_items:
            if item not in seen and (not facts or item not in facts):
                activities.append(item)
                seen.add(item)
    recent_activities = tuple(activities)

    raw_outbound = ""
    try:
        if is_cron:
            binding = live_cron_binding(scope.session_id)
            if binding is not None:
                raw_outbound = render_cron_self_utterances(
                    scope.write_owner_key,
                    home=scope.profile_home,
                    data_dir=scope.data_dir,
                    since=since,
                    read_owners=scope.read_owner_keys,
                    exclude_execution_id=binding.execution_id,
                    exclude_route=scope.chat
                    if scope.chat.visibility == "private"
                    and scope.chat.platform
                    and scope.chat.chat_id
                    else None,
                )
        else:
            raw_outbound = recent_self_utterances(
                scope.write_owner_key,
                scope.session_id,
                home=scope.profile_home,
                data_dir=scope.data_dir,
                unconsumed_only=True,
                read_owners=scope.read_owner_keys,
            )
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "sanae_mem: activity slot utterances failed (%s)", type(exc).__name__
        )
    self_utterances = tuple(
        line.strip()
        for line in raw_outbound.splitlines()
        if line.strip() and line.strip() != SELF_UTTERANCE_HEADER
    )

    try:
        image_status = _image_status(scope)
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "sanae_mem: image task state unavailable (%s)", type(exc).__name__
        )
        image_status = ""

    return replace(
        snapshot,
        recent_activities=recent_activities,
        self_utterances=self_utterances,
        image_status=image_status,
    )
