"""ActivityStateSlot: Layer-3A state slot for recent autonomous activities and self utterances."""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import timedelta
from collections.abc import Mapping
from dataclasses import replace

from ...governance.prompt_presenter import render_activity_block
from ...infra.host_bridge import current_cron_binding, host_background_images
from ..life_context import collect_recent_activities
from ..self_utterances import HEADER as _SELF_HEADER, recent_self_utterances, render_cron_self_utterances
from .contracts import (
    RenderedBlock,
    SlotSettleOutcome,
    StateRenderContext,
    TurnCompletion,
    TurnScene,
    TurnScope,
    TurnStateSnapshot,
)

logger = logging.getLogger(__name__)

_READABLE_SCENES: frozenset[TurnScene] = frozenset({
    "private_maintainer",
    "private_external",
    "personal_cron",
})
_SETTLEABLE_SCENES: frozenset[TurnScene] = frozenset()
_IMAGE_RECENT_SECONDS = timedelta(hours=1).total_seconds()


def _image_status(scope: TurnScope) -> str:
    if scope.scene != "private_maintainer" or not scope.is_maintainer or not scope.session_key:
        return ""
    tasks = host_background_images(scope.profile_home, scope.write_owner_key)
    for task in reversed(tasks):
        if (task.route.profile != scope.profile or task.route.session_key != scope.session_key
                or task.route.platform != scope.platform or task.route.chat_id != scope.chat_id
                or task.route.scope_id != scope.scope_id or task.route.thread_id != scope.thread_id):
            continue
        if task.status in {"generation_interrupted", "transport_unknown", "unknown", "failed"}:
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

class ActivitySlot:
    """StateSlot managing recent autonomous activities and confirmed self utterances."""

    @property
    def slot_name(self) -> str:
        return "activity"

    @property
    def readable_scenes(self) -> frozenset[TurnScene]:
        return _READABLE_SCENES

    @property
    def settleable_scenes(self) -> frozenset[TurnScene]:
        return _SETTLEABLE_SCENES

    def collect(self, scope: TurnScope, snapshot: TurnStateSnapshot) -> TurnStateSnapshot:
        if scope.scene not in _READABLE_SCENES or not scope.write_owner_key:
            return snapshot
        is_cron = scope.scene == "personal_cron"
        since = snapshot.mood.processed_at if snapshot.mood is not None else None
        facts = ""
        try:
            facts = collect_recent_activities(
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
            logger.warning("sanae_mem: activity slot collect failed (%s)", type(exc).__name__)
            facts = ""
        recent_activities = (facts.strip(),) if facts and facts.strip() else ()

        raw_outbound = ""
        try:
            if is_cron:
                binding = current_cron_binding()
                if binding is not None and binding[0] == scope.session_id:
                    raw_outbound = render_cron_self_utterances(
                        scope.write_owner_key,
                        home=scope.profile_home,
                        data_dir=scope.data_dir,
                        since=since,
                        read_owners=scope.read_owner_keys,
                        exclude_execution_id=binding[2],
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
            logger.warning("sanae_mem: activity slot utterances failed (%s)", type(exc).__name__)
        self_utterances = tuple(
            line.strip() for line in raw_outbound.splitlines()
            if line.strip() and line.strip() != _SELF_HEADER
        )

        try:
            image_status = _image_status(scope)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: image task state unavailable (%s)", type(exc).__name__)
            image_status = ""

        return replace(
            snapshot,
            recent_activities=recent_activities,
            self_utterances=self_utterances,
            image_status=image_status,
        )

    def render(
        self, snapshot: TurnStateSnapshot, _view: StateRenderContext,
    ) -> tuple[RenderedBlock, ...]:
        scope = snapshot.scope
        if scope.scene not in _READABLE_SCENES:
            return ()
        content = render_activity_block(snapshot.recent_activities, snapshot.self_utterances)
        content = "\n".join(item for item in (content, snapshot.image_status) if item)
        if not content:
            return ()
        return (RenderedBlock(self.slot_name, "tier2", "world", content, order=20),)

    def settle(
        self,
        scope: TurnScope,
        snapshot: TurnStateSnapshot,
        completion: TurnCompletion,
        extracted: Mapping[str, object],
    ) -> SlotSettleOutcome:
        _ = (scope, snapshot, completion, extracted)
        return SlotSettleOutcome(
            slot_name=self.slot_name,
            status="skipped",
            detail="read_only_projection",
        )
