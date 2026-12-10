"""Take finished image work back to its original private conversation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Callable, Mapping
import logging
import sqlite3

from ..governance.account_binding import maintainer_anchor, read_memory_identity
from sanae_mem.governance.runtime_registry import register_image_receipt_binding
from ..governance.source_context import daily_profile_key, self_attribution
from ..infra import host_bridge
from ..infra.clock import sleep_day_iso
from ..infra.status_store import write_component_status
from ..infra.textutil import _bool
from ..storage.background_tasks import BackgroundTasks, submit_background_job
from .internal_wake import PrivateWakeQueue, _sleeping, build_sanae_wake_base, current_autonomous_image_authority
from .scheduled import cron_data_dir
if TYPE_CHECKING:
    from hermes_host_contracts import (
        BackgroundImageGrant, BackgroundImageTask, ConversationSnapshot, DeliveryReceipt,
        DeliveryReceiptHandler, Prelude, TurnEnvelope,
    )
    from .provider import SanaeMemProvider


logger = logging.getLogger(__name__)


def _image_ref_roots(home: Path, *, autonomous: bool) -> tuple[Path, ...]:
    assets = home / "memories" / "notebook" / "assets"
    if autonomous:
        return (assets,)
    return (assets, home / "cache", home / "attachments", home / "image_cache")


def _snapshot_for_task(home: Path, task: BackgroundImageTask) -> ConversationSnapshot | None:
    route = task.route
    actors = frozenset(actor for actor in (route.sender_id, route.sender_id_alt) if actor)
    parent = host_bridge.wake_parent(
        home, profile=route.profile, platform=route.platform, actor_ids=actors,
        scope_id=route.scope_id, session_key=route.session_key,
    )
    if parent is None or replace(parent.route, session_id=route.session_id) != route:
        return None
    return parent


def _inspect_image(path: str) -> Prelude:
    yield ("", "vision_analyze", {"image_url": path, "question": "看看这张刚画好的图，描述看得到的内容。"})


def _record_drawing(provider: SanaeMemProvider, config: dict[str, Any], home: Path, task: BackgroundImageTask) -> None:
    ref = f"image:{task.id}"
    worker = provider.open_runtime_worker(home, config, session_id=ref, platform="cron", agent_context="cron")
    try:
        existing = worker.sqlite.fetchone(
            """SELECT 1 FROM events WHERE owner_key=? AND blacklist=0
               AND json_valid(source_context) AND json_extract(source_context, '$.ref')=? LIMIT 1""",
            (task.owner, ref),
        )
        if existing is not None:
            return
        experience, subject, involved, read_scope = self_attribution(task.owner)
        worker.ingest.write_event(
            f"画了一张画。题意：{task.prompt[:180]}", ref, source="assistant_statement",
            owner_key=task.owner, experience_subject=experience, fact_subject=subject,
            involved_owner_keys=involved, read_scope=read_scope, importance=0.6,
            source_context={
                "kind": "self_activity", "author_id": "self", "platform": "cron",
                "profile": task.route.profile, "ref": ref, "certainty": "verified",
                "visibility": "private", "material_kind": "raw",
            },
        )
    finally:
        worker.shutdown()


def _finish_image(
    home: Path, provider: SanaeMemProvider, task: BackgroundImageTask,
) -> None:
    config = provider.runtime_config(home)
    data_dir = cron_data_dir(home, config)
    profile_key = daily_profile_key(home)

    def awake() -> bool:
        return maintainer_anchor(provider.runtime_config(home)) == task.owner and not _sleeping(data_dir, profile_key)

    def settle_transport_failure(reason: str) -> None:
        host_bridge.settle_host_image(home, task, status="delivery_failed", error=reason)
        write_component_status(
            data_dir, "image_completion", ok=False, stage="transport", error=reason,
            track_recovery=True, transport=True,
        )

    def mark_recovered() -> None:
        write_component_status(
            data_dir, "image_completion", ok=True, stage="completed",
            track_recovery=True, transport=True,
        )

    if not awake() or host_bridge.profile_has_live_inbound_work(home, include_background_images=False):
        return
    parent = _snapshot_for_task(home, task)
    if parent is None:
        return
    failed = task.status == "failed"
    if not failed and not task.path:
        raise ValueError("An image completion has no verified path")
    delivery_id = f"image:{task.id}"
    previous = host_bridge.image_delivery_status(home, task, delivery_id)
    if previous is not None and previous.status == "delivered":
        if not failed:
            _record_drawing(provider, config, home, task)
        if host_bridge.settle_host_image(home, task, status="reported" if failed else "delivered"):
            mark_recovered()
        return
    if previous is not None and previous.status == "unknown":
        host_bridge.settle_host_image(home, task, status="unknown")
        return
    reasoning: str | None = None
    if previous is not None and previous.status == "failed":
        if previous.retry_caption is None:
            settle_transport_failure(previous.error or "delivery_failed")
            return
        caption = previous.retry_caption
    else:
        if failed:
            instructions = f"刚才交给后台的画图没画成。已确认的失败原因：{task.error}。若这幅画是对方托付的，可以说一句实情。"
        else:
            instructions = (
                "刚画好的图在眼前。若是刚才答应对方的画，就顺着话头交给他；"
                "若是自己起兴画的，想留着就回应 [SILENT]，想给对方看看就说那句。"
                "图会直接随这条消息一起发出去，不用自己写文件路径。"
            )
        with host_bridge.turn_envelope_scope(
            inherit_context=False,
            platform=parent.route.platform,
            chat_type="dm",
            chat_id=parent.route.chat_id,
            sender_id=parent.route.sender_id,
            sender_id_alt=parent.route.sender_id_alt,
            scope_id=parent.route.scope_id,
            thread_id=parent.route.thread_id,
            session_key=parent.route.session_key,
            session_id=delivery_id,
            profile=parent.route.profile,
            is_cron=True,
        ):
            worker = provider.open_runtime_worker(
                home, config, session_id=delivery_id, platform=parent.route.platform,
                agent_context="primary", read_only=True,
            )
            try:
                _, prefix, view = build_sanae_wake_base(
                    worker, home, owner=task.owner, session_id=delivery_id,
                    profile=parent.route.profile, turn_id=delivery_id,
                )
            finally:
                worker.shutdown()
        full_instructions = f"{view}\n\n{instructions}" if view else instructions
        result = host_bridge.run_wake_model(home, host_bridge.WakeModelInput(
            "private_owner", delivery_id, delivery_id, full_instructions, prefix,
            frozenset() if failed else frozenset({"vision_analyze"}), ("vision",), parent,
            prelude=None if failed else _inspect_image(task.path),
        ))
        stripped = result.text.strip()
        if stripped.partition("\n")[0].strip() == "[CRON_FAILURE]":
            write_component_status(
                data_dir, "image_completion", ok=False, stage="model",
                error="image_wake_model_reported_failure", track_recovery=True, transport=True,
            )
            if failed:
                host_bridge.settle_host_image(home, task, status="generation_failed")
            return
        silent = stripped == "[SILENT]"
        if failed and silent:
            if host_bridge.settle_host_image(home, task, status="generation_failed"):
                mark_recovered()
            return
        if task.kind == "autonomous" and silent:
            _record_drawing(provider, config, home, task)
            if host_bridge.settle_host_image(home, task, status="retained"):
                mark_recovered()
            return
        caption = "" if silent else result.text
        reasoning = host_bridge.extract_detached_reasoning(result.messages)
    sent = host_bridge.send_wake_message(
        home, parent, delivery_id=delivery_id, text=caption,
        still_allowed=awake, attachment=None if failed else Path(task.path),
        attachment_root=None if failed else host_bridge.host_image_root(home),
        image_task=task, reasoning=reasoning,
    )
    if sent.status == "unknown":
        host_bridge.settle_host_image(home, task, status="unknown")
    elif sent.status == "delivered":
        if not failed:
            _record_drawing(provider, config, home, task)
        if host_bridge.settle_host_image(home, task, status="reported" if failed else "delivered"):
            mark_recovered()
    elif sent.status == "failed" and sent.retry_caption is None:
        settle_transport_failure(sent.error or "delivery_failed")


def _image_receipt_handler(home: Path) -> DeliveryReceiptHandler:
    resolved_home = home.resolve()

    def receipt(receipt: DeliveryReceipt) -> None:
        metadata = receipt.metadata
        delivery_id = metadata.get("detached_delivery_id") if isinstance(metadata, Mapping) else None
        if not isinstance(delivery_id, str) or not delivery_id.startswith("image:"):
            return
        task_id = delivery_id.removeprefix("image:")
        task = host_bridge.host_background_image(resolved_home, task_id)
        if task is not None:
            host_bridge.accept_image_delivery_receipt(resolved_home, task, receipt)

    return receipt


def register_image_receipt(home: Path) -> Callable[[], None]:
    return register_image_receipt_binding(home, _image_receipt_handler(home))


def register_image_wakes(home: Path, provider: SanaeMemProvider, queue: PrivateWakeQueue):
    clock_tasks = BackgroundTasks()
    in_flight: set[str] = set()
    lock = Lock()

    def grant(turn: TurnEnvelope) -> BackgroundImageGrant | None:
        from os import environ

        config = provider.runtime_config(home)
        if _bool(config.get("shadow"), False):
            return None
        owner = maintainer_anchor(config)
        if not owner:
            return None
        active = current_autonomous_image_authority()
        if active is not None and active.owner == owner:
            return host_bridge.grant_background_image(
                active.parent, owner=owner, autonomous=True, quota_key=sleep_day_iso(),
                reference_roots=_image_ref_roots(home, autonomous=True),
            )
        if not turn.is_messaging_surface or turn.chat_type != "dm" or not turn.session_id or not turn.session_key:
            return None
        identity = read_memory_identity(config, environ)
        actors = frozenset(actor for actor in (identity.user_id, identity.user_id_alt) if actor)
        if turn.platform != identity.platform or not {turn.sender_id, turn.sender_id_alt} & actors:
            return None
        parent = host_bridge.wake_parent(
            home, profile=turn.profile or "default", platform=identity.platform, actor_ids=actors,
            scope_id=identity.scope_id, session_key=turn.session_key, session_id=turn.session_id,
        )
        if parent is None:
            return None
        return host_bridge.grant_background_image(
            parent, owner=owner, autonomous=False, quota_key="",
            reference_roots=_image_ref_roots(home, autonomous=False),
        )

    def complete(task: BackgroundImageTask) -> None:
        try:
            with queue.enter(callback=True, should_stop=lambda: False) as active:
                if active:
                    _finish_image(home, provider, task)
        except (PermissionError, OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            logger.warning("sanae_mem: image completion failed (%s)", type(exc).__name__)
            try:
                status_dir = cron_data_dir(home, provider.runtime_config(home))
            except (OSError, RuntimeError, ValueError):
                status_dir = home / "sanae-mem"
            write_component_status(
                status_dir, "image_completion",
                ok=False, stage="callback", error=type(exc).__name__, track_recovery=True, transport=True,
            )
        finally:
            with lock:
                in_flight.discard(task.id)

    def tick(_: float) -> None:
        owner = maintainer_anchor(provider.runtime_config(home))
        if not owner:
            return
        for task in host_bridge.host_background_images(home, owner):
            if task.status == "unknown":
                if task.error == "generation_interrupted":
                    continue
                delivery = host_bridge.image_delivery_status(home, task, f"image:{task.id}")
                if delivery is not None and delivery.status == "delivered":
                    config = provider.runtime_config(home)
                    if task.path:
                        _record_drawing(provider, config, home, task)
                    status = "reported" if not task.path else "delivered"
                    if host_bridge.settle_host_image(home, task, status=status):
                        write_component_status(
                            cron_data_dir(home, config), "image_completion",
                            ok=True, stage="completed", track_recovery=True, transport=True,
                        )
                continue
            if task.status not in {"ready", "failed"}:
                continue
            with lock:
                if task.id in in_flight:
                    continue
                in_flight.add(task.id)
            handle = submit_background_job(
                clock_tasks, (home, f"{owner}:image", "cron"), lambda task=task: complete(task),
                execution_id=f"image:{task.id}", session_id=task.route.session_id,
            )
            if handle is None:
                with lock:
                    in_flight.discard(task.id)

    unregister_policy = host_bridge.register_host_image_policy(home, grant)
    unregister_receipt = register_image_receipt(home)

    def unregister() -> None:
        unregister_receipt()
        unregister_policy()

    return tick, unregister
