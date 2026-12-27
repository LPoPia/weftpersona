"""Recognize delivered search and extract results at the host protocol boundary."""

from __future__ import annotations

import logging
import sqlite3
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from sanae_mem.governance.runtime_registry import (
    resolve_active_provider,
    resolve_wake_watch_writer,
)

from .cognitive.state.free_think_material import web_read_items
from .governance.turn_authority import delegated_turn
from .infra.host_bridge import get_hermes_home
from .source_reads import record_source_read

logger = logging.getLogger(__name__)


def register_web_reads(ctx: Any, home: Path) -> Callable[[], None]:
    # Hermes can run pre and post callbacks on different workers.
    pending: OrderedDict[
        tuple[str, str, str, str],
        tuple[Any, str, list[tuple[str, str, str, str, bool]]],
    ] = OrderedDict()
    lock = Lock()
    active = True

    def release():
        nonlocal active
        with lock:
            active = False
            pending.clear()

    def is_active() -> bool:
        return active and get_hermes_home().resolve() == home

    def begin(
        *,
        session_id="",
        task_id="",
        turn_id="",
        api_request_id="",
        request_messages=(),
        **_,
    ):
        key = session_id, task_id, turn_id, api_request_id
        if not all(key) or not is_active() or delegated_turn():
            return
        wake = resolve_wake_watch_writer(home, session_id)
        entries = [
            (cid, name, identity, item.excerpt, indexed)
            for cid, name, identity, indexed, item in web_read_items(request_messages)
        ]
        if entries:
            runtime = wake.reader if wake else resolve_active_provider(home, session_id)
            if not runtime:
                return
            owner = (
                wake.owner if wake else runtime.turn_authority(session_id).write_owner
            )
            if not wake and not owner:
                return
            with lock:
                pending[key] = runtime, owner, entries
                if len(pending) > 64:
                    pending.popitem(last=False)

    def finish(
        *,
        session_id="",
        task_id="",
        turn_id="",
        api_request_id="",
        finish_reason="",
        **_,
    ):
        with lock:
            bound = pending.pop((session_id, task_id, turn_id, api_request_id), None)
        if (
            not bound
            or finish_reason
            not in (
                "stop",
                "tool_calls",
                "length",
                "end_turn",
                "tool_use",
                "max_tokens",
            )
            or not is_active()
        ):
            return
        wake = resolve_wake_watch_writer(home, session_id)
        runtime = wake.reader if wake else resolve_active_provider(home, session_id)
        reader, owner, entries = bound
        if not runtime or runtime is not reader:
            return
        for cid, name, ref, text, indexed in entries:
            payload = {
                "source_plugin": "web",
                "platform": "web",
                "source_object_id": ref,
                "privacy_scope": "public" if indexed else "private",
                "raw_locator": ref if indexed else None,
                "material_kind": "raw" if name == "web_extract" else "processed",
                "processing_type": "search_excerpt" if name == "web_search" else None,
                "content": text,
            }
            try:
                record_source_read(
                    runtime,
                    payload,
                    plugin="web",
                    receipt=f"{task_id if wake else turn_id}:{cid}",
                    turn_id=turn_id,
                    channel=name,
                    owner_key=owner,
                    is_active=is_active,
                    verification={"locator": ref, "quote": text}
                    if indexed and name == "web_extract"
                    else None,
                )
            except (OSError, sqlite3.Error) as exc:
                logger.warning(
                    "sanae_mem: web read settlement failed (%s)", type(exc).__name__
                )
                runtime.status_store.write_maintenance(
                    "web_read", ok=False, stage="settle", error=type(exc).__name__
                )

    ctx.register_hook("pre_api_request", begin)
    ctx.register_hook("post_api_request", finish)
    return release
