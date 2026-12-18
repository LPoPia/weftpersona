"""Release authorized private maintenance work after that turn is delivered."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from ..cognitive.state.turn_snapshot import DEFAULT_SNAPSHOT_CACHE_TTL_SECONDS
from ..governance.turn_authority import delegated_turn, interactive_write
from ..infra.chat_scope import ChatScope
from ..infra.host_bridge import current_chat_fields, hermes_home_scope
from ..storage.background_tasks import BackgroundTasks, submit_background_job
from .lifecycle import classify_distill_error

if TYPE_CHECKING:
    from ..cognitive.state.contracts import ChatDeliveryCompletion
    from .provider import Runtime


@dataclass(frozen=True)
class DistillRequest:
    pass


@dataclass(frozen=True)
class DemoteRequest:
    target: Literal["user", "memory"]
    entry: str


ManualMaintenance = DistillRequest | DemoteRequest


@dataclass(frozen=True)
class _Turn:
    home: Path
    owner: str
    profile: str
    platform: str
    scope_id: str
    session_id: str
    session_key: str
    chat_id: str
    actor: str
    actor_alt: str
    message_id: str


@dataclass(frozen=True)
class _Request:
    id: str
    action: ManualMaintenance
    expires_at: float


_WAITING: dict[_Turn, tuple[_Request, ...]] = {}
_LOCK = RLock()
_TASKS = BackgroundTasks()


def _turn(home: Path, owner: str, scope: ChatScope) -> _Turn:
    return _Turn(
        home,
        owner,
        scope.profile,
        scope.platform,
        scope.scope_id,
        scope.session_id,
        scope.session_key,
        scope.chat_id,
        scope.actor,
        scope.actor_alt,
        scope.message_id,
    )


def accept_private_maintenance(
    provider: Runtime,
    action: ManualMaintenance,
    session_id: str,
    scope: ChatScope,
) -> dict[str, object]:
    fields = current_chat_fields()
    owner = provider.private_chat_owner()
    if (
        not owner
        or scope.visibility != "private"
        or not scope.session_key
        or not scope.message_id
        or session_id != scope.session_id
        or session_id != provider.session_id
        or fields is None
        or not fields.is_messaging_surface
        or delegated_turn(fields)
        or fields.is_cron
        or fields.is_bot
        or not interactive_write(fields)
    ):
        return {"ok": False, "reason": "verified_private_turn_required"}
    key = _turn(provider.home, owner, scope)
    now = time.monotonic()
    with _LOCK:
        for previous, requests in tuple(_WAITING.items()):
            active = tuple(request for request in requests if request.expires_at > now)
            if active:
                _WAITING[previous] = active
            else:
                del _WAITING[previous]
        existing = _WAITING.get(key, ())
        request = next(
            (request for request in existing if request.action == action), None
        )
        if request is None:
            if len(existing) >= 8 or (not existing and len(_WAITING) >= 512):
                return {"ok": False, "reason": "maintenance_queue_full"}
            request = _Request(
                uuid4().hex, action, now + DEFAULT_SNAPSHOT_CACHE_TTL_SECONDS
            )
            _WAITING[key] = (*existing, request)
    return {
        "ok": True,
        "queued": True,
        "state": "awaiting_delivery",
        "request_id": request.id,
    }


def confirm_private_maintenance(
    provider: Runtime,
    delivery: ChatDeliveryCompletion,
    scope: ChatScope,
) -> None:
    receipt = delivery.receipt
    owner = provider.private_chat_owner()
    if (
        not owner
        or not receipt.message_id
        or not getattr(receipt, "incoming_message_id", "")
        or scope.message_id != getattr(receipt, "incoming_message_id", "")
    ):
        return
    home = provider.home
    key = _turn(home, owner, scope)
    with _LOCK:
        requests = _WAITING.pop(key, ())
    if not requests:
        return
    data_dir = provider.data_dir
    config = provider.runtime_config(home)
    llm = provider.runtime_llm()

    for request in requests:
        if request.expires_at <= time.monotonic():
            _report(provider, request, stage="queue", error="request_expired")
            continue

        def run(request: _Request = request) -> None:
            try:
                with hermes_home_scope(home):
                    with provider.open_runtime(
                        home,
                        config,
                        session_id=key.session_id,
                        platform=key.platform,
                    ) as worker:
                        worker.attach_runtime_llm(llm)
                        if worker.private_chat_owner() != key.owner:
                            _report(
                                worker, request, stage="rejected", error="owner_changed"
                            )
                        else:
                            _run(worker, request)
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                _report(provider, request, stage="failed", error=type(exc).__name__)
                raise

        try:
            submit_background_job(
                _TASKS,
                (
                    data_dir,
                    f"{provider.daily_profile_key}:private-maintenance",
                    "private",
                ),
                run,
                session_id=key.session_id,
            )
        except RuntimeError as exc:
            _report(provider, request, stage="queue", error=type(exc).__name__)


def _run(provider: Runtime, request: _Request) -> None:
    action = request.action
    if isinstance(action, DistillRequest):
        error = classify_distill_error(provider.lifecycle.distill())
        _report(
            provider, request, stage="failed" if error else "completed", error=error
        )
        return
    outcome = provider.resident.demote_resident_outcome(action.target, action.entry)
    if outcome.ok:
        _report(provider, request, stage="completed")
    elif outcome.reason in {
        "entry_not_found",
        "entry_ambiguous",
        "retention_protected",
        "user_entry_not_outdated",
        "different_owner",
        "non_primary_context",
        "test_session_isolated",
    }:
        _report(provider, request, stage="rejected", error=outcome.reason)
    else:
        _report(provider, request, stage="failed", error=outcome.reason)


def _report(
    provider: Runtime, request: _Request, *, stage: str, error: str = ""
) -> None:
    provider.status_store.write_maintenance(
        "private_maintenance",
        ok=not error,
        stage=stage,
        error=error,
        details={
            "request_id": request.id,
            "action": "distill"
            if isinstance(request.action, DistillRequest)
            else "demote",
        },
    )
