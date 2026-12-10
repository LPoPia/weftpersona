from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..infra.chat_scope import current_chat_scope
from ..infra.host_bridge import (
    ctx_bound,  # pyright: ignore[reportAttributeAccessIssue]
    spawn_context_thread,  # pyright: ignore[reportAttributeAccessIssue]
)
from ..infra.status_store import write_component_status

logger = logging.getLogger(__name__)

_WAIT_SECONDS = 3.0
BackgroundLane = Literal["private", "group", "cron"]
_LegacyTarget = tuple[Path, str]
_QueueTarget = tuple[Path, str, BackgroundLane]
_Target = _QueueTarget
_TargetLike = _QueueTarget | _LegacyTarget


class BackgroundTasks:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._active = 0
        self._sealed = False

    def try_register(self) -> bool:
        with self._condition:
            if self._sealed:
                return False
            self._active += 1
            return True

    def complete(self) -> None:
        with self._condition:
            if self._active > 0:
                self._active -= 1
            if not self._active:
                self._condition.notify_all()

    def seal_and_wait(self) -> None:
        with self._condition:
            self._sealed = True
            while self._active:
                self._condition.wait()

    def unseal(self) -> None:
        with self._condition:
            self._sealed = False
            self._condition.notify_all()

    @contextmanager
    def track(self) -> Iterator[bool]:
        registered = self.try_register()
        try:
            yield registered
        finally:
            if registered:
                self.complete()

    @contextmanager
    def pause(self, *, unseal_on_exit: bool = False) -> Iterator[None]:
        with self._condition:
            was_sealed = self._sealed
            self._sealed = True
            while self._active:
                self._condition.wait()
        unsealed = False
        try:
            yield
            unsealed = unseal_on_exit
        finally:
            with self._condition:
                self._sealed = False if unsealed else was_sealed
                if not self._sealed:
                    self._condition.notify_all()


@dataclass
class _JobOutcome:
    succeeded: bool = False
    error_code: str = ""


@dataclass(frozen=True)
class BackgroundJobHandle:
    """Bounded-wait handle for a queued background job."""

    target: _QueueTarget
    execution_id: str
    _finished: threading.Event
    _outcome: _JobOutcome

    def wait(self, timeout: float | None = None) -> bool:
        return self._finished.wait(timeout)

    @property
    def done(self) -> bool:
        return self._finished.is_set()

    @property
    def succeeded(self) -> bool | None:
        if not self._finished.is_set():
            return None
        return self._outcome.succeeded

    @property
    def error_code(self) -> str:
        if not self._finished.is_set():
            return ""
        return self._outcome.error_code


@dataclass(frozen=True)
class _QueuedJob:
    run: Callable[[], None]
    finished: threading.Event
    background_tasks: BackgroundTasks
    execution_id: str
    outcome: _JobOutcome
    on_drop: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        if self.background_tasks is None:
            raise ValueError("background job requires a background task registry")


@dataclass
class _Updates:
    queue: deque[_QueuedJob]
    latest: threading.Event


_updates_lock = threading.Lock()
_updates: dict[_QueueTarget, _Updates] = {}
_executions: dict[str, list[threading.Event]] = {}


def _normalize_lane(lane: str) -> BackgroundLane:
    if lane == "private":
        return "private"
    if lane == "group":
        return "group"
    if lane == "cron":
        return "cron"
    raise ValueError(f"unsupported background queue lane: {lane!r}")


def _normalize_queue_target(
    target: _TargetLike,
    *,
    default_lane: BackgroundLane = "private",
) -> _QueueTarget:
    if len(target) == 3:
        data_dir, profile_key, lane = target
        return (Path(data_dir).expanduser().resolve(), str(profile_key), _normalize_lane(lane))
    if len(target) == 2:
        data_dir, profile_key = target
        return (Path(data_dir).expanduser().resolve(), str(profile_key), default_lane)
    raise ValueError(f"expected (data_dir, profile_key[, lane]) target, got {target!r}")


def _parse_target_filter(
    target: _TargetLike | None,
    lane: BackgroundLane | None,
) -> tuple[tuple[Path, str] | None, BackgroundLane | None]:
    normalized_lane = _normalize_lane(lane) if lane is not None else None
    if target is None:
        return None, normalized_lane
    if len(target) == 3:
        data_dir, profile_key, target_lane = target
        resolved_lane = _normalize_lane(target_lane)
        if normalized_lane is not None and normalized_lane != resolved_lane:
            raise ValueError(
                f"conflicting lanes: target has {resolved_lane!r}, lane argument has {normalized_lane!r}"
            )
        return (Path(data_dir).expanduser().resolve(), str(profile_key)), resolved_lane
    if len(target) == 2:
        data_dir, profile_key = target
        return (Path(data_dir).expanduser().resolve(), str(profile_key)), normalized_lane
    raise ValueError(f"expected (data_dir, profile_key[, lane]) target, got {target!r}")


def _matches_queue_target(
    queue_target: _QueueTarget,
    owner_filter: tuple[Path, str] | None,
    lane_filter: BackgroundLane | None,
) -> bool:
    if owner_filter is not None and (queue_target[0], queue_target[1]) != owner_filter:
        return False
    if lane_filter is not None and queue_target[2] != lane_filter:
        return False
    return True


def _remove_execution_event_locked(execution_id: str, finished: threading.Event) -> None:
    events = _executions.get(execution_id)
    if events is None:
        return
    remaining = [item for item in events if item is not finished]
    if remaining:
        _executions[execution_id] = remaining
    else:
        _executions.pop(execution_id, None)


def _finish_job(queued: _QueuedJob) -> None:
    queued.background_tasks.complete()
    queued.finished.set()
    if queued.execution_id:
        with _updates_lock:
            _remove_execution_event_locked(queued.execution_id, queued.finished)


def _drain(target: _QueueTarget, updates: _Updates) -> None:
    exit_error = ""
    while True:
        with _updates_lock:
            if not updates.queue:
                del _updates[target]
                return
            queued = updates.queue.popleft()
        try:
            if exit_error:
                queued.outcome.error_code = exit_error
                if queued.on_drop is not None:
                    try:
                        queued.on_drop()
                    except Exception as exc:
                        logger.warning("sanae_mem: rejected background cleanup failed (lane=%s, error=%s)",
                                       target[2], type(exc).__name__)
            else:
                queued.run()
        except BaseException:
            exit_error = "worker_exited"
        finally:
            _finish_job(queued)


def submit_background_job(
    background_tasks: BackgroundTasks,
    target: _TargetLike,
    job: Callable[[], None],
    *,
    execution_id: str = "",
    session_id: str = "",
    on_drop: Callable[[], None] | None = None,
) -> BackgroundJobHandle | None:
    """Enqueue *job* onto the single-thread lane queue, returning a wait handle or ``None`` if sealed."""
    if background_tasks is None:
        raise ValueError("background queue submission requires a background task registry")
    queue_target = _normalize_queue_target(target)
    exec_id = str(execution_id or "").strip()
    if not background_tasks.try_register():
        logger.warning(
            "sanae_mem: rejected background job after provider shutdown (lane=%s)",
            queue_target[2],
        )
        return None
    try:
        finished = threading.Event()
        outcome = _JobOutcome()
        status_session = session_id or current_chat_scope().session_id

        def run() -> None:
            try:
                job()
            except BaseException as exc:
                error = type(exc).__name__
                outcome.error_code = error
                logger.warning("sanae_mem: background worker failed (lane=%s, error=%s)",
                               queue_target[2], error)
                write_component_status(
                    queue_target[0], "background_worker", ok=False, stage="drain",
                    error=error, session_id=status_session, track_recovery=True,
                    transport=True, lane=queue_target[2],
                )
                if not isinstance(exc, (Exception, SystemExit)):
                    raise
            else:
                outcome.succeeded = True

        queued = _QueuedJob(
            run=ctx_bound(run),
            finished=finished,
            background_tasks=background_tasks,
            execution_id=exec_id,
            outcome=outcome,
            on_drop=on_drop,
        )
        handle = BackgroundJobHandle(
            target=queue_target,
            execution_id=exec_id,
            _finished=finished,
            _outcome=outcome,
        )
        with _updates_lock:
            if exec_id:
                _executions.setdefault(exec_id, []).append(finished)
            updates = _updates.get(queue_target)
            if updates is not None:
                updates.queue.append(queued)
                updates.latest = finished
                return handle
            updates = _updates[queue_target] = _Updates(deque([queued]), finished)
            try:
                spawn_context_thread(
                    _drain,
                    name=f"sanae-bg-{queue_target[2]}",
                    args=(queue_target, updates),
                ).start()
            except BaseException:
                del _updates[queue_target]
                if exec_id:
                    _remove_execution_event_locked(exec_id, finished)
                raise
    except BaseException:
        background_tasks.complete()
        raise
    return handle


def wait_for_pending_updates(
    target: _TargetLike | None = None,
    *,
    lane: BackgroundLane | None = None,
    timeout: float = _WAIT_SECONDS,
) -> bool:
    """Wait deterministically for queued background updates matching *target* and *lane*."""
    owner_filter, lane_filter = _parse_target_filter(target, lane)
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        with _updates_lock:
            events = [
                updates.latest
                for queue_target, updates in _updates.items()
                if _matches_queue_target(queue_target, owner_filter, lane_filter)
                and not updates.latest.is_set()
            ]
        if not events:
            return True
        for event in events:
            remaining = max(0.0, deadline - time.monotonic())
            if not event.wait(remaining):
                return False


def wait_for_execution(execution_id: str, *, timeout: float = _WAIT_SECONDS) -> bool:
    """Wait outside all locks for queued/running jobs matching *execution_id*."""
    exec_id = str(execution_id or "").strip()
    if not exec_id:
        raise ValueError("execution_id must be a non-empty string")
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        with _updates_lock:
            events = tuple(ev for ev in _executions.get(exec_id, ()) if not ev.is_set())
        if not events:
            return True
        for event in events:
            remaining = max(0.0, deadline - time.monotonic())
            if not event.wait(remaining):
                return False
