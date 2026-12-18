from __future__ import annotations

import logging
import threading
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
_QueueTarget = tuple[Path, str, BackgroundLane]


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


class BackgroundJobHandle:
    def __init__(self) -> None:
        self._finished = threading.Event()
        self.succeeded = False
        self.error_code = ""

    def wait(self, timeout: float | None = None) -> bool:
        return self._finished.wait(timeout)


@dataclass(frozen=True)
class _QueuedJob:
    run: Callable[[], None]
    handle: BackgroundJobHandle
    background_tasks: BackgroundTasks
    on_drop: Callable[[], None] | None = None


_updates_changed = threading.Condition(threading.Lock())
_updates: dict[_QueueTarget, deque[_QueuedJob]] = {}


def _drain(target: _QueueTarget, queue: deque[_QueuedJob]) -> None:
    exit_error = ""
    while True:
        with _updates_changed:
            queued = queue.popleft()
        try:
            if exit_error:
                queued.handle.error_code = exit_error
                if queued.on_drop is not None:
                    try:
                        queued.on_drop()
                    except Exception as exc:
                        logger.warning(
                            "sanae_mem: rejected background cleanup failed (lane=%s, error=%s)",
                            target[2],
                            type(exc).__name__,
                        )
            else:
                queued.run()
        except BaseException:
            exit_error = "worker_exited"
        finally:
            queued.background_tasks.complete()
        with _updates_changed:
            queued.handle._finished.set()
            if not queue:
                del _updates[target]
                _updates_changed.notify_all()
                return


def submit_background_job(
    background_tasks: BackgroundTasks,
    target: _QueueTarget,
    job: Callable[[], None],
    *,
    session_id: str = "",
    on_drop: Callable[[], None] | None = None,
) -> BackgroundJobHandle | None:
    """Enqueue *job* onto the single-thread lane queue, returning a wait handle or ``None`` if sealed."""
    directory, profile, lane = target
    queue_target = (Path(directory).expanduser().resolve(), str(profile), lane)
    if not background_tasks.try_register():
        logger.warning(
            "sanae_mem: rejected background job after provider shutdown (lane=%s)",
            queue_target[2],
        )
        return None
    try:
        handle = BackgroundJobHandle()
        status_session = session_id or current_chat_scope().session_id

        def run() -> None:
            try:
                job()
            except BaseException as exc:
                error = type(exc).__name__
                handle.error_code = error
                logger.warning(
                    "sanae_mem: background worker failed (lane=%s, error=%s)",
                    queue_target[2],
                    error,
                )
                write_component_status(
                    queue_target[0],
                    "background_worker",
                    ok=False,
                    stage="drain",
                    error=error,
                    session_id=status_session,
                    track_recovery=True,
                    transport=True,
                    lane=queue_target[2],
                )
                if not isinstance(exc, (Exception, SystemExit)):
                    raise
            else:
                handle.succeeded = True

        queued = _QueuedJob(ctx_bound(run), handle, background_tasks, on_drop)
        with _updates_changed:
            queue = _updates.get(queue_target)
            if queue is not None:
                queue.append(queued)
                return handle
            queue = _updates[queue_target] = deque([queued])
            try:
                spawn_context_thread(
                    _drain,
                    name=f"sanae-bg-{queue_target[2]}",
                    args=(queue_target, queue),
                ).start()
            except BaseException:
                del _updates[queue_target]
                _updates_changed.notify_all()
                raise
    except BaseException:
        background_tasks.complete()
        raise
    return handle


def wait_for_pending_updates(
    target: _QueueTarget | tuple[Path, str] | None = None,
    *,
    lane: BackgroundLane | None = None,
    timeout: float = _WAIT_SECONDS,
) -> bool:
    """Wait for the selected profile and lanes to finish all queued work."""
    owner = None
    if target is not None:
        directory, profile = target[:2]
        owner = (Path(directory).expanduser().resolve(), str(profile))
        if len(target) == 3:
            target_lane = target[2]
            if lane is not None and lane != target_lane:
                raise ValueError(
                    f"conflicting lanes: target has {target_lane!r}, lane argument has {lane!r}"
                )
            lane = target_lane
    with _updates_changed:
        return _updates_changed.wait_for(
            lambda: (
                not any(
                    (owner is None or queued[:2] == owner)
                    and (lane is None or queued[2] == lane)
                    for queued in _updates
                )
            ),
            timeout=max(0.0, timeout),
        )
