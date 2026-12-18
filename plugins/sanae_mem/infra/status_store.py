from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Protocol

from .atomic_io import atomic_json_write, file_lock
from .chat_scope import in_public_interaction
from .clock import shanghai_datetime
from .host_bridge import is_test_isolated_turn

logger = logging.getLogger(__name__)
_STATUS_WRITER = RLock()
StatusPayload = dict[str, Any]
StatusMutation = Callable[[StatusPayload], StatusPayload]


def _load_status(path: Path) -> StatusPayload | None:
    """Missing files may be initialized. Unreadable files must not be replaced."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("status root must be an object")
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        logger.warning("sanae_mem: status.json unreadable (%s)", type(exc).__name__)
        return None


def read_status_file(path: Path) -> StatusPayload:
    with _STATUS_WRITER:
        return _load_status(path) or {}


def _component_error_code(value: object) -> str:
    head = re.split(r"[:：]", str(value or "").strip(), maxsplit=1)[0].strip()
    return (head or "unknown")[:80]


def _mutate_status_file(
    data_dir: Path,
    change: StatusMutation,
    *,
    write_if_unchanged: bool = True,
) -> None:
    path = data_dir.expanduser().resolve() / "status.json"
    with _STATUS_WRITER, file_lock(path.with_suffix(".lock")):
        latest = _load_status(path)
        if latest is None:
            return
        updated = change(latest)
        if not isinstance(updated, dict):
            raise TypeError("status mutation must return a dict")
        if write_if_unchanged or updated is not latest:
            atomic_json_write(path, updated)


def write_component_status(
    data_dir: Path,
    component: str,
    *,
    ok: bool,
    stage: str,
    error: str = "",
    session_id: str = "",
    now: datetime | float | None = None,
    track_recovery: bool = False,
    transport: bool = False,
    details: Mapping[str, object] | None = None,
    **extra: object,
) -> None:
    """Write component health. Transport may record health from a public turn."""
    if is_test_isolated_turn(session_id) or (not transport and in_public_interaction()):
        return
    record: dict[str, object] = {
        "ok": bool(ok),
        "stage": str(stage or "unknown"),
        "at": shanghai_datetime(now).isoformat(timespec="seconds"),
    }
    if error or (track_recovery and not ok):
        record["error"] = _component_error_code(error)
    if session_id:
        record["session_id"] = session_id
    record.update(
        {
            key: value
            for key, value in {**(details or {}), **extra}.items()
            if value not in (None, "")
        }
    )

    def merge(payload: StatusPayload) -> StatusPayload:
        current = payload.get("components")
        components = dict(current) if isinstance(current, dict) else {}
        if track_recovery:
            prior = components.get(component)
            previous = prior if isinstance(prior, dict) else {}
            was_failed = previous.get("ok") is False
            if ok and not was_failed:
                return payload
            count = previous.get("failure_count")
            count = count if type(count) is int else int(was_failed)
            record["failure_count"] = 0 if transport and ok else count + int(not ok)
            record["last_failure"] = previous.get("error") if ok else record["error"]
            record["last_failure_at"] = previous.get("at") if ok else record["at"]
        components[component] = record
        return {**payload, "components": components}

    try:
        _mutate_status_file(data_dir, merge, write_if_unchanged=not track_recovery)
    except OSError as exc:
        logger.warning(
            "sanae_mem: %s status write failed (%s)", component, type(exc).__name__
        )


@dataclass(frozen=True)
class ComponentFailure:
    component: str
    stage: str
    error: str


_DEFERRED_READ_FAILURES: ContextVar[dict[tuple[Path, str], ComponentFailure] | None] = (
    ContextVar(
        "sanae_mem_deferred_read_failures",
        default=None,
    )
)


@contextmanager
def defer_read_failures() -> Iterator[dict[tuple[Path, str], ComponentFailure]]:
    failures: dict[tuple[Path, str], ComponentFailure] = {}
    token = _DEFERRED_READ_FAILURES.set(failures)
    try:
        yield failures
    finally:
        _DEFERRED_READ_FAILURES.reset(token)


def report_component_failure(
    data_dir: Path,
    component: str,
    *,
    stage: str,
    error: str,
    session_id: str = "",
) -> None:
    deferred = _DEFERRED_READ_FAILURES.get()
    if deferred is not None:
        deferred[data_dir, component] = ComponentFailure(component, stage, error)
        return
    write_component_status(
        data_dir, component, ok=False, stage=stage, error=error, session_id=session_id
    )


def write_read_failures(
    failures: tuple[ComponentFailure, ...],
    *,
    data_dir: Path,
    session_id: str,
) -> None:
    for item in failures:
        write_component_status(
            data_dir,
            item.component,
            ok=False,
            stage=item.stage,
            error=item.error,
            session_id=session_id,
        )


class StatusScope(Protocol):
    @property
    def data_dir(self) -> Path: ...

    @property
    def session_id(self) -> str: ...


@dataclass(frozen=True)
class StatusTarget:
    data_dir: Path
    session_id: str


class StatusStore:
    def __init__(
        self,
        scope: StatusScope,
    ) -> None:
        self._scope = scope

    def read(self) -> StatusPayload:
        return read_status_file(self._scope.data_dir / "status.json")

    @staticmethod
    def roll_date(payload: StatusPayload, today: str) -> None:
        """Reset the counters owned by the shared natural-day ``date`` field."""
        if payload.get("date") == today:
            return
        payload["date"] = today
        for key in (
            "daily_writes",
            "daily_scheduled_asks",
            "daily_scheduled_attempts",
            "daily_candidate_reviews",
            "daily_resident_reviews",
            "daily_compactor_runs",
            "distill_errors_today",
        ):
            payload[key] = 0

    def mutate(
        self,
        change: StatusMutation,
        *,
        session_id: str = "",
        data_dir: Path | None = None,
        write_if_unchanged: bool = True,
    ) -> None:
        if in_public_interaction():
            return
        if is_test_isolated_turn(session_id or self._scope.session_id):
            return
        _mutate_status_file(
            data_dir if data_dir is not None else self._scope.data_dir,
            change,
            write_if_unchanged=write_if_unchanged,
        )

    def record_user_active(self, now: datetime | None = None) -> None:
        def record(status: StatusPayload) -> StatusPayload:
            status["last_user_active_at"] = (
                now or datetime.now().astimezone()
            ).isoformat()
            return status

        self.mutate(record)

    def record_write(self, now: datetime) -> None:
        date = now.date().isoformat()

        def record(payload: StatusPayload) -> StatusPayload:
            self.roll_date(payload, date)
            count = int(payload.get("daily_writes", 0))
            payload.update(
                {"daily_writes": count + 1, "last_write_at": now.isoformat()}
            )
            return payload

        self.mutate(record)

    def write_maintenance(
        self,
        component: str,
        *,
        ok: bool,
        stage: str,
        error: str = "",
        now: datetime | float | None = None,
        data_dir: Path | None = None,
        track_recovery: bool = False,
        transport: bool = False,
        details: Mapping[str, object] | None = None,
    ) -> None:
        write_component_status(
            data_dir if data_dir is not None else self._scope.data_dir,
            component,
            ok=ok,
            stage=stage,
            error=error,
            now=now,
            session_id=self._scope.session_id,
            track_recovery=track_recovery,
            transport=transport,
            details=details,
        )
