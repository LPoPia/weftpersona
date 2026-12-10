"""Apply one profile's sleep state at trusted ingress and live gateway clock ticks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Any

from ..governance.account_binding import maintainer_anchor
from ..governance.source_context import daily_profile_key, resolve_chat_identity
from ..infra.chat_scope import ChatScope, PRIVATE_CHAT_TYPES, PUBLIC_CHAT_TYPES
from ..infra.host_bridge import (
    host_session_source_fields, inbound_hold_decision, is_test_isolated_turn,
    register_inbound_hold_policy, register_profile_clock_tick,
)
from ..infra.sleep_rhythm import SleepRhythmState
from ..infra.status_store import write_component_status
from ..infra.textutil import _bool
from ..storage.sleep_rhythm_store import open_sleep_rhythm, read_sleep_rhythm
from .scheduled import cron_data_dir

if TYPE_CHECKING:
    from ..infra.host_bridge import InboundHoldDecision, InboundHoldRequest

logger = logging.getLogger(__name__)

_BURST_SECONDS = 150


def _mechanical_wake(request: InboundHoldRequest, *, state: SleepRhythmState, sleep_started: float) -> bool:
    threshold = state.wake_message_threshold(request.arrived_at)
    floor = max(sleep_started, request.arrived_at - _BURST_SECONDS)
    signals = {
        signal.message_id for signal in request.held_messages
        if signal.message_id and floor <= signal.arrived_at <= request.arrived_at
    }
    signals.add(request.message_id)
    return len(signals) >= threshold


def write_sleep_status(
    data_dir: Path,
    default_dir: Path,
    *,
    ok: bool,
    stage: str,
    error: str = "",
    session_id: str = "",
) -> None:
    """Record sleep_rhythm status and clear any stale default-dir failure on recovery."""
    write_component_status(
        data_dir, "sleep_rhythm", ok=ok, stage=stage, error=error,
        session_id=session_id, track_recovery=True, transport=True,
    )
    resolved_default = default_dir.expanduser().resolve()
    if ok and data_dir != resolved_default and (resolved_default / "status.json").is_file():
        write_component_status(
            resolved_default, "sleep_rhythm", ok=True, stage=stage,
            session_id=session_id, track_recovery=True, transport=True,
        )


def register_sleep_ingress(
    home: Path, config_for_home: Callable[[Path], dict[str, Any]],
) -> Callable[[], None]:
    default_dir = (home / "sanae-mem").expanduser().resolve()
    known_dir = default_dir

    def hold(request: InboundHoldRequest) -> InboundHoldDecision:
        nonlocal known_dir
        if is_test_isolated_turn(request.session_id):
            return inbound_hold_decision()
        data_dir = known_dir
        try:
            config = config_for_home(home)
            if _bool(config.get("shadow"), False) or not maintainer_anchor(config):
                return inbound_hold_decision()
            fields = host_session_source_fields(request.route_source)
            kind = fields.scene_chat_type or fields.chat_type
            private = kind in PRIVATE_CHAT_TYPES or kind == "c2c"
            if fields.is_bot or (not private and kind not in PUBLIC_CHAT_TYPES):
                return inbound_hold_decision()
            data_dir = cron_data_dir(home, config)
            known_dir = data_dir
            if request.test_preview:
                state = read_sleep_rhythm(data_dir, daily_profile_key(home))
                if state is None:
                    decision = inbound_hold_decision()
                else:
                    projected = state.projected(
                        request.arrived_at, busy=request.responding or request.live_personal_async_work,
                    )
                    decision = inbound_hold_decision(held_until=projected.accepts_messages_at)
                write_sleep_status(data_dir, default_dir, ok=True, stage="ingress", session_id=request.session_id)
                return decision
            with open_sleep_rhythm(data_dir, daily_profile_key(home)) as store:
                previous = store.view()
                now = max(request.arrived_at, previous.updated_at) if previous is not None else request.arrived_at
                state = store.advance(
                    now, responding=request.responding,
                    unfinished_personal_work=request.live_personal_async_work, enable_sleep=True,
                )
                decision = inbound_hold_decision(held_until=state.accepts_messages_at)
                if state.accepts_messages_at is None:
                    decision = inbound_hold_decision(release_existing=bool(request.held_messages))
                elif (state.stage == "asleep" and state.sleep_started_at is not None
                        and state.wake_target_at is not None and private and request.message_id):
                    scope = ChatScope(
                        "private", fields.platform, fields.sender_id, fields.sender_id_alt,
                        fields.message_id, kind, fields.chat_id, session_id=request.session_id,
                        scope_id=fields.scope_id, profile=fields.profile, is_bot=fields.is_bot,
                    )
                    identity = resolve_chat_identity(scope, config)
                    if identity.maintainer and _mechanical_wake(
                        request, state=state, sleep_started=state.sleep_started_at,
                    ):
                        wake_kind = "nap_single_message" if state.is_nap else "verified_inbound_burst"
                        store.disturb(now, kind=wake_kind)
                        decision = inbound_hold_decision(release_existing=True)
            write_sleep_status(data_dir, default_dir, ok=True, stage="ingress", session_id=request.session_id)
            return decision
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            logger.warning("sanae_mem: could not evaluate ingress sleep state (%s)", type(exc).__name__)
            write_sleep_status(
                data_dir, default_dir, ok=False, stage="ingress",
                error=type(exc).__name__, session_id=request.session_id,
            )
            raise

    return register_inbound_hold_policy(hold)


@dataclass(frozen=True)
class SleepClockObserver:
    component: str
    on_tick: Callable[[float], None]


def register_sleep_clock(
    home: Path, config_for_home: Callable[[Path], dict[str, Any]], *,
    observers: tuple[SleepClockObserver, ...] = (),
) -> Callable[[], None]:
    default_dir = (home / "sanae-mem").expanduser().resolve()
    known_dir = default_dir

    def tick(now: float, busy: bool) -> None:
        nonlocal known_dir
        data_dir = known_dir
        try:
            config = config_for_home(home)
            if _bool(config.get("shadow"), False) or not maintainer_anchor(config):
                return
            data_dir = cron_data_dir(home, config)
            known_dir = data_dir
            with open_sleep_rhythm(data_dir, daily_profile_key(home)) as store:
                store.advance(
                    now, responding=busy, unfinished_personal_work=busy,
                    enable_sleep=True, ignore_stale_clock=True,
                )
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            logger.warning("sanae_mem: could not advance the live sleep clock (%s)", type(exc).__name__)
            write_sleep_status(
                data_dir, default_dir, ok=False, stage="clock", error=type(exc).__name__,
            )
        else:
            write_sleep_status(data_dir, default_dir, ok=True, stage="clock")
        for observer in observers:
            try:
                observer.on_tick(now)
            except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                logger.warning("sanae_mem: %s clock work failed (%s)", observer.component, type(exc).__name__)
                write_component_status(
                    data_dir, observer.component, ok=False, stage="clock",
                    error=type(exc).__name__, track_recovery=True, transport=True,
                )

    return register_profile_clock_tick(tick)
