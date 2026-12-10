"""Gate only the living profile's verified scheduled activity."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
from pathlib import Path
import sqlite3
from time import time
from typing import TYPE_CHECKING, Any

from ..governance.free_think_state import classify_cron_job
from ..governance.source_context import daily_profile_key
from ..infra.host_bridge import (
    VerifiedCronEnvelope, cron_pre_agent_suppression, cron_profile_home, is_test_isolated_turn,
    profile_has_live_inbound_work, register_cron_pre_agent_gate,
)
from ..storage.sleep_rhythm_store import read_sleep_rhythm
from .scheduled import cron_data_dir
from .sleep_policy import write_sleep_status

if TYPE_CHECKING:
    from ..infra.host_bridge import CronPreAgentSuppression

logger = logging.getLogger(__name__)


def register_sleep_cron(
    home: Path, config_for_home: Callable[[Path], dict[str, Any]],
) -> Callable[[], None]:
    default_dir = (home / "sanae-mem").expanduser().resolve()
    known_dir = default_dir

    def gate(job: Mapping[str, Any], identity: VerifiedCronEnvelope) -> CronPreAgentSuppression | None:
        nonlocal known_dir
        if (cron_profile_home(identity) != home or identity.job_id != job.get("id")
                or identity.bound_owner != job.get("bound_owner") or identity.activity_class != "action"
                or is_test_isolated_turn(identity.session_id)):
            return None
        data_dir = known_dir
        try:
            config = config_for_home(home)
            if classify_cron_job(job, config) != "personal_cron":
                return None
            data_dir = cron_data_dir(home, config)
            known_dir = data_dir
            state = read_sleep_rhythm(data_dir, daily_profile_key(home))
            if state is not None:
                state = state.projected(time(), busy=profile_has_live_inbound_work(home))
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            logger.warning("sanae_mem: could not evaluate scheduled sleep state (%s)", type(exc).__name__)
            write_sleep_status(
                data_dir, default_dir, ok=False, stage="schedule",
                error=type(exc).__name__, session_id=identity.session_id,
            )
            return cron_pre_agent_suppression("sleep_state_unavailable")
        write_sleep_status(
            data_dir, default_dir, ok=True, stage="schedule", session_id=identity.session_id,
        )
        if state is not None and state.accepts_messages_at is not None:
            return cron_pre_agent_suppression("sleeping")
        return None

    return register_cron_pre_agent_gate(gate)
