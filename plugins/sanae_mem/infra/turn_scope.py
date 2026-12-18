"""Shared immutable Step 2 identity for permission checks and cognitive state."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .chat_scope import ChatScope

TurnScene = Literal[
    "private_maintainer",
    "private_external",
    "managed_group",
    "restricted_public",
    "personal_cron",
    "maintenance_cron",
    "local_operator",
]


@dataclass(frozen=True)
class TurnScope:
    """Step-2 verified turn scope passed to Step-3 read, Step-4 render, and Step-5 settle."""

    profile_home: Path
    data_dir: Path
    profile_key: str
    session_id: str
    turn_id: str
    scene: TurnScene
    read_owner_keys: tuple[str, ...] = ()
    write_owner_key: str = ""
    commitment_owner_keys: tuple[str, ...] = ()
    is_maintainer: bool = False
    is_test_isolated: bool = False
    is_delegated_child: bool = False
    durable_native_thread: bool = False
    cron_job_id: str = ""
    cron_execution_id: str = ""
    chat: ChatScope = ChatScope("local")
    profile: str = ""
