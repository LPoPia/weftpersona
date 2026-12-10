"""Database access for one profile's physiology ledger."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from ..infra.sleep_rhythm import SleepRhythmState, SleepRhythmStore
from .database import CURRENT_SCHEMA_VERSION, open_database, open_readonly_database, supported_schema_version
from .sqlite_facade import connect_readwrite


@contextmanager
def open_sleep_rhythm(data_dir: Path, profile_key: str) -> Iterator[SleepRhythmStore]:
    path = data_dir / "sanae.db"
    if path.is_file():
        with closing(connect_readwrite(path, create=False)) as connection:
            if supported_schema_version(connection) == CURRENT_SCHEMA_VERSION:
                yield SleepRhythmStore(connection, profile_key)
                return
    with closing(open_database(path)) as connection:
        yield SleepRhythmStore(connection, profile_key)


def read_sleep_rhythm(data_dir: Path, profile_key: str) -> SleepRhythmState | None:
    path = data_dir / "sanae.db"
    if not path.is_file():
        return None
    with closing(open_readonly_database(path)) as connection:
        if supported_schema_version(connection) != CURRENT_SCHEMA_VERSION:
            return None
        return SleepRhythmStore(connection, profile_key).view()
