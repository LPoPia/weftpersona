from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import closing
from datetime import datetime, tzinfo
import logging
from pathlib import Path
import sqlite3
from typing import Any

from ..governance.source_context import current_chat_scope
from ..governance.source_receipts import parse_source_utterance, read_source_receipts
from ..infra.contracts import ViveMindError
from ..infra.host_bridge import (
    get_hermes_home,
    hermes_home_scope,
    is_delegated_child_turn,
    query_verified_cron_send_records,
    read_cron_failure_execution_ids,
)
from ..infra.host_bridge import load_plugin_config


logger = logging.getLogger(__name__)
HEADER = "[我刚才在别处说过]"
_SEPARATOR = "｜"
_CONTINUATION = "> "


def _readable_owners(owner_key: Any, *, data_dir: Any = None, home: Any = None) -> tuple[str, ...]:
    if isinstance(owner_key, (list, tuple, set, frozenset)):
        return tuple(sorted({str(k).strip() for k in owner_key if str(k).strip()}))
    owner = str(owner_key or "").strip()
    if not owner:
        return ()
    from ..governance.account_binding import current_profile, read_owners
    from ..infra.host_bridge import get_hermes_home
    cfg = load_plugin_config()
    resolved_home = Path(home) if home is not None else get_hermes_home()
    directory = Path(data_dir if data_dir is not None else (cfg.get("data_dir") or resolved_home / "sanae-mem"))
    path = directory.expanduser().resolve() / "sanae.db"
    profile = current_profile(resolved_home)
    if path.is_file():
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
                return read_owners(owner, config=cfg, connection=conn, profile=profile)
        except sqlite3.Error as exc:
            logger.warning("sanae_mem: self_utterances read_owners failed (%s)", type(exc).__name__)
            return (owner,)
    cfg_scoped = {**cfg, "data_dir": str(directory)} if data_dir is not None else cfg
    return read_owners(owner, config=cfg_scoped, profile=profile)


def _owner_sql(column: str, owners: tuple[str, ...]) -> tuple[str, list[str]]:
    if len(owners) == 1:
        return f"{column}=?", [owners[0]]
    return f"{column} IN (%s)" % ",".join("?" for _ in owners), list(owners)


def _previous_reply_time(owner_key, session_id: str, platform: str = "", *,
                         home: Path | None = None, data_dir: Path | None = None) -> float | None:
    from ..infra.host_bridge import get_hermes_home
    home = Path(home) if home is not None else get_hermes_home()
    directory = Path(data_dir or load_plugin_config().get("data_dir") or home / "sanae-mem")
    path = directory.expanduser().resolve() / "sanae.db"
    owners = _readable_owners(owner_key, data_dir=data_dir, home=home)
    if not owners or not session_id or not path.is_file():
        return None
    owner_clause, owner_params = _owner_sql("owner_key", owners)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            row = conn.execute(
                f"SELECT delivered_at FROM session_reply_watermarks "
                f"WHERE {owner_clause} AND session_id=? ORDER BY delivered_at DESC LIMIT 1",
                (*owner_params, session_id),
            ).fetchone()
            if row is None and platform:
                row = conn.execute(
                    f"SELECT delivered_at FROM session_reply_watermarks "
                    f"WHERE {owner_clause} AND platform=? AND session_id!=? ORDER BY delivered_at DESC LIMIT 1",
                    (*owner_params, platform, session_id),
                ).fetchone()
            return float(row[0]) if row is not None else None
    except sqlite3.Error as exc:
        logger.warning("sanae_mem: self_utterances previous_reply_time query failed (%s)", type(exc).__name__)
        return None


def _private_receipt_route(owner_key: str, session_id: str, home=None):
    from ..infra.host_bridge import get_hermes_home
    from ..governance.source_context import resolve_chat_identity
    scope = current_chat_scope()
    if (not owner_key or not session_id or scope.session_id != session_id
            or scope.visibility != "private" or is_delegated_child_turn()):
        return None
    active_home = get_hermes_home().resolve()
    if home is not None and Path(home).resolve() != active_home:
        return None
    config = load_plugin_config()
    identity = resolve_chat_identity(scope, config)
    if identity.private_owner_key != owner_key:
        if not (
            scope.owner == owner_key
            and not config.get("memory_identity")
            and not config.get("maintainer_account_bindings")
        ):
            return None
    return active_home, scope.platform, scope.actor, scope.chat_id, scope.thread_id


def recent_self_utterances(
    owner_key: str, session_id: str, *, home=None, data_dir=None, since=None,
    unconsumed_only: bool = False, read_owners=(),
) -> str:
    """Read receipts only in the current bound, private main turn; never append a chat row."""
    route = _private_receipt_route(owner_key, session_id, home)
    if route is None:
        return ""
    owners = _readable_owners(read_owners or owner_key, data_dir=data_dir, home=route[0])
    clock = datetime.now().astimezone()
    window_floor = clock.timestamp() - 12 * 60 * 60
    if since is None and unconsumed_only:
        try:
            since = _previous_reply_time(owners, session_id, route[1], home=route[0], data_dir=data_dir)
        except (sqlite3.Error, OSError, ViveMindError) as exc:
            logger.warning("Could not read previous reply time (%s)", type(exc).__name__)
    lower = window_floor if since is None else max(window_floor, since)
    rows = _self_utterance_rows(
        owners, route, data_dir=data_dir, since=lower, through=clock.timestamp(),
    )
    if not rows:
        return ""
    return "\n".join([HEADER, *_format_experience_rows(rows, clock.tzinfo)])


def _normalize_owner_tuple(owner_key: object) -> tuple[str, ...]:
    if isinstance(owner_key, (list, tuple, set, frozenset)):
        return tuple(dict.fromkeys(str(k).strip() for k in owner_key if str(k).strip()))
    single = str(owner_key or "").strip()
    return (single,) if single else ()


def _read_filtered_cron_sent_rows(
    owners: tuple[str, ...],
    *,
    since: float,
    through: float,
    platform: str = "",
    chat_id: str = "",
    thread_id: str | None = None,
    exclude_execution_id: str = "",
    raise_on_error: bool = False,
) -> list[tuple[float, str]]:
    if not owners:
        return []
    records = []
    seen_ids: set[tuple[int, str, float]] = set()
    for owner in owners:
        for record in query_verified_cron_send_records(
            bound_owner=owner,
            platform=platform,
            chat_id=chat_id,
            thread_id=thread_id,
            since_ts=since,
            until_ts=through,
            raise_on_error=raise_on_error,
        ):
            dedup_key = (record.row_id, record.execution_id, record.delivered_at)
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)
            records.append(record)
    if not records:
        return []
    records.sort(key=lambda item: (item.delivered_at, item.row_id))
    exec_ids = tuple(dict.fromkeys(item.execution_id for item in records if item.execution_id))
    failure_exec_ids = read_cron_failure_execution_ids(exec_ids, raise_on_error=True)
    exclude_eid = exclude_execution_id.strip()
    out: list[tuple[float, str]] = []
    for record in records:
        if record.delivered_at <= 0 or not (since < record.delivered_at <= through):
            continue
        if exclude_eid and record.execution_id == exclude_eid:
            continue
        if record.execution_id and record.execution_id in failure_exec_ids:
            continue
        utterance = parse_source_utterance(record.text, activity_class=record.activity_class)
        if utterance.kind == "speech":
            out.append((record.delivered_at, utterance.body))
    return out


def _confirmed_cron_sent_rows(
    owner_key: object,
    route: tuple[Path, str, str, str, str] | None,
    *,
    since: float,
    through: float,
    raise_on_error: bool = False,
) -> list[tuple[float, str]]:
    """Read only transport-confirmed, non-failure sends for the exact private route."""
    if route is None:
        return []
    resolved_home, platform, _, chat_id, thread_id = route
    owners = _normalize_owner_tuple(owner_key)
    if not owners:
        return []
    with hermes_home_scope(resolved_home):
        return _read_filtered_cron_sent_rows(
            owners,
            since=since,
            through=through,
            platform=platform,
            chat_id=chat_id,
            thread_id=thread_id,
            raise_on_error=raise_on_error,
        )


def _self_utterance_rows(owner_key, route, *, data_dir, since, through, strict=False, read_owners=()):
    owners = _readable_owners(read_owners or owner_key, data_dir=data_dir, home=route[0] if route else None)
    rows = []
    try:
        rows.extend((stamp, "定时主动发言", text) for stamp, text in _confirmed_cron_sent_rows(
            owners, route, since=since, through=through, raise_on_error=strict))
    except (sqlite3.Error, OSError, ViveMindError) as exc:
        if strict:
            raise
        logger.warning("Could not read cron send receipts (%s)", type(exc).__name__)
    try:
        receipts = read_source_receipts(data_dir, owners, since, through)
        rows.extend((item.delivered_at, item.label, item.text) for item in receipts)
    except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError) as exc:
        if strict:
            raise
        logger.warning("Could not read external source send receipts (%s)", type(exc).__name__)
    return [(stamp, label, text) for stamp, label, text in rows if since < stamp <= through]


def cron_self_utterance_lines(
    owner_key: str,
    *,
    home: Path | None = None,
    data_dir: Path | None = None,
    since: float | None = None,
    through: float | None = None,
    read_owners: Sequence[str] = (),
    exclude_execution_id: str = "",
) -> tuple[str, ...]:
    """Read confirmed cron sends and owner-scoped source receipts without touching watermarks."""
    owner = str(owner_key or "").strip()
    if not owner:
        return ()
    resolved_home = (
        Path(home).expanduser().resolve()
        if home is not None
        else get_hermes_home().expanduser().resolve()
    )
    clock = datetime.now().astimezone()
    through_ts = float(through) if through is not None else clock.timestamp()
    window_floor = through_ts - 12 * 60 * 60
    lower = window_floor if since is None else max(window_floor, float(since))
    if lower >= through_ts:
        return ()

    with hermes_home_scope(resolved_home):
        cfg = load_plugin_config()
        directory = Path(
            data_dir if data_dir is not None else (cfg.get("data_dir") or resolved_home / "sanae-mem")
        ).expanduser().resolve()
        authorized = set(_readable_owners(owner, data_dir=directory, home=resolved_home))
        if read_owners:
            requested = {str(item).strip() for item in read_owners if str(item).strip()}
            owners = tuple(sorted(authorized & requested))
        else:
            owners = tuple(sorted(authorized))
        if not owners:
            return ()

        rows: list[tuple[float, str, str]] = []
        try:
            cron_rows = _read_filtered_cron_sent_rows(
                owners,
                since=lower,
                through=through_ts,
                exclude_execution_id=exclude_execution_id,
            )
            rows.extend((stamp, "定时主动发言", text) for stamp, text in cron_rows)
        except (sqlite3.Error, OSError, ViveMindError) as exc:
            logger.warning("Could not read cron send receipts (%s)", type(exc).__name__)

        try:
            receipts = read_source_receipts(directory, owners, lower, through_ts)
            for item in receipts:
                if item.text and item.text.strip() and lower < item.delivered_at <= through_ts:
                    rows.append((item.delivered_at, item.label, item.text))
        except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError, ViveMindError) as exc:
            logger.warning("Could not read external source send receipts (%s)", type(exc).__name__)

    if not rows:
        return ()
    return tuple(_format_experience_rows(rows, clock.tzinfo))


def render_cron_self_utterances(
    owner_key: str,
    *,
    home: Path | None = None,
    data_dir: Path | None = None,
    since: float | None = None,
    through: float | None = None,
    read_owners: Sequence[str] = (),
    exclude_execution_id: str = "",
) -> str:
    """Render the ``[我刚才在别处说过]`` block for a verified personal cron turn."""
    lines = cron_self_utterance_lines(
        owner_key,
        home=home,
        data_dir=data_dir,
        since=since,
        through=through,
        read_owners=read_owners,
        exclude_execution_id=exclude_execution_id,
    )
    if not lines:
        return ""
    return "\n".join((HEADER, *lines))


def _format_experience_rows(
    rows: Sequence[tuple[float, str, str]],
    tz: tzinfo | None,
) -> Iterator[str]:
    indexed = sorted(
        ((stamp, seq, label, text) for seq, (stamp, label, text) in enumerate(rows)),
        key=lambda item: (item[0], item[1]),
    )
    for stamp, _seq, label, text in indexed:
        timestamp = datetime.fromtimestamp(stamp, tz=tz).strftime("%Y-%m-%d %H:%M")
        first, *tail = text.split("\n")
        yield _SEPARATOR.join((timestamp, label, first))
        yield from (_CONTINUATION + line for line in tail)
