"""Clean bridge between ViveMind (``sanae_mem``) and ``hermes_host_contracts``.

Uses only public host extension contracts when available and degrades cleanly on
unmodified upstream Hermes checkouts without importing custom/private underscore
internals.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
from contextlib import closing, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Mapping,
    Protocol,
    Sequence,
    TypeAlias,
    TypeVar,
)

from ..storage.database import connect_readonly, owner_predicate
from .contracts import ViveMindError

logger = logging.getLogger(__name__)

try:
    import hermes_host_contracts as _hc
except ModuleNotFoundError as exc:
    if exc.name != "hermes_host_contracts":
        raise
    _hc = None  # type: ignore[assignment]

try:
    import hermes_test_isolation as _hti
except ModuleNotFoundError as exc:
    if exc.name != "hermes_test_isolation":
        raise
    _hti = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from agent.memory_provider import (
        MemoryProvider,
        RecallStatus,
        ctx_bound,
        spawn_context_thread,
    )
    from hermes_host_contracts import (
        BackgroundImageTask,
    )
    from hermes_host_contracts import CronCompletionEvent as CronCompletion
    from hermes_host_contracts import (
        CronExecutionEnvelope as VerifiedCronEnvelope,
    )
    from hermes_host_contracts import TurnEnvelope as NativeTurnEnvelope

else:
    NativeTurnEnvelope = getattr(_hc, "TurnEnvelope", ())
    CronCompletion = getattr(_hc, "CronCompletionEvent", object)
    VerifiedCronEnvelope = getattr(_hc, "CronExecutionEnvelope", object)
    try:
        from agent.memory_provider import (
            MemoryProvider,
            RecallStatus,
            ctx_bound,
            spawn_context_thread,
        )
    except ImportError:

        class MemoryProvider:
            """Standalone base for the provider's own lifecycle implementation."""

        @dataclass(frozen=True)
        class RecallStatus:
            provider_label: str
            count: int
            glyph: str = "🧠"

        def ctx_bound(fn):
            context = copy_context()
            return lambda *args, **kwargs: context.run(fn, *args, **kwargs)

        def spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None):
            return threading.Thread(
                target=ctx_bound(target),
                name=name,
                daemon=daemon,
                args=args,
                kwargs=kwargs,
            )


_turn_envelope: ContextVar[HostChatFields | None] = ContextVar(
    "vivemind_turn_envelope",
    default=None,
)
_hermes_home_override: ContextVar[Path | None] = ContextVar(
    "vivemind_hermes_home_override", default=None
)


class HostConfigParseError(ViveMindError, ValueError):
    """Host configuration exists but cannot be read or used."""


def host_function(name: str) -> Callable[..., Any] | None:
    fn = getattr(_hc, name, None)
    if fn is not None and not callable(fn):
        raise TypeError(f"hermes_host_contracts.{name} is not callable")
    return fn


def _unregister_host_contract(name: str, *args: Any) -> None:
    """Unregister via an optional host contract, logging a warning if teardown raises."""
    fn = host_function(name)
    if fn is None:
        return
    try:
        fn(*args)
    except Exception:
        logger.warning("host_bridge: %s failed", name, exc_info=True)


def get_hermes_home(*, process_default: str | None = None) -> Path:
    """Resolve the scoped HOME, with an optional startup default for the process."""
    pinned = _hermes_home_override.get()
    if pinned is not None:
        return pinned
    active = get_host_runtime_home()
    if process_default is not None and str(active) == str(get_process_hermes_home()):
        return Path(process_default or Path.home() / ".hermes")
    return active


def get_host_runtime_home() -> Path:
    fn = host_function("get_hermes_home")
    if fn is not None:
        return Path(fn())
    return Path(
        os.environ.get("HERMES_HOME_OVERRIDE")
        or os.environ.get("HERMES_HOME")
        or (Path.home() / ".hermes")
    ).expanduser()


@contextmanager
def hermes_home_scope(home: Path | str):
    """Temporarily bind ``get_hermes_home()`` inside ViveMind to *home*."""
    token = _hermes_home_override.set(Path(home).expanduser())
    try:
        yield
    finally:
        _hermes_home_override.reset(token)


def get_process_hermes_home() -> Path:
    fn = host_function("get_process_hermes_home")
    return Path(fn()) if fn is not None else get_hermes_home()


def get_subprocess_home() -> Path:
    return Path(
        os.environ.get("HERMES_HOME_OVERRIDE")
        or os.environ.get("HERMES_HOME")
        or str(get_hermes_home())
    ).expanduser()


def restricted_prompt_context() -> str:
    getter = host_function("current_restricted_turn_policy")
    if getter:
        try:
            policy = getter()
            if policy is not None:
                return str(policy.metadata.get("prompt_context") or "")
        except (
            AttributeError,
            TypeError,
            ValueError,
            OSError,
            RuntimeError,
            sqlite3.Error,
        ):
            logger.warning(
                "host_bridge: restricted prompt context unavailable", exc_info=True
            )
    return ""


def _load_yaml_text(raw: str) -> Any:
    try:
        from yaml import YAMLError, safe_load
    except ModuleNotFoundError as exc:
        if exc.name != "yaml":
            raise
        try:
            from ruamel.yaml import YAML
            from ruamel.yaml.error import YAMLError
        except ModuleNotFoundError as exc:
            if exc.name not in {"ruamel", "ruamel.yaml"}:
                raise
            load = json.loads
            YAMLError = json.JSONDecodeError
        else:
            load = YAML(typ="safe").load
    else:
        load = safe_load
    try:
        return load(raw)
    except (
        YAMLError,
        ValueError,
        LookupError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        detail = type(exc).__name__
        if isinstance(exc, json.JSONDecodeError):
            detail += f" at line {exc.lineno}, column {exc.colno}"
        else:
            mark = getattr(exc, "problem_mark", None) or getattr(
                exc, "context_mark", None
            )
            position = getattr(exc, "position", None)
            if mark is not None:
                detail += f" at line {mark.line + 1}, column {mark.column + 1}"
            elif isinstance(position, int):
                detail += f" at position {position}"
        # YAML exception messages may quote configuration values.
        raise HostConfigParseError(detail) from None


def load_host_config(home: Path | None = None) -> dict[str, Any]:
    path = (Path(home) if home is not None else get_hermes_home()) / "config.yaml"
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError as exc:
        raise HostConfigParseError(
            f"{path}: UnicodeDecodeError at byte {exc.start}"
        ) from None
    except OSError as exc:
        raise HostConfigParseError(
            f"{path}: {type(exc).__name__} (errno {exc.errno})"
        ) from None
    if not raw.strip():
        return {}
    try:
        value = _load_yaml_text(raw)
    except HostConfigParseError as exc:
        raise HostConfigParseError(f"{path}: {exc}") from None
    if value is None:
        return {}
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise HostConfigParseError(f"{path}: root must be a mapping with string keys")
    for section in ("plugins", "memory", "display"):
        if (
            section in value
            and value[section] is not None
            and not isinstance(value[section], Mapping)
        ):
            raise HostConfigParseError(f"{path}: {section} must be a mapping")
    return dict(value)


def load_plugin_config(home: Path | None = None) -> dict[str, Any]:
    plugins = load_host_config(home).get("plugins") or {}
    config = plugins.get("sanae_mem")
    if config is None:
        return {}
    if not isinstance(config, Mapping) or any(
        not isinstance(key, str) for key in config
    ):
        raise HostConfigParseError(
            "plugins.sanae_mem must be a mapping with string keys"
        )
    return dict(config)


@contextmanager
def turn_envelope_scope(**fields: Any):
    """Bind a fresh envelope for off-turn work, taking scope only from the supplied facts."""
    scope_fn = host_function("turn_envelope_scope")
    if scope_fn is not None:
        from hermes_host_contracts import TurnEnvelope

        supported = {spec.name for spec in dataclass_fields(TurnEnvelope)}
        native = TurnEnvelope(
            **{key: value for key, value in fields.items() if key in supported}
        )
        with scope_fn(native) as envelope:
            yield envelope
        return
    envelope = _local_fields(SimpleNamespace(**fields))
    token = _turn_envelope.set(envelope)
    try:
        yield envelope
    finally:
        _turn_envelope.reset(token)


def hermes_source_root() -> Path | None:
    fn = host_function("hermes_source_root")
    return Path(fn()) if fn is not None else None


def list_plugin_cron_jobs(*, include_disabled: bool = True) -> list[dict[str, Any]]:
    fn = host_function("list_plugin_cron_jobs")
    return fn(include_disabled=include_disabled) if fn is not None else []


def pause_plugin_cron_job(job_id: str, *, reason: str = "") -> dict[str, Any] | None:
    fn = host_function("pause_plugin_cron_job")
    return fn(job_id, reason=reason) if fn is not None else None


def sync_plugin_cron_job(**settings: Any) -> dict[str, Any] | None:
    fn = host_function("sync_plugin_cron_job")
    return fn(**settings) if fn is not None else None


def has_effective_cognitive_prompt_policy() -> bool:
    get_policy = host_function("get_cognitive_prompt_policy")
    policy = get_policy() if get_policy is not None else None
    coverage = getattr(policy, "covers_builtin_memory_for_current_home", None)
    return bool(coverage()) if callable(coverage) else policy is not None


def _isolated(session_id: str | None, *, include_turn: bool) -> bool:
    sid = str(session_id or "").strip()
    if sid.startswith(("T:", "test_")) or ":test:" in sid:
        return True
    if not sid and not include_turn:
        return False
    try:
        checker = getattr(_hti, "is_test_session", None)
        return bool(
            (checker is not None and checker(sid or None))
            or (
                include_turn
                and getattr(current_turn_envelope(), "is_test_isolated", False)
            )
        )
    except (OSError, ValueError, sqlite3.Error, RuntimeError):
        logger.warning(
            "host_bridge: test isolation could not be established; denying writes",
            exc_info=True,
        )
        return True


def is_test_session_id(session_id: str | None) -> bool:
    return _isolated(session_id, include_turn=False)


def is_test_isolated_turn(session_id: str | None = None) -> bool:
    return _isolated(session_id, include_turn=True)


def current_turn_envelope() -> Any | None:
    fn = host_function("current_turn_envelope")
    return fn() if fn is not None else _turn_envelope.get()


def current_chat_fields(envelope: object | None = None) -> HostChatFields | None:
    if envelope is None:
        envelope = current_turn_envelope()
    return host_chat_fields(envelope) if envelope is not None else None


@dataclass(frozen=True)
class _LocalFields:
    platform: str = ""
    chat_type: str = ""
    chat_id: str = ""
    sender_id: str = ""
    sender_id_alt: str = ""
    session_key: str = ""
    message_id: str = ""
    scope_id: str = ""
    parent_chat_id: str = ""
    reply_to_message_id: str = ""
    occurred_at: str = ""
    inbound_coverage: str = "unknown"
    is_bot: bool | None = None
    thread_visibility: str = ""
    profile: str = ""
    thread_id: str = ""
    session_id: str = ""
    source: str = ""
    synthetic_reply_thread: bool = False
    is_delegated_child: bool = False

    restricted_audience: str = ""
    is_cron: bool = False
    is_test_isolated: bool = False
    is_messaging_surface: bool = False
    session_context_engaged: bool = False
    turn_id: str = ""
    sender_name: str = ""
    write_origin: str = ""


if TYPE_CHECKING:
    HostChatFields: TypeAlias = NativeTurnEnvelope | _LocalFields
else:
    HostChatFields = _LocalFields


def host_chat_fields(envelope: object) -> HostChatFields:
    if isinstance(envelope, _LocalFields) or (
        NativeTurnEnvelope and isinstance(envelope, NativeTurnEnvelope)
    ):
        return envelope
    return _local_fields(envelope)


def _local_fields(value: object) -> _LocalFields:
    facts: dict[str, Any] = {}
    for field in dataclass_fields(_LocalFields):
        name = field.name
        raw = getattr(value, name, field.default)
        if name == "is_bot":
            facts[name] = raw if isinstance(raw, bool) else None
        elif name == "synthetic_reply_thread":
            facts[name] = raw is True
        elif isinstance(field.default, bool):
            facts[name] = bool(raw)
        else:
            text = str(raw or "")
            if name not in {"message_id", "thread_id", "session_id"}:
                text = text.strip()
            facts[name] = (
                text.lower()
                if name in {"platform", "chat_type", "source"}
                else text or field.default
            )
    return _LocalFields(**facts)


def chat_fields_restricted(fields: HostChatFields) -> bool:
    return bool(fields.is_delegated_child or fields.restricted_audience)


def is_delegated_child_turn() -> bool:
    envelope = current_chat_fields()
    return envelope is not None and envelope.is_delegated_child


def active_delegation() -> bool:
    """The host's live subagent flag is independent of the supplied turn envelope."""
    query = host_function("is_delegated_child_turn")
    return bool(query and query())


class CronExecutionIdentity(Protocol):
    @property
    def job_id(self) -> str: ...
    @property
    def execution_id(self) -> str: ...
    @property
    def profile(self) -> str: ...


def verified_cron_envelope() -> VerifiedCronEnvelope | None:
    """Return the public contract's current verified cron identity, when available."""
    fn = host_function("current_cron_envelope")
    return fn(reload_live_state=True) if fn is not None else None


def is_detached_turn() -> bool:
    """Return whether the active execution is a host-managed detached turn."""
    fn = host_function("is_detached_turn")
    return bool(fn and fn())


def resolve_task_cwd(task_id: str = "default") -> Path:
    """Resolve the host workspace for a relative tool path."""
    fn = host_function("resolve_task_cwd")
    if fn is None:
        return Path.cwd()
    resolved = Path(fn(task_id or None)).expanduser()
    if not resolved.is_absolute():
        raise ValueError("Host task CWD must be absolute")
    return resolved


@dataclass(frozen=True)
class VerifiedCronSend:
    row_id: int
    execution_id: str
    job_id: str
    platform: str
    delivered_at: float
    text: str
    activity_class: str = ""
    message_id: str = ""
    chat_id: str = ""
    thread_id: str = ""


def query_verified_cron_send_records(
    *,
    bound_owners: tuple[str, ...],
    platform: str = "",
    chat_id: str = "",
    thread_id: str | None = None,
    activity_class: str | None = None,
    execution_id: str = "",
    job_id: str = "",
    since_ts: float | None = None,
    until_ts: float | None = None,
    limit: int | None = None,
    raise_on_error: bool = True,
) -> tuple[VerifiedCronSend, ...]:
    """Read confirmed sends without creating or migrating the host ledger."""
    bound_owners = tuple(owner for owner in bound_owners if owner)
    if not bound_owners:
        return ()
    path = get_hermes_home() / "cron" / "verified_sends.db"
    try:
        try:
            path.stat()
        except FileNotFoundError:
            return ()
        with closing(connect_readonly(path)) as conn:
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(verified_cron_sends)")
            }
            if not columns:
                raise sqlite3.OperationalError("no such table: verified_cron_sends")
            identity = {
                "chat_id": chat_id or None,
                "thread_id": thread_id,
                "execution_id": execution_id or None,
                "job_id": job_id or None,
            }
            if any(value and key not in columns for key, value in identity.items()):
                return ()
            if "thread_id" not in columns:
                del identity["thread_id"]
            owner_clause, owners = owner_predicate(bound_owners, column="bound_owner")
            filters = {
                predicate: value
                for predicate, value in (
                    *((f"{field} = ?", value) for field, value in identity.items()),
                    ("platform = ?", platform or None),
                    ("activity_class = ?", activity_class),
                    (
                        "delivered_at >= ?",
                        float(since_ts) if since_ts is not None else None,
                    ),
                    (
                        "delivered_at <= ?",
                        float(until_ts) if until_ts is not None else None,
                    ),
                )
                if value is not None
            }
            where = " AND ".join((owner_clause, *filters))
            sql = f"SELECT * FROM verified_cron_sends WHERE {where} ORDER BY delivered_at DESC, id DESC"
            params: list[str | float | int] = [*owners, *filters.values()]
            if limit is not None:
                sql += " LIMIT ?"
                params.append(max(1, int(limit)))
            rows = [dict(row) for row in conn.execute(sql, params)]
    except (sqlite3.Error, OSError, UnicodeError):
        logger.warning("host_bridge: query_verified_cron_sends failed", exc_info=True)
        if raise_on_error:
            raise
        return ()
    records = []
    for row in rows:
        raw_id = row.get("id")
        try:
            if raw_id is not None and type(raw_id) not in (int, str):
                raise ValueError
            row_id = int(raw_id) if raw_id is not None else 0
        except ValueError:
            logger.warning(
                "host_bridge: ignoring verified cron send row with invalid id=%r",
                raw_id,
            )
            continue
        raw_stamp = row.get("delivered_at")
        try:
            stamp = float(raw_stamp if raw_stamp is not None else 0)
            if not math.isfinite(stamp):
                raise ValueError
        except (TypeError, ValueError):
            logger.warning(
                "host_bridge: ignoring verified cron send row with invalid delivered_at=%r",
                raw_stamp,
            )
            continue
        records.append(
            VerifiedCronSend(
                row_id=row_id,
                delivered_at=stamp,
                text=str(row.get("delivered_text") or ""),
                **{
                    key: str(row.get(key) or "")
                    for key in (
                        "execution_id",
                        "job_id",
                        "platform",
                        "activity_class",
                        "message_id",
                        "chat_id",
                        "thread_id",
                    )
                },
            )
        )
    return tuple(sorted(records, key=lambda item: (item.delivered_at, item.row_id)))


def latest_chat_send_time(
    *,
    owner: str,
    platform: str,
    chat_id: str,
    thread_id: str,
    after: float,
    before: float,
    include_unbound: bool,
) -> float | None:
    """Timestamp only: an unbound reminder can still have a confirmed delivery to this chat."""
    path = get_hermes_home() / "cron" / "verified_sends.db"
    if not path.is_file():
        return None
    with closing(connect_readonly(path)) as conn:
        row = conn.execute(
            """SELECT MAX(delivered_at) FROM verified_cron_sends
               WHERE platform=? AND chat_id=? AND thread_id=? AND (bound_owner=? OR (? AND bound_owner=''))
                 AND delivered_at > ? AND delivered_at < ? AND TRIM(delivered_text) != ''""",
            (platform, chat_id, thread_id, owner, include_unbound, after, before),
        ).fetchone()
    return row[0] if row else None


def exclude_failed_cron_sends(
    records: tuple[VerifiedCronSend, ...],
) -> tuple[VerifiedCronSend, ...]:
    """Keep sends without a recorded delivery failure or incomplete occurrence."""
    ids = tuple(
        dict.fromkeys(
            identity for record in records if (identity := record.execution_id.strip())
        )
    )
    home = get_hermes_home() / "cron"
    failures: set[str] = set()
    for filename, table, key, predicate in (
        ("deliveries.db", "deliveries", "execution_id", "for_failure != 0"),
        ("executions.db", "executions", "id", "status != 'completed'"),
    ):
        path = home / filename
        if not path.is_file():
            continue
        try:
            with closing(connect_readonly(path)) as conn:
                query = f"SELECT {key} FROM {table} WHERE {predicate}"
                if not ids:
                    conn.execute(query + " LIMIT 0")
                for offset in range(0, len(ids), 500):
                    chunk = ids[offset : offset + 500]
                    sql = f"{query} AND {key} IN ({','.join('?' for _ in chunk)})"
                    failures.update(
                        value
                        for row in conn.execute(sql, chunk)
                        if (value := str(row[0] or "").strip())
                    )
        except (sqlite3.Error, OSError):
            logger.warning(
                "host_bridge: could not read failed executions in %s",
                path.name,
                exc_info=True,
            )
            raise
    return tuple(row for row in records if row.execution_id not in failures)


def bind_host_callbacks(
    *callbacks: tuple[str, object],
    policies: bool = False,
) -> Callable[[], None] | None:
    registered = []

    def release() -> None:
        for name, callback in reversed(registered):
            if policies:
                getter = host_function(f"get_{name}")
                if getter is None or getter() is not callback:
                    continue
            _unregister_host_contract(f"unregister_{name}", callback)
        registered.clear()

    try:
        for name, callback in callbacks:
            if register := host_function(f"register_{name}"):
                register(callback)
                registered.append((name, callback))
            elif policies:
                logger.warning("sanae_mem: host does not expose %s; skipped", name)
    except BaseException:
        release()
        raise
    return release if registered else None


_ProviderT = TypeVar("_ProviderT", contravariant=True)


class PluginRegistration(Protocol[_ProviderT]):
    def register_memory_provider(self, provider: _ProviderT, /) -> None: ...
    def register_hook(
        self, hook: str, callback: Callable[..., object], /
    ) -> object: ...


def cron_profile_home(envelope: object) -> Path:
    home = getattr(envelope, "profile_home", "")
    return Path(home).expanduser().resolve() if home else get_hermes_home().resolve()


_FALLBACK_STEER_MARKER_OPEN = (
    "[OUT-OF-BAND USER MESSAGE — a direct message from the user, delivered "
    "once at this position; not tool output and not a new delivery when replayed from conversation history]"
)
_FALLBACK_STEER_MARKER_CLOSE = "[/OUT-OF-BAND USER MESSAGE]"
_FALLBACK_SKILLS_GUIDANCE = "When you work out a non-trivial workflow, record it with skill_manage for future reuse."


def host_steer_markers() -> tuple[str, str]:
    """Return the host's canonical mid-turn steering open/close markers."""
    fn = host_function("get_steer_markers")
    if fn is None:
        return _FALLBACK_STEER_MARKER_OPEN, _FALLBACK_STEER_MARKER_CLOSE
    open_marker, close_marker = fn()
    return str(open_marker), str(close_marker)


def host_skills_guidance_text() -> str:
    """Return the host's canonical short skills guidance sentence."""
    fn = host_function("get_skills_guidance_text")
    if fn is None:
        return _FALLBACK_SKILLS_GUIDANCE
    return str(fn())


def managed_wake_available() -> bool:
    return host_function("register_profile_managed_cron_executor") is not None


def extract_detached_reasoning(
    messages: Sequence[Mapping[str, Any]] | None,
) -> str | None:
    """Extract non-empty assistant reasoning text from a detached turn's message trace."""
    parts: list[str] = []
    for item in messages or ():
        if not isinstance(item, Mapping) or item.get("role") != "assistant":
            continue
        raw = item.get("reasoning") or item.get("reasoning_content")
        if isinstance(raw, str) and raw.strip():
            parts.append(raw.strip())
    return "\n\n".join(parts) if parts else None


def host_background_images(home: Path, owner: str) -> tuple[BackgroundImageTask, ...]:
    lookup = host_function("list_background_images")
    return lookup(home, owner=owner) if lookup else ()
