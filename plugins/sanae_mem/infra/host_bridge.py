"""Clean bridge between ViveMind (``sanae_mem``) and ``hermes_host_contracts``.

Uses only public host extension contracts when available and degrades cleanly on
unmodified upstream Hermes checkouts without importing custom/private underscore
internals.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, fields as dataclass_fields
from functools import partial
import json
import logging
import os
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Protocol, TypeVar, runtime_checkable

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
    from hermes_host_contracts import (
        BackgroundImageGrant, BackgroundImageTask, BoundDeliveryResult, ConversationSnapshot,
        CronPreAgentSuppression, DeliveryReceipt, DetachedTurnResult,
        ImagePolicy, ManagedCronResult, ManagedCronTurn, Prelude, ProfileClockTick,
    )
    from agent.memory_provider import MemoryProvider, RecallStatus, ctx_bound, spawn_context_thread
    from hermes_host_contracts import (
        InboundHoldDecision,
        InboundHoldPolicy,
        InboundHoldRequest as InboundHoldRequest,
    )
else:
    try:
        from agent.memory_provider import MemoryProvider, RecallStatus, ctx_bound, spawn_context_thread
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
            return threading.Thread(target=ctx_bound(target), name=name, daemon=daemon,
                                    args=args, kwargs=kwargs)


class _StandaloneTurnEnvelope(SimpleNamespace):
    is_messaging_surface: bool = False
    turn_id: str = ""


_turn_envelope: ContextVar[_StandaloneTurnEnvelope | None] = ContextVar(
    "vivemind_turn_envelope", default=None,
)
_hermes_home_override: ContextVar[Path | None] = ContextVar("vivemind_hermes_home_override", default=None)


class HostConfigParseError(ViveMindError, ValueError):
    """Host configuration exists but cannot be read or used."""


def _host_contract_fn(name: str) -> Callable[..., Any] | None:
    """Return a public callable from ``hermes_host_contracts``, or ``None`` if absent."""
    if _hc is None:
        return None
    fn = getattr(_hc, name, None)
    if fn is None:
        return None
    if not callable(fn):
        raise TypeError(f"hermes_host_contracts.{name} is not callable ({type(fn).__name__})")
    return fn


def _test_isolation_fn(name: str) -> Callable[..., Any] | None:
    """Return a public callable from ``hermes_test_isolation``, or ``None`` if absent."""
    if _hti is None:
        return None
    fn = getattr(_hti, name, None)
    if fn is None:
        return None
    if not callable(fn):
        raise TypeError(f"hermes_test_isolation.{name} is not callable ({type(fn).__name__})")
    return fn


def _register_host_contract(name: str, *args: Any) -> bool:
    """Register via an optional host contract, failing fast if the contract exists and raises."""
    fn = _host_contract_fn(name)
    if fn is None:
        return False
    fn(*args)
    return True


def _unregister_host_contract(name: str, *args: Any) -> None:
    """Unregister via an optional host contract, logging a warning if teardown raises."""
    fn = _host_contract_fn(name)
    if fn is None:
        return
    try:
        fn(*args)
    except Exception:
        logger.warning("host_bridge: %s failed", name, exc_info=True)


def get_hermes_home() -> Path:
    pinned = _hermes_home_override.get()
    if pinned is not None:
        return pinned
    return get_host_runtime_home()


def get_host_runtime_home() -> Path:
    fn = _host_contract_fn("get_hermes_home")
    if fn is not None:
        return Path(fn())
    return Path(os.environ.get("HERMES_HOME_OVERRIDE") or os.environ.get("HERMES_HOME")
                or (Path.home() / ".hermes")).expanduser()


@contextmanager
def hermes_home_scope(home: Path | str | None):
    """Temporarily bind ``get_hermes_home()`` inside ViveMind to *home*."""
    if home is None:
        yield
        return
    token = _hermes_home_override.set(Path(home).expanduser())
    try:
        yield
    finally:
        _hermes_home_override.reset(token)


def get_process_hermes_home() -> Path:
    fn = _host_contract_fn("get_process_hermes_home")
    return Path(fn()) if fn is not None else get_hermes_home()


def get_subprocess_home() -> Path:
    return Path(os.environ.get("HERMES_HOME_OVERRIDE") or os.environ.get("HERMES_HOME")
                or str(get_hermes_home())).expanduser()


def load_profile_soul_prompt(home: Path) -> str | None:
    fn = _host_contract_fn("load_profile_soul_prompt")
    if fn is None:
        return None
    soul = fn(home)
    return soul if isinstance(soul, str) and soul.strip() else None


def load_profile_personality_prompt(home: Path) -> str | None:
    fn = _host_contract_fn("load_profile_personality_prompt")
    if fn is None:
        return None
    prompt = fn(home)
    return prompt if isinstance(prompt, str) and prompt.strip() else None


def current_restricted_audience() -> str:
    fn = _host_contract_fn("current_restricted_turn_policy")
    if fn is None:
        return ""
    policy = fn()
    if policy is None:
        return ""
    audience = policy.audience
    return audience if isinstance(audience, str) else ""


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
    except (YAMLError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError, RecursionError) as exc:
        detail = type(exc).__name__
        if isinstance(exc, json.JSONDecodeError):
            detail += f" at line {exc.lineno}, column {exc.colno}"
        else:
            mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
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
        raise HostConfigParseError(f"{path}: UnicodeDecodeError at byte {exc.start}") from None
    except OSError as exc:
        raise HostConfigParseError(f"{path}: {type(exc).__name__} (errno {exc.errno})") from None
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
        if section in value and value[section] is not None and not isinstance(value[section], Mapping):
            raise HostConfigParseError(f"{path}: {section} must be a mapping")
    return dict(value)


def load_plugin_config(home: Path | None = None) -> dict[str, Any]:
    plugins = load_host_config(home).get("plugins") or {}
    config = plugins.get("sanae_mem")
    if config is None:
        return {}
    if not isinstance(config, Mapping) or any(not isinstance(key, str) for key in config):
        raise HostConfigParseError("plugins.sanae_mem must be a mapping with string keys")
    return dict(config)


def resolve_plugin_context(ctx: Any, plugin_id: str = "sanae_mem") -> Any:
    fn = _host_contract_fn("resolve_plugin_context")
    if hasattr(ctx, "llm") or fn is None:
        return ctx
    resolved = fn(ctx, plugin_id=plugin_id)
    return resolved if resolved is not None else ctx


@contextmanager
def turn_envelope_scope(inherit_context: bool = True, **fields: Any):
    """Bind a turn envelope for a callback, built from *fields*.

    ``inherit_context=False`` (host contracts present) builds a COMPLETE new envelope instead of
    letting the host fill omitted fields from ambient session ContextVars / the active agent.
    Off-turn work (a delivery receipt applied by a queue worker) uses this so a cleared or
    unrelated inbound context — its profile, scope or scene — is never inherited. A host that
    predates an envelope field keeps its own default for it. The flag never reaches the host: it
    selects which envelope is handed over.
    """
    scope_fn = _host_contract_fn("turn_envelope_scope")
    if scope_fn is not None:
        if not inherit_context:
            from hermes_host_contracts import TurnEnvelope

            supported = {spec.name for spec in dataclass_fields(TurnEnvelope)}
            with scope_fn(
                    TurnEnvelope(**{key: value for key, value in fields.items() if key in supported})
            ) as scoped:
                yield scoped
            return
        with scope_fn(**fields) as envelope:
            yield envelope
        return
    envelope = _StandaloneTurnEnvelope(**fields)
    token = _turn_envelope.set(envelope)
    try:
        yield envelope
    finally:
        _turn_envelope.reset(token)


def has_native_turn_context() -> bool:
    import importlib
    try:
        mod = importlib.import_module("agent.memory_manager")
    except ImportError:
        return False
    manager_cls = getattr(mod, "MemoryManager", None)
    return manager_cls is not None and callable(getattr(manager_cls, "current_turn_context", None))


def hermes_source_root() -> Path | None:
    fn = _host_contract_fn("hermes_source_root")
    return Path(fn()) if fn is not None else None


def list_plugin_cron_jobs(*, include_disabled: bool = True) -> list[dict[str, Any]]:
    fn = _host_contract_fn("list_plugin_cron_jobs")
    return fn(include_disabled=include_disabled) if fn is not None else []


def pause_plugin_cron_job(job_id: str, *, reason: str = "") -> dict[str, Any] | None:
    fn = _host_contract_fn("pause_plugin_cron_job")
    return fn(job_id, reason=reason) if fn is not None else None


def sync_plugin_cron_job(*, name: str, enabled: bool,
                         match_fn: Callable[[Mapping[str, Any]], bool], refresh: bool = False,
                         paused_reason: str = "Disabled by plugin configuration",
                         migrate_prompts: tuple[str, ...] = (),
                         **settings: Any) -> dict[str, Any] | None:
    fn = _host_contract_fn("sync_plugin_cron_job")
    if fn is None:
        return None
    if migrate_prompts:
        return fn(name=name, enabled=enabled, match_fn=match_fn,
                  refresh=refresh, paused_reason=paused_reason,
                  migrate_prompts=migrate_prompts, **settings)
    return fn(name=name, enabled=enabled, match_fn=match_fn,
              refresh=refresh, paused_reason=paused_reason, **settings)


def register_cron_completion_handler(handler: Callable[[Any], None]) -> bool:
    return _register_host_contract("register_cron_completion_handler", handler)


def unregister_cron_completion_handler(handler: Callable[[Any], None]) -> None:
    _unregister_host_contract("unregister_cron_completion_handler", handler)


def get_cognitive_prompt_policy() -> Any | None:
    fn = _host_contract_fn("get_cognitive_prompt_policy")
    return fn() if fn is not None else None


@runtime_checkable
class PromptPolicyHomeCoverage(Protocol):
    def covers_builtin_memory_for_current_home(self) -> bool: ...


def has_effective_cognitive_prompt_policy() -> bool:
    """Keep the legacy host contract unless the policy reports its own HOME coverage."""
    policy = get_cognitive_prompt_policy()
    if isinstance(policy, PromptPolicyHomeCoverage):
        return policy.covers_builtin_memory_for_current_home()
    return policy is not None


def has_host_contracts() -> bool:
    return _hc is not None


def is_test_session_id(session_id: str | None) -> bool:
    """True when *session_id* itself names or is armed as a test-isolated session."""
    sid = str(session_id or "").strip()
    if not sid:
        return False
    if sid.startswith("T:") or sid.startswith("test_") or ":test:" in sid:
        return True
    is_test_session = _test_isolation_fn("is_test_session")
    if is_test_session is not None:
        try:
            return bool(is_test_session(sid))
        except (OSError, ValueError, sqlite3.Error):
            logger.warning(
                "host_bridge: hermes_test_isolation.is_test_session failed for session_id=%r; failing closed",
                sid,
                exc_info=True,
            )
            return True
    return False


def is_test_isolated_turn(session_id: str | None = None) -> bool:
    sid = str(session_id or "").strip()
    if sid.startswith(("T:", "test_")) or ":test:" in sid:
        return True
    checker = _test_isolation_fn("is_test_session")
    try:
        return bool((checker is not None and checker(sid or None))
                    or ((envelope := current_chat_fields()) is not None and envelope.is_test_isolated))
    except (OSError, ValueError, sqlite3.Error, RuntimeError):
        logger.warning("host_bridge: test isolation could not be established; denying writes", exc_info=True)
        return True


def current_turn_envelope() -> Any | None:
    fn = _host_contract_fn("current_turn_envelope")
    return fn() if fn is not None else _turn_envelope.get()


def current_chat_fields() -> HostChatFields | None:
    envelope = current_turn_envelope()
    return host_chat_fields(envelope) if envelope is not None else None


def current_turn_is_messaging_surface() -> bool:
    envelope = current_turn_envelope()
    return envelope is not None and envelope.is_messaging_surface


@dataclass(frozen=True)
class HostChatFields:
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
    inbound_coverage: str = ""
    is_bot: bool | None = None
    thread_visibility: str = ""
    profile: str = ""
    thread_id: str = ""
    session_id: str = ""
    source: str = ""
    synthetic_reply_thread: bool = False
    restricted: bool = False
    is_delegated_child: bool = False

    restricted_audience: str = ""
    is_cron: bool = False
    is_test_isolated: bool = False
    is_messaging_surface: bool = False
    session_context_engaged: bool = False
    turn_id: str = ""
    sender_name: str = ""
    write_origin: str = ""
    scene_chat_type: str = ""

def host_chat_fields(envelope: object) -> HostChatFields:
    if isinstance(envelope, HostChatFields):
        return envelope
    def text(field: str, *, strip: bool = True) -> str:
        value = str(getattr(envelope, field, "") or "")
        return value.strip() if strip else value

    bot = getattr(envelope, "is_bot", None)
    delegated = bool(getattr(envelope, "is_delegated_child", False))
    return HostChatFields(
        platform=text("platform").lower(),
        chat_type=text("chat_type").lower(),
        chat_id=text("chat_id"),
        sender_id=text("sender_id"),
        sender_id_alt=text("sender_id_alt"),
        session_key=text("session_key"),
        message_id=text("message_id", strip=False),
        scope_id=text("scope_id"),
        parent_chat_id=text("parent_chat_id"),
        reply_to_message_id=text("reply_to_message_id"),
        occurred_at=text("occurred_at"),
        inbound_coverage=text("inbound_coverage") or "unknown",
        is_bot=bot if isinstance(bot, bool) else None,
        thread_visibility=text("thread_visibility"),
        profile=text("profile"),
        thread_id=text("thread_id", strip=False),
        session_id=text("session_id", strip=False),
        source=text("source").lower(),
        synthetic_reply_thread=getattr(envelope, "synthetic_reply_thread", False) is True,
        restricted=bool(delegated or getattr(envelope, "restricted_audience", "")),
        is_delegated_child=delegated,
        restricted_audience=text("restricted_audience"),
        is_cron=bool(getattr(envelope, "is_cron", False)),
        is_test_isolated=bool(getattr(envelope, "is_test_isolated", False)),
        is_messaging_surface=bool(getattr(envelope, "is_messaging_surface", False)),
        session_context_engaged=bool(getattr(envelope, "session_context_engaged", False)),
        turn_id=text("turn_id"),
        sender_name=text("sender_name"),
        write_origin=text("write_origin"),
    )


def host_session_source_fields(source: object, profile: str | None = None) -> HostChatFields:
    def text(field: str) -> str:
        return str(getattr(source, field, "") or "").strip()

    platform = getattr(source, "platform", "")
    scene = text("scene_chat_type").lower()
    bot = getattr(source, "is_bot", None)
    return HostChatFields(
        platform=str(getattr(platform, "value", platform) or "").strip().lower(),
        chat_type=text("chat_type").lower(), scene_chat_type=scene,
        chat_id=text("chat_id"), thread_id=text("thread_id"),
        sender_id=text("user_id"), sender_id_alt=text("user_id_alt"),
        message_id=text("message_id"), scope_id=text("scope_id"),
        parent_chat_id=text("parent_chat_id"), reply_to_message_id=text("reply_to_message_id"),
        occurred_at=text("occurred_at"), inbound_coverage=text("inbound_coverage") or "unknown",
        is_bot=bot if isinstance(bot, bool) else None,
        thread_visibility=text("thread_visibility") or "unknown",
        profile=profile or text("profile"),
        synthetic_reply_thread=getattr(source, "synthetic_reply_thread", False) is True,
    )


@dataclass(frozen=True)
class HostInboundMessage:
    source: HostChatFields | None
    text: str
    authored_text: str
    message_type: str
    has_media: bool
    internal: bool
    command: bool
    reply_id: str
    reply_text: str


def host_inbound_message(event: object) -> HostInboundMessage:
    source = getattr(event, "source", None)
    fields = host_session_source_fields(source) if source is not None else None
    message_type = getattr(event, "message_type", None)
    text = getattr(event, "text", "")
    authored_text = getattr(event, "authored_text", None)
    command = getattr(event, "get_command", None)
    text = text if isinstance(text, str) else ""
    return HostInboundMessage(
        source=fields, text=text,
        authored_text=authored_text if isinstance(authored_text, str) else text,
        message_type=str(getattr(message_type, "value", message_type) or "text").strip().lower(),
        has_media=bool(getattr(event, "media_urls", None) or getattr(event, "media_types", None)),
        internal=bool(getattr(event, "internal", False)),
        command=bool(callable(command) and command()),
        reply_id=str(getattr(event, "reply_to_message_id", None)
                     or (fields.reply_to_message_id if fields else "")).strip(),
        reply_text=str(getattr(event, "reply_to_text", "") or "").strip(),
    )


def is_delegated_child_turn() -> bool:
    envelope = current_chat_fields()
    return envelope is not None and envelope.is_delegated_child


def current_cron_binding() -> tuple[str, str, str] | None:
    """Return verified ``(session_id, job_id, execution_id)`` for the live cron run, or ``None``."""
    env = verified_cron_envelope()
    if env is None:
        return None
    if env.job_id and env.execution_id and not env.cancelled:
        return (env.session_id, env.job_id, env.execution_id)
    return None


class CronExecutionIdentity(Protocol):
    @property
    def job_id(self) -> str: ...
    @property
    def execution_id(self) -> str: ...
    @property
    def profile(self) -> str: ...


class VerifiedCronEnvelope(CronExecutionIdentity, Protocol):
    @property
    def session_id(self) -> str: ...
    @property
    def profile_home(self) -> str: ...
    @property
    def activity_class(self) -> str: ...
    @property
    def bound_owner(self) -> str: ...
    @property
    def is_runnable(self) -> bool: ...
    @property
    def cancelled(self) -> bool: ...
    @property
    def verified(self) -> bool: ...


def verified_cron_envelope() -> VerifiedCronEnvelope | None:
    """Return the public contract's current verified cron identity, when available."""
    fn = _host_contract_fn("current_cron_envelope")
    return fn(reload_live_state=True) if fn is not None else None


def resolve_task_cwd(task_id: str = "default") -> list[Path]:
    """Resolve candidate workspace CWDs for relative file-tool path checks."""
    fn = _host_contract_fn("resolve_task_cwd")
    if fn is None:
        return [Path.cwd()]
    resolved = Path(fn(task_id or None)).expanduser()
    if not resolved.is_absolute():
        raise ValueError("Host task CWD must be absolute")
    return [resolved]


def _is_finite_float(value: float) -> bool:
    return type(value) is float and value == value and value not in (float("inf"), float("-inf"))


@dataclass(frozen=True)
class VerifiedCronSend:
    row_id: int
    execution_id: str
    job_id: str
    platform: str
    target: str
    chat_id: str
    thread_id: str
    delivered_at: float
    text: str
    bound_owner: str = ""
    activity_class: str = ""
    message_id: str = ""

    def __post_init__(self) -> None:
        if type(self.row_id) is not int:
            raise TypeError(
                f"VerifiedCronSend.row_id must be exact int, got {type(self.row_id).__name__}"
            )
        for field_name, field_value in (
            ("execution_id", self.execution_id),
            ("job_id", self.job_id),
            ("platform", self.platform),
            ("target", self.target),
            ("chat_id", self.chat_id),
            ("thread_id", self.thread_id),
            ("text", self.text),
            ("bound_owner", self.bound_owner),
            ("activity_class", self.activity_class),
            ("message_id", self.message_id),
        ):
            if type(field_value) is not str:
                raise TypeError(
                    f"VerifiedCronSend.{field_name} must be exact str, got {type(field_value).__name__}"
                )
        if type(self.delivered_at) is not float:
            raise TypeError(
                f"VerifiedCronSend.delivered_at must be exact float, got {type(self.delivered_at).__name__}"
            )
        if not _is_finite_float(self.delivered_at):
            raise ValueError("VerifiedCronSend.delivered_at must be finite")


def _verified_cron_send_from_row(row: Mapping[str, Any]) -> VerifiedCronSend | None:
    raw_id = row.get("id")
    if raw_id is None:
        row_id = 0
    elif isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)):
        logger.warning(
            "host_bridge: ignoring verified cron send row with invalid id=%r",
            raw_id,
        )
        return None
    else:
        try:
            row_id = int(raw_id)
        except ValueError:
            logger.warning(
                "host_bridge: ignoring verified cron send row with invalid id=%r",
                raw_id,
            )
            return None
    raw_stamp = row.get("delivered_at")
    try:
        stamp = float(raw_stamp if raw_stamp is not None else 0.0)
    except (TypeError, ValueError):
        logger.warning(
            "host_bridge: ignoring verified cron send row with invalid delivered_at=%r",
            raw_stamp,
        )
        return None
    if not _is_finite_float(stamp):
        logger.warning(
            "host_bridge: ignoring verified cron send row with invalid delivered_at=%r",
            raw_stamp,
        )
        return None
    return VerifiedCronSend(
        row_id=row_id,
        execution_id=str(row.get("execution_id") or ""),
        job_id=str(row.get("job_id") or ""),
        platform=str(row.get("platform") or ""),
        target=str(row.get("target") or ""),
        chat_id=str(row.get("chat_id") or ""),
        thread_id=str(row.get("thread_id") or ""),
        delivered_at=stamp,
        text=str(row.get("delivered_text") or ""),
        bound_owner=str(row.get("bound_owner") or ""),
        activity_class=str(row.get("activity_class") or ""),
        message_id=str(row.get("message_id") or ""),
    )


def _connect_readonly_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(
        db_path.resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=10.0,
    )
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA query_only=ON")
    except BaseException:
        conn.close()
        raise
    return conn


def _read_verified_cron_send_rows_ro(
    *,
    bound_owner: str,
    platform: str,
    chat_id: str,
    thread_id: str | None,
    activity_class: str | None,
    since_ts: float | None,
    until_ts: float | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    from contextlib import closing

    db_file = get_hermes_home().resolve() / "cron" / "verified_sends.db"
    try:
        db_file.stat()
    except FileNotFoundError:
        return []
    with closing(_connect_readonly_ro(db_file)) as conn:
        columns = {
            str(col["name"])
            for col in conn.execute("PRAGMA table_info(verified_cron_sends)")
        }
        if not columns:
            raise sqlite3.OperationalError("no such table: verified_cron_sends")
        clauses: list[str] = ["bound_owner = ?"]
        params: list[Any] = [bound_owner]
        if since_ts is not None:
            clauses.append("delivered_at >= ?")
            params.append(float(since_ts))
        if until_ts is not None:
            clauses.append("delivered_at <= ?")
            params.append(float(until_ts))
        if platform:
            clauses.append("platform = ?")
            params.append(platform)
        if activity_class is not None:
            clauses.append("activity_class = ?")
            params.append(activity_class)
        if thread_id is not None:
            if "thread_id" in columns:
                clauses.append("thread_id = ?")
                params.append(thread_id)
            elif thread_id != "":
                return []
        if chat_id:
            if "chat_id" not in columns:
                return []
            clauses.append("chat_id = ?")
            params.append(chat_id)
        where = f" WHERE {' AND '.join(clauses)}"
        sql = f"SELECT * FROM verified_cron_sends{where} ORDER BY delivered_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(1, int(limit)))
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def query_verified_cron_send_records(
    *,
    bound_owner: str,
    platform: str = "",
    chat_id: str = "",
    thread_id: str | None = None,
    activity_class: str | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
    limit: int | None = None,
    raise_on_error: bool = True,
) -> tuple[VerifiedCronSend, ...]:
    """Read transport-confirmed cron send records cleanly (read-only when DB exists)."""
    if not bound_owner:
        return ()
    try:
        rows = _read_verified_cron_send_rows_ro(
            bound_owner=bound_owner, platform=platform, chat_id=chat_id,
            thread_id=thread_id, activity_class=activity_class, since_ts=since_ts,
            until_ts=until_ts, limit=limit,
        )
    except (sqlite3.Error, OSError, UnicodeError):
        logger.warning("host_bridge: query_verified_cron_sends failed", exc_info=True)
        if raise_on_error:
            raise
        return ()
    out: list[VerifiedCronSend] = []
    for row in rows:
        record = _verified_cron_send_from_row(row)
        if record is not None:
            out.append(record)
    out.sort(key=lambda item: (item.delivered_at, item.row_id))
    return tuple(out)


def latest_chat_send_time(
    *, owner: str, platform: str, chat_id: str, thread_id: str, after: float, before: float,
    include_unbound: bool,
) -> float | None:
    """Timestamp only: an unbound reminder can still have a confirmed delivery to this chat."""
    from contextlib import closing

    path = get_hermes_home() / "cron" / "verified_sends.db"
    if not path.is_file():
        return None
    with closing(_connect_readonly_ro(path)) as conn:
        row = conn.execute(
            """SELECT MAX(delivered_at) FROM verified_cron_sends
               WHERE platform=? AND chat_id=? AND thread_id=? AND (bound_owner=? OR (? AND bound_owner=''))
                 AND delivered_at > ? AND delivered_at < ? AND TRIM(delivered_text) != ''""",
            (platform, chat_id, thread_id, owner, include_unbound, after, before),
        ).fetchone()
    return row[0] if row else None


def query_verified_cron_sends(
    *,
    bound_owner: str,
    platform: str = "",
    chat_id: str = "",
    thread_id: str | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
) -> list[tuple[float, str]]:
    """Read transport-confirmed cron sends from ``hermes_host_contracts``."""
    records = query_verified_cron_send_records(
        bound_owner=bound_owner,
        platform=platform,
        chat_id=chat_id,
        thread_id=thread_id,
        since_ts=since_ts,
        until_ts=until_ts,
        limit=200,
    )
    ordered = sorted(records, key=lambda record: (record.delivered_at, -record.row_id))
    return [
        (record.delivered_at, record.text.strip())
        for record in ordered
        if record.delivered_at > 0
        and (since_ts is None or record.delivered_at > since_ts)
        and record.text.strip()
    ]


def _host_cron_db_path(
    *, module_name: str, override_attr: str, default_name: str, home: Path,
) -> Path:
    import importlib

    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        mod = None
    override = getattr(mod, override_attr, None) if mod is not None else None
    if override is not None:
        return Path(override).expanduser().resolve()
    return home / "cron" / default_name


_CRON_FAILURE_CHUNK_SIZE = 500


def read_cron_failure_execution_ids(
    execution_ids: tuple[str, ...],
    *,
    raise_on_error: bool = False,
) -> frozenset[str]:
    """Return execution IDs marked as failure deliveries or non-completed runs (read-only, 0 DB creation)."""
    from contextlib import closing

    clean_ids = tuple(dict.fromkeys(str(eid).strip() for eid in execution_ids if str(eid).strip()))
    if not clean_ids and not raise_on_error:
        return frozenset()
    home = get_hermes_home().resolve()
    deliveries_db = _host_cron_db_path(
        module_name="cron.delivery_queue",
        override_attr="DELIVERY_DB",
        default_name="deliveries.db",
        home=home,
    )
    executions_db = _host_cron_db_path(
        module_name="cron.executions",
        override_attr="EXECUTIONS_FILE",
        default_name="executions.db",
        home=home,
    )
    failure_ids: set[str] = set()

    for db_path, probe_sql, query_prefix, query_suffix in (
        (
            deliveries_db,
            "SELECT execution_id, for_failure FROM deliveries LIMIT 0",
            "SELECT execution_id FROM deliveries WHERE execution_id IN (",
            ") AND for_failure != 0",
        ),
        (
            executions_db,
            "SELECT id, status FROM executions LIMIT 0",
            "SELECT id FROM executions WHERE id IN (",
            ") AND status != 'completed'",
        ),
    ):
        if not db_path.is_file():
            continue
        try:
            with closing(_connect_readonly_ro(db_path)) as conn:
                if not clean_ids:
                    conn.execute(probe_sql)
                    continue
                for offset in range(0, len(clean_ids), _CRON_FAILURE_CHUNK_SIZE):
                    chunk = clean_ids[offset : offset + _CRON_FAILURE_CHUNK_SIZE]
                    placeholders = ",".join("?" for _ in chunk)
                    for row in conn.execute(f"{query_prefix}{placeholders}{query_suffix}", chunk):
                        eid = str(row[0] or "").strip()
                        if eid:
                            failure_ids.add(eid)
        except (sqlite3.Error, OSError) as exc:
            logger.warning(
                "host_bridge: read_cron_failure_execution_ids failed on %s (%s: %s)",
                db_path.name,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            if raise_on_error:
                raise
    return frozenset(failure_ids)


def register_delivery_receipt_handler(handler: Callable[[Any], None]) -> bool:
    return _register_host_contract("register_delivery_receipt_handler", handler)


def unregister_delivery_receipt_handler(handler: Callable[[Any], None]) -> None:
    _unregister_host_contract("unregister_delivery_receipt_handler", handler)


def image_delivery_status(home: Path, task: BackgroundImageTask, delivery_id: str) -> BoundDeliveryResult | None:
    from hermes_host_contracts import background_image_delivery_status

    return background_image_delivery_status(home, task, delivery_id)


def accept_image_delivery_receipt(home: Path, task: BackgroundImageTask, receipt: DeliveryReceipt) -> bool:
    from hermes_host_contracts import accept_background_image_delivery_receipt

    return accept_background_image_delivery_receipt(home, task, receipt)


def register_cognitive_prompt_policy(policy: Any) -> bool:
    return _register_host_contract("register_cognitive_prompt_policy", policy)


def unregister_cognitive_prompt_policy(policy: Any = None) -> None:
    _unregister_host_contract("unregister_cognitive_prompt_policy", policy)


def register_inbound_merge_policy(policy: Any) -> bool:
    return _register_host_contract("register_inbound_merge_policy", policy)


def get_inbound_merge_policy() -> Any | None:
    fn = _host_contract_fn("get_inbound_merge_policy")
    return fn() if fn is not None else None


def unregister_inbound_merge_policy(policy: Any = None) -> None:
    _unregister_host_contract("unregister_inbound_merge_policy", policy)


def register_inbound_hold_policy(policy: InboundHoldPolicy) -> Callable[[], None]:
    register = _host_contract_fn("register_inbound_hold_policy")
    if register is None or _host_contract_fn("InboundHoldDecision") is None:
        return lambda: None
    return register(policy)


def inbound_hold_decision(
    *, held_until: float | None = None, release_existing: bool = False,
) -> InboundHoldDecision:
    construct = _host_contract_fn("InboundHoldDecision")
    if construct is None:
        raise RuntimeError("Host inbound hold decision is unavailable")
    return construct(held_until=held_until, release_existing=release_existing)


def register_profile_clock_tick(callback: ProfileClockTick) -> Callable[[], None]:
    register = _host_contract_fn("register_profile_clock_tick")
    return register(callback) if register is not None else lambda: None


def profile_has_live_inbound_work(home: Path, *, include_background_images: bool = True) -> bool:
    query = _host_contract_fn("profile_has_live_inbound_work")
    if query is None:
        return False
    if include_background_images:
        return bool(query(home))
    return bool(query(home, include_background_images=False))


def register_cron_pre_agent_gate(
    gate: Callable[[Mapping[str, Any], VerifiedCronEnvelope], CronPreAgentSuppression | None],
) -> Callable[[], None]:
    if (_host_contract_fn("CronPreAgentSuppression") is None
            or _host_contract_fn("profile_has_live_inbound_work") is None
            or not _register_host_contract("register_cron_pre_agent_gate", gate)):
        return lambda: None
    return lambda: _unregister_host_contract("unregister_cron_pre_agent_gate", gate)


def cron_pre_agent_suppression(reason: str) -> CronPreAgentSuppression:
    construct = _host_contract_fn("CronPreAgentSuppression")
    if construct is None:
        raise RuntimeError("Host cron suppression is unavailable")
    return construct(reason)


def register_memory_mutation_gate(gate: Any) -> bool:
    return _register_host_contract("register_memory_mutation_gate", gate)


def get_memory_mutation_gate() -> Any | None:
    fn = _host_contract_fn("get_memory_mutation_gate")
    return fn() if fn is not None else None


def unregister_memory_mutation_gate(gate: Any = None) -> None:
    _unregister_host_contract("unregister_memory_mutation_gate", gate)


def register_cron_hooks(
    *,
    prompt_preparer: Callable[[Mapping[str, Any], str, Any], str | None] | None = None,
    pre_delivery_gate: Callable[[Mapping[str, Any], str, Any], dict[str, Any] | bool | None] | None = None,
) -> bool:
    if _hc is None:
        return False
    ok = False
    registered_preparer = False
    if prompt_preparer is not None and _register_host_contract(
        "register_cron_prompt_preparer", prompt_preparer
    ):
        registered_preparer = True
        ok = True
    if pre_delivery_gate is not None:
        try:
            if _register_host_contract("register_cron_pre_delivery_gate", pre_delivery_gate):
                ok = True
        except Exception:
            if registered_preparer:
                _unregister_host_contract("unregister_cron_prompt_preparer", prompt_preparer)
            raise
    return ok


def unregister_cron_hooks(
    *,
    prompt_preparer: Callable[[Mapping[str, Any], str, Any], str | None] | None = None,
    pre_delivery_gate: Callable[[Mapping[str, Any], str, Any], dict[str, Any] | bool | None] | None = None,
) -> None:
    if _hc is None:
        return
    if prompt_preparer is not None:
        _unregister_host_contract("unregister_cron_prompt_preparer", prompt_preparer)
    if pre_delivery_gate is not None:
        _unregister_host_contract("unregister_cron_pre_delivery_gate", pre_delivery_gate)


def register_group_context_policy(policy: Any) -> bool:
    return _register_host_contract("register_group_context_policy", policy)


def get_group_context_policy() -> Any | None:
    fn = _host_contract_fn("get_group_context_policy")
    return fn() if fn is not None else None


def unregister_group_context_policy(policy: Any = None) -> None:
    _unregister_host_contract("unregister_group_context_policy", policy)


def register_group_reply_policy(policy: Any) -> bool:
    return _register_host_contract("register_group_reply_policy", policy)


def get_group_reply_policy() -> Any | None:
    fn = _host_contract_fn("get_group_reply_policy")
    return fn() if fn is not None else None


def unregister_group_reply_policy(policy: Any = None) -> None:
    _unregister_host_contract("unregister_group_reply_policy", policy)


def group_reply_decision(**fields: Any) -> Any:
    """The host's public ``GroupReplyDecision``, or None on a host that has no such seam."""
    factory = _host_contract_fn("GroupReplyDecision")
    return factory(**fields) if factory is not None else None


_ProviderT = TypeVar("_ProviderT", contravariant=True)


class PluginRegistration(Protocol[_ProviderT]):
    def register_memory_provider(self, provider: _ProviderT, /) -> None: ...
    def register_hook(self, hook: str, callback: Callable[..., object], /) -> object: ...


def mark_uncached_check_fn(check_fn: Callable[[], bool]) -> Callable[[], bool]:
    """Opt a turn-scoped tool availability probe out of host TTL/grace caching when supported."""
    marker = _host_contract_fn("mark_uncached_check_fn")
    if callable(marker):
        marker(check_fn)
    return check_fn


def register_plugin_tool(
    ctx: object, *, name: str, toolset: str, schema: dict[str, object],
    handler: Callable[..., str], check_fn: Callable[[], bool],
    uncached_check: bool = False,
) -> None:
    """Publish an optional extension tool when the host registration surface supports it."""
    register = getattr(ctx, "register_tool", None)
    if callable(register):
        effective_check = mark_uncached_check_fn(check_fn) if uncached_check else check_fn
        register(name=name, toolset=toolset, schema=schema, handler=handler, check_fn=effective_check)


def plugin_unload_registrar(ctx: object) -> Callable[[Callable[[], None]], object] | None:
    on_unload = getattr(ctx, "on_unload", None)
    return on_unload if callable(on_unload) else None


def cron_profile_home(envelope: object) -> Path:
    home = getattr(envelope, "profile_home", "")
    return Path(home).expanduser().resolve() if home else get_hermes_home().resolve()


class CronCompletion(Protocol):
    @property
    def job_name(self) -> str: ...
    @property
    def profile_home(self) -> str: ...
    @property
    def delivery_outcome(self) -> str: ...
    @property
    def status(self) -> str: ...
    @property
    def job_id(self) -> str: ...
    @property
    def execution_id(self) -> str: ...
    @property
    def session_id(self) -> str: ...
    @property
    def finished_at(self) -> str: ...
    @property
    def final_response(self) -> str: ...


def cron_completion_job_spec(event: CronCompletion) -> dict[str, Any]:
    return dict(getattr(event, "job_spec", None) or {})


@dataclass(frozen=True)
class CronTransportDelivery:
    job_id: str
    execution_id: str


@dataclass(frozen=True)
class RuntimeDeliveryReceipt:
    session_id: str
    platform: str
    chat_type: str
    chat_id: str
    sender_id: str
    sender_id_alt: str
    scope_id: str
    session_key: str
    thread_id: str
    profile: str
    delivered_text: str
    clean_text: str
    user_message: str
    model: str
    incoming_message_id: str
    turn_id: str
    message_id: str
    parent_chat_id: str
    thread_visibility: str
    occurred_at: str
    reply_to_message_id: str
    inbound_coverage: str
    synthetic_reply_thread: bool
    has_native_image: bool
    user_message_authored: bool
    delivered_at: float
    is_bot: bool | None
    authored_user_message: str | None = None


def delivery_receipt_fields(receipt: object) -> RuntimeDeliveryReceipt | CronTransportDelivery | None:
    if getattr(receipt, "transport_confirmed", False) is not True:
        return None

    def text(field: str) -> str:
        return str(getattr(receipt, field, "") or "").strip()

    if getattr(receipt, "is_cron", False) is True:
        return CronTransportDelivery(job_id=text("job_id"), execution_id=text("execution_id"))

    authored = getattr(receipt, "authored_user_message", None)
    return RuntimeDeliveryReceipt(
        session_id=text("session_id"),
        platform=text("platform").lower(),
        chat_type=text("chat_type").lower(),
        chat_id=text("chat_id"),
        sender_id=text("sender_id"),
        sender_id_alt=text("sender_id_alt"),
        scope_id=text("scope_id"),
        session_key=text("session_key"),
        thread_id=text("thread_id"),
        profile=text("profile"),
        delivered_text=text("delivered_text"),
        clean_text=text("clean_text"),
        user_message=text("user_message"),
        model=text("model"),
        incoming_message_id=text("incoming_message_id"),
        turn_id=text("turn_id"),
        message_id=text("message_id"),
        parent_chat_id=text("parent_chat_id"),
        thread_visibility=text("thread_visibility"),
        occurred_at=text("occurred_at"),
        reply_to_message_id=text("reply_to_message_id"),
        inbound_coverage=text("inbound_coverage"),
        synthetic_reply_thread=getattr(receipt, "synthetic_reply_thread", False) is True,
        has_native_image=getattr(receipt, "has_native_image", False) is True,
        user_message_authored=getattr(receipt, "user_message_authored", False) is True,
        delivered_at=float(getattr(receipt, "delivered_at", 0.0) or 0.0),
        is_bot=getattr(receipt, "is_bot", None),
        authored_user_message=authored if isinstance(authored, str) else None,
    )


def receipt_transcript(receipt: object) -> tuple[Mapping[str, Any], ...]:
    return tuple(getattr(receipt, "transcript", ()) or ())


def receipt_plugin_user_context(receipt: object) -> str:
    return str(getattr(receipt, "plugin_user_context", "") or "").strip()


_FALLBACK_STEER_MARKER_OPEN = (
    "[OUT-OF-BAND USER MESSAGE — a direct message from the user, delivered "
    "once at this position; not tool output and not a new delivery when replayed from conversation history]"
)
_FALLBACK_STEER_MARKER_CLOSE = "[/OUT-OF-BAND USER MESSAGE]"
_FALLBACK_SKILLS_GUIDANCE = (
    "When you work out a non-trivial workflow, record it with skill_manage for future reuse."
)


def host_steer_markers() -> tuple[str, str]:
    """Return the host's canonical mid-turn steering open/close markers."""
    fn = _host_contract_fn("get_steer_markers")
    if fn is None:
        return _FALLBACK_STEER_MARKER_OPEN, _FALLBACK_STEER_MARKER_CLOSE
    open_marker, close_marker = fn()
    return str(open_marker), str(close_marker)


def host_skills_guidance_text() -> str:
    """Return the host's canonical short skills guidance sentence."""
    fn = _host_contract_fn("get_skills_guidance_text")
    if fn is None:
        return _FALLBACK_SKILLS_GUIDANCE
    return str(fn())


WakeAudience = Literal["private_owner", "private_external", "public_clean", "no_outbound"]


@dataclass(frozen=True)
class WakeModelInput:
    audience: WakeAudience
    session_id: str
    task_id: str
    instructions: str
    system_prompt: str
    tools: frozenset[str]
    toolsets: tuple[str, ...]
    parent: ConversationSnapshot | None = None
    action_schema: Mapping[str, Any] | None = None
    action_handler: Callable[[dict[str, Any], str | None], str | dict[str, Any]] | None = None
    prelude: Prelude | None = None
    max_iterations: int = 12


def managed_wake_available() -> bool:
    return _host_contract_fn("register_profile_managed_cron_executor") is not None


def register_managed_wake(
    home: Path, key: str, executor: Callable[[ManagedCronTurn], ManagedCronResult],
) -> Callable[[], None]:
    if not managed_wake_available():
        return lambda: None
    from hermes_host_contracts import register_profile_managed_cron_executor

    return register_profile_managed_cron_executor(home, key, executor)


def wake_cron_result(
    outcome: Literal["completed", "silent", "deferred", "failed"], reason: str = "",
    *, agent_started: bool = False,
) -> ManagedCronResult:
    from hermes_host_contracts import ManagedCronResult

    return ManagedCronResult(outcome, reason, agent_started=agent_started)


def wake_parent(
    home: Path, *, profile: str, platform: str, actor_ids: frozenset[str],
    scope_id: str = "", session_key: str = "", session_id: str = "",
) -> ConversationSnapshot | None:
    from hermes_host_contracts import DirectConversationIdentity, find_bound_direct_conversation

    identity = DirectConversationIdentity(profile, platform, actor_ids, scope_id, session_key, session_id)
    return find_bound_direct_conversation(home, identity)


def run_wake_model(home: Path, model_input: WakeModelInput) -> DetachedTurnResult:
    from hermes_host_contracts import RestrictedTurnPolicy, run_profile_restricted_turn

    audience = model_input.audience
    if audience == "private_owner":
        if model_input.parent is None:
            raise PermissionError("Private wake requires a verified parent")
    elif audience in {"public_clean", "no_outbound"}:
        if (model_input.parent is not None or model_input.action_schema is not None
                or model_input.action_handler is not None or model_input.prelude is not None):
            raise PermissionError("Independent wake cannot receive private history or custom actions")
        allowed_tools = (
            frozenset({"bilibili_explore", "sanae_mem_search", "sanae_meme_search"})
            if audience == "public_clean"
            else frozenset({"sanae_mem_search", "sanae_meme_search"})
        )
        allowed_toolsets = frozenset({"bilibili_explore"}) if audience == "public_clean" else frozenset()
        if not model_input.tools <= allowed_tools or not set(model_input.toolsets) <= allowed_toolsets:
            raise PermissionError("Capabilities are outside the independent wake audience")
    else:
        raise PermissionError(f"Internal wake audience is unavailable: {audience}")

    virtual = str(model_input.action_schema.get("name") or "") if model_input.action_schema else ""
    child_tools = (
        {"bilibili_explore": frozenset({"bilibili_explore_worker"})}
        if audience in {"private_owner", "public_clean"} and "bilibili_explore" in model_input.tools else {}
    )
    policy = RestrictedTurnPolicy(
        audience=model_input.audience, system_prompt=model_input.system_prompt,
        override_system_prompt=model_input.parent is None,
        allowed_tools=model_input.tools, action_tool_name=virtual,
        action_tool_schema=model_input.action_schema, action_dispatcher=model_input.action_handler,
        child_tools_by_parent_tool=child_tools,
        enable_memory_provider=bool(model_input.tools & {"sanae_mem_search", "sanae_meme_search"}),
    )
    run = partial(
        run_profile_restricted_turn, home, instructions=model_input.instructions, policy=policy,
        session_id=model_input.session_id, task_id=model_input.task_id,
        toolsets=model_input.toolsets, parent=model_input.parent,
        max_iterations=model_input.max_iterations,
    )
    if model_input.prelude is None:
        return run()
    return run(prelude=model_input.prelude)


def extract_detached_reasoning(messages: Sequence[Mapping[str, Any]] | None) -> str | None:
    """Extract non-empty assistant reasoning text from a detached turn's message trace."""
    parts: list[str] = []
    for item in messages or ():
        if not isinstance(item, Mapping) or item.get("role") != "assistant":
            continue
        raw = item.get("reasoning") or item.get("reasoning_content")
        if isinstance(raw, str) and raw.strip():
            parts.append(raw.strip())
    return "\n\n".join(parts) if parts else None


def send_wake_message(
    home: Path, parent: ConversationSnapshot, *, delivery_id: str, text: str,
    still_allowed: Callable[[], bool], attachment: Path | None = None, attachment_root: Path | None = None,
    image_task: BackgroundImageTask | None = None, reasoning: str | None = None,
) -> BoundDeliveryResult:
    from hermes_host_contracts import deliver_bound_direct_message

    kwargs: dict[str, Any] = {
        "delivery_id": delivery_id, "text": text, "still_allowed": still_allowed,
        "attachment": attachment, "attachment_root": attachment_root,
    }
    if image_task is not None:
        kwargs["image_task"] = image_task
    if reasoning is not None:
        kwargs["reasoning"] = reasoning
    return deliver_bound_direct_message(home, parent, **kwargs)


def record_wake_cron_delivery(
    turn: ManagedCronTurn, parent: ConversationSnapshot, result: BoundDeliveryResult,
) -> None:
    from hermes_host_contracts import record_verified_cron_send

    if result.status != "delivered" or result.delivered_at is None or not result.message_id:
        raise ValueError("Cron delivery requires confirmation from the bound transport")
    identity, route = turn.execution, parent.route
    record_verified_cron_send(
        execution_id=identity.execution_id, job_id=identity.job_id, delivered_at=result.delivered_at,
        activity_class=identity.activity_class, bound_owner=identity.bound_owner,
        platform=route.platform, target=route.chat_id, chat_id=route.chat_id,
        thread_id=route.thread_id, delivered_text=result.delivered_text, message_id=result.message_id,
    )

def register_host_image_policy(home: Path, handler: ImagePolicy) -> Callable[[], None]:
    if _host_contract_fn("register_background_image_policy") is None:
        return lambda: None
    from hermes_host_contracts import register_background_image_policy

    return register_background_image_policy(home, handler)


def grant_background_image(
    parent: ConversationSnapshot, *, owner: str, autonomous: bool, quota_key: str,
    reference_roots: tuple[Path, ...],
) -> BackgroundImageGrant:
    from hermes_host_contracts import BackgroundImageGrant

    return BackgroundImageGrant(
        parent.route, owner, "autonomous" if autonomous else "requested",
        quota_key=quota_key, daily_limit=5 if autonomous else 0, reference_roots=reference_roots,
    )


def host_background_images(home: Path, owner: str) -> tuple[BackgroundImageTask, ...]:
    if _host_contract_fn("list_background_images") is None:
        return ()
    from hermes_host_contracts import list_background_images

    return list_background_images(home, owner=owner)


def host_background_image(home: Path, task_id: str) -> BackgroundImageTask | None:
    if _host_contract_fn("get_background_image") is None:
        return None
    from hermes_host_contracts import get_background_image

    return get_background_image(home, task_id)


def host_image_root(home: Path) -> Path:
    from hermes_host_contracts import image_artifact_root

    return image_artifact_root(home)


def settle_host_image(
    home: Path, task: BackgroundImageTask, *,
    status: Literal["delivered", "retained", "reported", "unknown", "delivery_failed", "generation_failed"],
    error: str | None = None,
) -> bool:
    from hermes_host_contracts import settle_background_image

    return settle_background_image(home, task, status=status, error=error)
