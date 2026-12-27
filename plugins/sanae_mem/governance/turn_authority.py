"""Resolve permissions at each live operation boundary. Never cache a provider's previous turn."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from sanae_mem.infra.turn_scope import TurnScene, TurnScope

from ..infra import host_bridge
from ..infra.chat_scope import (
    ChatScope,
    chat_scope_for,
)
from ..infra.host_bridge import (
    CronExecutionIdentity,
    HostChatFields,
    VerifiedCronEnvelope,
    chat_fields_restricted,
    current_chat_fields,
    host_chat_fields,
    load_plugin_config,
)
from ..infra.textutil import _bool
from .account_binding import current_profile, maintainer_anchor
from .free_think_state import (
    VerifiedPersonalCron,
    is_private_wake_job,
    verify_personal_cron,
)
from .group_scope import (
    GROUP_TOOL_NAMES,
    GroupAccess,
    GroupGrant,
    group_feature_enabled,
    is_managed_group_scene,
    resolve_group_access,
)
from .source_context import ChatIdentity, daily_profile_key, resolve_chat_identity

if TYPE_CHECKING:
    from sqlite3 import Connection

    from ..runtime.provider import Runtime, SanaeMemProvider


PRIVATE_MEME_TOOL = "sanae_meme_search"
PRIVATE_MEME_TOOLSET = "sanae_free_think_read"
NOTEBOOK_TOOL = "sanae_notebook_read"
SEARCH_TOOLS = frozenset({"sanae_mem_search", PRIVATE_MEME_TOOL})
_ISOLATED_WRITES = frozenset(
    {
        "sanae_mem_add",
        "sanae_mem_forget",
        "sanae_mem_compact",
        "sanae_mem_marked_promoted",
        "sanae_mem_distill",
        "sanae_mem_review",
        "sanae_mem_report_false_trigger",
    }
)
_INTERACTIVE_TOOLS = (
    SEARCH_TOOLS
    | (_ISOLATED_WRITES - {"sanae_mem_review"})
    | {
        "sanae_inner_state",
        "sanae_impression",
        "sanae_meme_save",
        "sanae_meme_update",
        "sanae_meme_delete",
    }
)
_WAKE_TOOLSETS = (
    "web",
    "skills",
    "vision",
    "image_gen",
    "memory",
    "bilibili_explore",
    "bilibili_public",
    "sanae_free_think_diary",
    PRIVATE_MEME_TOOLSET,
)
_WAKE_TOOLS = SEARCH_TOOLS | {
    "web_search",
    "web_extract",
    "skills_list",
    "skill_view",
    "vision_analyze",
    "image_generate",
    "memory",
    "bilibili_explore",
    "sanae_free_think_diary",
    NOTEBOOK_TOOL,
}


_IMAGE_WAKE_TOOLSETS = tuple(ts for ts in _WAKE_TOOLSETS if ts != "image_gen")
_IMAGE_WAKE_TOOLS = _WAKE_TOOLS - {"image_generate"}


_INDEPENDENT_WAKE_LIMITS = {
    "public_clean": (
        SEARCH_TOOLS
        | {
            "bilibili_explore",
            "bilibili_social",
            "image_generate",
            "web_search",
            "web_extract",
        },
        ("bilibili_explore", "bilibili_social", "image_gen", "web"),
    ),
    "no_outbound": (SEARCH_TOOLS, ()),
}


@dataclass(frozen=True)
class TurnAuthority:
    scope: TurnScope
    allowed_tools: frozenset[str]
    toolsets: tuple[str, ...] = ()
    group: GroupGrant | None = None
    wake_audience: str = ""
    staging_refusal: str = "verified_owner_required"
    private_unbound: bool = False
    can_collect_inner: bool = False
    free_think: bool = False

    @property
    def scene(self) -> TurnScene:
        return self.scope.scene

    @property
    def read_owners(self) -> tuple[str, ...]:
        return self.scope.read_owner_keys

    @property
    def write_owner(self) -> str:
        # StateHub needs the row key to read the companion view. A read-only
        # wake cannot use that address as a grant to write private memory.
        return "" if self.read_only_search else self.scope.write_owner_key

    @property
    def isolated(self) -> bool:
        return self.scope.is_test_isolated

    @property
    def local_maintenance(self) -> bool:
        return self.scene == "local_operator"

    @property
    def read_only_search(self) -> bool:
        return self.wake_audience in _INDEPENDENT_WAKE_LIMITS

    @property
    def search_owner(self) -> str:
        if self.wake_audience == "public_clean":
            return ""
        if self.scene == "personal_cron" or self.read_only_search:
            return self.read_owners[0] if self.read_owners else ""
        return ""

    @property
    def scheduled_search(self) -> bool:
        return not (self.read_only_search or self.group or self.public_interaction)

    @property
    def cron_turn_id(self) -> str:
        if self.scope.cron_job_id and self.scope.cron_execution_id:
            return f"cron:{self.scope.cron_job_id}:{self.scope.cron_execution_id}"
        if self.wake_audience == "private_owner" and self.scope.session_id.startswith(
            "image:"
        ):
            return self.scope.session_id
        return ""

    @property
    def enable_memory_provider(self) -> bool:
        return bool(self.allowed_tools & SEARCH_TOOLS)

    @property
    def child_tools_by_parent_tool(self) -> dict[str, frozenset[str]]:
        if (
            self.wake_audience in {"private_owner", "public_clean"}
            and "bilibili_explore" in self.allowed_tools
        ):
            return {"bilibili_explore": frozenset({"bilibili_explore_worker"})}
        return {}

    def validate_wake(self, audience: str) -> None:
        if audience == self.wake_audience == "private_owner":
            return
        if audience == self.wake_audience and audience in _INDEPENDENT_WAKE_LIMITS:
            tools, toolsets = _INDEPENDENT_WAKE_LIMITS[audience]
            if self.allowed_tools <= tools and set(self.toolsets).issubset(toolsets):
                return
        raise PermissionError("Capabilities are outside the independent wake audience")

    @property
    def public_interaction(self) -> bool:
        return self.scope.chat.visibility in {"unknown", "public"}

    @property
    def can_stage_user(self) -> bool:
        return not self.staging_refusal

    @property
    def can_stage_memory(self) -> bool:
        return (
            self.can_stage_user or self.staging_refusal == "authored_turn_unavailable"
        )

    @property
    def public_search_only(self) -> bool:
        return self.wake_audience == "public_clean" or (
            self.public_interaction and self.group is None and not self.search_owner
        )

    def require_tool(self, name: str, *, initialized: bool) -> None:
        if name in self.allowed_tools:
            if not initialized:
                raise RuntimeError("provider is not initialized")
            return
        if not self.allowed_tools:
            raise PermissionError("tool requires a verified conversation scope")
        if self.scene == "personal_cron" or self.read_only_search:
            raise PermissionError("personal cron can only search memories")
        if self.group is not None:
            raise PermissionError("this group chat can only search group memories")
        if self.scene in {"restricted_public", "managed_group"}:
            raise PermissionError(
                "only approved public memories can be searched in this chat"
            )
        if not initialized:
            raise RuntimeError("provider is not initialized")
        # Local migration and older explicit review calls still have mode-specific checks.
        if name != "sanae_mem_review":
            raise ValueError(f"unknown tool: {name}")

    def isolated_write(self, name: str) -> bool:
        return self.isolated and name in _ISOLATED_WRITES


def interactive_write(fields: HostChatFields | None) -> bool:
    return fields is not None and fields.write_origin in {
        "foreground",
        "assistant_tool",
    }


def authored_write(fields: HostChatFields | None) -> bool:
    return (
        fields is not None
        and not fields.is_delegated_child
        and fields.write_origin == "foreground"
    )


def delegated_turn(fields: HostChatFields | None = None) -> bool:
    return (
        fields.is_delegated_child
        if fields is not None
        else host_bridge.is_delegated_child_turn()
    )


def delegated_dm(fields: HostChatFields | None) -> bool:
    return bool(
        fields
        and fields.is_delegated_child
        and not fields.restricted_audience
        and str(fields.chat_type or "").strip().lower()
        in {"dm", "private", "direct", "c2c"}
    )


def live_execution(
    home: Path, session_id: str = "", *, action_only: bool = True
) -> VerifiedCronEnvelope | None:
    env = host_bridge.verified_cron_envelope()
    if (
        env
        and env.verified
        and env.is_runnable
        and not env.cancelled
        and env.job_id
        and env.execution_id
        and env.session_id
        and env.profile_home
        and (not action_only or env.activity_class == "action")
        and (not session_id or env.session_id == session_id)
        and Path(env.profile_home).resolve() == home.resolve()
    ):
        return env
    return None


def live_cron_binding(session_id: str | None = None) -> VerifiedCronEnvelope | None:
    return live_execution(
        host_bridge.get_hermes_home(), session_id or "", action_only=False
    )


def verified_cron_session() -> str:
    env = live_cron_binding()
    return env.session_id if env else ""


def verified_image_wake_owner(
    home: Path,
    config: Mapping[str, object],
    session_id: str,
    *,
    fields: HostChatFields | None = None,
) -> str:
    """Return the maintainer owner for a host-detached background image callback."""
    active = fields if fields is not None else current_chat_fields(None)
    if (
        active is None
        or active.is_delegated_child
        or _bool(config.get("shadow"), False)
        or active.restricted_audience != "private_owner"
        or not session_id.startswith("image:")
        or not host_bridge.is_detached_turn()
        or host_bridge.get_host_runtime_home().resolve() != home.resolve()
    ):
        return ""
    lookup = host_bridge.host_function("get_background_image")
    if lookup is None:
        return ""
    task = lookup(home.resolve(), session_id.removeprefix("image:"))
    owner = maintainer_anchor(config)
    return owner if task is not None and owner and task.owner == owner else ""


def free_think_session(config: Callable[[], dict[str, Any]], session_id: str) -> bool:
    return current_free_think(config, session_id) is not None


def current_free_think(
    config: Mapping[str, object] | Callable[[], Mapping[str, object]],
    session_id: str = "",
) -> VerifiedCronEnvelope | None:
    env = live_execution(host_bridge.get_hermes_home(), session_id)
    if env is None:
        return None
    run = verify_personal_cron(
        env, config() if callable(config) else config, active_owner=env.bound_owner
    )
    return env if run and run.is_free_think else None


def current_personal_cron(
    config: Mapping[str, object], session_id: str
) -> VerifiedPersonalCron | None:
    if session_id and (
        env := live_execution(host_bridge.get_hermes_home(), session_id)
    ):
        return verify_personal_cron(env, config, active_owner=env.bound_owner)
    return None


def resolve_runtime_identity(
    runtime: Runtime,
    chat: ChatScope,
    *,
    connection: Connection | None = None,
    include_history: bool = True,
    config: Mapping[str, Any] | None = None,
) -> ChatIdentity:
    with runtime.sqlite.permission_reader(connection) as conn:
        return resolve_chat_identity(
            chat,
            runtime.config if config is None else config,
            connection=conn,
            include_history=include_history,
        )


def private_identity(
    scope: Runtime,
    chat: ChatScope,
    *,
    include_history: bool = False,
    config: Mapping[str, Any] | None = None,
    connection: Connection | None = None,
) -> ChatIdentity:
    if (
        chat.visibility != "private"
        or not scope.platform
        or chat.platform != scope.platform
    ):
        return ChatIdentity()
    identity = resolve_runtime_identity(
        scope,
        chat,
        connection=connection,
        include_history=include_history,
        config=config,
    )
    return identity if identity.private_owner_key == scope.owner_key else ChatIdentity()


def group_access(
    scope: Runtime,
    chat: ChatScope,
    config: Mapping[str, Any] | None = None,
    *,
    connection: Connection | None = None,
) -> GroupAccess:
    if chat.visibility != "public" or scope.agent_context != "primary":
        return GroupAccess(False, None)
    config = scope.runtime_config() if config is None else config
    if _bool(config.get("shadow"), False):
        return GroupAccess(False, None)
    if host_bridge.get_hermes_home().resolve() != scope.home.resolve():
        return GroupAccess(is_managed_group_scene(chat), None)
    with scope.sqlite.permission_reader(connection) as conn:
        return resolve_group_access(chat, config, connection=conn)


def restricted_wake(fields: HostChatFields | None) -> bool:
    return fields is not None and fields.restricted_audience in _INDEPENDENT_WAKE_LIMITS


def private_wake_eligible(
    home: Path,
    profile_home: str,
    config: Mapping[str, Any],
    job: Mapping[str, object],
    owner: str,
) -> bool:
    return bool(
        Path(profile_home).resolve() == home
        and not _bool(config.get("shadow"), False)
        and is_private_wake_job(job, owner)
    )


def wake_base_scope(
    home: Path,
    data_dir: Path,
    *,
    owner: str,
    session_id: str,
    profile: str,
    turn_id: str = "",
) -> TurnScope:
    owners = (owner,) if owner else ()
    return TurnScope(
        profile_home=home,
        data_dir=data_dir,
        profile_key=daily_profile_key(home),
        session_id=session_id,
        turn_id=turn_id,
        scene="personal_cron" if owner else "restricted_public",
        read_owner_keys=owners,
        write_owner_key=owner,
        commitment_owner_keys=owners,
        is_maintainer=bool(owner),
        profile=profile,
    )


def wake_companion_view(scope: TurnScope) -> bool:
    """Allow the two explicit read-only companion blocks on an owner-bound wake."""
    return bool(
        scope.scene == "personal_cron"
        and scope.is_maintainer
        and scope.write_owner_key
        and scope.write_owner_key in scope.read_owner_keys
    )


def private_wake_authority(
    run: VerifiedPersonalCron,
    *,
    bedtime_goodnight: bool,
    scope: TurnScope,
) -> TurnAuthority:
    if (
        scope.scene != "personal_cron"
        or scope.session_id != run.session_id
        or scope.write_owner_key != run.owner_key
        or scope.read_owner_keys != (run.owner_key,)
        or scope.cron_job_id != run.job_id
        or scope.cron_execution_id != run.execution_id
    ):
        raise PermissionError("private wake scope does not match the verified run")
    del bedtime_goodnight
    return TurnAuthority(
        scope,
        _WAKE_TOOLS,
        toolsets=_WAKE_TOOLSETS,
        wake_audience="private_owner",
        staging_refusal="authored_turn_unavailable",
    )


def restricted_wake_authority(
    audience: Literal["public_clean", "no_outbound"],
    *,
    scope: TurnScope,
) -> TurnAuthority:
    tools, toolsets = _INDEPENDENT_WAKE_LIMITS[audience]
    if audience == "public_clean":
        scope = replace(
            scope,
            scene="restricted_public",
            read_owner_keys=(),
            write_owner_key="",
            commitment_owner_keys=(),
            is_maintainer=False,
        )
    return TurnAuthority(scope, tools, toolsets=toolsets, wake_audience=audience)


def image_wake_authority(*, failed: bool, scope: TurnScope) -> TurnAuthority:
    del failed
    return TurnAuthority(
        scope,
        _IMAGE_WAKE_TOOLS,
        toolsets=_IMAGE_WAKE_TOOLSETS,
        wake_audience="private_owner",
        staging_refusal="authored_turn_unavailable",
    )


def silent_wake_authority(*, scope: TurnScope) -> TurnAuthority:
    return TurnAuthority(scope, frozenset(), wake_audience="private_owner")


SOURCE_PLUGIN_OWNER_CAPABILITIES: tuple[str, ...] = (
    "explore",
    "inbox",
    "social",
    "deferred_reply",
    "media",
)
SOURCE_PLUGIN_CRON_CAPABILITIES: tuple[str, ...] = ("explore", "social_public")
SOURCE_PLUGIN_PRIVATE_CRON_CAPABILITIES: tuple[str, ...] = ("explore",)


def _source_plugin_access(
    scene: TurnScene = "restricted_public", capabilities: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "authorized": bool(capabilities),
        "scene": scene,
        "owner_turn": bool(capabilities) and scene == "private_maintainer",
        "capabilities": list(capabilities),
    }


def _local_source_action(env: VerifiedCronEnvelope) -> bool:
    if (
        env.activity_class != "action"
        or env.bound_owner
        or env.bound_session_id
        or env.bound_session_key
    ):
        return False
    if str(env.deliver or "").strip().lower() not in {"", "local"}:
        return False
    job = env.job_spec or {}
    if job.get("origin") or str(job.get("deliver") or "").strip().lower() not in {
        "",
        "local",
    }:
        return False
    return True


def is_public_browse_cron(env: VerifiedCronEnvelope) -> bool:
    if not _local_source_action(env):
        return False
    job = env.job_spec or {}
    for metadata in (env.job_metadata, job.get("job_metadata")):
        if (
            isinstance(metadata, Mapping)
            and metadata.get("managed_executor") == "vivemind.public_browse"
        ):
            return True
    return False


def _adapter_fields(home: Path) -> HostChatFields | None:
    if host_bridge.get_hermes_home().resolve() != home.resolve():
        return None
    fields = current_chat_fields() or host_chat_fields(None)
    return None if fields.is_delegated_child else fields


def _adapter_config(runtime: Runtime, home: Path) -> dict[str, Any] | None:
    if (
        not runtime.is_active_session(runtime.session_id)
        or runtime.home.resolve() != home.resolve()
    ):
        return None
    config = runtime.runtime_config()
    return None if _bool(config.get("shadow"), False) else config


def _same_execution(env: VerifiedCronEnvelope, cron: CronExecutionIdentity) -> bool:
    return bool(env.profile) and (env.job_id, env.execution_id, env.profile) == (
        cron.job_id,
        cron.execution_id,
        cron.profile,
    )


def source_plugin_turn_authority(
    provider: SanaeMemProvider | None,
    *,
    home: Path,
    session_id: str = "",
    task_id: str = "",
    cron: CronExecutionIdentity | None = None,
    current_cron: CronExecutionIdentity | None = None,
    wake_only: bool = False,
) -> dict[str, Any] | None:
    fields = _adapter_fields(home)
    if fields is None:
        return _source_plugin_access()
    config = None
    if provider is not None and not wake_only:
        config = _adapter_config(provider, home)
        if config is None or provider.name != "sanae_mem":
            return _source_plugin_access()
    if (
        fields.is_cron
        or cron
        or current_cron
        or wake_only
        or task_id.startswith("cron:")
    ):
        env = live_execution(home)
        if (
            env
            and (cron is None or current_cron is None or cron == current_cron)
            and (not task_id or task_id == f"cron:{env.job_id}:{env.execution_id}")
            and (
                not session_id
                or env.session_id == session_id
                or host_bridge.is_detached_turn()
            )
        ):
            caps = (
                SOURCE_PLUGIN_CRON_CAPABILITIES
                if is_public_browse_cron(env)
                else SOURCE_PLUGIN_PRIVATE_CRON_CAPABILITIES
            )
            return _source_plugin_access("personal_cron", caps)
    if wake_only:
        return _source_plugin_access()
    if provider is not None:
        access = provider.turn_authority(
            session_id or None, fields=fields, config=config
        )
        if access.scene == "private_external" and not provider.daily_owner_key:
            return None
        owner = (
            access.scene == "private_maintainer"
            and access.write_owner
            and provider.agent_context == "primary"
        )
    else:
        config = load_plugin_config(home)
        if not maintainer_anchor(config) or _bool(config.get("shadow"), False):
            return None
        access = surface_access(fields, config)
        owner = (
            access.scene == "private_maintainer"
            and fields.session_id
            and (not session_id or fields.session_id == session_id)
        )
    return _source_plugin_access(
        access.scene, SOURCE_PLUGIN_OWNER_CAPABILITIES if owner else ()
    )


def integration_owner(
    runtime: Runtime | None,
    *,
    home: Path,
    cron: CronExecutionIdentity | None,
    current_cron: CronExecutionIdentity | None,
    allow_cron: bool,
    write: bool,
    source_access: bool = False,
) -> str | None:
    fields = _adapter_fields(home)
    if runtime is None or not runtime.session_id or fields is None:
        return None
    config = _adapter_config(runtime, home)
    if config is None:
        return None
    if runtime.agent_context == "primary":
        access = runtime.turn_authority(
            runtime.session_id, fields=fields, config=config
        )
        if access.scene in {"private_maintainer", "private_external"}:
            expected = access.write_owner
            if not expected or (not write and expected not in access.read_owners):
                return None
        elif (
            allow_cron
            and not source_access
            and not write
            and access.scope.chat.visibility != "private"
        ):
            return access.search_owner or None
        else:
            return None
    elif (
        runtime.agent_context == "cron" and allow_cron and cron and current_cron == cron
    ):
        env = live_execution(home, runtime.session_id)
        if (
            env is None
            or not _same_execution(env, cron)
            or (fields.session_id and fields.session_id != env.session_id)
            or (fields.profile and fields.profile != env.profile)
        ):
            return None
        if source_access:
            if not env.bound_owner and not (
                is_public_browse_cron(env)
                if fields.restricted_audience
                else _local_source_action(env)
            ):
                return None
            return env.bound_owner
        expected = env.bound_owner
    else:
        return None

    return expected if runtime.owner_key == expected else None


def turn_authority(
    scope: Runtime,
    session_id: str | None = None,
    *,
    discover: bool = False,
    turn_id: str | None = None,
    durable_native_thread: bool = False,
    refresh_private: bool = False,
    fields: HostChatFields | None = None,
    config: Mapping[str, Any] | None = None,
) -> TurnAuthority:
    return cast(
        TurnAuthority,
        _resolve_access(
            fields,
            scope.runtime_config() if config is None else config,
            runtime=scope,
            session_id=scope.session_id if session_id is None else session_id,
            discover=discover,
            refresh_private=refresh_private,
            turn_id=turn_id,
            durable_native_thread=durable_native_thread,
        ),
    )


@dataclass(frozen=True)
class SurfaceAccess:
    scene: TurnScene
    fields: HostChatFields
    host_operator: bool = False
    host_allowed_tools: frozenset[str] | None = None

    @property
    def host_audience(self) -> str:
        return "restricted_public" if self.scene == "managed_group" else self.scene


def surface_access(
    envelope: Any,
    config: Mapping[str, Any],
    agent: Any = None,
    *,
    for_tool_policy: bool = False,
) -> SurfaceAccess:
    return cast(
        SurfaceAccess,
        _resolve_access(envelope, config, agent, for_tool_policy=for_tool_policy),
    )


def _resolve_access(
    envelope: Any,
    config: Mapping[str, Any],
    agent: Any = None,
    *,
    runtime: Runtime | None = None,
    for_tool_policy: bool = False,
    session_id: str = "",
    discover: bool = False,
    refresh_private: bool = False,
    turn_id: str | None = None,
    durable_native_thread: bool = False,
) -> SurfaceAccess | TurnAuthority:
    fields = current_chat_fields(envelope) or host_chat_fields(None)
    chat = chat_scope_for(
        fields, require_session_key=runtime is not None or envelope is None
    )
    # An empty explicit envelope asks the host to retain its default route.
    if (
        runtime is None
        and envelope is not None
        and agent is None
        and not any(
            (
                chat_fields_restricted(fields),
                fields.is_cron,
                fields.is_messaging_surface,
                fields.session_context_engaged,
                fields.platform,
                fields.source,
                fields.chat_type,
                fields.chat_id,
                fields.sender_id,
                fields.sender_id_alt,
                fields.session_id,
                fields.session_key,
            )
        )
    ):
        return SurfaceAccess("restricted_public", fields)
    home = host_bridge.get_hermes_home().resolve()
    runtime_home = runtime.home.resolve() if runtime else home
    same_home = home == runtime_home
    shadow = _bool(config.get("shadow"), False)
    delegated = fields.is_delegated_child
    restricted = fields.restricted_audience
    discovering = bound = False
    if runtime:
        bound = bool(
            session_id and session_id == runtime.session_id == chat.session_id
        ) and (same_home or runtime.explicit_config)
        discovering = discover and not runtime.session_id and same_home and not shadow
    else:
        session_id = fields.session_id

    platform = (
        chat.platform
        or fields.source
        or str(getattr(agent, "platform", "") or "").strip().lower()
    )
    cron_surface = (
        fields.is_cron or platform == "cron" or getattr(agent, "cron_session", False)
    )
    cron = (
        live_execution(home, session_id)
        if same_home
        and not delegated
        and (runtime is not None or restricted or (cron_surface and session_id))
        else None
    )
    audience = restricted if restricted in _INDEPENDENT_WAKE_LIMITS else ""
    image_wake_owner = (
        verified_image_wake_owner(home, config, session_id, fields=fields)
        if runtime is not None and same_home and session_id == runtime.session_id
        else ""
    )
    if image_wake_owner:
        audience = "private_owner"
    live_runtime_execution = (
        runtime is not None
        and not delegated
        and bool(cron or audience)
        and bool(session_id)
        and session_id == runtime.session_id
        and host_bridge.get_host_runtime_home().resolve() == runtime_home
    )
    run = None
    if cron and (
        runtime is None
        or discovering
        or (live_runtime_execution and cron.bound_owner == runtime.daily_owner_key)
    ):
        run = verify_personal_cron(cron, config, active_owner=cron.bound_owner)

    identity = ChatIdentity()
    if chat.visibility == "private":
        if runtime is None or discovering:
            identity = resolve_chat_identity(chat, config, include_history=False)
        elif bound:
            identity = (
                runtime.apply_private_identity(chat, config=config)
                if refresh_private
                else private_identity(
                    runtime, chat, include_history=True, config=config
                )
            )

    scene: TurnScene = "restricted_public"
    if not restricted:
        if run:
            scene = "personal_cron"
        elif not cron_surface:
            if chat.visibility == "private":
                scene = (
                    "private_maintainer" if identity.maintainer else "private_external"
                )
            elif chat.visibility == "public" and is_managed_group_scene(chat):
                scene = "managed_group"
            elif (
                same_home
                and not (chat.chat_type or chat.chat_id)
                and platform in {"cli", "tui", "desktop", "local"}
            ):
                scene = "local_operator"
    if runtime is None:
        if not for_tool_policy or scene in {
            "private_maintainer",
            "personal_cron",
            "local_operator",
        }:
            return SurfaceAccess(scene, fields, identity.host_operator)
        tools = SEARCH_TOOLS
        if not restricted:
            if chat.visibility == "public" and group_feature_enabled(
                config, chat, "long_term_memory"
            ):
                tools = GROUP_TOOL_NAMES
            elif delegated and host_bridge.active_delegation():
                tools |= {"bilibili_explore_worker"}
            elif fields.is_cron and cron:
                tools |= {"bilibili_explore"}
                if is_public_browse_cron(cron):
                    tools |= {
                        "bilibili_social",
                        "image_generate",
                        "web_search",
                        "web_extract",
                    }
        return SurfaceAccess(scene, fields, identity.host_operator, tools)

    if discovering:
        run = None
    isolated = fields.is_test_isolated or host_bridge.is_test_isolated_turn(session_id)
    wake_owner = ""
    if (
        audience
        and live_runtime_execution
        and runtime.agent_context == "cron"
        and not shadow
        and chat.visibility in {"unknown", "local"}
        and (
            (
                audience == "no_outbound"
                and session_id.startswith("vivemind:sleep-note:")
            )
            or (audience == "public_clean" and cron and not cron.bound_owner)
        )
    ):
        wake_owner = runtime.daily_owner_key
    audience = audience if wake_owner or image_wake_owner or discovering else ""
    owner = identity.private_owner_key if bound else ""
    grant = group_access(runtime, chat, config).grant if bound else None
    read_owners: tuple[str, ...] = ()
    write_owner = ""
    tools = frozenset()
    toolsets: tuple[str, ...] = ()
    if image_wake_owner:
        scene = "personal_cron"
        write_owner = image_wake_owner
        read_owners = (image_wake_owner,) + tuple(
            key
            for key in runtime.read_owner_keys
            if runtime.owner_key == image_wake_owner and key != image_wake_owner
        )
        tools = _IMAGE_WAKE_TOOLS
        toolsets = _IMAGE_WAKE_TOOLSETS
    elif anchor := wake_owner or (run.owner_key if run else ""):
        scene = "personal_cron"
        write_owner = run.owner_key if run else ""
        read_owners = (anchor,) + tuple(
            key
            for key in runtime.read_owner_keys
            if runtime.owner_key == anchor and key != anchor
        )
        tools = SEARCH_TOOLS
        if not discover and chat.visibility == "public":
            tools &= GROUP_TOOL_NAMES if grant else {"sanae_mem_search"}
    elif discovering and (audience or scene == "personal_cron"):
        tools = SEARCH_TOOLS
    elif chat.visibility == "public":
        tools = GROUP_TOOL_NAMES if grant else frozenset({"sanae_mem_search"})
        if grant:
            read_owners, write_owner = grant.read_owners, grant.write_owner
    elif scene == "local_operator":
        tools = _INTERACTIVE_TOOLS
    elif owner or (discovering and chat.visibility == "private"):
        tools = _INTERACTIVE_TOOLS
        if scene == "private_maintainer":
            tools |= {"sanae_mem_review"}
        write_owner = owner
        # Revocations apply immediately. New links need the next bound turn.
        if owner:
            read_owners = tuple(
                key
                for key in runtime.read_owner_keys
                if key in identity.private_read_owner_keys
            )
    else:
        scene = "restricted_public"

    facts = ChatScope(chat.visibility) if wake_owner else chat
    if run and not (facts.platform and facts.chat_type):
        facts = facts._replace(
            platform=facts.platform or "cron", chat_type=facts.chat_type or "cron"
        )
    effective_id = (
        f"cron:{run.job_id}:{run.execution_id}"
        if run
        else (fields.turn_id if turn_id is None else turn_id)
    )
    turn = TurnScope(
        profile_home=runtime_home,
        data_dir=runtime.data_dir.resolve(),
        profile_key=runtime.daily_profile_key,
        session_id=session_id,
        turn_id=effective_id,
        scene=scene,
        read_owner_keys=read_owners,
        write_owner_key=wake_owner or write_owner,
        commitment_owner_keys=(wake_owner,) if wake_owner else (),
        is_maintainer=bool(wake_owner) or scene == "private_maintainer",
        is_test_isolated=isolated,
        is_delegated_child=delegated,
        durable_native_thread=durable_native_thread,
        profile=current_profile(runtime_home, chat),
        cron_job_id=run.job_id if run else "",
        cron_execution_id=run.execution_id if run else "",
        chat=facts,
    )
    refusal = "verified_owner_required"
    if isolated or delegated:
        refusal = "isolated_turn"
    elif (run and audience != "public_clean") or image_wake_owner:
        refusal = "authored_turn_unavailable"
    elif scene == "private_maintainer" and write_owner:
        refusal = "" if interactive_write(fields) else "foreground_context_required"
    return TurnAuthority(
        turn,
        tools,
        toolsets=toolsets,
        group=grant,
        wake_audience=audience,
        private_unbound=chat.visibility == "private" and not owner,
        staging_refusal=refusal,
        can_collect_inner=bool(
            run or (owner and runtime.agent_context == "primary" and not shadow)
        ),
        free_think=bool(run and run.is_free_think),
    )


def source_intake_owner(
    runtime: Runtime,
    connection: Connection,
    *,
    background_plugin: str | None,
    allow_unbound_session: bool,
    allow_private_wake_archive: bool = False,
    allow_public_browse_archive: bool = False,
    read_owner: str | None = None,
) -> str | None:
    if allow_private_wake_archive and allow_public_browse_archive:
        return None
    fields = _adapter_fields(runtime.home)
    if fields is None or fields.is_test_isolated:
        return None
    if fields.restricted_audience and not (
        background_plugin is None
        and runtime.agent_context == "cron"
        and (
            (
                allow_private_wake_archive
                and fields.restricted_audience == "private_owner"
            )
            or (
                allow_public_browse_archive
                and fields.restricted_audience == "public_clean"
            )
        )
    ):
        return None
    config = runtime.runtime_config()
    if not (anchor := maintainer_anchor(config)):
        return None
    if background_plugin is not None:
        if (
            runtime.agent_context == "background"
            and not (
                fields.session_id
                or fields.chat_id
                or fields.sender_id
                or fields.sender_id_alt
            )
            and fields.chat_type in {"", "dm", "direct", "private"}
        ):
            return anchor
        return None
    if runtime.agent_context == "cron":
        run = live_execution(
            runtime.home,
            runtime.session_id,
            action_only=allow_private_wake_archive or allow_public_browse_archive,
        )
        if (
            not run
            or run.profile != current_profile(runtime.home)
            or fields.session_id not in {"", runtime.session_id}
        ):
            return None
        if allow_public_browse_archive:
            authorized = (
                fields.restricted_audience == "public_clean"
                and is_public_browse_cron(run)
            )
            return "" if authorized and read_owner in (None, "") else None
        if (
            read_owner == ""
            and not fields.restricted_audience
            and _local_source_action(run)
        ):
            return ""
        expected = read_owner if read_owner is not None else anchor
        return expected if expected and run.bound_owner == expected else None
    if runtime.agent_context != "primary":
        return None
    chat = chat_scope_for(fields)
    if chat.session_id != runtime.session_id and not (
        allow_unbound_session and not chat.session_id
    ):
        return None
    identity = private_identity(runtime, chat, config=config, connection=connection)
    if read_owner is not None:
        return (
            read_owner
            if read_owner and identity.private_owner_key == read_owner
            else None
        )
    return anchor if identity.maintainer and runtime.owner_key == anchor else None
