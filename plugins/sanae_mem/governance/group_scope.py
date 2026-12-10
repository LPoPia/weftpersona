"""Group scope, member impression owners, and host context and reply policies."""

from __future__ import annotations

import logging
import math
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional, Tuple
from urllib.parse import quote

from ..infra.contracts import freeze_mapping
from ..infra.event_fields import (
    GROUP_OWNER_PREFIX as GROUP_OWNER_PREFIX,
    exclude_group_rows as exclude_group_rows,
    is_group_owner as is_group_owner,
)
from ..infra.host_bridge import host_session_source_fields
from .source_context import (
    PUBLIC_CHAT_TYPES, ChatScope, chat_scope_for, current_chat_scope, group_source_record, parse_source,
    resolve_chat_identity,
)

logger = logging.getLogger(__name__)

GROUP_FEATURES = ("short_term_shared", "long_term_memory", "allow_unmentioned_reply")
# Each managed platform's domain comes from a platform-stated fact: QQ's app id, Slack's workspace,
# Discord's guild. Without it a group id is only unique inside a domain we cannot see.
_MANAGED_PLATFORMS = {"qq": "qqbot", "qqbot": "qqbot", "slack": "slack", "discord": "discord"}
_GROUP_CONFIG_KEY = "group_context"

LONG_TERM_FEATURE = "long_term_memory"
# The one tool surface a switched-on trusted group opens in-turn: search only.
# Writes happen off-turn from confirmed delivery receipts.
# The tool gate, the registered schemas and the prompt policy all read this same set.
GROUP_TOOL_NAMES = frozenset({"sanae_mem_search"})


def _segment(value: Any) -> str:
    return quote(str(value or "").strip(), safe="")


def _platform(value: str) -> str:
    return _MANAGED_PLATFORMS.get(str(value or "").strip().lower(), "")


def _scope_chat_id(scope: ChatScope) -> str:
    """The group a scope belongs to: its parent channel for a real thread, the channel/chat
    otherwise, and the parent channel again when the thread is only the host's reply landing spot."""
    if scope.thread_id or scope.synthetic_reply_thread:
        return scope.parent_chat_id
    return scope.chat_id


def _base_key(scope: ChatScope) -> tuple[str, str] | None:
    """``(key, platform)`` for a verified group scene; None for anything else (private, unknown,
    unmanaged platform, or a missing domain/parent)."""
    if scope.visibility != "public":
        return None
    if str(scope.chat_type or "").strip().lower() not in PUBLIC_CHAT_TYPES:
        return None
    platform = _platform(scope.platform)
    chat_id = str(_scope_chat_id(scope) or "").strip()
    if not platform or not chat_id:
        return None
    if not str(scope.scope_id or "").strip():
        return None
    if (scope.thread_id or scope.synthetic_reply_thread) and not str(scope.parent_chat_id or "").strip():
        return None
    profile = str(scope.profile or "").strip() or "default"
    return (
        "/".join((_segment(profile), _segment(platform), _segment(scope.scope_id), _segment(chat_id))),
        platform,
    )


def group_scope_key(scope: ChatScope) -> str | None:
    """Settings scope for one group/channel; None when the domain is not trusted."""
    base = _base_key(scope)
    return base[0] if base else None


def conversation_scope_key(scope: ChatScope) -> str | None:
    """Exact group or real-thread scope: the group key plus ``/threads/<id>``.

    A thread the host synthesized for its own reply is not a conversation scope of its own: it
    resolves to the group it was opened in."""
    base = _base_key(scope)
    if base is None:
        return None
    if scope.thread_id and not scope.synthetic_reply_thread:
        return f"{base[0]}/threads/{_segment(scope.thread_id)}"
    return base[0]


def _configured(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def group_feature_enabled(
    config: Mapping[str, Any] | None, scope: ChatScope, feature: str,
) -> bool:
    """Resolve one group feature; per-group boolean wins, else defaults, else false."""
    if feature not in GROUP_FEATURES:
        return False
    key = group_scope_key(scope)
    if key is None:
        return False
    mapping = config.get(_GROUP_CONFIG_KEY) if isinstance(config, Mapping) else None
    if not isinstance(mapping, Mapping):
        return False
    overrides = mapping.get("overrides")
    if isinstance(overrides, Mapping):
        explicit = _configured((overrides.get(key) or {}).get(feature)) if isinstance(overrides.get(key), Mapping) else None
        if explicit is not None:
            return explicit
    defaults = mapping.get("defaults")
    default = _configured(defaults.get(feature)) if isinstance(defaults, Mapping) else None
    return bool(default)


@dataclass(frozen=True)
class GroupGrant:
    """What the current trusted runtime may do for one scene, resolved per call."""

    scope_key: str
    conversation_key: str
    shared_owner: str
    exact_owner: str
    write_owner: str
    read_owners: Tuple[str, ...]
    person_key: str
    source: Mapping[str, str]
    thread_visibility: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "read_owners", tuple(self.read_owners))
        object.__setattr__(self, "source", freeze_mapping(self.source))

    @property
    def shared_scope(self) -> bool:
        """True when this scene's material belongs to the whole group, not only one thread."""
        return self.write_owner == self.shared_owner

    @property
    def resolution_owners(self) -> Tuple[str, ...]:
        """Owners of promises already recorded here that this scene may fulfil or cancel.

        A plain group and a thread the host only synthesized for its reply own the shared
        scene. An ``inherited`` thread continues the promise it filed under its own exact key
        while its audience was still ``unknown``, so both owners stay resolvable there. A
        ``narrower`` or ``unknown`` thread may only touch its own exact one, which keeps the
        parent's shared promise readable but not writable.

        This is not a read grant and it never widens new material: :attr:`write_owner` still
        decides where a new event or a new promise goes.
        """
        if self.exact_owner == self.shared_owner:
            return (self.shared_owner,)
        if self.thread_visibility == "unknown":
            return (self.exact_owner,)
        if self.thread_visibility == "inherited":
            return tuple(sorted({self.shared_owner, self.exact_owner}))
        return (self.exact_owner,)


def member_impression_owner(grant: Optional[GroupGrant], owner: str = "") -> str:
    """The impression row of one member inside one scene: ``<group owner>#<person>``.

    The person label is Task 03's trusted ``person_key``; the private chat keeps its own row
    under the private owner, so the same person in two groups or in a private chat stays apart.
    """
    if grant is None or not grant.person_key:
        return ""
    return f"{owner or grant.write_owner}#{grant.person_key}"


def member_impression_read_owners(grant: Optional[GroupGrant]) -> Tuple[str, ...]:
    """Rows of *that same member* this scene may read, first the one it writes.

    Every owner this scene may already read maps to that same member's row, so the write owner's
    row comes first and the granted read owners follow, deduplicated. A thread that reads its
    parent also sees the parent group's row about that person, and an ``inherited`` thread still
    finds the exact row it wrote while its audience was ``unknown`` or ``narrower``. No owner
    outside ``grant.read_owners`` is added: another member, a sibling thread, a private chat or a
    disabled parent stays unreadable.
    """
    if grant is None or not grant.person_key:
        return ()
    owners = [member_impression_owner(grant, grant.write_owner)]
    for owner in grant.read_owners:
        row = member_impression_owner(grant, owner)
        if row and row not in owners:
            owners.append(row)
    return tuple(owners)


def _managed_scene(scope: Any) -> bool:
    if not isinstance(scope, ChatScope):
        return False
    if scope.visibility != "public":
        return False
    return str(scope.chat_type or "").strip().lower() in PUBLIC_CHAT_TYPES


def group_grant_for(
    scope: Any, config: Optional[Mapping[str, Any]], *, connection: Any = None,
) -> Optional[GroupGrant]:
    """Resolve one grant, or ``None`` when this scene may not use group long-term memory.

    The audience comes from the platform-stated scope only; ``config`` is the live plugin config
    of the current trusted runtime, never a copy frozen at enqueue time.
    """
    if not _managed_scene(scope):
        return None
    scope_key = group_scope_key(scope)
    conversation_key = conversation_scope_key(scope)
    if not scope_key or not conversation_key:
        return None
    if not group_feature_enabled(config, scope, LONG_TERM_FEATURE):
        return None
    shared_owner = GROUP_OWNER_PREFIX + scope_key
    exact_owner = GROUP_OWNER_PREFIX + conversation_key
    real_thread = bool(scope.thread_id) and not scope.synthetic_reply_thread
    inherited = real_thread and scope.thread_visibility == "inherited"
    write_owner = exact_owner if real_thread and not inherited else shared_owner
    # Only a thread whose platform stated an audience reads the parent's shared row: an
    # ``inherited`` thread is the whole group, and a ``narrower`` one was explicitly cut from it.
    # An ``unknown`` thread reads just its exact owner; the parent id alone is not a read grant.
    if not real_thread:
        read_owners = (shared_owner,)
    elif scope.thread_visibility == "unknown":
        read_owners = (exact_owner,)
    else:
        read_owners = tuple(sorted({shared_owner, exact_owner}))
    identity = resolve_chat_identity(scope, config, connection=connection)
    return GroupGrant(
        scope_key=scope_key,
        conversation_key=conversation_key,
        shared_owner=shared_owner,
        exact_owner=exact_owner,
        write_owner=write_owner,
        read_owners=read_owners,
        person_key=identity.person_key,
        source=group_source_record(scope) or {},
        thread_visibility=str(scope.thread_visibility or ""),
    )


def current_group_grant(
    config: Optional[Mapping[str, Any]], scope: Any = None, *, connection: Any = None,
) -> Optional[GroupGrant]:
    """Grant for the scene of *this* turn; ``scope`` may be the one the caller already resolved."""
    if scope is None:
        scope = current_chat_scope()
    return group_grant_for(scope, config, connection=connection)


def is_managed_group_scene(scope: Any) -> bool:
    """True for a public scene whose group key is provable, enabled or not.

    The provider uses this to tell "this turn is a group scene and the switch is off" (no private
    read at all) from "this provider has no group wiring" (a bare storage caller).
    """
    return _managed_scene(scope) and group_scope_key(scope) is not None


def group_write_owner(grant: Optional[GroupGrant]) -> str:
    return grant.write_owner if grant else ""


def _stored_group_scope(record: Any) -> Optional[ChatScope]:
    """Rebuild the scene a stored group row was written in, from its own source JSON only."""
    if not isinstance(record, dict):
        return None
    platform = str(record.get("platform") or "")
    chat_type = str(record.get("chat_type") or "")
    if not platform or not chat_type:
        # No stated scene: the switch cannot be re-resolved, so the row stays untouched.
        return None
    return ChatScope(
        "public", platform,
        chat_type=chat_type,
        chat_id=str(record.get("chat_id") or ""),
        thread_id=str(record.get("thread_id") or ""),
        scope_id=str(record.get("scope_id") or ""),
        parent_chat_id=str(record.get("parent_chat_id") or ""),
        thread_visibility=str(record.get("thread_visibility") or "unknown"),
        profile=str(record.get("profile") or "default"),
        synthetic_reply_thread=str(record.get("synthetic_reply_thread") or "") == "true",
    )


def _shared_aftertaste_audience(scene: ChatScope) -> bool:
    if scene.synthetic_reply_thread:
        return True
    if scene.thread_id or scene.chat_type == "thread":
        return bool(scene.thread_id and scene.thread_visibility == "inherited")
    return scene.thread_visibility != "narrower"


def group_aftertaste_audience_is_shared(source: object) -> bool:
    scene = _stored_group_scope(parse_source(source))
    return scene is not None and _shared_aftertaste_audience(scene)


def stored_group_audience_is_shared(source: str, config: Mapping[str, Any] | None) -> bool:
    scene = _stored_group_scope(parse_source(source))
    return (
        scene is not None and _shared_aftertaste_audience(scene)
        and group_feature_enabled(config, scene, LONG_TERM_FEATURE)
    )


def enabled_group_owners(
    config: Optional[Mapping[str, Any]], scope_key: str = "", *, connection: Any = None,
) -> Tuple[str, ...]:
    """Group owners the current trusted config still lets background work maintain.

    Candidates come from the group rows already stored in this database (their owner plus the
    scene facts in their source column). Each candidate is then re-resolved through the same
    ``group_scope_key`` + ``group_feature_enabled`` used by the turn, so a global default, an
    inherited thread and a per-group override all follow the current HOME's config. A disabled
    group yields no owner and its rows are neither updated nor deleted; no registry table exists
    and no second precedence parser is written here.
    """
    if not isinstance(config, Mapping) or connection is None:
        return ()
    try:
        rows = connection.execute(
            "SELECT DISTINCT owner_key, source_context FROM events "
            "WHERE owner_key LIKE ?", (GROUP_OWNER_PREFIX + "%",),
        ).fetchall()
    except sqlite3.Error as exc:
        logger.warning(
            "sanae_mem: enabled_group_owners query failed (%s: %s)",
            type(exc).__name__,
            exc,
        )
        return ()
    owners = set()
    for row in rows:
        owner = str(row[0] or "")
        if not owner:
            continue
        scope = _stored_group_scope(parse_source(row[1]))
        if scope is None:
            continue
        key = group_scope_key(scope)
        if not key or (scope_key and key != scope_key):
            continue
        if not group_feature_enabled(config, scope, LONG_TERM_FEATURE):
            continue
        allowed = {GROUP_OWNER_PREFIX + key}
        conversation = conversation_scope_key(scope)
        if conversation:
            allowed.add(GROUP_OWNER_PREFIX + conversation)
        if owner in allowed:
            owners.add(owner)
    return tuple(sorted(owners))


class ViveMindGroupContextPolicy:
    """Answer the host's shared-vs-per-member short-term context question.

    ``True`` shares the group/thread history, ``False`` keeps member history, and
    ``None`` declines platforms/scenes the plugin does not govern.
    """

    def __init__(self, config_getter):
        self._config_getter = config_getter

    def __call__(self, source: Any, *, profile: str | None = None) -> bool | None:
        scope = chat_scope_for(host_session_source_fields(source, profile))
        if scope.visibility != "public" or not _platform(scope.platform):
            return None
        key = group_scope_key(scope)
        if key is None:
            # A group on a managed platform whose domain/parent we cannot verify: isolate members
            # rather than fall back to a shared default we cannot scope.
            return False
        config = self._config_getter()
        return group_feature_enabled(config if isinstance(config, Mapping) else {}, scope, "short_term_shared")


FEATURE = "allow_unmentioned_reply"
INTERVAL_KEY = "unmentioned_interval_seconds"
DEFAULT_INTERVAL_SECONDS = 30.0


def _interval(value: Any) -> float:
    """A finite non-negative number of seconds; anything else takes the default."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_INTERVAL_SECONDS
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        return DEFAULT_INTERVAL_SECONDS
    return seconds


def unmentioned_interval_seconds(config: Mapping[str, Any] | None, scope: Any) -> float:
    """This group's non-addressed start interval: per-group value, else the default, else 30s."""
    key = group_scope_key(scope)
    mapping = config.get(_GROUP_CONFIG_KEY) if isinstance(config, Mapping) else None
    if key is None or not isinstance(mapping, Mapping):
        return DEFAULT_INTERVAL_SECONDS
    overrides = mapping.get("overrides")
    if isinstance(overrides, Mapping):
        group = overrides.get(key)
        if isinstance(group, Mapping) and INTERVAL_KEY in group:
            return _interval(group.get(INTERVAL_KEY))
    defaults = mapping.get("defaults")
    if isinstance(defaults, Mapping) and INTERVAL_KEY in defaults:
        return _interval(defaults.get(INTERVAL_KEY))
    return DEFAULT_INTERVAL_SECONDS


class ViveMindGroupReplyPolicy:
    """Answer the host's managed-group participation question for one verified group scene.

    ``None`` declines platforms/scenes the plugin does not govern, so the host keeps its own
    mention rule there.
    """

    def __init__(self, config_getter, decision_factory):
        self._config_getter = config_getter
        self._decision_factory = decision_factory

    def __call__(self, source: Any, *, profile: str | None = None) -> Any:
        scope = chat_scope_for(host_session_source_fields(source, profile))
        if scope.visibility != "public" or not _platform(scope.platform):
            return None
        group_key = group_scope_key(scope)
        conversation_key = conversation_scope_key(scope)
        if group_key is None or conversation_key is None:
            return None
        config = self._config_getter()
        config = config if isinstance(config, Mapping) else {}
        return self._decision_factory(
            group_key=group_key,
            conversation_key=conversation_key,
            allow_unmentioned_reply=group_feature_enabled(config, scope, FEATURE),
            unmentioned_interval_seconds=unmentioned_interval_seconds(config, scope),
        )
