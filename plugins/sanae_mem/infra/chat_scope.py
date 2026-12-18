"""Raw conversation scope derived from the trusted host turn or admission facts."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, NamedTuple, Optional

from .host_bridge import (
    chat_fields_restricted,
    current_chat_fields,
    host_chat_fields,
)

PRIVATE_CHAT_TYPES = frozenset({"dm", "private", "direct"})
# Platform-stated multi-person scenes (Task 01). A group-context scope must be one of these.
PUBLIC_CHAT_TYPES = frozenset({"group", "channel", "thread", "guild", "public"})


def _owner_key(platform: Any, **identity: Any) -> str:
    primary = str(identity.get("user_id") or "").strip()
    alternate = str(identity.get("user_id_alt") or "").strip()
    participant = alternate or primary
    if not participant:
        return ""
    label = f"{str(platform or '').strip()}:{participant}"
    # A caller that knows the platform scope (Slack workspace, …) gets that scope in the namespace:
    # the same participant ID in another scope is a different person, never the same owner.
    scope = str(identity.get("scope_id") or "").strip()
    if scope:
        label = f"{label}:{scope}"
    return hashlib.sha256(label.encode("utf-8")).hexdigest()[:16]


class ChatScope(NamedTuple):
    visibility: str
    platform: str = ""
    actor: str = ""
    actor_alt: str = ""
    message_id: str = ""
    chat_type: str = ""
    chat_id: str = ""
    thread_id: str = ""
    session_id: str = ""
    session_key: str = ""
    # Platform facts carried alongside the scene (appended: positional callers keep working).
    scope_id: str = ""
    parent_chat_id: str = ""
    reply_to_message_id: str = ""
    occurred_at: str = ""
    inbound_coverage: str = "unknown"
    is_bot: Optional[bool] = None
    thread_visibility: str = "unknown"
    profile: str = ""
    # The thread id is where the host's REPLY lands, not an inbound thread (no thread scope).
    synthetic_reply_thread: bool = False

    @property
    def owner(self) -> str:
        if self.visibility != "private":
            return ""
        # Keep the historical QQ owner namespace (Task 03's added facts contract). The account
        # resolver applies the app scope when granting a configured/bound anchor.
        scope = self.scope_id if self.platform == "slack" else ""
        return _owner_key(
            self.platform,
            user_id=self.actor,
            user_id_alt=self.actor_alt,
            scope_id=scope,
        )


def _visibility(value: object) -> str:
    text = str(value or "").strip().lower()
    return text if text in {"narrower", "inherited"} else "unknown"


def chat_scope_for(
    envelope: object | None, *, require_session_key: bool = True
) -> ChatScope:
    """Resolve a ChatScope from one trusted turn envelope.

    The scene comes from the envelope's platform-stated ``chat_type``; the id prefix is never a
    substitute. Facts travel on every non-isolated scope (speaker, address, time, thread visibility)
    while ``owner`` stays limited to a private scene.
    """
    if envelope is None:
        return ChatScope("unknown")
    fields = host_chat_fields(envelope)
    return _chat_scope(
        partial(getattr, fields),
        require_session_key=require_session_key,
        restricted=chat_fields_restricted(fields),
    )


def chat_scope_from_source(source: object, profile: str | None = None) -> ChatScope:
    """Read admission facts without accepting a session key or delegation from the source."""
    get = source.get if isinstance(source, Mapping) else partial(getattr, source)
    return _chat_scope(
        get,
        admission=True,
        profile=profile,
        restricted=bool(str(get("restricted_audience", "") or "").strip()),
    )


def _chat_scope(
    get: Callable[[str, Any], Any],
    *,
    restricted: bool,
    admission: bool = False,
    profile: str | None = None,
    require_session_key: bool = True,
) -> ChatScope:
    def text(key: str, *, trim: bool = True) -> str:
        value = str(get(key, "") or "")
        return value.strip() if trim else value

    raw_platform = get("platform", "")
    if admission:
        raw_platform = getattr(raw_platform, "value", raw_platform)
    platform = str(raw_platform or "").strip().lower()
    if restricted and not admission:
        return ChatScope("unknown", platform)
    chat_id = text("chat_id")
    scene = text("scene_chat_type") if admission else ""
    chat_type = (scene or text("chat_type")).lower()
    bot = get("is_bot", None)
    is_bot = bot if isinstance(bot, bool) else None
    if restricted:
        # The sleep observer still needs the physical scene while ownership stays unknown.
        return ChatScope("unknown", platform, chat_type=chat_type, is_bot=is_bot)

    if not (chat_type or chat_id) and (
        platform or ("" if admission else text("source").lower())
    ) in {"cli", "tui", "desktop", "cron"}:
        return ChatScope("local", platform)

    actor = text("user_id" if admission else "sender_id")
    alternate = text("user_id_alt" if admission else "sender_id_alt")
    session_key = "" if admission else text("session_key")
    scope_id = text("scope_id")
    visibility = "unknown"
    if chat_type in PUBLIC_CHAT_TYPES:
        visibility = "public"
    elif (
        (chat_type in PRIVATE_CHAT_TYPES or chat_type == "c2c")
        and platform
        and chat_id
        and (actor or alternate)
        and (admission or session_key or not require_session_key)
    ):
        if not actor:
            actor, alternate = alternate, ""
        # Slack's user IDs are scoped to a workspace.
        if platform != "slack" or scope_id:
            visibility = "private"

    return ChatScope(
        visibility,
        platform,
        actor,
        alternate,
        text("message_id", trim=admission),
        chat_type,
        chat_id,
        session_key=session_key,
        scope_id=scope_id,
        parent_chat_id=text("parent_chat_id"),
        reply_to_message_id=text("reply_to_message_id"),
        occurred_at=text("occurred_at"),
        inbound_coverage=text("inbound_coverage") or "unknown",
        is_bot=is_bot,
        thread_visibility=_visibility(get("thread_visibility", "")),
        profile=str(profile or text("profile")).strip(),
        thread_id=text("thread_id", trim=admission),
        session_id="" if admission else text("session_id", trim=False),
        synthetic_reply_thread=get("synthetic_reply_thread", False) is True,
    )


def current_chat_scope() -> ChatScope:
    """Resolve identity from the trusted host envelope, never ambient environment."""
    return chat_scope_for(current_chat_fields())


def scope_from_source_facts(source: object) -> ChatScope:
    if not isinstance(source, dict):
        return ChatScope("unknown")
    return chat_scope_from_source(source)


def in_public_interaction() -> bool:
    """Unknown messaging contexts have the same restrictions as public chats."""
    return current_chat_scope().visibility in {"public", "unknown"}


def is_system_turn(session_id: str) -> bool:
    return str(session_id or "").startswith("cron")
