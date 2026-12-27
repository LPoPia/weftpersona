from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, cast

from .governance.turn_authority import (
    delegated_turn,
    integration_owner,
    source_plugin_turn_authority,
)
from .infra.host_bridge import CronExecutionIdentity, get_hermes_home
from .infra.source_descriptors import REPLY_RECEIPT_RECORDERS, record_plugin_reply


def _current_cron(ctx: Any) -> CronExecutionIdentity | None:
    fn = getattr(ctx, "current_cron_execution", None)
    return cast(CronExecutionIdentity | None, fn() if callable(fn) else None)


class _SourcePluginClient:
    def __init__(
        self,
        ctx: Any,
        provider: Any,
        home: Path,
        *,
        plugin_id: str,
        is_active: Callable[[], bool],
        wake_watch: Any = None,
    ) -> None:
        self._ctx = ctx
        self._plugin_id = plugin_id
        # A wake may share an active chat session. Its source data has separate authority.
        self._wake_only = provider is None
        if provider is None:
            if wake_watch is None:
                raise ValueError("source plugin integration requires an active turn")
            provider = wake_watch.reader
        self._provider = provider
        self._wake_watch = wake_watch
        self._reader = wake_watch.reader if wake_watch is not None else provider
        self._home = home
        self._session_id = self._reader.session_id
        self._registered = is_active
        self._cron = _current_cron(ctx)

    def _is_active(self) -> bool:
        return (
            self._registered()
            and self._reader.home.resolve() == self._home
            and self._reader.session_id == self._session_id
        )

    def _owner(self, *, allow_cron=False, write=False, source_access=False):
        if self._wake_only and not source_access:
            return None
        if not self._is_active():
            return None
        wake = self._wake_watch if source_access else None
        current_cron = _current_cron(self._ctx)
        owner = integration_owner(
            wake.reader if wake else self._provider,
            home=self._home,
            cron=self._cron,
            current_cron=current_cron,
            allow_cron=allow_cron,
            write=write,
            source_access=source_access,
        )
        if wake and (
            not wake.reader.is_active_session(wake.session_id) or owner != wake.owner
        ):
            return None
        return owner

    def turn_authority(
        self, *, session_id: str = "", task_id: str = ""
    ) -> dict[str, Any] | None:
        if not self._is_active():
            return {
                "authorized": False,
                "scene": "restricted_public",
                "owner_turn": False,
                "capabilities": [],
            }
        return source_plugin_turn_authority(
            self._provider,
            home=self._home,
            session_id=session_id,
            task_id=task_id,
            cron=self._cron,
            current_cron=_current_cron(self._ctx),
            wake_only=self._wake_only,
        )

    def known_meme_terms(self, parts: list[str]) -> list[str]:
        return (
            self._provider.memes.known_meme_terms(parts)
            if self._owner(allow_cron=True) is not None
            else []
        )

    def public_meme_senses(self, parts: list[str]) -> list[dict[str, Any]]:
        if not self._owner(allow_cron=True):
            return []
        return self._provider.memes.public_meme_senses(parts)

    @staticmethod
    def public_interest() -> tuple[str, int]:
        return (
            "Use only supplied preferences to estimate interest, otherwise estimate potential "
            "interest from the public topic. Never infer private tastes. "
            "Score candidates 0-100 (heuristic, not a calibrated probability) and explain why.",
            10,
        )

    def confirm_public_sense(self, sense: Mapping[str, Any], occurrence: str) -> bool:
        from .domains.memes import confirm_public_sense

        return confirm_public_sense(sense, self.public_meme_senses([occurrence]))

    def meme_context_for_public_material(
        self, parts: list[str], *, public_only: bool = False
    ) -> str:
        if not self._owner(allow_cron=public_only):
            return ""
        return self._provider.memes.meme_context_for_public_material(
            list(parts),
            public_only=public_only,
        )

    def record_accepted_reply(
        self, *, receipt_id, at, text, visibility, accepted, test_reply=False
    ) -> bool:
        if self._plugin_id not in REPLY_RECEIPT_RECORDERS:
            return False
        owner = self._owner(allow_cron=True, write=True)
        if (
            not owner
            or accepted is not True
            or test_reply
            or not isinstance(receipt_id, str)
            or not receipt_id.strip()
            or type(at) not in (int, float)
            or not math.isfinite(at)
            or at <= 0
            or not isinstance(text, str)
            or not text.strip()
            or visibility not in ("private", "public")
        ):
            return False
        with self._provider.sqlite.transaction() as conn:
            return record_plugin_reply(
                conn,
                plugin_id=self._plugin_id,
                owner=owner,
                receipt_id=receipt_id,
                at=at,
                text=text,
                visibility=visibility,
            )

    def record_source_read(
        self,
        payload: Mapping[str, Any],
        *,
        receipt: str,
        turn_id: str,
        channel: str,
        shared_object_id: str = "",
        public_excerpt: str = "",
        verification: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Accept a registered reader's completed delivery, never a background archive."""
        from sanae_mem.source_reads import record_source_read

        owner = self._owner(allow_cron=True, write=True, source_access=True)
        if owner is None or not isinstance(payload, Mapping):
            return {"ok": False, "reason": "untrusted_intake_route"}
        if channel in ("private_chat", "personal_cron", "public_autonomous_browse"):
            if self._reader.agent_context == "cron":
                if channel == "private_chat" or (
                    owner and channel == "public_autonomous_browse"
                ):
                    return {"ok": False, "reason": "untrusted_intake_route"}
                channel = "personal_cron" if owner else "public_autonomous_browse"
            elif channel != "private_chat":
                return {"ok": False, "reason": "untrusted_intake_route"}
        return record_source_read(
            self._reader,
            {"source_plugin": self._plugin_id, **payload},
            shared_object_id=shared_object_id,
            public_excerpt=public_excerpt,
            verification=verification,
            plugin=self._plugin_id,
            receipt=receipt,
            turn_id=turn_id,
            channel=channel,
            owner_key=owner,
            is_active=self._is_active,
        ).to_dict()

    def lookup_source_material(
        self,
        platform: str,
        source_object_id: str,
        *,
        store_kind: str = "material",
        segment_id: str | None = None,
    ) -> dict[str, Any] | None:
        owner = self._owner(allow_cron=True, source_access=True)
        if owner is None:
            return None
        from .source_queries import lookup_source_material

        result = lookup_source_material(
            self._reader,
            platform,
            source_object_id,
            store_kind=store_kind,
            segment_id=segment_id,
            plugin=self._plugin_id,
            owner_key=owner,
        )
        return result if self._is_active() else None

    def get_source_detail(
        self, store_kind: str, target_id: int
    ) -> dict[str, Any] | None:
        owner = self._owner(allow_cron=True, source_access=True)
        if owner is None:
            return None
        from .source_queries import get_source_detail

        result = get_source_detail(
            self._reader,
            store_kind,
            target_id,
            plugin=self._plugin_id,
            owner_key=owner,
        )
        return result if self._is_active() else None

    def ingest_source_material(
        self,
        payload: Any,
        *,
        create_memory_event: bool = False,
        importance: float | None = None,
    ) -> dict[str, Any]:
        wake = self._wake_watch
        owner = self._owner(allow_cron=True, write=True, source_access=True)
        if owner is None or (wake and create_memory_event):
            return {"ok": False, "reason": "untrusted_intake_route"}
        target = wake.writer() if wake else self._provider
        from .source_intake import ingest_source_material as _ingest_material

        verdict = _ingest_material(
            target,
            payload,
            create_memory_event=create_memory_event,
            importance=importance,
            authorized_source_plugin=self._plugin_id,
            owner_key=owner,
            is_active=self._is_active,
            allow_private_wake_archive=bool(wake and owner),
            allow_public_browse_archive=bool(wake and not owner),
        )
        return verdict.to_dict()


class _SourceIntakeContext(Protocol):
    @property
    def plugin_id(self) -> str: ...

    def has_plugin(self, plugin_id: str) -> bool: ...

    def on_unload(self, callback: Callable[[], Any]) -> Any: ...


class SourceIntakeBadge:
    """Restricted, revocable archive-only intake badge for any host-registered external plugin."""

    def __init__(
        self,
        *,
        plugin_id: str,
        home: Path,
        is_active: Callable[[], bool],
    ) -> None:
        self._plugin_id = plugin_id
        self._home = home
        self._is_active = is_active

    @property
    def plugin_id(self) -> str:
        return self._plugin_id

    @property
    def active(self) -> bool:
        return bool(self._is_active())

    def submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not (
            self.active
            and get_hermes_home().resolve() == self._home
            and not delegated_turn()
        ):
            return {"ok": False, "reason": "untrusted_intake_route"}
        from .source_intake import ingest_trusted_plugin_material

        return ingest_trusted_plugin_material(
            payload,
            plugin_id=self.plugin_id,
            hermes_home_path=self._home,
            is_active=self._is_active,
        )

    def __call__(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.submit(payload)


def register_source_intake(ctx: _SourceIntakeContext) -> SourceIntakeBadge:
    """Issue the standard restricted archive-only intake badge to any external host plugin.

    Any external plugin (independent of platform) can claim this single fixed-role
    badge during ``register(ctx)``. The badge pins ``ctx.plugin_id`` and the active
    ``HERMES_HOME``, revokes automatically on ``ctx.on_unload``, and may only archive
    raw or preliminary external materials into ``source_materials``.
    """
    plugin_id = str(ctx.plugin_id or "").strip()
    if not plugin_id or plugin_id == "sanae_mem":
        raise PermissionError("source intake requires an external plugin context")
    home = get_hermes_home().resolve()
    revoked = False

    def _revoke() -> None:
        nonlocal revoked
        revoked = True

    unload_reg = ctx.on_unload(_revoke)

    def _is_active() -> bool:
        if revoked:
            return False
        if unload_reg is not None and not unload_reg.active:
            return False
        return get_hermes_home().resolve() == home and bool(ctx.has_plugin(plugin_id))

    return SourceIntakeBadge(plugin_id=plugin_id, home=home, is_active=_is_active)


class _TurnAuthorityFn(Protocol):
    def __call__(
        self, session_id: str = "", task_id: str = ""
    ) -> dict[str, Any] | None: ...


class SourcePluginBinder(Protocol):
    for_session: Callable[[str], _SourcePluginClient | None]
    turn_authority: _TurnAuthorityFn
    submit_background_material: SourceIntakeBadge

    def __call__(self, provider: Any) -> _SourcePluginClient: ...


def register_source_plugin(
    ctx: Any, resolve_provider: Callable[[str], Any] | None = None
) -> SourcePluginBinder:
    """Issue a platform-agnostic source-plugin binder for any external host plugin.

    Call from the source plugin's ``register(ctx)``. Any external host plugin with
    a non-empty ``ctx.plugin_id != "sanae_mem"`` receives a revocable binder that
    binds ``bind(provider)`` and ``for_session(session_id)`` to the active
    ``HERMES_HOME`` and verifies the live route before each operation.
    """
    plugin_id = str(getattr(ctx, "plugin_id", "") or "").strip()
    if not plugin_id or plugin_id == "sanae_mem":
        raise PermissionError(
            "source plugin integration requires an external plugin context"
        )
    has_plugin = getattr(ctx, "has_plugin", None)
    if not callable(has_plugin):
        raise PermissionError(
            "source plugin integration requires a host plugin context"
        )
    from sanae_mem.governance.runtime_registry import (
        resolve_active_provider,
        resolve_wake_watch_writer,
    )

    home = get_hermes_home().resolve()
    if resolve_provider is None:

        def _default_resolver(session_id: str) -> Any:
            return resolve_active_provider(home, session_id)

        resolver: Callable[[str], Any] = _default_resolver
    else:
        resolver = resolve_provider

    revoked = False
    unload_reg: Any = None

    def _is_active() -> bool:
        if revoked:
            return False
        if unload_reg is not None and not unload_reg.active:
            return False
        if get_hermes_home().resolve() != home:
            return False
        return bool(has_plugin(plugin_id))

    def _revoke() -> None:
        nonlocal revoked
        revoked = True

    on_unload = getattr(ctx, "on_unload", None)
    if not callable(on_unload):
        raise PermissionError(
            "source plugin integration requires a host plugin context"
        )
    unload_reg = on_unload(_revoke)

    def bind(provider: Any) -> _SourcePluginClient:
        return _SourcePluginClient(
            ctx,
            provider,
            home,
            plugin_id=plugin_id,
            is_active=_is_active,
        )

    def for_session(session_id: object) -> _SourcePluginClient | None:
        if not _is_active() or not isinstance(session_id, str) or not session_id:
            return None
        provider = resolver(session_id)
        if provider is not None and not provider.is_active_session(session_id):
            return None
        wake_watch = resolve_wake_watch_writer(home, session_id)
        if provider is None and wake_watch is None:
            return None
        return _SourcePluginClient(
            ctx,
            provider,
            home,
            plugin_id=plugin_id,
            is_active=_is_active,
            wake_watch=wake_watch,
        )

    def resolve_turn_authority(
        session_id: str = "", task_id: str = ""
    ) -> dict[str, Any] | None:
        if not _is_active():
            return {
                "authorized": False,
                "scene": "restricted_public",
                "owner_turn": False,
                "capabilities": [],
            }
        binding = (
            for_session(session_id)
            if isinstance(session_id, str) and session_id
            else None
        )
        if binding is not None:
            return binding.turn_authority(session_id=session_id, task_id=task_id)
        return source_plugin_turn_authority(
            None,
            home=home,
            session_id=session_id if isinstance(session_id, str) else "",
            task_id=task_id if isinstance(task_id, str) else "",
        )

    binder = cast(Any, bind)
    binder.for_session = for_session
    binder.turn_authority = resolve_turn_authority
    binder.submit_background_material = SourceIntakeBadge(
        plugin_id=plugin_id,
        home=home,
        is_active=_is_active,
    )

    return cast(SourcePluginBinder, bind)
