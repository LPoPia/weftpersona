from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from threading import RLock
from typing import Any, Protocol, cast

from .governance.source_context import current_chat_scope
from .governance.turn_authority import (
    SOURCE_VIDEO_TOOLSET,
    delegated_turn,
    integration_owner,
    source_plugin_turn_authority,
    verified_cron_session,
)
from .infra.host_bridge import CronExecutionIdentity, get_hermes_home
from .infra.source_descriptors import REPLY_RECEIPT_RECORDERS, record_plugin_reply
from .runtime.schemas import VIDEO_DETAIL_SCHEMA

_VIDEO_DETAIL_LOCK = RLock()
_VIDEO_DETAIL_TOKENS = itertools.count(1)
_VIDEO_DETAIL_ACTIVE: dict[tuple[Path, int], tuple[int, Any]] = {}
_VIDEO_DETAIL_STANDBY: dict[
    tuple[Path, int], list[tuple[int, Callable[[], bool], Callable[[], Any]]]
] = {}


def _always_enabled() -> bool:
    return True


def _current_cron(ctx: Any) -> CronExecutionIdentity | None:
    fn = getattr(ctx, "current_cron_execution", None)
    return cast(CronExecutionIdentity | None, fn() if callable(fn) else None)


def _verified_watch_receipt(observation: object, receipt: object) -> str:
    if receipt is None and isinstance(observation, dict):
        receipt = observation.get("_watch_receipt")
    return (
        receipt
        if isinstance(receipt, str) and re.fullmatch(r"[0-9a-f]{32}", receipt)
        else ""
    )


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
        # A wake may share an active chat session. Its watch data has separate authority.
        self._watch_only = provider is None
        if provider is None:
            if wake_watch is None:
                raise ValueError("source plugin integration requires an active turn")
            provider = wake_watch.reader
        self._provider = provider
        self._wake_watch = wake_watch
        self._watch_reader = wake_watch.reader if wake_watch is not None else provider
        self._home = home
        self._is_active = is_active
        self._cron = _current_cron(ctx)

    def _owner(self, *, allow_cron=False, write=False, video_watch=False):
        if self._watch_only and not video_watch:
            return None
        if not self._is_active():
            return None
        wake = self._wake_watch if video_watch else None
        current_cron = _current_cron(self._ctx)
        owner = integration_owner(
            wake.reader if wake else self._provider,
            home=self._home,
            cron=self._cron,
            current_cron=current_cron,
            allow_cron=allow_cron,
            write=write,
            video_watch=video_watch,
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
            watch_only=self._watch_only,
        )

    def record_video_watch(
        self,
        observation: Mapping[str, Any],
        *,
        delivered: bool = True,
        public: bool | None = None,
        settled: bool = True,
        platform: str = "",
        source_object_id: str | None = None,
        cid: str | None = None,
        _watch_receipt: str | None = None,
        reused_video_watch: Any = None,
        review_public_excerpt: Callable[[str], bool] | None = None,
    ) -> bool:
        receipt = _verified_watch_receipt(observation, _watch_receipt)
        if (
            delivered is not True
            or settled is not True
            or not receipt
            or not isinstance(observation, Mapping)
            or (public is not None and not isinstance(public, bool))
        ):
            return False
        canonical = dict(observation)
        privacy_scope = canonical.get("privacy_scope")
        if (
            (
                privacy_scope in {"private", "restricted"}
                and (public is True or canonical.get("public") is True)
            )
            or (public is True and canonical.get("public") is False)
            or (privacy_scope == "public" and canonical.get("public") is False)
        ):
            return False
        if public is False or privacy_scope in {"private", "restricted"}:
            public_observation = False
        elif public is True:
            public_observation = True
        else:
            public_observation = (
                privacy_scope == "public" or canonical.get("public") is True
            )
        if public_observation is True:
            for candidate_reused in (
                reused_video_watch,
                canonical.get("reused_video_watch"),
            ):
                if isinstance(candidate_reused, Mapping):
                    reused_source = candidate_reused.get("source_context")
                    if (
                        isinstance(reused_source, Mapping)
                        and reused_source.get("visibility") != "public"
                    ):
                        return False
        owner = self._owner(allow_cron=True, write=True, video_watch=True)
        if owner is None:
            return False
        resolved_platform = (
            str(platform or canonical.get("platform") or "").strip().lower()
        )
        canonical.update(
            platform=resolved_platform,
            source_object_id=source_object_id
            or canonical.get("source_object_id")
            or canonical.get("bvid"),
            cid=canonical.get("cid") if cid is None else cid,
            _watch_receipt=receipt,
        )
        if reused_video_watch is not None:
            canonical["reused_video_watch"] = reused_video_watch
        wake_watch = self._wake_watch
        reader = self._watch_reader
        recorded = False
        try:
            recorded = reader.video_memory.record_video_watch(
                canonical,
                owner_key=owner,
                public_observation=public_observation,
                review_public_excerpt=review_public_excerpt,
                write_memory=(lambda: wake_watch.writer().video_memory)
                if wake_watch
                else None,
            )
            return recorded
        finally:
            # A public watch has an empty owner and cannot clear a private wake failure.
            if self._cron is not None and owner:
                reader.status_store.write_maintenance(
                    "wake_video_watch",
                    ok=recorded,
                    stage="record",
                    error="" if recorded else "watch_write_failed",
                    track_recovery=True,
                    transport=True,
                )

    def get_public_video_watch(self, source_object_id: str) -> str:
        owner = self._owner(allow_cron=True, video_watch=True)
        return (
            self._watch_reader.video_memory.get_public_video_watch(
                source_object_id, owner_key=owner
            )
            if owner is not None
            else ""
        )

    def lookup_video_watch(
        self, platform: str, source_object_id: str, *, cid: str | None = None
    ) -> dict[str, Any] | None:
        owner = self._owner(allow_cron=True, video_watch=True)
        if owner is None:
            return None
        result = self._watch_reader.video_memory.lookup_video_watch(
            platform,
            source_object_id,
            owner_key=owner,
            cid=cid,
        )
        if not isinstance(result, Mapping):
            return None
        source_context = result.get("source_context")
        if (
            not isinstance(source_context, Mapping)
            or source_context.get("visibility") != "public"
        ):
            return None
        return dict(result)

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

    def ingest_source_material(
        self,
        payload: Any,
        *,
        create_memory_event: bool = False,
        importance: float | None = None,
    ) -> dict[str, Any]:
        target = self._provider
        allow_wake_archive = False
        allow_public_browse_archive = False
        owner = None if self._watch_only else self._owner(allow_cron=True, write=True)
        if owner is None and self._wake_watch is not None and not create_memory_event:
            wake_owner = self._owner(allow_cron=True, write=True, video_watch=True)
            if wake_owner is not None:
                target = self._wake_watch.writer()
                if wake_owner:
                    owner = wake_owner
                    allow_wake_archive = True
                else:
                    owner = ""
                    allow_public_browse_archive = True
        if owner is None or (not owner and not allow_public_browse_archive):
            return {"ok": False, "reason": "untrusted_intake_route"}
        from .source_intake import ingest_source_material as _ingest_material

        verdict = _ingest_material(
            target,
            payload,
            create_memory_event=create_memory_event,
            importance=importance,
            authorized_source_plugin=self._plugin_id,
            allow_private_wake_archive=allow_wake_archive,
            allow_public_browse_archive=allow_public_browse_archive,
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
        return bool(ctx.has_plugin(plugin_id))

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
    manager_scope = (home, id(getattr(ctx, "_manager", None)))
    if resolve_provider is None:

        def _default_resolver(session_id: str) -> Any:
            return resolve_active_provider(home, session_id)

        resolver: Callable[[str], Any] = _default_resolver
    else:
        resolver = resolve_provider

    revoked = False
    token = next(_VIDEO_DETAIL_TOKENS)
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
        with _VIDEO_DETAIL_LOCK:
            standby = _VIDEO_DETAIL_STANDBY.get(manager_scope, [])
            standby[:] = [item for item in standby if item[0] != token]
            if not standby:
                _VIDEO_DETAIL_STANDBY.pop(manager_scope, None)
            active = _VIDEO_DETAIL_ACTIVE.get(manager_scope)
            if active is not None and active[0] == token:
                _VIDEO_DETAIL_ACTIVE.pop(manager_scope, None)
            current = _VIDEO_DETAIL_ACTIVE.get(manager_scope)
            if current is None or not current[1].active:
                _VIDEO_DETAIL_ACTIVE.pop(manager_scope, None)
                for next_token, next_active, next_register in list(standby):
                    if next_active():
                        next_reg = next_register()
                        if next_reg is not None and next_reg.active:
                            _VIDEO_DETAIL_ACTIVE[manager_scope] = (next_token, next_reg)
                            break

    on_unload = getattr(ctx, "on_unload", None)
    unload_reg = on_unload(_revoke) if callable(on_unload) else None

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

    def available() -> bool:
        return bool(_is_active() and not delegated_turn())

    def handle(args: dict[str, Any], *, session_id: str = "") -> str:
        # Foreground chat binds by its private scope; a private wake has no chat scope
        # and binds by the verified cron envelope (owner checked in integration_owner).
        scope = current_chat_scope()
        active_session = scope.session_id or session_id or verified_cron_session()
        if (
            available()
            and active_session
            and (not session_id or session_id == active_session)
        ):
            client = for_session(active_session)
            owner = (
                client._owner(allow_cron=True, write=False, video_watch=True)
                if client is not None
                else None
            )
            if client is not None and owner:
                return json.dumps(
                    {
                        "ok": True,
                        "result": client._provider.video_memory.tool_video_detail(
                            args, owner_key=owner
                        ),
                    },
                    ensure_ascii=False,
                )
        return json.dumps(
            {"ok": False, "error": "video detail requires a verified private session"}
        )

    register_tool = getattr(ctx, "register_tool", None)
    if callable(register_tool):

        def _register_video_detail() -> Any:
            return register_tool(
                name=VIDEO_DETAIL_SCHEMA["name"],
                toolset=SOURCE_VIDEO_TOOLSET,
                schema=VIDEO_DETAIL_SCHEMA,
                handler=handle,
                check_fn=_always_enabled,
            )

        with _VIDEO_DETAIL_LOCK:
            active = _VIDEO_DETAIL_ACTIVE.get(manager_scope)
            if active is None or not active[1].active:
                tool_reg = _register_video_detail()
                if tool_reg is not None and tool_reg.active:
                    _VIDEO_DETAIL_ACTIVE[manager_scope] = (token, tool_reg)
            _VIDEO_DETAIL_STANDBY.setdefault(manager_scope, []).append(
                (token, _is_active, _register_video_detail)
            )
    return cast(SourcePluginBinder, bind)
