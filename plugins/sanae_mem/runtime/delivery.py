from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sanae_mem.governance.runtime_registry import owns_delivery, register_delivery_owner

from . import group_ingest
from ..cognitive.daily_context import daily_profile_key
from sanae_mem.cognitive.state.turn_snapshot import get_turn_snapshot, invalidate_turn_snapshot
from ..governance.group_scope import group_feature_enabled
from ..infra.contracts import freeze_mapping
from ..infra.host_bridge import (
    CronTransportDelivery, delivery_receipt_fields, get_hermes_home, hermes_home_scope,
    is_test_isolated_turn, receipt_plugin_user_context, receipt_transcript, turn_envelope_scope,
)
from ..infra.status_store import write_component_status
from ..storage.background_tasks import BackgroundLane, submit_background_job
from ..storage.sleep_rhythm_store import open_sleep_rhythm
from .scheduled import CronSettlementKey, cron_data_dir, settle_cron_outbound
from sanae_mem.runtime.manual_maintenance import confirm_private_maintenance
from .private_delivery_settler import (
    VerifiedPrivateDelivery,
    settle_private_delivery,
)
from .provider import SanaeMemProvider
from .provider_wiring import chat_snapshot_scope
from ..governance.source_context import ChatScope, PUBLIC_CHAT_TYPES, current_chat_scope
from ..infra.textutil import _bool

logger = logging.getLogger(__name__)


def runtime_footer_pattern(home: Path, platform: str, model: str = "") -> re.Pattern | None:
    """Describe configured transport footer fields without importing gateway internals."""
    try:
        from ..infra.host_bridge import load_host_config

        config = load_host_config(home)
        display = config.get("display") or {}
        platform_config = (display.get("platforms") or {}).get(platform) or {}
        footer = {"enabled": False, "fields": ["model", "context_pct", "cwd"]}
        for section in (display.get("runtime_footer"), platform_config.get("runtime_footer")):
            if not isinstance(section, dict):
                continue
            if "enabled" in section:
                footer["enabled"] = bool(section.get("enabled"))
            if isinstance(section.get("fields"), list) and section["fields"]:
                footer["fields"] = [str(item) for item in section["fields"]]
        if not footer["enabled"]:
            return None
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as exc:
        logger.warning("sanae_mem: runtime_footer_pattern config load failed (%s)", type(exc).__name__)
        return None

    parts = []
    for field in footer["fields"]:
        required = False
        if field == "model" and model:
            value = str(model).rsplit("/", 1)[-1]
            if "\n" in value or "\r" in value:
                continue
            pattern, required = re.escape(value), True
        elif field == "model":
            # When the receipt has no model label, the footer still contains one.
            pattern = r"[A-Za-z0-9_.:@/+\-]+"
        elif field == "cwd":
            try:
                from ..infra.host_bridge import resolve_task_cwd

                cwd = str(resolve_task_cwd()[0])
                home_path = str(home.expanduser().resolve())
                if cwd.startswith(home_path):
                    cwd = "~" + cwd[len(home_path):]
                pattern, required = re.escape(cwd), bool(cwd)
            except (ImportError, OSError, RuntimeError, TypeError) as exc:
                logger.warning("sanae_mem: runtime_footer_pattern cwd probe failed (%s)", type(exc).__name__)
                continue
        elif field == "context_pct":
            pattern = r"(?:100|[1-9]?[0-9])%"
        elif field == "latency":
            pattern, required = r"(?:<1s|[1-9]s|[1-5][0-9]s|[1-9][0-9]*m[0-5][0-9]s)", True
        elif field == "served_model":
            # The proxy may supply the served model after the generation request.
            pattern = r"[A-Za-z0-9_.:@/+\-]+ → [A-Za-z0-9_.:@/+\-]+"
        else:
            continue
        part = rf"(?:(?:(?<=^)| · ){pattern})"
        parts.append(part if required else part + "?")
    return re.compile("".join(parts)) if parts else None


def clean_receipt_text(
    delivered_text: str, clean_text: str = "", footer_pattern: re.Pattern | None = None,
) -> str:
    """Prefer the transport's clean body; otherwise strip only a matched final footer line."""
    if str(clean_text or "").strip():
        return str(clean_text).strip()
    text = str(delivered_text or "").strip()
    if footer_pattern is None:
        return text
    separator = text.rfind("\n\n")
    if separator < 0:
        return text
    footer = text[separator + 2:]
    if "\n" in footer or "\r" in footer or not footer_pattern.fullmatch(footer):
        return text
    return text[:separator].rstrip()


def _open_private_hook_provider(prototype: SanaeMemProvider, scope: ChatScope, home: Path) -> SanaeMemProvider:
    return prototype.open_runtime_worker(home, prototype.runtime_config(home),
                                         session_id=scope.session_id, platform=scope.platform)


_ReplyKey = tuple[str, str, str]
_APPLIED_RECEIPT_TTL_SECONDS = 86400.0


@dataclass(frozen=True)
class _ObservedTurn:
    turn_id: str
    inbound_id: str
    observed_at: float


class DeliveryHistory:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.recent_turn_ids: dict[_ReplyKey, dict[str, _ObservedTurn]] = {}
        self.in_flight_deliveries: dict[tuple[str, ...], object] = {}
        self.applied_deliveries: dict[tuple[str, ...], float] = {}

    def complete_delivery(
        self, keys: tuple[tuple[str, ...], ...], *, claim_id: object, consumed: bool,
    ) -> None:
        with self.lock:
            completed_at = time.time()
            for key in keys:
                if self.in_flight_deliveries.get(key) is claim_id:
                    del self.in_flight_deliveries[key]
                    if consumed:
                        self.applied_deliveries[key] = completed_at

    def prune(self, now: float) -> None:
        for key, entries in list(self.recent_turn_ids.items()):
            kept = {turn_id: entry for turn_id, entry in entries.items()
                    if entry.observed_at >= now - 300.0}
            if kept:
                self.recent_turn_ids[key] = kept
            else:
                del self.recent_turn_ids[key]
        for key, stamp in list(self.applied_deliveries.items()):
            if stamp < now - _APPLIED_RECEIPT_TTL_SECONDS:
                del self.applied_deliveries[key]

    def matched_turn(self, reply_key: _ReplyKey, inbound_id: str) -> str:
        home, session_id, _ = reply_key
        matches = (
            entry.turn_id for entry in self.recent_turn_ids.get(reply_key, {}).values()
            if not inbound_id or entry.inbound_id == inbound_id
        )
        queued_match = ""
        for turn_id in matches:
            if (home, session_id, "turn", turn_id) not in self.in_flight_deliveries:
                return turn_id
            if inbound_id:
                queued_match = turn_id
        return queued_match

    def forget_turn(self, reply_key: _ReplyKey, turn_id: str) -> None:
        with self.lock:
            entries = self.recent_turn_ids.get(reply_key)
            if entries is not None:
                entries.pop(turn_id, None)
                if not entries:
                    del self.recent_turn_ids[reply_key]

    def observe(self, home: Path, session_id: str, turn_id: str, message_id: str, assistant_response: str) -> None:
        reply_key = (str(home.resolve()), session_id, assistant_response.strip())
        observed_at = time.time()
        with self.lock:
            self.prune(observed_at)
            entries = self.recent_turn_ids.setdefault(reply_key, {})
            entries.pop(turn_id, None)
            entries[turn_id] = _ObservedTurn(turn_id, message_id.strip(), observed_at)


class DeliveryRouter:
    def __init__(self, home: Path, provider: SanaeMemProvider, *, discovery: bool) -> None:
        self.home = home
        self.provider = provider
        self.discovery = discovery
        self.history = DeliveryHistory()
        self._attached = False

    def attach(self) -> Callable[[], None]:
        self.history, release = register_delivery_owner(self.home, self, self.discovery, self.history)
        self._attached = True
        return release

    def owns_delivery(self) -> bool:
        return self._attached and owns_delivery(self.home, self)

    def observe(self, session_id: str, turn_id: str, message_id: str, assistant_response: str) -> None:
        if self.owns_delivery():
            self.history.observe(self.home, session_id, turn_id, message_id, assistant_response)

    def on_transport_receipt(self, receipt_obj: object) -> None:
        # The host pins the dispatching turn's runtime HOME around this synchronous emit, so the
        # receipt is read in the HOME it was actually sent from. Only the provider registered in
        # that same HOME owns it: a provider loaded for another profile would otherwise apply the
        # same delivery to its own data_dir. Checked before any dedup claim, config or text read.
        home = get_hermes_home().resolve()
        if home != self.home:
            return
        if not self.owns_delivery():
            return
        prototype = self.provider
        live_cfg = prototype.runtime_config(home)
        if _bool(live_cfg.get("shadow"), False):
            return
        receipt = delivery_receipt_fields(receipt_obj)
        if receipt is None:
            return
        if isinstance(receipt, CronTransportDelivery):
            if receipt.job_id and receipt.execution_id:
                key = CronSettlementKey(home, cron_data_dir(home, live_cfg), receipt.job_id, receipt.execution_id)
                settle_cron_outbound(prototype, key)
            return
        session_id = receipt.session_id
        platform = receipt.platform
        chat_type_raw = receipt.chat_type
        chat_id = receipt.chat_id
        sender_id = receipt.sender_id
        sender_alt = receipt.sender_id_alt
        scope_id = receipt.scope_id
        receipt_session_key = receipt.session_key
        thread_id = receipt.thread_id
        profile = receipt.profile
        delivered_text = receipt.delivered_text
        receipt_clean_text = receipt.clean_text
        user_msg = receipt.user_message
        delivered_at = receipt.delivered_at or time.time()
        private_chat = chat_type_raw in {"dm", "private", "direct", "c2c"}
        group_chat = chat_type_raw in PUBLIC_CHAT_TYPES
        if (not session_id or not platform or not chat_id or not (sender_id or sender_alt)
                or not (private_chat or group_chat)
                or (private_chat and delivered_at <= 0.0)
                or not (receipt_clean_text or delivered_text) or not user_msg):
            return
        # Slack needs the workspace, and for a private chat the dispatch-time key the sender
        # actually used: the same sender ID exists in every workspace. A group receipt instead
        # needs only its workspace; its scene facts are the ones below.
        if platform == "slack" and (not scope_id or (private_chat and not receipt_session_key)):
            return

        footer_pat = None
        if not receipt_clean_text:
            footer_pat = runtime_footer_pattern(
                home, platform, str(receipt.model or "")
            )
        clean_reply = clean_receipt_text(delivered_text, receipt_clean_text, footer_pat)

        incoming_id_early = str(receipt.incoming_message_id or "").strip()
        if group_chat and not incoming_id_early:
            return

        explicit_turn_id = str(receipt.turn_id or "").strip()
        outbound_msg_id = str(receipt.message_id or "").strip()
        home_key = str(Path(home).resolve())
        reply_key = (home_key, session_id, clean_reply)
        turn_key_explicit = (
            (home_key, session_id, "turn", explicit_turn_id)
            if explicit_turn_id
            else None
        )
        msg_dedup_key = (
            (home_key, session_id, "msg", outbound_msg_id)
            if outbound_msg_id
            else None
        )
        in_reply_dedup_key = (
            (home_key, session_id, "in_reply", incoming_id_early, clean_reply)
            if incoming_id_early
            else None
        )
        legacy_receipt_key = (
            (home_key, session_id, "receipt_time", str(delivered_at))
            if not (explicit_turn_id or outbound_msg_id or incoming_id_early)
            else None
        )
        claim_id = object()
        with self.history.lock:
            self.history.prune(time.time())
            if turn_key_explicit is not None and (
                turn_key_explicit in self.history.applied_deliveries
                or turn_key_explicit in self.history.in_flight_deliveries
            ):
                return
            if any(
                key in self.history.applied_deliveries or key in self.history.in_flight_deliveries
                for key in (msg_dedup_key, legacy_receipt_key) if key is not None
            ):
                return
            if (
                not explicit_turn_id
                and not outbound_msg_id
                and in_reply_dedup_key is not None
                and (
                    in_reply_dedup_key in self.history.applied_deliveries
                    or in_reply_dedup_key in self.history.in_flight_deliveries
                )
            ):
                return
            matched_turn_id = "" if explicit_turn_id else self.history.matched_turn(reply_key, incoming_id_early)
            resolved_turn_id = (
                explicit_turn_id
                or matched_turn_id
                or f"receipt:{outbound_msg_id or incoming_id_early or int(delivered_at * 1000)}"
            )
            turn_dedup_key = (home_key, session_id, "turn", resolved_turn_id)
            if (
                turn_dedup_key in self.history.applied_deliveries
                or turn_dedup_key in self.history.in_flight_deliveries
            ):
                return
            claim_keys = (
                turn_dedup_key,
                *(key for key in (msg_dedup_key, in_reply_dedup_key, legacy_receipt_key) if key is not None),
            )
            for key in claim_keys:
                self.history.in_flight_deliveries.setdefault(key, claim_id)

        def release_unstarted() -> None:
            self.history.complete_delivery(claim_keys, claim_id=claim_id, consumed=False)

        submitted = False
        try:
            raw_data_dir = live_cfg.get("data_dir") or Path(home) / "sanae-mem"
            if not isinstance(raw_data_dir, (str, Path)):
                raise TypeError(f"invalid data_dir config type: {type(raw_data_dir).__name__}")
            data_dir = Path(raw_data_dir).expanduser().resolve()
            profile_key = daily_profile_key(home)

            def enqueue(lane: BackgroundLane, apply: Callable[[], None]) -> bool:
                def consume() -> None:
                    try:
                        apply()
                    finally:
                        self.history.forget_turn(reply_key, resolved_turn_id)
                        invalidate_turn_snapshot(home, session_id, resolved_turn_id)
                        self.history.complete_delivery(claim_keys, claim_id=claim_id, consumed=True)

                return submit_background_job(
                    prototype.background_tasks, (data_dir, profile_key, lane), consume,
                    session_id=session_id, on_drop=release_unstarted,
                ) is not None

            if group_chat:
                # A group row must carry the inbound message it answers; this send's own id is not a
                # substitute for it. Every other scene fact comes straight from this receipt.
                incoming_id = incoming_id_early
                parent_chat_id = str(receipt.parent_chat_id or "").strip()
                thread_visibility = str(
                    receipt.thread_visibility or "").strip().lower()
                occurred_at = str(receipt.occurred_at or "").strip()
                reply_to = str(receipt.reply_to_message_id or "").strip()
                is_bot = receipt.is_bot
                inbound_coverage = str(receipt.inbound_coverage or "").strip()
                synthetic_reply_thread = receipt.synthetic_reply_thread is True
                delivery_ref = outbound_msg_id
                transcript = tuple(freeze_mapping(row) for row in receipt_transcript(receipt_obj))
                cached_group = get_turn_snapshot(home, session_id, resolved_turn_id)

                def execute_group_update() -> None:
                    # Rebuilt from this receipt alone: the inbound turn's profile/scene has already
                    # been cleared, and the group worker must never inherit either.
                    with hermes_home_scope(home), turn_envelope_scope(
                        inherit_context=False,
                        platform=platform,
                        chat_type=chat_type_raw,
                        chat_id=chat_id,
                        sender_id=sender_id or sender_alt,
                        sender_id_alt=sender_alt,
                        scope_id=scope_id,
                        session_id=session_id,
                        session_key=receipt_session_key,
                        message_id=incoming_id,
                        thread_id=thread_id,
                        parent_chat_id=parent_chat_id,
                        thread_visibility=thread_visibility,
                        occurred_at=occurred_at,
                        reply_to_message_id=reply_to,
                        is_bot=is_bot,
                        inbound_coverage=inbound_coverage,
                        synthetic_reply_thread=synthetic_reply_thread,
                        profile=profile,
                    ):
                        scope = current_chat_scope()
                        config = prototype.runtime_config(home)
                        if (scope.visibility == "public" and receipt.delivered_at > 0
                                and not _bool(config.get("shadow"), False)
                                and not is_test_isolated_turn(session_id)):
                            try:
                                with open_sleep_rhythm(data_dir, profile_key) as rhythm:
                                    rhythm.observe_activity(delivered_at, load="ordinary")
                            except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                                logger.warning("sanae_mem: group sleep rhythm activity failed (%s)", type(exc).__name__)
                                write_component_status(
                                    data_dir, "sleep_rhythm", ok=False, stage="group_delivery",
                                    error=type(exc).__name__, session_id=session_id, transport=True,
                                )
                        allowed = (
                            scope.visibility == "public"
                            and not _bool(config.get("shadow"), False)
                            and group_feature_enabled(config, scope, "long_term_memory")
                        )
                        if not allowed:
                            return
                        worker = _open_private_hook_provider(prototype, scope, home)
                        try:
                            if worker.scope.group_scope_grant() is None:
                                return
                            group_result = group_ingest.apply_group_delivery(
                                worker,
                                user_message=user_msg,
                                assistant_response=clean_reply,
                                turn_id=resolved_turn_id,
                                delivered_at=delivered_at,
                                delivery_ref=delivery_ref,
                                transcript=transcript,
                                user_message_authored=receipt.user_message_authored is True,
                                group_sender_name=(
                                    cached_group.group_sender_name if cached_group is not None
                                    and cached_group.snapshot.scope.sender_id == (sender_id or sender_alt)
                                    and cached_group.snapshot.scope.sender_id_alt == sender_alt else ""
                                ),
                                public_turn_scope=(
                                    chat_snapshot_scope(worker.scope, home, session_id, resolved_turn_id, scope)
                                    if receipt.delivered_at > 0 else None
                                ),
                            )
                        except (sqlite3.Error, OSError) as exc:
                            logger.warning(
                                "sanae_mem: group delivery raised (%s, turn=%s)",
                                type(exc).__name__,
                                resolved_turn_id,
                            )
                            write_component_status(
                                data_dir, "group_delivery", ok=False, stage="apply_group_delivery",
                                error=type(exc).__name__, session_id=session_id,
                                track_recovery=True, transport=True,
                            )
                            raise
                        finally:
                            if cached_group is not None and cached_group.meme_context_error and worker.sqlite.is_open:
                                write_component_status(
                                    data_dir, "meme_context", ok=False, stage="pre_llm_call",
                                    error=cached_group.meme_context_error, session_id=session_id, transport=True,
                                )
                            worker.shutdown()
                        impression = group_result.impression
                        if impression.status not in {"noop", "skipped"}:
                            write_component_status(
                                data_dir, "group_impression", ok=impression.status not in {"failed", "rejected"},
                                stage=impression.status, error=impression.error_code,
                                session_id=session_id, transport=True,
                            )
                        if group_result.reason in {"group_switched_off", "missing_turn_material"}:
                            return
                        error = group_result.reason or impression.error_code or group_result.public_mood.error_code
                        if not group_result.ok:
                            logger.warning("sanae_mem: group delivery failed (turn=%s, reason=%s)",
                                           resolved_turn_id, error)
                        write_component_status(
                            data_dir, "group_delivery", ok=group_result.ok, stage="apply_group_delivery",
                            error=error if not group_result.ok else "", session_id=session_id,
                            track_recovery=True, transport=True,
                        )

                submitted = enqueue("group", execute_group_update)
                return

            norm_chat_type = "dm" if chat_type_raw == "c2c" else chat_type_raw
            session_key = receipt_session_key or f"agent:main:{platform}:{norm_chat_type}:{chat_id}"
            # Keep the claimed snapshot available even if the worker starts after eviction.
            cached_snap = get_turn_snapshot(home, session_id, resolved_turn_id)
            delivery = VerifiedPrivateDelivery(
                session_id=session_id,
                turn_id=resolved_turn_id,
                platform=platform,
                chat_id=chat_id,
                chat_type=norm_chat_type,
                sender_id=sender_id or sender_alt,
                sender_id_alt=sender_alt,
                user_message=user_msg,
                assistant_response=clean_reply,
                delivered_text=delivered_text,
                delivered_at=delivered_at,
                message_id=outbound_msg_id,
                incoming_message_id=incoming_id_early,
                has_native_image=receipt.has_native_image is True,
                transcript=receipt_transcript(receipt_obj),
                user_message_authored=receipt.user_message_authored is True,
                authored_user_message=receipt.authored_user_message,
                profile=profile,
                scope_id=scope_id,
                session_key=session_key,
                thread_id=thread_id,
                occurred_at=str(receipt.occurred_at or "").strip(),
                reply_to_message_id=str(receipt.reply_to_message_id or "").strip(),
                is_bot=receipt.is_bot,
                plugin_user_context=receipt_plugin_user_context(receipt_obj),
            )

            def execute_verified_update() -> None:
                # Rebuild the worker scope from the original receipt.
                with hermes_home_scope(home), turn_envelope_scope(
                    inherit_context=False,
                    platform=delivery.platform,
                    chat_type=delivery.chat_type,
                    chat_id=delivery.chat_id,
                    sender_id=delivery.sender_id,
                    sender_id_alt=delivery.sender_id_alt,
                    scope_id=delivery.scope_id,
                    session_id=delivery.session_id,
                    session_key=delivery.session_key,
                    message_id=delivery.incoming_message_id or delivery.message_id or "transport-ack",
                    thread_id=delivery.thread_id,
                    profile=delivery.profile,
                    occurred_at=delivery.occurred_at,
                    reply_to_message_id=delivery.reply_to_message_id,
                    is_bot=delivery.is_bot,
                    write_origin="foreground",
                    is_messaging_surface=True,
                ):
                    scope = current_chat_scope()
                    if not scope.owner or _bool(prototype.runtime_config(home).get("shadow"), False):
                        return
                    worker = _open_private_hook_provider(prototype, scope, home)
                    try:
                        result = settle_private_delivery(worker, delivery, cached=cached_snap)
                        if result.processed:
                            from .staging_settlement import confirm_staging_delivery

                            confirm_staging_delivery(worker, delivery)
                            confirm_private_maintenance(worker, delivery, scope)
                            write_component_status(
                                data_dir, "private_delivery", ok=not result.failed_steps,
                                stage="settle_private_delivery", error=",".join(result.failed_steps),
                                session_id=session_id, track_recovery=True,
                            )
                    except (OSError, sqlite3.Error) as exc:
                        write_component_status(
                            data_dir, "private_delivery", ok=False, stage="settle_private_delivery",
                            error=type(exc).__name__, session_id=session_id, track_recovery=True,
                        )
                        raise
                    finally:
                        worker.shutdown()

            submitted = enqueue("private", execute_verified_update)
        finally:
            if not submitted:
                release_unstarted()
