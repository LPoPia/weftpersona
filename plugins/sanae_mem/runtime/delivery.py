from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from sanae_mem.cognitive.state.contracts import ChatDeliveryCompletion
from sanae_mem.cognitive.state.turn_snapshot import (
    CachedTurnSnapshot,
    turn_snapshots,
)
from sanae_mem.governance.runtime_registry import owns_delivery, register_delivery_owner
from sanae_mem.runtime.manual_maintenance import confirm_private_maintenance

from ..governance.group_scope import group_feature_enabled
from ..governance.source_context import (
    PUBLIC_CHAT_TYPES,
    ChatScope,
    current_chat_scope,
    daily_profile_key,
)
from ..infra.contracts import freeze_mapping
from ..infra.host_bridge import (
    get_hermes_home,
    hermes_home_scope,
    is_test_isolated_turn,
    turn_envelope_scope,
)
from ..infra.sleep_rhythm import DeliveredActivity
from ..infra.status_store import write_component_status
from ..infra.textutil import _bool
from ..storage.background_tasks import submit_background_job
from ..storage.database import open_sleep_rhythm
from . import group_ingest
from .internal_wake import (
    confirm_image_receipt,
    detached_image_evidence,
    mark_detached_claimed,
    peek_detached_evidence,
)
from .private_delivery_settler import settle_private_delivery
from .provider import Runtime, SanaeMemProvider
from .scheduled import CronOccurrence, cron_data_dir, settle_personal_cron

if TYPE_CHECKING:
    from hermes_host_contracts import DeliveryReceipt

logger = logging.getLogger(__name__)


def runtime_footer_pattern(
    home: Path, platform: str, model: str = ""
) -> re.Pattern | None:
    """Describe configured transport footer fields without importing gateway internals."""
    try:
        from ..infra.host_bridge import load_host_config

        config = load_host_config(home)
        display = config.get("display") or {}
        platform_config = (display.get("platforms") or {}).get(platform) or {}
        footer = {"enabled": False, "fields": ["model", "context_pct", "cwd"]}
        for section in (
            display.get("runtime_footer"),
            platform_config.get("runtime_footer"),
        ):
            if not isinstance(section, dict):
                continue
            if "enabled" in section:
                footer["enabled"] = bool(section.get("enabled"))
            if isinstance(section.get("fields"), list) and section["fields"]:
                footer["fields"] = [str(item) for item in section["fields"]]
        if not footer["enabled"]:
            return None
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as exc:
        logger.warning(
            "sanae_mem: runtime_footer_pattern config load failed (%s)",
            type(exc).__name__,
        )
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

                cwd = str(resolve_task_cwd())
                home_path = str(home.expanduser().resolve())
                if cwd.startswith(home_path):
                    cwd = "~" + cwd[len(home_path) :]
                pattern, required = re.escape(cwd), bool(cwd)
            except (ImportError, OSError, RuntimeError, TypeError) as exc:
                logger.warning(
                    "sanae_mem: runtime_footer_pattern cwd probe failed (%s)",
                    type(exc).__name__,
                )
                continue
        elif field == "context_pct":
            pattern = r"(?:100|[1-9]?[0-9])%"
        elif field == "latency":
            pattern, required = (
                r"(?:<1s|[1-9]s|[1-5][0-9]s|[1-9][0-9]*m[0-5][0-9]s)",
                True,
            )
        elif field == "served_model":
            # The proxy may supply the served model after the generation request.
            pattern = r"[A-Za-z0-9_.:@/+\-]+ → [A-Za-z0-9_.:@/+\-]+"
        else:
            continue
        part = rf"(?:(?:(?<=^)| · ){pattern})"
        parts.append(part if required else part + "?")
    return re.compile("".join(parts)) if parts else None


def clean_receipt_text(
    delivered_text: str,
    clean_text: str = "",
    footer_pattern: re.Pattern | None = None,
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
    footer = text[separator + 2 :]
    if "\n" in footer or "\r" in footer or not footer_pattern.fullmatch(footer):
        return text
    return text[:separator].rstrip()


_ROUTE_FIELDS = (
    "platform",
    "chat_type",
    "chat_id",
    "sender_id",
    "sender_id_alt",
    "scope_id",
    "session_id",
    "thread_id",
    "profile",
    "occurred_at",
    "reply_to_message_id",
)
_RECEIPT_ROUTE_TEXT = frozenset(
    (
        *_ROUTE_FIELDS,
        "session_key",
        "incoming_message_id",
        "parent_chat_id",
        "thread_visibility",
        "inbound_coverage",
        "plugin_user_context",
        "clean_text",
    )
)


def _receipt_text(receipt: DeliveryReceipt, field: str) -> str:
    return str(getattr(receipt, field, "") or "").strip()


_ReplyKey = tuple[str, str, str]
_APPLIED_RECEIPT_TTL_SECONDS = 86400.0


@dataclass(frozen=True)
class _ObservedTurn:
    inbound_id: str
    observed_at: float


@dataclass(frozen=True, eq=False)
class _DeliveryClaim:
    reply_key: _ReplyKey
    turn_id: str
    keys: tuple[tuple[str, ...], ...]


class DeliveryHistory:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.recent_turn_ids: dict[_ReplyKey, dict[str, _ObservedTurn]] = {}
        self.in_flight_deliveries: dict[tuple[str, ...], _DeliveryClaim] = {}
        self.applied_deliveries: dict[tuple[str, ...], float] = {}

    def claim(
        self,
        home: Path,
        receipt: DeliveryReceipt,
        reply: str,
    ) -> _DeliveryClaim | None:
        session = (str(home), receipt.session_id)
        reply_key = (*session, reply)
        inbound = receipt.incoming_message_id
        outbound = receipt.message_id
        with self.lock:
            self.prune(time.time())
            turn_id = (
                receipt.turn_id
                or self.matched_turn(reply_key, inbound)
                or f"receipt:{outbound or inbound or int(receipt.delivered_at * 1000)}"
            )
            keys: list[tuple[str, ...]] = [(*session, "turn", turn_id)]
            if outbound:
                keys.append((*session, "msg", outbound))
            if not (receipt.turn_id or outbound or inbound):
                keys.append((*session, "receipt_time", str(receipt.delivered_at)))

            # Register the weak alias even for identified sends, but let it veto only
            # an ID-less replay. Two different sends may answer the same inbound text.
            alias = (*session, "in_reply", inbound, reply)
            if inbound and not (receipt.turn_id or outbound):
                keys.append(alias)
            if any(
                key in self.applied_deliveries or key in self.in_flight_deliveries
                for key in keys
            ):
                return None
            if inbound and (receipt.turn_id or outbound):
                keys.append(alias)
            claim = _DeliveryClaim(reply_key, turn_id, tuple(keys))
            for key in keys:
                self.in_flight_deliveries.setdefault(key, claim)
            return claim

    def complete_delivery(
        self,
        claim: _DeliveryClaim,
        *,
        consumed: bool = False,
    ) -> None:
        with self.lock:
            completed_at = time.time()
            if consumed:
                if entries := self.recent_turn_ids.get(claim.reply_key):
                    entries.pop(claim.turn_id, None)
                    if not entries:
                        del self.recent_turn_ids[claim.reply_key]
            for key in claim.keys:
                if self.in_flight_deliveries.get(key) is claim:
                    del self.in_flight_deliveries[key]
                    if consumed:
                        self.applied_deliveries[key] = completed_at

    def prune(self, now: float) -> None:
        for key, entries in list(self.recent_turn_ids.items()):
            kept = {
                turn_id: entry
                for turn_id, entry in entries.items()
                if entry.observed_at >= now - 300.0
            }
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
            turn_id
            for turn_id, entry in self.recent_turn_ids.get(reply_key, {}).items()
            if not inbound_id or entry.inbound_id == inbound_id
        )
        queued_match = ""
        for turn_id in matches:
            if (home, session_id, "turn", turn_id) not in self.in_flight_deliveries:
                return turn_id
            if inbound_id:
                queued_match = turn_id
        return queued_match

    def observe(
        self,
        home: Path,
        session_id: str,
        turn_id: str,
        message_id: str,
        assistant_response: str,
    ) -> None:
        reply_key = (str(home.resolve()), session_id, assistant_response.strip())
        observed_at = time.time()
        with self.lock:
            self.prune(observed_at)
            entries = self.recent_turn_ids.setdefault(reply_key, {})
            entries.pop(turn_id, None)
            entries[turn_id] = _ObservedTurn(message_id.strip(), observed_at)


class DeliveryRouter:
    def __init__(
        self, home: Path, provider: SanaeMemProvider, *, discovery: bool
    ) -> None:
        self.home = home
        self.provider = provider
        self.discovery = discovery
        self.history = DeliveryHistory()

    def attach(self) -> Callable[[], None]:
        self.history, release = register_delivery_owner(
            self.home, self, self.discovery, self.history
        )
        return release

    def observe(
        self, session_id: str, turn_id: str, message_id: str, assistant_response: str
    ) -> None:
        if owns_delivery(self.home, self):
            self.history.observe(
                self.home, session_id, turn_id, message_id, assistant_response
            )

    def on_transport_receipt(self, receipt: DeliveryReceipt) -> None:
        if receipt.transport_confirmed is not True or not owns_delivery(
            self.home, self
        ):
            return
        home = self.home
        # Image attempts carry a durable transport identity even after their turn ended.
        confirm_image_receipt(home, receipt)
        if home != get_hermes_home().resolve():
            return
        config = self.provider.runtime_config(home)
        if _bool(config.get("shadow"), False):
            return

        if getattr(receipt, "is_cron", False) is True:
            job, execution = (
                _receipt_text(receipt, field) for field in ("job_id", "execution_id")
            )
            if job and execution:
                settle_personal_cron(
                    self.provider,
                    CronOccurrence(home, cron_data_dir(home, config), job, execution),
                    session_id=_receipt_text(receipt, "session_id"),
                )
            return

        values: dict[str, object] = {
            field.name: _receipt_text(receipt, field.name)
            for field in fields(receipt)
            if field.type in (str, "str") or field.name in _RECEIPT_ROUTE_TEXT
        }
        chat_type = str(values["chat_type"]).lower()
        group = chat_type in PUBLIC_CHAT_TYPES
        sent_at = float(receipt.delivered_at or 0.0)
        detached_flag = (
            isinstance(receipt.metadata, Mapping)
            and receipt.metadata.get("detached_delivery") is True
        )
        has_image = receipt.has_native_image is True
        values.update(
            platform=str(values["platform"]).lower(),
            chat_type="dm" if chat_type == "c2c" else chat_type,
            sender_id=values["sender_id"] or values["sender_id_alt"],
            delivered_at=sent_at or time.time(),
        )
        receipt = replace(receipt, **values)
        clean_text = receipt.clean_text
        if detached_flag:
            if (
                group
                or not all(
                    (
                        receipt.session_id,
                        receipt.platform,
                        receipt.chat_id,
                        receipt.sender_id,
                        receipt.turn_id,
                    )
                )
                or receipt.chat_type not in {"dm", "private", "direct"}
                or sent_at <= 0
                or not (clean_text or receipt.delivered_text or has_image)
                or (
                    receipt.platform == "slack"
                    and (not values.get("scope_id") or not values.get("session_key"))
                )
            ):
                return
        elif (
            not all(
                (
                    receipt.session_id,
                    receipt.platform,
                    receipt.chat_id,
                    receipt.sender_id,
                    receipt.user_message,
                )
            )
            or (group and not values.get("incoming_message_id"))
            or (
                not group
                and (
                    receipt.chat_type not in {"dm", "private", "direct"}
                    or receipt.delivered_at <= 0
                )
            )
            or not (clean_text or receipt.delivered_text)
            or (
                receipt.platform == "slack"
                and (
                    not values.get("scope_id")
                    or (not group and not values.get("session_key"))
                )
            )
        ):
            return
        footer = (
            None
            if clean_text
            else runtime_footer_pattern(home, receipt.platform, receipt.model)
        )
        reply = clean_receipt_text(receipt.delivered_text, clean_text, footer)
        claim = self.history.claim(home, receipt, reply)
        if claim is None:
            return
        session_id = receipt.session_id
        self_initiated = detached_flag

        def settle() -> None:
            consumed = False
            try:
                consumed = self._settle(
                    receipt,
                    cached,
                    data_dir,
                    profile_key,
                    group=group,
                    timestamped=sent_at > 0,
                    self_initiated=self_initiated,
                )
            finally:
                turn_snapshots.invalidate(home, session_id, claim.turn_id)
                self.history.complete_delivery(claim, consumed=consumed)

        submitted = False
        try:
            data_dir = cron_data_dir(home, config)
            profile_key = daily_profile_key(home)
            cached = turn_snapshots.get(home, session_id, claim.turn_id)
            transcript = tuple(freeze_mapping(row) for row in receipt.transcript or ())
            if self_initiated and not transcript:
                evidence = peek_detached_evidence(home, session_id, claim.turn_id)
                if not evidence and claim.turn_id.startswith("image:"):
                    evidence = detached_image_evidence(home, claim.turn_id)
                if evidence:
                    transcript = tuple(
                        freeze_mapping(
                            {
                                "role": "tool",
                                **row,
                                "turn_id": row.get("turn_id") or claim.turn_id,
                                "message_id": row.get("message_id")
                                or receipt.message_id,
                                "delivered_at": row.get("delivered_at")
                                or receipt.delivered_at,
                            }
                        )
                        for row in evidence
                    )
            receipt = replace(
                receipt,
                turn_id=claim.turn_id,
                clean_text=reply,
                transcript=transcript,
            )
            submitted = (
                submit_background_job(
                    self.provider.background_tasks,
                    (data_dir, profile_key, "group" if group else "private"),
                    settle,
                    session_id=session_id,
                    on_drop=partial(self.history.complete_delivery, claim),
                )
                is not None
            )
            if submitted and self_initiated:
                mark_detached_claimed(home, session_id, claim.turn_id)
        finally:
            if not submitted:
                self.history.complete_delivery(claim)

    def _settle(
        self,
        receipt: DeliveryReceipt,
        cached: CachedTurnSnapshot | None,
        data_dir: Path,
        profile_key: str,
        *,
        group: bool,
        timestamped: bool,
        self_initiated: bool = False,
    ) -> bool:
        home, prototype = self.home, self.provider
        session_key = getattr(receipt, "session_key", "")
        if not group and not session_key:
            session_key = (
                f"agent:main:{receipt.platform}:{receipt.chat_type}:{receipt.chat_id}"
            )
        with (
            hermes_home_scope(home),
            turn_envelope_scope(
                session_key=session_key,
                message_id=getattr(receipt, "incoming_message_id", "")
                or receipt.message_id
                or "transport-ack",
                parent_chat_id=getattr(receipt, "parent_chat_id", "") if group else "",
                thread_visibility=getattr(receipt, "thread_visibility", "").lower()
                if group
                else "",
                inbound_coverage=getattr(receipt, "inbound_coverage", "")
                if group
                else "",
                synthetic_reply_thread=group
                and getattr(receipt, "synthetic_reply_thread", False) is True,
                is_bot=getattr(receipt, "is_bot", None),
                write_origin="" if (group or self_initiated) else "foreground",
                is_messaging_surface=not group,
                **{key: getattr(receipt, key, "") for key in _ROUTE_FIELDS},
            ),
        ):
            scope = current_chat_scope()
            config = prototype.runtime_config(home)
            if _bool(config.get("shadow"), False):
                return True
            if group:
                if scope.visibility != "public":
                    return True
                if timestamped and not is_test_isolated_turn(receipt.session_id):
                    try:
                        with open_sleep_rhythm(data_dir, profile_key) as rhythm:
                            rhythm.apply(
                                DeliveredActivity(receipt.delivered_at, load="ordinary")
                            )
                    except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                        logger.warning(
                            "sanae_mem: group sleep rhythm activity failed (%s)",
                            type(exc).__name__,
                        )
                        write_component_status(
                            data_dir,
                            "sleep_rhythm",
                            ok=False,
                            stage="group_delivery",
                            error=type(exc).__name__,
                            session_id=receipt.session_id,
                            transport=True,
                        )
                if not group_feature_enabled(config, scope, "long_term_memory"):
                    return True
            elif not scope.owner:
                return True
            with prototype.open_runtime(
                home, config, session_id=scope.session_id, platform=scope.platform
            ) as runtime:
                if group:
                    self._apply_group(
                        runtime, receipt, cached, data_dir, timestamped=timestamped
                    )
                    return True
                return self._apply_private(
                    runtime,
                    ChatDeliveryCompletion(
                        home,
                        receipt,
                        plugin_user_context=getattr(receipt, "plugin_user_context", ""),
                        self_initiated=self_initiated,
                    ),
                    cached,
                    data_dir,
                    scope,
                )

    def _apply_group(
        self,
        worker: Runtime,
        receipt: DeliveryReceipt,
        cached: CachedTurnSnapshot | None,
        data_dir: Path,
        *,
        timestamped: bool,
    ) -> None:
        session_id, turn_id = receipt.session_id, receipt.turn_id
        try:
            group_result = group_ingest.apply_group_delivery(
                worker,
                receipt,
                timestamped=timestamped,
                group_sender_name=(
                    cached.group_sender_name
                    if cached is not None
                    and cached.snapshot.scope.chat.actor == receipt.sender_id
                    and cached.snapshot.scope.chat.actor_alt == receipt.sender_id_alt
                    else ""
                ),
            )
        except (sqlite3.Error, OSError) as exc:
            logger.warning(
                "sanae_mem: group delivery raised (%s, turn=%s)",
                type(exc).__name__,
                turn_id,
            )
            write_component_status(
                data_dir,
                "group_delivery",
                ok=False,
                stage="apply_group_delivery",
                error=type(exc).__name__,
                session_id=session_id,
                track_recovery=True,
                transport=True,
            )
            raise
        finally:
            if (
                cached is not None
                and cached.meme_context_error
                and worker.sqlite.is_open
            ):
                write_component_status(
                    data_dir,
                    "meme_context",
                    ok=False,
                    stage="pre_llm_call",
                    error=cached.meme_context_error,
                    session_id=session_id,
                    transport=True,
                )
        impression = group_result.impression
        if impression.status not in {"noop", "skipped"}:
            write_component_status(
                data_dir,
                "group_impression",
                ok=impression.status not in {"failed", "rejected"},
                stage=impression.status,
                error=impression.error_code,
                session_id=session_id,
                transport=True,
            )
        if group_result.reason in {
            "group_switched_off",
            "missing_turn_material",
        }:
            return
        error = (
            group_result.reason
            or impression.error_code
            or group_result.public_mood.error_code
        )
        if not group_result.ok:
            logger.warning(
                "sanae_mem: group delivery failed (turn=%s, reason=%s)",
                turn_id,
                error,
            )
        write_component_status(
            data_dir,
            "group_delivery",
            ok=group_result.ok,
            stage="apply_group_delivery",
            error=error if not group_result.ok else "",
            session_id=session_id,
            track_recovery=True,
            transport=True,
        )

    def _apply_private(
        self,
        worker: Runtime,
        delivery: ChatDeliveryCompletion,
        cached: CachedTurnSnapshot | None,
        data_dir: Path,
        scope: ChatScope,
    ) -> bool:
        session_id = delivery.receipt.session_id
        try:
            result = settle_private_delivery(worker, delivery, cached=cached)
            if result.processed:
                if not delivery.self_initiated:
                    worker.confirm_staging_delivery(delivery)
                    confirm_private_maintenance(worker, delivery, scope)
                write_component_status(
                    data_dir,
                    "private_delivery",
                    ok=not result.failed_steps,
                    stage="settle_private_delivery",
                    error=",".join(result.failed_steps),
                    session_id=session_id,
                    track_recovery=True,
                )
            return not any(
                step in result.failed_steps
                for step in ("commitments_not_updated", "inner_state_not_updated")
            )
        except (OSError, sqlite3.Error) as exc:
            write_component_status(
                data_dir,
                "private_delivery",
                ok=False,
                stage="settle_private_delivery",
                error=type(exc).__name__,
                session_id=session_id,
                track_recovery=True,
            )
            raise
