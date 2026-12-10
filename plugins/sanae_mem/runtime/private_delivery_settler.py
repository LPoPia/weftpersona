from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import logging
from typing import TYPE_CHECKING, Any, Mapping, Optional, Protocol, Sequence

from ..cognitive.daily_inputs import SELF_UTTERANCE_MARKER, delivered_user_input
from sanae_mem.cognitive.state.contracts import (
    ChatDeliveryCompletion,
    InboundMemeMatch,
    SlotSettleOutcome,
    TurnScope,
    TurnStateSnapshot,
)
from sanae_mem.cognitive.state.turn_snapshot import (
    CachedTurnSnapshot,
    build_unavailable_fallback_snapshot,
    get_turn_snapshot,
    invalidate_turn_snapshot,
    snapshot_scope_matches,
)
from ..governance.read_gate import ReadGate
from ..infra.contracts import freeze_mapping, thaw_json
from ..infra.host_bridge import is_test_isolated_turn
from ..infra.status_store import StatusStore, write_read_failures
from ..governance.source_context import in_public_interaction
from ..storage.sqlite_facade import SqliteFacade

if TYPE_CHECKING:
    from ..cognitive.inner_wiring import InnerWiring
    from ..governance.resident import ResidentMemory
    from .provider_wiring import ProviderScope

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VerifiedPrivateDelivery:
    session_id: str
    turn_id: str
    platform: str
    chat_id: str
    chat_type: str
    sender_id: str
    user_message: str
    assistant_response: str
    delivered_at: float
    sender_id_alt: str = ""
    message_id: str = ""
    incoming_message_id: str = ""
    has_native_image: bool = False
    transcript: tuple[Mapping[str, Any], ...] = ()
    user_message_authored: bool = False
    delivered_text: str = ""
    profile: str = ""
    scope_id: str = ""
    session_key: str = ""
    thread_id: str = ""
    occurred_at: str = ""
    reply_to_message_id: str = ""
    is_bot: Optional[bool] = None
    plugin_user_context: str = ""
    inbound_memes: tuple[InboundMemeMatch, ...] = ()
    recalled_event_ids: tuple[int, ...] = ()
    recall_via: str = ""
    gap_continuation: bool = False
    displayed_spark_id: str = ""
    scheduled_attempt: bool = False
    scheduled_ask: bool = False
    read_scope: TurnScope | None = None
    authored_user_message: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "transcript", tuple(freeze_mapping(row) for row in self.transcript))

    def revalidate_read_evidence(self, scope: TurnScope) -> VerifiedPrivateDelivery:
        if self.read_scope is None or snapshot_scope_matches(self.read_scope, scope):
            return self
        return replace(
            self,
            read_scope=scope,
            plugin_user_context="",
            inbound_memes=(),
            recalled_event_ids=(),
            recall_via="",
            gap_continuation=False,
            displayed_spark_id="",
            scheduled_attempt=False,
            scheduled_ask=False,
        )


@dataclass(frozen=True)
class PrivateDeliverySettlementResult:
    processed: bool
    delivery: VerifiedPrivateDelivery
    owner_key: str = ""
    event_ids: tuple[int, ...] = ()
    daily_recorded: bool = False
    commitments_updated: bool = False
    inner_state_updated: bool = False
    recall_failed_phases: frozenset[str] = frozenset()
    snapshot_unavailable: bool = False
    reason: str = ""
    failed_steps: tuple[str, ...] = ()
    slot_outcomes: tuple[SlotSettleOutcome, ...] = ()


@dataclass(frozen=True)
class PrivateDeliveryRoute:
    is_primary: bool
    owner_key: str
    is_configured_private_owner: bool


class PrivateDeliveryProvider(Protocol):
    @property
    def sqlite(self) -> SqliteFacade: ...

    @property
    def inner_wiring(self) -> InnerWiring: ...

    @property
    def status_store(self) -> StatusStore: ...

    @property
    def resident(self) -> ResidentMemory: ...

    @property
    def read_gate(self) -> ReadGate: ...

    @property
    def scope(self) -> ProviderScope: ...


def extract_delivered_tool_results(
    messages: Optional[Sequence[Mapping[str, Any]]],
    *,
    turn_id: str = "",
) -> tuple[dict[str, Any], ...]:
    if not messages:
        return ()
    start = 0
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, Mapping) and message.get("role") == "user":
            start = index + 1
            break
    results: list[dict[str, Any]] = []
    for message in messages[start:]:
        if not isinstance(message, Mapping) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, (list, tuple)):
            content = " ".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, Mapping) and part.get("type") in {"text", "input_text"}
            )
        text = str(content or "")
        if not text:
            continue
        result: dict[str, Any] = {
            "name": str(message.get("name") or message.get("tool_name") or ""),
            "tool_call_id": str(message.get("tool_call_id") or ""),
            "content": text,
            "turn_id": str(turn_id or ""),
        }
        for key in ("status", "is_error", "ok", "success", "error"):
            if key in message:
                result[key] = thaw_json(message[key])
        results.append(result)
    return tuple(results)


def _resolve_current_user_message(
    delivery: VerifiedPrivateDelivery,
    user_text: str,
) -> Optional[dict[str, object]]:
    fallback_msg_id = (delivery.incoming_message_id or delivery.message_id).strip()
    for msg in reversed(delivery.transcript):
        if not isinstance(msg, Mapping):
            continue
        if (
            msg.get("role") == "user"
            and not msg.get("display_kind")
            and not msg.get("tool_call_id")
        ):
            resolved = dict(msg)
            resolved["content"] = user_text
            if not str(resolved.get("platform_message_id") or "").strip() and fallback_msg_id:
                resolved["platform_message_id"] = fallback_msg_id
            return resolved
    if not fallback_msg_id:
        return None
    return {
        "role": "user",
        "content": user_text,
        "platform_message_id": fallback_msg_id,
    }


class _LookupTurnSnapshot:
    """Use the live snapshot for direct callers without a pre-queue capture."""


_LOOKUP_TURN_SNAPSHOT = _LookupTurnSnapshot()


def settle_private_delivery(
    provider: PrivateDeliveryProvider,
    delivery: VerifiedPrivateDelivery,
    *,
    cached: CachedTurnSnapshot | None | _LookupTurnSnapshot = _LOOKUP_TURN_SNAPSHOT,
) -> PrivateDeliverySettlementResult:
    """Settle a confirmed private turn from its receipt and current read grant."""
    if not provider.sqlite.is_open:
        raise RuntimeError("PrivateDeliveryProvider is not initialized")
    if is_test_isolated_turn(delivery.session_id):
        return PrivateDeliverySettlementResult(processed=False, delivery=delivery, reason="test_isolated")
    if in_public_interaction():
        return PrivateDeliverySettlementResult(processed=False, delivery=delivery, reason="public_interaction")
    if delivery.is_bot is True:
        return PrivateDeliverySettlementResult(processed=False, delivery=delivery, reason="bot_sender")

    route = provider.scope.resolve_private_delivery_route()
    if not route.is_primary:
        return PrivateDeliverySettlementResult(processed=False, delivery=delivery, reason="non_primary_context")
    owner = route.owner_key
    if not owner:
        return PrivateDeliverySettlementResult(processed=False, delivery=delivery, reason="no_private_owner")
    scope = provider.inner_wiring.private_delivery_turn_scope(
        session_id=delivery.session_id,
        turn_id=delivery.turn_id,
    )
    if scope is None:
        return PrivateDeliverySettlementResult(processed=False, delivery=delivery, reason="scope_rejected")
    user_text, _ = delivered_user_input(
        delivery.user_message,
        has_native_image=delivery.has_native_image,
    )
    clean_user_text = user_text.strip()

    home = scope.profile_home
    revalidated = delivery.revalidate_read_evidence(scope)
    read_scope_changed = revalidated is not delivery
    delivery = revalidated
    delivery = replace(delivery, read_scope=scope)
    if isinstance(cached, _LookupTurnSnapshot):
        cached = get_turn_snapshot(home, delivery.session_id, delivery.turn_id)
    if cached is not None and not snapshot_scope_matches(cached.snapshot.scope, scope):
        cached = None
        delivery = replace(delivery, plugin_user_context="")
    if cached is not None:
        snapshot = cached.snapshot
        self_context = (
            "\n".join((SELF_UTTERANCE_MARKER, *snapshot.self_utterances))
            if snapshot.self_utterances else ""
        )
        # When the host provides its own short note, preserve its precedence.
        delivery = replace(
            delivery,
            plugin_user_context=delivery.plugin_user_context or self_context,
            inbound_memes=(
                delivery.inbound_memes
                if delivery.plugin_user_context or delivery.inbound_memes else snapshot.inbound_memes
            ),
            recalled_event_ids=delivery.recalled_event_ids or snapshot.recalled_event_ids,
            recall_via=delivery.recall_via or snapshot.recall_via,
            gap_continuation=delivery.gap_continuation or snapshot.gap_continuation,
            displayed_spark_id=delivery.displayed_spark_id or snapshot.displayed_spark_id,
            scheduled_attempt=delivery.scheduled_attempt or cached.scheduled_attempt,
            scheduled_ask=delivery.scheduled_ask or cached.scheduled_ask,
        )
    else:
        snapshot = build_unavailable_fallback_snapshot(
            scope,
            inbound_memes=delivery.inbound_memes,
            recalled_event_ids=delivery.recalled_event_ids,
            recall_via=delivery.recall_via,
            gap_continuation=delivery.gap_continuation,
            displayed_spark_id=delivery.displayed_spark_id,
            captured_at=float(delivery.delivered_at),
        )

    candidate_ids, touch_resident = provider.scope.record_private_turn_events(
        clean_user_text,
        current_message=_resolve_current_user_message(delivery, clean_user_text),
        session_id=delivery.session_id,
        platform=delivery.platform,
        author_id=delivery.sender_id,
    )
    if touch_resident:
        delivered_dt = datetime.fromtimestamp(float(delivery.delivered_at)).astimezone()
        provider.resident.update_touch(
            clean_user_text,
            delivery.assistant_response,
            session_id=delivery.session_id,
            now=delivered_dt,
        )
    if cached is not None:
        write_read_failures(cached.read_failures, data_dir=scope.data_dir, session_id=delivery.session_id)
    if cached is not None and cached.meme_context_error:
        provider.status_store.write_maintenance(
            "meme_context",
            ok=False,
            stage="pre_llm_call",
            error=cached.meme_context_error,
        )

    recall_failed: frozenset[str] = frozenset()
    if not read_scope_changed and (
        delivery.recalled_event_ids or delivery.gap_continuation
        or delivery.scheduled_attempt or delivery.scheduled_ask
    ):
        recall_failed = provider.read_gate.settle_delivered_recall(
            event_ids=delivery.recalled_event_ids,
            via=delivery.recall_via,
            session_id=delivery.session_id,
            gap_continuation=delivery.gap_continuation,
            scheduled_attempt=delivery.scheduled_attempt,
            scheduled_ask=delivery.scheduled_ask,
        )
        provider.status_store.write_maintenance(
            "recall_settlement",
            ok=not recall_failed,
            stage="recall_failed" if recall_failed else "recall_settled",
            error=",".join(sorted(recall_failed)),
            track_recovery=True,
        )

    # Without this turn's in-memory snapshot (cross-process restart replay) only the facts
    # carried by the receipt settle; inner_state is never synthesized from the latest DB state.
    chat_completion = ChatDeliveryCompletion(
        profile_home=home,
        session_id=delivery.session_id,
        turn_id=delivery.turn_id,
        platform=delivery.platform,
        chat_type=delivery.chat_type,
        chat_id=delivery.chat_id,
        sender_id=delivery.sender_id,
        user_message=delivery.user_message,
        assistant_response=delivery.assistant_response,
        delivered_at=float(delivery.delivered_at),
        sender_id_alt=delivery.sender_id_alt,
        message_id=delivery.message_id,
        incoming_message_id=delivery.incoming_message_id,
        scope_id=delivery.scope_id,
        session_key=delivery.session_key,
        thread_id=delivery.thread_id,
        occurred_at=delivery.occurred_at,
        reply_to_message_id=delivery.reply_to_message_id,
        is_bot=delivery.is_bot,
        profile=delivery.profile,
        has_native_image=delivery.has_native_image,
        user_message_authored=delivery.user_message_authored,
        authored_user_message=delivery.authored_user_message,
        delivered_text=delivery.delivered_text,
        transcript=delivery.transcript,
        inbound_memes=delivery.inbound_memes,
    )
    hub_settled = provider.inner_wiring.settle_verified_delivery(
        session_id=delivery.session_id,
        turn_id=delivery.turn_id,
        user_message=delivery.user_message,
        assistant_response=delivery.assistant_response,
        delivered_at=delivery.delivered_at,
        has_native_image=delivery.has_native_image,
        displayed_spark_id=delivery.displayed_spark_id,
        snapshot_unavailable=snapshot.snapshot_unavailable,
        snapshot=snapshot,
        completion=chat_completion,
        plugin_user_context=delivery.plugin_user_context,
        clean_user_text=clean_user_text,
        tool_results=extract_delivered_tool_results(delivery.transcript, turn_id=delivery.turn_id),
        turn_event_ids=tuple(candidate_ids),
    )
    daily_recorded = hub_settled.daily_recorded
    daily_reason = hub_settled.daily_reason
    commitments_updated = hub_settled.commitments_updated
    inner_state_updated = hub_settled.inner_state_updated

    incomplete_steps: list[str] = []
    if daily_reason == "daily_failed":
        incomplete_steps.append(daily_reason)
    if not commitments_updated:
        incomplete_steps.append("commitments_not_updated")
    if not inner_state_updated:
        incomplete_steps.append("inner_state_not_updated")
    incomplete_steps.extend(f"{phase}_failed" for phase in sorted(recall_failed))
    if incomplete_steps:
        logger.warning(
            "sanae_mem: private delivery settlement incomplete for session=%s turn=%s (%s)",
            delivery.session_id,
            delivery.turn_id,
            ",".join(incomplete_steps),
        )
    invalidate_turn_snapshot(home, delivery.session_id, delivery.turn_id)

    reason = ",".join(incomplete_steps) or daily_reason
    return PrivateDeliverySettlementResult(
        processed=True,
        delivery=delivery,
        owner_key=owner,
        event_ids=tuple(candidate_ids),
        daily_recorded=daily_recorded,
        commitments_updated=commitments_updated,
        inner_state_updated=inner_state_updated,
        recall_failed_phases=recall_failed,
        snapshot_unavailable=snapshot.snapshot_unavailable,
        reason=reason,
        failed_steps=tuple(incomplete_steps),
        slot_outcomes=tuple(hub_settled.hub_result.outcomes.values()) if hub_settled.hub_result else (),
    )
