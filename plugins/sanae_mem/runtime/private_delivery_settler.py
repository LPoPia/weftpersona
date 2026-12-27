from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Mapping, Optional

from sanae_mem.cognitive.state.contracts import (
    ChatDeliveryCompletion,
    TurnStateSnapshot,
)
from sanae_mem.cognitive.state.turn_snapshot import (
    CachedTurnSnapshot,
    snapshot_scope_matches,
    turn_snapshots,
)

from ..cognitive.daily_inputs import delivered_user_input
from ..cognitive.turn import settle_turn
from ..domains.commitments import extract_delivered_tool_results
from ..infra.status_store import write_read_failures

if TYPE_CHECKING:
    from .provider import Runtime

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PrivateDeliverySettlementResult:
    processed: bool
    reason: str = ""
    failed_steps: tuple[str, ...] = ()


def _resolve_current_user_message(
    delivery: ChatDeliveryCompletion,
    user_text: str,
) -> Optional[dict[str, object]]:
    receipt = delivery.receipt
    fallback_msg_id = receipt.incoming_message_id.strip()
    for msg in reversed(receipt.transcript):
        if not isinstance(msg, Mapping):
            continue
        if (
            msg.get("role") == "user"
            and not msg.get("display_kind")
            and not msg.get("tool_call_id")
        ):
            resolved = dict(msg)
            resolved["content"] = user_text
            if (
                fallback_msg_id
                and not str(resolved.get("platform_message_id") or "").strip()
            ):
                resolved["platform_message_id"] = fallback_msg_id
            return resolved
    if not fallback_msg_id:
        return None
    return {
        "role": "user",
        "content": user_text,
        "platform_message_id": fallback_msg_id,
    }


def settle_confirmed_recall(
    provider: Runtime, cached: CachedTurnSnapshot
) -> frozenset[str]:
    snapshot = cached.snapshot
    scope = snapshot.scope
    write_read_failures(
        cached.read_failures, data_dir=scope.data_dir, session_id=scope.session_id
    )
    if cached.meme_context_error:
        provider.status_store.write_maintenance(
            "meme_context",
            ok=False,
            stage="pre_llm_call",
            error=cached.meme_context_error,
        )
    return provider.read_gate.settle_delivered_recall(
        event_ids=snapshot.recalled_event_ids,
        via=snapshot.recall_via,
        session_id=scope.session_id,
        gap_continuation=snapshot.gap_continuation,
        scheduled_attempt=cached.scheduled_attempt,
        scheduled_ask=cached.scheduled_ask,
    )


def settle_private_delivery(
    provider: Runtime,
    delivery: ChatDeliveryCompletion,
    *,
    cached: CachedTurnSnapshot | None,
) -> PrivateDeliverySettlementResult:
    """Settle a confirmed private turn from its receipt and current read grant."""
    receipt = delivery.receipt
    if not provider.sqlite.is_open:
        raise RuntimeError("PrivateDeliveryProvider is not initialized")
    access = provider.turn_authority(
        receipt.session_id, turn_id=receipt.turn_id, refresh_private=True
    )
    owner = access.write_owner
    scope = access.scope
    if access.isolated:
        refused = "test_isolated"
    elif access.public_interaction:
        refused = "public_interaction"
    elif getattr(receipt, "is_bot", None) is True:
        refused = "bot_sender"
    elif provider.agent_context != "primary":
        refused = "non_primary_context"
    elif not owner:
        refused = "no_private_owner"
    elif (
        not access.can_collect_inner
        or access.scene == "personal_cron"
        or receipt.turn_id in {"", "system-prompt"}
        or delivery.profile_home.resolve() != scope.profile_home
    ):
        refused = "scope_rejected"
    else:
        refused = ""
    if refused:
        return PrivateDeliverySettlementResult(processed=False, reason=refused)
    user_text, image_context = (
        ("", "")
        if delivery.self_initiated
        else delivered_user_input(
            receipt.user_message,
            has_native_image=getattr(receipt, "has_native_image", False) is True,
        )
    )
    authored_user_message = (
        delivery.authored_user_message
        if delivery.authored_user_message is not None
        else user_text
    )

    if cached is not None and not snapshot_scope_matches(cached.snapshot.scope, scope):
        cached = None
        delivery = replace(delivery, plugin_user_context="")
    snapshot = (
        cached.snapshot
        if cached is not None
        else TurnStateSnapshot(
            scope=scope, captured_at=receipt.delivered_at, snapshot_unavailable=True
        )
    )

    candidate_ids, ingest_failed = (
        ([], False)
        if delivery.self_initiated
        else provider.ingest.record_private_turn(
            authored_user_message,
            receipt.clean_text,
            access=access,
            current_message=_resolve_current_user_message(
                delivery, authored_user_message
            ),
            platform=receipt.platform,
            author_id=receipt.sender_id,
            turn_id=receipt.turn_id,
            delivered_at=float(receipt.delivered_at),
        )
    )
    recall_failed = settle_confirmed_recall(provider, cached) if cached else ()

    # Without this turn's in-memory snapshot (cross-process restart replay) only the facts
    # carried by the receipt settle; inner_state is never synthesized from the latest DB state.
    failures = settle_turn(
        provider,
        snapshot,
        delivery,
        user_input=(user_text, image_context),
        tool_results=extract_delivered_tool_results(
            receipt.transcript, turn_id=receipt.turn_id
        ),
        turn_event_ids=tuple(candidate_ids),
    )
    incomplete_steps: list[str] = ["ingest_failed"] if ingest_failed else []
    if "daily" in failures:
        incomplete_steps.append("daily_failed")
    if "commitments" in failures:
        incomplete_steps.append("commitments_not_updated")
    if failures.keys() - {"daily", "commitments"}:
        incomplete_steps.append("inner_state_not_updated")
    incomplete_steps.extend(f"{phase}_failed" for phase in sorted(recall_failed))
    if incomplete_steps:
        logger.warning(
            "sanae_mem: private delivery settlement incomplete for session=%s turn=%s (%s)",
            receipt.session_id,
            receipt.turn_id,
            ",".join(incomplete_steps),
        )
    turn_snapshots.invalidate(scope.profile_home, receipt.session_id, receipt.turn_id)

    return PrivateDeliverySettlementResult(
        processed=True, failed_steps=tuple(incomplete_steps)
    )
