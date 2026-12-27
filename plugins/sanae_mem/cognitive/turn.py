from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from sanae_mem.cognitive.state import curiosity, impressions
from sanae_mem.cognitive.state.activity import collect_activity
from sanae_mem.cognitive.state.bridge_recall import BridgeRecall
from sanae_mem.cognitive.state.contracts import (
    ChatDeliveryCompletion,
    CronRunCompletion,
    TurnCompletion,
    TurnScope,
    TurnStateSnapshot,
)
from sanae_mem.cognitive.state.flash import request_state_flash
from sanae_mem.cognitive.state.turn_snapshot import (
    CachedTurnSnapshot,
    get_scoped_turn_snapshot,
    record_turn_read_failures,
    snapshot_scope_matches,
    update_turn_snapshot,
)

from ..governance.group_scope import (
    GroupGrant,
    member_impression_owner,
    member_impression_read_owners,
)
from ..governance.prompt_presenter import render_private_or_cron_turn
from ..governance.source_context import source_json
from ..governance.turn_authority import (
    TurnAuthority,
    delegated_turn,
    wake_companion_view,
)
from ..infra import mood_axes
from ..infra.contracts import CasConflictError
from ..infra.sleep_rhythm import DeliveredActivity
from ..infra.status_store import ComponentFailure
from ..infra.textutil import is_compaction_summary_text
from ..storage import background_tasks
from ..storage import inner_state_store as mood_store
from ..storage.impression_store import (
    compose_impression_sections,
    read_impression_snapshot,
    write_impression,
)
from ..storage.previous_session import PreviousSessionQuery, read_previous_session_tail
from . import inner_state, turn_mood
from . import inner_state_spark as spark_memory
from .impression import delivered_manual_baselines
from .life_context import collect_life_experiences
from .night_meme import delivered_exchange_proof
from .public_aftertaste import PublicAftertaste
from .state.free_think_material import familiar_material
from .turn_mood import collect_mood as collect_mood
from .turn_mood import settle_public_mood as settle_public_mood

if TYPE_CHECKING:
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)

INNER_STATE_SCHEMA = {
    "name": "sanae_inner_state",
    "description": (
        "读写我此刻的心里话。read 是看看自己现在心里怎么想；"
        "write 是我想亲手记下自己的当下感受，用第一人称写两到四句话。"
        "心里话是给我自己的，不必告诉对方。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": ["read", "write"]},
            "text": {"type": "string", "description": "write 时的心里话"},
        },
        "required": ["operation"],
        "additionalProperties": False,
    },
}


_AFTERTASTE_FLASH_PROMPT = (
    "【public_aftertaste_quote】只根据 delivered_reply 的实际措辞，判断我是否真的向眼前这个人"
    "提到了 displayed_public_aftertaste 所指的同一次公开经历。仅心情相近、提到别的经历、"
    "对方先提到而我只顺势应声、或拿不准都填 null。确实讲了那件事才逐字摘录"
    "delivered_reply 中足以认出该经历的一小段，填入 public_aftertaste_quote。勿把余味写进其他字段。"
)


def render_current_turn(
    runtime: Runtime,
    authority: TurnAuthority,
    *,
    authored_user_message: str | None,
) -> str:
    if not authority.can_collect_inner or not runtime.sqlite.is_open:
        return ""
    scope = authority.scope
    cron = scope.scene == "personal_cron"
    background_tasks.wait_for_pending_updates(
        (scope.data_dir, scope.profile_key, "cron" if cron else "private")
    )
    now = time.time()
    aftertaste = None
    if not cron:
        aftertaste = PublicAftertaste(runtime.sqlite).current(
            scope, now=now, config=runtime.live_group_config()
        )
    persona = runtime.settings.persona
    sender = (
        ""
        if cron
        else scope.chat.actor or scope.chat.actor_alt or scope.write_owner_key[:8]
    )
    partner = persona.partner_name or (sender if scope.is_maintainer else "")
    cached = get_scoped_turn_snapshot(scope)
    prepared = None
    if cached is None or not cached.heart_collected:
        prepared = collect_snapshot(
            runtime,
            TurnStateSnapshot(scope=scope, captured_at=now),
            authored_user_message=authored_user_message,
        )
        try:
            engine = runtime.decision_engine
            choices = runtime.daily_context.prepare_private_cues(
                runtime.commitments,
                prepared,
                authored_user_message,
                now=now,
                decision_enabled=engine is not None,
            )
            bridge = None
            if engine is not None and choices.literal is None:
                bridge = BridgeRecall(
                    runtime.sqlite, engine, current_model=runtime.runtime_llm
                ).collect(
                    scope,
                    prepared,
                    authored_user_message,
                    now=now,
                )
                if bridge is not None:
                    live = runtime.turn_authority(
                        scope.session_id,
                        turn_id=scope.turn_id,
                        durable_native_thread=scope.durable_native_thread,
                    )
                    if not live.can_collect_inner or not snapshot_scope_matches(
                        scope, live.scope
                    ):
                        return ""
            prepared = replace(
                prepared,
                private_cue=choices.literal
                or (choices.fallback if bridge is None else None),
                bridge_recall=bridge,
            )
        except sqlite3.Error as exc:
            logger.warning(
                "sanae_mem: private cue read failed (%s)", type(exc).__name__
            )
            record_turn_read_failures(
                scope, (ComponentFailure("private_cue", "collect", "db_read_failed"),)
            )
        if not scope.is_delegated_child:
            if cron and authority.free_think:
                prepared = collect_free_think(runtime, prepared)
            elif not cron:
                tail = read_previous_session_tail(
                    PreviousSessionQuery(
                        home=scope.profile_home,
                        current_session_id=scope.session_id,
                        current_owner=scope.write_owner_key,
                        read_owners=authority.read_owners,
                        scope=authority.scope.chat,
                        is_maintainer=scope.is_maintainer,
                        partner_name=partner,
                    ),
                    delegated=delegated_turn(),
                )
                prepared = replace(prepared, previous_session_tail=tail)

    def publish(entry: CachedTurnSnapshot) -> CachedTurnSnapshot:
        current = entry.snapshot
        if prepared is None:
            return replace(
                entry, snapshot=replace(current, public_aftertaste=aftertaste)
            )
        if entry.heart_collected:
            return entry
        return replace(
            entry,
            heart_collected=True,
            snapshot=replace(
                prepared,
                public_aftertaste=aftertaste,
                recalled_events_text=current.recalled_events_text,
                recalled_event_ids=current.recalled_event_ids,
                recall_via=current.recall_via,
                gap_continuation=current.gap_continuation,
                inbound_memes=current.inbound_memes,
            ),
        )

    snapshot = update_turn_snapshot(scope, merge=publish).snapshot
    return "\n\n".join(
        render_private_or_cron_turn(
            snapshot,
            sender_label=sender,
            partner_name=partner,
            partner_role=persona.partner_role,
        )
    )


def collect_free_think(
    runtime: Runtime, snapshot: TurnStateSnapshot
) -> TurnStateSnapshot:
    scope = snapshot.scope
    db = scope.data_dir / "sanae.db"
    now = snapshot.captured_at or time.time()
    try:
        recent = familiar_material(db, scope, now)
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "sanae_mem: free think material read failed (%s)", type(exc).__name__
        )
        runtime.status_store.write_maintenance(
            "free_think", ok=False, stage="material", error=type(exc).__name__
        )
        return snapshot
    return replace(snapshot, free_think_familiar=recent)


def group_impression_target(
    scope: TurnScope, grant: GroupGrant | None
) -> tuple[Path, str, str] | None:
    owner = member_impression_owner(grant)
    return (scope.data_dir, scope.profile_key, owner) if owner else None


def turn_tool(
    runtime: Runtime,
    authority: TurnAuthority,
    tool: str,
    *,
    operation: object,
    text: object,
    session_id: str,
    turn_id: str,
    synthetic: bool,
) -> dict[str, str]:
    scope, grant = authority.scope, authority.group
    inner = tool == "sanae_inner_state"
    group = None if inner else group_impression_target(scope, grant)
    private = (
        scope.scene in turn_mood.PRIVATE_SCENES
        and authority.can_collect_inner
        and not synthetic
    )
    if inner:
        if not private or not session_id or turn_id in {"", "system-prompt"}:
            raise PermissionError("心里话只在本人的私聊中使用。")
    elif group is None and (
        not private or turn_id == "system-prompt" or delegated_turn()
    ):
        raise PermissionError("对他的印象只在本人的私聊中使用。")
    if operation == "read":
        if inner:
            return {
                "text": inner_state.render_inner_state_view(
                    turn_mood.read_head(scope), now=time.time()
                )
            }
        target = group or (scope.data_dir, scope.profile_key, authority.write_owner)
        owners = (
            member_impression_read_owners(grant)[1:] if group else authority.read_owners
        )
        impression = read_impression_snapshot(
            target, owners=owners, include_night_recent=group is None
        )
        state = impression.impression
        if not impression.habit_recent:
            return {"text": state.text if state else ""}
        recent = impression.projected_recent
        if recent is None and state:
            recent = state.recent
        combined = "\n".join(filter(None, (recent, impression.habit_recent)))
        return {
            "text": compose_impression_sections(
                state.baseline if state else "", combined
            )
        }
    if operation != "write":
        raise ValueError("请选择 read 或 write。")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请写下我此刻的心里话。" if inner else "请写下我对他的印象。")
    if not inner and group is None:
        return {
            "impression_proposal": text.strip(),
            "note": "已提交手写稿，回复送达后核对。",
        }
    try:
        if group is not None and grant is not None:
            written = write_impression(
                group,
                text.strip(),
                turn_id=turn_id,
                source_context=source_json(grant.source),
            )
            return {"text": written.text, "note": "我已记下新版，下一轮就能带上。"}
        state = mood_store.append_manual_state(
            (scope.data_dir, scope.profile_key),
            text,
            turn_id=turn_id,
            owner_key=authority.write_owner,
        )
        return {"text": state.text}
    except CasConflictError as exc:
        code = "inner_state_cas_conflict" if inner else "impression_cas_conflict"
        logger.warning("sanae_mem: %s (%s)", code, exc)
        turn_mood.record_failure(runtime, scope, time.time(), code)
        raise


def _record_rementions(
    runtime: Runtime,
    snapshot: TurnStateSnapshot,
    completion: ChatDeliveryCompletion,
    user_text: str,
) -> bool:
    if not user_text.strip():
        return True
    ids = snapshot.recalled_event_ids
    scope = snapshot.scope
    try:
        result = runtime.memory_axis.record_delivered_rementions(
            owner_key=scope.write_owner_key,
            user_text=user_text,
            assistant_text=completion.receipt.clean_text,
            turn_id=scope.turn_id,
            delivered_at=completion.receipt.delivered_at,
            proof=delivered_exchange_proof(scope, completion),
            recalled_event_ids=None
            if snapshot.snapshot_unavailable and not ids
            else ids,
        )
    except (OSError, sqlite3.Error) as exc:
        logger.warning("sanae_mem: delivered remention failed (%s)", type(exc).__name__)
        return False
    return result["ok"] is not False


def collect_snapshot(
    runtime: Runtime,
    snapshot: TurnStateSnapshot,
    *,
    authored_user_message: str | None = None,
) -> TurnStateSnapshot:
    scope = snapshot.scope
    snapshot = collect_mood(runtime, scope, snapshot)
    if scope.scene in turn_mood.PRIVATE_SCENES or scope.scene == "managed_group":
        snapshot = impressions.collect_impression(scope, snapshot)
    snapshot = collect_activity(scope, snapshot)
    if scope.write_owner_key and (
        scope.scene in turn_mood.MOOD_SCENES or scope.scene == "managed_group"
    ):
        try:
            pending = runtime.commitments.render_pending_commitments(
                scope.write_owner_key,
                authored_user_message=authored_user_message or "",
                platform=scope.chat.platform,
                is_maintainer=scope.is_maintainer,
            ).strip()
        except (OSError, sqlite3.Error) as exc:
            logger.warning(
                "sanae_mem: pending commitments unavailable (%s)",
                type(exc).__name__,
            )
            pending = ""
        snapshot = replace(snapshot, pending_commitments=(pending,) if pending else ())

    if scope.scene == "private_maintainer":
        snapshot = collect_daily(runtime, snapshot)
    return curiosity.collect_curiosity(runtime.daily_context, scope, snapshot)


def collect_daily(runtime: Runtime, snapshot: TurnStateSnapshot) -> TurnStateSnapshot:
    scope = snapshot.scope
    if not scope.is_maintainer or (
        scope.scene != "private_maintainer" and not wake_companion_view(scope)
    ):
        return snapshot
    try:
        daily = runtime.daily_context.render_maintainer_daily_facts().strip()
    except (OSError, sqlite3.Error) as exc:
        logger.warning("sanae_mem: daily facts unavailable (%s)", type(exc).__name__)
        daily = ""
    return replace(snapshot, maintainer_daily_facts=(daily,) if daily else ())


def settle_turn(
    runtime: Runtime,
    snapshot: TurnStateSnapshot,
    completion: TurnCompletion,
    *,
    experiences: str = "",
    user_input: tuple[str, str] = ("", ""),
    mood: bool = True,
    settle_threads: bool = True,
    tool_results: Sequence[Mapping[str, object]] = (),
    turn_event_ids: tuple[int, ...] = (),
) -> dict[str, str]:
    """Settle confirmed effects independently and return their failure codes by component."""
    scope = snapshot.scope
    turn_id = scope.turn_id
    chat = completion if isinstance(completion, ChatDeliveryCompletion) else None
    if scope.scene not in (turn_mood.PRIVATE_SCENES if chat else {"personal_cron"}):
        return {"commitments" if chat else "mood": "turn_scope_rejected"}

    now = chat.receipt.delivered_at if chat else snapshot.captured_at
    user, image = ("", "") if (chat and chat.self_initiated) else user_input
    reply = chat.receipt.clean_text if chat else ""
    self_initiated = bool(chat and chat.self_initiated)
    if (
        chat
        and not self_initiated
        and getattr(chat.receipt, "user_message_authored", False) is True
    ):
        user = chat.receipt.user_message
    failures: dict[str, str] = {}
    view = aftertaste = None
    handled = False
    turn_completed = False
    mood_error = ""

    def side_failure(component: str, exc: Exception, *, stage: str = "settle") -> None:
        error = "db_read_failed" if stage == "read" else "db_write_failed"
        failures[component] = error
        logger.warning(
            "sanae_mem: %s %s failed (%s)", component, stage, type(exc).__name__
        )
        runtime.status_store.write_maintenance(
            component,
            ok=False,
            stage=stage,
            error=error,
            track_recovery=True,
        )

    if chat:
        if not self_initiated:
            try:
                runtime.daily_context.settle_private_cue(
                    runtime.commitments, snapshot, chat
                )
            except (sqlite3.Error, OSError) as exc:
                side_failure("private_cue", exc)
            if not _record_rementions(runtime, snapshot, chat, user_input[0]):
                failures["delivered_rementions"] = "remention_failed"

            shown = snapshot.public_aftertaste
            if (
                shown
                and not snapshot.snapshot_unavailable
                and snapshot.captured_at <= now
            ):
                try:
                    live = PublicAftertaste(runtime.sqlite).current(
                        scope, now=now, config=runtime.live_group_config()
                    )
                except (sqlite3.Error, OSError) as exc:
                    side_failure("public_aftertaste", exc, stage="read")
                else:
                    if live and (shown.turn_id, shown.delivered_at) == (
                        live.turn_id,
                        live.delivered_at,
                    ):
                        aftertaste = shown

        try:
            view = turn_mood.read_head(scope)
            db_scope = (scope.data_dir, scope.profile_key)
            receipt_state = runtime.sqlite.fetchone(
                """SELECT EXISTS(SELECT 1 FROM inner_state_revisions
                                  WHERE profile_key=? AND turn_id=? AND source <> 'manual') AS handled,
                          EXISTS(SELECT 1 FROM session_reply_watermarks
                                  WHERE owner_key=? AND session_id=? AND turn_id=?) AS completed,
                          NOT EXISTS(SELECT 1 FROM session_reply_watermarks
                                      WHERE owner_key=? AND session_id=?
                                        AND (delivered_at>? OR turn_id=?)) AS fresh_spark""",
                (
                    scope.profile_key,
                    turn_id,
                    scope.write_owner_key,
                    scope.session_id,
                    turn_id,
                    scope.write_owner_key,
                    scope.session_id,
                    now,
                    turn_id,
                ),
            )
            assert receipt_state is not None
            handled = bool(receipt_state["handled"])
            turn_completed = bool(receipt_state["completed"])
            if self_initiated and turn_id.startswith("cron:"):
                parts = turn_id.split(":", 2)
                if (
                    len(parts) == 3
                    and parts[1]
                    and parts[2]
                    and runtime.sqlite.fetchone(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cron_state_settlements'"
                    )
                    is not None
                ):
                    cron_settled = runtime.sqlite.fetchone(
                        """SELECT mood_settled FROM cron_state_settlements
                           WHERE profile_key=? AND job_id=? AND execution_id=?""",
                        (scope.profile_key, parts[1], parts[2]),
                    )
                    if cron_settled is not None and bool(cron_settled["mood_settled"]):
                        handled = True
            if (
                snapshot.spark
                and not snapshot.snapshot_unavailable
                and not handled
                and receipt_state["fresh_spark"]
                and (view is None or view.head.revision_at <= now)
            ):
                spark_memory.consume_pending_spark(
                    scope.data_dir / "sanae.db",
                    db_scope,
                    owner_key=scope.write_owner_key,
                    exclude_turn_id=turn_id,
                    delivered_at=now,
                    displayed_spark_id=snapshot.spark.spark_id,
                )
        except (OSError, sqlite3.Error) as exc:
            logger.warning(
                "sanae_mem: spark settlement failed (%s)", type(exc).__name__
            )
            mood_error = "spark_consume_failed"

        experiences = ""
        if not snapshot.snapshot_unavailable:
            since = snapshot.mood.processed_at if snapshot.mood else None
            if (
                view
                and view.head.revision_at <= now
                and (not handled or snapshot.mood is None)
            ):
                since = view.head.processed_at
            try:
                experiences = collect_life_experiences(
                    home=scope.profile_home,
                    data_dir=scope.data_dir,
                    owner_key=scope.write_owner_key,
                    session_id=scope.session_id,
                    since=since,
                    through=now,
                    private_experience=scope.is_maintainer,
                    read_owners=scope.read_owner_keys,
                )
            except (OSError, sqlite3.Error) as exc:
                logger.warning(
                    "sanae_mem: life context failed (%s)", type(exc).__name__
                )
                mood_error = mood_error or "life_context_failed"

        if mood_error:
            turn_mood.record_failure(runtime, scope, now, mood_error)

    delivery_evidence = ""
    if self_initiated and not reply.strip():
        summaries: list[str] = []
        for row in tool_results:
            raw_content = row.get("content")
            if isinstance(raw_content, str):
                try:
                    parsed = json.loads(raw_content)
                except ValueError:
                    parsed = None
                if isinstance(parsed, Mapping) and parsed.get("summary"):
                    summaries.append(str(parsed["summary"]).strip())
        if summaries:
            delivery_evidence = "\n".join(summaries)
        elif chat is not None and chat.receipt.has_native_image is True:
            delivery_evidence = "已随本条主动消息发出图片。"

    payload: dict[str, object] = {
        "user": user,
        "delivered_reply": reply,
        "lived_experiences": experiences,
    }
    if delivery_evidence:
        payload["delivery_evidence"] = delivery_evidence
    prompts: list[str] = []
    previous = mood_axes.MoodAxes()
    revision = 0
    assessment = None
    sleep_assessment = None
    already_mood_settled = False
    skip_cron_mood = (
        chat is None
        and isinstance(completion, CronRunCompletion)
        and not experiences.strip()
        and not completion.confirmed_outbound.strip()
        and not (completion.free_think and completion.free_think.findings)
    )
    if (
        mood
        and not skip_cron_mood
        and not handled
        and not mood_error
        and scope.write_owner_key
        and scope.profile_key
    ):
        if is_compaction_summary_text(user) or is_compaction_summary_text(reply):
            logger.warning("sanae_mem: inner_state skipped (compaction_summary_leak)")
        else:
            try:
                if chat is None:
                    view = turn_mood.read_head(scope)
                already_mood_settled = (
                    view is not None
                    and view.private is not None
                    and bool(turn_id)
                    and view.private.turn_id == turn_id
                    and view.private.source != "manual"
                )
                if not turn_mood.is_stale_mood(view, turn_id, now):
                    revision = view.revision if view else 0
                    previous = turn_mood.effective_axes(
                        view, now, internal=chat is None
                    )
                    mood_payload = dict(payload)
                    assessment, prompt = turn_mood.prepare_mood_prompt(
                        runtime,
                        snapshot,
                        view,
                        previous,
                        now,
                        mood_payload,
                        image,
                        self_initiated=self_initiated,
                    )
                    sleep_assessment = assessment
                    payload = mood_payload
                    prompts.append(prompt)
                elif (
                    not already_mood_settled
                    and chat is not None
                    and scope.is_maintainer
                    and (self_initiated or not snapshot.snapshot_unavailable)
                ):
                    # A newer mood revision already landed, so skip mood commit
                    # while still assessing sleep_plan / activity_load for this delivery.
                    sleep_previous = turn_mood.effective_axes(view, now, internal=False)
                    sleep_assessment, _ = turn_mood.prepare_mood_prompt(
                        runtime,
                        snapshot,
                        view,
                        sleep_previous,
                        now,
                        dict(payload),
                        image,
                        self_initiated=self_initiated,
                    )
            except inner_state._InvalidFlashOutput as exc:
                mood_error = turn_mood.record_failure(
                    runtime, scope, now, exc.reason
                ).error_code
            except (OSError, sqlite3.Error) as exc:
                logger.warning(
                    "sanae_mem: mood preparation failed (%s)", type(exc).__name__
                )
                mood_error = turn_mood.record_failure(
                    runtime, scope, now, "read_error"
                ).error_code

    def authorized() -> bool:
        if chat is None:
            return True
        live = runtime.turn_authority(
            scope.session_id, turn_id=turn_id, refresh_private=True
        )
        if live.can_collect_inner and snapshot_scope_matches(scope, live.scope):
            return True
        logger.warning(
            "sanae_mem: private settlement stopped after the turn's authority changed"
        )
        return False

    if not authorized():
        return {
            **failures,
            "mood": "turn_authority_changed",
            "commitments": "turn_authority_changed",
        }
    axes = assessment.axes if assessment else None
    if axes is not None and (
        sensation := turn_mood.physical_feeling(
            turn_mood.physiology(runtime, scope, now),
            playful=axes.head.tension == "play",
            now=now,
        )
    ):
        payload["physical_feeling"] = sensation
        prompts.append(
            "有 physical_feeling 时，用自己的话把这一刻的体感顺着心绪写进去。"
        )

    impression_prep = None
    if chat and not self_initiated:
        impression_prep = impressions.prepare_impression(
            runtime.settings.persona,
            scope,
            snapshot,
            chat,
            payload,
            manual_baselines=delivered_manual_baselines(chat.receipt.transcript),
            raised_defense=bool(
                axes
                and previous.private
                and axes.private
                and axes.private.defense > previous.private.defense
                and revision == (snapshot.mood.revision if snapshot.mood else 0)
            ),
        )
        if impression_prep is not None:
            prompts.append(impression_prep.system_prompt)
    curiosity_prep = (
        curiosity.prepare_curiosity(
            scope, snapshot, completion, payload, experiences=experiences
        )
        if settle_threads
        else None
    )
    if curiosity_prep is not None:
        prompts.append(curiosity_prep.system_prompt)
    if aftertaste is not None:
        prompts.append(_AFTERTASTE_FLASH_PROMPT)
        payload["displayed_public_aftertaste"] = aftertaste.text
    fields: Mapping[str, object] = {}
    flash_error = ""
    if prompts:
        if axes is None:
            prompts.insert(0, "只输出一个合法 JSON 对象，各字段按要求各自整理。")
        flash = request_state_flash(
            runtime.runtime_llm(), system_prompt="\n\n".join(prompts), payload=payload
        )
        flash_error = flash.error
        if not flash_error:
            fields = flash.fields
        if not authorized():
            return {
                **failures,
                "mood": "turn_authority_changed",
                "commitments": "turn_authority_changed",
            }
    mood_written = False
    if axes is not None:
        mood_result = (
            turn_mood.record_failure(runtime, scope, now, flash_error)
            if flash_error
            else turn_mood.commit_mood(
                runtime,
                snapshot,
                completion,
                now,
                revision,
                previous,
                axes,
                fields,
                user,
                experiences,
                turn_event_ids,
            )
        )
        mood_error, mood_written = mood_result.error_code, mood_result.written
    # Charge physiology and record goodnight only after mood commits (or when a
    # concurrent mood revision skipped commit while sleep_assessment ran, or mood
    # is disabled on this turn). If mood Flash fails, nothing was charged yet.
    if (
        not handled
        and not already_mood_settled
        and not mood_error
        and (chat is not None or mood)
        and (
            not mood
            or mood_written
            or sleep_assessment is not None
            or (
                chat is None
                and isinstance(completion, CronRunCompletion)
                and skip_cron_mood
            )
        )
    ):
        sleep_plan = (
            sleep_assessment.sleep_plan
            if sleep_assessment and chat is not None and scope.is_maintainer
            else "no"
        )
        turn_mood.physiology(
            runtime,
            scope,
            now,
            activity=DeliveredActivity(
                now,
                load=sleep_assessment.activity_load if sleep_assessment else "ordinary",
                goodnight=sleep_plan == "confirmed",
                nap=sleep_plan == "nap",
                event_kind=turn_mood.confirmed_activity(completion),
                interrupts_quiet=(
                    not isinstance(completion, CronRunCompletion)
                    or completion.interrupts_quiet
                ),
            ),
        )
    if chat:
        if not self_initiated:
            if mood_written and impression_prep and impression_prep.guarded:
                impressions.record_guarded_exchange(
                    runtime.status_store,
                    scope,
                    impression_prep.guarded,
                    fields.get("guarded_exchange_quotes"),
                )
            impression = impressions.settle_impression(
                runtime.status_store,
                runtime.runtime_llm(),
                scope,
                snapshot,
                chat,
                fields,
                prep=impression_prep,
                flash_error=flash_error,
            )
            if impression.status == "failed" or impression.error_code in {
                "cas_conflict",
                "impression_cas_conflict",
            }:
                failures["impression"] = impression.error_code
        if not (self_initiated and turn_completed):
            authored = chat.authored_user_message
            commitment = runtime.commitments.settle_delivered_turn(
                ""
                if self_initiated
                else (user_input[0] if authored is None else authored).strip(),
                reply,
                owner_key=scope.write_owner_key,
                turn_id=turn_id,
                tool_results=tool_results,
                delivered_at=now,
                authored_user_message=authored,
                require_pending=self_initiated
                and not reply.strip()
                and bool(tool_results),
            )
            if commitment.error or commitment.rejected:
                failures["commitments"] = commitment.error or "turn_scope_rejected"
        if not mood_error and "commitments" not in failures and not turn_completed:
            try:
                runtime.sqlite.execute(
                    "INSERT INTO session_reply_watermarks(owner_key, session_id, platform, delivered_at, turn_id) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(owner_key, session_id) DO UPDATE SET "
                    "platform=excluded.platform, turn_id=excluded.turn_id, delivered_at=excluded.delivered_at "
                    "WHERE excluded.delivered_at >= session_reply_watermarks.delivered_at "
                    "AND excluded.turn_id <> session_reply_watermarks.turn_id",
                    (
                        scope.write_owner_key,
                        scope.session_id,
                        scope.chat.platform,
                        now,
                        turn_id,
                    ),
                )
            except sqlite3.Error as exc:
                logger.warning(
                    "sanae_mem: reply watermark failed (%s)", type(exc).__name__
                )
                mood_error = "watermark_write_failed"
                turn_mood.record_failure(runtime, scope, now, mood_error)
        if (
            self_initiated
            and not handled
            and not mood_error
            and "commitments" not in failures
            and turn_id.startswith("cron:")
        ):
            parts = turn_id.split(":", 2)
            if (
                len(parts) == 3
                and parts[1]
                and parts[2]
                and runtime.sqlite.fetchone(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cron_state_settlements'"
                )
                is not None
            ):
                runtime.sqlite.execute(
                    """UPDATE cron_state_settlements
                       SET mood_settled=1
                       WHERE profile_key=? AND job_id=? AND execution_id=?""",
                    (scope.profile_key, parts[1], parts[2]),
                )
        if not self_initiated and (
            error := runtime.daily_context.record_delivery(
                snapshot, chat, user_input, authorized
            )
        ):
            failures["daily"] = error
    if curiosity_prep is not None:
        curiosity_error = curiosity.settle_curiosity(
            runtime.daily_context,
            runtime.status_store,
            scope,
            snapshot,
            completion,
            curiosity_prep,
            fields,
            flash_error=flash_error,
        )
        if curiosity_error:
            failures["curiosity"] = curiosity_error
    if mood and mood_error:
        failures["mood"] = mood_error
    quote = fields.get("public_aftertaste_quote")
    if (
        aftertaste is not None
        and isinstance(quote, str)
        and len(quote.strip()) >= 4
        and quote in reply
    ):
        try:
            PublicAftertaste(runtime.sqlite).consume(
                scope, aftertaste, delivered_at=now
            )
        except (OSError, sqlite3.Error) as exc:
            side_failure("public_aftertaste", exc)
    return failures
