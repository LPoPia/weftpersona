from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ..governance.account_binding import current_profile
from ..governance.group_scope import GroupGrant, member_impression_owner, member_impression_read_owners
from ..governance.free_think_state import current_personal_cron
from ..infra.mood_axes import live_axes
from .state.free_think_material import familiar_material
from ..storage.inner_state_store import read_free_think_axes
from ..governance.prompt_presenter import render_impression, render_private_or_cron_turn
from ..governance.source_context import current_chat_scope, source_json
from ..domains.commitments import Commitments
from ..governance.memory_axis import MemoryAxis
from sanae_mem.infra.decision_client import DecisionEngine
from ..infra.contracts import CasConflictError
from ..infra.status_store import ComponentFailure, StatusStore
from ..infra.host_bridge import current_cron_binding, is_delegated_child_turn
from ..storage import background_tasks
from ..storage.impression_store import (
    Impression, compose_impression_sections, read_impression, read_impression_snapshot, write_impression,
)
from ..storage.sqlite_facade import SqliteFacade
from .daily_inputs import delivered_user_input
from .daily_context import DailyContext
from .daily_state import DailyState
from .inner_state import InnerStatePersona, InnerStateService
from .inner_state_spark import consume_pending_spark
from ..storage.inner_state_store import InnerStateTarget
from .life_context import collect_life_experiences
from .night_meme import delivered_exchange_proof
from .previous_session import PreviousSessionQuery, read_previous_session_tail
from .private_cues import PrivateCues
from .public_aftertaste import PublicAftertaste
from sanae_mem.cognitive.state.activity_slot import ActivitySlot
from sanae_mem.cognitive.state.bridge_recall import BridgeRecall
from sanae_mem.cognitive.state.commitment_slot import CommitmentSlot
from sanae_mem.cognitive.state.contracts import (
    ChatDeliveryCompletion,
    ImpressionSnapshot,
    SlotSettleOutcome,
    TurnScene,
    StateRenderContext,
    TurnScope,
    TurnStateSnapshot,
)
from sanae_mem.cognitive.state.curiosity_slot import CuriositySlot, CuriositySlotDependencies
from sanae_mem.cognitive.state.flash import StateFlashModel
from sanae_mem.cognitive.state.hub import StateHub, StateHubSettleResult
from sanae_mem.cognitive.state.impression_slot import ImpressionSlot, ImpressionSlotDependencies
from sanae_mem.cognitive.state.mood_slot import MoodSlot
from sanae_mem.cognitive.state.partner_daily_slot import PartnerDailySlot
from sanae_mem.cognitive.state.turn_snapshot import (
    effective_snapshot_turn_id,
    get_scoped_turn_snapshot,
    get_turn_snapshot,
    record_turn_read_failures,
    snapshot_scope_matches,
    update_turn_snapshot,
)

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


class InnerTurnScope(Protocol):
    @property
    def data_dir(self) -> Path: ...
    @property
    def daily_profile_key(self) -> str: ...
    @property
    def read_owner_keys(self) -> tuple[str, ...]: ...
    def home_path(self) -> Path: ...
    def inner_persona(self) -> InnerStatePersona: ...
    def private_inner_turn_owner(self, session_id: str) -> str: ...
    def authorized_personal_cron_owner(self, session_id: str) -> str: ...
    def is_configured_private_owner(self) -> bool: ...
    def group_scope_grant(self) -> GroupGrant | None: ...
    def live_group_config(self) -> Mapping[str, object] | None: ...


@dataclass(frozen=True)
class VerifiedDeliveryOutcome:
    """Aggregated Step-5 settlement result from ``StateHub.settle_turn``."""

    daily_recorded: bool
    daily_reason: str
    commitments_updated: bool
    inner_state_updated: bool
    hub_result: StateHubSettleResult | None = None


class InnerWiring:
    def __init__(
        self,
        sqlite: SqliteFacade,
        *,
        scope: InnerTurnScope,
        inner_state: InnerStateService,
        memory_axis: MemoryAxis,
        mood: MoodSlot,
        current_model: Callable[[], StateFlashModel | None],
        status: StatusStore,
        daily_state: DailyState,
        daily_context: DailyContext,
        commitments: Commitments,
    ) -> None:
        self._sqlite = sqlite
        self._scope = scope
        self._inner_state = inner_state
        self._memory_axis = memory_axis
        self._status = status
        self._public_aftertaste = PublicAftertaste(sqlite)
        self._private_cues = PrivateCues(sqlite, daily_state, commitments)
        self._bridge_recall = BridgeRecall(sqlite, None)
        self._state_hub = StateHub(
            mood=mood,
            impression=ImpressionSlot(
                ImpressionSlotDependencies(
                    current_model=current_model,
                    partner_name=lambda: scope.inner_persona().partner_name,
                    partner_role=lambda: scope.inner_persona().partner_role,
                    partner_pronoun=lambda: scope.inner_persona().partner_pronoun,
                    write_maintenance_status=status.write_maintenance,
                )
            ),
            activity=ActivitySlot(),
            commitment=CommitmentSlot(commitments),
            partner_daily=PartnerDailySlot(daily_context, status),
            curiosity=CuriositySlot(
                CuriositySlotDependencies(
                    daily_state=daily_state,
                    write_maintenance_status=status.write_maintenance,
                )
            ),
            current_model=current_model,
        )

    @property
    def state_hub(self) -> StateHub:
        return self._state_hub

    def reconfigure_decision_engine(
        self, engine: DecisionEngine | None, *, confidence_floor: float,
    ) -> None:
        self._bridge_recall.reconfigure_decision_engine(engine)
        self._state_hub.mood.reconfigure_decision_engine(engine, confidence_floor=confidence_floor)

    def cron_inner_scope(
        self, *, session_id: str, synthetic: bool,
    ) -> tuple[str, str] | None:
        if synthetic or not session_id:
            return None
        owner = self._scope.authorized_personal_cron_owner(session_id)
        return (owner, self._scope.daily_profile_key) if owner else None

    def inner_turn_scope(
        self, *, session_id: str, turn_id: str, synthetic: bool = False,
    ) -> tuple[str, str] | None:
        if synthetic or not turn_id or turn_id == "system-prompt" or not session_id:
            return None
        owner = self._scope.private_inner_turn_owner(session_id)
        return (owner, self._scope.daily_profile_key) if owner else None

    def current_turn_context(
        self, *, session_id: str, turn_id: str, synthetic: bool, sender_id: str,
        sender_id_alt: str, durable_native_thread: bool, authored_user_message: str | None = None,
    ) -> str:
        person_scope = self.inner_turn_scope(session_id=session_id, turn_id=turn_id, synthetic=synthetic)
        cron_scope = None if person_scope is not None else self.cron_inner_scope(
            session_id=session_id, synthetic=synthetic,
        )
        scope = person_scope or cron_scope
        if scope is None:
            return ""
        target = self._inner_state.inner_state_target()
        background_tasks.wait_for_pending_updates((target[0], target[1], "cron" if cron_scope is not None else "private"))
        person_scope = self.inner_turn_scope(session_id=session_id, turn_id=turn_id, synthetic=synthetic)
        cron_scope = None if person_scope is not None else self.cron_inner_scope(
            session_id=session_id, synthetic=synthetic,
        )
        scope = person_scope or cron_scope
        if scope is None:
            return ""
        is_cron = cron_scope is not None
        current_owner = scope[0]
        is_maintainer = not is_cron and self._scope.is_configured_private_owner()
        persona = self._scope.inner_persona()
        partner_name = persona.partner_name
        partner_role = persona.partner_role
        sender_label = "" if is_cron else str(sender_id or sender_id_alt or current_owner[:8])
        if not is_cron and is_maintainer:
            partner_name = partner_name or sender_label
        view = StateRenderContext(
            is_maintainer=is_maintainer,
            partner_name=partner_name,
            partner_role=partner_role,
            sender_label=sender_label,
            include_impression=not durable_native_thread,
        )

        home_path = self._scope.home_path()
        delegated_child = is_delegated_child_turn()
        effective_tid = effective_snapshot_turn_id(home_path, session_id, turn_id)
        if is_cron and not delegated_child:
            binding = current_cron_binding()
            if binding is not None and binding[0] == session_id:
                _, job_id, execution_id = binding
                effective_tid = f"cron:{job_id}:{execution_id}"
        chat_scope = current_chat_scope()
        scene: TurnScene = (
            "personal_cron"
            if is_cron
            else ("private_maintainer" if is_maintainer else "private_external")
        )
        turn_scope = TurnScope(
            profile_home=home_path.resolve(),
            data_dir=self._scope.data_dir.resolve(),
            profile_key=self._scope.daily_profile_key,
            session_id=session_id,
            turn_id=effective_tid,
            scene=scene,
            read_owner_keys=self._scope.read_owner_keys,
            write_owner_key=current_owner,
            is_maintainer=is_maintainer,
            is_delegated_child=delegated_child,
            durable_native_thread=durable_native_thread,
            platform=chat_scope.platform or ("cron" if is_cron else ""),
            profile=current_profile(home_path, chat_scope),
            session_key=chat_scope.session_key,
            scope_id=chat_scope.scope_id,
            chat_type=chat_scope.chat_type or ("cron" if is_cron else ""),
            chat_id=chat_scope.chat_id,
            thread_id=chat_scope.thread_id,
            sender_id=chat_scope.actor,
            sender_id_alt=chat_scope.actor_alt,
            is_bot=chat_scope.is_bot,
        )

        cached = get_scoped_turn_snapshot(turn_scope)
        aftertaste = self._public_aftertaste.current(
            turn_scope, now=time.time(), config=self._scope.live_group_config() if not is_cron else None,
        )
        if cached is not None and cached.heart_collected:
            current_snapshot = update_turn_snapshot(
                turn_scope,
                merge=lambda entry: replace(
                    entry, snapshot=replace(entry.snapshot, public_aftertaste=aftertaste),
                ),
            ).snapshot
            blocks = render_private_or_cron_turn(
                current_snapshot,
                self._state_hub.render_blocks(current_snapshot, view),
                view,
                include_previous_tail=not delegated_child,
            )
            return "\n\n".join(blocks)

        captured_at = time.time()
        collected = self._state_hub.collect_snapshot(
            turn_scope, authored_user_message=authored_user_message,
        )
        try:
            if not self._state_hub.mood.decision_enabled:
                cues = self._private_cues.prepare(
                    collected, authored_user_message, now=captured_at, decision_enabled=False,
                )
                collected = replace(collected, private_cue=cues.literal or cues.fallback)
            else:
                deep_sea_candidate = self._bridge_recall.collect_deep_sea(
                    turn_scope, collected, authored_user_message, now=captured_at,
                )
                if deep_sea_candidate is not None:
                    collected = replace(
                        collected, private_cue=None, bridge_recall=deep_sea_candidate,
                        spark=None, displayed_spark_id="",
                    )
                else:
                    cues = self._private_cues.prepare(
                        collected, authored_user_message, now=captured_at, decision_enabled=True,
                    )
                    bridge_candidate = None if cues.literal is not None else self._bridge_recall.collect(
                        turn_scope, collected, authored_user_message, now=captured_at,
                    )
                    collected = replace(
                        collected,
                        private_cue=cues.literal or (None if bridge_candidate is not None else cues.fallback),
                        bridge_recall=bridge_candidate,
                        spark=None,
                        displayed_spark_id="",
                    )
        except sqlite3.Error as exc:
            logger.warning("sanae_mem: private cue read failed (%s)", type(exc).__name__)
            record_turn_read_failures(turn_scope, (ComponentFailure("private_cue", "collect", "db_read_failed"),))
        if is_cron and not delegated_child:
            config = self._scope.live_group_config()
            identity = current_personal_cron(config, session_id) if config is not None else None
            if identity is not None and identity.is_free_think and identity.owner_key == current_owner:
                collected = self.collect_free_think(collected)
        previous_tail = ""
        if not is_cron and not delegated_child:
            previous_tail = read_previous_session_tail(
                PreviousSessionQuery(
                    home=home_path,
                    current_session_id=session_id,
                    current_owner=current_owner,
                    read_owners=self._scope.read_owner_keys,
                    scope=chat_scope,
                    is_maintainer=is_maintainer,
                    partner_name=partner_name,
                )
            ).strip()

        merged_snapshot = update_turn_snapshot(
            turn_scope,
            merge=lambda entry: entry if entry.heart_collected else replace(
                entry,
                snapshot=replace(
                    collected,
                    previous_session_tail=previous_tail,
                    recalled_events_text=entry.snapshot.recalled_events_text,
                    recalled_event_ids=entry.snapshot.recalled_event_ids,
                    recall_via=entry.snapshot.recall_via,
                    gap_continuation=entry.snapshot.gap_continuation,
                    inbound_memes=entry.snapshot.inbound_memes,
                    inbound_image_record_ids=entry.snapshot.inbound_image_record_ids,
                    inbound_image_asset_ids=entry.snapshot.inbound_image_asset_ids,
                    available_sticker_titles=entry.snapshot.available_sticker_titles,
                    captured_at=captured_at,
                    public_aftertaste=aftertaste,
                ),
                heart_collected=True,
            ),
        ).snapshot

        blocks = render_private_or_cron_turn(
            merged_snapshot,
            self._state_hub.render_blocks(merged_snapshot, view),
            view,
            include_previous_tail=not delegated_child,
        )
        return "\n\n".join(blocks)

    def collect_free_think(self, snapshot: TurnStateSnapshot) -> TurnStateSnapshot:
        scope = snapshot.scope
        try:
            axes = read_free_think_axes(scope.data_dir / "sanae.db", scope.profile_key, scope.write_owner_key)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: free think axes read failed (%s)", type(exc).__name__)
            self._status.write_maintenance("free_think", ok=False, stage="axes", error=type(exc).__name__)
            return replace(snapshot, free_think_mode="quiet", recent_activities=(), curiosity_threads=())

        now = time.time()
        live = live_axes(axes.head, axes.private, now)
        defense = live.private.defense if live.private is not None else 0
        if defense >= 20 or live.head.mood <= -45 or live.head.tension not in {"play", "relaxed"}:
            return replace(snapshot, free_think_mode="quiet", recent_activities=(), curiosity_threads=())
        if live.head.focus_out >= 35:
            return replace(snapshot, free_think_mode="explore")

        try:
            recent = familiar_material(scope.data_dir / "sanae.db", scope, now)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: free think material read failed (%s)", type(exc).__name__)
            self._status.write_maintenance("free_think", ok=False, stage="material", error=type(exc).__name__)
            return replace(snapshot, free_think_mode="explore")
        return replace(snapshot, free_think_mode="wander", free_think_familiar=recent)

    def group_impression_target(self, grant: GroupGrant | None) -> tuple[Path, str, str] | None:
        """The member impression row of this group turn, or ``None`` when not authorized.

        It lives under the exact group/thread owner plus the trusted person label, so the same
        person in two groups, in a sibling thread or in a private chat keeps separate rows, and a
        group row never becomes a private read.
        """
        owner = member_impression_owner(grant)
        if not owner:
            return None
        return (self._scope.data_dir, self._scope.daily_profile_key, owner)

    def tool_impression(
        self, *, operation: object, text: object, session_id: str, turn_id: str, synthetic: bool,
    ) -> dict[str, str]:
        grant = self._scope.group_scope_grant()
        group_target = self.group_impression_target(grant)
        if grant is not None and group_target is not None:
            if operation == "read":
                # A real thread also reads the shared parent's row about this same member.
                state = read_impression(
                    group_target, owners=member_impression_read_owners(grant)[1:])
                return {"text": state.text if state is not None else ""}
            if operation == "write":
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("请写下我对他的印象。")
                # The row only ever grows under this scene's own write owner, and it keeps the
                # real speaker/chat/thread/message of this turn as its provenance.
                try:
                    state = write_impression(
                        group_target, text.strip(), turn_id=turn_id,
                        source_context=source_json(grant.source))
                except CasConflictError as exc:
                    logger.warning("sanae_mem: group impression CAS conflict (%s)", exc)
                    self._inner_state.record_inner_state_failure(
                        "impression_cas_conflict",
                        session_id=session_id,
                        target=self._inner_state.inner_state_target(),
                    )
                    raise
                return {"text": state.text, "note": "我已记下新版，下一轮就能带上。"}
            raise ValueError("请选择 read 或 write。")
        # The host memory tool router binds the current session in its trusted
        # envelope; it does not always forward a turn_id to provider tools.
        chat = current_chat_scope()
        owner = self._scope.private_inner_turn_owner(session_id or chat.session_id)
        if not owner or synthetic or turn_id == "system-prompt" or is_delegated_child_turn():
            raise PermissionError("对他的印象只在本人的私聊中使用。")
        profile = self._scope.daily_profile_key
        target = (self._inner_state.inner_state_target()[0], profile, owner)
        if operation == "read":
            read = read_impression_snapshot(
                target, owners=self._scope.read_owner_keys, include_night_recent=True,
            )
            state = read.impression
            if not read.habit_recent:
                return {"text": state.text if state is not None else ""}
            ordinary = read.projected_recent
            if ordinary is None:
                ordinary = state.recent if state else ""
            recent = "\n".join(filter(None, (ordinary, read.habit_recent)))
            return {"text": compose_impression_sections(state.baseline if state else "", recent)}
        if operation == "write":
            if not isinstance(text, str) or not text.strip():
                raise ValueError("请写下我对他的印象。")
            return {"impression_proposal": text.strip(), "note": "已提交手写稿，回复送达后核对。"}
        raise ValueError("请选择 read 或 write。")

    def tool_inner_state(
        self, *, operation: object, text: object, session_id: str, turn_id: str, synthetic: bool,
    ) -> dict[str, str]:
        person_scope = self.inner_turn_scope(session_id=session_id, turn_id=turn_id, synthetic=synthetic)
        cron_scope = None if person_scope is not None else self.cron_inner_scope(
            session_id=session_id, synthetic=synthetic,
        )
        scope = person_scope or cron_scope
        if scope is None:
            raise PermissionError("心里话只在本人的私聊中使用。")
        internal = cron_scope is not None
        if operation == "read":
            return {"text": self._inner_state.render_inner_state(
                target=self._inner_state.inner_state_target(), owner_key=scope[0], session_id=session_id,
                internal=internal,
            )}
        if operation == "write":
            if not isinstance(text, str) or not text.strip():
                raise ValueError("请写下我此刻的心里话。")
            if internal:
                binding = current_cron_binding()
                if not binding:
                    raise PermissionError("当前自由放空执行身份未通过核验。")
                _, job_id, execution_id = binding
                turn_id = f"cron:{job_id}:{execution_id}"
            try:
                state = self._inner_state.write_inner_state(
                    text, turn_id=turn_id, owner_key=scope[0], internal=internal)
            except CasConflictError as exc:
                logger.warning("sanae_mem: inner_state CAS conflict (%s)", exc)
                self._inner_state.record_inner_state_failure(
                    "inner_state_cas_conflict",
                    session_id=session_id,
                    target=self._inner_state.inner_state_target(),
                )
                raise
            return {"text": state.text}
        raise ValueError("请选择 read 或 write。")

    def _write_reply_watermark(
        self, *, owner_key: str, session_id: str, delivered_at: float, turn_id: str,
        target: tuple[Path, str],
    ) -> bool:
        try:
            self._sqlite.execute(
                "INSERT INTO session_reply_watermarks(owner_key, session_id, platform, delivered_at, turn_id) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(owner_key, session_id) DO UPDATE SET "
                "platform=excluded.platform, turn_id=excluded.turn_id, delivered_at=excluded.delivered_at "
                "WHERE excluded.delivered_at >= session_reply_watermarks.delivered_at "
                "AND excluded.turn_id <> session_reply_watermarks.turn_id",
                (owner_key, session_id, current_chat_scope().platform, delivered_at, turn_id),
            )
        except sqlite3.Error as exc:
            logger.warning("sanae_mem: session reply watermark write failed (%s)", type(exc).__name__)
            self._inner_state.record_inner_state_failure("watermark_write_failed", session_id=session_id, target=target)
            return False
        return True

    def settle_group_impression(
        self,
        *,
        target: tuple[Path, str, str],
        base: Impression | None,
        candidate: Mapping[str, object],
        turn_id: str,
        now: float,
        user_text: str,
        assistant_text: str,
        source_context: str,
        session_id: str,
    ) -> SlotSettleOutcome:
        """Route group member impression writes through Layer-3A ``ImpressionSlot``."""
        data_dir, profile_key, write_owner = target
        scope = TurnScope(
            profile_home=self._scope.home_path().resolve(),
            data_dir=data_dir,
            profile_key=profile_key,
            session_id=session_id,
            turn_id=turn_id,
            scene="managed_group",
            write_owner_key=write_owner,
            platform="group",
            chat_type="group",
            chat_id=write_owner,
        )
        imp_snap = (
            ImpressionSnapshot(
                owner_key=write_owner,
                display_revision=base.revision,
                write_owner_head_revision=base.revision,
                text=base.text,
                baseline=base.baseline,
                recent=base.recent,
                recent_updated_at=base.recent_updated_at,
                updated_at=base.updated_at,
                speaker=base.speaker,
                evidence=base.evidence,
                turn_id=base.turn_id,
                source_context=base.source_context,
            )
            if base is not None
            else None
        )
        snapshot = TurnStateSnapshot(scope=scope, impression=imp_snap, captured_at=now)
        completion = ChatDeliveryCompletion(
            profile_home=scope.profile_home,
            session_id=session_id,
            turn_id=turn_id,
            platform="group",
            chat_type="group",
            chat_id=write_owner,
            sender_id=write_owner,
            user_message=user_text,
            assistant_response=assistant_text,
            delivered_at=now,
            user_message_authored=True,
        )
        return self._state_hub.impression.settle(
            scope,
            snapshot,
            completion,
            {"impression": candidate, "_impression_source_context": source_context},
        )

    def private_delivery_turn_scope(self, *, session_id: str, turn_id: str) -> TurnScope | None:
        scope = self.inner_turn_scope(session_id=session_id, turn_id=turn_id)
        if scope is None:
            return None
        data_dir, profile_key = self._inner_state.inner_state_target()
        chat = current_chat_scope()
        is_maintainer = self._scope.is_configured_private_owner()
        return TurnScope(
            profile_home=self._scope.home_path().resolve(),
            data_dir=data_dir.resolve(),
            profile_key=profile_key,
            session_id=session_id,
            turn_id=turn_id,
            scene="private_maintainer" if is_maintainer else "private_external",
            read_owner_keys=self._scope.read_owner_keys,
            write_owner_key=scope[0],
            is_maintainer=is_maintainer,
            is_delegated_child=is_delegated_child_turn(),
            platform=chat.platform,
            chat_type=chat.chat_type,
            chat_id=chat.chat_id,
            thread_id=chat.thread_id,
            sender_id=chat.actor,
            sender_id_alt=chat.actor_alt,
        )

    def settle_verified_delivery(
        self,
        *,
        session_id: str,
        turn_id: str,
        user_message: str,
        assistant_response: str,
        delivered_at: float,
        has_native_image: bool = False,
        displayed_spark_id: str | None = None,
        snapshot_unavailable: bool = False,
        snapshot: TurnStateSnapshot | None = None,
        completion: ChatDeliveryCompletion | None = None,
        enabled_slots: frozenset[str] | None = None,
        plugin_user_context: str = "",
        clean_user_text: str = "",
        tool_results: Sequence[Mapping[str, object]] = (),
        turn_event_ids: Sequence[int] = (),
    ) -> VerifiedDeliveryOutcome:
        """Settle the delivered turn's Step-5 state slots via ``StateHub``."""
        effective_scope = self.private_delivery_turn_scope(session_id=session_id, turn_id=turn_id)
        if effective_scope is None:
            return VerifiedDeliveryOutcome(
                daily_recorded=False,
                daily_reason="daily_skipped",
                commitments_updated=False,
                inner_state_updated=False,
            )
        target = self._inner_state.inner_state_target()
        record_failure = self._inner_state.record_inner_state_failure
        private_experience = effective_scope.is_maintainer
        home_path = effective_scope.profile_home
        owner = effective_scope.write_owner_key

        if snapshot is None:
            cached = get_turn_snapshot(home_path, session_id, turn_id)
            snapshot = cached.snapshot if cached is not None else None
        prior_scope_changed = snapshot is not None and not snapshot_scope_matches(
            snapshot.scope, effective_scope,
        )
        if snapshot is None or prior_scope_changed:
            effective_snapshot = TurnStateSnapshot(
                scope=effective_scope, captured_at=delivered_at, snapshot_unavailable=True,
            )
        else:
            effective_scope = replace(
                effective_scope, durable_native_thread=snapshot.scope.durable_native_thread,
            )
            effective_snapshot = replace(snapshot, scope=effective_scope)

        if snapshot_unavailable and not effective_snapshot.snapshot_unavailable:
            effective_snapshot = replace(effective_snapshot, snapshot_unavailable=True)

        displayed = effective_snapshot.public_aftertaste
        if displayed is not None:
            current = self._public_aftertaste.current(
                effective_scope, now=delivered_at, config=self._scope.live_group_config(),
            )
            if (
                current is None or current.turn_id != displayed.turn_id
                or current.delivered_at != displayed.delivered_at
                or effective_snapshot.snapshot_unavailable
                or not effective_snapshot.captured_at <= delivered_at
            ):
                effective_snapshot = replace(effective_snapshot, public_aftertaste=None)

        effective_completion = (
            completion
            if completion is not None
            else ChatDeliveryCompletion(
                profile_home=home_path,
                session_id=session_id,
                turn_id=turn_id,
                platform=effective_scope.platform or "private",
                chat_type=effective_scope.chat_type or "dm",
                chat_id=effective_scope.chat_id or owner,
                sender_id=effective_scope.sender_id or owner,
                user_message=user_message,
                assistant_response=assistant_response,
                delivered_at=delivered_at,
                has_native_image=has_native_image,
            )
        )
        extra_context: dict[str, object] = {
            "_plugin_user_context": "" if prior_scope_changed else plugin_user_context,
            "_clean_user_text": clean_user_text,
            "_tool_results": tuple(tool_results),
            "_turn_event_ids": tuple(turn_event_ids),
        }

        snapshot_unavailable = effective_snapshot.snapshot_unavailable
        cue_ok = True
        if completion is not None:
            try:
                self._private_cues.settle(effective_snapshot, completion)
            except (sqlite3.Error, OSError) as exc:
                cue_ok = False
                logger.warning("sanae_mem: private cue settlement failed (%s)", type(exc).__name__)
                self._status.write_maintenance(
                    "private_cue", ok=False, stage="settle", error="db_write_failed", track_recovery=True,
                )
        active = enabled_slots
        if active is None:
            active = frozenset(slot.slot_name for slot in self._state_hub.slots)
        mood_error = ""
        previous = None
        already_processed = False
        try:
            previous = self._inner_state.latest_inner_state(target=target)
            already_processed = self._sqlite.fetchone(
                "SELECT 1 FROM inner_state_revisions "
                "WHERE profile_key=? AND turn_id=? AND source <> 'manual' LIMIT 1",
                (target[1], turn_id),
            ) is not None
            if not already_processed and not snapshot_unavailable:
                watermark = self._sqlite.fetchone(
                    "SELECT delivered_at, turn_id FROM session_reply_watermarks "
                    "WHERE owner_key=? AND session_id=?",
                    (owner, session_id),
                )
                stale_receipt = (
                    (previous is not None and previous.revision_at > delivered_at)
                    or (
                        watermark is not None
                        and (
                            float(watermark["delivered_at"] or 0.0) > delivered_at
                            or (bool(turn_id) and str(watermark["turn_id"] or "") == turn_id)
                        )
                    )
                )
                if not stale_receipt:
                    consume_pending_spark(
                        target[0] / "sanae.db",
                        target,
                        owner_key=owner,
                        exclude_turn_id=turn_id,
                        delivered_at=delivered_at,
                        displayed_spark_id=displayed_spark_id,
                    )
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: pending spark consume failed (%s)", type(exc).__name__)
            record_failure("spark_consume_failed", session_id=session_id, target=target)
            mood_error = "spark_consume_failed"

        user_text, image_context = delivered_user_input(
            user_message, has_native_image=has_native_image,
        )
        remention_ok = True
        if user_text.strip():
            try:
                remention_res = self._memory_axis.record_delivered_rementions(
                    owner_key=owner, user_text=user_text, assistant_text=assistant_response,
                    turn_id=turn_id, delivered_at=delivered_at,
                    proof=delivered_exchange_proof(effective_scope, effective_completion),
                    recalled_event_ids=(
                        effective_snapshot.recalled_event_ids
                        if (not snapshot_unavailable or effective_snapshot.recalled_event_ids)
                        else None
                    ),
                )
            except (OSError, sqlite3.Error) as exc:
                remention_ok = False
                logger.warning("sanae_mem: delivered remention skipped (%s)", type(exc).__name__)
            else:
                if remention_res.get("ok") is False:
                    remention_ok = False
                    logger.warning(
                        "sanae_mem: delivered remention failed (%s)",
                        str(remention_res.get("reason") or "unknown"),
                    )
        if not remention_ok:
            self._status.write_maintenance(
                "delivered_rementions", ok=False, stage="skipped", error="remention_failed",
                track_recovery=True,
            )
        experiences = ""
        if not snapshot_unavailable and (
            "curiosity" in active or ("mood" in active and not already_processed and not mood_error)
        ):
            since = (
                previous.processed_at
                if previous is not None and previous.revision_at <= delivered_at and not already_processed
                else effective_snapshot.mood.processed_at if effective_snapshot.mood is not None else None
            )
            try:
                experiences = collect_life_experiences(
                    home=home_path, data_dir=target[0], owner_key=owner, session_id=session_id,
                    since=since,
                    through=delivered_at, private_experience=private_experience,
                    read_owners=self._scope.read_owner_keys,
                )
            except (OSError, sqlite3.Error) as exc:
                logger.warning("sanae_mem: life context failed during verified delivery (%s)", type(exc).__name__)
                record_failure("life_context_failed", session_id=session_id, target=target)
                mood_error = mood_error or "life_context_failed"
        if not mood_error and not already_processed and not self._write_reply_watermark(
            owner_key=owner, session_id=session_id, delivered_at=delivered_at,
            turn_id=turn_id, target=target,
        ):
            mood_error = "watermark_write_failed"

        hub_result = self._state_hub.settle_turn(
            effective_scope,
            effective_snapshot,
            effective_completion,
            experiences=experiences,
            image_context=image_context,
            allow_distant_memories=not snapshot_unavailable,
            enabled_slots=active - {"mood"} if mood_error or already_processed else active,
            extra_context=extra_context,
            settle_physiology=not already_processed,
        )
        if hub_result.aftertaste_evidence and effective_snapshot.public_aftertaste is not None:
            self._public_aftertaste.consume(
                effective_scope, effective_snapshot.public_aftertaste, delivered_at=delivered_at,
            )
        daily_recorded, daily_reason, commitments_updated = self._summarize_domain_outcomes(
            hub_result, is_maintainer=private_experience
        )
        if "mood" in active and (mood_error or already_processed):
            mood_outcome = (
                SlotSettleOutcome(slot_name="mood", status="failed", error_code=mood_error)
                if mood_error else
                SlotSettleOutcome(slot_name="mood", status="skipped", detail="already_settled")
            )
            hub_result = replace(hub_result, outcomes={**hub_result.outcomes, "mood": mood_outcome})
        return VerifiedDeliveryOutcome(
            daily_recorded=daily_recorded,
            daily_reason=daily_reason,
            commitments_updated=commitments_updated,
            inner_state_updated=not self._inner_slots_failed(hub_result) and remention_ok and cue_ok,
            hub_result=hub_result,
        )

    @staticmethod
    def _summarize_domain_outcomes(
        hub_result: StateHubSettleResult | None,
        *,
        is_maintainer: bool,
    ) -> tuple[bool, str, bool]:
        if hub_result is None:
            return False, ("daily_skipped" if not is_maintainer else "daily_noop"), True
        daily_out = hub_result.outcome("partner_daily")
        if daily_out is None or daily_out.status == "skipped":
            daily_recorded = False
            daily_reason = "daily_skipped"
        elif daily_out.status in {"failed", "rejected"}:
            daily_recorded = daily_out.partial_write
            daily_reason = "daily_failed"
        elif daily_out.status == "applied":
            daily_recorded = True
            daily_reason = ""
        else:
            daily_recorded = False
            daily_reason = "daily_noop"

        commit_out = hub_result.outcome("commitment")
        commitments_updated = not (commit_out is not None and commit_out.status in {"failed", "rejected"})
        return daily_recorded, daily_reason, commitments_updated

    @staticmethod
    def _inner_slots_failed(hub_result: StateHubSettleResult) -> bool:
        conflict_codes = frozenset({
            "mood_cas_conflict",
            "cas_conflict",
            "impression_cas_conflict",
            "curiosity_cas_conflict",
        })
        return any(
            name in {"mood", "impression", "activity", "curiosity"}
            and (item.status == "failed" or (
                item.status == "rejected" and item.error_code in conflict_codes
            ))
            for name, item in hub_result.outcomes.items()
        )
