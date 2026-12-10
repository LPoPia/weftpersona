"""StateHub: Layer-3A coordinator orchestrating the 6 independent cognitive StateSlots."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..daily_inputs import delivered_user_input
from ..impression import delivered_manual_baselines
from ..night_impression import GUARDED_EXCHANGE_PROMPT
from .activity_slot import ActivitySlot
from .commitment_slot import CommitmentSlot
from .contracts import (
    ChatDeliveryCompletion,
    PublicMoodUpdate,
    RenderedBlock,
    SlotSettleOutcome,
    StateRenderContext,
    StateSlot,
    TurnCompletion,
    TurnScope,
    TurnStateSnapshot,
)
from .curiosity_slot import CuriositySlot
from .flash import StateFlashModel, request_state_flash
from .impression_slot import ImpressionSlot
from .mood_slot import MoodAssessment, MoodSlot, completion_activity_timestamp
from ...infra.sleep_rhythm import SleepRhythmState
from .partner_daily_slot import PartnerDailySlot


_MOOD_FLASH_FIELDS = (
    "sentences", "recent_words", "unspoken_link", "spark", "shared_sentences",
)
_AFTERTASTE_FLASH_PROMPT = (
    "【public_aftertaste_quote】只根据 delivered_reply 的实际措辞，判断我是否真的向眼前这个人"
    "提到了 displayed_public_aftertaste 所指的同一次公开经历。仅心情相近、提到别的经历、"
    "对方先提到而我只顺势应声、或拿不准都填 null。确实讲了那件事才逐字摘录"
    "delivered_reply 中足以认出该经历的一小段，填入 public_aftertaste_quote。勿把余味写进其他字段。"
)


@dataclass(frozen=True)
class StateHubSettleResult:
    """Aggregated per-slot Step-5 settlement outcomes."""

    outcomes: Mapping[str, SlotSettleOutcome]
    flash_called: bool = False
    flash_error: str = ""
    aftertaste_evidence: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcomes", MappingProxyType(dict(self.outcomes)))

    def outcome(self, slot_name: str) -> SlotSettleOutcome | None:
        return self.outcomes.get(slot_name)

    @property
    def mood_applied(self) -> bool:
        item = self.outcomes.get("mood")
        return item is not None and item.status == "applied"

    @property
    def impression_applied(self) -> bool:
        item = self.outcomes.get("impression")
        return item is not None and item.status == "applied"

    @property
    def curiosity_applied(self) -> bool:
        item = self.outcomes.get("curiosity")
        return item is not None and item.status == "applied"


class StateHub:
    """Collect state for Step 3 and dispatch outcomes independently for Step 5."""

    def __init__(
        self,
        *,
        mood: MoodSlot,
        impression: ImpressionSlot,
        activity: ActivitySlot,
        commitment: CommitmentSlot,
        partner_daily: PartnerDailySlot,
        curiosity: CuriositySlot,
        current_model: Callable[[], StateFlashModel | None],
    ) -> None:
        self.mood = mood
        self.impression = impression
        self.activity = activity
        self.commitment = commitment
        self.partner_daily = partner_daily
        self.curiosity = curiosity
        self._current_model = current_model
        self._slots: tuple[StateSlot, ...] = (
            mood,
            impression,
            activity,
            commitment,
            partner_daily,
            curiosity,
        )

    @property
    def slots(self) -> tuple[StateSlot, ...]:
        return self._slots

    def collect_snapshot(
        self,
        scope: TurnScope,
        initial: TurnStateSnapshot | None = None,
        *,
        authored_user_message: str | None = None,
    ) -> TurnStateSnapshot:
        snapshot = initial if initial is not None else TurnStateSnapshot(scope=scope)
        for slot in self._slots:
            if scope.scene in slot.readable_scenes:
                if slot is self.commitment:
                    snapshot = self.commitment.collect(
                        scope, snapshot, authored_user_message=authored_user_message or "",
                    )
                else:
                    snapshot = slot.collect(scope, snapshot)
        return snapshot

    def render_blocks(
        self,
        snapshot: TurnStateSnapshot,
        view: StateRenderContext,
    ) -> tuple[RenderedBlock, ...]:
        blocks: list[RenderedBlock] = []
        for slot in self._slots:
            if snapshot.scope.scene in slot.readable_scenes:
                blocks.extend(slot.render(snapshot, view))
        blocks.sort(key=lambda item: (item.order, item.slot_name))
        return tuple(blocks)

    def settle_public_mood(self, scope: TurnScope, update: PublicMoodUpdate) -> SlotSettleOutcome:
        """Settle only global axes from verified public delivery integration."""
        return self.mood.settle_public(scope, update)

    def settle_turn(
        self,
        scope: TurnScope,
        snapshot: TurnStateSnapshot,
        completion: TurnCompletion,
        *,
        experiences: str = "",
        image_context: str = "",
        reasoning: str = "",
        allow_distant_memories: bool = True,
        enabled_slots: frozenset[str] | None = None,
        extra_context: Mapping[str, object] | None = None,
        settle_physiology: bool | None = None,
    ) -> StateHubSettleResult:
        active_slots = (
            self._slots
            if enabled_slots is None
            else tuple(slot for slot in self._slots if slot.slot_name in enabled_slots)
        )
        if scope.scene == "maintenance_cron":
            skipped = {
                slot.slot_name: SlotSettleOutcome(
                    slot_name=slot.slot_name,
                    status="skipped",
                    detail="maintenance_cron_isolated",
                )
                for slot in active_slots
            }
            return StateHubSettleResult(outcomes=skipped, flash_called=False)

        active_names = frozenset(slot.slot_name for slot in active_slots)
        mood_active = "mood" in active_names
        imp_active = "impression" in active_names
        cur_active = "curiosity" in active_names

        mood_prep = (
            self.mood.prepare_flash(
                scope,
                snapshot,
                completion,
                experiences=experiences,
                image_context=image_context,
                reasoning=reasoning,
                allow_distant_memories=allow_distant_memories,
            )
            if mood_active
            else None
        )
        manual_baselines = (
            delivered_manual_baselines(completion.transcript)
            if imp_active and isinstance(completion, ChatDeliveryCompletion) else ()
        )
        imp_prep = (
            self.impression.prepare_flash(scope, snapshot, completion, manual_baselines=manual_baselines)
            if imp_active
            else None
        )
        curiosity_prep = (
            self.curiosity.prepare_flash(
                scope, snapshot, completion, experiences=experiences
            )
            if cur_active
            else None
        )

        flash_called = False
        flash_error = ""
        flash_fields: dict[str, tuple[str, ...]] = {}
        outcomes: dict[str, SlotSettleOutcome] = {}
        mood_context: dict[str, object] = {
            "_lived_experiences": experiences, "_reasoning": reasoning,
        }
        mood_tags: Mapping[str, str] | None = None
        raised_private_defense = False
        playful = False
        assessment: MoodAssessment | None = None
        if mood_prep is not None:
            if mood_prep.error_code:
                outcomes["mood"] = SlotSettleOutcome(
                    slot_name="mood", status="failed", error_code=mood_prep.error_code,
                )
            elif not mood_prep.active:
                outcomes["mood"] = SlotSettleOutcome(
                    slot_name="mood", status="skipped", detail=mood_prep.skip_reason,
                )
            else:
                assert mood_prep.axes_payload is not None
                assessment = self.mood.request_decision_assessment(
                    mood_prep, data_dir=scope.data_dir,
                )
                axes_error = ""
                if assessment is None:
                    flash = request_state_flash(
                        self._current_model(), system_prompt=mood_prep.axes_prompt,
                        payload=mood_prep.axes_payload,
                    )
                    flash_called = True
                    axes_error = flash.error
                    if not axes_error:
                        assessment = mood_prep.settle_assessment(flash.fields)
                if assessment is not None:
                    axes_error = assessment.error
                    if assessment.axes is not None:
                        mood_context["_mood_axes"] = assessment.axes
                        mood_tags = assessment.axes.tags()
                        playful = assessment.axes.head.tension == "play"
                        before, after = mood_prep.previous_axes.private, assessment.axes.private
                        raised_private_defense = (
                            before is not None and after is not None and after.defense > before.defense
                            and mood_prep.expected_revision == (snapshot.mood.revision if snapshot.mood else 0)
                        )
                if axes_error:
                    flash_error = axes_error
                    mood_context["_flash_error"] = axes_error
                    outcomes["mood"] = self.mood.settle(scope, snapshot, completion, mood_context)
                mood_context["_mood_expected_revision"] = mood_prep.expected_revision
        physiology = self._settle_physiology(
            scope,
            completion,
            assessment,
            enabled=mood_active if settle_physiology is None else settle_physiology,
        )

        prompt_parts: list[str] = []
        payload: dict[str, object] = {}
        if mood_prep is not None and mood_tags is not None:
            assert mood_prep.payload is not None
            prompt_parts.append(mood_prep.system_prompt)
            payload.update(mood_prep.payload)
            payload["state_tags"] = dict(mood_tags)
            sensation = self.mood.physical_feeling(
                physiology, playful=playful, now=mood_prep.at,
            )
            if sensation:
                payload["physical_feeling"] = sensation
                prompt_parts.append("有 physical_feeling 时，用自己的话把这一刻的体感顺着心绪写进去。")
            flash_fields["mood"] = _MOOD_FLASH_FIELDS
        else:
            prompt_parts.append("只输出一个合法 JSON 对象，各字段按要求各自整理。")
            if isinstance(completion, ChatDeliveryCompletion):
                user_text, _ = delivered_user_input(
                    completion.user_message, has_native_image=completion.has_native_image,
                )
                payload["user"] = completion.user_message if completion.user_message_authored else user_text
                payload["delivered_reply"] = completion.assistant_response
            if experiences:
                payload["lived_experiences"] = experiences
        if imp_prep is not None and imp_prep.active:
            prompt_parts.append(imp_prep.system_prompt)
            payload["previous_impression"] = imp_prep.previous_impression
            flash_fields["impression"] = ("impression", "nightly_evidence")
            if imp_prep.impression_author:
                payload["impression_author"] = imp_prep.impression_author
                payload["previous_recent"] = dict(enumerate(imp_prep.previous_recent, 1))
                flash_fields["impression"] += ("stated_recent",)
            if manual_baselines:
                payload["manual_impressions"] = dict(enumerate(manual_baselines, 1))
                flash_fields["impression"] += ("manual_baseline",)
            if imp_prep.habit_user:
                payload["habit_user"] = imp_prep.habit_user
                flash_fields["impression"] += ("habit_evidence",)
        guarded_exchange = (
            self.impression.prepare_guarded_exchange(scope, snapshot, completion)
            if imp_active and raised_private_defense and isinstance(completion, ChatDeliveryCompletion)
            else None
        )
        if guarded_exchange is not None:
            prompt_parts.append(GUARDED_EXCHANGE_PROMPT)
            payload["relationship_user"] = dict(enumerate(guarded_exchange.user, 1))
            payload["relationship_reply"] = dict(enumerate(guarded_exchange.reply, 1))
            flash_fields["impression"] += ("guarded_exchange_quotes",)
        if curiosity_prep is not None and curiosity_prep.active:
            payload.setdefault("lived_experiences", experiences)
            prompt_parts.append(curiosity_prep.system_prompt)
            payload["curiosity_threads"] = list(curiosity_prep.threads_payload)
            payload["confirmed_outbound"] = curiosity_prep.confirmed_outbound
            if curiosity_prep.free_think_materials:
                payload["free_think_materials"] = list(curiosity_prep.free_think_materials)
            flash_fields["curiosity"] = ("curiosity_updates", "personal_finding", "free_think_closures")
        if snapshot.public_aftertaste is not None and isinstance(completion, ChatDeliveryCompletion):
            prompt_parts.append(_AFTERTASTE_FLASH_PROMPT)
            payload["displayed_public_aftertaste"] = snapshot.public_aftertaste.text
            flash_fields["public_aftertaste"] = ("public_aftertaste_quote",)

        parsed: Mapping[str, object] = {}
        extraction_error = ""
        if flash_fields:
            flash = request_state_flash(
                self._current_model(), system_prompt="\n\n".join(prompt_parts), payload=payload,
            )
            flash_called = True
            parsed, extraction_error = flash.fields, flash.error
        for slot in active_slots:
            name = slot.slot_name
            if name in outcomes:
                continue
            mood_outcome = outcomes.get("mood")
            if (
                name == "impression" and guarded_exchange is not None
                and mood_outcome is not None and mood_outcome.status == "applied"
                and not extraction_error
            ):
                self.impression.record_guarded_exchange(scope, guarded_exchange, parsed.get("guarded_exchange_quotes"))
            context = dict(extra_context or ())
            if name == "impression":
                context["_manual_impressions"] = manual_baselines
            if name == "mood":
                context.update(mood_context)
            elif name == "curiosity":
                context["_lived_experiences"] = experiences
            fields = flash_fields.get(name)
            if fields is not None:
                if extraction_error:
                    context["_flash_error"] = extraction_error
                else:
                    context.update({key: parsed[key] for key in fields if key in parsed})
            outcomes[name] = slot.settle(scope, snapshot, completion, context)

        evidence = parsed.get("public_aftertaste_quote") if "public_aftertaste" in flash_fields else None
        return StateHubSettleResult(
            outcomes=outcomes,
            flash_called=flash_called,
            flash_error=flash_error or extraction_error,
            aftertaste_evidence=(
                evidence if isinstance(completion, ChatDeliveryCompletion) and isinstance(evidence, str)
                and len(evidence.strip()) >= 4 and evidence in completion.assistant_response else ""
            ),
        )

    def _settle_physiology(
        self,
        scope: TurnScope,
        completion: TurnCompletion,
        assessment: MoodAssessment | None,
        *,
        enabled: bool,
    ) -> SleepRhythmState | None:
        if not enabled:
            return None
        activity_at = completion_activity_timestamp(completion)
        if activity_at is None:
            return None
        return self.mood.settle_physiology(
            scope, now=activity_at, assessment=assessment, completion=completion,
        )
