"""ImpressionSlot: Layer-3A state slot for per-interlocutor impressions."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

from ...governance.prompt_presenter import render_impression
from ...infra.defaults import DEFAULT_PARTNER_ROLE
from ...storage.impression_store import (
    IMPRESSION_RECENT_TTL_SECONDS, Impression,
    ImpressionTarget,
    append_impression,
    compose_impression_sections,
    impression_recent_fragments,
    parse_impression_sections,
    read_impression_head,
    read_impression_snapshot,
)
from ...storage.night_impression_store import NightEvidence, record_night_evidence
from ..impression import (
    GroundedImpression, MANUAL_IMPRESSION_PROMPT, STATED_RECENT_PROMPT, STATED_RECENT_REVIEW_PROMPT,
    StatedRecent,
    build_impression_prompt,
    compose_impression_revision,
    ground_impression, ground_stated_recent,
)
from ..night_impression import (
    GuardedExchangeChoices, NightEvidenceInput, ground_night_evidence,
    guarded_exchange_choices, guarded_exchange_evidence,
    ground_habit_evidence, habit_evidence_prompt, night_evidence_prompt, occurrence_report_time, private_evidence_text,
)
from .flash import StateFlashModel, request_state_flash
from .turn_snapshot import snapshot_scope_matches
from .contracts import (
    ChatDeliveryCompletion,
    ImpressionSnapshot,
    RenderedBlock,
    SlotSettleOutcome,
    StateRenderContext,
    TurnCompletion,
    TurnScene,
    TurnScope,
    TurnStateSnapshot,
)

logger = logging.getLogger(__name__)

_READABLE_SCENES: frozenset[TurnScene] = frozenset({
    "private_maintainer",
    "private_external",
    "managed_group",
})
_SETTLEABLE_SCENES: frozenset[TurnScene] = frozenset({
    "private_maintainer",
    "private_external",
    "managed_group",
})


class _WriteMaintenanceStatus(Protocol):
    def __call__(
        self,
        component: str,
        *,
        ok: bool,
        stage: str,
        error: str = ...,
        now: float | None = ...,
        data_dir: Path | None = ...,
        track_recovery: bool = ...,
    ) -> None: ...


@dataclass(frozen=True)
class ImpressionSlotDependencies:
    """Dependencies injected into ``ImpressionSlot``."""

    current_model: Callable[[], StateFlashModel | None]
    partner_name: Callable[[], str]
    partner_role: Callable[[], str]
    partner_pronoun: Callable[[], str]
    write_maintenance_status: _WriteMaintenanceStatus


@dataclass(frozen=True)
class ImpressionFlashPrep:
    """Prompt and payload contribution for the merged Step-5 Flash call."""

    active: bool
    system_prompt: str = ""
    previous_impression: Mapping[str, object] | None = None
    habit_user: str = ""
    impression_author: str = ""
    previous_recent: tuple[str, ...] = ()


@dataclass(frozen=True)
class _StatedRecentDraft:
    authored: str
    candidate: StatedRecent
    replaced: str | None
    recent: str


class ImpressionSlot:
    """StateSlot managing partner/member impression collect, render, and CAS settle."""

    def __init__(self, dependencies: ImpressionSlotDependencies) -> None:
        self._deps = dependencies

    @property
    def slot_name(self) -> str:
        return "impression"

    @property
    def readable_scenes(self) -> frozenset[TurnScene]:
        return _READABLE_SCENES

    @property
    def settleable_scenes(self) -> frozenset[TurnScene]:
        return _SETTLEABLE_SCENES

    @staticmethod
    def _night_source(scope: TurnScope, completion: ChatDeliveryCompletion) -> NightEvidenceInput:
        return NightEvidenceInput(
            scope.profile_key, scope.write_owner_key, completion.turn_id, completion.platform,
            completion.incoming_message_id, completion.delivered_at,
            private_evidence_text(completion.user_message, has_native_image=completion.has_native_image),
            occurrence_report_time(completion.occurred_at, completion.delivered_at),
            completion.delivered_text, completion.message_id, completion.user_message,
        )

    @staticmethod
    def _private_author(scope: TurnScope, snapshot: TurnStateSnapshot, completion: ChatDeliveryCompletion) -> str:
        authored = completion.authored_user_message
        if (
            scope.scene not in {"private_maintainer", "private_external"}
            or scope.is_delegated_child or scope.durable_native_thread
            or snapshot.snapshot_unavailable or not snapshot_scope_matches(snapshot.scope, scope)
            or not 0 < snapshot.captured_at <= completion.delivered_at
            or not completion.turn_id or completion.turn_id != scope.turn_id
            or completion.profile_home != scope.profile_home or completion.session_id != scope.session_id
            or completion.platform != scope.platform or completion.chat_id != scope.chat_id
            or completion.thread_id != scope.thread_id
            or not completion.incoming_message_id or not completion.message_id
            or not ({completion.sender_id, completion.sender_id_alt} - {""})
                 & ({scope.sender_id, scope.sender_id_alt} - {""})
            or not authored or not authored.strip()
        ):
            return ""
        return authored

    def _habit_source(
        self, scope: TurnScope, snapshot: TurnStateSnapshot, completion: ChatDeliveryCompletion,
    ) -> NightEvidenceInput | None:
        authored = self._private_author(scope, snapshot, completion)
        imp = snapshot.impression
        if (not authored or not completion.occurred_at or imp is None
                or not (imp.baseline or imp.ordinary_recent or imp.habit_recent or imp.text)):
            return None
        try:
            datetime.fromisoformat(completion.occurred_at)
        except ValueError:
            return None
        return replace(self._night_source(scope, completion), authored_text=authored)

    def _record_night_evidence(self, directory: Path, evidence: NightEvidence) -> None:
        try:
            record_night_evidence(directory, evidence)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: cross-night evidence write failed (%s)", type(exc).__name__)
            self._deps.write_maintenance_status(
                "night_impression_evidence", ok=False, stage="settle", error=type(exc).__name__,
                now=evidence.delivered_at, data_dir=directory, track_recovery=True,
            )
        else:
            self._deps.write_maintenance_status(
                "night_impression_evidence", ok=True, stage="settled",
                now=evidence.delivered_at, data_dir=directory, track_recovery=True,
            )

    def prepare_guarded_exchange(
        self, scope: TurnScope, snapshot: TurnStateSnapshot, completion: ChatDeliveryCompletion,
    ) -> GuardedExchangeChoices | None:
        if (
            scope.scene not in {"private_maintainer", "private_external"}
            or scope.durable_native_thread or scope.is_delegated_child
            or not scope.profile_key or not scope.write_owner_key
            or snapshot.snapshot_unavailable or not snapshot_scope_matches(snapshot.scope, scope)
            or not 0 < snapshot.captured_at <= completion.delivered_at
            or not completion.turn_id or completion.turn_id != scope.turn_id
            or completion.profile_home != scope.profile_home or completion.session_id != scope.session_id
            or completion.platform != scope.platform or completion.chat_id != scope.chat_id
            or completion.thread_id != scope.thread_id or completion.has_native_image
            or not completion.incoming_message_id or not completion.message_id
            or not completion.assistant_response
            or not completion.delivered_text.startswith(completion.assistant_response)
            or not ({completion.sender_id, completion.sender_id_alt} - {""})
                 & ({scope.sender_id, scope.sender_id_alt} - {""})
        ):
            return None
        source = self._night_source(scope, completion)
        if not source.authored_text:
            return None
        if not completion.user_message_authored and not any(
            row.get("role") == "user"
            and not row.get("display_kind") and not row.get("tool_call_id")
            and row.get("platform_message_id") in (None, "", completion.incoming_message_id)
            and isinstance(raw := row.get("content"), str)
            and private_evidence_text(raw, has_native_image=False) == source.authored_text
            for row in completion.transcript
        ):
            return None
        return guarded_exchange_choices(replace(source, delivered_reply=completion.assistant_response))

    def record_guarded_exchange(
        self, scope: TurnScope, choices: GuardedExchangeChoices, raw_quotes: object,
    ) -> None:
        evidence = guarded_exchange_evidence(raw_quotes, choices)
        if evidence is not None:
            self._record_night_evidence(scope.data_dir, evidence)

    def collect(self, scope: TurnScope, snapshot: TurnStateSnapshot) -> TurnStateSnapshot:
        if (
            scope.scene not in _READABLE_SCENES
            or scope.durable_native_thread
            or not scope.write_owner_key
            or not scope.profile_key
        ):
            return snapshot
        target: ImpressionTarget = (scope.data_dir, scope.profile_key, scope.write_owner_key)
        owners = scope.read_owner_keys or (scope.write_owner_key,)
        read = read_impression_snapshot(
            target, owners=owners, now=snapshot.captured_at or None,
            include_night_recent=scope.scene in {"private_maintainer", "private_external"},
        )
        imp = read.impression
        if imp is None:
            if not (read.night_recent or read.habit_recent):
                return replace(snapshot, impression=None)
            imp = Impression(0, "", "", "", "", 0.0)
        ordinary_visible = imp.recent if read.projected_recent is None else read.projected_recent
        text = imp.text if read.projected_recent is None else compose_impression_sections(imp.baseline, ordinary_visible)
        imp_snap = ImpressionSnapshot(
            owner_key=scope.write_owner_key,
            display_revision=imp.revision,
            write_owner_head_revision=read.write_head_revision,
            text=text,
            baseline=imp.baseline,
            recent="\n".join(filter(None, (ordinary_visible, read.habit_recent, read.night_recent))),
            recent_updated_at=imp.recent_updated_at,
            updated_at=imp.updated_at,
            speaker=imp.speaker,
            evidence=imp.evidence,
            turn_id=imp.turn_id,
            source_context=imp.source_context,
            ordinary_recent=ordinary_visible if read.night_recent or read.habit_recent else None,
            habit_recent=read.habit_recent,
        )
        return replace(snapshot, impression=imp_snap)

    def render(
        self, snapshot: TurnStateSnapshot, view: StateRenderContext,
    ) -> tuple[RenderedBlock, ...]:
        scope = snapshot.scope
        if scope.scene not in _READABLE_SCENES:
            return ()
        if not view.include_impression or snapshot.impression is None:
            return ()
        is_group = scope.scene == "managed_group"
        content = render_impression(
            snapshot.impression,
            is_maintainer=view.is_maintainer and not is_group,
            partner_name=view.partner_name,
            partner_role=view.partner_role,
        )
        if not content:
            return ()
        return (RenderedBlock(self.slot_name, "tier2", "world", content, order=60),)

    def prepare_flash(
        self,
        scope: TurnScope,
        snapshot: TurnStateSnapshot,
        completion: TurnCompletion,
        *, manual_baselines: tuple[str, ...] = (),
    ) -> ImpressionFlashPrep:
        if (
            scope.scene not in {"private_maintainer", "private_external"}
            or scope.durable_native_thread
            or snapshot.snapshot_unavailable
            or not isinstance(completion, ChatDeliveryCompletion)
            or not scope.write_owner_key
            or not scope.profile_key
        ):
            return ImpressionFlashPrep(active=False)
        imp = snapshot.impression
        is_maintainer = scope.scene == "private_maintainer" and scope.is_maintainer
        prompt = build_impression_prompt(
            partner_name=self._deps.partner_name().strip() if is_maintainer else "",
            partner_role=(
                self._deps.partner_role().strip() or DEFAULT_PARTNER_ROLE
                if is_maintainer
                else "外部对话者"
            ),
            partner_pronoun=(
                self._deps.partner_pronoun().strip() or "他"
                if is_maintainer
                else "对方"
            ),
            is_maintainer=is_maintainer,
        )
        authored = self._private_author(scope, snapshot, completion)
        if authored:
            prompt += "\n" + STATED_RECENT_PROMPT
        if manual_baselines:
            prompt += "\n" + MANUAL_IMPRESSION_PROMPT
        if completion.incoming_message_id:
            prompt += night_evidence_prompt(
                occurrence_report_time(completion.occurred_at, completion.delivered_at),
            )
        habit = self._habit_source(scope, snapshot, completion)
        if habit is not None:
            prompt += "\n" + habit_evidence_prompt(habit.reported_at)
        previous_payload: Mapping[str, object] | None = None
        if imp is not None and (
            imp.text or imp.baseline or (imp.recent if imp.ordinary_recent is None else imp.ordinary_recent)
            or imp.habit_recent
        ):
            previous_payload = {
                "text": imp.text,
                "speaker": imp.speaker,
                "evidence": imp.evidence,
                "handwritten": not imp.speaker,
                **({"previous_habit": imp.habit_recent} if imp.habit_recent else {}),
            }
        return ImpressionFlashPrep(
            active=True,
            system_prompt=prompt,
            previous_impression=previous_payload,
            habit_user=habit.authored_text if habit is not None else "",
            impression_author=authored,
            previous_recent=self._previous_recent(snapshot, completion.delivered_at),
        )

    @staticmethod
    def _previous_recent(snapshot: TurnStateSnapshot, settled_at: float) -> tuple[str, ...]:
        previous = snapshot.impression
        if previous is None or (
            previous.recent_updated_at > 0
            and settled_at - previous.recent_updated_at >= IMPRESSION_RECENT_TTL_SECONDS
        ):
            return ()
        return impression_recent_fragments(
            previous.recent if previous.ordinary_recent is None else previous.ordinary_recent,
        )

    def _ground_private_update(
        self, completion: ChatDeliveryCompletion, extracted: Mapping[str, object], *, authored: str,
    ) -> tuple[GroundedImpression | None, str]:
        candidate = extracted.get("impression")
        error = ""
        if candidate is not None and not isinstance(candidate, Mapping):
            error = "invalid_impression"
        baseline = ""
        evidence = ""
        speaker = "user"
        if isinstance(candidate, Mapping):
            automatic = ground_impression(
                candidate, user=authored or completion.user_message,
                user_authored=bool(authored) or completion.user_message_authored,
            )
            if automatic is None:
                error = "ungrounded_impression"
            else:
                baseline = automatic.baseline or (
                    parse_impression_sections(automatic.text)[0] if "【长期底色】" in automatic.text else ""
                )
                if "【阶段近况】" in baseline:
                    baseline = ""
                elif "【长期底色】" in baseline:
                    baseline = parse_impression_sections(baseline)[0]
                evidence = automatic.evidence if baseline else ""
        drafts = extracted.get("_manual_impressions")
        manual = extracted.get("manual_baseline")
        if isinstance(drafts, tuple) and type(manual) is int and 1 <= manual <= len(drafts):
            draft = drafts[manual - 1]
            if isinstance(draft, str):
                baseline, evidence, speaker = draft, "", ""
        if not baseline:
            return None, error
        return GroundedImpression("", baseline, "", evidence, speaker), ""

    @staticmethod
    def _stated_recent_draft(
        raw: object, *, authored: str, previous: tuple[str, ...], habit: NightEvidence | None,
    ) -> _StatedRecentDraft | None:
        stated = ground_stated_recent(raw, authored, previous)
        if stated is None or (
            habit is not None and (stated.quote in habit.quote or habit.quote in stated.quote)
        ):
            return None
        if stated.replaces is None:
            if stated.text in previous:
                return None
            return _StatedRecentDraft(authored, stated, None, "\n".join((*previous, stated.text)))
        index = stated.replaces - 1
        replaced = previous[index]
        if stated.text == replaced:
            return None
        recent = "\n".join((*previous[:index], stated.text, *previous[index + 1:]))
        return _StatedRecentDraft(authored, stated, replaced, recent)

    def _review_stated_recent(self, data_dir: Path, settled_at: float, draft: _StatedRecentDraft) -> bool:
        flash = request_state_flash(
            self._deps.current_model(), system_prompt=STATED_RECENT_REVIEW_PROMPT,
            payload={
                "authored": draft.authored, "quote": draft.candidate.quote,
                "proposal": draft.candidate.text, "replaced": draft.replaced,
            },
            purpose="stated_recent_review", failure_message="stated recent review Flash unavailable",
        )
        fact = flash.fields.get("fact_supported")
        replacement = flash.fields.get("replacement_supported")
        error = flash.error
        if not error and (
            set(flash.fields) != {"fact_supported", "replacement_supported"}
            or type(fact) is not bool
            or (replacement is not None if draft.replaced is None else type(replacement) is not bool)
        ):
            error = "invalid_decision"
        if error:
            logger.warning("sanae_mem: stated recent review failed (%s)", error)
        self._deps.write_maintenance_status(
            "stated_recent_review", ok=not error, stage="review", error=error,
            now=settled_at, data_dir=data_dir, track_recovery=True,
        )
        return not error and fact is True and (draft.replaced is None or replacement is True)

    def _record_status(
        self,
        *,
        ok: bool,
        stage: str,
        error: str,
        now: float,
        data_dir: Path,
    ) -> None:
        self._deps.write_maintenance_status(
            "impression",
            ok=ok,
            stage=stage,
            error=error,
            now=now,
            data_dir=data_dir,
            track_recovery=True,
        )

    def settle(
        self,
        scope: TurnScope,
        snapshot: TurnStateSnapshot,
        completion: TurnCompletion,
        extracted: Mapping[str, object],
    ) -> SlotSettleOutcome:
        if (
            scope.scene not in _SETTLEABLE_SCENES
            or not scope.write_owner_key
            or not scope.profile_key
        ):
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="skipped",
                detail="scene_not_settleable",
            )
        if not isinstance(completion, ChatDeliveryCompletion):
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="skipped",
                detail="non_chat_completion",
            )
        if snapshot.snapshot_unavailable and scope.scene != "managed_group":
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="skipped",
                detail="snapshot_unavailable",
            )
        flash_error = extracted.get("_flash_error")
        if isinstance(flash_error, str) and flash_error:
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="failed",
                error_code=flash_error,
            )
        if (
            scope.scene in {"private_maintainer", "private_external"}
            and not scope.durable_native_thread
            and completion.incoming_message_id
        ):
            evidence = ground_night_evidence(
                extracted.get("nightly_evidence"), self._night_source(scope, completion),
            )
            if evidence is not None:
                self._record_night_evidence(scope.data_dir, evidence)
        habit_source = self._habit_source(scope, snapshot, completion)
        habit = None
        if habit_source is not None:
            habit = ground_habit_evidence(extracted.get("habit_evidence"), habit_source)
            if habit is not None:
                self._record_night_evidence(scope.data_dir, habit)
        now = float(completion.delivered_at)
        turn_id = completion.turn_id
        draft = None
        error = ""
        if scope.scene == "managed_group":
            candidate = extracted.get("impression")
            if candidate is None:
                return SlotSettleOutcome(slot_name=self.slot_name, status="noop")
            grounded = (
                ground_impression(candidate, user=completion.user_message, user_authored=completion.user_message_authored)
                if isinstance(candidate, Mapping) else None
            )
            if grounded is None:
                error = "ungrounded_impression" if isinstance(candidate, Mapping) else "invalid_impression"
                self._record_status(ok=False, stage="settle", error=error, now=now, data_dir=scope.data_dir)
                return SlotSettleOutcome(slot_name=self.slot_name, status="rejected", error_code=error)
        else:
            authored = habit_source.authored_text if habit_source is not None else self._private_author(
                scope, snapshot, completion,
            )
            grounded, error = self._ground_private_update(completion, extracted, authored=authored)
            draft = self._stated_recent_draft(
                extracted.get("stated_recent"), authored=authored,
                previous=self._previous_recent(snapshot, now), habit=habit,
            )
            if grounded is None and draft is None:
                if error:
                    self._record_status(ok=False, stage="settle", error=error, now=now, data_dir=scope.data_dir)
                    return SlotSettleOutcome(slot_name=self.slot_name, status="rejected", error_code=error)
                return SlotSettleOutcome(slot_name=self.slot_name, status="noop")

        target: ImpressionTarget = (scope.data_dir, scope.profile_key, scope.write_owner_key)
        try:
            live_head = read_impression_head(target)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: impression live head read failed (%s)", type(exc).__name__)
            self._record_status(
                ok=False, stage="settle", error="read_error",
                now=now, data_dir=scope.data_dir,
            )
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="failed",
                error_code="read_error",
            )
        if live_head is not None and bool(turn_id) and live_head.turn_id == turn_id:
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="skipped",
                detail="already_settled",
            )
        imp_snap = snapshot.impression
        expected_head = imp_snap.write_owner_head_revision if imp_snap is not None else 0
        if (
            (scope.scene == "managed_group" or draft is not None)
            and (live_head.revision if live_head else 0) != expected_head
        ):
            logger.warning("sanae_mem: impression head changed before settlement")
            self._record_status(
                ok=False, stage="settle", error="impression_cas_conflict",
                now=now, data_dir=scope.data_dir,
            )
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="rejected",
                error_code="impression_cas_conflict",
            )
        if live_head is not None and live_head.updated_at > now:
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="skipped",
                detail="stale_or_duplicate",
            )

        base_imp: Impression | None = None
        if (
            imp_snap is not None
            and (imp_snap.text or imp_snap.baseline
                 or (imp_snap.recent if imp_snap.ordinary_recent is None else imp_snap.ordinary_recent))
            and (expected_head > 0 or scope.scene != "managed_group")
        ):
            base_imp = Impression(
                revision=expected_head,
                text=imp_snap.text,
                speaker=imp_snap.speaker,
                evidence=imp_snap.evidence,
                turn_id=imp_snap.turn_id,
                updated_at=imp_snap.updated_at,
                baseline=imp_snap.baseline,
                recent=imp_snap.recent if imp_snap.ordinary_recent is None else imp_snap.ordinary_recent,
                source_context=imp_snap.source_context,
                recent_updated_at=imp_snap.recent_updated_at,
            )
        if draft is not None and self._review_stated_recent(scope.data_dir, now, draft):
            grounded = GroundedImpression(
                "", grounded.baseline if grounded else "", draft.recent, draft.candidate.quote, "user",
            )
        if grounded is None:
            if error:
                self._record_status(ok=False, stage="settle", error=error, now=now, data_dir=scope.data_dir)
                return SlotSettleOutcome(slot_name=self.slot_name, status="rejected", error_code=error)
            return SlotSettleOutcome(slot_name=self.slot_name, status="noop")
        raw_source_ctx = extracted.get("_impression_source_context")
        new_imp = compose_impression_revision(
            grounded, base_imp, revision=expected_head + 1, turn_id=turn_id, now=now,
            source_context=raw_source_ctx if isinstance(raw_source_ctx, str) else "",
        )
        if new_imp is None:
            return SlotSettleOutcome(slot_name=self.slot_name, status="noop")
        try:
            appended = append_impression(target, new_imp)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: impression slot write failed (%s)", type(exc).__name__)
            self._record_status(
                ok=False, stage="settle", error=type(exc).__name__,
                now=now, data_dir=scope.data_dir,
            )
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="failed",
                error_code="db_write_failed",
            )
        if not appended:
            logger.warning("sanae_mem: impression head changed during settlement")
            self._record_status(
                ok=False, stage="settle", error="impression_cas_conflict",
                now=now, data_dir=scope.data_dir,
            )
            return SlotSettleOutcome(
                slot_name=self.slot_name,
                status="rejected",
                error_code="impression_cas_conflict",
            )
        self._record_status(
            ok=True, stage="settled", error="", now=now, data_dir=scope.data_dir,
        )
        return SlotSettleOutcome(
            slot_name=self.slot_name,
            status="applied",
            revision=new_imp.revision,
        )
