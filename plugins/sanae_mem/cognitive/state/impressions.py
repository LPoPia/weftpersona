"""Read per-person impressions and confirm grounded changes."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Literal

from sanae_mem.infra.contracts import Impression

from ...config_schema import DEFAULT_PARTNER_ROLE
from ...governance.turn_authority import wake_companion_view
from ...infra.status_store import StatusStore
from ...storage.impression_store import (
    IMPRESSION_RECENT_TTL_SECONDS,
    ImpressionTarget,
    NightEvidence,
    append_impression,
    compose_impression_sections,
    impression_recent_fragments,
    parse_impression_sections,
    read_impression_head,
    read_impression_snapshot,
    record_night_evidence,
)
from ..impression import (
    MANUAL_IMPRESSION_PROMPT,
    STATED_RECENT_PROMPT,
    STATED_RECENT_REVIEW_PROMPT,
    GroundedImpression,
    StatedRecent,
    build_impression_prompt,
    compose_impression_revision,
    ground_impression,
    ground_stated_recent,
)
from ..inner_state import InnerStatePersona
from ..night_impression import (
    GUARDED_EXCHANGE_PROMPT,
    GuardedExchangeChoices,
    NightEvidenceInput,
    ground_habit_evidence,
    ground_night_evidence,
    guarded_exchange_choices,
    guarded_exchange_evidence,
    habit_evidence_prompt,
    night_evidence_prompt,
    occurrence_report_time,
    private_evidence_text,
)
from .contracts import (
    ChatDeliveryCompletion,
    ImpressionSnapshot,
    TurnScene,
    TurnScope,
    TurnStateSnapshot,
)
from .flash import StateFlashModel, request_state_flash
from .turn_snapshot import snapshot_scope_matches

logger = logging.getLogger(__name__)

_READABLE_SCENES: frozenset[TurnScene] = frozenset(
    {
        "private_maintainer",
        "private_external",
        "managed_group",
    }
)


@dataclass(frozen=True)
class ImpressionWrite:
    status: Literal["applied", "noop", "skipped", "rejected", "failed"]
    error_code: str = ""


@dataclass(frozen=True)
class ImpressionFlashPrep:
    """Prompt and payload contribution for the merged Step-5 Flash call."""

    system_prompt: str
    night_source: NightEvidenceInput | None = None
    habit: NightEvidenceInput | None = None
    manual_baselines: tuple[str, ...] = ()
    impression_author: str = ""
    previous_recent: tuple[str, ...] = ()
    guarded: GuardedExchangeChoices | None = None


@dataclass(frozen=True)
class _StatedRecentDraft:
    authored: str
    candidate: StatedRecent
    replaced: str | None
    recent: str


def _night_source(
    scope: TurnScope, completion: ChatDeliveryCompletion
) -> NightEvidenceInput:
    receipt = completion.receipt
    return NightEvidenceInput(
        scope.profile_key,
        scope.write_owner_key,
        receipt.turn_id,
        receipt.platform,
        getattr(receipt, "incoming_message_id", ""),
        receipt.delivered_at,
        private_evidence_text(
            receipt.user_message,
            has_native_image=getattr(receipt, "has_native_image", False) is True,
        ),
        occurrence_report_time(
            getattr(receipt, "occurred_at", ""), receipt.delivered_at
        ),
        receipt.delivered_text,
        receipt.message_id,
        receipt.user_message,
    )


def _matches_private_delivery(
    scope: TurnScope,
    snapshot: TurnStateSnapshot,
    completion: ChatDeliveryCompletion,
) -> bool:
    receipt = completion.receipt
    return (
        scope.scene in {"private_maintainer", "private_external"}
        and not scope.is_delegated_child
        and not scope.durable_native_thread
        and not snapshot.snapshot_unavailable
        and snapshot_scope_matches(snapshot.scope, scope)
        and 0 < snapshot.captured_at <= receipt.delivered_at
        and bool(receipt.turn_id)
        and receipt.turn_id == scope.turn_id
        and completion.profile_home == scope.profile_home
        and receipt.session_id == scope.session_id
        and receipt.platform == scope.chat.platform
        and receipt.chat_id == scope.chat.chat_id
        and getattr(receipt, "thread_id", "") == scope.chat.thread_id
        and bool(getattr(receipt, "incoming_message_id", "") and receipt.message_id)
        and bool(
            ({receipt.sender_id, receipt.sender_id_alt} - {""})
            & ({scope.chat.actor, scope.chat.actor_alt} - {""})
        )
    )


def _habit_source(
    snapshot: TurnStateSnapshot,
    completion: ChatDeliveryCompletion,
    authored: str,
    night_source: NightEvidenceInput | None,
) -> NightEvidenceInput | None:
    imp = snapshot.impression
    if (
        night_source is None
        or not authored
        or not getattr(completion.receipt, "occurred_at", "")
        or imp is None
        or not (
            imp.record.baseline
            or imp.ordinary_recent
            or imp.habit_recent
            or imp.record.text
        )
    ):
        return None
    try:
        datetime.fromisoformat(getattr(completion.receipt, "occurred_at", ""))
    except ValueError:
        return None
    return replace(night_source, authored_text=authored)


def _record_night_evidence(
    status: StatusStore, directory: Path, evidence: NightEvidence
) -> None:
    try:
        record_night_evidence(directory, evidence)
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "sanae_mem: cross-night evidence write failed (%s)", type(exc).__name__
        )
        status.write_maintenance(
            "night_impression_evidence",
            ok=False,
            stage="settle",
            error=type(exc).__name__,
            now=evidence.delivered_at,
            data_dir=directory,
            track_recovery=True,
        )
    else:
        status.write_maintenance(
            "night_impression_evidence",
            ok=True,
            stage="settled",
            now=evidence.delivered_at,
            data_dir=directory,
            track_recovery=True,
        )


def _guarded_choices(
    completion: ChatDeliveryCompletion, source: NightEvidenceInput
) -> GuardedExchangeChoices | None:
    receipt = completion.receipt
    if (
        getattr(receipt, "has_native_image", False) is True
        or not receipt.clean_text
        or not receipt.delivered_text.startswith(receipt.clean_text)
        or not source.authored_text
    ):
        return None
    if not getattr(receipt, "user_message_authored", False) is True and not any(
        row.get("role") == "user"
        and not row.get("display_kind")
        and not row.get("tool_call_id")
        and row.get("platform_message_id")
        in (None, "", getattr(receipt, "incoming_message_id", ""))
        and isinstance(raw := row.get("content"), str)
        and private_evidence_text(raw, has_native_image=False) == source.authored_text
        for row in receipt.transcript
    ):
        return None
    return guarded_exchange_choices(replace(source, delivered_reply=receipt.clean_text))


def record_guarded_exchange(
    status: StatusStore,
    scope: TurnScope,
    choices: GuardedExchangeChoices,
    raw_quotes: object,
) -> None:
    evidence = guarded_exchange_evidence(raw_quotes, choices)
    if evidence is not None:
        _record_night_evidence(status, scope.data_dir, evidence)


def collect_impression(
    scope: TurnScope, snapshot: TurnStateSnapshot
) -> TurnStateSnapshot:
    companion = wake_companion_view(scope)
    if (
        (scope.scene not in _READABLE_SCENES and not companion)
        or scope.durable_native_thread
        or not scope.write_owner_key
        or not scope.profile_key
    ):
        return snapshot
    target: ImpressionTarget = (
        scope.data_dir,
        scope.profile_key,
        scope.write_owner_key,
    )
    owners = scope.read_owner_keys or (scope.write_owner_key,)
    read = read_impression_snapshot(
        target,
        owners=owners,
        now=snapshot.captured_at or None,
        include_night_recent=companion
        or scope.scene in {"private_maintainer", "private_external"},
    )
    imp = read.impression
    if imp is None:
        if not (read.night_recent or read.habit_recent):
            return replace(snapshot, impression=None)
        imp = Impression(0, "", "", "", "", 0.0)
    ordinary_visible = (
        imp.recent if read.projected_recent is None else read.projected_recent
    )
    text = (
        imp.text
        if read.projected_recent is None
        else compose_impression_sections(imp.baseline, ordinary_visible)
    )
    imp_snap = ImpressionSnapshot(
        owner_key=scope.write_owner_key,
        write_owner_head_revision=read.write_head_revision,
        record=replace(
            imp,
            text=text,
            recent="\n".join(
                filter(None, (ordinary_visible, read.habit_recent, read.night_recent))
            ),
        ),
        ordinary_recent=ordinary_visible
        if read.night_recent or read.habit_recent
        else None,
        habit_recent=read.habit_recent,
    )
    return replace(snapshot, impression=imp_snap)


def prepare_impression(
    persona: InnerStatePersona,
    scope: TurnScope,
    snapshot: TurnStateSnapshot,
    completion: ChatDeliveryCompletion,
    payload: dict[str, object],
    *,
    manual_baselines: tuple[str, ...] = (),
    raised_defense: bool = False,
) -> ImpressionFlashPrep | None:
    if (
        scope.scene not in {"private_maintainer", "private_external"}
        or scope.durable_native_thread
        or snapshot.snapshot_unavailable
        or not scope.write_owner_key
        or not scope.profile_key
    ):
        return None
    imp = snapshot.impression
    is_maintainer = scope.scene == "private_maintainer" and scope.is_maintainer
    prompt = build_impression_prompt(
        partner_name=persona.partner_name.strip() if is_maintainer else "",
        partner_role=(
            persona.partner_role.strip() or DEFAULT_PARTNER_ROLE
            if is_maintainer
            else "外部对话者"
        ),
        partner_pronoun=(
            persona.partner_pronoun.strip() or "他" if is_maintainer else "对方"
        ),
        is_maintainer=is_maintainer,
    )
    matches = _matches_private_delivery(scope, snapshot, completion)
    authored = completion.authored_user_message or "" if matches else ""
    if not authored.strip():
        authored = ""
    if authored:
        prompt += "\n" + STATED_RECENT_PROMPT
    if manual_baselines:
        prompt += "\n" + MANUAL_IMPRESSION_PROMPT
    night_source = (
        _night_source(scope, completion)
        if getattr(completion.receipt, "incoming_message_id", "")
        else None
    )
    if night_source is not None:
        prompt += night_evidence_prompt(night_source.reported_at)
    habit = _habit_source(snapshot, completion, authored, night_source)
    if habit is not None:
        prompt += "\n" + habit_evidence_prompt(habit.reported_at)
    payload["previous_impression"] = None
    if imp is not None and (
        imp.record.text
        or imp.record.baseline
        or (imp.record.recent if imp.ordinary_recent is None else imp.ordinary_recent)
        or imp.habit_recent
    ):
        payload["previous_impression"] = {
            "text": imp.record.text,
            "speaker": imp.record.speaker,
            "evidence": imp.record.evidence,
            "handwritten": not imp.record.speaker,
            **({"previous_habit": imp.habit_recent} if imp.habit_recent else {}),
        }
    previous_recent = _previous_recent(snapshot, completion.receipt.delivered_at)
    if authored:
        payload["impression_author"] = authored
        payload["previous_recent"] = dict(enumerate(previous_recent, 1))
    if manual_baselines:
        payload["manual_impressions"] = dict(enumerate(manual_baselines, 1))
    if habit is not None:
        payload["habit_user"] = habit.authored_text
    guarded = (
        _guarded_choices(completion, night_source)
        if raised_defense and matches and night_source is not None
        else None
    )
    if guarded is not None:
        prompt += "\n\n" + GUARDED_EXCHANGE_PROMPT
        payload["relationship_user"] = dict(enumerate(guarded.user, 1))
        payload["relationship_reply"] = dict(enumerate(guarded.reply, 1))
    return ImpressionFlashPrep(
        system_prompt=prompt,
        night_source=night_source,
        habit=habit,
        manual_baselines=manual_baselines,
        impression_author=authored,
        previous_recent=previous_recent,
        guarded=guarded,
    )


def _previous_recent(snapshot: TurnStateSnapshot, settled_at: float) -> tuple[str, ...]:
    previous = snapshot.impression
    if previous is None or (
        previous.record.recent_updated_at > 0
        and settled_at - previous.record.recent_updated_at
        >= IMPRESSION_RECENT_TTL_SECONDS
    ):
        return ()
    return impression_recent_fragments(
        previous.record.recent
        if previous.ordinary_recent is None
        else previous.ordinary_recent,
    )


def _ground_private_update(
    completion: ChatDeliveryCompletion,
    extracted: Mapping[str, object],
    *,
    authored: str,
    manual_baselines: tuple[str, ...],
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
            candidate,
            user=authored or completion.receipt.user_message,
            user_authored=bool(authored)
            or getattr(completion.receipt, "user_message_authored", False) is True,
        )
        if automatic is None:
            error = "ungrounded_impression"
        else:
            baseline = automatic.baseline or (
                parse_impression_sections(automatic.text)[0]
                if "【长期底色】" in automatic.text
                else ""
            )
            if "【阶段近况】" in baseline:
                baseline = ""
            elif "【长期底色】" in baseline:
                baseline = parse_impression_sections(baseline)[0]
            evidence = automatic.evidence if baseline else ""
    manual = extracted.get("manual_baseline")
    if type(manual) is int and 1 <= manual <= len(manual_baselines):
        baseline, evidence, speaker = manual_baselines[manual - 1], "", ""
    if not baseline:
        return None, error
    return GroundedImpression("", baseline, "", evidence, speaker), ""


def _stated_recent_draft(
    raw: object,
    *,
    authored: str,
    previous: tuple[str, ...],
    habit: NightEvidence | None,
) -> _StatedRecentDraft | None:
    stated = ground_stated_recent(raw, authored, previous)
    if stated is None or (
        habit is not None
        and (stated.quote in habit.quote or habit.quote in stated.quote)
    ):
        return None
    if stated.replaces is None:
        if stated.text in previous:
            return None
        return _StatedRecentDraft(
            authored, stated, None, "\n".join((*previous, stated.text))
        )
    index = stated.replaces - 1
    replaced = previous[index]
    if stated.text == replaced:
        return None
    recent = "\n".join((*previous[:index], stated.text, *previous[index + 1 :]))
    return _StatedRecentDraft(authored, stated, replaced, recent)


def _review_stated_recent(
    status: StatusStore,
    model: StateFlashModel | None,
    data_dir: Path,
    settled_at: float,
    draft: _StatedRecentDraft,
) -> bool:
    flash = request_state_flash(
        model,
        system_prompt=STATED_RECENT_REVIEW_PROMPT,
        payload={
            "authored": draft.authored,
            "quote": draft.candidate.quote,
            "proposal": draft.candidate.text,
            "replaced": draft.replaced,
        },
        purpose="stated_recent_review",
        failure_message="stated recent review Flash unavailable",
    )
    fact = flash.fields.get("fact_supported")
    replacement = flash.fields.get("replacement_supported")
    error = flash.error
    if not error and (
        set(flash.fields) != {"fact_supported", "replacement_supported"}
        or type(fact) is not bool
        or (
            replacement is not None
            if draft.replaced is None
            else type(replacement) is not bool
        )
    ):
        error = "invalid_decision"
    if error:
        logger.warning("sanae_mem: stated recent review failed (%s)", error)
    status.write_maintenance(
        "stated_recent_review",
        ok=not error,
        stage="review",
        error=error,
        now=settled_at,
        data_dir=data_dir,
        track_recovery=True,
    )
    return (
        not error and fact is True and (draft.replaced is None or replacement is True)
    )


def _record_status(
    status: StatusStore,
    *,
    ok: bool,
    stage: str,
    error: str,
    now: float,
    data_dir: Path,
) -> None:
    status.write_maintenance(
        "impression",
        ok=ok,
        stage=stage,
        error=error,
        now=now,
        data_dir=data_dir,
        track_recovery=True,
    )


def _record_private_evidence(
    status: StatusStore,
    scope: TurnScope,
    prep: ImpressionFlashPrep,
    extracted: Mapping[str, object],
) -> NightEvidence | None:
    if prep.night_source is not None:
        evidence = ground_night_evidence(
            extracted.get("nightly_evidence"), prep.night_source
        )
        if evidence is not None:
            _record_night_evidence(status, scope.data_dir, evidence)
    if prep.habit is None:
        return None
    habit = ground_habit_evidence(extracted.get("habit_evidence"), prep.habit)
    if habit is not None:
        _record_night_evidence(status, scope.data_dir, habit)
    return habit


def _without_update(
    status: StatusStore, scope: TurnScope, now: float, error: str
) -> ImpressionWrite:
    if not error:
        return ImpressionWrite("noop")
    _record_status(
        status, ok=False, stage="settle", error=error, now=now, data_dir=scope.data_dir
    )
    return ImpressionWrite("rejected", error)


def settle_impression(
    status: StatusStore,
    model: StateFlashModel | None,
    scope: TurnScope,
    snapshot: TurnStateSnapshot,
    completion: ChatDeliveryCompletion,
    extracted: Mapping[str, object],
    *,
    prep: ImpressionFlashPrep | None,
    flash_error: str = "",
    source_context: str = "",
) -> ImpressionWrite:
    if prep is None:
        return ImpressionWrite("skipped")
    if flash_error:
        return ImpressionWrite("failed", flash_error)
    now, turn_id = completion.receipt.delivered_at, completion.receipt.turn_id
    authored = prep.impression_author
    habit = _record_private_evidence(status, scope, prep, extracted)
    grounded, error = _ground_private_update(
        completion,
        extracted,
        authored=authored,
        manual_baselines=prep.manual_baselines,
    )
    draft = _stated_recent_draft(
        extracted.get("stated_recent"),
        authored=authored,
        previous=prep.previous_recent,
        habit=habit,
    )
    if grounded is None and draft is None:
        return _without_update(status, scope, now, error)
    imp_snap = snapshot.impression
    expected_head = imp_snap.write_owner_head_revision if imp_snap is not None else 0
    base: Impression | None = None
    if imp_snap is not None:
        record = imp_snap.record
        recent = (
            record.recent
            if imp_snap.ordinary_recent is None
            else imp_snap.ordinary_recent
        )
        if record.text or record.baseline or recent:
            base = replace(record, revision=expected_head, recent=recent)
    return _commit_impression(
        status,
        model,
        scope,
        grounded,
        draft,
        original=base,
        expected_head=expected_head,
        turn_id=turn_id,
        now=now,
        source_context=source_context,
        error=error,
    )


def settle_group_impression(
    status: StatusStore,
    scope: TurnScope,
    *,
    base: Impression | None,
    candidate: Mapping[str, object],
    user_text: str,
    now: float,
    source_context: str,
) -> ImpressionWrite:
    if (
        scope.scene != "managed_group"
        or not scope.write_owner_key
        or not scope.profile_key
    ):
        return ImpressionWrite("skipped")
    grounded = ground_impression(candidate, user=user_text, user_authored=True)
    if grounded is None:
        return _without_update(status, scope, now, "ungrounded_impression")
    return _commit_impression(
        status,
        None,
        scope,
        grounded,
        None,
        original=base if base and (base.text or base.baseline or base.recent) else None,
        expected_head=base.revision if base else 0,
        turn_id=scope.turn_id,
        now=now,
        source_context=source_context,
        error="",
    )


def _commit_impression(
    status: StatusStore,
    model: StateFlashModel | None,
    scope: TurnScope,
    grounded: GroundedImpression | None,
    draft: _StatedRecentDraft | None,
    *,
    original: Impression | None,
    expected_head: int,
    turn_id: str,
    now: float,
    source_context: str,
    error: str,
) -> ImpressionWrite:
    target: ImpressionTarget = (
        scope.data_dir,
        scope.profile_key,
        scope.write_owner_key,
    )
    try:
        live_head = read_impression_head(target)
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "sanae_mem: impression live head read failed (%s)", type(exc).__name__
        )
        _record_status(
            status,
            ok=False,
            stage="settle",
            error="read_error",
            now=now,
            data_dir=scope.data_dir,
        )
        return ImpressionWrite("failed", "read_error")
    if live_head is not None and bool(turn_id) and live_head.turn_id == turn_id:
        return ImpressionWrite("skipped")
    if (scope.scene == "managed_group" or draft is not None) and (
        live_head.revision if live_head else 0
    ) != expected_head:
        logger.warning("sanae_mem: impression head changed before settlement")
        return _without_update(status, scope, now, "impression_cas_conflict")
    if live_head is not None and live_head.updated_at > now:
        return ImpressionWrite("skipped")

    if draft is not None and _review_stated_recent(
        status, model, scope.data_dir, now, draft
    ):
        grounded = GroundedImpression(
            "",
            grounded.baseline if grounded else "",
            draft.recent,
            draft.candidate.quote,
            "user",
        )
    if grounded is None:
        return _without_update(status, scope, now, error)
    new_imp = compose_impression_revision(
        grounded,
        original,
        revision=expected_head + 1,
        turn_id=turn_id,
        now=now,
        source_context=source_context,
    )
    if new_imp is None:
        return ImpressionWrite("noop")
    try:
        appended = append_impression(target, new_imp)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("sanae_mem: impression write failed (%s)", type(exc).__name__)
        _record_status(
            status,
            ok=False,
            stage="settle",
            error=type(exc).__name__,
            now=now,
            data_dir=scope.data_dir,
        )
        return ImpressionWrite("failed", "db_write_failed")
    if not appended:
        logger.warning("sanae_mem: impression head changed during settlement")
        return _without_update(status, scope, now, "impression_cas_conflict")
    _record_status(
        status,
        ok=True,
        stage="settled",
        error="",
        now=now,
        data_dir=scope.data_dir,
    )
    return ImpressionWrite("applied")
