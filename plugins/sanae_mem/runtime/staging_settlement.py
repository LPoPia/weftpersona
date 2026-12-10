"""Publish an offline staging review into the existing event lifecycle."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import TYPE_CHECKING

from ..governance.account_binding import current_profile
from ..governance.memory_evidence import build_user_evidence
from ..governance.source_context import parse_source, self_attribution, user_fact_attribution
from ..governance.staging_review import MemoryStagingReview, StagingReviewTarget
from ..infra.host_bridge import hermes_home_scope, turn_envelope_scope
from ..storage.background_tasks import BackgroundTasks, submit_background_job

if TYPE_CHECKING:
    from ..governance.staging_store import StagedEvidence, StagedNote
    from .private_delivery_settler import VerifiedPrivateDelivery
    from .provider import SanaeMemProvider


logger = logging.getLogger(__name__)
_WORKER_SESSION = "vivemind:memory-staging"
_STAGING_TASKS = BackgroundTasks()


def confirm_staging_delivery(provider: SanaeMemProvider, delivery: VerifiedPrivateDelivery) -> None:
    owner = provider.scope.private_chat_owner()
    if not owner or owner != provider.scope.daily_owner_key:
        return
    if not delivery.message_id or not delivery.incoming_message_id:
        return
    if provider.memory_staging_store.confirm_delivery(
        owner_key=owner, session_id=delivery.session_id, turn_id=delivery.turn_id,
        at=delivery.delivered_at,
    ):
        queue_staging_review(provider, session_id=delivery.session_id)


def queue_staging_review(provider: SanaeMemProvider, *, session_id: str) -> None:
    scope = provider.scope
    home = scope.home_path()
    owner = scope.daily_owner_key
    profile = current_profile(home)
    config = provider.runtime_config(home)
    runtime_llm = provider.runtime_llm()
    engine = provider.decision_engine
    confidence_floor = provider.decision_confidence_floor

    def settle() -> None:
        # Separate from the originating turn's tool authority and SQLite connection.
        with hermes_home_scope(home), turn_envelope_scope(
            inherit_context=False, platform="cron", session_id=_WORKER_SESSION, is_cron=True,
        ):
            worker = provider.open_runtime_worker(
                home, config, session_id=_WORKER_SESSION, platform="cron", agent_context="cron",
            )
            try:
                worker.attach_runtime_llm(runtime_llm)
                worker.decision_engine = engine
                worker.decision_confidence_floor = confidence_floor
                if run_staging_review(worker, owner=owner, profile=profile, now=datetime.now().astimezone()):
                    worker.status_store.write_maintenance(
                        "staging_router", ok=True, stage="settle", track_recovery=True, transport=True,
                    )
            finally:
                worker.shutdown()

    # Slow review shares the private queue machinery, outside the foreground
    # delivery queue that the next private turn waits on.
    handle = submit_background_job(
        _STAGING_TASKS, (scope.data_dir, f"{scope.daily_profile_key}:memory-staging", "private"),
        settle, session_id=session_id,
    )
    if handle is None:
        provider.status_store.write_maintenance(
            "staging_router", ok=False, stage="queue", error="worker_shutting_down",
            track_recovery=True, transport=True,
        )


def run_staging_review(
    provider: SanaeMemProvider, *, owner: str, profile: str, now: datetime,
) -> bool:
    scope = provider.scope
    if not owner or owner != scope.daily_owner_key:
        raise PermissionError("staging review owner does not match the profile")
    target = StagingReviewTarget(
        scope.data_dir, scope.home_path(), owner, profile, provider.decision_confidence_floor,
        now,
        scope.is_grounded_evidence_owner,
        lambda edits, baseline: provider.resident.apply_staged_user_capacity(edits, baseline, now),
    )
    return MemoryStagingReview(provider.sqlite, provider.memory_staging_store).drain(
        target, provider.runtime_llm(), provider.decision_engine,
        long_memory=lambda item, evidence, quote: keep_staged_long_memory(provider, item, evidence, quote, now),
        meme_hint=lambda item, evidence, quote: keep_staged_meme_hint(provider, item, evidence, quote, now),
    )


def _note_meme_title(note: str, evidence_text: str) -> str:
    raw = str(note or "").strip()
    if raw.startswith("{"):
        try:
            decoded = json.loads(raw)
        except ValueError:
            decoded = None
        if isinstance(decoded, dict):
            raw = str(decoded.get("content") or decoded.get("text") or "").strip()
    if not raw or len(raw) > 40 or raw == evidence_text.strip():
        return ""
    return raw


def keep_staged_meme_hint(
    provider: SanaeMemProvider,
    item: StagedNote,
    evidence: StagedEvidence,
    quote: str,
    now: datetime,
) -> bool:
    if evidence.image_record_ids:
        return has_verified_image(provider, item, evidence)
    source = parse_source(evidence.source_context)
    meaning = str(quote or evidence.text or "").strip()[:400]
    if (
        item.owner_key != provider.scope.daily_owner_key
        or item.owner_key != evidence.owner_key
        or source is None
        or not meaning
        or (source["kind"] == "self_activity" and source.get("visibility") == "public")
    ):
        return False
    return provider.memes.save_staged_text_meme(
        owner_key=item.owner_key,
        title=_note_meme_title(item.note, meaning),
        meaning=meaning,
        source="私聊梗线索",
        source_ref=str(source.get("ref") or ""),
        source_time=str(source.get("occurred_at") or now.isoformat()),
    )


def has_verified_image(provider: SanaeMemProvider, item: StagedNote, evidence: StagedEvidence) -> bool:
    if not evidence.image_record_ids:
        return False
    marks = ",".join("?" for _ in evidence.image_record_ids)
    return provider.sqlite.fetchone(
        f"""SELECT 1 FROM meme_records AS record JOIN meme_assets AS asset ON asset.record_id=record.id
            WHERE record.id IN ({marks}) AND (record.owner_key=? OR record.visibility_scope='public')""",
        (*evidence.image_record_ids, item.owner_key),
    ) is not None


def keep_staged_long_memory(
    provider: SanaeMemProvider,
    item: StagedNote,
    evidence: StagedEvidence,
    quote: str,
    now: datetime,
) -> bool:
    source = parse_source(evidence.source_context)
    if (
        item.owner_key != provider.scope.daily_owner_key
        or item.owner_key != evidence.owner_key
        or source is None
        or not quote.strip()
        or quote not in evidence.text
    ):
        return False
    if source["kind"] == "self_activity":
        experience, subject, involved, read_scope = self_attribution(item.owner_key)
        event_id = provider.ingest.write_event(
            quote, item.session_id, source="assistant_statement", source_context=source,
            owner_key=item.owner_key, experience_subject=experience, fact_subject=subject,
            involved_owner_keys=involved, read_scope=read_scope, importance=0.75,
        )
        return event_id is not None and provider.event_maintenance.promote_events(
            [event_id], "long", now.isoformat(),
        ) == 1
    original = build_user_evidence(
        [{"role": "user", "content": evidence.text}],
        session=item.session_id,
        user=source["author_id"],
        platform=source["platform"],
        turn=source["ref"],
        source_context=source,
    )
    if not original.available:
        return False
    experience, subject, involved, read_scope = user_fact_attribution(item.owner_key)
    event_id = provider.ingest.write_event(
        quote, item.session_id,
        source="auto", source_evidence=original, source_context=source,
        owner_key=item.owner_key, experience_subject=experience,
        fact_subject=subject, involved_owner_keys=involved, read_scope=read_scope,
        importance=0.75,
    )
    return event_id is not None and provider.event_maintenance.promote_events(
        [event_id], "long", now.isoformat(),
    ) == 1
