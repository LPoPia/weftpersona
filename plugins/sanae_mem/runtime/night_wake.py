"""Run one quiet sleep-day reflection and plan through the real profile clock."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, time, timedelta
import json
import logging
from os import environ
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Any, Callable

from ..governance.account_binding import current_profile, maintainer_anchor, read_memory_identity
from ..governance.free_think_state import (
    PRIVATE_EXECUTOR, PUBLIC_BROWSE_EXECUTOR as PUBLIC_EXECUTOR, PUBLIC_BROWSE_PREFIX,
    _BEDTIME_GOODNIGHT_PREFIX, _BEDTIME_GOODNIGHT_PROMPT,
    _FREE_THINK_PREFIX, _FREE_THINK_PROMPT, _FREE_THINK_TOOLSETS,
    _free_think_enabled, _private_free_think_target,
)
from ..governance.source_context import daily_profile_key, parse_source, source_json
from ..governance.source_receipts import parse_source_utterance
from ..governance.staging_store import SleepStagingSubmission, StagedEvidence
from sanae_mem.governance.runtime_registry import register_managed_wake_binding
from ..infra import host_bridge
from ..infra.clock import SHANGHAI_TZ, shanghai_datetime
from ..infra.sleep_rhythm import SleepRhythmState, night_sleep_bounds
from ..domains.video_memory import read_sleep_video_watches
from ..infra.textutil import _bool
from ..storage.background_tasks import BackgroundTasks, submit_background_job
from ..storage.sleep_rhythm_store import read_sleep_rhythm
from .internal_wake import build_sanae_wake_base, wake_watch_receipts
from .night_intent import NightEligibility, NightIntent, night_eligibility, night_intent
from .scheduled import cron_data_dir
from .staging_settlement import queue_staging_review

if TYPE_CHECKING:
    from hermes_host_contracts import ManagedCronResult, ManagedCronTurn
    from .provider import SanaeMemProvider


logger = logging.getLogger(__name__)
_PUBLIC_PROMPT = "这是留给自己的消遣时间。随兴看想看的公开视频、听听公共话题。逛够了就安静收尾。"


@dataclass(frozen=True)
class NightWork:
    home: Path
    owner: str
    profile: str
    now: float
    state: SleepRhythmState
    eligibility: NightEligibility

    @property
    def stamp(self) -> str:
        return shanghai_datetime(self.now).isoformat()

    @property
    def session_id(self) -> str:
        return f"vivemind:sleep-note:{self.profile}:{self.eligibility.sleep_day.isoformat()}"


def _claim_night(worker: SanaeMemProvider, work: NightWork) -> bool:
    with worker.sqlite.transaction() as conn:
        return conn.execute(
            """INSERT INTO sleep_wake_claims(profile,owner_key,sleep_day,status,updated_at)
                 VALUES (?,?,?,'running',?) ON CONFLICT(profile,owner_key,sleep_day) DO NOTHING""",
            (work.profile, work.owner, work.eligibility.sleep_day.isoformat(), work.stamp),
        ).rowcount == 1


def _settle_night(
    worker: SanaeMemProvider, work: NightWork, error: str, llm_error: str = "", *, afterglow: str = "",
) -> None:
    with worker.sqlite.transaction() as conn:
        conn.execute(
            "UPDATE sleep_wake_claims SET status=?,llm_error=?,last_error=?,afterglow=?,updated_at=? "
            "WHERE profile=? AND owner_key=? AND sleep_day=? AND status='running'",
            ("failed" if error else "completed", llm_error, error, afterglow, work.stamp, work.profile,
             work.owner, work.eligibility.sleep_day.isoformat()),
        )
    stage = "failed" if error else ("default_plan" if llm_error else "completed")
    worker.status_store.write_maintenance(
        "internal_night", ok=not (error or llm_error), stage=stage,
        error=error or llm_error, now=shanghai_datetime(work.now),
        track_recovery=True, transport=True,
    )


def _append_unique_evidence(
    evidence: list[StagedEvidence], seen_refs: set[str], text: str, owner: str, source: Mapping[str, Any],
) -> None:
    cleaned = text.strip()
    ref = str(source.get("ref") or "").strip()
    if not cleaned or not ref or ref in seen_refs:
        return
    seen_refs.add(ref)
    evidence.append(StagedEvidence(cleaned, owner, source_json({**source, "ref": ref})))


def _collect_maintainer_evidence(
    worker: SanaeMemProvider, config: dict[str, Any], work: NightWork,
    start: datetime, stop: datetime, evidence: list[StagedEvidence], seen_refs: set[str],
) -> None:
    related = read_memory_identity(config, environ)
    actors = frozenset(actor for actor in (related.user_id, related.user_id_alt) if actor)
    if not (related.platform and actors):
        return
    parent = host_bridge.wake_parent(
        work.home, profile=work.profile, platform=related.platform, actor_ids=actors, scope_id=related.scope_id,
    )
    if parent is None:
        return
    route = parent.route
    author = route.sender_id_alt or route.sender_id
    if not worker.scope.is_grounded_evidence_owner(route.profile, route.platform, author, route.scope_id, work.owner):
        return
    for row in parent.authored_lines:
        when = shanghai_datetime(row.timestamp)
        if not start <= when < stop or row.role != "user":
            continue
        _append_unique_evidence(evidence, seen_refs, row.text, work.owner, {
            "kind": "maintainer", "author_id": author, "platform": route.platform, "profile": route.profile,
            "session_key": route.session_key, "scope_id": route.scope_id, "chat_id": route.chat_id,
            "ref": row.message_id, "occurred_at": when.isoformat(), "certainty": "verified", "visibility": "private",
        })


def _today_evidence(worker: SanaeMemProvider, config: dict[str, Any], work: NightWork) -> tuple[StagedEvidence, ...]:
    start = datetime.combine(work.eligibility.sleep_day, time(4), SHANGHAI_TZ)
    stop = min(start + timedelta(days=1), shanghai_datetime(work.now))
    evidence: list[StagedEvidence] = []
    seen_refs: set[str] = set()
    _collect_maintainer_evidence(worker, config, work, start, stop, evidence, seen_refs)
    # These are finished events already stored for this owner. Plans and commitments never enter this list.
    rows = worker.sqlite.fetchall(
        """SELECT id,source_context,raw,created_at FROM events WHERE owner_key=? AND blacklist=0
           AND experience_subject='sanae' AND fact_subject='sanae' AND expired_at IS NULL
           AND julianday(created_at)>=julianday(?) AND julianday(created_at)<julianday(?) ORDER BY id DESC LIMIT 12""",
        (work.owner, start.isoformat(), stop.isoformat()),
    )
    for row in rows:
        original = parse_source(row["source_context"])
        text = str(row["raw"] or "").strip()
        if not text or original is None or original["certainty"] != "verified" or not original["ref"]:
            continue
        _append_unique_evidence(evidence, seen_refs, text[:800], work.owner, {
            "kind": "self_activity", "author_id": "self", "platform": original["platform"] or "cron",
            "profile": work.profile, "ref": f"event:{row['id']}:{original['ref']}",
            "occurred_at": str(row["created_at"]), "certainty": "verified",
            "visibility": "private", "material_kind": "raw",
        })
    # Owner-bound watches are private activity; only ownerless rows remain public.
    public_watches = worker.sqlite.read(lambda conn: read_sleep_video_watches(
        conn, owner=work.owner, since=start.timestamp(), through=stop.timestamp(), limit=12, newest_first=True,
    ))
    watched_refs: set[str] = set()
    for watch in public_watches:
        when = shanghai_datetime(datetime.fromisoformat(watch.watched_at))
        if not start <= when < stop or not watch.title.strip() or watch.origin.ref in watched_refs:
            continue
        watched_refs.add(watch.origin.ref)
        mode = {part.strip() for part in watch.mode.split("+") if part.strip()}
        mixed_mode = "mixed" in mode or {"video_analysis", "captions_only"} <= mode
        if "captions_only" in mode and not mixed_mode:
            text = f"阅读了《{watch.title}》的视频字幕"
        elif mixed_mode:
            text = f"观看并阅读了《{watch.title}》的画面与字幕"
        else:
            text = f"观看了《{watch.title}》"
        if watch.public_excerpt.strip():
            text += f"：{watch.public_excerpt.strip()[:500]}"
        _append_unique_evidence(evidence, seen_refs, text, work.owner, {
            "kind": "self_activity", "author_id": "self", "platform": watch.origin.platform,
            "profile": work.profile, "ref": watch.origin.ref, "occurred_at": when.isoformat(),
            "certainty": "verified", "visibility": watch.visibility, "material_kind": "raw",
        })

    with host_bridge.hermes_home_scope(work.home):
        sends = host_bridge.query_verified_cron_send_records(
            bound_owner=work.owner, activity_class="action", since_ts=start.timestamp(),
            until_ts=stop.timestamp(), limit=12, raise_on_error=True,
        )
        failed = host_bridge.read_cron_failure_execution_ids(
            tuple(record.execution_id for record in sends if record.execution_id), raise_on_error=True,
        )
    for record in sends:
        if (not record.execution_id or not record.message_id or record.execution_id in failed
                or not start.timestamp() <= record.delivered_at < stop.timestamp()):
            continue
        utterance = parse_source_utterance(record.text, activity_class=record.activity_class)
        text = utterance.body.strip()
        if utterance.kind != "speech" or not text:
            continue
        _append_unique_evidence(evidence, seen_refs, text[:800], work.owner, {
            "kind": "self_activity", "author_id": "self", "platform": record.platform or "cron",
            "profile": work.profile, "ref": f"cron-send:{record.row_id}:{record.execution_id}:{record.message_id}",
            "occurred_at": shanghai_datetime(record.delivered_at).isoformat(),
            "certainty": "verified", "visibility": "private", "material_kind": "raw",
            "source_plugin": "hermes.cron_receipt",
        })
    return tuple(evidence)


def _night_material(evidence: tuple[StagedEvidence, ...]) -> str:
    displayed = []
    for sample in evidence:
        source = parse_source(sample.source_context)
        if source is not None and source["kind"] == "maintainer":
            role = "维护者原话"
        elif source is not None and source["source_plugin"] == "hermes.cron_receipt":
            role = "已核验本人实发的话"
        elif source is not None and source["kind"] == "self_activity" and source["visibility"] == "public":
            role = "公共观看"
        elif source is not None and source["kind"] == "self_activity":
            role = "来源已知的本人活动"
        else:
            role = "来源已知的活动"
        displayed.append({"source": role, "text": sample.text})
    return json.dumps(displayed, ensure_ascii=False)


def _install_next_day_free_think(intent: NightIntent, config: Mapping[str, Any], work: NightWork, day: str) -> None:
    owner = work.owner
    free_slots = intent.free_think if _free_think_enabled(dict(config)) else ()
    for when in free_slots:
        name = f"{_FREE_THINK_PREFIX}{owner} / {when.strftime('%Y-%m-%d %H:%M')}"
        host_bridge.sync_plugin_cron_job(
            name=name, enabled=True, match_fn=lambda job: job.get("bound_owner") == owner,
            no_agent=False, schedule=when.isoformat(timespec="seconds"), repeat=1,
            prompt=_FREE_THINK_PROMPT, deliver=_private_free_think_target(dict(config)), failure_deliver="local",
            bound_owner=owner, activity_class="action", enabled_toolsets=_FREE_THINK_TOOLSETS,
            job_metadata={"managed_executor": PRIVATE_EXECUTOR, "night_plan_day": day},
        )


def _install_next_day_public_browse(intent: NightIntent, day: str) -> None:
    if intent.public_browse is None:
        return
    name = f"{PUBLIC_BROWSE_PREFIX}{day}"
    host_bridge.sync_plugin_cron_job(
        name=name, enabled=True, match_fn=lambda job: not job.get("bound_owner"),
        no_agent=False, schedule=intent.public_browse.isoformat(timespec="seconds"), repeat=1,
        prompt=_PUBLIC_PROMPT, deliver="local", failure_deliver="local", activity_class="action",
        enabled_toolsets=["bilibili_explore", "no_mcp"],
        job_metadata={"managed_executor": PUBLIC_EXECUTOR, "night_plan_day": day},
    )


def _install_next_day_bedtime_goodnight(config: Mapping[str, Any], work: NightWork, day: str) -> None:
    owner = work.owner
    target = _private_free_think_target(dict(config))
    bedtime, _ = night_sleep_bounds(work.eligibility.sleep_day + timedelta(days=1))
    if not (target and _free_think_enabled(dict(config)) and bedtime > shanghai_datetime(work.now)):
        return
    host_bridge.sync_plugin_cron_job(
        name=f"{_BEDTIME_GOODNIGHT_PREFIX}{owner} / {day}",
        enabled=True,
        match_fn=lambda job: (
            job.get("bound_owner") == owner
            and isinstance(job.get("job_metadata"), Mapping)
            and job["job_metadata"].get("bedtime_goodnight") is True
        ),
        no_agent=False,
        schedule=bedtime.isoformat(timespec="seconds"),
        repeat=1,
        prompt=_BEDTIME_GOODNIGHT_PROMPT,
        deliver=target,
        failure_deliver="local",
        bound_owner=owner,
        activity_class="action",
        enabled_toolsets=["no_mcp"],
        job_metadata={"managed_executor": PRIVATE_EXECUTOR, "bedtime_goodnight": True, "bedtime_day": day},
    )


def _collect_night_evidence(
    worker: SanaeMemProvider, config: dict[str, Any], work: NightWork,
) -> tuple[tuple[StagedEvidence, ...], str]:
    try:
        return _today_evidence(worker, config, work), ""
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.warning("sanae_mem: sleep-night evidence failed (%s)", type(exc).__name__)
        return (), type(exc).__name__


def _generate_night_intent(
    worker: SanaeMemProvider, work: NightWork, evidence: tuple[StagedEvidence, ...],
) -> tuple[NightIntent, str, str]:
    try:
        material = _night_material(evidence)
        energy = work.state.energy_band_zh
        asleep = "已入睡" if work.eligibility.asleep else "仍清醒"
        _, prefix, view = build_sanae_wake_base(
            worker, work.home, owner=work.owner, session_id=work.session_id, profile=work.profile,
        )
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.warning("sanae_mem: sleep-night context failed (%s)", type(exc).__name__)
        return night_intent("", work.eligibility, work.state, work.now), type(exc).__name__, ""

    system_prompt = "\n\n".join(part for part in (prefix, view) if part)
    planned = (
        "眼下是你自己安静的一刻。今天有什么真的留在心里的客观事实或明确想法，可以写进 journal；"
        "若没有新素材或只是平淡一天，journal 留空串，不必硬凑日记。"
        "若用搜索工具查出或前情里带出往日旧记忆，只作此刻理解用的上下文参考，绝不能当成今天新发生的事再写入 journal。"
        "回想原话时保留是谁说的，把各自的打算和已经发生的事分开写。"
        "如果今晚心里还留着一句很轻的主观余味想带到明早醒来，可写在 afterglow（最多一句，没有就填 null）。"
        "明天愿意在哪几个空档放放空，想刷视频也可以留一个时间。"
        '只输出 {"journal":"第一人称正文或空串","afterglow":null或"一句主观余味","free_think":["HH:MM"],"public_browse":null或"HH:MM"}。'
        f"\n\n今天确实发生过的材料：{material}\n眼下是 {work.stamp}，{asleep}，精力 {energy}。"
    )
    llm_error = ""
    try:
        result = host_bridge.run_wake_model(work.home, host_bridge.WakeModelInput(
            "no_outbound", work.session_id, work.session_id, planned, system_prompt,
            frozenset({"sanae_mem_search", "sanae_meme_search"}), (), max_iterations=4,
        ))
        text = result.text
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("sanae_mem: sleep-night model unavailable (%s)", type(exc).__name__)
        llm_error = type(exc).__name__
        text = ""
    return night_intent(text, work.eligibility, work.state, work.now), "", llm_error


def _record_sleep_note_and_review(
    worker: SanaeMemProvider, work: NightWork, journal: str, evidence: tuple[StagedEvidence, ...],
) -> str:
    try:
        note_id = worker.memory_staging_store.append_sleep_note(SleepStagingSubmission(
            work.owner, work.profile, work.eligibility.sleep_day, journal, evidence, work.now,
        ))
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.warning("sanae_mem: sleep-night note write failed (%s)", type(exc).__name__)
        return type(exc).__name__
    if note_id is None:
        return ""
    try:
        queue_staging_review(worker, session_id=work.session_id)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.warning("sanae_mem: sleep-night staging review queue failed (%s)", type(exc).__name__)
        return type(exc).__name__
    return ""


def _install_next_day_safe(intent: NightIntent, config: Mapping[str, Any], work: NightWork) -> str:
    day = (work.eligibility.sleep_day + timedelta(days=1)).isoformat()
    steps: tuple[tuple[str, Callable[[], None]], ...] = (
        ("free_think", lambda: _install_next_day_free_think(intent, config, work, day)),
        ("public_browse", lambda: _install_next_day_public_browse(intent, day)),
        ("bedtime_goodnight", lambda: _install_next_day_bedtime_goodnight(config, work, day)),
    )
    errors: list[str] = []
    for label, step in steps:
        try:
            step()
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            logger.warning("sanae_mem: sleep-night %s install failed (%s)", label, type(exc).__name__)
            errors.append(f"schedule:{label}:{type(exc).__name__}")
    return ";".join(errors)


def _run_night(provider: SanaeMemProvider, config: dict[str, Any], work: NightWork) -> None:
    worker = provider.open_runtime_worker(work.home, config, session_id=work.session_id,
                                          platform="cron", agent_context="cron")
    try:
        if not _claim_night(worker, work):
            return
        evidence, evidence_error = _collect_night_evidence(worker, config, work)
        intent, context_error, llm_error = _generate_night_intent(worker, work, evidence)
        note_error = _record_sleep_note_and_review(worker, work, intent.journal, evidence)
        schedule_error = _install_next_day_safe(intent, config, work)
        error = schedule_error or next((item for item in (evidence_error, context_error, note_error) if item), "")
        _settle_night(worker, work, error, llm_error, afterglow=intent.afterglow)
    finally:
        worker.shutdown()


def register_night_wake(home: Path, provider: SanaeMemProvider) -> tuple[Callable[[float], None], Callable[[], None]]:
    clock_tasks = BackgroundTasks()
    submitted: str | None = None

    def tick(now: float) -> None:
        nonlocal submitted
        if not host_bridge.managed_wake_available():
            return
        config = provider.runtime_config(home)
        owner = maintainer_anchor(config)
        if _bool(config.get("shadow"), False) or not _bool(config.get("nightly_journal"), False) or not owner:
            return
        state = read_sleep_rhythm(cron_data_dir(home, config), daily_profile_key(home))
        allowed = night_eligibility(state, now) if state is not None else None
        if state is None or allowed is None or submitted == allowed.sleep_day.isoformat():
            return
        work = NightWork(home, owner, current_profile(home), now, state, allowed)
        handle = submit_background_job(
            clock_tasks, (cron_data_dir(home, config), f"{work.profile}:sleep-note", "cron"),
            lambda: _run_night(provider, config, work), session_id=work.session_id,
        )
        if handle is not None:
            submitted = allowed.sleep_day.isoformat()

    def browse(turn: ManagedCronTurn) -> ManagedCronResult:
        env = turn.execution
        if env.bound_owner or env.bound_session_id or env.bound_session_key or env.job_spec.get("origin"):
            return host_bridge.wake_cron_result("failed", "public_browse_private_binding")
        config = provider.runtime_config(home)
        if _bool(config.get("shadow"), False) or not _bool(config.get("nightly_journal"), False):
            return host_bridge.wake_cron_result("failed", "public_browse_disabled")
        data_dir = cron_data_dir(home, config)
        try:
            state = read_sleep_rhythm(data_dir, daily_profile_key(home))
            if turn.should_stop() or (state is not None and state.accepts_messages_at is not None):
                return host_bridge.wake_cron_result("deferred", "public_browse_sleeping")
            owner = maintainer_anchor(config)
            worker = provider.open_runtime_worker(
                home, config, session_id=env.session_id, platform="cron", agent_context="cron", read_only=True,
            )
            try:
                _, prefix, view = build_sanae_wake_base(
                    worker, home, owner=owner, session_id=env.session_id,
                    profile=env.profile or current_profile(home),
                )
            finally:
                worker.shutdown()
            browse_system = "\n\n".join(part for part in (prefix, view) if part)
            with wake_watch_receipts(provider, home, config, session_id=env.session_id, enabled=True):
                host_bridge.run_wake_model(home, host_bridge.WakeModelInput(
                    "public_clean", env.session_id, f"cron:{env.job_id}:{env.execution_id}", _PUBLIC_PROMPT,
                    browse_system,
                    frozenset({"bilibili_explore", "sanae_mem_search", "sanae_meme_search"}),
                    ("bilibili_explore",),
                ))
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            logger.warning("sanae_mem: public browse failed (%s)", type(exc).__name__)
            provider.status_store.write_maintenance(
                "public_browse", ok=False, stage="run", error=type(exc).__name__,
                data_dir=data_dir, track_recovery=True, transport=True,
            )
            return host_bridge.wake_cron_result("failed", type(exc).__name__)
        provider.status_store.write_maintenance(
            "public_browse", ok=True, stage="run", data_dir=data_dir,
            track_recovery=True, transport=True,
        )
        return host_bridge.wake_cron_result("completed")

    return tick, register_managed_wake_binding(home, PUBLIC_EXECUTOR, browse)
