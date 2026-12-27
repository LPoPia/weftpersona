"""Advance profile sleep and use it to govern ingress and scheduled activity."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from os import environ
from pathlib import Path
from time import time as wall_time
from typing import TYPE_CHECKING, Any

from sanae_mem.governance.runtime_registry import register_managed_wake_binding

from ..cognitive.life_context import cron_speech
from ..cognitive.state.free_think_material import public_browse_reads_failed
from ..domains.video_memory import read_sleep_video_watches
from ..governance.account_binding import (
    current_profile,
    maintainer_anchor,
    read_memory_identity,
)
from ..governance.free_think_state import (
    _BEDTIME_GOODNIGHT_PREFIX,
    _BEDTIME_GOODNIGHT_PROMPT,
    _FREE_THINK_PREFIX,
    _FREE_THINK_PROMPT,
    _FREE_THINK_TOOLSETS,
    PRIVATE_EXECUTOR,
    PUBLIC_BROWSE_EXECUTOR,
    PUBLIC_BROWSE_PREFIX,
    _free_think_enabled,
    _private_free_think_target,
    classify_cron_job,
)
from ..governance.source_context import (
    daily_profile_key,
    parse_source,
    resolve_chat_identity,
)
from ..governance.staging_review import SleepEvidence, SleepStagingSubmission
from ..governance.turn_authority import (
    is_public_browse_cron,
    restricted_wake_authority,
    wake_base_scope,
)
from ..infra import host_bridge
from ..infra.auxiliary import try_load_braced_json
from ..infra.chat_scope import (
    PRIVATE_CHAT_TYPES,
    PUBLIC_CHAT_TYPES,
    chat_scope_from_source,
)
from ..infra.clock import (
    SHANGHAI_TZ,
    shanghai_datetime,
    sleep_day_date,
    sleep_day_window,
)
from ..infra.host_bridge import (
    VerifiedCronEnvelope,
    bind_host_callbacks,
    cron_profile_home,
    host_function,
    is_test_isolated_turn,
)
from ..infra.sleep_rhythm import (
    ClockTick,
    InboundActivity,
    SleepRhythmState,
    night_window,
    night_window_for,
)
from ..infra.status_store import write_component_status
from ..infra.textutil import _bool
from ..storage.background_tasks import BackgroundTasks, submit_background_job
from ..storage.database import open_sleep_rhythm, read_sleep_rhythm
from .internal_wake import (
    _wake_status,
    build_sanae_wake_base,
    profile_hold_until,
    run_detached_wake,
    wake_parent_identity,
)
from .scheduled import bound_runtime_config, confirmed_scheduled_sends, cron_data_dir

if TYPE_CHECKING:
    from hermes_host_contracts import (
        CronPreAgentSuppression,
        InboundHoldDecision,
        InboundHoldRequest,
        ManagedCronResult,
        ManagedCronTurn,
    )

    from .provider import Runtime, SanaeMemProvider

logger = logging.getLogger(__name__)


_SLEEP_ERRORS = (OSError, RuntimeError, sqlite3.Error, ValueError)


class _SleepStatus:
    def __init__(self, home: Path) -> None:
        self.home = home
        self.default = (home / "sanae-mem").expanduser().resolve()
        self.known_dirs: dict[str, Path] = {}

    @contextmanager
    def check(
        self,
        stage: str,
        session_id: str = "",
    ) -> Iterator[Callable[[Mapping[str, object]], Path]]:
        checked_dir: Path | None = None

        def resolve(config: Mapping[str, object]) -> Path:
            nonlocal checked_dir
            checked_dir = self.known_dirs[stage] = cron_data_dir(self.home, config)
            return checked_dir

        try:
            yield resolve
        except _SLEEP_ERRORS as exc:
            error = type(exc).__name__
            logger.warning("sanae_mem: sleep %s failed (%s)", stage, error)
            self.write(
                self.known_dirs.get(stage, self.default), stage, session_id, error=error
            )
            raise
        if checked_dir is not None:
            self.write(checked_dir, stage, session_id)
            if checked_dir != self.default and (self.default / "status.json").is_file():
                self.write(self.default, stage, session_id)

    @staticmethod
    def write(directory: Path, stage: str, session_id: str, *, error: str = "") -> None:
        write_component_status(
            directory,
            "sleep_rhythm",
            ok=not error,
            stage=stage,
            error=error,
            session_id=session_id,
            track_recovery=True,
            transport=True,
        )


def install_sleep_policies(
    home: Path,
    config_for_home: Callable[[Path], dict[str, Any]],
    *,
    image_tick: Callable[[str], None],
    night_tick: Callable[[float, Path, str, SleepRhythmState | None], None],
    releases: list[Callable[[], None]],
) -> None:
    status = _SleepStatus(home)
    profile = daily_profile_key(home)
    register_hold = host_function("register_inbound_hold_policy")
    decision = host_function("InboundHoldDecision")
    register_clock = host_function("register_profile_clock_tick")
    suppress = host_function("CronPreAgentSuppression")
    has_live_work = host_function("profile_has_live_inbound_work")

    def hold(request: InboundHoldRequest) -> InboundHoldDecision:
        assert decision is not None
        if is_test_isolated_turn(request.session_id):
            return decision()
        with status.check("ingress", request.session_id) as resolve:
            config = config_for_home(home)
            chat = chat_scope_from_source(request.route_source)
            kind = chat.chat_type
            private = kind in PRIVATE_CHAT_TYPES or kind == "c2c"
            if (
                _bool(config.get("shadow"), False)
                or not maintainer_anchor(config)
                or chat.is_bot
                or (not private and kind not in PUBLIC_CHAT_TYPES)
            ):
                return decision()

            data_dir = resolve(config)
            busy = request.responding or request.live_personal_async_work
            if request.test_preview:
                return decision(
                    held_until=profile_hold_until(
                        data_dir, profile, now=request.arrived_at, busy=busy
                    )
                )

            owner_message = ""
            if chat.visibility == "private" and request.message_id:
                if resolve_chat_identity(chat, config).maintainer:
                    owner_message = request.message_id
            signals = (
                tuple(
                    (message.message_id, message.arrived_at)
                    for message in request.held_messages
                )
                if owner_message
                else ()
            )
            with open_sleep_rhythm(data_dir, profile) as store:
                held_until = store.apply(
                    InboundActivity(request.arrived_at, busy, owner_message, signals)
                ).accepts_messages_at
            return decision(
                held_until=held_until,
                release_existing=held_until is None and bool(request.held_messages),
            )

    def tick(now: float, busy: bool) -> None:
        state = None
        data_dir = None
        owner = ""
        nightly = False
        try:
            with status.check("clock") as resolve:
                config = config_for_home(home)
                owner = maintainer_anchor(config)
                if _bool(config.get("shadow"), False) or not owner:
                    return
                nightly = _bool(config.get("nightly_journal"), False)
                data_dir = resolve(config)
                with open_sleep_rhythm(data_dir, profile) as store:
                    state = store.apply(
                        ClockTick(now, busy, enable_sleep=True, ignore_stale_clock=True)
                    )
        except _SLEEP_ERRORS:
            if data_dir is None:
                return
        for component, run in (
            ("image_completion", lambda: image_tick(owner)),
            (
                "internal_night",
                lambda: night_tick(now, data_dir, owner, state) if nightly else None,
            ),
        ):
            try:
                run()
            except _SLEEP_ERRORS as exc:
                error = type(exc).__name__
                logger.warning("sanae_mem: %s clock work failed (%s)", component, error)
                write_component_status(
                    data_dir,
                    component,
                    ok=False,
                    stage="clock",
                    error=error,
                    track_recovery=True,
                    transport=True,
                )

    def gate(
        job: Mapping[str, Any], identity: VerifiedCronEnvelope
    ) -> CronPreAgentSuppression | None:
        live_work = has_live_work
        assert suppress is not None and live_work is not None
        if (
            cron_profile_home(identity) != home
            or identity.job_id != job.get("id")
            or identity.bound_owner != job.get("bound_owner")
            or identity.activity_class != "action"
            or is_test_isolated_turn(identity.session_id)
        ):
            return None
        try:
            with status.check("schedule", identity.session_id) as resolve:
                config = config_for_home(home)
                if classify_cron_job(job, config) != "personal_cron":
                    return None
                if (
                    profile_hold_until(
                        resolve(config),
                        profile,
                        now=wall_time(),
                        busy=lambda: bool(live_work(home)),
                    )
                    is not None
                ):
                    return suppress("sleeping")
        except _SLEEP_ERRORS:
            return suppress("sleep_state_unavailable")
        return None

    if register_hold and decision:
        releases.append(register_hold(hold))
    if suppress and has_live_work:
        if release_gate := bind_host_callbacks(("cron_pre_agent_gate", gate)):
            releases.append(release_gate)
    if register_clock:
        releases.append(register_clock(tick))


@dataclass(frozen=True)
class NightEligibility:
    sleep_day: date
    asleep: bool


def night_eligibility(state: SleepRhythmState, now: float) -> NightEligibility | None:
    local = shanghai_datetime(now)
    if (
        state.stage == "asleep"
        and state.sleep_kind == "overnight"
        and state.sleep_started_at is not None
    ):
        if now - max(state.sleep_started_at, state.quiet_since) < 15 * 60:
            return None
        started = shanghai_datetime(state.sleep_started_at)
        day = sleep_day_date(started)
        if (
            started.date() == day
            and state.wake_target_at is not None
            and shanghai_datetime(state.wake_target_at).date() == day
        ):
            day = night_window_for(
                started, delay_minutes=state.catchup_delay_minutes
            ).day
        return NightEligibility(day, asleep=True)
    if state.stage == "awake" and time(3, 30) <= local.time() < time(4):
        return NightEligibility(sleep_day_date(local), asleep=False)
    return None


@dataclass(frozen=True)
class NightIntent:
    journal: str
    free_think: tuple[datetime, ...]
    public_browse: datetime | None
    bedtime: datetime
    defaulted: bool
    afterglow: str = ""


def _parse_time(day: date, raw: object) -> datetime:
    if not isinstance(raw, str) or len(raw) != 5 or raw[2] != ":":
        raise ValueError("Expected HH:MM")
    when = time.fromisoformat(raw)
    return datetime.combine(day, when, tzinfo=SHANGHAI_TZ)


def night_intent(
    text: str,
    eligibility: NightEligibility,
    state: SleepRhythmState,
    now: float,
) -> NightIntent:
    """Accept up to three quiet slots and one public slot safely inside the next awake window."""
    day = eligibility.sleep_day + timedelta(days=1)
    morning = night_window(eligibility.sleep_day).wake
    bedtime = night_window(day).bedtime
    earliest = morning + timedelta(minutes=state.catchup_delay_minutes + 15)
    if eligibility.asleep and state.accepts_messages_at is not None:
        earliest = max(earliest, shanghai_datetime(state.accepts_messages_at))
    earliest = max(earliest, shanghai_datetime(now))

    payload = try_load_braced_json(text) or {}
    journal = payload.get("journal")
    note = journal.strip() if isinstance(journal, str) else ""
    raw_afterglow = payload.get("afterglow")
    afterglow = (
        " ".join(raw_afterglow.split())[:160] if isinstance(raw_afterglow, str) else ""
    )
    free_raw, browse_raw = payload.get("free_think"), payload.get("public_browse")
    try:
        if (
            not isinstance(free_raw, list)
            or len(free_raw) > 3
            or "public_browse" not in payload
        ):
            raise ValueError("Missing or invalid time choices")
        free = tuple(sorted(_parse_time(day, choice) for choice in free_raw))
        browse = _parse_time(day, browse_raw) if browse_raw is not None else None
        ordered = sorted(free if browse is None else (*free, browse))
        if any(not earliest <= point < bedtime for point in ordered):
            raise ValueError("Time choice outside the awake window")
        if any(
            right - left < timedelta(minutes=30)
            for left, right in zip(ordered, ordered[1:])
        ):
            raise ValueError("Activity slots must keep a half-hour gap")
    except ValueError:
        free = tuple(
            point
            for hour in (10, 16, 22)
            if earliest
            <= (point := datetime.combine(day, time(hour), SHANGHAI_TZ))
            < bedtime
        )
        afternoon = datetime.combine(day, time(14), SHANGHAI_TZ)
        browse = afternoon if earliest <= afternoon < bedtime else None
        defaulted = True
    else:
        defaulted = False
    return NightIntent(note, free, browse, bedtime, defaulted, afterglow)


_PUBLIC_PROMPT = (
    "这是留给自己的消遣时间。随兴看想看的公开视频、听听公共话题。逛够了就安静收尾。"
)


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
    def key(self) -> tuple[str, str, str]:
        return self.profile, self.owner, self.eligibility.sleep_day.isoformat()

    @property
    def session_id(self) -> str:
        return f"vivemind:sleep-note:{self.profile}:{self.key[2]}"


def _claim_night(worker: Runtime, work: NightWork) -> bool:
    # The gateway's profile lane serializes this work. Reopen a claim left by a stopped process.
    with worker.sqlite.transaction() as conn:
        return (
            conn.execute(
                """INSERT INTO sleep_wake_claims(profile,owner_key,sleep_day,status,updated_at)
                 VALUES (?,?,?,'running',?)
                 ON CONFLICT(profile,owner_key,sleep_day) DO UPDATE SET updated_at=excluded.updated_at
                  WHERE sleep_wake_claims.status='running' """,
                (*work.key, work.stamp),
            ).rowcount
            == 1
        )


def _settle_night(
    worker: Runtime,
    work: NightWork,
    error: str,
    llm_error: str = "",
    *,
    afterglow: str = "",
) -> None:
    worker.sqlite.execute(
        "UPDATE sleep_wake_claims SET status=?,llm_error=?,last_error=?,afterglow=?,updated_at=? "
        "WHERE profile=? AND owner_key=? AND sleep_day=? AND status='running'",
        (
            "failed" if error else "completed",
            llm_error,
            error,
            afterglow,
            work.stamp,
            *work.key,
        ),
    )
    stage = "failed" if error else ("default_plan" if llm_error else "completed")
    worker.status_store.write_maintenance(
        "internal_night",
        ok=not (error or llm_error),
        stage=stage,
        error=error or llm_error,
        now=shanghai_datetime(work.now),
        track_recovery=True,
        transport=True,
    )


def _today_evidence(
    worker: Runtime,
    config: Mapping[str, Any],
    work: NightWork,
) -> tuple[SleepEvidence, ...]:
    start = datetime.combine(work.eligibility.sleep_day, time(4), SHANGHAI_TZ)
    _, start, stop = sleep_day_window(start)
    stop = min(stop, shanghai_datetime(work.now))
    since, through = start.timestamp(), stop.timestamp()
    items: dict[tuple[str, str], SleepEvidence] = {}

    def add(
        text: str,
        ref: str,
        *,
        platform: str,
        occurred_at: str,
        visibility: str = "private",
        viewing: bool = False,
        **provenance: str,
    ) -> None:
        text, ref = text.strip(), ref.strip()
        key = ref, occurred_at if viewing else ""
        if text and ref and key not in items:
            items[key] = SleepEvidence(
                text,
                work.owner,
                {
                    "kind": "self_activity",
                    "author_id": "self",
                    "material_kind": "raw",
                    "platform": platform,
                    "profile": work.profile,
                    "ref": ref,
                    "occurred_at": occurred_at,
                    "certainty": "verified",
                    "visibility": visibility,
                    **provenance,
                },
            )

    from hermes_host_contracts import find_bound_direct_conversation

    binding = wake_parent_identity(read_memory_identity(config, environ), work.profile)
    parent = find_bound_direct_conversation(work.home, binding) if binding else None
    if parent is not None:
        route = parent.route
        author = route.sender_id_alt or route.sender_id
        if worker.is_grounded_evidence_owner(
            route.profile,
            route.platform,
            author,
            route.scope_id,
            work.owner,
        ):
            for row in parent.authored_lines:
                when = shanghai_datetime(row.timestamp)
                if row.role == "user" and start <= when < stop:
                    add(
                        row.text,
                        row.message_id,
                        platform=route.platform,
                        occurred_at=when.isoformat(),
                        kind="maintainer",
                        author_id=author,
                        material_kind="",
                        session_key=route.session_key,
                        scope_id=route.scope_id,
                        chat_id=route.chat_id,
                        profile=route.profile,
                    )

    # Load finished owner events and public-safe watching evidence using the same connection.
    with worker.sqlite.read_connection(required=True) as conn:
        assert conn is not None
        rows = conn.execute(
            """SELECT id,source_context,raw,created_at FROM events WHERE owner_key=? AND blacklist=0
               AND experience_subject='sanae' AND fact_subject='sanae' AND expired_at IS NULL
               AND julianday(created_at)>=julianday(?) AND julianday(created_at)<julianday(?)
               ORDER BY id DESC LIMIT 12""",
            (work.owner, start.isoformat(), stop.isoformat()),
        ).fetchall()
        watches = read_sleep_video_watches(
            conn, owner=work.owner, since=since, through=through
        )

    for row in rows:
        origin = parse_source(row["source_context"])
        if origin and origin["certainty"] == "verified" and origin["ref"]:
            add(
                row["raw"].strip()[:800],
                f"event:{row['id']}:{origin['ref']}",
                platform=origin["platform"] or "cron",
                occurred_at=row["created_at"],
            )
    for watch in watches:
        when = shanghai_datetime(datetime.fromisoformat(watch.watched_at))
        if not start <= when < stop or not watch.title.strip():
            continue
        mode = {part.strip() for part in watch.mode.split("+") if part.strip()}
        if "mixed" in mode or {"video_analysis", "captions_only"} <= mode:
            text = f"观看并阅读了《{watch.title}》的画面与字幕"
        elif "captions_only" in mode:
            text = f"阅读了《{watch.title}》的视频字幕"
        else:
            text = f"观看了《{watch.title}》"
        if watch.source_note:
            text = f"〔{watch.source_note}〕{text}"
        if excerpt := watch.public_excerpt.strip():
            text += f"：{excerpt[:500]}"
        add(
            text,
            watch.origin.ref,
            platform=watch.origin.platform,
            occurred_at=when.isoformat(),
            visibility=watch.visibility,
            viewing=True,
        )

    for record in confirmed_scheduled_sends(
        work.home, work.owner, since=since, through=through, limit=12
    ):
        if speech := cron_speech(record.text, activity_class=record.activity_class):
            add(
                speech[:800],
                f"cron-send:{record.row_id}:{record.execution_id}:{record.message_id}",
                platform=record.platform or "cron",
                occurred_at=shanghai_datetime(record.delivered_at).isoformat(),
                source_plugin="hermes.cron_receipt",
            )
    return tuple(items.values())


def _night_material(evidence: tuple[SleepEvidence, ...]) -> str:
    displayed = []
    for sample in evidence:
        source = sample.source
        if source["kind"] == "maintainer":
            role = "维护者原话"
        elif source.get("source_plugin") == "hermes.cron_receipt":
            role = "已核验本人实发的话"
        elif source["visibility"] == "public":
            role = "公共观看"
        else:
            role = "来源已知的本人活动"
        displayed.append({"source": role, "text": sample.text})
    return json.dumps(displayed, ensure_ascii=False)


def _generate_night_intent(
    worker: Runtime,
    work: NightWork,
    evidence: tuple[SleepEvidence, ...],
) -> tuple[NightIntent, str, str]:
    try:
        material = _night_material(evidence)
        energy = work.state.energy_band_zh
        asleep = "已入睡" if work.eligibility.asleep else "仍清醒"
        scope = wake_base_scope(
            work.home,
            worker.data_dir,
            owner=work.owner,
            session_id=work.session_id,
            profile=work.profile,
            turn_id=work.session_id,
        )
        authority = restricted_wake_authority(
            "no_outbound",
            scope=scope,
        )
        _, prefix, view = build_sanae_wake_base(
            worker,
            authority,
        )
    except _SLEEP_ERRORS as exc:
        logger.warning("sanae_mem: sleep-night context failed (%s)", type(exc).__name__)
        return (
            night_intent("", work.eligibility, work.state, work.now),
            type(exc).__name__,
            "",
        )

    system_prompt = "\n\n".join(part for part in (prefix, view) if part)
    planned = (
        "眼下是你自己安静的一刻。今天有什么真的留在心里的客观事实或明确想法，可以写进 journal；"
        "若没有新素材或只是平淡一天，journal 留空串，不必硬凑日记。"
        "若用搜索工具查出或前情里带出往日旧记忆，只作此刻理解用的上下文参考，绝不能当成今天新发生的事再写入 journal。"
        "回想原话时保留是谁说的，把各自的打算和已经发生的事分开写。"
        "如果今晚心里还留着一句很轻的主观余味想带到明早醒来，可写在 afterglow（最多一句，没有就填 null）。"
        "明天愿意在哪几个空档放放空（若心里还挂着没办完的承诺或约定，可以把其中一个空档挑在合适的时段），想刷视频也可以留一个时间。"
        '只输出 {"journal":"第一人称正文或空串","afterglow":null或"一句主观余味","free_think":["HH:MM"],"public_browse":null或"HH:MM"}。'
        f"\n\n今天确实发生过的材料：{material}\n眼下是 {work.stamp}，{asleep}，精力 {energy}。"
    )
    llm_error = ""
    try:
        result = run_detached_wake(authority, planned, system_prompt, max_iterations=4)
        text = result.text
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "sanae_mem: sleep-night model unavailable (%s)", type(exc).__name__
        )
        llm_error = type(exc).__name__
        text = ""
    return night_intent(text, work.eligibility, work.state, work.now), "", llm_error


def _install_next_day(
    intent: NightIntent, config: Mapping[str, Any], work: NightWork
) -> str:
    day = work.eligibility.sleep_day + timedelta(days=1)
    target = _private_free_think_target(config)
    planned = []
    if _free_think_enabled(config):
        planned.extend(
            (
                "free_think",
                f"{_FREE_THINK_PREFIX}{work.owner} / {when:%Y-%m-%d %H:%M}",
                when,
                _FREE_THINK_PROMPT,
                _FREE_THINK_TOOLSETS,
            )
            for when in intent.free_think
        )
        bedtime = intent.bedtime
        if target and bedtime > shanghai_datetime(work.now):
            planned.append(
                (
                    "bedtime_goodnight",
                    f"{_BEDTIME_GOODNIGHT_PREFIX}{work.owner} / {day}",
                    bedtime,
                    _BEDTIME_GOODNIGHT_PROMPT,
                    ["no_mcp"],
                )
            )
    if intent.public_browse is not None:
        planned.append(
            (
                "public_browse",
                f"{PUBLIC_BROWSE_PREFIX}{day}",
                intent.public_browse,
                _PUBLIC_PROMPT,
                ["bilibili_explore", "bilibili_social", "image_gen", "web", "no_mcp"],
            )
        )

    errors = []
    for label, name, when, prompt, toolsets in planned:
        public = label == "public_browse"
        bedtime = label == "bedtime_goodnight"
        owner = "" if public else work.owner

        def owns(
            job: Mapping[str, object], owner: str = owner, bedtime: bool = bedtime
        ) -> bool:
            metadata = job.get("job_metadata")
            return (job.get("bound_owner") or "") == owner and (
                not bedtime
                or isinstance(metadata, Mapping)
                and metadata.get("bedtime_goodnight") is True
            )

        try:
            host_bridge.sync_plugin_cron_job(
                name=name,
                enabled=True,
                match_fn=owns,
                no_agent=False,
                schedule=when.isoformat(timespec="seconds"),
                repeat=1,
                prompt=prompt,
                deliver="local" if public else target,
                failure_deliver="local",
                activity_class="action",
                enabled_toolsets=toolsets,
                job_metadata={
                    "managed_executor": PUBLIC_BROWSE_EXECUTOR
                    if public
                    else PRIVATE_EXECUTOR,
                    **(
                        {"bedtime_goodnight": True, "bedtime_day": day.isoformat()}
                        if bedtime
                        else {"night_plan_day": day.isoformat()}
                    ),
                },
                **({"bound_owner": owner} if owner else {}),
            )
        except _SLEEP_ERRORS as exc:
            error = type(exc).__name__
            logger.warning(
                "sanae_mem: sleep-night %s install failed (%s)", label, error
            )
            errors.append(f"schedule:{label}:{error}")
    return ";".join(errors)


def _run_night(provider: SanaeMemProvider, data_dir: Path, work: NightWork) -> None:
    config = bound_runtime_config(provider, work.home, work.owner, data_dir)
    if config is None or not _bool(config.get("nightly_journal"), False):
        return
    with provider.open_runtime(
        work.home,
        config,
        session_id=work.session_id,
        platform="cron",
        agent_context="cron",
    ) as worker:
        if not _claim_night(worker, work):
            return
        evidence_error = note_error = ""
        try:
            evidence = _today_evidence(worker, config, work)
        except _SLEEP_ERRORS as exc:
            evidence = ()
            evidence_error = type(exc).__name__
            logger.warning(
                "sanae_mem: sleep-night evidence failed (%s)", evidence_error
            )
        intent, context_error, llm_error = _generate_night_intent(
            worker, work, evidence
        )
        try:
            note = worker.memory_staging_store.append_sleep_note(
                SleepStagingSubmission(
                    work.owner,
                    work.profile,
                    work.eligibility.sleep_day,
                    intent.journal,
                    evidence,
                    work.now,
                )
            )
            if note is not None:
                worker.queue_staging_review(session_id=work.session_id)
        except _SLEEP_ERRORS as exc:
            note_error = type(exc).__name__
            logger.warning("sanae_mem: sleep-night staging failed (%s)", note_error)
        schedule_error = _install_next_day(intent, config, work)
        _settle_night(
            worker,
            work,
            schedule_error or evidence_error or context_error or note_error,
            llm_error,
            afterglow=intent.afterglow,
        )


def register_night_wake(
    home: Path, provider: SanaeMemProvider
) -> tuple[
    Callable[[float, Path, str, SleepRhythmState | None], None], Callable[[], None]
]:
    clock_tasks = BackgroundTasks()
    submitted: tuple[Path, str, str] | None = None

    def tick(
        now: float,
        data_dir: Path,
        owner: str,
        state: SleepRhythmState | None,
    ) -> None:
        nonlocal submitted
        if not host_bridge.managed_wake_available():
            return
        if state is None:
            state = read_sleep_rhythm(data_dir, daily_profile_key(home))
        if state is None or (allowed := night_eligibility(state, now)) is None:
            return
        identity = (data_dir, owner, allowed.sleep_day.isoformat())
        if submitted == identity:
            return
        work = NightWork(home, owner, current_profile(home), now, state, allowed)
        if (
            submit_background_job(
                clock_tasks,
                (data_dir, f"{work.profile}:sleep-note", "cron"),
                lambda: _run_night(provider, data_dir, work),
                session_id=work.session_id,
            )
            is not None
        ):
            submitted = identity

    def browse(turn: ManagedCronTurn) -> ManagedCronResult:
        from hermes_host_contracts import ManagedCronResult

        env = turn.execution
        if not is_public_browse_cron(env):
            return ManagedCronResult("failed", "public_browse_private_binding")
        config = provider.runtime_config(home)
        if _bool(config.get("shadow"), False) or not _bool(
            config.get("nightly_journal"), False
        ):
            return ManagedCronResult("failed", "public_browse_disabled")
        data_dir = cron_data_dir(home, config)
        try:
            if (
                turn.should_stop()
                or profile_hold_until(data_dir, daily_profile_key(home)) is not None
            ):
                return ManagedCronResult("deferred", "public_browse_sleeping")
            turn_id = f"cron:{env.job_id}:{env.execution_id}"
            scope = wake_base_scope(
                home,
                data_dir,
                owner="",
                session_id=env.session_id,
                profile=env.profile or current_profile(home),
                turn_id=turn_id,
            )
            authority = restricted_wake_authority("public_clean", scope=scope)
            with provider.open_runtime(
                home,
                config,
                session_id=env.session_id,
                platform="cron",
                agent_context="cron",
                read_only=True,
            ) as worker:
                _, prefix, view = build_sanae_wake_base(worker, authority)
                result = run_detached_wake(
                    authority,
                    _PUBLIC_PROMPT,
                    "\n\n".join(part for part in (prefix, view) if part),
                    watch_reader=worker,
                )
            error = (
                "public_browse_reads_failed"
                if public_browse_reads_failed(result.messages)
                else ""
            )
        except _SLEEP_ERRORS as exc:
            error = type(exc).__name__
        _wake_status(provider, home, "public_browse", "run", error, data_dir=data_dir)
        return ManagedCronResult("failed" if error else "completed", error)

    return tick, register_managed_wake_binding(home, PUBLIC_BROWSE_EXECUTOR, browse)
