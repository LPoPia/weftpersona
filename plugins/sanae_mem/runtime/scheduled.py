"""Install and run ViveMind's private tasks through the original Hermes scheduler."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from sanae_mem.cognitive.state.contracts import (
    CronRunCompletion,
    FreeThinkMaterial,
    FreeThinkSettlement,
    TurnScope,
    TurnStateSnapshot,
)
from sanae_mem.cognitive.state.curiosity import (
    CuriosityThreadRef,
    restore_curiosity_threads,
)
from sanae_mem.cognitive.state.free_think_material import (
    discard_passages,
    source_findings,
    web_findings,
)
from sanae_mem.cognitive.state.turn_snapshot import turn_snapshots
from sanae_mem.governance.runtime_registry import resolve_active_provider

from ..cognitive.daily_inputs import DAILY_SEMANTIC_TIMEOUT
from ..cognitive.life_context import (
    JOURNAL_CLOSE_HOUR,
    collect_life_experiences,
    maintain_journal,
)
from ..cognitive.night_impression import refresh_nightly_recent
from ..cognitive.night_meme import NightMemeTarget, refresh_nightly_memes
from ..cognitive.turn import settle_turn
from ..domains.memes import MEME_SEARCH_SCHEMA
from ..governance.account_binding import current_profile, maintainer_anchor
from ..governance.free_think_state import (
    _DIARY_TOOL,
    _FREE_THINK_PREFIX,
    _FREE_THINK_PROMPT,
    _FREE_THINK_SCHEDULE,
    _FREE_THINK_TOOLSETS,
    _LEGACY_FREE_THINK_PROMPTS,
    _SHANGHAI,
    PRIVATE_EXECUTOR,
    PUBLIC_BROWSE_EXECUTOR,
    PUBLIC_BROWSE_PREFIX,
    VerifiedPersonalCron,
    _free_think_enabled,
    _private_free_think_target,
    is_private_wake_job,
    verify_personal_cron,
)
from ..governance.free_think_state import _owned_free_think_job as _owned_free_think_job
from ..governance.source_context import daily_profile_key
from ..governance.turn_authority import (
    PRIVATE_MEME_TOOL,
    PRIVATE_MEME_TOOLSET,
    live_execution,
    verified_image_wake_owner,
)
from ..infra import host_bridge
from ..infra.atomic_io import atomic_json_write, atomic_write_text, file_lock
from ..infra.chat_scope import ChatScope
from ..infra.clock import shanghai_datetime
from ..infra.contracts import ViveMindError
from ..infra.host_bridge import CronCompletion, PluginRegistration, get_hermes_home
from ..infra.textutil import _bool
from ..storage.background_tasks import submit_background_job
from ..storage.database import connect_readonly, open_database
from ..storage.inner_state_store import InnerStateView, read_state
from .tool_router import dispatch

if TYPE_CHECKING:
    from .provider import Runtime, SanaeMemProvider

logger = logging.getLogger(__name__)

_NIGHTLY_NAME = "ViveMind: nightly journal"
_NIGHTLY_SCRIPT = "vivemind-nightly.py"
_PAUSED_BY_PLUGIN = "Disabled in ViveMind configuration"


def _is_legacy_browse_job(job: Mapping[str, object], owner: str) -> bool:
    schedule = job.get("schedule")
    repeat = job.get("repeat")
    if (
        not isinstance(schedule, Mapping)
        or schedule.get("kind") != "once"
        or not isinstance(repeat, Mapping)
        or repeat.get("times") != 1
    ):
        return False
    run_at = schedule.get("run_at")
    if not isinstance(run_at, str):
        return False
    try:
        date_tag = shanghai_datetime(datetime.fromisoformat(run_at)).strftime("%d%m")
    except ValueError:
        return False
    return (
        job.get("name") == f"sanae-browse-{date_tag}"
        and job.get("bound_owner") == owner
        and job.get("activity_class") == "action"
        and job.get("no_agent") is False
        and job.get("script") is None
        and job.get("deliver") == "local"
        and job.get("failure_deliver") == "local"
        and job.get("enabled_toolsets") is None
        and job.get("workdir") is None
    )


def _nightly_launcher(hermes_source: Path) -> str:
    return f"""# Installed by ViveMind; implementation lives in the memory provider.
import os
import sys
from pathlib import Path

os.environ["HERMES_HOME"] = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, {str(hermes_source)!r})
from plugins.memory import load_memory_provider

provider = load_memory_provider("sanae_mem")
if provider is None:
    raise SystemExit("ViveMind nightly journal: memory provider unavailable")
result = provider.run_installed_nightly_journal()
if not result.get("ok"):
    raise SystemExit("ViveMind nightly journal: " + str(result.get("reason", "failed")))
print("ViveMind nightly journal: complete")
"""


def sync_scheduled_jobs(config: dict) -> None:
    home = get_hermes_home()
    managed = host_bridge.managed_wake_available()
    managed_settings: dict[str, Any] = (
        {"job_metadata": {"managed_executor": PRIVATE_EXECUTOR}} if managed else {}
    )
    launcher = home / "scripts" / _NIGHTLY_SCRIPT
    owner = maintainer_anchor(config)
    target = _private_free_think_target(config)
    nightly = (
        _bool(config.get("nightly_journal"), False)
        and not _bool(config.get("shadow"), False)
        and bool(owner)
    )
    free_think = bool(owner and target and _free_think_enabled(config))
    if not (nightly or free_think or launcher.is_file() or (home / "cron").is_dir()):
        return

    source_root = host_bridge.hermes_source_root()
    if source_root is None:
        return
    with file_lock(home / "sanae-mem" / "scheduled-jobs.lock"):
        if nightly:
            launcher.parent.mkdir(parents=True, exist_ok=True)
            expected = _nightly_launcher(source_root)
            if not launcher.exists() and not launcher.is_symlink():
                atomic_write_text(launcher, expected)
            elif launcher.read_text(encoding="utf-8") != expected:
                raise RuntimeError("ViveMind nightly launcher path is already occupied")
        host_bridge.sync_plugin_cron_job(
            enabled=nightly,
            name=_NIGHTLY_NAME,
            match_fn=lambda job: (
                bool(job.get("no_agent")) and job.get("script") == _NIGHTLY_SCRIPT
            ),
            prompt=None,
            script=_NIGHTLY_SCRIPT,
            no_agent=True,
            schedule="0 23 * * *",
            deliver="local",
            paused_reason=_PAUSED_BY_PLUGIN,
            timezone=_SHANGHAI,
            failure_deliver="local",
        )
        for job in host_bridge.list_plugin_cron_jobs(include_disabled=True):
            enabled = bool(job.get("enabled"))
            settings = job.get("job_metadata")
            metadata = dict(settings) if isinstance(settings, Mapping) else {}
            managed_executor = metadata.get("managed_executor")
            old_planner = (
                isinstance(job.get("script"), str)
                and Path(job["script"]).name == "sanae_night_planner.sh"
            )
            if (
                managed
                and owner
                and enabled
                and (old_planner or _is_legacy_browse_job(job, owner))
            ):
                host_bridge.pause_plugin_cron_job(
                    job["id"],
                    reason="Replaced by sleep-day planning",
                )
                continue

            free_think_job = _owned_free_think_job(job)
            if (
                managed
                and not free_think_job
                and managed_executor is None
                and is_private_wake_job(job, owner)
            ):
                host_bridge.sync_plugin_cron_job(
                    name=job["name"],
                    enabled=enabled,
                    match_fn=lambda entry, job_id=job["id"]: entry.get("id") == job_id,
                    refresh=True,
                    job_metadata={**metadata, "managed_executor": PRIVATE_EXECUTOR},
                )
            public_browse = managed_executor == PUBLIC_BROWSE_EXECUTOR or str(
                job.get("name") or ""
            ).startswith(PUBLIC_BROWSE_PREFIX)
            unwanted = (
                free_think_job
                and (not free_think or not _owned_free_think_job(job, owner))
            ) or (public_browse and not job.get("bound_owner") and not nightly)
            if enabled and unwanted:
                host_bridge.pause_plugin_cron_job(job["id"], reason=_PAUSED_BY_PLUGIN)
        if owner:
            host_bridge.sync_plugin_cron_job(
                enabled=free_think,
                name=_FREE_THINK_PREFIX + owner,
                match_fn=lambda job: _owned_free_think_job(dict(job), owner),
                refresh=True,
                prompt=_FREE_THINK_PROMPT,
                migrate_prompts=_LEGACY_FREE_THINK_PROMPTS,
                no_agent=False,
                script=None,
                deliver=target or "local",
                bound_owner=owner,
                activity_class="action",
                enabled_toolsets=_FREE_THINK_TOOLSETS,
                schedule=_FREE_THINK_SCHEDULE,
                paused_reason=_PAUSED_BY_PLUGIN,
                timezone=_SHANGHAI,
                failure_deliver="local",
                **managed_settings,
            )


def run_installed_nightly_journal(
    provider: SanaeMemProvider, *, now: datetime | None = None
) -> dict:
    home = get_hermes_home().resolve()
    config = provider.runtime_config(home)
    if _bool(config.get("shadow"), False):
        return {"ok": False, "reason": "shadow"}
    if not _bool(config.get("nightly_journal"), False):
        return {"ok": False, "reason": "disabled"}
    owner = maintainer_anchor(config)
    if not owner:
        return {"ok": False, "reason": "untrusted_owner"}
    close = shanghai_datetime(now)
    if close.hour < JOURNAL_CLOSE_HOUR:
        return {"ok": False, "reason": "before_close"}

    session_id = "vivemind:nightly"
    profile = current_profile(home)
    with (
        host_bridge.turn_envelope_scope(
            platform="cron", session_id=session_id, is_cron=True
        ),
        provider.open_runtime(
            home, config, session_id=session_id, platform="cron", agent_context="cron"
        ) as runtime,
    ):
        return _maintain_nightly(runtime, config, owner, profile, close)


def _maintain_nightly(
    worker: Runtime,
    config: dict[str, Any],
    owner: str,
    profile: str,
    close: datetime,
) -> dict:
    failures = []
    journal: dict[str, Any] = {"ok": False, "reason": "missing_result"}

    def run(
        label: str,
        component: str,
        stage: str,
        action: Callable[[], object],
        *,
        default_error: str = "",
        report_success: bool = False,
    ) -> None:
        error = ""
        try:
            if action() is False:
                error = default_error
        except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
            error = type(exc).__name__
        if error:
            failure = f"{label}:{error}"
            if label == "journal":
                failures.insert(0, failure)
            else:
                failures.append(failure)
            logger.warning("sanae_mem: nightly %s failed (%s)", label, error)
        if report_success or (error and error != default_error):
            recovery = component == "commitments"
            worker.status_store.write_maintenance(
                component,
                ok=not error,
                stage=stage if error else "complete",
                error=error,
                now=close,
                track_recovery=recovery,
                transport=recovery,
            )

    def write_journal() -> None:
        nonlocal journal
        journal = maintain_journal(worker, now=close)

    def compact() -> None:
        result = worker.lifecycle.run_compaction(close, promote_reviewed=True)
        errors = [
            (stage, error.split(":", 1)[0])
            for stage, error in (
                ("impression_decay", result.impression_decay_error),
                ("distill", result.distill_error),
                ("nightly_promotion", result.nightly_promotion_error),
            )
            if error
        ]
        if errors:
            stage, code = errors[0]
            worker.status_store.write_maintenance(
                "nightly_compaction",
                ok=False,
                stage=stage,
                error=code,
                now=close,
            )
            failures.extend(f"{stage}:{code}" for stage, code in errors)

    def refresh_memes() -> bool:
        hints = worker.memory_staging_store.reviewed_meme_hint_refs(owner)
        return refresh_nightly_memes(
            worker.sqlite,
            worker.memes,
            NightMemeTarget(owner, profile, config, close, staged_hint_refs=hints),
            worker.runtime_llm(),
        )

    run(
        "commitments",
        "commitments",
        "archive",
        lambda: worker.commitments.archive_stale_commitments(
            owner_key=owner, now=close
        ),
        report_success=True,
    )
    run(
        "memory_staging",
        "staging_router",
        "nightly",
        lambda: worker.memory_staging_store.drain(
            worker, owner=owner, profile=profile, now=close
        ),
        default_error="review_failed",
    )
    try:
        run("journal", "nightly_journal", "run", write_journal)
    finally:
        previous_count = len(failures)
        run("compact", "nightly_compaction", "compact", compact)
        if len(failures) == previous_count:
            worker.status_store.write_maintenance(
                "nightly_compaction",
                ok=True,
                stage="complete",
                now=close,
            )
    run(
        "impression_recent",
        "night_impression_recent",
        "refresh",
        lambda: refresh_nightly_recent(
            worker.sqlite,
            worker.data_dir,
            worker.daily_profile_key,
            close,
            worker.runtime_llm(),
        ),
        default_error="flash_unavailable_or_invalid",
        report_success=True,
    )
    run(
        "meme_review",
        "nightly_meme_review",
        "review",
        refresh_memes,
        default_error="flash_unavailable_or_invalid",
        report_success=True,
    )
    if not journal["ok"] and not any(
        error.startswith("journal:") for error in failures
    ):
        error = journal["reason"].split(":", 1)[0]
        logger.warning("sanae_mem: installed nightly journal failed (%s)", error)
        failures.insert(0, "journal:" + error)
    return (
        {**journal, "ok": False, "reason": ", ".join(failures)} if failures else journal
    )


def register_free_think_hooks(
    ctx: PluginRegistration[SanaeMemProvider],
    prototype: SanaeMemProvider,
    *,
    native_turn_context: bool,
) -> Callable[[], None]:
    registered_home = get_hermes_home().resolve()

    def active_cron(
        home: Path, session_id: str = "", *, free_think: bool = False
    ) -> tuple[dict[str, Any], VerifiedPersonalCron] | None:
        if (
            home != registered_home
            or (envelope := live_execution(registered_home, session_id)) is None
        ):
            return None
        config = prototype.runtime_config(registered_home)
        run = verify_personal_cron(envelope, config, active_owner=envelope.bound_owner)
        return (config, run) if run and (not free_think or run.is_free_think) else None

    def append_context(*, session_id="", **turn):
        if not session_id:
            return None
        # Native Tier 2 runs after pre_llm_call, and needs an initialized cron provider.
        if native_turn_context:
            runtime = resolve_active_provider(registered_home, session_id)
            if runtime is not None and runtime.agent_context == "cron":
                return None
        if (active := active_cron(get_hermes_home().resolve(), session_id)) is None:
            return None
        config, run = active
        with prototype.open_runtime(
            registered_home,
            config,
            session_id=run.session_id,
            platform="cron",
            agent_context="cron",
            read_only=True,
        ) as worker:
            block = worker.current_turn_context(
                session_id=run.session_id, synthetic=False, **turn
            )
            return {"context": block, "ephemeral": True} if block else None

    def diary_identity(home: Path, session_id: str = "") -> tuple[str, str] | None:
        if home != registered_home:
            return None
        if active := active_cron(home, session_id):
            _, run = active
            return run.owner_key, run.execution_id
        active_session = session_id
        if not active_session:
            fields = host_bridge.current_chat_fields()
            active_session = fields.session_id if fields is not None else ""
        owner = verified_image_wake_owner(
            home, prototype.runtime_config(registered_home), active_session
        )
        return (owner, active_session) if owner else None

    def append_diary(args, *, session_id="", **_):
        home = get_hermes_home().resolve()
        if home != registered_home:
            return json.dumps({"ok": False, "error": "Profile changed."})
        identity = diary_identity(home, session_id)
        text = args.get("text") if isinstance(args, dict) else None
        if identity is None or not isinstance(text, str) or not text.strip():
            return json.dumps(
                {
                    "ok": False,
                    "error": "A verified personal wake run and nonempty text are required.",
                }
            )
        owner_key, execution_id = identity
        diary = registered_home / "diary"
        if diary.resolve() != diary:
            return json.dumps(
                {"ok": False, "error": "Diary folder is outside the profile."}
            )
        diary.mkdir(mode=0o700, exist_ok=True)
        text = text.strip()
        entry = hashlib.sha256(
            f"{owner_key}:{execution_id}:{text}".encode()
        ).hexdigest()
        path = diary / f"free-think-{entry}.md"
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return json.dumps({"ok": True, "already_written": True})
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(
                    f"# {datetime.now().astimezone().isoformat(timespec='minutes')}\n\n{text}\n"
                )
        except (OSError, UnicodeError):
            path.unlink(missing_ok=True)
            raise
        return json.dumps({"ok": True})

    def observe_cron_response(
        *,
        session_id: str = "",
        assistant_response: object = None,
        conversation_history: object = None,
        **_: object,
    ) -> None:
        if (
            not session_id
            or not isinstance(assistant_response, str)
            or not assistant_response.strip()
        ):
            return
        active = active_cron(get_hermes_home().resolve(), session_id)
        if active is None:
            return
        config, identity = active
        data_dir = cron_data_dir(registered_home, config)
        key = CronOccurrence(
            registered_home, data_dir, identity.job_id, identity.execution_id
        )
        capture_cron_snapshot(
            prototype,
            key,
            identity,
            assistant_response=assistant_response,
            conversation_history=conversation_history,
        )

    def on_cron_completion(event: CronCompletion) -> None:
        home = host_bridge.cron_profile_home(event)
        if (
            home != registered_home
            or home != get_hermes_home().resolve()
            or not event.job_id
            or not event.execution_id
        ):
            return
        config = prototype.runtime_config(home)
        key = CronOccurrence(
            home, cron_data_dir(home, config), event.job_id, event.execution_id
        )
        if event.status == "completed" and (
            identity := verify_personal_cron(event, config)
        ):
            settle_personal_cron(prototype, key, completion=(event, identity))
            return
        discard_cron_snapshot(prototype, key)

    def search_meme(args: dict[str, object], **_: object) -> str:
        home = get_hermes_home().resolve()
        if home != registered_home:
            raise PermissionError("Profile changed before private meme lookup")
        active = active_cron(home, free_think=True)
        if active is None:
            raise PermissionError(
                "Meme lookup requires a verified free-think occurrence"
            )
        config, run = active
        with prototype.open_runtime(
            registered_home,
            config,
            session_id=run.session_id,
            platform="cron",
            agent_context="cron",
            read_only=True,
        ) as worker:
            result = dispatch(
                worker,
                PRIVATE_MEME_TOOL,
                args,
                session_id=run.session_id,
                turn_id=f"cron:{run.job_id}:{run.execution_id}",
                synthetic=False,
            )
            return json.dumps({"ok": True, "result": result}, ensure_ascii=False)

    def free_think_tools_available() -> bool:
        return active_cron(get_hermes_home().resolve(), free_think=True) is not None

    def personal_cron_diary_available() -> bool:
        if diary_identity(get_hermes_home().resolve()) is not None:
            return True
        getter = host_bridge.host_function("current_restricted_turn_policy")
        policy = getter() if getter is not None else None
        return bool(
            policy is not None
            and policy.audience == "private_owner"
            and _DIARY_TOOL in policy.allowed_tools
        )

    register = getattr(ctx, "register_tool", None)
    if callable(register):
        if mark_uncached := host_bridge.host_function("mark_uncached_check_fn"):
            mark_uncached(free_think_tools_available)
            mark_uncached(personal_cron_diary_available)
        register(
            name=PRIVATE_MEME_TOOL,
            toolset=PRIVATE_MEME_TOOLSET,
            schema=dict(MEME_SEARCH_SCHEMA),
            handler=search_meme,
            check_fn=free_think_tools_available,
        )
        register(
            name=_DIARY_TOOL,
            toolset=_DIARY_TOOL,
            handler=append_diary,
            schema={
                "name": _DIARY_TOOL,
                "description": "自由放空或私下醒着时留一段给自己的日记。",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
            check_fn=personal_cron_diary_available,
        )
    ctx.register_hook("pre_llm_call", append_context)
    ctx.register_hook("post_llm_call", observe_cron_response)
    return host_bridge.bind_host_callbacks(
        ("cron_completion_handler", on_cron_completion)
    ) or (lambda: None)


CRON_SETTLEMENT_WAIT_SECONDS = DAILY_SEMANTIC_TIMEOUT + 5.0
_MATCH = "profile_key=? AND job_id=? AND execution_id=?"
_CRON_READ_ERRORS = (OSError, sqlite3.Error, ViveMindError)


@dataclass(frozen=True)
class CronOccurrence:
    home: Path
    data_dir: Path
    job_id: str
    execution_id: str

    @cached_property
    def turn_id(self) -> str:
        return f"cron:{self.job_id}:{self.execution_id}"

    @cached_property
    def db(self) -> Path:
        return self.data_dir / "sanae.db"

    @cached_property
    def profile_key(self) -> str:
        return daily_profile_key(self.home)

    @cached_property
    def params(self) -> tuple[str, str, str]:
        return self.profile_key, self.job_id, self.execution_id

    @cached_property
    def snapshot_path(self) -> Path:
        digest = hashlib.sha256(json.dumps(self.params).encode("utf-8")).hexdigest()
        return self.data_dir / "cron-read-snapshots" / (digest + ".json")


def cron_data_dir(home: Path, config: Mapping[str, object]) -> Path:
    configured = config.get("data_dir")
    return (
        (Path(str(configured)) if configured else home / "sanae-mem")
        .expanduser()
        .resolve()
    )


def bound_runtime_config(
    provider: SanaeMemProvider | Runtime,
    home: Path,
    owner: str,
    data_dir: Path | None = None,
) -> dict[str, Any] | None:
    config = provider.runtime_config(home)
    if (
        not owner
        or _bool(config.get("shadow"), False)
        or maintainer_anchor(config) != owner
        or (data_dir is not None and cron_data_dir(home, config) != data_dir)
    ):
        return None
    return config


def _read_occurrence(key: CronOccurrence) -> sqlite3.Row | None:
    with closing(connect_readonly(key.db)) as conn:
        try:
            return conn.execute(
                f"SELECT * FROM cron_state_settlements WHERE {_MATCH}",
                key.params,
            ).fetchone()
        except sqlite3.OperationalError as exc:
            # An older database may not yet contain the cron ledger.
            if str(exc) != "no such table: cron_state_settlements":
                raise
            return None


def _same_occurrence_owner(
    stored: sqlite3.Row | None, run: VerifiedPersonalCron
) -> bool:
    return stored is not None and (stored["owner_key"], stored["session_id"]) == (
        run.owner_key,
        run.session_id,
    )


def _report_failure(
    prototype: SanaeMemProvider, key: CronOccurrence, error: str
) -> None:
    logger.warning("sanae_mem: cron settlement %s (%s)", error, key.execution_id)
    if host_bridge.is_test_isolated_turn():
        return
    with host_bridge.turn_envelope_scope(platform="cron", is_cron=True):
        prototype.status_store.write_maintenance(
            "cron_settlement",
            ok=False,
            stage="settle",
            error=error,
            data_dir=key.data_dir,
            details={"job_id": key.job_id, "execution_id": key.execution_id},
        )


def confirmed_scheduled_sends(
    home: Path,
    owner: str,
    *,
    since: float,
    through: float | None = None,
    occurrence: CronOccurrence | None = None,
    limit: int | None = None,
) -> tuple[host_bridge.VerifiedCronSend, ...]:
    with host_bridge.hermes_home_scope(home):
        rows = host_bridge.query_verified_cron_send_records(
            bound_owners=(owner,),
            activity_class="action",
            execution_id=occurrence.execution_id if occurrence else "",
            job_id=occurrence.job_id if occurrence else "",
            since_ts=since,
            until_ts=through,
            limit=limit,
        )
        if occurrence is None:
            rows = host_bridge.exclude_failed_cron_sends(rows)
    return tuple(
        row
        for row in rows
        if row.message_id
        and row.execution_id
        and row.text.strip()
        and row.delivered_at > 0
        and (through is None or since <= row.delivered_at < through)
    )


def _cron_experience_watermark(
    view: InnerStateView | None, stamp: float
) -> float | None:
    if view is None:
        return None
    candidates = [
        ts
        for ts in (
            view.head.processed_at,
            view.private.processed_at if view.private is not None else None,
            view.private.updated_at if view.private is not None else None,
        )
        if ts is not None and ts <= stamp
    ]
    return max(candidates) if candidates else None


def _turn_settled_by_delivery(
    sqlite: Any, profile_key: str, owner: str, turn_id: str
) -> bool:
    if not turn_id:
        return False
    row = sqlite.fetchone(
        """SELECT 1 FROM inner_state_revisions
            WHERE profile_key=? AND turn_id=? AND source <> 'manual'
           UNION ALL
           SELECT 1 FROM session_reply_watermarks
            WHERE owner_key=? AND turn_id=?
           LIMIT 1""",
        (profile_key, turn_id, owner, turn_id),
    )
    return row is not None


def _apply_occurrence(
    prototype: SanaeMemProvider,
    key: CronOccurrence,
    *,
    completion: VerifiedPersonalCron | None,
    free_think: FreeThinkSettlement | None,
    replay: bool,
) -> bool:
    # Scheduler and gateway may settle concurrently in separate processes.
    with file_lock(key.data_dir / "cron-state-settlement.lock"):
        stored = _read_occurrence(key)
        if completion is not None and not _same_occurrence_owner(stored, completion):
            _report_failure(prototype, key, "cron_completion_scope_changed")
            return False
        if stored is None or (replay and not key.snapshot_path.is_file()):
            return False
        owner, session, finished = (
            stored["owner_key"],
            stored["session_id"],
            stored["finished_at"],
        )
        mood = completion is not None and not stored["mood_settled"]
        occurrence_threads = completion is not None and not stored["curiosity_settled"]
        if stored["outbound_settled"] and not (mood or occurrence_threads):
            return True
        config = bound_runtime_config(prototype, key.home, owner, key.data_dir)
        if config is None:
            _report_failure(prototype, key, "cron_scope_changed")
            return True
        stamp = datetime.fromisoformat(finished).timestamp()
        confirmed, receipt_failed = "", False
        confirmed_message_ids: frozenset[str] = frozenset()
        if not stored["outbound_settled"]:
            try:
                confirmed_rows = confirmed_scheduled_sends(
                    key.home, owner, since=stamp - 24 * 3600, occurrence=key
                )
                confirmed = "\n".join(
                    dict.fromkeys(row.text.strip() for row in confirmed_rows)
                )
                confirmed_message_ids = frozenset(
                    row.message_id for row in confirmed_rows if row.message_id
                )
            except _CRON_READ_ERRORS as exc:
                _report_failure(
                    prototype, key, f"cron_receipt_read_{type(exc).__name__}"
                )
                receipt_failed = True
        curiosity = occurrence_threads or bool(confirmed)
        if not (mood or curiosity):
            return True

        if free_think and (confirmed or receipt_failed):
            free_think = replace(free_think, silent=False)
        scope = TurnScope(
            profile_home=key.home,
            data_dir=key.data_dir,
            profile_key=key.profile_key,
            session_id=session,
            turn_id=key.turn_id,
            scene="personal_cron",
            write_owner_key=owner,
            chat=ChatScope("local", platform="cron", chat_type="cron"),
        )
        with prototype.open_runtime(
            key.home,
            config,
            session_id=session,
            platform="cron",
            agent_context="cron",
        ) as worker:
            from .internal_wake import (
                is_delivery_owned_turn,
                is_detached_delivery_turn,
            )

            delivery_persisted = bool(confirmed) and _turn_settled_by_delivery(
                worker.sqlite, scope.profile_key, owner, key.turn_id
            )
            delivery_in_flight = (
                bool(confirmed)
                and not delivery_persisted
                and (
                    is_delivery_owned_turn(key.home, key.turn_id)
                    or is_detached_delivery_turn(
                        key.home, key.turn_id, message_ids=confirmed_message_ids
                    )
                )
            )
            delivery_owned = delivery_persisted or delivery_in_flight
            mood_for_turn = mood and not delivery_owned
            persisted = (
                stored["curiosity_snapshot"]
                if "curiosity_snapshot" in stored.keys()
                else None
            )
            threads = ()
            if curiosity and persisted is not None:
                try:
                    threads = restore_curiosity_threads(
                        worker.daily_context,
                        scope,
                        tuple(
                            CuriosityThreadRef(**row) for row in json.loads(persisted)
                        ),
                    )
                except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
                    _report_failure(
                        prototype, key, f"cron_snapshot_restore_{type(exc).__name__}"
                    )
                    curiosity = False
            experiences = ""
            if mood_for_turn or occurrence_threads:
                try:
                    view = read_state(
                        key.db,
                        scope.profile_key,
                        internal=True,
                        include_head_only=True,
                    )
                    experiences = collect_life_experiences(
                        home=key.home,
                        data_dir=key.data_dir,
                        owner_key=owner,
                        session_id=session,
                        since=_cron_experience_watermark(view, stamp),
                        through=stamp,
                        cron_scope=scope,
                    )
                except (OSError, sqlite3.Error) as exc:
                    _report_failure(
                        prototype, key, f"cron_experiences_read_{type(exc).__name__}"
                    )
                    mood = False
                    mood_for_turn = False
                    # A verified send can still close its displayed threads independently.
                    curiosity = curiosity and bool(confirmed)
            if not (mood_for_turn or curiosity or delivery_owned):
                return True
            interrupts_quiet = bool(
                confirmed
                or (free_think and (free_think.findings or free_think.familiar))
            )
            failures = (
                settle_turn(
                    worker,
                    TurnStateSnapshot(
                        scope=scope,
                        captured_at=stamp,
                        curiosity_threads=threads,
                        snapshot_unavailable=persisted is None,
                    ),
                    CronRunCompletion(
                        confirmed_outbound=confirmed,
                        free_think=free_think,
                        interrupts_quiet=interrupts_quiet,
                    ),
                    experiences=experiences,
                    mood=mood_for_turn,
                    settle_threads=curiosity,
                )
                if (mood_for_turn or curiosity)
                else {}
            )
            curiosity_done = curiosity and "curiosity" not in failures
            delivery_no_threads = delivery_persisted and not curiosity
            worker.sqlite.execute(
                f"""UPDATE cron_state_settlements SET
                      mood_settled=MAX(mood_settled, ?),
                      curiosity_settled=MAX(curiosity_settled, ?),
                      outbound_settled=MAX(outbound_settled, ?)
                    WHERE {_MATCH}""",
                (
                    int(mood and not delivery_in_flight and "mood" not in failures),
                    int(
                        (curiosity_done or delivery_no_threads)
                        and completion is not None
                    ),
                    int((curiosity_done or delivery_no_threads) and bool(confirmed)),
                    *key.params,
                ),
            )
            for error in failures.values():
                _report_failure(prototype, key, error)
        return True


def capture_cron_snapshot(
    prototype: SanaeMemProvider,
    key: CronOccurrence,
    identity: VerifiedPersonalCron,
    *,
    assistant_response: str,
    conversation_history: object,
    observed_snapshot: TurnStateSnapshot | None = None,
) -> None:
    """Carry the displayed versions and actual tool evidence into Cron settlement."""
    if observed_snapshot is None:
        cached = turn_snapshots.get(key.home, identity.session_id, key.turn_id)
        if cached is None or not cached.heart_collected:
            return
        snapshot = cached.snapshot
    else:
        snapshot = observed_snapshot
    if (
        snapshot.scope.scene != "personal_cron"
        or snapshot.scope.profile_key != key.profile_key
        or snapshot.scope.data_dir != key.data_dir
        or snapshot.scope.write_owner_key != identity.owner_key
        or snapshot.scope.session_id != identity.session_id
        or snapshot.scope.turn_id != key.turn_id
        or snapshot.snapshot_unavailable
    ):
        return
    silent = assistant_response.strip() == "[SILENT]"
    findings: tuple[FreeThinkMaterial, ...] = ()
    detached = observed_snapshot is not None
    if identity.is_free_think and (silent or detached):
        try:
            findings = source_findings(snapshot.scope)
        except (OSError, sqlite3.Error) as exc:
            _report_failure(
                prototype, key, f"cron_source_evidence_read_{type(exc).__name__}"
            )
        if not findings:
            findings = web_findings(conversation_history, detached=detached)
    familiar = snapshot.free_think_familiar if identity.is_free_think and silent else ()
    try:
        path = key.snapshot_path
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(
            path,
            {
                "owner_key": identity.owner_key,
                "session_id": identity.session_id,
                "free_think_findings": [asdict(item) for item in findings],
                "free_think_familiar": [asdict(item) for item in familiar],
                "curiosity_threads": [
                    asdict(CuriosityThreadRef(thread.thread_id, thread.version))
                    for thread in snapshot.curiosity_threads
                ],
            },
        )
    except OSError as exc:
        _report_failure(prototype, key, f"cron_snapshot_write_{type(exc).__name__}")


def _completion_evidence(
    prototype: SanaeMemProvider,
    key: CronOccurrence,
    identity: VerifiedPersonalCron,
    *,
    silent: bool,
) -> tuple[list[dict[str, object]] | None, FreeThinkSettlement | None]:
    threads = None
    free_think = FreeThinkSettlement(silent, (), ()) if identity.is_free_think else None
    try:
        payload = json.loads(key.snapshot_path.read_text(encoding="utf-8"))
        if (payload["owner_key"], payload["session_id"]) != (
            identity.owner_key,
            identity.session_id,
        ):
            _report_failure(prototype, key, "cron_snapshot_scope_changed")
            return threads, free_think
        threads = [
            asdict(CuriosityThreadRef(**item)) for item in payload["curiosity_threads"]
        ]
        if identity.is_free_think:
            free_think = FreeThinkSettlement(
                silent,
                tuple(
                    FreeThinkMaterial(**item)
                    for item in payload.get("free_think_findings", ())
                ),
                tuple(
                    FreeThinkMaterial(**item)
                    for item in payload.get("free_think_familiar", ())
                )
                if silent
                else (),
            )
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _report_failure(prototype, key, f"cron_snapshot_read_{type(exc).__name__}")
        threads = None
    return threads, free_think


def discard_cron_snapshot(prototype: SanaeMemProvider, key: CronOccurrence) -> None:
    discard_passages(key.data_dir, key.turn_id)
    try:
        key.snapshot_path.unlink(missing_ok=True)
    except OSError as exc:
        _report_failure(prototype, key, f"cron_snapshot_cleanup_{type(exc).__name__}")


def settle_personal_cron(
    prototype: SanaeMemProvider,
    key: CronOccurrence,
    *,
    completion: tuple[CronCompletion, VerifiedPersonalCron] | None = None,
    session_id: str = "",
) -> None:
    """Reconcile one trusted host completion or a confirmed transport receipt."""
    free_think = None
    replay = False
    identity = None
    if completion is not None:
        event, identity = completion
        session_id = identity.session_id
        try:
            stamp = datetime.fromisoformat(event.finished_at)
            if stamp.tzinfo is None:
                raise ValueError("host cron completion timestamp requires a timezone")
        except ValueError:
            _report_failure(prototype, key, "cron_completion_timestamp_invalid")
            discard_cron_snapshot(prototype, key)
            return
        threads, free_think = _completion_evidence(
            prototype,
            key,
            identity,
            silent=event.final_response.strip() == "[SILENT]"
            and event.delivery_outcome == "suppressed",
        )
        key.data_dir.mkdir(parents=True, exist_ok=True)
        with (
            closing(
                open_database(key.db, archive_dir=key.home / "memory-archive")
            ) as conn,
            conn,
        ):
            inserted = conn.execute(
                """INSERT INTO cron_state_settlements
                   (profile_key, job_id, execution_id, owner_key, session_id, finished_at, delivery_outcome,
                    curiosity_snapshot)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(profile_key, job_id, execution_id) DO NOTHING""",
                (
                    *key.params,
                    identity.owner_key,
                    identity.session_id,
                    event.finished_at,
                    event.delivery_outcome,
                    json.dumps(threads, ensure_ascii=False)
                    if threads is not None
                    else None,
                ),
            ).rowcount
        replay = not inserted
        if replay and threads is None:
            if not _same_occurrence_owner(_read_occurrence(key), identity):
                _report_failure(prototype, key, "cron_completion_scope_changed")
            return
    elif not key.db.is_file():
        return

    delivery_only = completion is None

    def apply() -> None:
        accepted = _apply_occurrence(
            prototype, key, completion=identity, free_think=free_think, replay=replay
        )
        if accepted and not delivery_only:
            discard_cron_snapshot(prototype, key)

    handle = submit_background_job(
        prototype.background_tasks,
        (key.data_dir, key.profile_key, "cron"),
        apply,
        session_id=session_id,
    )
    if handle is None:
        error = (
            "cron_outbound_settlement_rejected"
            if delivery_only
            else "cron_settlement_rejected"
        )
    elif delivery_only:
        return
    elif not handle.wait(timeout=CRON_SETTLEMENT_WAIT_SECONDS):
        discard_cron_snapshot(prototype, key)
        error = "cron_settlement_timeout"
    else:
        error = "" if handle.succeeded else handle.error_code
    if error:
        _report_failure(prototype, key, error)
