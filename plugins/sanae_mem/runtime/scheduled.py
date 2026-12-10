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
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from sanae_mem.governance.runtime_registry import (
    reconcile_registered_schedule as reconcile_registered_schedule,
    register_schedule as register_schedule,
    resolve_active_provider,
)

from sanae_mem.cognitive.state.contracts import (
    CronRunCompletion, FreeThinkMaterial, FreeThinkMode, FreeThinkSettlement, TurnScope, TurnStateSnapshot,
)
from sanae_mem.cognitive.state.free_think_material import video_findings, web_findings
from sanae_mem.cognitive.state.curiosity_slot import CuriosityThreadRef
from sanae_mem.cognitive.state.turn_snapshot import get_turn_snapshot

from ..cognitive.daily_inputs import DAILY_SEMANTIC_TIMEOUT
from ..cognitive.life_context import collect_life_experiences
from ..domains.memes import MEME_SEARCH_SCHEMA
from ..governance.account_binding import current_profile, maintainer_anchor
from ..infra.atomic_io import atomic_json_write, atomic_write_text, file_lock
from ..infra.clock import shanghai_datetime
from ..infra.contracts import ViveMindError
from ..cognitive.nightly_journal import JOURNAL_CLOSE_HOUR
from ..cognitive.night_impression import refresh_nightly_recent
from ..cognitive.night_meme import NightMemeTarget, refresh_nightly_memes
from ..governance.free_think_state import (
    PRIVATE_EXECUTOR,
    PUBLIC_BROWSE_EXECUTOR,
    PUBLIC_BROWSE_PREFIX,
    is_private_wake_job,
    _DIARY_TOOL as _DIARY_TOOL,
    _FREE_THINK_PREFIX as _FREE_THINK_PREFIX,
    _FREE_THINK_PROMPT as _FREE_THINK_PROMPT,
    _FREE_THINK_SCHEDULE as _FREE_THINK_SCHEDULE,
    _FREE_THINK_TOOLSETS as _FREE_THINK_TOOLSETS,
    _LEGACY_FREE_THINK_PROMPT as _LEGACY_FREE_THINK_PROMPT,
    _SHANGHAI as _SHANGHAI,
    _free_think_enabled as _free_think_enabled,
    _owned_free_think_job as _owned_free_think_job,
    _private_free_think_job as _private_free_think_job,
    _private_free_think_target as _private_free_think_target,
    _schedule_owner as _schedule_owner,
    current_free_think as current_free_think,
    current_personal_cron, VerifiedPersonalCron,
    verify_cron_completion_identity,
    free_think_can_deliver as free_think_can_deliver,
)
from ..governance.source_context import daily_profile_key
from ..infra.textutil import _bool, _owner_key
from ..infra import host_bridge
from ..infra.host_bridge import CronCompletion, PluginRegistration, get_hermes_home
from ..infra.status_store import write_component_status
from ..storage.background_tasks import submit_background_job, wait_for_execution
from ..storage.database import open_database
from ..storage.inner_state_store import read_state
from ..storage.sqlite_facade import connect_readonly
from .provider_wiring import run_provider_nightly_journal

if TYPE_CHECKING:
    from .provider import SanaeMemProvider

logger = logging.getLogger(__name__)

_NIGHTLY_NAME = "ViveMind: nightly journal"
_NIGHTLY_SCRIPT = "vivemind-nightly.py"
_PAUSED_BY_PLUGIN = "Disabled in ViveMind configuration"
PRIVATE_MEME_TOOL = "sanae_meme_search"
PRIVATE_MEME_TOOLSET = "sanae_free_think_read"


def _is_legacy_browse_job(job: Mapping[str, object], owner: str) -> bool:
    schedule = job.get("schedule")
    repeat = job.get("repeat")
    if (not isinstance(schedule, Mapping) or schedule.get("kind") != "once"
            or not isinstance(repeat, Mapping) or repeat.get("times") != 1):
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


def _sync_job(*, enabled, name, belongs_to_plugin, refresh=False, deliver="local", **settings):
    if refresh and enabled:
        named = [j for j in host_bridge.list_plugin_cron_jobs(include_disabled=True) if j.get("name") == name]
        if named and not any(belongs_to_plugin(j) for j in named):
            raise RuntimeError(f"ViveMind cron job name is already occupied: {name}")
    return host_bridge.sync_plugin_cron_job(
        name=name, enabled=enabled, match_fn=belongs_to_plugin, refresh=refresh,
        paused_reason=_PAUSED_BY_PLUGIN, timezone=_SHANGHAI, deliver=deliver,
        failure_deliver="local", **settings,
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
    from ..infra.host_bridge import get_hermes_home

    home = get_hermes_home()
    managed = host_bridge.managed_wake_available()
    managed_settings = {"job_metadata": {"managed_executor": PRIVATE_EXECUTOR}} if managed else {}
    launcher = home / "scripts" / _NIGHTLY_SCRIPT
    owner = _schedule_owner(config)
    target = _private_free_think_target(config)
    nightly = (_bool(config.get("nightly_journal"), False)
               and not _bool(config.get("shadow"), False) and bool(owner))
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
        _sync_job(
            enabled=nightly, name=_NIGHTLY_NAME,
            belongs_to_plugin=lambda job: job.get("no_agent") and job.get("script") == _NIGHTLY_SCRIPT,
            prompt=None, script=_NIGHTLY_SCRIPT, no_agent=True, schedule="0 23 * * *",
        )
        for job in host_bridge.list_plugin_cron_jobs(include_disabled=True):
            script = job.get("script")
            old_planner = isinstance(script, str) and Path(script).name == "sanae_night_planner.sh"
            if (managed and owner and job.get("enabled")
                    and (old_planner or _is_legacy_browse_job(job, owner))):
                host_bridge.pause_plugin_cron_job(job["id"], reason="Replaced by sleep-day planning")
                continue
            if managed and is_private_wake_job(job, owner) and not _owned_free_think_job(job):
                metadata = job.get("job_metadata")
                authored = dict(metadata) if isinstance(metadata, Mapping) else {}
                if authored.get("managed_executor") is None:
                    authored["managed_executor"] = PRIVATE_EXECUTOR
                    host_bridge.sync_plugin_cron_job(
                        name=job["name"], enabled=bool(job.get("enabled")),
                        match_fn=lambda entry: entry.get("id") == job["id"],
                        refresh=True, job_metadata=authored,
                    )
            if (_owned_free_think_job(job) and job.get("enabled")
                    and (not free_think or not _owned_free_think_job(job, owner))):
                host_bridge.pause_plugin_cron_job(job["id"], reason=_PAUSED_BY_PLUGIN)
                continue
            metadata = job.get("job_metadata")
            is_public_browse = (
                (isinstance(metadata, Mapping) and metadata.get("managed_executor") == PUBLIC_BROWSE_EXECUTOR)
                or str(job.get("name") or "").startswith(PUBLIC_BROWSE_PREFIX)
            )
            if is_public_browse and not job.get("bound_owner") and job.get("enabled") and not nightly:
                host_bridge.pause_plugin_cron_job(job["id"], reason=_PAUSED_BY_PLUGIN)
        if owner:
            _sync_job(
                enabled=free_think, name=_FREE_THINK_PREFIX + owner,
                belongs_to_plugin=lambda job: _owned_free_think_job(job, owner),
                refresh=True, prompt=_FREE_THINK_PROMPT,
                migrate_prompts=(_LEGACY_FREE_THINK_PROMPT,),
                no_agent=False, script=None,
                deliver=target or "local", bound_owner=owner, activity_class="action",
                enabled_toolsets=_FREE_THINK_TOOLSETS, schedule=_FREE_THINK_SCHEDULE, **managed_settings,
            )


def run_installed_nightly_journal(provider: SanaeMemProvider, *, now: datetime | None = None) -> dict:
    home = get_hermes_home().resolve()
    config = provider.runtime_config(home)
    if _bool(config.get("shadow"), False):
        return {"ok": False, "reason": "shadow"}
    if not _bool(config.get("nightly_journal"), False):
        return {"ok": False, "reason": "disabled"}
    owner = _schedule_owner(config)
    if not owner:
        return {"ok": False, "reason": "untrusted_owner"}
    close = shanghai_datetime(now)
    if close.hour < JOURNAL_CLOSE_HOUR:
        return {"ok": False, "reason": "before_close"}

    session_id = "vivemind:nightly"
    with host_bridge.turn_envelope_scope(
            inherit_context=False, platform="cron", session_id=session_id, is_cron=True):
        try:
            provider.initialize(session_id, agent_context="cron", platform="cron",
                                hermes_home=home, hook_worker=True)
            commitment_error = _run_nightly_commitments(provider, owner, close)
            staging_error = _run_nightly_staging(provider, owner, current_profile(home), close)
            try:
                journal = run_provider_nightly_journal(provider, now=close)
            except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
                code = type(exc).__name__
                provider.status_store.write_maintenance(
                    "nightly_journal", ok=False, stage="run", error=code, now=close)
                journal = {"ok": False, "reason": code}
            finally:
                maintenance_error = _run_nightly_compaction(provider, close)

            failures = [err for err in (commitment_error, staging_error, maintenance_error) if err]
            if recent_error := _run_nightly_recent(provider, close):
                failures.append(recent_error)
            meme_target = NightMemeTarget(owner, current_profile(home), config, close)
            if meme_error := _run_nightly_memes(provider, meme_target):
                failures.append(meme_error)
            if not journal["ok"]:
                error = journal["reason"].split(":", 1)[0]
                logger.warning("sanae_mem: installed nightly journal failed (%s)", error)
                failures.insert(0, "journal:" + error)
            if failures:
                return {**journal, "ok": False, "reason": ", ".join(failures)}
            return journal
        finally:
            provider.shutdown()


def _run_nightly_staging(
    provider: SanaeMemProvider, owner: str, profile: str, close: datetime,
) -> str:
    from .staging_settlement import run_staging_review

    try:
        return "" if run_staging_review(provider, owner=owner, profile=profile, now=close) else "memory_staging:review_failed"
    except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
        code = type(exc).__name__
        logger.warning("sanae_mem: nightly staging review failed (%s)", code)
        provider.status_store.write_maintenance(
            "staging_router", ok=False, stage="nightly", error=code, now=close,
        )
        return "memory_staging:" + code


def _run_nightly_commitments(provider: SanaeMemProvider, owner: str, close: datetime) -> str:
    try:
        provider.commitments.archive_stale_commitments(owner_key=owner, now=close)
    except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
        code = type(exc).__name__
        logger.warning("sanae_mem: nightly commitment archive failed (%s)", code)
        write_component_status(
            provider.scope.data_dir, "commitments", ok=False, stage="archive",
            error=code, now=close, track_recovery=True, transport=True,
        )
        return "commitments:" + code
    write_component_status(
        provider.scope.data_dir, "commitments", ok=True, stage="complete",
        now=close, track_recovery=True, transport=True,
    )
    return ""


def _run_nightly_memes(provider: SanaeMemProvider, target: NightMemeTarget) -> str:
    try:
        target = replace(target, staged_hint_refs=provider.memory_staging_store.reviewed_meme_hint_refs(target.owner_key))
        ok = refresh_nightly_memes(provider.sqlite, provider.memes, target, provider.runtime_llm())
        error = "" if ok else "flash_unavailable_or_invalid"
    except (sqlite3.Error, OSError, ViveMindError) as exc:
        error = type(exc).__name__
    if error:
        logger.warning("sanae_mem: nightly meme review failed (%s)", error)
    provider.status_store.write_maintenance(
        "nightly_meme_review", ok=not error, stage="review" if error else "complete",
        error=error, now=target.close,
    )
    return "meme_review:" + error if error else ""


def _run_nightly_recent(provider: SanaeMemProvider, close: datetime) -> str:
    try:
        ok = refresh_nightly_recent(
            provider.scope.data_dir, provider.scope.daily_profile_key, close, provider.runtime_llm(),
        )
        error = "" if ok else "flash_unavailable_or_invalid"
    except (sqlite3.Error, OSError, ViveMindError) as exc:
        error = type(exc).__name__
    provider.status_store.write_maintenance(
        "night_impression_recent", ok=not error, stage="complete" if not error else "refresh",
        error=error, now=close,
    )
    if error:
        logger.warning("sanae_mem: nightly impression refresh failed (%s)", error)
    return "impression_recent:" + error if error else ""


def _run_nightly_compaction(provider: SanaeMemProvider, now: datetime) -> str:
    try:
        provider.storage.ensure_vectors()
        result = provider.lifecycle.run_compaction(now, promote_reviewed=True)
    except (sqlite3.Error, OSError, UnicodeError, ViveMindError) as exc:
        code = type(exc).__name__
        logger.warning("sanae_mem: nightly compaction failed (%s)", code)
        provider.status_store.write_maintenance(
            "nightly_compaction", ok=False, stage="compact", error=code, now=now)
        return "compact:" + code
    errors: list[tuple[str, str]] = []
    if result.impression_decay_error:
        errors.append(("impression_decay", result.impression_decay_error.split(":", 1)[0]))
    if result.distill_error:
        errors.append(("distill", result.distill_error.split(":", 1)[0]))
    if result.nightly_promotion_error:
        errors.append(("nightly_promotion", result.nightly_promotion_error.split(":", 1)[0]))
    if errors:
        stage, code = errors[0]
        provider.status_store.write_maintenance(
            "nightly_compaction", ok=False, stage=stage, error=code, now=now)
        return ", ".join(f"{s}:{c}" for s, c in errors)
    provider.status_store.write_maintenance("nightly_compaction", ok=True, stage="complete", now=now)
    return ""


def register_free_think_hooks(
    ctx: PluginRegistration[SanaeMemProvider], prototype: SanaeMemProvider, *, native_turn_context: bool,
) -> Callable[[], None]:
    registered_home = get_hermes_home().resolve()

    def append_context(*, session_id="", **turn):
        home = get_hermes_home().resolve()
        if home != registered_home:
            return None
        config = prototype.runtime_config(home)
        if current_personal_cron(config, session_id) is None:
            return None
        # Native Tier 2 runs after pre_llm_call, and needs an initialized cron provider.
        if native_turn_context:
            active = resolve_active_provider(home, session_id)
            if active is not None and active.scope.is_cron():
                return None
        worker = prototype.open_runtime_worker(
            home, config, session_id=session_id, platform="cron", agent_context="cron",
            read_only=True,
        )
        try:
            block = worker.current_turn_context(session_id=session_id, synthetic=False, **turn)
            return {"context": block, "ephemeral": True} if block else None
        finally:
            worker.shutdown()

    def append_diary(args, *, session_id="", **_):
        if get_hermes_home().resolve() != registered_home:
            return json.dumps({"ok": False, "error": "Profile changed."})
        current = current_free_think(prototype.runtime_config(registered_home), session_id)
        text = args.get("text") if isinstance(args, dict) else None
        if current is None or not isinstance(text, str) or not text.strip():
            return json.dumps({"ok": False, "error": "A verified free-think run and nonempty text are required."})
        owner, env = current
        diary = registered_home / "diary"
        if diary.resolve() != diary:
            return json.dumps({"ok": False, "error": "Diary folder is outside the profile."})
        diary.mkdir(mode=0o700, exist_ok=True)
        text = text.strip()
        entry = hashlib.sha256(f"{owner}:{env.execution_id}:{text}".encode()).hexdigest()
        path = diary / f"free-think-{entry}.md"
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return json.dumps({"ok": True, "already_written": True})
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(f"# {datetime.now().astimezone().isoformat(timespec='minutes')}\n\n{text}\n")
        except (OSError, UnicodeError):
            path.unlink(missing_ok=True)
            raise
        return json.dumps({"ok": True})

    def observe_cron_response(
        *, session_id: str = "", assistant_response: object = None,
        conversation_history: object = None, **_: object,
    ) -> None:
        if (not isinstance(assistant_response, str) or not assistant_response.strip()
                or get_hermes_home().resolve() != registered_home):
            return
        config = prototype.runtime_config(registered_home)
        identity = current_personal_cron(config, session_id)
        if identity is None:
            return
        data_dir = cron_data_dir(registered_home, config)
        key = CronSettlementKey(registered_home, data_dir, identity.job_id, identity.execution_id)
        capture_cron_snapshot(
            prototype, key, identity, assistant_response=assistant_response,
            conversation_history=conversation_history,
        )

    def on_cron_completion(event: CronCompletion) -> None:
        home = host_bridge.cron_profile_home(event)
        if (home != registered_home or home != get_hermes_home().resolve()
                or not event.job_id or not event.execution_id):
            return
        config = prototype.runtime_config(home)
        key = CronSettlementKey(home, cron_data_dir(home, config), event.job_id, event.execution_id)
        if event.status == "completed":
            kind, identity = verify_cron_completion_identity(event, config)
            if kind == "personal_cron" and identity is not None:
                settle_completed_cron(prototype, key, event, identity)
                return
        discard_cron_snapshot(prototype, key)

    def search_meme(args: dict[str, object], **_: object) -> str:
        if get_hermes_home().resolve() != registered_home:
            raise PermissionError("Profile changed before private meme lookup")
        config = prototype.runtime_config(registered_home)
        envelope = host_bridge.verified_cron_envelope()
        if envelope is None or current_free_think(config, envelope.session_id) is None:
            raise PermissionError("Meme lookup requires a verified free-think occurrence")
        worker = prototype.open_runtime_worker(
            registered_home, config, session_id=envelope.session_id, platform="cron",
            agent_context="cron", read_only=True,
        )
        try:
            result = worker.tool_router.dispatch(
                PRIVATE_MEME_TOOL, args, session_id=envelope.session_id,
                turn_id=f"cron:{envelope.job_id}:{envelope.execution_id}", synthetic=False,
            )
            return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
        finally:
            worker.shutdown()

    def free_think_tools_available() -> bool:
        if get_hermes_home().resolve() != registered_home:
            return False
        envelope = host_bridge.verified_cron_envelope()
        return envelope is not None and current_free_think(
            prototype.runtime_config(registered_home), envelope.session_id,
        ) is not None

    host_bridge.register_plugin_tool(
        ctx, name=PRIVATE_MEME_TOOL, toolset=PRIVATE_MEME_TOOLSET,
        schema=dict(MEME_SEARCH_SCHEMA), handler=search_meme,
        check_fn=free_think_tools_available, uncached_check=True,
    )
    ctx.register_hook("pre_llm_call", append_context)
    ctx.register_hook("post_llm_call", observe_cron_response)
    host_bridge.register_plugin_tool(
        ctx,
        name=_DIARY_TOOL, toolset=_DIARY_TOOL, handler=append_diary,
        schema={
            "name": _DIARY_TOOL,
            "description": "自由放空时留一段给自己的日记。",
            "parameters": {
                "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
            },
        },
        check_fn=free_think_tools_available,
        uncached_check=True,
    )
    if host_bridge.register_cron_completion_handler(on_cron_completion):
        return lambda: host_bridge.unregister_cron_completion_handler(on_cron_completion)
    return lambda: None


CRON_SETTLEMENT_WAIT_SECONDS = DAILY_SEMANTIC_TIMEOUT + 5.0
_MATCH = "profile_key=? AND job_id=? AND execution_id=?"


@dataclass(frozen=True)
class CronSettlementKey:
    home: Path
    data_dir: Path
    job_id: str
    execution_id: str

    @property
    def turn_id(self) -> str:
        return f"cron:{self.job_id}:{self.execution_id}"

    @property
    def db(self) -> Path:
        return self.data_dir / "sanae.db"

    @property
    def params(self) -> tuple[str, str, str]:
        return (daily_profile_key(self.home), self.job_id, self.execution_id)

    @property
    def snapshot_path(self) -> Path:
        digest = hashlib.sha256(json.dumps(self.params).encode("utf-8")).hexdigest()
        return self.data_dir / "cron-read-snapshots" / (digest + ".json")


@dataclass(frozen=True)
class _StoredSettlement:
    owner_key: str
    session_id: str
    finished_at: str
    delivery_outcome: str
    mood_settled: bool
    curiosity_settled: bool
    outbound_settled: bool
    curiosity_snapshot: tuple[CuriosityThreadRef, ...] | None


def cron_data_dir(home: Path, config: Mapping[str, object]) -> Path:
    configured = config.get("data_dir")
    return (Path(str(configured)) if configured else home / "sanae-mem").expanduser().resolve()


def _read_settlement(key: CronSettlementKey) -> _StoredSettlement | None:
    if not key.db.is_file():
        return None
    with closing(connect_readonly(key.db)) as conn:
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cron_state_settlements'"
        ).fetchone() is None:
            return None
        row = conn.execute(
            f"SELECT * FROM cron_state_settlements WHERE {_MATCH}",
            key.params,
        ).fetchone()
        if row is None:
            return None
        # A previous build may have left the row in a database not yet upgraded.
        raw_snapshot = row["curiosity_snapshot"] if "curiosity_snapshot" in row.keys() else None
        curiosity_snapshot = (
            tuple(CuriosityThreadRef(**item) for item in json.loads(raw_snapshot))
            if raw_snapshot is not None else None
        )
        return _StoredSettlement(
            str(row["owner_key"]), str(row["session_id"]), str(row["finished_at"]),
            str(row["delivery_outcome"]), bool(row["mood_settled"]),
            bool(row["curiosity_settled"]), bool(row["outbound_settled"]), curiosity_snapshot,
        )


def _report_failure(prototype: SanaeMemProvider, key: CronSettlementKey, error: str) -> None:
    logger.warning("sanae_mem: cron settlement %s (%s)", error, key.execution_id)
    if host_bridge.is_test_isolated_turn():
        return
    with host_bridge.turn_envelope_scope(inherit_context=False, platform="cron", is_cron=True):
        prototype.status_store.write_maintenance(
            "cron_settlement", ok=False, stage="settle", error=error, data_dir=key.data_dir,
            details={"job_id": key.job_id, "execution_id": key.execution_id},
        )


def _confirmed_outbound(owner: str, key: CronSettlementKey, since: float) -> str:
    rows = host_bridge.query_verified_cron_send_records(
        bound_owner=owner, activity_class="action", since_ts=since - 24 * 3600,
        raise_on_error=True,
    )
    return "\n".join(dict.fromkeys(
        row.text.strip() for row in rows
        if row.execution_id == key.execution_id and row.job_id == key.job_id and row.text.strip()
    ))


def _settle(
    prototype: SanaeMemProvider, key: CronSettlementKey, *, delivery_only: bool,
    free_think: FreeThinkSettlement | None = None,
) -> None:
    # The completion may run in an external worker while the gateway drains delivery.
    # The file lock is released on process exit and no SQLite transaction spans Flash.
    with file_lock(key.data_dir / "cron-state-settlement.lock"):
        stored = _read_settlement(key)
        if stored is None:
            return
        cfg = prototype.runtime_config(key.home)
        if (_bool(cfg.get("shadow"), False) or maintainer_anchor(cfg) != stored.owner_key
                or cron_data_dir(key.home, cfg) != key.data_dir):
            _report_failure(prototype, key, "cron_scope_changed")
            return
        stamp = datetime.fromisoformat(stored.finished_at).timestamp()
        confirmed = ""
        receipt_read_failed = False
        if not stored.outbound_settled:
            try:
                confirmed = _confirmed_outbound(stored.owner_key, key, stamp)
            except (OSError, sqlite3.Error, ViveMindError) as exc:
                receipt_read_failed = True
                _report_failure(prototype, key, f"cron_receipt_read_{type(exc).__name__}")
        enabled = set()
        if not delivery_only and not stored.mood_settled:
            enabled.add("mood")
        if (not delivery_only and not stored.curiosity_settled) or confirmed:
            enabled.add("curiosity")
        if not enabled:
            return

        completion = CronRunCompletion(
            profile_home=key.home, job_id=key.job_id, job_name="", execution_id=key.execution_id,
            session_id=stored.session_id, status="completed",
            delivery_outcome="delivered" if confirmed else stored.delivery_outcome,
            final_response=confirmed,
            finished_at=stored.finished_at,
            free_think=(
                replace(free_think, silent=False)
                if free_think is not None and (confirmed or receipt_read_failed)
                else free_think
            ),
        )
        scope = TurnScope(
            profile_home=key.home, data_dir=key.data_dir, profile_key=key.params[0],
            session_id=stored.session_id, turn_id=key.turn_id,
            scene="personal_cron", write_owner_key=stored.owner_key, platform="cron", chat_type="cron",
        )
        worker = prototype.open_runtime_worker(
            key.home, cfg, session_id=stored.session_id, platform="cron", agent_context="cron",
        )
        try:
            hub = worker.inner_wiring.state_hub
            threads = ()
            if "curiosity" in enabled and stored.curiosity_snapshot:
                try:
                    threads = hub.curiosity.collect_observed_threads(scope, stored.curiosity_snapshot)
                except (OSError, sqlite3.Error) as exc:
                    _report_failure(prototype, key, f"cron_snapshot_restore_{type(exc).__name__}")
                    enabled.remove("curiosity")
            snapshot = TurnStateSnapshot(
                scope=scope, captured_at=stamp, curiosity_threads=threads,
                snapshot_unavailable=stored.curiosity_snapshot is None,
            )
            experiences = ""
            if not delivery_only and (not stored.curiosity_settled or "mood" in enabled):
                try:
                    view = read_state(key.db, scope.profile_key, internal=True)
                    state = view.private if view is not None else None
                    experiences = collect_life_experiences(
                        home=key.home, data_dir=key.data_dir, owner_key=stored.owner_key,
                        session_id=stored.session_id, since=state.processed_at if state else None,
                        through=stamp, cron_scope=scope,
                    )
                except (OSError, sqlite3.Error) as exc:
                    _report_failure(prototype, key, f"cron_experiences_read_{type(exc).__name__}")
                    return
            result = hub.settle_turn(
                scope, snapshot, completion, experiences=experiences, enabled_slots=frozenset(enabled),
            )
            mood = result.outcome("mood")
            curiosity = result.outcome("curiosity")
            mood_done = mood is not None and mood.status not in {"failed", "rejected"}
            curiosity_done = curiosity is not None and curiosity.status not in {"failed", "rejected"}
            worker.sqlite.execute(
                f"""UPDATE cron_state_settlements SET
                      mood_settled=MAX(mood_settled, ?),
                      curiosity_settled=MAX(curiosity_settled, ?),
                      outbound_settled=MAX(outbound_settled, ?)
                    WHERE {_MATCH}""",
                (int(mood_done), int(curiosity_done and not delivery_only),
                 int(curiosity_done and bool(confirmed)), *key.params),
            )
            for outcome in result.outcomes.values():
                if outcome.status in {"failed", "rejected"}:
                    _report_failure(prototype, key, outcome.error_code or outcome.status)
        finally:
            worker.shutdown()


def capture_cron_snapshot(
    prototype: SanaeMemProvider, key: CronSettlementKey, identity: VerifiedPersonalCron,
    *, assistant_response: str, conversation_history: object,
    observed_snapshot: TurnStateSnapshot | None = None,
) -> None:
    """Carry the displayed versions and actual tool evidence into Cron settlement."""
    if observed_snapshot is None:
        cached = get_turn_snapshot(key.home, identity.session_id, key.turn_id)
        if cached is None or not cached.heart_collected:
            return
        snapshot = cached.snapshot
    else:
        snapshot = observed_snapshot
    if (snapshot.scope.scene != "personal_cron"
            or snapshot.scope.profile_key != key.params[0]
            or snapshot.scope.data_dir != key.data_dir
            or snapshot.scope.write_owner_key != identity.owner_key
            or snapshot.snapshot_unavailable):
        return
    mode = snapshot.free_think_mode if identity.is_free_think else None
    silent = assistant_response.strip() == "[SILENT]"
    findings: tuple[FreeThinkMaterial, ...] = ()
    detached = observed_snapshot is not None
    if (silent or detached) and mode in {"explore", "wander"}:
        findings = web_findings(conversation_history, detached=detached)
        try:
            video = video_findings(key.db, snapshot.scope, conversation_history, detached=detached)
            findings = (*findings, *video)[:3]
        except (OSError, sqlite3.Error) as exc:
            _report_failure(prototype, key, f"cron_video_evidence_read_{type(exc).__name__}")
    familiar = snapshot.free_think_familiar if silent and mode == "wander" else ()
    try:
        key.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(key.snapshot_path, {
            "owner_key": identity.owner_key,
            "session_id": identity.session_id,
            "free_think_mode": mode,
            "free_think_findings": [asdict(item) for item in findings],
            "free_think_familiar": [asdict(item) for item in familiar],
            "curiosity_threads": [
                {"thread_id": thread.thread_id, "version": thread.version}
                for thread in snapshot.curiosity_threads
            ],
        })
    except OSError as exc:
        _report_failure(prototype, key, f"cron_snapshot_write_{type(exc).__name__}")


@dataclass(frozen=True)
class _FrozenCronSnapshot:
    threads: tuple[CuriosityThreadRef, ...]
    mode: FreeThinkMode | None
    findings: tuple[FreeThinkMaterial, ...]
    familiar: tuple[FreeThinkMaterial, ...]


def _read_cron_snapshot(
    prototype: SanaeMemProvider, key: CronSettlementKey, identity: VerifiedPersonalCron,
) -> _FrozenCronSnapshot | None:
    try:
        payload = json.loads(key.snapshot_path.read_text(encoding="utf-8"))
        if (payload["owner_key"] != identity.owner_key
                or payload["session_id"] != identity.session_id):
            _report_failure(prototype, key, "cron_snapshot_scope_changed")
            return None
        threads = tuple(CuriosityThreadRef(**item) for item in payload["curiosity_threads"])
        mode = payload.get("free_think_mode")
        if mode not in {None, "quiet", "explore", "wander"}:
            raise ValueError("Invalid free-think mode")
        findings = tuple(FreeThinkMaterial(**item) for item in payload.get("free_think_findings", ()))
        familiar = tuple(FreeThinkMaterial(**item) for item in payload.get("free_think_familiar", ()))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _report_failure(prototype, key, f"cron_snapshot_read_{type(exc).__name__}")
        return None
    return _FrozenCronSnapshot(threads, mode, findings, familiar)


def discard_cron_snapshot(prototype: SanaeMemProvider, key: CronSettlementKey) -> None:
    try:
        key.snapshot_path.unlink(missing_ok=True)
    except OSError as exc:
        _report_failure(prototype, key, f"cron_snapshot_cleanup_{type(exc).__name__}")


def settle_completed_cron(
    prototype: SanaeMemProvider, key: CronSettlementKey,
    event: host_bridge.CronCompletion, identity: VerifiedPersonalCron,
) -> None:
    try:
        stamp = datetime.fromisoformat(event.finished_at)
        if stamp.tzinfo is None:
            raise ValueError("host cron completion timestamp requires a timezone")
    except ValueError:
        _report_failure(prototype, key, "cron_completion_timestamp_invalid")
        discard_cron_snapshot(prototype, key)
        return
    frozen = _read_cron_snapshot(prototype, key, identity)
    free_think = None
    if identity.is_free_think:
        silent = event.final_response.strip() == "[SILENT]" and event.delivery_outcome == "suppressed"
        free_think = FreeThinkSettlement(
            frozen.mode if frozen is not None and frozen.mode is not None else "quiet", silent,
            frozen.findings if frozen is not None else (),
            frozen.familiar if silent and frozen is not None else (),
        )
    key.data_dir.mkdir(parents=True, exist_ok=True)
    # One completion attempt per execution. Keep the displayed versions for any later
    # transport acknowledgment even when the host finalizes its journal before this job finishes.
    with closing(open_database(key.db, archive_dir=key.home / "memory-archive")) as conn, conn:
        inserted = conn.execute(
            """INSERT INTO cron_state_settlements
                 (profile_key, job_id, execution_id, owner_key, session_id, finished_at, delivery_outcome,
                  curiosity_snapshot)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(profile_key, job_id, execution_id) DO NOTHING""",
            (*key.params, identity.owner_key, identity.session_id, event.finished_at, event.delivery_outcome,
             json.dumps([asdict(thread) for thread in frozen.threads], ensure_ascii=False) if frozen is not None else None),
        ).rowcount
    discard_cron_snapshot(prototype, key)
    if not inserted:
        return

    def settle() -> None:
        _settle(prototype, key, delivery_only=False, free_think=free_think)

    handle = submit_background_job(
        prototype.background_tasks, (key.data_dir, key.params[0], "cron"), settle,
        execution_id=key.execution_id, session_id=identity.session_id,
    )
    if handle is None:
        _report_failure(prototype, key, "cron_settlement_rejected")
    elif not wait_for_execution(key.execution_id, timeout=CRON_SETTLEMENT_WAIT_SECONDS):
        _report_failure(prototype, key, "cron_settlement_timeout")
    elif not handle.succeeded:
        _report_failure(prototype, key, handle.error_code)


def settle_cron_outbound(prototype: SanaeMemProvider, key: CronSettlementKey) -> None:
    stored = _read_settlement(key)
    if stored is None or stored.outbound_settled:
        return

    def settle() -> None:
        _settle(prototype, key, delivery_only=True)

    handle = submit_background_job(
        prototype.background_tasks, (key.data_dir, key.params[0], "cron"), settle,
        execution_id=key.execution_id, session_id=stored.session_id,
    )
    if handle is None:
        _report_failure(prototype, key, "cron_outbound_settlement_rejected")
