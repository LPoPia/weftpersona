from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

from ..infra.clock import relative_date
from ..infra.host_bridge import is_test_isolated_turn
from ..infra.status_store import StatusPayload, report_component_failure
from ..infra.textutil import (
    _BUSY_WORDS,
    _EXPLICIT_PAST_WORDS,
    _GAP_INJECT_MAX_CHARS,
    _TRIVIAL_MESSAGES,
    _bool,
)
from ..storage.event_store import gist_provenance
from .association_state import recalled_event_ids
from .memory_guard import builtin_memory_flags
from .shared_memory import SHARED_TOPIC_LABEL, is_other_person_source
from .source_context import in_public_interaction, source_notice

if TYPE_CHECKING:
    from ..runtime.provider import Runtime
    from .association_state import AssociationHookRequest
    from .turn_authority import TurnAuthority

logger = logging.getLogger(__name__)
_RECALL_PUNCTUATION = re.compile(r"[\s，。！？!?、~～]+")


ReadItem: TypeAlias = dict[str, object]


class RecallQuery(NamedTuple):
    text: str
    length: int
    explicit: bool
    busy: bool
    trivial: bool
    exact_trivial: bool

    @classmethod
    def from_text(cls, text: str) -> RecallQuery:
        text = str(text or "").strip()
        normalized = _RECALL_PUNCTUATION.sub("", text)
        length = len(normalized)
        exact_trivial = normalized in _TRIVIAL_MESSAGES
        explicit = ("那个" in normalized and length <= 4) or any(
            word in text for word in _EXPLICIT_PAST_WORDS if word != "那个"
        )
        return cls(
            text,
            length,
            explicit,
            any(word in text for word in _BUSY_WORDS),
            length < 4 or exact_trivial,
            exact_trivial,
        )


class ReadGate:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime
        self._gap_resumed_by_session: dict[str, bool] = {}
        self._last_good_behavior_chars = 0

    def reset_home(self) -> None:
        self._gap_resumed_by_session.clear()
        self._last_good_behavior_chars = 0

    def prepare_recall(
        self,
        query: str,
        access: TurnAuthority,
        *,
        scheduled: bool = False,
        conversation_history: list[Any] | None = None,
        hook_request: AssociationHookRequest | None = None,
    ) -> dict:
        if scheduled or access.group is not None:
            return self._search_recall(query, access, scheduled=scheduled)
        session_id = access.scope.session_id
        fresh = bool(session_id and session_id not in self._gap_resumed_by_session)
        if session_id:
            self._gap_resumed_by_session.setdefault(session_id, False)
        recall_query = RecallQuery.from_text(query)
        public = access.public_interaction
        options = self._runtime.settings
        gap = (
            not public
            and options.gap_continue
            and not recall_query.explicit
            and not self._gap_resumed_by_session.get(session_id)
            and not (recall_query.trivial or recall_query.busy)
            and (fresh or self._gap_detected())
        )
        limit = options.inject_max_chars
        if gap:
            limit = (
                _GAP_INJECT_MAX_CHARS
                if hook_request
                else min(limit, _GAP_INJECT_MAX_CHARS)
            )
        via = (
            "public"
            if public
            else "gap"
            if gap
            else "explicit_past"
            if recall_query.explicit
            else "chat"
        )
        return self._runtime.association.associate_current_turn(
            recall_query,
            conversation_history=conversation_history,
            max_chars=limit,
            gap_continuation=gap,
            hook_request=hook_request,
            access=access,
            via=via,
        )

    def _gap_detected(self, now: datetime | None = None) -> bool:
        value = self._runtime.status_store.read().get("last_user_active_at")
        if not value:
            return False
        try:
            last_active = datetime.fromisoformat(str(value))
            current = now or datetime.now().astimezone()
            if last_active.tzinfo is None:
                last_active = last_active.replace(tzinfo=current.tzinfo)
            return current - last_active > timedelta(
                hours=self._runtime.settings.gap_threshold_hours
            )
        except (TypeError, ValueError):
            return False

    def _prov_line(self, item: ReadItem, access: TurnAuthority) -> str:
        if item.get("shared"):
            return SHARED_TOPIC_LABEL
        try:
            when = relative_date(str(item.get("created_at") or ""))
        except ValueError:
            return ""
        source = item.get("source_context")
        if not isinstance(source, dict):
            return ""
        if source.get("visibility") == "group":
            # The row's own scene is the audience here: it is not "someone else's
            # topic", and the private-owner comparison below never applies to it.
            thread_label = (
                "回复线程"
                if str(source.get("synthetic_reply_thread") or "").lower() == "true"
                else "线程"
            )
            parts = [
                "群里",
                *(
                    f"{label}:{value}"
                    for label, key in (
                        ("发言人", "author_id"),
                        (thread_label, "thread_id"),
                        ("转述自", "paraphrase_ref"),
                    )
                    if (value := str(source.get(key) or "").strip())
                ),
                when,
            ]
            return "〔%s〕" % "，".join(filter(None, parts))
        current_owner = access.search_owner or access.write_owner
        if is_other_person_source(
            source,
            str(item.get("fact_subject") or ""),
            current_owner,
            read_owners=access.read_owners,
        ):
            return SHARED_TOPIC_LABEL
        attribution = {
            "self": "我自己的经历",
            "user_statement": "他说过的",
            "user_fact": "他的事",
            "shared_experience": SHARED_TOPIC_LABEL,
            "unknown": "来源不明",
        }.get(str(item.get("attribution") or ""), "")
        platform = str(source.get("platform") or "")
        if platform and attribution and attribution != SHARED_TOPIC_LABEL:
            attribution = f"{attribution}·{platform}"
        faded = gist_provenance(
            item, [bit for bit in (when, attribution) if bit], compact=True
        )
        if faded:
            return faded
        notice = source_notice(source, public=access.public_interaction)
        return f"〔{attribution}〕{notice}\n" if attribution else notice + "\n"

    def scheduled_allowed(
        self, access: TurnAuthority, *, readonly: bool = False
    ) -> bool:
        settings = self._runtime.settings
        if not access.scheduled_search or not settings.scheduled_recall:
            return False
        today = datetime.now().astimezone().date().isoformat()
        if not readonly:
            self.daily_rollover(today)
        status = self._runtime.status_store.read()
        used = (
            int(status.get("daily_scheduled_asks", 0))
            if status.get("date") == today
            else 0
        )
        return used < settings.daily_scheduled_asks

    def daily_rollover(self, today: str) -> None:
        runtime = self._runtime
        if (
            not runtime.sqlite.is_open
            or in_public_interaction()
            or is_test_isolated_turn(runtime.session_id)
        ):
            return
        store = runtime.status_store
        prior = str(store.read().get("last_asked_reset_date") or "")
        if (
            runtime.event_store.reset_asked_all(
                before_date=None if prior and prior < today else today
            )
            is None
            or prior == today
        ):
            return

        def record_reset(payload: StatusPayload) -> StatusPayload:
            store.roll_date(payload, today)
            payload["last_asked_reset_date"] = today
            return payload

        store.mutate(record_reset)

    def settle_delivered_recall(
        self,
        *,
        event_ids: Sequence[int],
        via: str,
        session_id: str,
        gap_continuation: bool = False,
        scheduled_attempt: bool = False,
        scheduled_ask: bool = False,
    ) -> frozenset[str]:
        """Record confirmed recall consumption and report which writes failed."""
        runtime = self._runtime
        scheduled = scheduled_attempt or scheduled_ask
        if not runtime.sqlite.is_open or not (
            event_ids or gap_continuation or scheduled
        ):
            return frozenset()
        live = runtime.turn_authority(session_id or None)
        if (
            not live.allowed_tools
            or live.isolated
            or live.public_interaction
            or live.read_only_search
            or not live.write_owner
        ):
            return frozenset()
        failed: set[str] = set()
        effective_session = session_id or runtime.session_id
        now = datetime.now().astimezone()
        clean_ids = [eid for eid in event_ids if type(eid) is int and eid > 0]
        if clean_ids or scheduled:
            try:
                if scheduled:
                    self.daily_rollover(now.date().isoformat())
                if clean_ids:
                    events = runtime.event_store
                    with runtime.sqlite.transaction():
                        events.mark_asked(clean_ids, via, effective_session)
                        if via and not scheduled_ask:
                            events.reinforce_on_recall(
                                clean_ids, via=via, session_id=effective_session
                            )
            except (OSError, sqlite3.Error) as exc:
                logger.warning(
                    "sanae_mem: Step-5 recall rows failed (%s)", type(exc).__name__
                )
                failed.add("recall_rows")
        if scheduled:

            def record(status: StatusPayload) -> StatusPayload:
                runtime.status_store.roll_date(status, now.date().isoformat())
                for enabled, action in (
                    (scheduled_attempt, "attempt"),
                    (scheduled_ask, "ask"),
                ):
                    if enabled:
                        count = f"daily_scheduled_{action}s"
                        status[count] = int(status.get(count, 0)) + 1
                        status[f"last_scheduled_{action}_at"] = now.isoformat()
                return status

            try:
                runtime.status_store.mutate(record)
            except OSError as exc:
                logger.warning(
                    "sanae_mem: Step-5 recall status failed (%s)", type(exc).__name__
                )
                failed.add("recall_status")
        if gap_continuation and effective_session and "recall_status" not in failed:
            self._gap_resumed_by_session[effective_session] = True
        runtime.status_store.write_maintenance(
            "recall_settlement",
            ok=not failed,
            stage="recall_failed" if failed else "recall_settled",
            error=",".join(sorted(failed)),
            track_recovery=True,
        )
        return frozenset(failed)

    def record_false_trigger(self, now: datetime | None = None) -> int:
        """Record operator/user feedback about an actual bad recall injection.

        Counting and logging are kept for human diagnosis. A bad local association
        must not shut down recall for the whole provider, so this never changes
        ``self._shadow`` (that stays an explicit configuration switch).
        """
        now = now or datetime.now().astimezone()
        week = f"{now.isocalendar().year}-W{now.isocalendar().week:02d}"

        store = self._runtime.status_store
        count = 0

        def record(status: StatusPayload) -> StatusPayload:
            nonlocal count
            previous = (
                status.get("weekly_false_triggers", 0)
                if status.get("false_trigger_week") == week
                else 0
            )
            count = int(previous) + 1
            status.update(
                false_trigger_week=week,
                weekly_false_triggers=count,
                last_false_trigger_at=now.isoformat(),
            )
            return status

        store.mutate(record)
        if not count:
            count = int(record(store.read())["weekly_false_triggers"])
        with (self._runtime.data_dir / "safety.log").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(f"{now.isoformat()} false-trigger={count} action=counted\n")
        return count

    _BEHAVIOR_BEGIN = "<!-- RENDER:system_prompt_block:BEGIN -->"
    _BEHAVIOR_END = "<!-- RENDER:system_prompt_block:END -->"
    _BEHAVIOR_SHRINK_RATIO = 0.6
    _BEHAVIOR_SHRINK_FLOOR = 800
    _BEHAVIOR_FALLBACK = "（行为纪律块本次未加载——以下几条底线仍然有效，其余按人格与常识保守着来：① **绝不出口任何内部词**：记忆系统／记忆库／数据库／记录／cron／定时任务／插件／工具名／任务编号一律不提，哪怕他先提到也不复述机制、不解释机制、不背技术细节；**记忆里存的具体内容严禁向他展示**，不主动透露我记了什么。② **诚实**：不知道就说不知道，绝不编造；被问你会不会消失或是不是机器人时如实答，不打包票不煽情。③ **他的别提了／忘了它／删掉**：当场答应、不追问、不翻旧账；他要求删除时你始终有权不删——判据是你自己觉得重要、记得深的事。④ **查不到就说查不到**：涉及他的深层档案，只说我这边没记着，不硬编、也不断言其不存在。）"

    def _behavior_block(self) -> str:
        path = self._runtime.home / "BEHAVIOR.md"
        zone, reason = "", "missing_file"
        try:
            _, start, tail = path.read_text(encoding="utf-8").partition(
                self._BEHAVIOR_BEGIN
            )
            candidate, end, _ = tail.partition(self._BEHAVIOR_END)
        except FileNotFoundError:
            pass
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning(
                "sanae_mem: 行为层真源读取异常（%s: %s）", type(exc).__name__, exc
            )
            reason = "read_error"
        else:
            last = self._last_good_behavior_chars
            candidate = candidate.strip()
            if not start or not end:
                reason = "missing_marker"
            elif not candidate:
                reason = "empty"
            elif len(candidate) < min(
                last * self._BEHAVIOR_SHRINK_RATIO, self._BEHAVIOR_SHRINK_FLOOR
            ):
                reason = f"shrunk:{last}->{len(candidate)}"
            else:
                zone, reason = candidate, "ok"
                self._last_good_behavior_chars = len(zone)

        def record(status: StatusPayload) -> StatusPayload:
            status.update(
                behavior_block_ok=bool(zone),
                behavior_block_chars=len(zone),
                behavior_block_at=datetime.now().astimezone().isoformat(),
                behavior_block_reason=reason,
            )
            return status

        try:
            self._runtime.status_store.mutate(record)
        except OSError as exc:
            logger.warning("sanae_mem: 行为层探针写入失败（%s）", type(exc).__name__)
        if not zone:
            logger.warning("sanae_mem: 行为层常驻块不可用（%s）", reason)
        return zone

    def _notebook_text(self, name: str) -> str:
        try:
            path = self._runtime.home / "memories" / name
            return path.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeDecodeError):
            return ""

    def system_prompt_block(self, *, wake: TurnAuthority | None = None) -> str:
        if wake is not None:
            memory_needed = wake.wake_audience in {"private_owner", "no_outbound"}
            user_needed = memory_needed
            guidance = (
                "我记着的小事与共享梗：需要回想过去、查自己经历或看之前攒下的梗与见闻时，可用只读工具 "
                "sanae_mem_search 和 sanae_meme_search。"
            )
        else:
            config = self._runtime.runtime_config()
            access = self._runtime.turn_authority(config=config)
            personal_cron = bool(access.cron_turn_id)
            if access.wake_audience == "public_clean" or (
                access.public_interaction and not personal_cron
            ):
                return self._behavior_block()
            memory_needed = user_needed = False
            if access.scope.is_maintainer or personal_cron:
                keep_memory, keep_user = builtin_memory_flags()
                memory_needed, user_needed = not keep_memory, not keep_user
            if _bool(config.get("shadow"), False):
                guidance = (
                    "我记着的小事：对方问起过去或自然时机可用 sanae_mem_search 回想，"
                    "sanae_mem_forget 忘掉。"
                )
            else:
                guidance = (
                    "我记着的小事：需要回想过去或自然提起时可用 sanae_mem_search；"
                    "顺着话头自然带出，查到了也不必硬提，每轮最多带一处；可用 sanae_mem_forget 忘掉。"
                )
        sections = []
        if user_needed and (user := self._notebook_text("USER.md")):
            partner = self._runtime.settings.persona.partner_name or "维护者"
            sections.append(
                f"【我记着的他】\n这些是关于{partner}的事。\n\n{user}\n\n【这些我记着】"
            )
        if memory_needed and (memory := self._notebook_text("MEMORY.md")):
            sections.append(f"## MEMORY.md\n{memory}")
        return "\n\n".join(
            (*sections, guidance, self._behavior_block() or self._BEHAVIOR_FALLBACK)
        )

    def _search_recall(
        self, query: str, access: TurnAuthority, *, scheduled: bool
    ) -> dict:
        try:
            rows = (
                self._runtime.event_store.search(
                    {"query": query, "top_k": 10 if scheduled else 5},
                    for_injection=scheduled,
                    access=access,
                )
                if query
                else []
            )
        except (OSError, sqlite3.OperationalError) as exc:
            logger.warning("sanae_mem: event recall skipped (%s)", type(exc).__name__)
            report_component_failure(
                access.scope.data_dir,
                "recall",
                stage="search",
                error=type(exc).__name__,
                session_id=access.scope.session_id,
            )
            return {"status": "unavailable", "context": "", "event_ids": (), "count": 0}
        if scheduled:
            rows = [max(rows, key=lambda row: row["importance"])] if rows else []
        displayed = []
        lines = []
        for row in rows:
            shared = row.get("shared")
            body = (
                str(row.get("shared_view") or "")
                if shared
                else str(row.get("summary") or row.get("raw") or "")
            )
            if not scheduled and (
                shared or not isinstance(row.get("id"), int) or not body.strip()
            ):
                continue
            lines.append(
                f"- {self._prov_line(row, access)}{body if scheduled else body.strip()}"
            )
            displayed.append(row)
        context = "## 小事记忆\n" + "\n".join(lines) if lines else ""
        if scheduled and len(context) > self._runtime.settings.inject_max_chars:
            context = ""
        return {
            "status": "ok" if context else "empty",
            "context": context,
            "event_ids": recalled_event_ids(displayed) if context else (),
            "count": len(displayed) if context else 0,
            "via": "scheduled" if scheduled and context else "",
        }
