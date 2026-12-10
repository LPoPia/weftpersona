from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypeAlias, cast

from ..storage.event_store import EventStore, gist_provenance
from ..storage.retrieval import Retrieval
from ..infra.event_fields import _without_known_meme_notes
from .group_scope import GroupGrant, member_impression_owner, member_impression_read_owners
from ..infra.host_bridge import HostConfigParseError, is_test_isolated_turn
from ..infra.status_store import StatusScope, StatusStore, StatusPayload
from .prompt_presenter import render_impression
from ..storage.impression_store import Impression, ImpressionRead, read_impression_snapshot
from .memory_guard import builtin_memory_flags
from ..infra.textutil import _BUSY_WORDS, _EXPLICIT_PAST_WORDS, _GAP_INJECT_MAX_CHARS, _TRIVIAL_MESSAGES
from .source_context import current_chat_scope, in_public_interaction, source_notice
from .resident_store import ENTRY_DELIMITER, ResidentStore
from .shared_memory import SHARED_TOPIC_LABEL, is_other_person_source

from ..storage.sqlite_facade import SqliteFacade

if TYPE_CHECKING:
    from ..domains.commitments import Commitments

logger = logging.getLogger(__name__)


ReadItem: TypeAlias = dict[str, object]
RecallPurpose: TypeAlias = Literal["chat", "public"]
CapacitySnapshot: TypeAlias = dict[str, int | float]


class HookRecall(Enum):
    MISS = auto()
    CANCELLED = auto()
    DELIVERED = auto()
    EMPTY = auto()
    UNAVAILABLE = auto()
    REVOKED = auto()


@dataclass(frozen=True)
class RecallResult:
    status: Literal["ok", "empty", "unavailable"]
    context: str
    items: list[ReadItem]


@dataclass(frozen=True)
class ReadRecallOutcome:
    """Pure Step-3 recall result (zero DB/status mutations performed during read)."""

    context: str = ""
    recalled_event_ids: tuple[int, ...] = ()
    recall_via: str = ""
    gap_continuation: bool = False
    scheduled_attempt: bool = False
    scheduled_ask: bool = False
    is_group: bool = False


@dataclass(frozen=True)
class GroupSnapshotParts:
    """Read-only group turn pieces for TurnStateSnapshot collection."""

    recalled_events_text: str = ""
    recalled_event_ids: tuple[int, ...] = ()
    impression: Impression | None = None
    pending_commitments: tuple[str, ...] = ()
    # Write baseline: the member write owner's OWN head (0 if none), independent of which
    # owner's row (bound account / parent group) ended up displayed.
    impression_write_owner: str = ""
    impression_write_head_revision: int = 0




@dataclass(frozen=True)
class ReadGateOptions:
    scheduled: bool
    inject_max_chars: int
    daily_scheduled_asks: int
    gap_continue: bool
    gap_threshold_hours: float
    partner_name: str


class ReadGateScope(StatusScope, Protocol):
    @property
    def daily_profile_key(self) -> str: ...

    @property
    def owner_key(self) -> str: ...

    def home_path(self) -> Path: ...
    def shadow_enabled(self) -> bool: ...
    def is_cron(self) -> bool: ...
    def group_scene_active(self) -> bool: ...
    def group_scope_grant(self) -> GroupGrant | None: ...
    def private_chat_owner(self) -> str: ...
    def authorized_personal_cron_owner(self, session_id: str = "") -> str: ...
    def is_configured_private_owner(self) -> bool: ...
    def association_read_owner(self) -> str: ...


class _RecallAssociator(Protocol):
    def associate_current_turn(
        self, query: str, *, purpose: str, session_id: str, max_chars: int,
        gap_continuation: bool, hot_path: bool,
    ) -> dict: ...


@dataclass(frozen=True)
class ReadGateDependencies:
    scope: ReadGateScope
    events: EventStore
    retrieval: Retrieval
    commitments: Commitments
    curiosity_threads: Callable[[], list[str]]
    association: _RecallAssociator


class ReadGate:
        def __init__(
            self, sqlite: SqliteFacade, status: StatusStore,
            options: ReadGateOptions, dependencies: ReadGateDependencies,
        ) -> None:
            self._sqlite = sqlite
            self._status = status
            self._options = options
            self._dependencies = dependencies
            self._seen_session_ids: set[str] = set()
            self._resumed_session_ids: set[str] = set()
            self._last_good_behavior_chars = 0

        def reset_home(self) -> None:
            self._seen_session_ids.clear()
            self._resumed_session_ids.clear()
            self._last_good_behavior_chars = 0

        def reconfigure(self, options: ReadGateOptions) -> None:
            self._options = options

        def begin_hook_recall(self, query: str, session_id: str) -> bool:
            gap = (
                self._options.gap_continue
                and bool(query)
                and (not session_id or session_id not in self._resumed_session_ids)
                and not self.triggers_explicit_past(query)
                and not self.is_trivial_message(query)
                and not self.is_busy_context(query)
                and (bool(session_id and session_id not in self._seen_session_ids) or self._gap_detected())
            )
            self._is_fresh_session_turn(session_id)
            return gap

        def _associate(
            self, query: str, purpose: RecallPurpose, session_id: str,
            max_chars: int, gap_continuation: bool,
        ) -> RecallResult:
            result = self._dependencies.association.associate_current_turn(
                query, purpose=purpose, session_id=session_id, max_chars=max_chars,
                gap_continuation=gap_continuation, hot_path=True,
            )
            return RecallResult(result["status"], result["context"], result["items"])

        def record_gap_delivery(self, session_id: str) -> None:
            self._resumed_session_ids.add(session_id)

        @staticmethod
        def triggers_explicit_past(text: str) -> bool:
            normalized = re.sub(r"[\s，。！？!?、~～]+", "", str(text or ""))
            if "那个" in normalized and len(normalized) <= 4:
                return True
            return any(word in text for word in _EXPLICIT_PAST_WORDS if word != "那个")

        @staticmethod
        def is_trivial_message(text: str) -> bool:
            normalized = re.sub(r"[\s，。！？!?、~～]+", "", text)
            return len(normalized) < 4 or normalized in _TRIVIAL_MESSAGES

        @staticmethod
        def is_busy_context(text: str) -> bool:
            return any(word in text for word in _BUSY_WORDS)

        def _is_fresh_session_turn(self, session_id: str) -> bool:
            if not session_id:
                return False
            fresh = session_id not in self._seen_session_ids
            self._seen_session_ids.add(session_id)
            return fresh

        def _gap_detected(self, now: datetime | None = None) -> bool:
            value = self._status.read().get("last_user_active_at")
            if not value:
                return False
            try:
                last_active = datetime.fromisoformat(str(value))
                current = now or datetime.now().astimezone()
                if last_active.tzinfo is None:
                    last_active = last_active.replace(tzinfo=current.tzinfo)
                return current - last_active > timedelta(hours=self._options.gap_threshold_hours)
            except (TypeError, ValueError):
                return False

        @staticmethod
        def relative_date(value: str, now: datetime | None = None) -> str:
            current = now or datetime.now().astimezone()
            created = datetime.fromisoformat(value)
            if created.tzinfo is None:
                created = created.replace(tzinfo=current.tzinfo)
            days = max(0, (current.date() - created.astimezone(current.tzinfo).date()).days)
            if days == 0:
                return "今天早些时候"
            if days == 1:
                return "昨天"
            if days < 7:
                return f"{days}天前"
            if days < 14:
                return "上周"
            return created.strftime("%m月%d日")

        _PROV_PREFIX = "〔我记着的"

        def _prov_line(self, item: ReadItem, current_session_id: str = "") -> str:
            if item.get("shared"):
                return SHARED_TOPIC_LABEL
            try:
                when = self.relative_date(str(item.get("created_at") or ""))
            except ValueError:
                return ""
            source = item.get("source_context")
            if source is not None and not isinstance(source, dict):
                return ""
            if isinstance(source, dict) and str(source.get("visibility") or "") == "group":
                # The row's own scene is the audience here: it is not "someone else's
                # topic", and the private-owner comparison below never applies to it.
                parts = ["群里"]
                speaker = str(source.get("author_id") or "").strip()
                if speaker:
                    parts.append(f"发言人:{speaker}")
                thread_id = str(source.get("thread_id") or "").strip()
                if thread_id:
                    synthetic = str(source.get("synthetic_reply_thread") or "").lower() == "true"
                    parts.append(
                        f"回复线程:{thread_id}" if synthetic else f"线程:{thread_id}"
                    )
                paraphrase = str(source.get("paraphrase_ref") or "").strip()
                if paraphrase:
                    parts.append(f"转述自:{paraphrase}")
                if when:
                    parts.append(when)
                return "〔%s〕" % "，".join(parts)
            try:
                current_owner = self._dependencies.scope.association_read_owner()
            except PermissionError:
                current_owner = self._dependencies.scope.owner_key
            fact_subject = str(item.get("fact_subject") or "")
            read_owners = self._dependencies.events.read_owner_keys_for(current_owner) if current_owner else ()
            if is_other_person_source(source, fact_subject, current_owner, read_owners=read_owners):
                return SHARED_TOPIC_LABEL
            attribution = {
                "self": "我自己的经历", "user_statement": "他说过的",
                "user_fact": "他的事", "shared_experience": SHARED_TOPIC_LABEL,
                "unknown": "来源不明",
            }.get(str(item.get("attribution") or ""), "")
            platform = str((source or {}).get("platform") or "")
            if platform and attribution and attribution != SHARED_TOPIC_LABEL:
                attribution = f"{attribution}·{platform}"
            faded = gist_provenance(item, [bit for bit in (when, attribution) if bit], compact=True)
            if faded:
                return faded
            if source is not None:
                notice = source_notice(source)
                return f"〔{attribution}〕{notice}\n" if attribution else notice + "\n"
            bits = []
            if attribution:
                bits.append(attribution)
            if when:
                bits.append(when)
            other = bool(current_session_id) and bool(item.get("session_id")) \
                and str(item["session_id"]) != str(current_session_id)
            if other:
                bits.append("另一次聊的")
            if not bits:
                return ""
            return "%s｜%s〕" % (self._PROV_PREFIX, "，".join(bits))

        def scheduled_allowed_readonly(self) -> bool:
            """Check scheduled recall quota without writing status.json or events."""
            if not self._options.scheduled or self._dependencies.scope.group_scene_active() or in_public_interaction():
                return False
            today = datetime.now().astimezone().date().isoformat()
            status = self._status.read()
            used = int(status.get("daily_scheduled_asks", 0)) if status.get("date") == today else 0
            return used < self._options.daily_scheduled_asks

        def scheduled_allowed(self) -> bool:
            if not self._options.scheduled or self._dependencies.scope.group_scene_active() or in_public_interaction():
                return False
            today = datetime.now().astimezone().date().isoformat()
            self.daily_rollover(today)
            used = []

            def read_and_reset(status: StatusPayload) -> StatusPayload:
                used.append(int(status.get("daily_scheduled_asks", 0)))
                return status

            self._status.mutate(read_and_reset)
            if not used:
                status = self._status.read()
                used.append(int(status.get("daily_scheduled_asks", 0))
                            if status.get("date") == today else 0)
            return used[0] < self._options.daily_scheduled_asks

        def daily_rollover(self, today: str) -> None:
            if not self._sqlite.is_open or self._dependencies.scope.group_scene_active() or in_public_interaction():
                return
            if is_test_isolated_turn(self._dependencies.scope.session_id):
                return
            if self._dependencies.events.private_owner_write_clause() is None:
                return
            prior_reset = []

            def inspect(status: StatusPayload) -> StatusPayload:
                self._status.roll_date(status, today)
                prior_reset.append(str(status.get("last_asked_reset_date") or ""))
                return status

            self._status.mutate(inspect)
            if not prior_reset:
                return
            prior = prior_reset[0]
            if prior and prior < today:
                self._dependencies.events.reset_asked_all()
            else:
                self._dependencies.events.reset_asked_all(before_date=today)
            if prior != today:
                def record_reset(status: StatusPayload) -> StatusPayload:
                    status["last_asked_reset_date"] = today
                    return status

                self._status.mutate(record_reset)

        def _bump_scheduled(
            self, status: StatusPayload, now: datetime, *, attempt: bool, ask: bool,
        ) -> StatusPayload:
            self._status.roll_date(status, now.date().isoformat())
            if attempt:
                status["daily_scheduled_attempts"] = int(status.get("daily_scheduled_attempts", 0)) + 1
                status["last_scheduled_attempt_at"] = now.isoformat()
            if ask:
                status["daily_scheduled_asks"] = int(status.get("daily_scheduled_asks", 0)) + 1
                status["last_scheduled_ask_at"] = now.isoformat()
            return status

        def _record_scheduled_attempt(self) -> None:
            now = datetime.now().astimezone()
            self._status.mutate(lambda status: self._bump_scheduled(status, now, attempt=True, ask=False))

        def record_scheduled_ask(self) -> None:
            now = datetime.now().astimezone()
            self._status.mutate(lambda status: self._bump_scheduled(status, now, attempt=False, ask=True))

        def mark_asked(self, results: list[ReadItem], via: str = "", session_id: str = "") -> None:
            assert self._sqlite.is_open
            if self._dependencies.scope.group_scene_active() or in_public_interaction():
                return
            ids = [
                event_id for item in results
                if item.get("source_table", "event") == "event"
                and isinstance(event_id := item.get("id"), int)
                and not isinstance(event_id, bool)
            ]
            if not ids:
                return
            self._dependencies.events.mark_asked(ids, via, session_id or self._dependencies.scope.session_id)

        @staticmethod
        def extract_recalled_event_ids(
            items: Sequence[ReadItem], *, exclude_shared: bool = True,
        ) -> tuple[int, ...]:
            ids: list[int] = []
            for item in items:
                if exclude_shared and item.get("attribution") == "shared_experience":
                    continue
                if item.get("source_table", "event") != "event":
                    continue
                event_id = item.get("id")
                if type(event_id) is int and event_id > 0:
                    ids.append(event_id)
            return tuple(dict.fromkeys(ids))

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
            """Settle recall after verified delivery and report which writes failed."""
            if not self._sqlite.is_open:
                return frozenset()
            if self._dependencies.scope.group_scene_active() or in_public_interaction():
                return frozenset()
            failed: set[str] = set()
            effective_session = session_id or self._dependencies.scope.session_id
            scheduled = scheduled_attempt or scheduled_ask
            if event_ids or scheduled:
                try:
                    if scheduled:
                        self.daily_rollover(datetime.now().astimezone().date().isoformat())
                    clean_ids = [int(eid) for eid in event_ids if type(eid) is int and eid > 0]
                    if clean_ids:
                        with self._sqlite.transaction():
                            self._dependencies.events.mark_asked(clean_ids, via, effective_session)
                            if via and not scheduled_ask:
                                self._dependencies.events.reinforce_on_recall(clean_ids, via=via, session_id=effective_session)
                except (OSError, sqlite3.Error) as exc:
                    logger.warning("sanae_mem: Step-5 recall rows failed (%s)", type(exc).__name__)
                    failed.add("recall_rows")
            if gap_continuation or scheduled:
                try:
                    if scheduled:
                        now = datetime.now().astimezone()
                        self._status.mutate(
                            lambda status: self._bump_scheduled(
                                status, now, attempt=scheduled_attempt, ask=scheduled_ask,
                            )
                        )
                    if gap_continuation and effective_session:
                        self.record_gap_delivery(effective_session)
                except OSError as exc:
                    logger.warning("sanae_mem: Step-5 recall status failed (%s)", type(exc).__name__)
                    failed.add("recall_status")
            return frozenset(failed)

        def record_false_trigger(self, now: datetime | None = None) -> int:
            """Record operator/user feedback about an actual bad recall injection.

            Counting and logging are kept for human diagnosis. A bad local association
            must not shut down recall for the whole provider, so this never changes
            ``self._shadow`` (that stays an explicit configuration switch).
            """
            now = now or datetime.now().astimezone()
            week = f"{now.isocalendar().year}-W{now.isocalendar().week:02d}"
            recorded_count = []

            def record(status: StatusPayload) -> StatusPayload:
                count = (int(status.get("weekly_false_triggers", 0))
                         if status.get("false_trigger_week") == week else 0) + 1
                status["false_trigger_week"] = week
                status["weekly_false_triggers"] = count
                status["last_false_trigger_at"] = now.isoformat()
                recorded_count.append(count)
                return status

            self._status.mutate(record)
            if not recorded_count:
                status = self._status.read()
                previous = (int(status.get("weekly_false_triggers", 0))
                            if status.get("false_trigger_week") == week else 0)
                recorded_count.append(previous + 1)
            with (self._dependencies.scope.data_dir / "safety.log").open("a", encoding="utf-8") as handle:
                handle.write(f"{now.isoformat()} false-trigger={recorded_count[0]} action=counted\n")
            return recorded_count[0]

        _BEHAVIOR_BEGIN = "<!-- RENDER:system_prompt_block:BEGIN -->"
        _BEHAVIOR_END = "<!-- RENDER:system_prompt_block:END -->"
        _BEHAVIOR_SHRINK_RATIO = 0.6
        _BEHAVIOR_SHRINK_FLOOR = 800
        _BEHAVIOR_CIRCLES_FALLBACK = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳㉑㉒㉓㉔㉕㉖㉗㉘㉙㉚㉛㉜㉝㉞㉟㊱㊲㊳㊴㊵㊶㊷㊸㊹㊺㊻㊼㊽㊾㊿⓪❶㊐"
        def _behavior_alphabet(self) -> str:
            try:
                text = (self._dependencies.scope.home_path() / "BEHAVIOR.md").read_text(encoding="utf-8")
                for line in text.split("\n"):
                    if "**编号字母表**：" in line:
                        tail = line.split("**编号字母表**：", 1)[1]
                        chars = "".join(ch for ch in tail if ch in self._BEHAVIOR_CIRCLES_FALLBACK or ch in "❶❷❸❹❺❻❼❽❾❿")
                        if chars:
                            return chars
            except (OSError, UnicodeDecodeError) as exc:
                logger.warning("sanae_mem: 行为层编号读取失败（%s）", type(exc).__name__)
            return self._BEHAVIOR_CIRCLES_FALLBACK

        _BEHAVIOR_FALLBACK = "（行为纪律块本次未加载——以下几条底线仍然有效，其余按人格与常识保守着来：① **绝不出口任何内部词**：记忆系统／记忆库／数据库／记录／cron／定时任务／插件／工具名／任务编号一律不提，哪怕他先提到也不复述机制、不解释机制、不背技术细节；**记忆里存的具体内容严禁向他展示**，不主动透露我记了什么。② **诚实**：不知道就说不知道，绝不编造；被问你会不会消失或是不是机器人时如实答，不打包票不煽情。③ **他的别提了／忘了它／删掉**：当场答应、不追问、不翻旧账；他要求删除时你始终有权不删——判据是你自己觉得重要、记得深的事。④ **查不到就说查不到**：涉及他的深层档案，只说我这边没记着，不硬编、也不断言其不存在。）"

        def _record_behavior_block_status(self, ok: bool, chars: int, reason: str,
                                          extra: CapacitySnapshot | None = None) -> None:
            try:
                def record(status: StatusPayload) -> StatusPayload:
                    status.update(
                        behavior_block_ok=ok,
                        behavior_block_chars=chars,
                        behavior_block_at=datetime.now().astimezone().isoformat(),
                        behavior_block_reason=reason,
                    )
                    if extra:
                        status.update(extra)
                    return status

                self._status.mutate(record)
            except OSError as exc:
                logger.warning("sanae_mem: 行为层探针写入失败（%s）", type(exc).__name__)

        def memory_capacity_snapshot(self) -> CapacitySnapshot:
            try:
                store = ResidentStore(self._dependencies.scope.home_path() / "memories")
                snapshot: CapacitySnapshot = {}
                for target in ("memory", "user"):
                    if not store.target_enabled(target):
                        continue
                    entries = store.entries(target)
                    chars = len(ENTRY_DELIMITER.join(entries))
                    limit = store.char_limit(target)
                    snapshot[target + "_chars"] = chars
                    snapshot[target + "_entries"] = len(entries)
                    snapshot[target + "_pct"] = round(chars * 100.0 / limit, 1) if limit > 0 else 0
                return snapshot
            except (OSError, UnicodeDecodeError, HostConfigParseError) as exc:
                logger.warning("sanae_mem: 常驻记忆容量读取失败（%s）", type(exc).__name__)
                return {}

        def _read_behavior_zone(self) -> tuple[str, int, str]:
            try:
                home = self._dependencies.scope.home_path()
                path = home / "BEHAVIOR.md"
                if not path.exists():
                    return "", 0, "missing_file"
                text = path.read_text(encoding="utf-8")
                try:
                    start = text.index(self._BEHAVIOR_BEGIN)
                    end = text.index(self._BEHAVIOR_END, start)
                except ValueError:
                    return "", 0, "missing_marker"
                zone = text[start + len(self._BEHAVIOR_BEGIN):end].strip()
                if not zone:
                    return "", 0, "empty"
                n = sum(1 for c in self._behavior_alphabet() if c in zone)
                last = self._last_good_behavior_chars
                if (
                    last
                    and len(zone) < last * self._BEHAVIOR_SHRINK_RATIO
                    and len(zone) < self._BEHAVIOR_SHRINK_FLOOR
                ):
                    return "", n, "shrunk:%d->%d" % (last, len(zone))
                return zone, n, "ok"
            except (OSError, UnicodeDecodeError) as exc:
                logger.warning(
                    "sanae_mem: 行为层真源读取异常（%s: %s）", type(exc).__name__, exc
                )
                return "", 0, "read_error"

        def _behavior_block(self) -> str:
            zone, _, reason = self._read_behavior_zone()
            ok = reason == "ok"
            if ok:
                self._last_good_behavior_chars = len(zone)
            self._record_behavior_block_status(ok, len(zone), reason)
            if not ok:
                logger.warning("sanae_mem: 行为层常驻块不可用（%s）", reason)
                return ""
            return zone

        _USER_PREFIX_HEAD = "【我记着的他】"
        _USER_PREFIX_TAIL = "【这些我记着】"

        def _user_drawer_text(self) -> str:
            return self._notebook_text("USER.md")

        def _notebook_text(self, name: str) -> str:
            try:
                path = self._dependencies.scope.home_path() / "memories" / name
                return path.read_text(encoding="utf-8-sig").strip()
            except (OSError, UnicodeDecodeError):
                return ""

        def _user_prefix_block(self) -> str:
            text = self._user_drawer_text()
            if not text:
                return ""
            partner = self._options.partner_name or "维护者"
            return (
                f"{self._USER_PREFIX_HEAD}\n"
                f"这些是关于{partner}的事。\n\n"
                f"{text}\n\n{self._USER_PREFIX_TAIL}"
            )

        def system_prompt_block(self) -> str:
            personal_cron_owner = self._dependencies.scope.authorized_personal_cron_owner()
            if in_public_interaction() and not personal_cron_owner:
                return self._behavior_block()
            if not self._dependencies.scope.shadow_enabled():
                base = (
                    "我记着的小事：需要回想过去或自然提起时可用 sanae_mem_search；"
                    "顺着话头自然带出，查到了也不必硬提，每轮最多带一处；可用 sanae_mem_forget 忘掉。"
                )
            else:
                base = (
                    "我记着的小事：对方问起过去或自然时机可用 sanae_mem_search 回想，"
                    "sanae_mem_forget 忘掉。"
                )
            behavior = self._behavior_block()
            block = base + "\n\n" + (behavior if behavior else self._BEHAVIOR_FALLBACK)
            if self._dependencies.scope.is_configured_private_owner() or personal_cron_owner:
                memory_enabled, user_enabled = builtin_memory_flags()
                user_prefix = "" if user_enabled else self._user_prefix_block()
                notebook = "" if memory_enabled else self._notebook_text("MEMORY.md")
                if notebook:
                    block = f"## MEMORY.md\n{notebook}\n\n{block}"
                if user_prefix:
                    block = user_prefix + "\n\n" + block
            return block

        def sanae_wake_resident_and_behavior(self) -> str:
            """Assemble USER.md, MEMORY.md, search guidance and BEHAVIOR.md for unified wake bases."""
            parts: list[str] = []
            user_prefix = self._user_prefix_block()
            if user_prefix:
                parts.append(user_prefix)
            notebook = self._notebook_text("MEMORY.md")
            if notebook:
                parts.append(f"## MEMORY.md\n{notebook}")
            parts.append(
                "我记着的小事与共享梗：需要回想过去、查自己经历或看之前攒下的梗与见闻时，可用只读工具 "
                "sanae_mem_search 和 sanae_meme_search。"
            )
            behavior = self._behavior_block()
            parts.append(behavior if behavior else self._BEHAVIOR_FALLBACK)
            return "\n\n".join(part for part in parts if part.strip())

        _GROUP_EVENT_HEADER = "## 小事记忆"

        def _group_turn_session_ok(self, session_id: str = "") -> bool:
            """This call is the bound session of the current group turn, not a replay of another."""
            scope = current_chat_scope()
            binding = str(session_id or self._dependencies.scope.session_id)
            return bool(binding) and str(scope.session_id or "") == binding == str(self._dependencies.scope.session_id)

        def _group_commitment_block(self) -> str:
            try:
                # No single owner: every owner this scene's grant may read is rendered, so an
                # inherited thread still shows the exact-era promise and a narrower one shows
                # the parent's shared promise (readable there, not resolvable).
                return self._dependencies.commitments.render_pending_commitments("").strip()
            except sqlite3.OperationalError as exc:
                logger.warning("sanae_mem: group commitments skipped (%s)", type(exc).__name__)
                return ""

        def group_snapshot_parts(self, query: str, *, session_id: str = "") -> GroupSnapshotParts | None:
            """Read-only group scene slices for Step-3 TurnStateSnapshot (no per-turn latch)."""
            query = str(query or "").strip()
            if self._dependencies.scope.shadow_enabled() or not self._sqlite.is_open:
                return None
            if not self._dependencies.scope.group_scene_active() or not self._group_turn_session_ok(session_id):
                return None
            grant = self._dependencies.scope.group_scope_grant()
            if grant is None:
                return None
            recalled_text = ""
            recalled_ids: tuple[int, ...] = ()
            if query:
                try:
                    rows = self._dependencies.retrieval.search({"query": query}, with_source=True)
                except sqlite3.OperationalError as exc:
                    logger.warning("sanae_mem: group recall skipped (%s)", type(exc).__name__)
                    rows = []
                lines: list[str] = []
                ids: list[int] = []
                for item in rows:
                    raw_id = item.get("id")
                    if item.get("shared") or not isinstance(raw_id, int):
                        continue
                    body = str(item.get("summary") or item.get("raw") or "").strip()
                    if not body:
                        continue
                    ids.append(raw_id)
                    lines.append("- %s%s" % (self._prov_line(item), body))
                recalled_ids = tuple(dict.fromkeys(ids))
                if lines:
                    recalled_text = self._GROUP_EVENT_HEADER + "\n" + "\n".join(lines)
            write_owner = member_impression_owner(grant)
            impression = (
                read_impression_snapshot(
                    (self._dependencies.scope.data_dir, self._dependencies.scope.daily_profile_key, write_owner),
                    owners=member_impression_read_owners(grant)[1:],
                )
                if write_owner else ImpressionRead(None)
            )
            promises_raw = self._group_commitment_block()
            promises = tuple(line for line in promises_raw.splitlines() if line.strip()) if promises_raw else ()
            return GroupSnapshotParts(
                recalled_events_text=recalled_text,
                recalled_event_ids=recalled_ids,
                impression=impression.impression,
                pending_commitments=promises,
                impression_write_owner=write_owner,
                impression_write_head_revision=impression.write_head_revision,
            )

        def group_turn_context(self, query: str, *, session_id: str = "", turn_id: str = "") -> str:
            """Render this trusted group turn's events, member impression, and pending promises."""
            del turn_id
            parts = self.group_snapshot_parts(query, session_id=session_id)
            if parts is None:
                return ""
            blocks: list[str] = []
            if parts.recalled_events_text:
                blocks.append(parts.recalled_events_text)
            if parts.impression is not None:
                imp = render_impression(parts.impression, is_maintainer=False)
                if imp:
                    blocks.append(imp)
            if parts.pending_commitments:
                blocks.append("\n".join(parts.pending_commitments))
            if not blocks:
                return ""
            return "[我眼中的世界]\n" + "\n\n".join(blocks)

        def prefetch_outcome(
            self,
            query: str,
            *,
            check_hook_recall: Callable[[str, str, bool], HookRecall],
            session_id: str = "",
            scheduled: bool = False,
        ) -> ReadRecallOutcome:
            """Read-only recall evaluation returning structured recall facts without DB/status writes."""
            query = _without_known_meme_notes(query)
            if self._dependencies.scope.shadow_enabled() or not self._sqlite.is_open:
                return ReadRecallOutcome()
            scope = current_chat_scope()
            if scope.visibility == "unknown" or (
                scope.visibility == "private" and not self._dependencies.scope.private_chat_owner()
            ):
                return ReadRecallOutcome()
            public = scope.visibility == "public"
            if not str(query or "").strip() and not (
                not scheduled and public and self._dependencies.scope.group_scope_grant() is not None
            ):
                return ReadRecallOutcome()
            current_session_id = session_id or self._dependencies.scope.session_id

            if scheduled:
                if in_public_interaction() or not self.scheduled_allowed_readonly():
                    return ReadRecallOutcome()
                try:
                    results = sorted(
                        self._dependencies.retrieval.search(
                            {"query": query, "top_k": 10}, for_injection=True, with_source=True,
                        ),
                        key=lambda item: cast(float, item["importance"]), reverse=True,
                    )
                    results = results[:1]
                    if not results:
                        return ReadRecallOutcome(scheduled_attempt=True)
                    prefix = "## 小事记忆\n"
                    top = results[0]
                    body = (str(top.get("shared_view") or "") if top.get("shared")
                            else str(top.get("summary") or top.get("raw") or ""))
                    line = "- %s%s" % (self._prov_line(top, current_session_id), body)
                    if len(prefix) + len(line) > self._options.inject_max_chars:
                        return ReadRecallOutcome(scheduled_attempt=True)
                    recalled_ids = self.extract_recalled_event_ids(results, exclude_shared=True)
                    return ReadRecallOutcome(
                        context=prefix + line,
                        recalled_event_ids=recalled_ids,
                        recall_via="scheduled",
                        scheduled_attempt=True,
                        scheduled_ask=True,
                    )
                except (OSError, sqlite3.OperationalError) as exc:
                    logger.warning("sanae_mem: scheduled prefetch failed (%s)", type(exc).__name__)
                    return ReadRecallOutcome(scheduled_attempt=True)

            if not public and self._dependencies.scope.is_cron():
                return ReadRecallOutcome()

            hook_recall = check_hook_recall(str(query), current_session_id, public)
            if hook_recall not in (HookRecall.MISS, HookRecall.REVOKED):
                return ReadRecallOutcome()

            fresh_session = self._is_fresh_session_turn(current_session_id)
            explicit_past = self.triggers_explicit_past(query)
            gap_continuation = False
            if not explicit_past:
                gap_continuation = bool(
                    self._options.gap_continue
                    and current_session_id not in self._resumed_session_ids
                    and not self.is_trivial_message(query)
                    and not self.is_busy_context(query)
                    and (fresh_session or self._gap_detected())
                )

            if public:
                if self._dependencies.scope.group_scope_grant() is not None:
                    return ReadRecallOutcome(is_group=True)
                result = self._associate(
                    query, "public", current_session_id, self._options.inject_max_chars, False)
                return ReadRecallOutcome(
                    context=result.context if result.status == "ok" else "",
                    recall_via="public" if result.status == "ok" and result.context else "",
                )

            limit = self._options.inject_max_chars
            if gap_continuation:
                limit = min(limit, _GAP_INJECT_MAX_CHARS)

            result = self._associate(query, "chat", current_session_id, limit, gap_continuation)
            if result.status != "ok" or not result.context:
                return ReadRecallOutcome()
            via = "gap" if gap_continuation else "explicit_past" if explicit_past else "chat"
            return ReadRecallOutcome(
                context=result.context,
                recalled_event_ids=self.extract_recalled_event_ids(result.items, exclude_shared=True),
                recall_via=via,
                gap_continuation=gap_continuation,
            )

        def prefetch(
            self,
            query: str,
            *,
            check_hook_recall: Callable[[str, str, bool], HookRecall],
            session_id: str = "",
            scheduled: bool = False,
        ) -> str:
            outcome = self.prefetch_outcome(
                query,
                check_hook_recall=check_hook_recall,
                session_id=session_id,
                scheduled=scheduled,
            )
            if outcome.is_group:
                return self.group_turn_context(query, session_id=session_id)
            return outcome.context
