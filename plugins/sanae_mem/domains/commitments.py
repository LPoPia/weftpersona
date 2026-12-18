from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
)

from ..cognitive.state.contracts import PrivateCue
from ..config_schema import DEFAULT_PERSONA_NAME
from ..governance.group_scope import GroupGrant, exclude_group_rows, is_group_owner
from ..governance.source_context import (
    PROCESSING_SOURCE_KEYS,
    parse_source,
    source_json,
)
from ..infra import auxiliary
from ..infra.atomic_io import _append_fsynced_jsonl
from ..infra.clock import shanghai_datetime, sleep_day_date
from ..infra.contracts import thaw_json
from ..storage.database import owner_predicate

if TYPE_CHECKING:
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)


DEFAULT_MASKED_OCCUPATION = "还答应了另一位朋友一件事待办"

COMMITMENT_STATUS_COMPONENT = "commitments"
COMMITMENT_ARCHIVE_NAME = "commitments-archived.jsonl"
PRIVATE_PROBE_AGE = timedelta(days=6)
PRIVATE_PROBE_ARCHIVE_AGE = timedelta(days=14)

_TOOL_FAILURE_FLAGS = {"is_error": True, "ok": False, "success": False, "failed": True}
_TOOL_ERROR_KEYS = ("error", "errors", "exception", "traceback")
_TOOL_STATE_KEYS = ("status", "state")
_TOOL_OUTCOME_KEYS = (*_TOOL_FAILURE_FLAGS, *_TOOL_ERROR_KEYS, *_TOOL_STATE_KEYS)
_TOOL_TEXT_KEYS = ("content", "output", "result", "data", "message", "text")
_TOOL_FAILURE_STATES = frozenset(
    {
        "error",
        "failed",
        "failure",
        "false",
        "denied",
        "timeout",
        "timed_out",
        "cancelled",
        "canceled",
        "aborted",
        "rejected",
        "unavailable",
        "blocked",
        "not_found",
        "no_results",
    }
)
_TOOL_UNFINISHED_STATES = frozenset(
    {
        "pending",
        "queued",
        "staged",
        "accepted",
        "running",
        "in_progress",
        "processing",
        "started",
        "submitted",
        "partial",
        "incomplete",
        "not_started",
        "waiting",
    }
)
_TOOL_ERROR_PREFIXES = ("Error:", "Exception:", "Traceback", "Failed", "error:")
_RECEIPT_KEYS = frozenset(
    {
        *_TOOL_OUTCOME_KEYS,
        "message",
        "detail",
        "details",
        "code",
        "reason",
        "retryable",
        *_TOOL_TEXT_KEYS,
    }
)


def _coerce_now(value: datetime | str | int | float | None) -> datetime:
    if value is None:
        return datetime.now().astimezone()
    if isinstance(value, bool):
        return datetime.now().astimezone()
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value).astimezone()
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return datetime.now().astimezone()
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.astimezone()
    return datetime.now().astimezone()


def _quote_in_text(quote: str, text: str) -> bool:
    q = re.sub(r"\s+", " ", str(quote or "")).strip()
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    return bool(q) and q in t


class _RejectedProposal(ValueError):
    """The proposed change lacks the required evidence for this turn."""


def _verified_deadline(item: Mapping, source: str) -> datetime | None:
    raw = str(item.get("deadline_at") or "").strip()
    quote = str(item.get("deadline_quote") or "").strip()
    if not raw and not quote:
        return None
    if not raw or not quote or quote not in source:
        raise _RejectedProposal
    try:
        return shanghai_datetime(datetime.fromisoformat(raw))
    except ValueError as exc:
        raise _RejectedProposal from exc


def _resolution_evidence(
    cid: int,
    action: str,
    user_text: str,
    quote: str,
    tool_ref: str,
    usable: Mapping[str, dict],
    rejected: Mapping[str, dict],
) -> str:
    if action == "fulfilled" and tool_ref:
        tool = usable.get(tool_ref)
        if tool is not None:
            return f"tool_result:{tool_ref}:{tool['summary'][:120]}"
        reason = rejected[tool_ref]["reason"] if tool_ref in rejected else "unknown"
        logger.warning(
            "sanae_mem: rejected fulfillment tool result %s (%s) for %d",
            tool_ref,
            reason,
            cid,
        )

    if _quote_in_text(quote, user_text):
        basis = "user_cancellation" if action == "cancelled" else "user_confirmation"
        return f"{basis}:{quote[:120]}"
    logger.warning(
        "sanae_mem: rejected %s for %d (quote_not_in_current_user_text)", action, cid
    )
    raise _RejectedProposal


def _contains_identity_token(summary: str, token: str) -> bool:
    token = str(token or "").strip()
    if not token:
        return False
    if not re.fullmatch(r"[0-9a-f]{16}", token):
        for run in re.findall(r"\d{4,}", token):
            if run in summary:
                return True
    if re.fullmatch(r"[\w.@:-]+", token, flags=re.ASCII):
        pattern = r"(?<![0-9A-Za-z])" + re.escape(token) + r"(?![0-9A-Za-z])"
        return re.search(pattern, summary, flags=re.IGNORECASE) is not None
    return token.lower() in summary.lower()


_QUOTED_SPAN = re.compile(r"[「『“‘\"']([^」』”’\"']{2,})[」』”’\"']")


def _safe_masked_text(
    value: Any,
    *,
    owner_key: str,
    source_quote: str = "",
    text: str = "",
    partner_name: str = "",
    identity_tokens: Sequence[str] = (),
) -> str:
    summary = re.sub(r"\s+", " ", str(value or "")).strip()
    if not summary:
        return ""

    for anchor in (partner_name, owner_key, *identity_tokens):
        if _contains_identity_token(summary, anchor):
            return ""
    if re.search(r"(?:@|https?://|www\.)\S", summary):
        return ""

    private_text = re.sub(r"\s+", " ", str(text or "")).strip()
    quote = re.sub(r"\s+", " ", str(source_quote or "")).strip()
    for span in _QUOTED_SPAN.findall(summary):
        if _quote_in_text(span, quote) or _quote_in_text(span, private_text):
            return ""
    if quote and quote in summary:
        return ""
    return summary


def _embedded_json(value: str) -> Any:
    text = str(value or "").strip()
    if not text or text[0] not in "[{":
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _receipt_failure(receipt: Mapping[str, Any]) -> str:
    for key, failure in _TOOL_FAILURE_FLAGS.items():
        if receipt.get(key) is failure:
            return f"{key}={'true' if failure else 'false'}"
    for key in _TOOL_ERROR_KEYS:
        if receipt.get(key) not in (None, "", False, [], {}):
            return key
    for key in _TOOL_STATE_KEYS:
        status = receipt.get(key)
        if isinstance(status, str):
            token = status.strip().lower()
            if token in _TOOL_FAILURE_STATES:
                return f"{key}={status}"
            if token in _TOOL_UNFINISHED_STATES:
                return f"unfinished:{key}={status}"
        elif status is False:
            return f"{key}=false"
    return ""


def _error_text(text: str) -> str:
    if any(text.startswith(prefix) for prefix in _TOOL_ERROR_PREFIXES):
        return f"error_text={text[:120]}"
    return ""


def extract_delivered_tool_results(
    messages: Sequence[Mapping[str, Any]], *, turn_id: str
) -> tuple[dict[str, Any], ...]:
    start = next(
        (
            index + 1
            for index in range(len(messages) - 1, -1, -1)
            if messages[index].get("role") == "user"
        ),
        0,
    )
    results = []
    for message in messages[start:]:
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, (list, tuple)):
            content = " ".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, Mapping)
                and part.get("type") in {"text", "input_text"}
            )
        if not content:
            continue
        results.append(
            {
                "name": str(message.get("name") or message.get("tool_name") or ""),
                "tool_call_id": str(
                    message.get("tool_call_id") or message.get("call_id") or ""
                ),
                "content": str(content),
                "turn_id": str(message.get("turn_id") or turn_id),
                **{
                    key: thaw_json(message[key])
                    for key in _TOOL_OUTCOME_KEYS
                    if key in message
                },
            }
        )
    return tuple(results)


def _tool_failure_reason(receipt: Mapping[str, Any], text: str) -> str:
    if reason := _receipt_failure(receipt):
        return reason
    parsed = _embedded_json(text)
    if isinstance(parsed, dict):
        reason = _receipt_failure(parsed) if parsed.keys() <= _RECEIPT_KEYS else ""
    else:
        reason = _error_text(text)
    return f"content.{reason}" if reason else ""


def _usable_tool_evidence(
    tool_results: Sequence[Mapping[str, Any]], turn_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    usable = []
    rejected = []
    for index, receipt in enumerate(tool_results):
        ref = str(receipt.get("tool_call_id") or "").strip() or f"tool-{index}"
        name = str(receipt.get("name") or "").strip()
        stamp = str(receipt.get("turn_id") or "").strip()
        text = str(receipt["content"]).strip()
        reason = _tool_failure_reason(receipt, text)
        if not reason and stamp and turn_id and stamp != turn_id:
            reason = f"stale_turn={stamp}"
        if reason or not text:
            rejected.append(
                {"tool_call_id": ref, "name": name, "reason": reason or "empty"}
            )
            continue
        usable.append(
            {
                "tool_call_id": ref,
                "name": name,
                "receipt": {
                    key: item[:120] if isinstance(item, str) else item
                    for key in ("ok", "success", "status", "state", "is_error", "error")
                    if (item := receipt.get(key)) not in (None, "")
                },
                "summary": text[:1200],
            }
        )
    return usable, rejected


@dataclass(frozen=True)
class CommitmentTurnResult:
    error: str = ""
    rejected: bool = False


def commitment_system_prompt(persona_name: str) -> str:
    return (
        f"你负责维护{persona_name}与眼前对话者的待办约定与承诺状态。只处理眼前对话者本人，绝不关联其他人的事项。\n"
        f"【新增承诺】仅当{persona_name}在本轮送达的回复里亲口答应眼前对话者一件日后可单次办完的具体事项时输出；"
        "从本轮对话须能看出要完成哪个动作或交付什么，以及怎样算办完；"
        "持续性习惯、长期行为约定、表达风格调整（即使限定下一次）和没有具体事项的客套都不入待办；"
        "text 简明写事项，quote 必须从本轮回复逐字摘录；"
        "masked_text 是给其他人看的第三人称事项简述（如「帮看一份技术日志」），"
        "只写事项本身；不要真实姓名、账号/ID、网址或带引号的原文，正常事项词可以保留，拿不准就留空；"
        "明确截止只在本轮原话明确给出日期或时间范围时提取，deadline_quote 必须逐字摘录该范围，deadline_at 用其对应 ISO 日期时间；"
        "不得从承诺年龄、其他日期或常识推测截止；无明确截止时两字段都留空；"
        "随口寒暄、哄劝安抚、玩笑、一般看法、只是准备/打算但还没明确答应的，不要输出；"
        "没有具体新承诺就输出空数组。\n"
        "【销账】程序只按本轮工具回执的顶层分流：successful 表示这次调用本身没有报错/未完成，"
        "not_usable 表示调用失败、排队（queued/staged）/未完成或旧轮结果，绝不能当作履约证据；"
        "successful 返回的材料里，被查询对象自身的 pending/running/failed 只是数据状态，"
        "不代表这次调用失败；但如果整次调用只是排队/受理，仍不能销账。\n"
        "办完（action='fulfilled'）必须满足其一："
        "a) tool_call_id 指向 successful 中确实办成该具体事项的一项；"
        "b) user_quote 逐字摘录本轮用户消息中明确确认已完成/已收到的原话。"
        f"{persona_name}只说准备去办、调用排队/受理中、成功但无关、旧轮结果，都不能销账。\n"
        "取消（action='cancelled'）必须 user_quote 逐字摘录本轮用户消息中明确取消或"
        "不再需要该具体事项的原话；问句、条件、反话/玩笑、未来计划、含糊或礼貌应答都不算。"
        "同一用户多件待办互不连坐，只销有确凿对应证据的一项；没达到证据条件的一律保持 pending。\n"
        "有明确部分进展、仍然没办完且要继续的事，可用 action='progress'，"
        "user_quote 必须逐字摘录本人本轮陈述的进展依据。进展中若明确给出新截止，deadline_quote 须逐字摘录并填写 ISO deadline_at；没有新截止则两个字段省略。打听、愿望或以后想做的事不算进展。\n"
        "只输出合法 JSON，不要任何 Markdown 标记或多余文字：\n"
        f'{{"new_commitments":[{{"text":"事项描述","quote":"{persona_name}原话片段",'
        '"masked_text":"给外人看的无身份简述或空串",'
        '"deadline_at":"明确截止的ISO日期时间或空串",'
        '"deadline_quote":"原对话中明确给出截止范围的逐字片段或空串"}],'
        '"resolutions":[{"id":123,"action":"fulfilled|cancelled|progress","evidence":"依据说明",'
        '"tool_call_id":"本轮 successful 的 tool_call_id；本人确认时留空",'
        '"user_quote":"本人原话逐字片段；工具证据时留空",'
        '"deadline_at":"进展明确给出的 ISO 截止，否则省略",'
        '"deadline_quote":"对应本人原话，否则省略"}]}'
    )


def parse_aux_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


class _FulfillmentWriteError(RuntimeError):
    """The fulfillment event could not be saved with its commitment."""


def _structured_mentioned_author_ids(message: str, platform: str) -> frozenset[str]:
    """Read only transport account IDs explicitly encoded in a supported mention token."""
    text = str(message or "")
    platform = str(platform or "").strip().lower()
    patterns = {
        "qq": r"\[CQ:at,qq=(\d+)(?:,[^\]]*)?\]",
        "qqbot": r"\[CQ:at,qq=(\d+)(?:,[^\]]*)?\]",
        "discord": r"<@!?(\d+)>",
        "slack": r"<@([A-Z0-9]+)>",
    }
    pattern = patterns.get(platform)
    if pattern is None:
        return frozenset()
    return frozenset(re.findall(pattern, text))


class Commitments:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime
        self._sqlite = runtime.sqlite

    def _private_mask(self, value: str, *, owner: str, text: str, quote: str) -> str:
        scope = self._runtime
        identity = scope.memory_identity
        raw_identity = scope.config.get("memory_identity")
        aliases = (
            tuple(
                str(raw_identity.get(key) or "").strip()
                for key in ("user_id", "user_id_alt")
            )
            if isinstance(raw_identity, dict)
            else ()
        )
        return _safe_masked_text(
            value,
            owner_key=owner,
            text=text,
            source_quote=quote,
            partner_name=scope.settings.persona.partner_name,
            identity_tokens=(
                scope.owner_key,
                scope.daily_owner_key,
                identity.user_id,
                identity.user_id_alt,
                *aliases,
            ),
        )

    def _has_failure(self) -> bool:
        components = self._runtime.status_store.read().get("components")
        status = (
            components.get(COMMITMENT_STATUS_COMPONENT)
            if isinstance(components, dict)
            else None
        )
        return isinstance(status, dict) and status.get("ok") is False

    def _write_status(
        self, *, ok: bool, stage: str, error: str = "", pending: int | None = None
    ) -> None:
        self._runtime.status_store.write_maintenance(
            COMMITMENT_STATUS_COMPONENT,
            ok=ok,
            stage=stage,
            error=error,
            details={"pending": pending},
        )

    def _resolution_scope(
        self,
        owner_key: str,
        *,
        private_only: bool = False,
        conn: sqlite3.Connection | None = None,
    ) -> tuple[GroupGrant | None, tuple[str, ...]]:
        active, grant = self._runtime.group_access(conn)
        if active:
            return grant, grant.resolution_owners if grant and not private_only else ()
        return None, tuple(
            key
            for key in self._runtime.event_store.read_owner_keys_for(owner_key)
            if not is_group_owner(key)
        )

    def _pending_rows(self, scope: tuple[str, list[str]]) -> list[sqlite3.Row]:
        clause, params = scope
        return self._sqlite.fetchall(
            f"SELECT * FROM commitments WHERE status='pending' AND {clause} ORDER BY id",
            params,
        )

    def record_commitment(
        self,
        owner_key: str,
        text: str,
        *,
        source_quote: str = "",
        turn_id: str = "",
        now: datetime | str | int | float | None = None,
        masked_text: str = "",
        source_context: str = "",
        deadline_at: datetime | None = None,
        deadline_checked: bool = False,
    ) -> Optional[int]:
        """Record a personal future commitment for a trusted owner.

        Idempotent per source, not per words forever: retrying the same complete
        delivered turn returns its own row in any status, while a later
        independent turn that really promises the same words again records a new
        pending item. Migration sources keep deduping by owner and original
        words, so a carried-forward source neither duplicates nor revives a
        resolved row. A short identity-free ``masked_text`` from the same
        auxiliary model is kept for other people's view; anything unsafe falls
        back to the generic occupation. ``source_context`` is the canonical
        provenance JSON of that same turn; empty keeps the private call unchanged.

        A group turn files the promise under its one write owner and records that scene's own
        provenance; a private turn never files a group promise, and a switched-off group records
        nothing.
        """
        if not isinstance(owner_key, str) or not owner_key.strip():
            return None
        owner_key = owner_key.strip()

        if not isinstance(text, str) or not text.strip():
            return None
        text = text.strip()

        source_quote = str(source_quote or "").strip()
        turn_id = str(turn_id or "").strip()
        now_iso = _coerce_now(now).isoformat()
        with self._sqlite.transaction() as conn:
            active, grant = self._runtime.group_access()
            if active:
                if grant is None or not grant.write_owner:
                    return None
                owner_key = grant.write_owner
                processing = parse_source(source_context) or {}
                source_context = source_json(
                    {
                        **grant.source,
                        **{
                            key: processing.get(key) or ""
                            for key in PROCESSING_SOURCE_KEYS
                        },
                    }
                )
            elif is_group_owner(owner_key):
                return None
            masked = (
                self._private_mask(
                    masked_text, owner=owner_key, text=text, quote=source_quote
                )
                or DEFAULT_MASKED_OCCUPATION
            )
            existing = conn.execute(
                """SELECT COALESCE(
                    (SELECT id FROM commitments
                      WHERE owner_key=? AND ?<>'' AND source_quote=? AND (? OR turn_id=?) LIMIT 1),
                    (SELECT id FROM commitments
                      WHERE owner_key=? AND text=? AND status='pending' LIMIT 1)
                )""",
                (
                    owner_key,
                    source_quote,
                    source_quote,
                    turn_id.startswith("legacy_"),
                    turn_id,
                    owner_key,
                    text,
                ),
            ).fetchone()[0]
            if existing is not None:
                return int(existing)

            cursor = conn.execute(
                """
                INSERT INTO commitments (
                    owner_key, text, masked_text, source_quote, turn_id, status,
                    version, created_at, updated_at, source_context, deadline_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', 1, ?, ?, ?, ?)
                """,
                (
                    owner_key,
                    text,
                    masked,
                    source_quote,
                    turn_id,
                    now_iso,
                    now_iso,
                    str(source_context or ""),
                    deadline_at.isoformat()
                    if deadline_at
                    else ("" if deadline_checked else None),
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def render_pending_commitments(
        self,
        current_owner: str,
        *,
        authored_user_message: str = "",
        platform: str = "",
        is_maintainer: bool = False,
        group_grant: GroupGrant | None = None,
    ) -> str:
        """Render pending commitments: full for current_owner, generic masked for all others.

        Never expires over time. A private entry's SQL never reaches a ``group:`` promise, so
        it cannot even show the generic "someone else's promise" line for another scene; a
        group turn reads only its granted owners and shows them in full.
        """
        if not self._sqlite.is_open:
            return ""

        current_owner = str(current_owner or "").strip()
        group_active, grant = (
            (True, group_grant)
            if group_grant is not None
            else self._runtime.group_access()
        )
        read_owners = (
            set(self._runtime.event_store.read_owner_keys_for(current_owner))
            if current_owner
            else set()
        )
        if group_active:
            granted = grant.read_owners if grant else ()
            scope = owner_predicate(
                [key for key in granted if not current_owner or key in read_owners]
            )
        else:
            scope = (exclude_group_rows(), [])
        rows = self._pending_rows(scope)

        if not rows:
            return ""

        lines = []
        mentioned_author_ids = _structured_mentioned_author_ids(
            authored_user_message, platform
        )
        now = datetime.now().astimezone()
        for row in rows:
            row_owner = str(row["owner_key"] or "").strip()
            if group_active or row_owner in read_owners:
                text = str(row["text"] or "").strip()
                lines.append(text if text.startswith("- ") else f"- {text}")
            else:
                try:
                    updated_at = datetime.fromisoformat(str(row["updated_at"]))
                except ValueError:
                    continue
                stale = (
                    sleep_day_date(updated_at)
                    <= sleep_day_date(now) - PRIVATE_PROBE_ARCHIVE_AGE
                )
                if stale:
                    source = parse_source(row["source_context"]) or {}
                    author = str(source.get("author_id") or "").strip()
                    source_platform = str(source.get("platform") or "").strip().lower()
                    if not (
                        is_maintainer
                        and author
                        and source_platform == platform.lower()
                        and author in mentioned_author_ids
                    ):
                        continue
                safe = self._private_mask(
                    row["masked_text"],
                    owner=row_owner,
                    quote=str(row["source_quote"] or ""),
                    text=str(row["text"] or ""),
                )
                if safe and safe != DEFAULT_MASKED_OCCUPATION:
                    lines.append(f"- {DEFAULT_MASKED_OCCUPATION}（{safe}）")
                else:
                    lines.append(f"- {DEFAULT_MASKED_OCCUPATION}")

        if not lines:
            return ""
        return "[我答应过还没办完的事]\n" + "\n".join(lines)

    def private_probe_candidates(
        self, *, current_owner: str, now: datetime
    ) -> tuple[PrivateCue, ...]:
        _, owners = self._resolution_scope(current_owner, private_only=True)
        if not owners:
            return ()
        rows = self._pending_rows(owner_predicate(owners))
        cutoff = sleep_day_date(now) - PRIVATE_PROBE_AGE
        cues: list[PrivateCue] = []
        for row in rows:
            # Earlier databases remember the delivered probe even when its date is unknown.
            if "private_probe_turn" not in row.keys() or row["private_probe_turn"]:
                continue
            try:
                updated_at = datetime.fromisoformat(str(row["updated_at"]))
            except ValueError:
                continue
            if sleep_day_date(updated_at) <= cutoff:
                cues.append(
                    PrivateCue(
                        kind="commitment",
                        entry_id=int(row["id"]),
                        version=int(row["version"]),
                        owner_key=str(row["owner_key"]),
                        text=str(row["text"]),
                    )
                )
        return tuple(cues)

    def consume_private_probe(
        self,
        cue: PrivateCue,
        *,
        current_owner: str,
        turn_id: str,
        delivered_at: datetime,
    ) -> bool:
        if cue.kind != "commitment":
            return False
        with self._sqlite.transaction() as conn:
            _, owners = self._resolution_scope(current_owner, conn=conn)
            if cue.owner_key not in owners:
                return False
            row = conn.execute(
                "UPDATE commitments SET private_probe_turn=?, private_probe_at=? "
                "WHERE id=? AND owner_key=? AND version=? AND status='pending' "
                "AND private_probe_turn=''",
                (
                    turn_id,
                    delivered_at.isoformat(),
                    cue.entry_id,
                    cue.owner_key,
                    cue.version,
                ),
            )
            return row.rowcount == 1

    def archive_stale_commitments(self, *, owner_key: str, now: datetime) -> int:
        if not self._sqlite.is_open:
            return 0
        _, owners = self._resolution_scope(owner_key, private_only=True)
        if not owners:
            return 0
        archived = 0
        owner_filter = owner_predicate(owners)
        rows = self._pending_rows(owner_filter)
        for row in rows:
            try:
                updated_at = shanghai_datetime(
                    datetime.fromisoformat(str(row["updated_at"]))
                )
                probe_at = shanghai_datetime(
                    datetime.fromisoformat(str(row["private_probe_at"]))
                )
            except (ValueError, KeyError, TypeError):
                continue
            if (
                not row["private_probe_turn"]
                or sleep_day_date(updated_at) > sleep_day_date(now) - PRIVATE_PROBE_AGE
            ):
                continue
            if sleep_day_date(
                max(probe_at, updated_at) + PRIVATE_PROBE_ARCHIVE_AGE
            ) > sleep_day_date(now):
                continue
            deadline_raw = row["deadline_at"]
            if deadline_raw is None:
                # Migrated rows have no evidence that their original text lacks a deadline.
                continue
            if deadline_raw:
                try:
                    due_at = shanghai_datetime(
                        datetime.fromisoformat(str(deadline_raw))
                    )
                except ValueError:
                    continue
                if due_at > shanghai_datetime(now):
                    continue
            resolved, _ = self._resolve_pending(
                int(row["id"]),
                "archived_stale",
                "stale_after_private_probe",
                int(row["version"]),
                now_iso=now.isoformat(),
                owner_key=owner_key,
            )
            archived += int(resolved)
        return archived

    def group_delivery_candidates(self, group: GroupGrant) -> list[dict[str, Any]]:
        return self._delivery_candidates(
            tuple(
                owner for owner in group.resolution_owners if owner in group.read_owners
            )
        )

    def _delivery_candidates(self, owners: Sequence[str]) -> list[dict[str, Any]]:
        return [
            {
                "id": int(row["id"]),
                "text": str(row["text"]),
                "quote": str(row["source_quote"]),
                "version": int(row["version"]),
            }
            for row in self._pending_rows(owner_predicate(owners))
        ]

    def settle_delivered_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        owner_key: str,
        turn_id: str,
        tool_results: Sequence[Mapping[str, Any]],
        delivered_at: float | None = None,
        authored_user_message: str | None = None,
        require_pending: bool = False,
    ) -> CommitmentTurnResult:
        """Use this delivered turn to propose changes and apply them against current versions."""
        if not isinstance(owner_key, str) or not owner_key.strip():
            return CommitmentTurnResult(rejected=True)
        owner_key = owner_key.strip()
        if not self._sqlite.is_open:
            return CommitmentTurnResult(error="not_initialized")

        user_text = str(user_text or "").strip()
        assistant_text = str(assistant_text or "").strip()
        turn_id = str(turn_id or "").strip()

        # Older accounts of this person may still own the pending row.
        _, read_owners = self._resolution_scope(owner_key)
        if not read_owners:
            return CommitmentTurnResult(rejected=True)
        pending_items = self._delivery_candidates(read_owners)
        if require_pending and not pending_items:
            return CommitmentTurnResult()
        usable_tools, rejected_tools = _usable_tool_evidence(tool_results, turn_id)
        extracted, failure = self._call_commitments_llm(
            user_text=user_text,
            assistant_text=assistant_text,
            pending_items=pending_items,
            usable_tools=usable_tools,
            rejected_tools=rejected_tools,
        )
        if extracted is None:
            self._write_status(
                ok=False, stage=failure, error=failure, pending=len(pending_items)
            )
            logger.warning(
                "sanae_mem: commitments %s on delivered turn %s", failure, turn_id
            )
            return CommitmentTurnResult(error=failure)
        result = self._apply_commitment_updates(
            owner_key,
            turn_id,
            assistant_text=assistant_text,
            user_text=user_text,
            usable_by_ref={item["tool_call_id"]: item for item in usable_tools},
            rejected_by_ref={item["tool_call_id"]: item for item in rejected_tools},
            new_commitments=extracted.get("new_commitments") or (),
            resolutions=extracted.get("resolutions") or (),
            versions={item["id"]: item["version"] for item in pending_items},
            delivered_at=delivered_at,
            authored_user_message=authored_user_message,
        )
        if not result.error and not result.rejected and self._has_failure():
            self._write_status(ok=True, stage="settled")
        return result

    def _call_commitments_llm(
        self,
        *,
        user_text: str,
        assistant_text: str,
        pending_items: List[Dict[str, Any]],
        usable_tools: list[dict],
        rejected_tools: list[dict],
    ) -> tuple[Optional[Dict[str, Any]], str]:
        tools_str = (
            json.dumps(
                {"successful": usable_tools, "not_usable": rejected_tools},
                ensure_ascii=False,
            )
            if (usable_tools or rejected_tools)
            else "无"
        )
        pending_str = (
            json.dumps(pending_items, ensure_ascii=False) if pending_items else "无"
        )

        persona_name = (
            self._runtime.settings.persona.name.strip() or DEFAULT_PERSONA_NAME
        )
        system_prompt = commitment_system_prompt(persona_name)

        user_prompt = (
            f"【本轮用户消息（当前对话者原话）】\n{user_text}\n\n"
            f"【{persona_name}本轮送达的回复】\n{assistant_text}\n\n"
            f"【本轮工具证据】\n{tools_str}\n\n"
            f"【当前该用户名下尚未办完的待办承诺】\n{pending_str}\n"
        )

        raw = auxiliary.complete_simple(
            self._runtime.runtime_llm(),
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=600,
            timeout=25.0,
            failure_message="commitments auxiliary update failed",
        )
        if not raw:
            return None, "auxiliary_unavailable"
        parsed = parse_aux_json(raw if isinstance(raw, str) else raw.text)
        return parsed, "" if parsed is not None else "invalid_json"

    def _apply_commitment_updates(
        self,
        owner_key: str,
        turn_id: str,
        *,
        assistant_text: str,
        user_text: str,
        usable_by_ref: Mapping[str, dict],
        rejected_by_ref: Mapping[str, dict],
        new_commitments: Sequence[object],
        resolutions: Sequence[object],
        versions: Mapping[int, int],
        delivered_at: float | None,
        authored_user_message: str | None,
    ) -> CommitmentTurnResult:
        occurred_dt = _coerce_now(None)
        now_iso = occurred_dt.isoformat()
        progress_at = (
            _coerce_now(delivered_at).isoformat()
            if delivered_at is not None
            else now_iso
        )
        failure = ""
        had_rejected = False

        for res in resolutions:
            if not isinstance(res, Mapping):
                had_rejected = True
                continue
            cid, action = res.get("id"), res.get("action")
            if (
                not isinstance(cid, int)
                or cid not in versions
                or action not in ("fulfilled", "cancelled", "progress")
            ):
                had_rejected = True
                continue
            evidence = str(res.get("evidence") or "").strip()
            quote = str(res.get("user_quote") or evidence).strip()
            try:
                if action == "progress":
                    if authored_user_message is None:
                        continue
                    self._record_progress(
                        owner_key,
                        cid,
                        versions[cid],
                        progress_at,
                        res,
                        quote,
                        authored_user_message,
                    )
                    continue
                basis = _resolution_evidence(
                    cid,
                    action,
                    user_text,
                    quote,
                    str(res.get("tool_call_id") or "").strip(),
                    usable_by_ref,
                    rejected_by_ref,
                )
            except _RejectedProposal:
                had_rejected = True
                continue
            except sqlite3.Error as exc:
                logger.warning(
                    "sanae_mem: commitment progress write failed (%s)",
                    type(exc).__name__,
                )
                failure = failure or "resolve_failed"
                continue

            _, reason = self._resolve_pending(
                cid,
                action,
                basis,
                versions[cid],
                now_iso=now_iso,
                owner_key=owner_key,
            )
            if reason != "not_resolved":
                failure = failure or reason

        for nc in new_commitments:
            if not isinstance(nc, Mapping):
                had_rejected = True
                continue
            text = str(nc.get("text") or "").strip()
            quote = str(nc.get("quote") or "").strip()
            if not quote or quote not in assistant_text:
                logger.warning(
                    "sanae_mem: rejected commitment with fabricated or missing quote: %r",
                    quote,
                )
                had_rejected = True
                continue
            if not text:
                had_rejected = True
                continue
            try:
                deadline_at = _verified_deadline(nc, user_text + "\n" + assistant_text)
            except _RejectedProposal:
                had_rejected = True
                continue
            try:
                recorded_id = self.record_commitment(
                    owner_key,
                    text,
                    source_quote=quote,
                    turn_id=turn_id,
                    now=occurred_dt,
                    masked_text=str(nc.get("masked_text") or ""),
                    deadline_at=deadline_at,
                    deadline_checked="deadline_at" in nc and "deadline_quote" in nc,
                )
            except (sqlite3.Error, OSError) as exc:
                logger.error(
                    "sanae_mem: commitment record failed (%s)",
                    type(exc).__name__,
                )
                failure = failure or "record_failed"
                continue
            if recorded_id is None:
                had_rejected = True

        if failure:
            stage = {
                "archive_failed": "archive",
                "event_write_failed": "event",
                "record_failed": "record",
                "resolve_failed": "resolve",
            }[failure]
            self._write_status(ok=False, stage=stage, error=failure)
            return CommitmentTurnResult(error=failure, rejected=had_rejected)
        return CommitmentTurnResult(rejected=had_rejected)

    def _record_progress(
        self,
        owner_key: str,
        cid: int,
        version: int,
        progress_at: str,
        proposal: Mapping,
        quote: str,
        authored_message: str,
    ) -> None:
        if not quote or quote not in authored_message:
            raise _RejectedProposal
        deadline = _verified_deadline(proposal, authored_message)
        with self._sqlite.transaction() as conn:
            _, owners = self._resolution_scope(owner_key, conn=conn)
            owner_clause, owner_params = owner_predicate(owners)
            conn.execute(
                "UPDATE commitments SET updated_at=?, version=version+1, "
                "deadline_at=COALESCE(?, deadline_at) "
                "WHERE id=? AND version=? AND status='pending' "
                f"AND {owner_clause} AND julianday(updated_at)<julianday(?)",
                (
                    progress_at,
                    deadline.isoformat() if deadline else None,
                    cid,
                    version,
                    *owner_params,
                    progress_at,
                ),
            )

    def _resolve_pending(
        self,
        commitment_id: int,
        action: str,
        evidence: str,
        expected_version: int,
        *,
        now_iso: str,
        owner_key: str = "",
        fulfillment_source: Mapping[str, str] | None = None,
    ) -> tuple[bool, str]:
        column, archive_reason = {
            "fulfilled": ("fulfilled_at", "commitment_fulfilled"),
            "cancelled": ("cancelled_at", "commitment_cancelled"),
            "archived_stale": ("", "stale_after_private_probe"),
        }[action]
        timestamp_update = f", {column}=?" if column else ""
        post_commit: list[Callable[[], None]] = []
        try:
            # One writer owns both the version checked in SQLite and the archive append.
            with self._sqlite.transaction() as conn:
                grant, owners = self._resolution_scope(
                    owner_key, private_only=action == "archived_stale", conn=conn
                )
                owner_clause, params = owner_predicate(owners)
                row = conn.execute(
                    f"""SELECT * FROM commitments WHERE id=? AND version=?
                         AND status='pending' AND {owner_clause}""",
                    (commitment_id, expected_version, *params),
                ).fetchone()
                if row is None:
                    return False, "not_resolved"
                changed = conn.execute(
                    f"UPDATE commitments SET status=?, version=version+1, updated_at=?{timestamp_update}, "
                    "resolution_evidence=? WHERE id=? AND status='pending' AND owner_key=? AND version=?",
                    (
                        action,
                        now_iso,
                        *((now_iso,) if column else ()),
                        evidence,
                        commitment_id,
                        row["owner_key"],
                        row["version"],
                    ),
                )
                if changed.rowcount != 1:
                    return False, "not_resolved"
                if action == "fulfilled":
                    row_owner = str(row["owner_key"])
                    fulfillment_owner = (
                        row_owner
                        if not owner_key or is_group_owner(row_owner)
                        else owner_key
                    )
                    try:
                        event = self._record_fulfillment(
                            fulfillment_owner,
                            str(row["text"] or ""),
                            commitment_id,
                            grant=grant,
                            fulfillment_source=fulfillment_source,
                            defer_post_commit=post_commit,
                        )
                    except (OSError, sqlite3.Error) as exc:
                        raise _FulfillmentWriteError(type(exc).__name__) from exc
                    if event is None:
                        raise _FulfillmentWriteError("missing_event")
                entry = {
                    **dict(row),
                    "archived_at": datetime.now().astimezone().isoformat(),
                    "archive_reason": archive_reason,
                    "resolution": {
                        "action": action,
                        "evidence": str(evidence or "")[:200],
                    },
                }
                archive = (
                    self._runtime.home / "memory-archive" / COMMITMENT_ARCHIVE_NAME
                )
                _append_fsynced_jsonl(
                    archive, (json.dumps(entry, ensure_ascii=False, default=str),)
                )
        except _FulfillmentWriteError as exc:
            logger.warning(
                "sanae_mem: commitment %d fulfillment event failed (%s)",
                commitment_id,
                exc,
            )
            return False, "event_write_failed"
        except OSError as exc:
            if action == "archived_stale":
                raise
            logger.error(
                "sanae_mem: commitment %d archive failed; kept pending (%s)",
                commitment_id,
                type(exc).__name__,
            )
            return False, "archive_failed"
        except sqlite3.Error as exc:
            if not owner_key or action == "archived_stale":
                raise
            logger.error(
                "sanae_mem: commitment %d resolve failed (%s)",
                commitment_id,
                type(exc).__name__,
            )
            return False, "resolve_failed"
        for apply in post_commit:
            apply()
        return True, ""

    def _record_fulfillment(
        self,
        owner_key: str,
        text: str,
        commitment_id: int,
        *,
        grant: GroupGrant | None,
        fulfillment_source: Mapping[str, str] | None = None,
        defer_post_commit: list[Callable[[], None]],
    ) -> Optional[int]:
        from ..governance.source_context import SELF_SUBJECT, self_attribution

        scope_binding = self._runtime
        content = f"我已兑现此前答应的事：{text}"
        commitment_ref = f"commitment-fulfilled:{int(commitment_id)}"
        group_commitment = int(commitment_id) if is_group_owner(owner_key) else None
        if group_commitment is not None:
            if grant is None or owner_key not in grant.resolution_owners:
                return None
            source = dict(
                grant.source if fulfillment_source is None else fulfillment_source
            )
            if fulfillment_source is None:
                source["ref"] = commitment_ref
            source["commitment_id"] = str(group_commitment)
            subject = SELF_SUBJECT
            person = grant.person_key
            fact_subject = f"owner:{person}" if person else ""
            involved = json.dumps([person], ensure_ascii=False) if person else ""
            scope = json.dumps(
                {"kind": "group", "owner": owner_key},
                ensure_ascii=False,
                sort_keys=True,
            )
        else:
            subject, fact_subject, involved, scope = self_attribution(owner_key)
            source = {
                "kind": "self",
                "platform": scope_binding.platform,
                "visibility": "private",
                "certainty": "observed",
                "ref": commitment_ref,
            }
        return self._runtime.ingest.write_event(
            content,
            scope_binding.session_id,
            importance=0.6,
            owner_key=owner_key,
            source="explicit",
            source_context=source,
            experience_subject=subject,
            fact_subject=fact_subject,
            involved_owner_keys=involved,
            read_scope=scope,
            fulfillment_commitment_id=group_commitment,
            defer_post_commit=defer_post_commit,
        )

    def resolve_commitment_with_reason(
        self,
        commitment_id: int,
        action: str,
        evidence: str,
        expected_version: int,
        *,
        fulfillment_source: Mapping[str, str],
    ) -> tuple[bool, str]:
        """Settle the snapshot of a promise under the current group's resolution grant."""
        if not self._sqlite.is_open or action not in ("fulfilled", "cancelled"):
            return False, "not_resolved"
        resolved, reason = self._resolve_pending(
            commitment_id,
            action,
            evidence,
            expected_version,
            now_iso=datetime.now().astimezone().isoformat(),
            fulfillment_source=fulfillment_source,
        )
        if reason == "archive_failed":
            self._write_status(ok=False, stage="archive", error=reason)
        return resolved, reason
