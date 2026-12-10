from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from ..governance.group_scope import GroupGrant, exclude_group_rows, is_group_owner
from ..cognitive.state.contracts import PrivateCue
from ..governance.source_context import PROCESSING_SOURCE_KEYS, parse_source, source_json
from ..infra import auxiliary
from ..infra.clock import shanghai_datetime, sleep_day_date
from ..infra.defaults import DEFAULT_PERSONA_NAME
from ..storage.sqlite_facade import SqliteFacade

if TYPE_CHECKING:
    from ..governance.llm_guard import AuxiliaryModel
    from ..infra.status_store import StatusStore

logger = logging.getLogger(__name__)


DEFAULT_MASKED_OCCUPATION = "还答应了另一位朋友一件事待办"

COMMITMENT_STATUS_COMPONENT = "commitments"
COMMITMENT_ARCHIVE_NAME = "commitments-archived.jsonl"
PRIVATE_PROBE_AGE = timedelta(days=6)
PRIVATE_PROBE_ARCHIVE_AGE = timedelta(days=14)

_COMMITMENT_ARCHIVE_LOCKS_GUARD = threading.Lock()
_COMMITMENT_ARCHIVE_LOCKS: Dict[str, threading.Lock] = {}


def _archive_lock_key(archive_path: Path) -> str:
    raw = os.path.abspath(os.fspath(archive_path))
    if raw.startswith("\\\\?\\UNC\\"):
        raw = "\\\\" + raw[8:]
    elif raw.startswith("\\\\?\\"):
        raw = raw[4:]
    return os.path.normcase(os.path.normpath(raw))


def _commitment_archive_lock(archive_path: Path) -> threading.Lock:
    key = _archive_lock_key(archive_path)
    with _COMMITMENT_ARCHIVE_LOCKS_GUARD:
        lock = _COMMITMENT_ARCHIVE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _COMMITMENT_ARCHIVE_LOCKS[key] = lock
        return lock

_TOOL_TEXT_KEYS = ("content", "output", "result", "data", "message", "text")
_TOOL_FAILURE_STATES = frozenset({
    "error", "failed", "failure", "false", "denied", "timeout", "timed_out",
    "cancelled", "canceled", "aborted", "rejected", "unavailable", "blocked",
    "not_found", "no_results",
})
_TOOL_UNFINISHED_STATES = frozenset({
    "pending", "queued", "staged", "accepted", "running", "in_progress",
    "processing", "started", "submitted", "partial", "incomplete", "not_started",
    "waiting",
})
_TOOL_ERROR_PREFIXES = ("Error:", "Exception:", "Traceback", "Failed", "error:")
_RECEIPT_KEYS = frozenset({
    "ok", "success", "failed", "is_error", "error", "errors", "exception",
    "traceback", "status", "state", "message", "detail", "details", "code",
    "reason", "retryable", *_TOOL_TEXT_KEYS,
})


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


def _user_quote_evidence(user_text: str, user_quote: str) -> tuple:
    quote = re.sub(r"\s+", " ", str(user_quote or "")).strip()
    if not quote or not _quote_in_text(quote, user_text):
        return False, "quote_not_in_current_user_text"
    return True, ""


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


def _safe_masked_text(value: Any, *, owner_key: str, source_quote: str = "",
                      text: str = "", partner_name: str = "",
                      identity_tokens: Sequence[str] = ()) -> str:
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


def _is_receipt_dict(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and bool(value)
        and all(str(key) in _RECEIPT_KEYS for key in value)
    )


def _receipt_failure(receipt: Dict[str, Any]) -> str:
    if receipt.get("is_error") is True:
        return "is_error=true"
    if receipt.get("ok") is False:
        return "ok=false"
    if receipt.get("success") is False:
        return "success=false"
    if receipt.get("failed") is True:
        return "failed=true"
    for key in ("error", "errors", "exception", "traceback"):
        if receipt.get(key) not in (None, "", False, [], {}):
            return key
    for key in ("status", "state"):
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


def _tool_failure_reason(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        parsed = _embedded_json(text)
        if isinstance(parsed, dict):
            return _tool_failure_reason(parsed)
        return _error_text(text)

    if not isinstance(value, dict):
        return ""
    reason = _receipt_failure(value)
    if reason:
        return reason

    for key in _TOOL_TEXT_KEYS:
        if key not in value:
            continue
        child = value[key]
        if isinstance(child, str):
            text = child.strip()
            parsed = _embedded_json(text)
            if isinstance(parsed, dict):
                if not _is_receipt_dict(parsed):
                    continue
                reason = _receipt_failure(parsed)
            else:
                reason = _error_text(text)
            if reason:
                return f"{key}.{reason}"
        elif isinstance(child, dict) and _is_receipt_dict(child):
            reason = _receipt_failure(child)
            if reason:
                return f"{key}.{reason}"
    return ""


def _tool_receipt_fields(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    fields: Dict[str, Any] = {}
    for key in ("ok", "success", "status", "state", "is_error", "error"):
        if key not in value:
            continue
        item = value[key]
        if item in (None, ""):
            continue
        fields[key] = item[:120] if isinstance(item, str) else item
    return fields


def _tool_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in _TOOL_TEXT_KEYS:
            child = value.get(key)
            if isinstance(child, str) and child.strip():
                return child.strip()
            if isinstance(child, (dict, list)) and child:
                return json.dumps(child, ensure_ascii=False, default=str)
        body = {
            key: item for key, item in value.items()
            if key not in ("name", "tool_name", "tool_call_id", "call_id", "turn_id")
        }
        return json.dumps(body or value, ensure_ascii=False, default=str)
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, default=str)


def _usable_tool_evidence(tool_results: Sequence[object], turn_id: str) -> tuple:
    usable: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []
    for index, tr in enumerate(tool_results or ()):
        if isinstance(tr, dict):
            ref = str(tr.get("tool_call_id") or tr.get("call_id") or "").strip()
            name = str(tr.get("name") or tr.get("tool_name") or "").strip()
            stamp = str(tr.get("turn_id") or "").strip()
        else:
            ref = name = stamp = ""
        ref = ref or f"tool-{index}"

        reason = _tool_failure_reason(tr)
        if reason:
            rejected.append({"tool_call_id": ref, "name": name, "reason": reason})
            continue
        if stamp and turn_id and stamp != turn_id:
            rejected.append({
                "tool_call_id": ref, "name": name,
                "reason": f"stale_turn={stamp}",
            })
            continue
        text = _tool_text(tr)
        if not text:
            rejected.append({"tool_call_id": ref, "name": name, "reason": "empty"})
            continue
        usable.append({
            "tool_call_id": ref,
            "name": name,
            "receipt": _tool_receipt_fields(tr),
            "summary": text[:1200],
        })
    return usable, rejected


@dataclass(frozen=True)
class CommitmentContext:
    home: Path
    session_id: str
    platform: str
    partner_name: str
    persona_name: str
    identity_tokens: tuple[str, ...]


@dataclass(frozen=True)
class CommitmentGroup:
    active: bool
    grant: GroupGrant | None


@dataclass(frozen=True)
class CommitmentPrompt:
    system: str
    user: str


@dataclass(frozen=True)
class CommitmentTurnResult:
    error: str = ""
    rejected: bool = False


class FulfillmentWriter(Protocol):
    def __call__(
        self, text: str, session_id: str, *, importance: float, owner_key: str,
        source: str, source_context: Mapping[str, str], experience_subject: str,
        fact_subject: str, involved_owner_keys: str, read_scope: str,
        fulfillment_commitment_id: int | None = None,
        defer_post_commit: list[Callable[[], None]] | None = None,
    ) -> int | None: ...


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
    def __init__(
        self, sqlite: SqliteFacade, *,
        current_context: Callable[[], CommitmentContext],
        current_group: Callable[[], CommitmentGroup],
        read_owner_keys: Callable[[str], Sequence[str]],
        write_fulfillment: FulfillmentWriter,
        status: StatusStore,
        current_model: Callable[[], AuxiliaryModel | None],
    ) -> None:
        self._sqlite = sqlite
        self._current_context = current_context
        self._current_group = current_group
        self._read_owner_keys = read_owner_keys
        self._write_fulfillment = write_fulfillment
        self._status = status
        self._current_model = current_model

    def _has_failure(self) -> bool:
        components = self._status.read().get("components")
        status = components.get(COMMITMENT_STATUS_COMPONENT) if isinstance(components, dict) else None
        return isinstance(status, dict) and status.get("ok") is False

    def _write_status(self, *, ok: bool, stage: str, error: str = "", pending: int | None = None) -> None:
        self._status.write_maintenance(
            COMMITMENT_STATUS_COMPONENT, ok=ok, stage=stage, error=error, details={"pending": pending},
        )

    def _complete(self, prompt: CommitmentPrompt) -> str | None:
        llm = self._current_model()
        if llm is None:
            return None
        raw = auxiliary.complete_simple(
            llm, [{"role": "system", "content": prompt.system}, {"role": "user", "content": prompt.user}],
            temperature=0.0, max_tokens=600, timeout=25.0,
            failure_message="commitments auxiliary update failed",
        )
        return (raw if isinstance(raw, str) else raw.text) if raw else None

    @staticmethod
    def _commitment_owner_clause(owners: Tuple[str, ...], column: str = "owner_key") -> tuple[str, list[str]]:
        """``AND`` clause matching exactly these owners; no owner matches nothing at all."""
        if not owners:
            return ("0", [])
        if len(owners) == 1:
            return (f"{column}=?", [owners[0]])
        return (f"{column} IN ({','.join('?' for _ in owners)})", list(owners))

    def _commitment_resolution_owners(self, owner_key: str) -> Sequence[str]:
        group = self._current_group()
        if group.active:
            return group.grant.resolution_owners if group.grant is not None else ()
        return tuple(key for key in self._read_owner_keys(owner_key) if not is_group_owner(key))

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

        group = self._current_group()
        if group.active:
            grant = group.grant
            if grant is None or not grant.write_owner:
                return None
            owner_key = grant.write_owner
            # Only the live grant supplies scene facts. A delivery receipt can add processing metadata.
            source = dict(grant.source)
            provided = parse_source(source_context) or {}
            source.update({key: provided.get(key) or "" for key in PROCESSING_SOURCE_KEYS})
            source_context = source_json(source)
        elif is_group_owner(owner_key):
            return None

        source_quote = str(source_quote or "").strip()
        turn_id = str(turn_id or "").strip()
        now_iso = _coerce_now(now).isoformat()
        context = self._current_context()
        masked = _safe_masked_text(
            masked_text, owner_key=owner_key, source_quote=source_quote,
            text=text, partner_name=context.partner_name,
            identity_tokens=context.identity_tokens,
        ) or DEFAULT_MASKED_OCCUPATION

        with self._sqlite.transaction() as conn:
            if source_quote:
                if turn_id.startswith("legacy_"):
                    existing = conn.execute(
                        "SELECT id FROM commitments WHERE owner_key = ? AND source_quote = ? LIMIT 1",
                        (owner_key, source_quote),
                    ).fetchone()
                else:
                    existing = conn.execute(
                        "SELECT id FROM commitments WHERE owner_key = ? AND source_quote = ? "
                        "AND turn_id = ? LIMIT 1",
                        (owner_key, source_quote, turn_id),
                    ).fetchone()
                if existing is not None:
                    return int(existing["id"])

            existing_text = conn.execute(
                "SELECT id FROM commitments WHERE owner_key = ? AND text = ? AND status = 'pending' LIMIT 1",
                (owner_key, text),
            ).fetchone()
            if existing_text is not None:
                return int(existing_text["id"])

            cursor = conn.execute(
                """
                INSERT INTO commitments (
                    owner_key, text, masked_text, source_quote, turn_id, status,
                    version, created_at, updated_at, source_context, deadline_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', 1, ?, ?, ?, ?)
                """,
                (owner_key, text, masked, source_quote, turn_id, now_iso, now_iso,
                 str(source_context or ""),
                 deadline_at.isoformat() if deadline_at else ("" if deadline_checked else None)),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def render_pending_commitments(
        self, current_owner: str, *, authored_user_message: str = "", platform: str = "",
        is_maintainer: bool = False,
    ) -> str:
        """Render pending commitments: full for current_owner, generic masked for all others.

        Never expires over time. A private entry's SQL never reaches a ``group:`` promise, so
        it cannot even show the generic "someone else's promise" line for another scene; a
        group turn reads only its granted owners and shows them in full.
        """
        if not self._sqlite.is_open:
            return ""

        current_owner = str(current_owner or "").strip()
        query = ("SELECT id, owner_key, text, masked_text, source_quote, source_context, updated_at FROM commitments "
                 "WHERE status = 'pending'")
        params: List[Any] = []
        group = self._current_group()
        if group.active:
            granted = group.grant.read_owners if group.grant is not None else ()
            keys = ([key for key in self._read_owner_keys(current_owner) if key in granted]
                    if current_owner else list(granted))
            clause, clause_params = self._commitment_owner_clause(tuple(keys))
            query += " AND " + clause
            params.extend(clause_params)
        else:
            query += " AND " + exclude_group_rows()
        query += " ORDER BY id ASC"

        rows = self._sqlite.fetchall(query, params)

        if not rows:
            return ""

        read_owners = set(self._read_owner_keys(current_owner)) if current_owner else set()
        lines = []
        context = self._current_context()
        mentioned_author_ids = _structured_mentioned_author_ids(authored_user_message, platform)
        now = datetime.now().astimezone()
        for row in rows:
            if group.active:
                # Every row here already belongs to this scene's grant.
                t = str(row["text"] or "").strip()
                lines.append(t if t.startswith("- ") else f"- {t}")
                continue
            row_owner = str(row["owner_key"] or "").strip()
            if current_owner and row_owner in read_owners:
                t = str(row["text"] or "").strip()
                lines.append(t if t.startswith("- ") else f"- {t}")
            else:
                try:
                    updated_at = datetime.fromisoformat(str(row["updated_at"]))
                except ValueError:
                    continue
                stale = sleep_day_date(updated_at) <= sleep_day_date(now) - PRIVATE_PROBE_ARCHIVE_AGE
                if stale:
                    source = parse_source(row["source_context"]) or {}
                    author = str(source.get("author_id") or "").strip()
                    source_platform = str(source.get("platform") or "").strip().lower()
                    if not (
                        is_maintainer and author and source_platform == platform.lower()
                        and author in mentioned_author_ids
                    ):
                        continue
                safe = _safe_masked_text(
                    row["masked_text"], owner_key=row_owner,
                    source_quote=str(row["source_quote"] or ""),
                    text=str(row["text"] or ""), partner_name=context.partner_name,
                    identity_tokens=context.identity_tokens,
                )
                if safe and safe != DEFAULT_MASKED_OCCUPATION:
                    lines.append(f"- {DEFAULT_MASKED_OCCUPATION}（{safe}）")
                else:
                    lines.append(f"- {DEFAULT_MASKED_OCCUPATION}")

        if not lines:
            return ""
        return "[我答应过还没办完的事]\n" + "\n".join(lines)


    def private_probe_candidates(self, *, current_owner: str, now: datetime) -> tuple[PrivateCue, ...]:
        owners = self._commitment_resolution_owners(current_owner)
        if not owners or self._current_group().active:
            return ()
        clause, params = self._commitment_owner_clause(tuple(owners))
        rows = self._sqlite.fetchall(
            f"SELECT * FROM commitments WHERE status='pending' AND {clause} ORDER BY id",
            params,
        )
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
                cues.append(PrivateCue(
                    kind="commitment", entry_id=int(row["id"]), version=int(row["version"]),
                    owner_key=str(row["owner_key"]), text=str(row["text"]),
                ))
        return tuple(cues)

    def consume_private_probe(self, cue: PrivateCue, *, current_owner: str, turn_id: str,
                              delivered_at: datetime) -> bool:
        if cue.kind != "commitment" or cue.owner_key not in self._commitment_resolution_owners(current_owner):
            return False
        with self._sqlite.transaction() as conn:
            row = conn.execute(
                "UPDATE commitments SET private_probe_turn=?, private_probe_at=? "
                "WHERE id=? AND owner_key=? AND version=? AND status='pending' "
                "AND private_probe_turn=''",
                (turn_id, delivered_at.isoformat(), cue.entry_id, cue.owner_key, cue.version),
            )
            return row.rowcount == 1

    def archive_stale_commitments(self, *, owner_key: str, now: datetime) -> int:
        if not self._sqlite.is_open or self._current_group().active:
            return 0
        owners = tuple(key for key in self._read_owner_keys(owner_key) if not is_group_owner(key))
        if not owners:
            return 0
        clause, params = self._commitment_owner_clause(owners)
        archive_path = self._commitment_archive_path()
        archived = 0
        with _commitment_archive_lock(archive_path):
            rows = self._sqlite.fetchall(
                f"SELECT * FROM commitments WHERE status='pending' AND {clause} ORDER BY id", params,
            )
            for row in rows:
                try:
                    updated_at = shanghai_datetime(datetime.fromisoformat(str(row["updated_at"])))
                    probe_at = shanghai_datetime(datetime.fromisoformat(str(row["private_probe_at"])))
                except (ValueError, KeyError, TypeError):
                    continue
                if not row["private_probe_turn"] or sleep_day_date(updated_at) > sleep_day_date(now) - PRIVATE_PROBE_AGE:
                    continue
                if sleep_day_date(max(probe_at, updated_at) + PRIVATE_PROBE_ARCHIVE_AGE) > sleep_day_date(now):
                    continue
                deadline_raw = row["deadline_at"]
                if deadline_raw is None:
                    # Migrated rows have no evidence that their original text lacks a deadline.
                    continue
                if deadline_raw:
                    try:
                        due_at = shanghai_datetime(datetime.fromisoformat(str(deadline_raw)))
                    except ValueError:
                        continue
                    if due_at > shanghai_datetime(now):
                        continue
                if self._archive_stale_row(row, archive_path, now):
                    archived += 1
        return archived

    def _archive_stale_row(self, row: sqlite3.Row, archive_path: Path, now: datetime) -> bool:
        return self._archive_and_resolve(
            row, archive_path, action="archived_stale", evidence="stale_after_private_probe",
            now_iso=now.isoformat(),
        )

    def update_commitments_after_delivery(
        self,
        user_text: str,
        assistant_text: str,
        *,
        owner_key: str,
        turn_id: str,
        tool_results: Sequence[object] = (),
    ) -> bool:
        """Add or resolve commitments using this delivered turn only."""
        result = self.settle_delivered_turn(
            user_text, assistant_text, owner_key=owner_key, turn_id=turn_id,
            tool_results=tool_results,
        )
        return not result.error and not result.rejected

    def settle_delivered_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        owner_key: str,
        turn_id: str,
        tool_results: Sequence[object],
        delivered_at: float | None = None,
        authored_user_message: str | None = None,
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
        read_owners = self._commitment_resolution_owners(owner_key)
        if not read_owners:
            return CommitmentTurnResult(rejected=True)
        pending_rows = self._sqlite.fetchall(
            """
            SELECT id, text, source_quote, version
              FROM commitments
             WHERE owner_key IN (%s) AND status = 'pending'
             ORDER BY id ASC
            """ % ",".join("?" for _ in read_owners),
            tuple(read_owners),
        )
        pending_items = [
            {"id": int(r["id"]), "text": str(r["text"]), "quote": str(r["source_quote"]), "version": int(r["version"])}
            for r in pending_rows
        ]
        extracted, failure = self._call_commitments_llm(
            user_text=user_text, assistant_text=assistant_text,
            pending_items=pending_items, tool_results=tool_results, turn_id=turn_id,
        )
        if extracted is None:
            self._write_status(ok=False, stage=failure, error=failure, pending=len(pending_items))
            logger.warning("sanae_mem: commitments %s on delivered turn %s", failure, turn_id)
            return CommitmentTurnResult(error=failure)
        versions = tuple((int(row["id"]), int(row["version"])) for row in pending_rows)
        new_commitments = extracted.get("new_commitments") or ()
        resolutions = extracted.get("resolutions") or ()

        result = self._apply_commitment_updates(
            owner_key, turn_id, assistant_text=assistant_text, user_text=user_text,
            tool_results=tool_results, new_commitments=new_commitments, resolutions=resolutions,
            versions=versions,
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
        tool_results: Sequence[object],
        turn_id: str,
    ) -> tuple[Optional[Dict[str, Any]], str]:
        usable_tools, rejected_tools = _usable_tool_evidence(tool_results, turn_id)
        tools_str = json.dumps(
            {"successful": usable_tools, "not_usable": rejected_tools},
            ensure_ascii=False,
        ) if (usable_tools or rejected_tools) else "无"
        pending_str = json.dumps(pending_items, ensure_ascii=False) if pending_items else "无"

        persona_name = self._current_context().persona_name.strip() or DEFAULT_PERSONA_NAME
        system_prompt = commitment_system_prompt(persona_name)

        user_prompt = (
            f"【本轮用户消息（当前对话者原话）】\n{user_text}\n\n"
            f"【{persona_name}本轮送达的回复】\n{assistant_text}\n\n"
            f"【本轮工具证据】\n{tools_str}\n\n"
            f"【当前该用户名下尚未办完的待办承诺】\n{pending_str}\n"
        )

        raw = self._complete(CommitmentPrompt(system=system_prompt, user=user_prompt))
        if raw is None:
            return None, "auxiliary_unavailable"
        parsed = parse_aux_json(raw)
        return parsed, "" if parsed is not None else "invalid_json"

    def _apply_commitment_updates(
        self,
        owner_key: str,
        turn_id: str,
        *,
        assistant_text: str,
        user_text: str,
        tool_results: Sequence[object],
        new_commitments: Sequence[object],
        resolutions: Sequence[object],
        versions: tuple[tuple[int, int], ...],
        delivered_at: float | None = None,
        authored_user_message: str | None = None,
    ) -> CommitmentTurnResult:
        version_map = dict(versions)
        usable_tools, rejected_tools = _usable_tool_evidence(tool_results, turn_id)
        usable_by_ref = {item["tool_call_id"]: item for item in usable_tools}
        rejected_by_ref = {item["tool_call_id"]: item for item in rejected_tools}

        occurred_dt = _coerce_now(None)
        now_iso = occurred_dt.isoformat()
        progress_at = _coerce_now(delivered_at).isoformat() if delivered_at is not None else now_iso
        failure = ""
        had_rejected = False

        for res in resolutions:
            if not isinstance(res, Mapping):
                had_rejected = True
                continue
            cid = res.get("id")
            action = res.get("action")
            evidence = str(res.get("evidence") or "").strip()
            tool_ref = str(res.get("tool_call_id") or "").strip()
            user_quote = str(res.get("user_quote") or evidence).strip()
            if not isinstance(cid, int) or action not in ("fulfilled", "cancelled", "progress"):
                had_rejected = True
                continue
            expected_ver = version_map.get(cid)
            if expected_ver is None:
                had_rejected = True
                continue

            if action == "progress":
                if authored_user_message is None:
                    continue
                if not user_quote or user_quote not in authored_user_message:
                    had_rejected = True
                    continue
                deadline_raw = str(res.get("deadline_at") or "").strip()
                deadline_quote = str(res.get("deadline_quote") or "").strip()
                deadline_value: str | None = None
                if deadline_raw or deadline_quote:
                    if not deadline_raw or not deadline_quote or deadline_quote not in authored_user_message:
                        had_rejected = True
                        continue
                    try:
                        parsed_deadline = shanghai_datetime(datetime.fromisoformat(deadline_raw))
                    except ValueError:
                        had_rejected = True
                        continue
                    deadline_value = parsed_deadline.isoformat()
                owner_clause, owner_params = self._commitment_owner_clause(
                    tuple(self._commitment_resolution_owners(owner_key)))
                try:
                    with self._sqlite.transaction() as conn:
                        conn.execute(
                            "UPDATE commitments SET updated_at=?, version=version+1, "
                            "deadline_at=COALESCE(?, deadline_at) "
                            "WHERE id=? AND version=? AND status='pending' "
                            f"AND {owner_clause} AND julianday(updated_at)<julianday(?)",
                            (progress_at, deadline_value, cid, expected_ver, *owner_params, progress_at),
                        )
                except sqlite3.Error as exc:
                    logger.warning("sanae_mem: commitment progress write failed (%s)", type(exc).__name__)
                    failure = failure or "resolve_failed"
                continue

            valid_resolution = False
            verified_evidence = ""

            if action == "cancelled":
                quote_ok, quote_reason = _user_quote_evidence(
                    user_text, user_quote)
                if not quote_ok:
                    logger.warning(
                        "sanae_mem: rejected cancellation quote for %d (%s)",
                        cid, quote_reason)
                else:
                    valid_resolution = True
                    verified_evidence = f"user_cancellation:{user_quote[:120]}"

            elif action == "fulfilled":
                if tool_ref:
                    tool = usable_by_ref.get(tool_ref)
                    if tool is not None:
                        valid_resolution = True
                        verified_evidence = f"tool_result:{tool_ref}:{tool['summary'][:120]}"
                    else:
                        rejected = rejected_by_ref.get(tool_ref)
                        if rejected is not None:
                            logger.warning(
                                "sanae_mem: rejected fulfillment citing unusable tool result %s (%s) for %d",
                                tool_ref, rejected["reason"], cid)
                        else:
                            logger.warning(
                                "sanae_mem: rejected fulfillment citing unknown tool result %s for %d",
                                tool_ref, cid)

                if not valid_resolution and user_quote:
                    quote_ok, quote_reason = _user_quote_evidence(
                        user_text, user_quote)
                    if quote_ok:
                        valid_resolution = True
                        verified_evidence = f"user_confirmation:{user_quote[:120]}"
                    else:
                        logger.warning(
                            "sanae_mem: rejected fulfillment quote for %d (%s)",
                            cid, quote_reason)

                if not valid_resolution:
                    logger.warning("sanae_mem: rejected fulfillment without valid evidence for %d", cid)

            if not valid_resolution:
                had_rejected = True
                continue

            owner_clause, owner_params = self._commitment_owner_clause(
                tuple(self._commitment_resolution_owners(owner_key)))
            archive_path = self._commitment_archive_path()
            with _commitment_archive_lock(archive_path):
                row = self._sqlite.fetchone(
                    f"SELECT * FROM commitments WHERE id = ? AND status = 'pending' AND {owner_clause}",
                    (cid, *owner_params),
                )
                if row is None or int(row["version"]) != expected_ver:
                    continue
                try:
                    self._archive_and_resolve(
                        row, archive_path, action=action,
                        evidence=verified_evidence or evidence, now_iso=now_iso,
                        fulfillment_owner=owner_key,
                    )
                except _FulfillmentWriteError as exc:
                    logger.warning("sanae_mem: commitment %d fulfillment event failed (%s)", cid, exc)
                    failure = failure or "event_write_failed"
                except OSError as exc:
                    logger.error(
                        "sanae_mem: commitment %d archive failed; kept pending (%s)",
                        cid, type(exc).__name__)
                    failure = failure or "archive_failed"
                    continue
                except sqlite3.Error as exc:
                    logger.error(
                        "sanae_mem: commitment %d resolve failed (%s)",
                        cid, type(exc).__name__)
                    failure = failure or "resolve_failed"
                    continue

        for nc in new_commitments:
            if not isinstance(nc, Mapping):
                had_rejected = True
                continue
            text = str(nc.get("text") or "").strip()
            quote = str(nc.get("quote") or "").strip()
            deadline_raw = str(nc.get("deadline_at") or "").strip()
            deadline_quote = str(nc.get("deadline_quote") or "").strip()
            deadline_checked = "deadline_at" in nc and "deadline_quote" in nc
            if not quote or quote not in assistant_text:
                logger.warning("sanae_mem: rejected commitment with fabricated or missing quote: %r", quote)
                had_rejected = True
                continue
            if not text:
                had_rejected = True
                continue
            deadline_at = None
            if deadline_raw or deadline_quote:
                if (not deadline_raw or not deadline_quote
                        or deadline_quote not in (user_text + "\n" + assistant_text)):
                    had_rejected = True
                    continue
                try:
                    deadline_at = shanghai_datetime(datetime.fromisoformat(deadline_raw))
                except ValueError:
                    had_rejected = True
                    continue
            try:
                recorded_id = self.record_commitment(
                    owner_key, text, source_quote=quote, turn_id=turn_id,
                    now=occurred_dt, masked_text=str(nc.get("masked_text") or ""),
                    deadline_at=deadline_at,
                    deadline_checked=deadline_checked,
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
            stage = ("archive" if failure == "archive_failed"
                     else "event" if failure == "event_write_failed"
                     else "record" if failure == "record_failed"
                     else "resolve")
            self._write_status(ok=False, stage=stage, error=failure)
            return CommitmentTurnResult(error=failure, rejected=had_rejected)
        return CommitmentTurnResult(rejected=had_rejected)

    def _archive_and_resolve(
        self, row: sqlite3.Row, archive_path: Path, *, action: str, evidence: str, now_iso: str,
        fulfillment_owner: str = "", fulfillment_source: Mapping[str, str] | None = None,
    ) -> bool:
        from ..infra.atomic_io import _append_fsynced_jsonl

        column = {"fulfilled": "fulfilled_at", "cancelled": "cancelled_at"}.get(action)
        status = "archived_stale" if action == "archived_stale" else action
        timestamp_update = f", {column} = ?" if column else ""
        update_values = (status, now_iso, *((now_iso,) if column else ()), evidence,
                         row["id"], row["version"], row["owner_key"])
        post_commit: list[Callable[[], None]] = []
        with self._sqlite.transaction() as conn:
            cursor = conn.execute(
                f"""
                UPDATE commitments
                   SET status = ?, version = version + 1, updated_at = ?{timestamp_update},
                       resolution_evidence = ?
                 WHERE id = ? AND version = ? AND status = 'pending' AND owner_key = ?
                """,
                update_values,
            )
            if not cursor.rowcount:
                return False
            if action == "fulfilled" and fulfillment_owner:
                row_owner = str(row["owner_key"])
                try:
                    event_id = self.record_fulfillment_event(
                        row_owner if is_group_owner(row_owner) else fulfillment_owner,
                        str(row["text"] or ""), int(row["id"]),
                        fulfillment_source=fulfillment_source, defer_post_commit=post_commit,
                    )
                except (OSError, sqlite3.Error) as exc:
                    raise _FulfillmentWriteError(type(exc).__name__) from exc
                if event_id is None:
                    raise _FulfillmentWriteError("missing_event")
            reason = ("stale_after_private_probe" if action == "archived_stale" else
                      "commitment_cancelled" if action == "cancelled" else "commitment_fulfilled")
            entry = {
                **dict(row),
                "archived_at": datetime.now().astimezone().isoformat(),
                "archive_reason": reason,
                "resolution": {"action": action, "evidence": str(evidence or "")[:200]},
            }
            _append_fsynced_jsonl(archive_path, (json.dumps(entry, ensure_ascii=False, default=str),))
        for action_after_commit in post_commit:
            action_after_commit()
        return True

    def _commitment_archive_path(self) -> Path:
        return self._current_context().home / "memory-archive" / COMMITMENT_ARCHIVE_NAME

    def record_fulfillment_event(
        self, owner_key: str, text: str, commitment_id: int, *,
        fulfillment_source: Mapping[str, str] | None = None,
        defer_post_commit: list[Callable[[], None]] | None = None,
    ) -> Optional[int]:
        from ..governance.source_context import SELF_SUBJECT, self_attribution

        context = self._current_context()
        content = f"我已兑现此前答应的事：{text}"
        if is_group_owner(owner_key):
            # A group promise's completion belongs to that scene's own events row; it is never
            # filed as a private "self" event. The row keeps the promise's own owner: an
            # inherited thread closes the exact promise it filed while its audience was
            # ``unknown`` and records the completion under that same exact owner, so nothing is
            # pushed into the shared parent row. A narrow thread's parent promise is not in its
            # resolution owners and writes nothing here.
            grant = self._current_group().grant
            owner = str(owner_key)
            if grant is None or owner not in grant.resolution_owners:
                return None
            source = dict(grant.source if fulfillment_source is None else fulfillment_source)
            if fulfillment_source is None:
                source["ref"] = f"commitment-fulfilled:{int(commitment_id)}"
            source["commitment_id"] = str(int(commitment_id))
            involved = (json.dumps([grant.person_key], ensure_ascii=False)
                        if grant.person_key else "")
            return self._write_fulfillment(
                content, context.session_id,
                importance=0.6, owner_key=owner, source="explicit",
                source_context=source,
                experience_subject=SELF_SUBJECT,
                fact_subject=f"owner:{grant.person_key}" if grant.person_key else "",
                involved_owner_keys=involved,
                read_scope=json.dumps({"kind": "group", "owner": owner},
                                      ensure_ascii=False, sort_keys=True),
                fulfillment_commitment_id=int(commitment_id),
                defer_post_commit=defer_post_commit,
            )
        subject, fact_subject, involved, scope = self_attribution(owner_key)
        return self._write_fulfillment(
            content, context.session_id,
            importance=0.6, owner_key=owner_key, source="explicit",
            source_context={
                "kind": "self",
                "platform": context.platform,
                "visibility": "private",
                "certainty": "observed",
                "ref": f"commitment-fulfilled:{int(commitment_id)}",
            },
            experience_subject=subject, fact_subject=fact_subject,
            involved_owner_keys=involved, read_scope=scope,
            defer_post_commit=defer_post_commit,
        )

    def list_commitments(
        self,
        owner_key: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List promises this call may see.

        A group turn is limited to the owners its current grant allows (an explicit owner never
        widens it); a private entry's SQL never includes a ``group:`` promise at all.
        """
        if not self._sqlite.is_open:
            return []
        query = "SELECT * FROM commitments WHERE 1=1"
        params: List[Any] = []
        group = self._current_group()
        if group.active:
            granted = group.grant.read_owners if group.grant is not None else ()
            keys = [key for key in self._read_owner_keys(owner_key) if key in granted] \
                if owner_key else list(granted)
            clause, clause_params = self._commitment_owner_clause(tuple(keys))
            query += " AND " + clause
            params.extend(clause_params)
            owner_key = None
        else:
            query += " AND " + exclude_group_rows()
        if owner_key:
            # The bound person's older accounts keep their rows; the reader may see them.
            keys = self._read_owner_keys(owner_key)
            if len(keys) > 1:
                query += " AND owner_key IN (%s)" % ",".join("?" for _ in keys)
                params.extend(keys)
            else:
                query += " AND owner_key = ?"
                params.append(keys[0] if keys else owner_key.strip())
        if status:
            query += " AND status = ?"
            params.append(status.strip())
        query += " ORDER BY id ASC"

        rows = self._sqlite.fetchall(query, params)
        return [dict(r) for r in rows]

    def resolve_commitment_with_reason(
        self,
        commitment_id: int,
        action: str,
        evidence: str = "",
        expected_version: Optional[int] = None,
        *, fulfillment_source: Mapping[str, str] | None = None,
    ) -> Tuple[bool, str]:
        """Resolve a commitment explicitly with CAS, returning ``(resolved, reason)``.

        In a group turn only the owners the live grant derives for resolution may be resolved
        with CAS (an inherited thread may close the exact promise it wrote while its audience was
        ``unknown``; a narrow thread never closes the parent's shared promise). A private entry
        never resolves a group promise.
        """
        if not self._sqlite.is_open or action not in ("fulfilled", "cancelled"):
            return False, "not_resolved"
        group = self._current_group()
        if group.active:
            owners = group.grant.resolution_owners if group.grant is not None else ()
            owner_clause, owner_params = self._commitment_owner_clause(owners)
        else:
            owner_clause, owner_params = exclude_group_rows(), []
        now_iso = datetime.now().astimezone().isoformat()
        archive_path = self._commitment_archive_path()
        with _commitment_archive_lock(archive_path):
            row = self._sqlite.fetchone(
                f"SELECT * FROM commitments WHERE id = ? AND {owner_clause}",
                (commitment_id, *owner_params),
            )
            if row is None or row["status"] != "pending":
                return False, "not_resolved"
            cur_ver = int(row["version"])
            if expected_version is not None and cur_ver != expected_version:
                return False, "not_resolved"

            try:
                resolved = self._archive_and_resolve(
                    row, archive_path, action=action, evidence=evidence, now_iso=now_iso,
                    fulfillment_owner=str(row["owner_key"]) if fulfillment_source is not None else "",
                    fulfillment_source=fulfillment_source,
                )
            except _FulfillmentWriteError as exc:
                logger.warning("sanae_mem: commitment %d fulfillment event failed (%s)", commitment_id, exc)
                return False, "event_write_failed"
            except OSError as exc:
                logger.error(
                    "sanae_mem: commitment %d archive failed; kept pending (%s)",
                    commitment_id, type(exc).__name__)
                self._write_status(ok=False, stage="archive", error="archive_failed")
                return False, "archive_failed"

            return resolved, "" if resolved else "not_resolved"

    def resolve_commitment(
        self,
        commitment_id: int,
        action: str,
        evidence: str = "",
        expected_version: Optional[int] = None,
    ) -> bool:
        """Resolve a commitment explicitly with CAS."""
        resolved, _ = self.resolve_commitment_with_reason(
            commitment_id,
            action,
            evidence=evidence,
            expected_version=expected_version,
        )
        return resolved
