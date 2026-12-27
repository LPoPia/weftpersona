from __future__ import annotations

import logging
import re
import sqlite3
from concurrent.futures import Future, wait
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from ..governance.association_state import AssociationHookRequest, recalled_event_ids
from ..governance.memory_evidence import strip_inbound_quote_headers
from ..governance.read_gate import RecallQuery
from ..infra.auxiliary import TextReply
from ..infra.decision_client import DecisionEngine
from ..infra.event_fields import _without_known_meme_notes
from ..infra.host_bridge import spawn_context_thread
from ..infra.status_store import report_component_failure
from ..infra.textutil import _EXPLICIT_INJECT_MIN_SEMANTIC, _tokens
from . import association_recall as _recall
from .daily_inputs import BLOCK_MARKER
from .state.turn_snapshot import snapshot_scope_matches

if TYPE_CHECKING:
    from ..governance.turn_authority import TurnAuthority
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)
_HOT_ASSOCIATION_SECONDS = 3.0

_FACE_TAG_RE = re.compile(r"<faceType\s*=[^<>]*>", re.IGNORECASE)
_IMAGE_ATTACHED_RE = re.compile(r"\[Image attached(?: at)?:[^\n\]]*\]", re.IGNORECASE)
_QUOTED_INLINE_RE = re.compile(r"\[Quoted message;[^\n\]]*\]:?", re.IGNORECASE)
_ATTACHMENT_NOTE_RE = re.compile(
    r"\[(?:voice message could not be transcribed automatically[^\n\]]*"
    r"|The user sent (?:(?:a|an) )?(?:voice message|audio file attachment|video attachment|text document|document)[^\n\]]*)\]",
    re.IGNORECASE,
)
_HOST_TIME_PREFIX_RE = re.compile(
    r"^\s*\[(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[^\]\r\n]{0,80}|时间：[^\]\r\n]*)\]\s*",
    re.IGNORECASE,
)
_TRIVIAL_PUNCT_RE = re.compile(r"[\s，。！？!?、~～.…,;:；：\"'“”‘’()（）\[\]{}…—\-]+")
_EXTRA_TRIVIAL_MESSAGES = frozenset(
    {
        "你好",
        "你好呀",
        "你好啊",
        "您好",
        "嗨",
        "嗨呀",
        "哈喽",
        "哈罗",
        "在吗",
        "在不在",
        "早",
        "早啊",
        "早安",
        "早上好",
        "午安",
        "中午好",
        "下午好",
        "晚上好",
        "晚安",
        "晚安啦",
        "晚安呀",
        "晚安哦",
        "拜拜",
        "再见",
        "回见",
        "嗯",
        "嗯嗯",
        "嗯呐",
        "嗯呢",
        "嗯啊",
        "哦",
        "哦哦",
        "噢",
        "噢噢",
        "啊",
        "啊啊",
        "好",
        "好的",
        "好哒",
        "好呀",
        "好啊",
        "好哦",
        "行",
        "行吧",
        "可以",
        "收到",
        "谢谢",
        "谢谢你",
        "多谢",
        "不客气",
        "没事",
        "没关系",
        "哈哈",
        "哈哈哈",
        "嘿嘿",
        "嘻嘻",
        "呵呵",
        "hi",
        "hey",
        "hello",
        "yo",
        "ok",
        "okay",
        "bye",
        "gn",
        "gm",
        "thanks",
        "thx",
        "lol",
        "haha",
        "hehe",
    }
)
_INTERJECTION_CHARS = frozenset("哈嗯哦啊嘿嘻呵呀哇噢诶欸呃唔哼唉")


class AssociationLlm(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        task: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        purpose: str | None = None,
    ) -> TextReply: ...


@dataclass(frozen=True)
class AssociationTurn:
    access: TurnAuthority
    daily_owner_key: str
    daily_owner_platform: str
    inject_max_chars: int
    llm: AssociationLlm | None
    decision_engine: DecisionEngine | None
    decision_confidence_floor: float


class HistoryMessage(TypedDict):
    role: str
    content: str


def strip_platform_tags(text: str) -> str:
    """Strip platform attachment, emoji XML, and quoted-header markers before recall."""
    value = _HOST_TIME_PREFIX_RE.sub("", str(text or ""))
    value = str(_without_known_meme_notes(value))
    value = strip_inbound_quote_headers(value)
    value = str(_without_known_meme_notes(value))
    value = _FACE_TAG_RE.sub(" ", value)
    value = _IMAGE_ATTACHED_RE.sub(" ", value)
    value = _ATTACHMENT_NOTE_RE.sub(" ", value)
    value = _QUOTED_INLINE_RE.sub(" ", value)
    stripped = value.lstrip("\r\n")
    if stripped.startswith(("[Quoted message", "[Replying to", "[Triggering message")):
        value = strip_inbound_quote_headers(stripped)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in value.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _is_trivial_message(query: str, intent: RecallQuery) -> bool:
    if not query or intent.exact_trivial:
        return True
    normalized = _TRIVIAL_PUNCT_RE.sub("", query).lower()
    if not normalized:
        return True
    if not any(ch.isalnum() for ch in normalized):
        return True
    if normalized in _EXTRA_TRIVIAL_MESSAGES:
        return True
    if len(set(normalized)) == 1 and normalized[0] in _INTERJECTION_CHARS:
        return True
    return False


def _message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    if str(message.get("role") or "") not in {"user", "assistant"}:
        return ""
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "input_text"}
        )
    text = strip_platform_tags(_strip_injected_text(str(content or "").strip()))
    return text[:400]


def _history_messages(
    conversation_history: list[Any] | None,
    *,
    current_message: str = "",
) -> list[HistoryMessage]:
    current_norm = current_message[:400]
    dropped_current_tail = False
    messages: list[HistoryMessage] = []
    for message in reversed(list(conversation_history or [])):
        text = _message_text(message)
        if not text:
            continue
        role = str(message.get("role") or "")
        if not dropped_current_tail and current_norm:
            dropped_current_tail = True
            if role == "user" and text == current_norm:
                continue
        messages.append({"role": role, "content": text})
        if len(messages) >= 6:
            break
    messages.reverse()
    return messages


def _strip_injected_text(text: str) -> str:
    text = re.sub(r"\[Source provenance:[^\]]*\]", "", text)
    block_markers = ("## 小事记忆", "## 上次聊到的", "## 情境联想", BLOCK_MARKER)
    kept = []
    in_block = False
    for line in text.splitlines():
        stripped = line.strip()
        if any(stripped.startswith(marker) for marker in block_markers):
            in_block = True
            continue
        if in_block:
            if not stripped:
                in_block = False
            continue
        if stripped.startswith(
            (
                "- 〔我记着的",
                "- [Source provenance",
                "· 约束：",
                "· 今日：",
                "· 未结：",
                "· 待追问",
            )
        ):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


class Association:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    def associate_current_turn(
        self,
        query: str | RecallQuery,
        *,
        access: TurnAuthority,
        conversation_history: list[Any] | None = None,
        max_chars: int | None = None,
        gap_continuation: bool = False,
        hook_request: AssociationHookRequest | None = None,
        via: str = "",
    ) -> dict:
        runtime = self._runtime
        state = runtime.association_state
        scope = access.scope
        with state.lock:
            revision = state.revision
            turn = AssociationTurn(
                access=access,
                daily_owner_key=runtime.daily_owner_key,
                daily_owner_platform=runtime.memory_identity.platform
                if runtime.daily_owner_key
                else "",
                inject_max_chars=runtime.settings.inject_max_chars,
                llm=runtime.runtime_llm(),
                decision_engine=runtime.decision_engine,
                decision_confidence_floor=runtime.decision_confidence_floor,
            )
        if not runtime.sqlite.is_open:
            return self._association_unavailable()
        if not state.try_start_hot(revision, hook_request):
            result = self._association_unavailable("worker_busy")
        else:
            deadline = monotonic() + _HOT_ASSOCIATION_SECONDS
            future: Future[dict] = Future()
            intent = RecallQuery.from_text(query) if isinstance(query, str) else query
            stripped_current = strip_platform_tags(intent.text)
            if stripped_current != intent.text:
                intent = RecallQuery.from_text(stripped_current)
            history = _history_messages(
                conversation_history, current_message=stripped_current
            )

            def read() -> None:
                try:
                    try:
                        if monotonic() >= deadline or not state.request_current(
                            revision, hook_request
                        ):
                            result = self._association_unavailable()
                        else:
                            with runtime.sqlite.thread_readonly(deadline=deadline):
                                result = self._associate_context(
                                    intent,
                                    turn=turn,
                                    history=history,
                                    has_conversation=bool(history),
                                    max_chars=max_chars,
                                    gap_continuation=gap_continuation,
                                    deadline=deadline,
                                )
                    finally:
                        state.finish_hot_worker()
                except BaseException as exc:
                    if not isinstance(exc, Exception):
                        raise
                    future.set_exception(exc)
                else:
                    future.set_result(result)

            try:
                spawn_context_thread(read, name="sanae-association").start()
            except RuntimeError:
                state.finish_hot_worker()
                result = self._association_unavailable("worker_start_failed")
            else:
                result = self._association_unavailable("timeout")
                try:
                    if (
                        wait((future,), timeout=max(0.0, deadline - monotonic())).done
                        and monotonic() < deadline
                    ):
                        result = future.result()
                except (OSError, sqlite3.Error) as exc:
                    if not (
                        isinstance(exc, sqlite3.OperationalError)
                        and "interrupted" in str(exc).lower()
                        and monotonic() >= deadline
                    ):
                        result = self._association_unavailable(type(exc).__name__)

        if result["context"]:
            live = runtime.turn_authority(scope.session_id, turn_id=scope.turn_id)
            if (
                not live.allowed_tools
                or live.public_interaction != access.public_interaction
                or not snapshot_scope_matches(scope, live.scope)
            ):
                result = self._association_unavailable()
            elif via:
                result["via"] = via
        if not state.store_recall(result, revision, hook_request):
            return self._association_unavailable()
        if error := result.get("error"):
            logger.warning("sanae_mem: association skipped (%s)", error)
            report_component_failure(
                scope.data_dir,
                "association",
                stage="recall",
                error=error,
                session_id=scope.session_id,
            )
        return result

    @staticmethod
    def _association_empty() -> dict:
        return {"status": "empty", "context": "", "event_ids": (), "count": 0}

    @staticmethod
    def _association_unavailable(error: str = "") -> dict:
        return {
            "status": "unavailable",
            "context": "",
            "event_ids": (),
            "count": 0,
            "error": error,
        }

    def _associate_context(
        self,
        intent: RecallQuery,
        *,
        turn: AssociationTurn,
        history: list[HistoryMessage],
        has_conversation: bool,
        max_chars: int | None,
        gap_continuation: bool,
        deadline: float,
    ) -> dict:
        query = strip_platform_tags(intent.text)
        if query != intent.text:
            intent = RecallQuery.from_text(query)
        if not query or self._runtime.shadow_enabled():
            return self._association_empty()
        if not self._runtime.sqlite.is_open:
            return self._association_unavailable()

        public = turn.access.public_interaction
        if public:
            if intent.trivial or intent.busy:
                return self._association_empty()
            items = self._public_candidates(query, access=turn.access)
            review_purpose = (
                "public"
                if any(not item.get("verified_same_event") for item in items)
                else ""
            )
            if not items:
                return self._association_empty()
            if review_purpose and (
                turn.llm is not None or turn.decision_engine is not None
            ):
                reviewed = _recall.aux_review(
                    items,
                    query,
                    [],
                    llm=turn.llm,
                    purpose=review_purpose,
                    deadline=deadline,
                    decision_engine=turn.decision_engine,
                    confidence_floor=turn.decision_confidence_floor,
                    data_dir=turn.access.scope.data_dir,
                )
                if reviewed is None:
                    return self._association_unavailable("review_unavailable")
                items = reviewed
            elif turn.llm is None:
                items = [_recall.conservative_item(item) for item in items]
        else:
            explicit = intent.explicit
            if not explicit and (
                intent.busy
                or _is_trivial_message(query, intent)
                or (intent.trivial and not has_conversation)
            ):
                return self._association_empty()
            gap_flag = gap_continuation and not explicit
            recent_texts = [
                msg["content"][:200].strip()
                for msg in history[-4:]
                if msg["content"].strip()
            ]
            expanded_query = (
                f"{query}\n" + "\n".join(recent_texts) if recent_texts else ""
            )
            primary_items = _recall.retrieve(
                query,
                runtime=self._runtime,
                turn=turn,
                gap_continuation=gap_flag,
                explicit_history=explicit,
                limit=10,
            )
            if expanded_query:
                secondary_items = _recall.retrieve(
                    expanded_query,
                    runtime=self._runtime,
                    turn=turn,
                    gap_continuation=gap_flag,
                    explicit_history=explicit,
                    limit=10,
                )
                items = _recall.interleave_candidates(
                    primary_items, secondary_items, limit=10
                )
            else:
                items = primary_items[:10]
            if not items:
                return self._association_empty()
            max_keep = 1 if gap_flag else 3
            if turn.llm is not None:
                items = _recall.triage_candidates(
                    items,
                    query,
                    history[-6:],
                    llm=turn.llm,
                    deadline=deadline,
                    data_dir=turn.access.scope.data_dir,
                    session_id=turn.access.scope.session_id,
                    max_keep=max_keep,
                )
            else:
                items = items[:max_keep]

        if not items:
            return self._association_empty()
        context, selected = _recall.render_association(
            items,
            max_chars=max_chars,
            gap=gap_continuation and not public,
            public=public,
            inject_max_chars=turn.inject_max_chars,
            owner_key=turn.access.write_owner,
            read_owners=() if public else turn.access.read_owners,
        )
        if not selected or not context:
            return self._association_empty()
        return {
            "status": "ok",
            "context": context,
            "event_ids": () if public else recalled_event_ids(selected),
            "count": len(selected),
        }

    def _public_candidates(self, query: str, *, access: TurnAuthority) -> list[dict]:
        rows = self._runtime.event_store.public_search(
            {"query": query, "top_k": 10}, access=access
        )
        query_tokens = set(_tokens(query))
        query_bvids = set(re.findall(r"BV[0-9A-Za-z]{10}", query))
        items: list[dict] = []
        for row in rows:
            excerpt = str(row.get("excerpt") or "")
            if not excerpt:
                continue
            source = row["source"]
            ref_bvids = set(
                re.findall(r"BV[0-9A-Za-z]{10}", str(source.get("ref") or ""))
            )
            exact_video = bool(query_bvids & ref_bvids)
            overlap = len(query_tokens & set(_tokens(excerpt)))
            semantic = float(row.get("_semantic") or 0.0)
            real = bool(row.get("_embedding_real"))
            if (
                not exact_video
                and overlap < 2
                and not (real and semantic >= _EXPLICIT_INJECT_MIN_SEMANTIC)
            ):
                continue
            relationship = "same_event" if exact_video else "related"
            items.append(
                {
                    "id": int(row["id"]),
                    "created_at": str(row.get("created_at") or ""),
                    "source_context": source,
                    "relationship": relationship,
                    "state": "unknown",
                    "raw": excerpt,
                    "occurrences": [],
                    "verified_same_event": exact_video,
                }
            )
            if len(items) >= 3:
                break
        return items
