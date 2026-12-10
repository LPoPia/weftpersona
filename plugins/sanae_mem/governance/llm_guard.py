from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from typing import Any, Callable, Mapping, Optional, Protocol

from ..infra import auxiliary
from ..infra.textutil import _noise_shape
from ..infra.status_store import StatusScope
from ..storage.candidates import parse_candidate_result, parse_user_demote_result
from .memory_evidence import UserEvidence

logger = logging.getLogger(__name__)

class _AuxiliaryReply(Protocol):
    @property
    def text(self) -> str: ...


class AuxiliaryModel(Protocol):
    def complete(
        self, messages: list[dict[str, str]], /, *, task: str, temperature: float,
        max_tokens: int, timeout: float, purpose: str,
    ) -> _AuxiliaryReply | str | None: ...


class _GuardPersona(Protocol):
    @property
    def persona_name(self) -> str: ...

    @property
    def partner_name(self) -> str: ...

    @property
    def partner_role(self) -> str: ...

    @property
    def partner_pronoun(self) -> str: ...


class LlmGuardScope(StatusScope, Protocol):
    @property
    def settings(self) -> _GuardPersona: ...

    @property
    def daily_profile_key(self) -> str: ...

    @property
    def platform(self) -> str: ...

    @property
    def agent_context(self) -> str: ...

    def authorized_personal_cron_owner(self, session_id: str) -> str: ...
    def write_owner(self) -> str: ...
    def apply_private_identity(self) -> None: ...


@dataclass(frozen=True)
class LlmGuard:
    """Review resident writes using the current turn's model and write authority."""

    scope: LlmGuardScope
    current_llm: Callable[[], AuxiliaryModel | None]
    candidate_text: Callable[[str], str]

    _CANDIDATE_SYSTEM = (
        "把候选内容概括成一条不超过120个中文字符的事件式记忆，并判断它是否值得进长期常驻档。"
        "只输出一个 JSON 对象，不要解释、不要代码块："
        '{"summary": "…", "duty": "user|memory|none", '
        '"source_kind": "user_affirmed|event_promotion|user_statement|unknown", '
        '"long_term": true|false, "covered_by": "已被哪条常驻内容覆盖（没有就空串）", '
        '"significance": "一句话说明客观依据"}。'
        "规则：duty=user 只给由对方本人私聊原话直接支撑的「真实长期事实、稳定个人喜好、重要阶段近况或固定协作习惯」；"
        "duty=memory 只给「跨时段沉淀的关系里程碑或重要共同经历」；"
        "凡属一时争执气话、反讽玩笑、当下临时生理或单餐作息状态、单次偶发琐事、假设语境、未确认推断、"
        "虚拟与现实身份免责表述、心理咨询式容器套话、沟通规矩教训或系统运维机制 ⇒ 一律判 duty=none 且 long_term=false、covered_by=\"\"。"
        "涉及维护或修改{persona_name}时，summary 只保留对方的客观状态和处境，丢弃关于{persona_name}的设计意图、模型评价或调教目标；"
        "若只关乎设计意图、模型评价或调教目标，则 duty=none 且 long_term=false。"
        "对照当前常驻内容，若已被某条既有常驻条目同义覆盖，判对应 duty（user 或 memory）且 long_term=true，"
        "covered_by 填入该既有条目原文，避免重复新增；不入档（duty=none）时一律 long_term=false、covered_by=\"\"。"
        "summary 里不得出现 id／hash／版本／CAS／系统或运维措辞。"
    )

    _USER_DEMOTE_REVIEW_SYSTEM = (
        "你是常驻个人档案（USER.md）的容量整理复核器。候选条目在移出常驻前缀前均会完整归档并存入长期事件库留底。"
        "请结合【当前 USER 常驻全文】，逐条判断【待审候选条目】是否属于「已经过时、已完结或已翻篇的阶段性近况」，"
        "从而允许从常驻前缀移出以腾出空间。\n"
        "判定规则：\n"
        "1. 仅当某条目明确属于「已过时、已结束、已被新近况替代翻篇的阶段性状态、短期日程安排或早先临时处境」时，"
        "才判 allow_demote=true、kind=\"outdated_recent_status\"。\n"
        "2. 凡属以下任一类，严禁移出常驻（一律判 allow_demote=false）：\n"
        "① 核心人物底色、基本身份背景、长期性格特质或重要人生经历 ⇒ kind=\"core_trait_or_identity\"；\n"
        "② 与伙伴之间的基本关系定位或长期相处基调 ⇒ kind=\"core_trait_or_identity\"；\n"
        "③ 长期稳定的个人喜好、饮食生活习惯、健康禁忌、固定作息或长期有效的技术协作与操作习惯 ⇒ kind=\"long_term_habit_or_preference\"；\n"
        "④ 仍在持续中、或仅凭现有文本无法确认是否已经翻篇的近况 ⇒ kind=\"active_or_uncertain\"（拿不准一律保守判 false）。\n"
        "只输出一个 JSON 对象，不要解释、不要代码块："
        '{"decisions":[{"index":0,"allow_demote":true,"kind":"outdated_recent_status|core_trait_or_identity|long_term_habit_or_preference|active_or_uncertain","reason":"不超过30字的简短客观依据"}]}'
    )

    def review_candidate(self, text: str, *, full_context: bool = False) -> Optional[dict]:
        llm = self.current_llm()
        if llm is None:
            return None
        if full_context:
            candidate = str(text or "").strip()
            if not candidate:
                return None
        else:
            candidate = self.candidate_text(text)[:150]
            if not candidate:
                return None
            if _noise_shape(candidate, relax_deictic=True):
                return None
        candidate_system = self._CANDIDATE_SYSTEM.replace("{persona_name}", self.scope.settings.persona_name)
        result: _AuxiliaryReply | str | None = auxiliary.complete_complex(
            llm,
            [
                {"role": "system", "content": candidate_system},
                {"role": "user", "content": candidate},
            ],
            temperature=0.2, max_tokens=512, timeout=60,
            purpose="daily_memory_candidate", failure_message="candidate review unavailable",
        )
        if result is None:
            return None
        raw_text = "" if isinstance(result, str) else result.text
        parsed = parse_candidate_result(raw_text)
        if parsed is None:
            reason = "empty" if not str(raw_text or "").strip() else (
                "missing_json" if "{" not in str(raw_text) else "schema_or_truncated"
            )
            logger.warning("sanae_mem: candidate review not conservatively parseable (%s); no long-term write", reason)
        return parsed

    def review_user_demotion(
        self,
        candidates: list[tuple[int, str]],
        *,
        resident_user: str = "",
        now: datetime | None = None,
    ) -> Optional[dict[int, dict[str, Any]]]:
        llm = self.current_llm()
        if llm is None or not candidates:
            return None

        current_dt = now if isinstance(now, datetime) else datetime.now().astimezone()
        valid_indices = {int(idx) for idx, _ in candidates}
        candidate_lines = "\n".join(
            f"[{int(idx)}] {entry}" for idx, entry in candidates
        )
        user_content = (
            f"【当前日期】{current_dt.date().isoformat()}\n\n"
            f"【当前 USER 常驻全文】\n{resident_user}\n\n"
            f"【待审候选条目】\n{candidate_lines}"
        )
        result: _AuxiliaryReply | str | None = auxiliary.complete_complex(
            llm,
            [
                {"role": "system", "content": self._USER_DEMOTE_REVIEW_SYSTEM},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            max_tokens=max(512, min(3200, 220 * len(candidates))),
            timeout=60,
            purpose="resident_user_demote_review",
            failure_message="user demote review failed",
        )
        if result is None:
            return None
        return parse_user_demote_result(
            "" if isinstance(result, str) else result.text, valid_indices=valid_indices,
        )
