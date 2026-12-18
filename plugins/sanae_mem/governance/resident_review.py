"""Resident-memory model requests and validation before storage decisions."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..infra import auxiliary
from .resident_files import ENTRY_DELIMITER

if TYPE_CHECKING:
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)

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
    '虚拟与现实身份免责表述、心理咨询式容器套话、沟通规矩教训或系统运维机制 ⇒ 一律判 duty=none 且 long_term=false、covered_by=""。'
    "涉及维护或修改{persona_name}时，summary 只保留对方的客观状态和处境，丢弃关于{persona_name}的设计意图、模型评价或调教目标；"
    "若只关乎设计意图、模型评价或调教目标，则 duty=none 且 long_term=false。"
    "对照当前常驻内容，若已被某条既有常驻条目同义覆盖，判对应 duty（user 或 memory）且 long_term=true，"
    'covered_by 填入该既有条目原文，避免重复新增；不入档（duty=none）时一律 long_term=false、covered_by=""。'
    "summary 里不得出现 id／hash／版本／CAS／系统或运维措辞。"
)

_USER_DEMOTE_REVIEW_SYSTEM = (
    "你是常驻个人档案（USER.md）的容量整理复核器。候选条目在移出常驻前缀前均会完整归档并存入长期事件库留底。"
    "请结合【当前 USER 常驻全文】，逐条判断【待审候选条目】是否属于「已经过时、已完结或已翻篇的阶段性近况」，"
    "从而允许从常驻前缀移出以腾出空间。\n"
    "判定规则：\n"
    "1. 仅当某条目明确属于「已过时、已结束、已被新近况替代翻篇的阶段性状态、短期日程安排或早先临时处境」时，"
    '才判 allow_demote=true、kind="outdated_recent_status"。\n'
    "2. 凡属以下任一类，严禁移出常驻（一律判 allow_demote=false）：\n"
    '① 核心人物底色、基本身份背景、长期性格特质或重要人生经历 ⇒ kind="core_trait_or_identity"；\n'
    '② 与伙伴之间的基本关系定位或长期相处基调 ⇒ kind="core_trait_or_identity"；\n'
    '③ 长期稳定的个人喜好、饮食生活习惯、健康禁忌、固定作息或长期有效的技术协作与操作习惯 ⇒ kind="long_term_habit_or_preference"；\n'
    '④ 仍在持续中、或仅凭现有文本无法确认是否已经翻篇的近况 ⇒ kind="active_or_uncertain"（拿不准一律保守判 false）。\n'
    "只输出一个 JSON 对象，不要解释、不要代码块："
    '{"decisions":[{"index":0,"allow_demote":true,"kind":"outdated_recent_status|core_trait_or_identity|long_term_habit_or_preference|active_or_uncertain","reason":"不超过30字的简短客观依据"}]}'
)


def _candidate_verdict(raw: str) -> dict[str, Any] | None:
    payload = auxiliary.try_load_braced_json(raw)
    if payload is None:
        return None
    summary = str(payload.get("summary") or "").strip()[:150]
    duty = str(payload.get("duty") or "").strip()[:16].lower()
    long_term = payload.get("long_term")
    if duty not in ("user", "memory", "none") or not isinstance(long_term, bool):
        return None
    if long_term and (duty == "none" or not summary):
        return None
    if not summary:
        duty = "none"
    return {
        "summary": summary,
        "duty": duty,
        "long_term": long_term,
        "covered_by": str(payload.get("covered_by") or "").strip()[:6000]
        if duty != "none"
        else "",
        "significance": str(payload.get("significance") or "").strip()[:120],
    }


_DEMOTION_KINDS = {
    "outdated_recent_status",
    "core_trait_or_identity",
    "long_term_habit_or_preference",
    "active_or_uncertain",
}


def _demotion_verdict(
    raw: str, *, valid_indices: set[int]
) -> dict[int, dict[str, Any]] | None:
    payload = auxiliary.try_load_braced_json(raw)
    decisions = payload.get("decisions") if payload else None
    if not isinstance(decisions, list) or len(decisions) != len(valid_indices):
        return None
    parsed = {}
    for decision in decisions:
        if not isinstance(decision, dict):
            return None
        index, allow = decision.get("index"), decision.get("allow_demote")
        kind = str(decision.get("kind") or "").strip()[:64].lower()
        if (
            type(index) is not int
            or index not in valid_indices
            or index in parsed
            or not isinstance(allow, bool)
            or kind not in _DEMOTION_KINDS
            or allow != (kind == "outdated_recent_status")
        ):
            return None
        parsed[index] = {
            "index": index,
            "allow_demote": allow,
            "kind": kind,
            "reason": str(decision.get("reason") or "").strip()[:240],
        }
    return parsed


def _review_material(
    *, event_raw: str, source_kind: str, resident_user: str, resident_memory: str
) -> str:
    """Review the full event alongside the exact resident baseline."""
    parts = [f"【来源】{source_kind}", f"【事件原文】{event_raw}"]
    if resident_user:
        parts.append(f"【当前 USER 常驻】{resident_user}")
    if resident_memory:
        parts.append(f"【当前 MEMORY 常驻】{resident_memory}")
    return "\n".join(parts)


def review_capacity_demotion(
    runtime: Runtime,
    candidates: list[tuple[int, str]],
    entries: list[str],
    now: datetime,
) -> dict[int, dict] | None:
    decisions = None
    try:
        llm = runtime.runtime_llm()
        if llm is not None and candidates:
            candidate_lines = "\n".join(f"[{idx}] {entry}" for idx, entry in candidates)
            resident_user = ENTRY_DELIMITER.join(entries)
            user_content = (
                f"【当前日期】{now.date().isoformat()}\n\n"
                f"【当前 USER 常驻全文】\n{resident_user}\n\n"
                f"【待审候选条目】\n{candidate_lines}"
            )
            result: auxiliary.TextReply | str | None = auxiliary.complete_complex(
                llm,
                [
                    {"role": "system", "content": _USER_DEMOTE_REVIEW_SYSTEM},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.0,
                max_tokens=max(512, min(3200, 220 * len(candidates))),
                timeout=60,
                purpose="resident_user_demote_review",
                failure_message="user demote review failed",
            )
            if result is not None:
                decisions = _demotion_verdict(
                    "" if isinstance(result, str) else result.text,
                    valid_indices={idx for idx, _ in candidates},
                )
    except (TimeoutError, OSError) as exc:
        logger.warning(
            "sanae_mem: capacity demote review failed (%s)", type(exc).__name__
        )
    if decisions is None:
        runtime.status_store.write_maintenance(
            "resident_demote",
            ok=False,
            stage="user_demote_review",
            error="demote_review_unavailable",
            now=now,
        )
    return decisions


def request_candidate_review(
    runtime: Runtime,
    llm: Any,
    raw: str,
    source_kind: str,
    resident: tuple[str, str],
    *,
    notice: str | None,
) -> tuple[dict[str, Any] | None, str]:
    material = _review_material(
        event_raw=raw,
        source_kind=source_kind,
        resident_user=resident[0],
        resident_memory=resident[1],
    )
    if notice is not None:
        material = (
            notice
            + "\nExternal claims remain attributed and unverified, not maintainer confirmation.\n"
            + material
        )
    try:
        system = _CANDIDATE_SYSTEM.replace(
            "{persona_name}", runtime.settings.persona.name
        )
        result: auxiliary.TextReply | str | None = auxiliary.complete_complex(
            llm,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": material.strip()},
            ],
            temperature=0.2,
            max_tokens=512,
            timeout=60,
            purpose="daily_memory_candidate",
            failure_message="candidate review unavailable",
        )
    except OSError as exc:
        logger.warning("sanae_mem: candidate review failed (%s)", type(exc).__name__)
        return None, "review_error"
    if result is None:
        return None, ""
    raw_text = "" if isinstance(result, str) else result.text
    parsed = _candidate_verdict(raw_text)
    if parsed is None:
        reason = (
            "empty"
            if not raw_text.strip()
            else ("missing_json" if "{" not in raw_text else "schema_or_truncated")
        )
        logger.warning(
            "sanae_mem: candidate review not conservatively parseable (%s); no long-term write",
            reason,
        )
    return parsed, ""
