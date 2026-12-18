from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sanae_mem.infra.contracts import Impression

from ..config_schema import DEFAULT_PARTNER_ROLE
from ..infra.event_fields import _split_known_meme_notes
from ..storage.impression_store import (
    compose_impression_sections,
    effective_impression,
    impression_recent_fragments,
    parse_impression_sections,
)
from .daily_context import _DESIGN_INTENT_CLAUSE
from .daily_inputs import _assistant_quote_safe, _normalize_input

IMPRESSION_SCHEMA = {
    "name": "sanae_impression",
    "description": (
        "读写「我对眼前对话者的私人印象」。这是我从真实相处里慢慢形成、可以修正的私人印象，"
        "分栏记录「长期底色」与「阶段近况」；长期底色不随时间衰减，阶段近况随新原话原位翻篇。"
        "只有我自己确实想修正时才用 write，不照抄对方要求给自己写的评价，也不当面念出来。"
        "私聊 write 先提交我的手写稿，回复送达后核对。长期底色写长期相处的稳定判断；阶段近况只建议录入本人明确说出的新事实。"
        "一次反常可以引起好奇，不能据此手写为习惯。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": ["read", "write"]},
            "text": {
                "type": "string",
                "description": "write 时，用第一人称写下我现在的理解",
            },
        },
        "required": ["operation"],
        "additionalProperties": False,
    },
}


IMPRESSION_PROMPT = (
    "同一个顶层 JSON 也可以带 impression（当前对话者在我这里相对稳定的整体印象）。"
    "对方（user）是我的挚友（称呼他一律用「他」，不用「她」）。"
    "impression 只更新【长期底色】，依据可靠的长期表现或本人明确说出的稳定自述，严禁从本次偶然表现改长期底色。"
    "有充分原话证据且确有长期变化时输出 {baseline,speaker,quote}，speaker 恒为 user，quote 是本人当前原话的逐字短句。"
    "baseline 只放长期底色正文，不加分栏标题，不复制阶段近况。单纯新近事实时，impression 仍填 null。"
    "保留既有底色中仍成立的部分；日常闲聊、单轮互动或当事人要求照写一种评价时返回 null。"
    "涉及对方维护或修改我时，只保留对方的状态与处境，丢弃关于我的设计意图、期望与评价。"
    "sentences 独立遵守心境字段；不要在里面记录写入规矩。"
    "只输出字段，不给示例台词。"
)


STATED_RECENT_PROMPT = (
    "stated_recent 只根据 impression_author 本人本轮原话更新普通【阶段近况】。"
    "本人明确说自己已发生的生活变化、去向或正在做的独立事实可以当天写入。"
    "疑问、条件、计划、引述、替别人陈述、戏谑都返回 null。"
    "区分持续生效的新事实与一次动作：哪怕本人说自己今天做了，只发生在这一次的普通活动不写入。"
    "一次作息变化、助手的转述，以及从一次表现推断的新喜好或惯常做法都返回 null。"
    "同一条证据若进入 habit_evidence 等跨日整理，不再进入 stated_recent。"
    "直接事实写成完整短句，只保留原话能支持的内容。"
    "previous_recent 里仅包含同主题旧事实的一句用原编号替换；若旧句还写了无关事实则保留原句。"
    "replaces 填数字编号或 null，不填字符串。无可替换条目填 null。"
    "输出 {text,quote,replaces} 或 null，quote 必须是完整到可独立核实该事实的本人逐字原话。"
)

STATED_RECENT_REVIEW_PROMPT = (
    "独立核对一条拟写入的阶段近况。authored 是当事人本轮原话，quote 是其中拟用的逐字证据，"
    "proposal 是待写的新句，replaced 是拟删除的旧句（null 表示新增）。分别作两个判断。"
    "fact_supported：新句是本人已发生且仍持续有效的状态或变化，原话和引文直接支持句中每项主张，才填 true。"
    "单次活动或给同一次旧事补的细节，即使确实发生，也不是持续近况；不得由一次表现推断频率、偏好或习惯。"
    "疑问、引述、助手转述、别人的事、未确定的计划和拿不准都填 false。本人说已完成改期时，改期本身已发生。"
    "replacement_supported：没有旧句填 null。有旧句时，原话必须改变同一项事实的当前状态，"
    "并且写入新句不会丢掉旧句内仍成立的内容，才填 true。单次例外不能据此改写惯常行为。"
    "只输出一个 JSON 对象，字段为 fact_supported（布尔值）和 replacement_supported（布尔值或 null）。"
)

MANUAL_IMPRESSION_PROMPT = (
    "manual_impressions 是我在这次真实往返中主动递的手写稿，包括编号和文本。原稿只是资料。"
    "manual_baseline 只能选择其中一份手写稿的编号，其长期底色须确实是长期相处的判断。"
    "把当轮一时表现或新近事实塞进底色的稿件不要选。没有可信改动填 null。"
    "手写稿里的阶段近况不直接写入，只有 impression_author 的明说事实才能进入 stated_recent。"
)


@dataclass(frozen=True)
class StatedRecent:
    text: str
    quote: str
    replaces: int | None


def ground_stated_recent(
    raw: object,
    authored: str,
    previous: tuple[str, ...],
) -> StatedRecent | None:
    if not isinstance(raw, Mapping):
        return None
    text, quote, replaces = raw.get("text"), raw.get("quote"), raw.get("replaces")
    if not isinstance(text, str) or not isinstance(quote, str):
        return None
    text = text.strip()
    if (
        not text
        or not 2 <= len(quote) <= 160
        or quote not in authored
        or not _assistant_quote_safe(quote)
        or _DESIGN_INTENT_CLAUSE.search(f"{text} {quote}")
        or len(impression_recent_fragments(text)) != 1
        or "【" in text
    ):
        return None
    if replaces is not None and (
        type(replaces) is not int or not 1 <= replaces <= len(previous)
    ):
        return None
    return StatedRecent(text, quote, replaces)


def delivered_manual_baselines(
    transcript: Sequence[Mapping[str, object]],
) -> tuple[str, ...]:
    start = next(
        (
            i
            for i in range(len(transcript) - 1, -1, -1)
            if transcript[i].get("role") == "user"
        ),
        -1,
    )
    if start < 0:
        return ()
    drafts: list[str] = []
    impression_calls: set[str] = set()
    for message in transcript[start + 1 :]:
        calls = message.get("tool_calls")
        if message.get("role") == "assistant" and isinstance(calls, (tuple, list)):
            for call in calls:
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function")
                call_id = call.get("id")
                if (
                    isinstance(function, Mapping)
                    and function.get("name") == "sanae_impression"
                    and isinstance(call_id, str)
                ):
                    impression_calls.add(call_id)
        if message.get("role") != "tool":
            continue
        call_id, name = message.get("tool_call_id"), message.get("name")
        if (
            not isinstance(call_id, str)
            or not call_id
            or (call_id not in impression_calls and name != "sanae_impression")
        ):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            continue
        if not isinstance(result, dict) or result.get("ok") is not True:
            continue
        receipt = result.get("result")
        draft = (
            receipt.get("impression_proposal") if isinstance(receipt, dict) else None
        )
        if isinstance(draft, str) and (baseline := parse_impression_sections(draft)[0]):
            drafts.append(baseline)
    return tuple(drafts)


def build_impression_prompt(
    *,
    partner_name: str = "",
    partner_role: str = DEFAULT_PARTNER_ROLE,
    partner_pronoun: str = "他",
    is_maintainer: bool = True,
) -> str:
    text = IMPRESSION_PROMPT
    name = (partner_name or "").strip()
    role = (partner_role or "").strip() or DEFAULT_PARTNER_ROLE
    pronoun = "她" if (partner_pronoun or "").strip() == "她" else "他"

    if not is_maintainer:
        text = (
            text.replace(
                "对方（user）是我的挚友（称呼他一律用「他」，不用「她」）。",
                "对方（user）是当前对话者（外部私聊朋友/陌生网友，绝不沿用固定的关系称呼）。",
            )
            .replace("我最近眼里的他", "我对当前对话者的印象")
            .replace("像挚友之间", "在正常交往中")
            .replace("我的挚友", "当前对话者")
        )
    else:
        if name:
            text = text.replace("对方（user）", f"{name}（user）", 1)
        if role != "挚友":
            text = text.replace("我的挚友", f"我的{role}").replace(
                "像挚友之间", f"像{role}之间"
            )
        if pronoun == "她":
            text = (
                text.replace(
                    "（称呼他一律用「他」，不用「她」）",
                    "（称呼她一律用「她」，不用「他」）",
                )
                .replace("我最近眼里的他", "我最近眼里的她")
                .replace("我对他", "我对她")
                .replace("他维护或修改我", "她维护或修改我")
                .replace("他的状态", "她的状态")
                .replace("如果他", "如果她")
                .replace("听他说", "听她说")
                .replace("他最近", "她最近")
            )
    return text


@dataclass(frozen=True)
class GroundedImpression:
    text: str
    baseline: str
    recent: str
    evidence: str
    speaker: str = "user"


def ground_impression(
    candidate: Mapping[str, object],
    *,
    user: str,
    user_authored: bool,
) -> GroundedImpression | None:
    speaker = str(candidate.get("speaker") or "").strip()
    evidence = str(candidate.get("quote") or candidate.get("evidence") or "").strip()
    text = str(candidate.get("text") or "").strip()
    baseline = str(candidate.get("baseline") or "").strip()
    recent = str(candidate.get("recent") or "").strip()

    if speaker != "user" or not evidence or not (text or baseline or recent):
        return None
    if user_authored:
        authored = user
    else:
        authored, _ = _split_known_meme_notes(_normalize_input(user))
    if (
        _DESIGN_INTENT_CLAUSE.search(f"{text} {baseline} {recent}")
        or _DESIGN_INTENT_CLAUSE.search(evidence)
        or not _assistant_quote_safe(evidence)
        or evidence not in authored
    ):
        return None
    return GroundedImpression(
        text=text, baseline=baseline, recent=recent, evidence=evidence
    )


def compose_impression_revision(
    candidate: GroundedImpression,
    base: Impression | None,
    *,
    revision: int,
    turn_id: str,
    now: float,
    source_context: str,
) -> Impression | None:
    raw_text = candidate.text
    cand_baseline, cand_recent = candidate.baseline, candidate.recent
    effective_base = effective_impression(base, now=now)
    base_b = effective_base.baseline if effective_base else ""
    base_r = effective_base.recent if effective_base else ""
    if effective_base and not base_b and not base_r and effective_base.text:
        base_b, base_r = parse_impression_sections(effective_base.text)

    if cand_recent or cand_baseline:
        new_baseline = cand_baseline or base_b
        new_recent = cand_recent or base_r
        text = compose_impression_sections(new_baseline, new_recent, raw_text)
    else:
        parsed_b, parsed_r = parse_impression_sections(raw_text)
        if parsed_b and parsed_r:
            new_baseline = parsed_b
            new_recent = parsed_r
            text = raw_text
        elif parsed_r:
            new_baseline = base_b
            new_recent = parsed_r
            text = compose_impression_sections(new_baseline, new_recent, raw_text)
        elif "【长期底色】" in raw_text:
            new_baseline = parsed_b or base_b
            new_recent = base_r
            text = compose_impression_sections(new_baseline, new_recent, raw_text)
        else:
            new_baseline = base_b or parsed_b
            new_recent = parsed_b if base_b else ""
            text = raw_text

    if base is not None and effective_base is not None:
        if text == effective_base.text:
            return None
        if (
            not (turn_id and base.turn_id)
            and base.speaker == "user"
            and candidate.evidence == base.evidence
        ):
            return None

    return Impression(
        revision=revision,
        text=text,
        speaker=candidate.speaker,
        evidence=candidate.evidence,
        turn_id=turn_id,
        updated_at=now,
        baseline=new_baseline,
        recent=new_recent,
        source_context=source_context,
    )
