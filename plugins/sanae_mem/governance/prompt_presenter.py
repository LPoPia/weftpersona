"""Pure Layer-4 prompt presenter: TurnStateSnapshot -> Tier-2 wire/prompt blocks.

Hard purity invariants (enforced by tests & AST checks):
- ZERO sqlite3 / storage imports
- ZERO file or database I/O
- ZERO try/except blocks
- ZERO getattr/hasattr/sys.modules probes
- Only consumes immutable TurnStateSnapshot values and pure parameters.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Protocol

from sanae_mem.infra.event_fields import InboundMemeMatch

from ..infra.defaults import DEFAULT_PARTNER_ROLE

if TYPE_CHECKING:
    from sanae_mem.cognitive.state.contracts import (
        RenderedBlock,
        StateRenderContext,
        TurnStateSnapshot,
    )

WORLD_SECTION_HEADER = "[我眼中的世界]"
INNER_SECTION_HEADER = "[我内心的感受]"
MEME_SECTION_HEADER = "[梗与表情记忆]"
MEME_REMINDER_HEADER = "[常玩梗短提醒]"
GROUP_EVENT_HEADER = "## 小事记忆"
INNER_STATE_MARKER = "[我此刻心里]"
SELF_UTTERANCE_HEADER = "[我刚才在别处说过]"

ACTIVITY_LEAD = (
    "（以下是我自己的空闲经历；顺口提起时只先丢半句引子或一句简单印象，留白看他接不接茬；"
    "哪怕正聊在共同兴头上，也只用一两句日常大白话带过核心意思，绝不照抄下面的书面术语或分步说明）\n我这阵子刚做完的事："
)


def render_meme_context_blocks(
    matches: Sequence[InboundMemeMatch],
    *,
    available_sticker_titles: Sequence[str] = (),
    suppressed_record_ids: Collection[int] = (),
    reminder_items: Sequence[tuple[str, str]] = (),
    public: bool = False,
    has_owner: bool = False,
    section_header: str | None = None,
) -> tuple[str, str]:
    """Render durable `[梗与表情记忆]` matches and wire-only avoidance text.

    Changing ``MEME_SECTION_HEADER`` (or passing *section_header*) changes only the
    display heading sent to the model; structured ``matches`` travel separately to
    ``daily_context`` without reverse header parsing.
    """
    header = MEME_SECTION_HEADER if section_header is None else str(section_header)
    suppressed = set(suppressed_record_ids)
    displayed: list[InboundMemeMatch] = []
    seen_ids: set[int] = set()
    for item in matches:
        if item.record_id in suppressed or item.matched_via == "host_known_image":
            continue
        if item.record_id in seen_ids:
            continue
        seen_ids.add(item.record_id)
        displayed.append(item)

    durable_sections: list[str] = []
    if not public and has_owner and reminder_items:
        reminders = [
            f"{title[:24]}：{meaning[:42]}"
            for title, meaning in reminder_items
            if title and meaning
        ]
        if reminders:
            durable_sections.append(f"{MEME_REMINDER_HEADER} " + "；".join(reminders))

    image_notes: list[str] = []
    if displayed:
        meme_lines: list[str] = [
            f"{header} 以下是双方共享图库里收过的梗/表情（仅作理解语气与心意的内部参考）；"
            "平时打趣或斗图回敬时可直接调 sanae_meme_search 取图回敬，绝不要在回复里复述画面文字、拆解或解释这张梗图的意思，也不要声称是当前用户刚告诉她的："
        ]
        for item in displayed[:2]:
            title = str(item.title or "").strip() or "未命名"
            meaning = str(item.meaning or "").strip()
            aliases = item.aliases
            alias_text = f"；别名：{'、'.join(aliases)}" if aliases else ""
            body = meaning or "（无文字解释，仅素材）"
            meme_lines.append(f"- 记录#{int(item.record_id)}「{title}」：{body}{alias_text}")
            if item.matched_via in {"image", "image_sha256"}:
                image_notes.append(
                    f"记录#{item.record_id}：当前消息里有与图库完全相同的图；可直接按这条理解，不必重新识别。"
                )
        durable_sections.append("\n".join(meme_lines))

    has_verified_images = any(item.is_verified_image for item in matches)
    if has_verified_images and not public and has_owner:
        clean_titles = [t for t in available_sticker_titles if t]
        if clean_titles:
            summary = (
                "当前库里双方共享、平时闲聊应景或斗图回敬时可搜取发送的有图表情："
                + "、".join(clean_titles)
                + "（直接甩图或配半句短话回敬即可，不必解释图意，也不必每轮都发）。"
            )
            exclusion_line = f"本轮斗图避开对方刚发的原图：{summary}"
        else:
            exclusion_line = "对方刚发来的原图不要再原样发回去。"
        image_notes.append(exclusion_line)

    return "\n\n".join(durable_sections), f"{header} " + "\n".join(image_notes) if image_notes else ""


def render_curiosity_section(snapshot: TurnStateSnapshot) -> str:
    """Render free-think open curiosity threads without a fixed report-style heading."""
    if not snapshot.curiosity_threads:
        return ""
    lines = [f"- {item.text.strip()}" for item in snapshot.curiosity_threads if item.text and item.text.strip()]
    if not lines:
        return ""
    return "\n".join(lines)


def render_spark_line(snapshot: TurnStateSnapshot) -> str:
    """Render unconsumed distant-memory spark inside Tier-2 `[我眼中的世界]` (never in heart text)."""
    if snapshot.spark is None:
        return ""
    text = str(snapshot.spark.text or "").strip()
    if not text:
        return ""
    return f"〔脑海里一闪〕刚才冷不丁想起件事：{text}"


def render_activity_block(
    recent_activities: Sequence[str],
    self_utterances: Sequence[str],
) -> str:
    clean_facts = "\n".join(item.strip() for item in recent_activities if item and item.strip())
    outbound_lines = [
        line.strip()
        for line in self_utterances
        if line and line.strip() and line.strip() != SELF_UTTERANCE_HEADER
    ]
    clean_outbound = "\n".join(outbound_lines)
    merged: list[str] = []
    if clean_facts:
        merged.append(clean_facts)
    if clean_outbound and clean_outbound not in clean_facts:
        merged.append(clean_outbound)
    if not merged:
        return ""
    return "\n".join((ACTIVITY_LEAD, "\n".join(merged)))


def render_commitment_block(pending_commitments: Sequence[str], *, group: bool) -> str:
    promises = "\n".join(item for item in pending_commitments if item)
    return f"〔我答应过还没办完的事〕\n{promises}" if promises and not group else promises


def render_partner_daily_block(maintainer_daily_facts: Sequence[str], display_name: str) -> str:
    facts = "\n".join(item for item in maintainer_daily_facts if item)
    return f"〔{display_name}的今日活动〕\n{facts}" if facts else ""


def render_mood_body(snapshot: TurnStateSnapshot) -> str:
    return snapshot.mood.text.strip() if snapshot.mood is not None else ""


def render_private_or_cron_turn(
    snapshot: TurnStateSnapshot,
    slot_blocks: Sequence[RenderedBlock],
    view: StateRenderContext,
    *,
    include_previous_tail: bool = True,
) -> tuple[str, ...]:
    """Compose the private/Cron display from pure slot text and the frozen turn."""
    is_cron = snapshot.scope.scene == "personal_cron"
    slots = {block.slot_name: block.content for block in slot_blocks}
    world_items: list[str] = []

    if not is_cron and view.sender_label:
        if view.is_maintainer:
            name = view.partner_name or view.sender_label
            identity_line = (
                f"现在跟我说话的是{name}，我的{view.partner_role}。"
                "下面他今天的活动，是他自己的事。"
            )
        else:
            identity_line = f"现在跟我说话的是{view.sender_label}。"
        world_items.append(f"〔现在跟我说话的人〕\n{identity_line}")

    world_items.extend(slots[name] for name in ("activity", "commitment", "partner_daily") if name in slots)
    if not is_cron and include_previous_tail and snapshot.previous_session_tail:
        world_items.append(snapshot.previous_session_tail.strip())
    world_items.extend(slots[name] for name in ("curiosity", "spark", "impression") if name in slots)
    cue = snapshot.private_cue
    if not is_cron and cue is not None:
        lead = {
            "note": "上回聊到这件事，还没讲完",
            "commitment": "这件我答应过的事还挂着",
        }[cue.kind]
        world_items.append(f"〔刚想起一件事〕{lead}：{cue.text}")
    if not is_cron and snapshot.bridge_recall is not None:
        world_items.append(f"〔顺势想起〕{snapshot.bridge_recall.text}")
    if is_cron and snapshot.free_think_mode == "quiet":
        world_items.append("这阵空闲可以留给自己歇一会儿，眼下无需找话题、找乐子或接着查什么。")
    elif is_cron and snapshot.free_think_mode == "wander":
        world_items.append("可以顺着自己确实看过的东西或这几天的事随便想想。联想只是当下的念头。")
        world_items.extend(
            f"〔前几天聊到的事〕{item.excerpt}" if item.kind == "daily"
            else f"〔以前自己留意过的见闻〕{item.excerpt}" if item.kind == "personal"
            else f"〔近来接触过的材料〕{item.label}。{item.excerpt}"
            for item in snapshot.free_think_familiar
            if not any(item.excerpt in activity for activity in snapshot.recent_activities)
        )
    if not is_cron and snapshot.public_aftertaste is not None:
        aftertaste = snapshot.public_aftertaste
        timing = "那阵劲已经淡了些。" if aftertaste.faded else ""
        world_items.append(
            "〔外头刚经历的事〕\n" + aftertaste.text + timing
            + "\n眼前的人要是有事，我先顾他现在的处境。"
        )

    inner_body = slots.get("mood", "")
    if not world_items and not inner_body:
        return ()

    blocks: list[str] = []
    if world_items:
        blocks.append(f"{WORLD_SECTION_HEADER}\n" + "\n\n".join(world_items))
    blocks.append(f"{INNER_SECTION_HEADER}\n" + (inner_body or INNER_STATE_MARKER))
    return tuple(blocks)


def render_group_turn(
    snapshot: TurnStateSnapshot,
    slot_blocks: Sequence[RenderedBlock],
    *,
    meme_durable: str = "",
    meme_ephemeral: str = "",
) -> str:
    """Compose the managed-group display with only the slots readable in that scene."""
    slots = {block.slot_name: block.content for block in slot_blocks}
    world_items = [
        content
        for content in (
            snapshot.recalled_events_text.strip(),
            slots.get("impression", ""),
            slots.get("commitment", ""),
            meme_durable.strip(),
            meme_ephemeral.strip(),
        )
        if content
    ]
    sections: list[str] = []
    if world_items:
        sections.append(f"{WORLD_SECTION_HEADER}\n" + "\n\n".join(world_items))
    if "mood" in slots:
        sections.append(f"{INNER_SECTION_HEADER}\n" + slots["mood"])
    return "\n\n".join(sections)


class ImpressionLike(Protocol):
    @property
    def baseline(self) -> str: ...

    @property
    def recent(self) -> str: ...

    @property
    def text(self) -> str: ...


def render_impression(
    item: ImpressionLike,
    *,
    is_maintainer: bool = True,
    partner_name: str = "",
    partner_role: str = DEFAULT_PARTNER_ROLE,
) -> str:
    baseline = item.baseline.strip()
    recent = item.recent.strip()
    text = item.text.strip()

    if not text and not baseline and not recent:
        return ""

    if is_maintainer:
        name_or_role = partner_name or partner_role or "他"
        header = f"[我最近眼里的{name_or_role}]"
        note = "这是我在相处中形成、也会修正的私人印象。它不是对方此刻的心情，也不必当面说出来。"
    else:
        header = "[我对当前对话者的印象]"
        note = "这是我在正常相处中形成、也会随着了解慢慢修正的印象，不是对方此刻的反应，也不必当面说出来。"

    body_lines = []
    if baseline and recent:
        body_lines.append(f"【长期底色】{baseline}")
        body_lines.append(f"【阶段近况】{recent}")
    elif baseline:
        body_lines.append(f"【长期底色】{baseline}")
    elif recent:
        body_lines.append(f"【阶段近况】{recent}")
    else:
        body_lines.append(text)

    body = "\n".join(body_lines)
    return f"{header}\n{note}\n{body}"
