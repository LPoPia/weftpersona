"""Render the authorized turn projection into model-facing text without I/O."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from sanae_mem.infra.event_fields import InboundMemeMatch

from ..config_schema import DEFAULT_PARTNER_ROLE

if TYPE_CHECKING:
    from sanae_mem.cognitive.state.contracts import TurnStateSnapshot

    from ..infra.contracts import Impression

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
    header = MEME_SECTION_HEADER if section_header is None else section_header
    by_id: dict[int, InboundMemeMatch] = {}
    for item in matches:
        if (
            item.record_id not in suppressed_record_ids
            and item.matched_via != "host_known_image"
        ):
            by_id.setdefault(item.record_id, item)
            if len(by_id) == 2:
                break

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
    if by_id:
        meme_lines: list[str] = [
            f"{header} 以下是双方共享图库里收过的梗/表情（仅作理解语气与心意的内部参考）；"
            "平时打趣或斗图回敬时可直接调 sanae_meme_search 取图回敬，绝不要在回复里复述画面文字、拆解或解释这张梗图的意思，也不要声称是当前用户刚告诉她的："
        ]
        for item in by_id.values():
            title = item.title.strip() or "未命名"
            body = item.meaning.strip() or "（无文字解释，仅素材）"
            alias_text = f"；别名：{'、'.join(item.aliases)}" if item.aliases else ""
            meme_lines.append(
                f"- 记录#{int(item.record_id)}「{title}」：{body}{alias_text}"
            )
            if item.matched_via in {"image", "image_sha256"}:
                image_notes.append(
                    f"记录#{item.record_id}：当前消息里有与图库完全相同的图；可直接按这条理解，不必重新识别。"
                )
        durable_sections.append("\n".join(meme_lines))

    if not public and has_owner and any(item.is_verified_image for item in matches):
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

    images = f"{header} " + "\n".join(image_notes) if image_notes else ""
    return "\n\n".join(durable_sections), images


def _activity(snapshot: TurnStateSnapshot) -> str:
    facts = "\n".join(
        line.strip() for line in snapshot.recent_activities if line.strip()
    )
    said = "\n".join(
        line.strip()
        for line in snapshot.self_utterances
        if line.strip() and line.strip() != SELF_UTTERANCE_HEADER
    )
    return "\n".join(
        line
        for line in (
            ACTIVITY_LEAD if facts or said else "",
            facts,
            "" if said in facts else said,
            snapshot.image_status,
        )
        if line
    )


def _visible_sections(
    snapshot: TurnStateSnapshot, world: list[str], *, show_empty_inner: bool = False
) -> tuple[str, ...]:
    inner = snapshot.mood.text.strip() if snapshot.mood is not None else ""
    blocks = []
    if world:
        blocks.append(f"{WORLD_SECTION_HEADER}\n" + "\n\n".join(world))
    if inner or (world and show_empty_inner):
        blocks.append(f"{INNER_SECTION_HEADER}\n" + (inner or INNER_STATE_MARKER))
    return tuple(blocks)


def render_private_or_cron_turn(
    snapshot: TurnStateSnapshot,
    *,
    partner_name: str,
    partner_role: str,
    sender_label: str = "",
    companion: TurnStateSnapshot | None = None,
) -> tuple[str, ...]:
    """Compose the authorized private or Cron model view."""
    scope = snapshot.scope
    is_cron = scope.scene == "personal_cron"
    world_items: list[str] = []
    if not is_cron and sender_label:
        name = (partner_name or sender_label) if scope.is_maintainer else sender_label
        note = (
            f"，我的{partner_role}。下面他今天的活动，是他自己的事。"
            if scope.is_maintainer
            else "。"
        )
        world_items.append(f"〔现在跟我说话的人〕\n现在跟我说话的是{name}{note}")

    relationship = companion if is_cron else snapshot
    commitments = "\n".join(filter(None, snapshot.pending_commitments))
    world_items.extend(
        filter(
            None,
            (
                _activity(snapshot),
                f"〔我答应过还没办完的事〕\n{commitments}" if commitments else "",
            ),
        )
    )
    if relationship is not None and scope.is_maintainer:
        if daily := "\n".join(filter(None, relationship.maintainer_daily_facts)):
            name = partner_name or sender_label or partner_role
            world_items.append(f"〔{name}的今日活动〕\n{daily}")
    if not is_cron and not scope.is_delegated_child and snapshot.previous_session_tail:
        world_items.append(snapshot.previous_session_tail.strip())
    if is_cron:
        curiosity = "\n".join(
            f"- {item.text.strip()}"
            for item in snapshot.curiosity_threads
            if item.text.strip()
        )
        if curiosity:
            world_items.append(curiosity)
    if snapshot.spark is not None and (spark := snapshot.spark.text.strip()):
        world_items.append(f"〔脑海里一闪〕刚才冷不丁想起件事：{spark}")
    if (
        relationship is not None
        and not scope.durable_native_thread
        and relationship.impression is not None
    ):
        if impression := render_impression(
            relationship.impression.record,
            is_maintainer=scope.is_maintainer,
            partner_name=partner_name,
            partner_role=partner_role,
        ):
            world_items.append(impression)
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
        world_items.append(
            "这阵空闲可以留给自己歇一会儿，眼下无需找话题、找乐子或接着查什么。"
        )
    elif is_cron and snapshot.free_think_mode == "wander":
        world_items.append(
            "可以顺着自己确实看过的东西或这几天的事随便想想。联想只是当下的念头。"
        )
        world_items.extend(
            f"〔前几天聊到的事〕{item.excerpt}"
            if item.kind == "daily"
            else f"〔以前自己留意过的见闻〕{item.excerpt}"
            if item.kind == "personal"
            else f"〔近来接触过的材料〕{item.label}。{item.excerpt}"
            for item in snapshot.free_think_familiar
            if not any(
                item.excerpt in activity for activity in snapshot.recent_activities
            )
        )
    if not is_cron and snapshot.public_aftertaste is not None:
        aftertaste = snapshot.public_aftertaste
        timing = "那阵劲已经淡了些。" if aftertaste.faded else ""
        world_items.append(
            "〔外头刚经历的事〕\n"
            + aftertaste.text
            + timing
            + "\n眼前的人要是有事，我先顾他现在的处境。"
        )

    return _visible_sections(snapshot, world_items, show_empty_inner=True)


def render_group_turn(
    snapshot: TurnStateSnapshot,
    *,
    meme_durable: str = "",
    meme_ephemeral: str = "",
) -> str:
    """Compose the managed-group display with only the slots readable in that scene."""
    world_items = [
        content
        for content in (
            snapshot.recalled_events_text.strip(),
            render_impression(snapshot.impression.record, is_maintainer=False)
            if snapshot.impression is not None
            else "",
            "\n".join(filter(None, snapshot.pending_commitments)),
            meme_durable.strip(),
            meme_ephemeral.strip(),
        )
        if content
    ]
    return "\n\n".join(_visible_sections(snapshot, world_items))


def render_impression(
    item: Impression,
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

    body = (
        "\n".join(
            f"【{label}】{value}"
            for label, value in (("长期底色", baseline), ("阶段近况", recent))
            if value
        )
        or text
    )
    return f"{header}\n{note}\n{body}"
