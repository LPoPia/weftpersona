"""Association recall, candidate review, and context rendering."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from sanae_mem.infra.decision_client import (
    ChoiceQuestion,
    DecisionAnswer,
    DecisionEngine,
    DecisionError,
)

from ..governance.shared_memory import SHARED_TOPIC_LABEL, is_other_person_source
from ..governance.source_context import parse_source, source_view
from ..infra import auxiliary
from ..infra.auxiliary import TextReply
from ..infra.clock import relative_date, sleep_day_iso
from ..infra.source_descriptors import source_label, video_origin
from ..infra.status_store import write_component_status
from ..infra.textutil import (
    _EXPLICIT_INJECT_MIN_SEMANTIC,
    _INJECTION_RECALL_WINDOW_DAYS,
    _tokens,
)
from ..storage.event_store import gist_provenance

if TYPE_CHECKING:
    from ..runtime.provider import Runtime
    from .association import AssociationLlm, AssociationTurn, HistoryMessage


logger = logging.getLogger(__name__)

_RELATIONSHIPS = frozenset({"same_event", "related"})
_STATES = frozenset({"history", "ongoing", "ended", "unknown"})
_ASSOCIATION_HEADER = "## 小事记忆\n"
_ASSOCIATION_GAP_HEADER = (
    "## 小事记忆\n## 上次聊到的（自然接话线索，仅作参考，可不提）\n"
)
_DAILY_SOURCE_KINDS = frozenset({"statement"})

_RETREAT_SELF_QUOTE_RE = re.compile(
    r"(?:(?:这句|这话|刚才那句)?我?(?:先)?(?:收回|当没说|算我说错)"
    r"|我(?:先)?不(?:跟你|同你)?(?:争|辩|吵|计较|较真|理论)"
    r"|我先不(?:动|改|提|问|碰)"
    r"|我(?:又)?(?:没|不)(?:踩|贬低|否定|怪|凶)(?:我)?自己"
    r"|(?:算|当)成[「『“\"][^」』”\"]{1,8}[」』”\"]"
    r"|(?:不用|不必|别)(?:自己)?(?:一个人|独自|为了(?:把)?我)"
    r"|(?:旧|原)(?:内容|文本|记录)被(?:替换|覆盖|改写|删))"
)
_HER_RETREAT_TAIL_RE = re.compile(
    r"[，；]\s*(?:我便没再追问|我就没再追问|我没再追问|我没有再追问|我便没有再追问|我便不再追问)(?=[。.]?$)"
)

_SYSTEM = (
    "你在核对候选事件是否真的支撑一次情境联想。"
    "只能依据给出的候选 summary（整理后的展示文本，联想正文会用它）、raw（原始证据）、"
    "时间、来源、既有补充记录和用途；summary 与 raw 不一致时，summary 是当前理解，"
    "raw 只是历史原话，不能把旧原文当成现状；没有 summary 时以 raw 为准。"
    "不得新增候选 id，不得把仅相似的事说成同一件。"
    "source_kind 只是提取类型，不是作者或真实性的证明；quote 是证据原话。"
    "区分本人陈述、转述/引用、玩闹：引用和玩闹不能当客观事实，互动经历可保留但不要把玩闹当现实。"
    "历史不代表现状：旧的工作/考试/进行状态不能当成今天的现状；daily 的 active/closed/期限只是记录生命周期，不是现实当前状态。"
    "同一事件=同一件事的继续/同一作品的不同版本/同一 thread 的新进展；"
    "相关=主题或情境相连但不是同一件；仅相似=只是像但没有证据相连，应丢弃。"
    "状态只能是 history|ongoing|ended|unknown：已发生过/已聊过=history，"
    "明确收束=ended，不能判断=unknown；不因没有后续就认定事情仍未结束。"
    "只有候选内容本身显示这件事现在仍在延续（明确的进行中计划、尚未完成的当前约束，"
    "且没有收束证据）才判 ongoing；过去写过“还没完成”但没有后续证据的旧事只能取 history "
    "或 unknown，不能当成今天仍未完成。time 是记录时间，可与 now 比较先后。"
    "只输出 JSON："
    '{"items":[{"id":1,"relationship":"same_event|related|drop",'
    '"state":"history|ongoing|ended|unknown"}]}'
)


def assistant_statement(item: dict) -> bool:
    source = item.get("source_context") or {}
    return (
        item.get("attribution") == "self"
        and source.get("kind") == "self"
        and str(source.get("ref") or "").startswith("assistant-statement:")
    )


def strip_her_retreat_tail(text: str) -> str:
    return _HER_RETREAT_TAIL_RE.sub("", text or "")


def clip(body: str, budget: Optional[int]) -> str:
    if budget is None:
        return body
    return body[: max(0, int(budget))]


def review_source(source: Any) -> dict:
    record = source if isinstance(source, dict) else source_view(parse_source(None))
    return {
        key: str(record.get(key) or "")
        for key in ("kind", "platform", "certainty", "visibility")
        if record.get(key)
    }


_LONG_TIERS = frozenset({"long", "important", "distilled"})


def prefers_summary(item: dict) -> bool:
    tier = str(item.get("tier") or "")
    source = str(item.get("summary_source") or "")
    return tier in _LONG_TIERS or (bool(source) and source != "original")


_SUPPLEMENT_RE = re.compile(r"\[补充\s+([^\]]+)\]\s*")
_ANCHOR_RE = re.compile(r"^\[20\d\d-\d\d-\d\d\s+\d\d:\d\d\|[^\]]+\]\s*")


def recall_text(item: dict) -> str:
    if item.get("shared"):
        return str(item.get("shared_view") or "")
    return str(item.get("raw") or item.get("summary") or "")


def timeline_entries(item: dict) -> List[Tuple[str, str]]:
    raw = _ANCHOR_RE.sub("", recall_text(item)).strip()
    entries: List[Tuple[str, str]] = []
    matches = list(_SUPPLEMENT_RE.finditer(raw))
    if matches:
        first = raw[: matches[0].start()].strip()
        if first:
            entries.append((str(item.get("created_at") or ""), first))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
            body = raw[match.end() : end].strip()
            if body:
                entries.append((match.group(1).strip(), body))
    elif raw:
        entries.append((str(item.get("created_at") or ""), raw))
    seen = {body for _when, body in entries}
    for occurrence in item.get("occurrences") or []:
        body = str(occurrence.get("text") or "").strip()
        if body and body not in seen:
            entries.append((str(occurrence.get("time") or ""), body))
            seen.add(body)
    entries.sort(key=lambda pair: time_key(pair[0]))
    return entries


def entry_text(entry: Tuple[str, str]) -> str:
    when, body = entry
    try:
        label = relative_date(when, timeline=True) if when else ""
    except (TypeError, ValueError, OverflowError) as exc:
        logger.warning(
            "sanae_mem: association entry relative time failed (%s)", type(exc).__name__
        )
        label = ""
    return ("%s：" % label if label else "") + body


def compact_timeline(
    entries: list[tuple[str, str]],
    rendered: list[str],
    lead: str,
    suffix: str,
    budget: int,
) -> str:
    fixed = lead + suffix
    room = int(budget) - len(fixed)
    if room < 8:
        suffix = ""
        fixed = lead
        room = int(budget) - len(fixed)
    if not entries or room < 8:
        return clip(fixed + (entries[-1][1] if entries else ""), budget)

    latest = rendered[-1]
    if len(latest) > room:
        latest = latest[:room]
    selected = [latest]
    used = len(latest)
    for part in reversed(rendered[:-1]):
        if used + 1 + len(part) <= room:
            selected.insert(0, part)
            used += 1 + len(part)
    return clip(lead + "；".join(selected) + suffix, budget)


def time_key(value: str) -> float:
    try:
        parsed = datetime.fromisoformat(str(value))
        if parsed.tzinfo is None:
            parsed = parsed.astimezone()
        return parsed.timestamp()
    except (TypeError, ValueError):
        return float("inf")


def conservative_item(item: dict) -> dict:
    if item.get("verified_same_event"):
        return dict(
            item, relationship="same_event", state=str(item.get("state") or "unknown")
        )
    state = str(item.get("state") or "unknown")
    if state not in {"history", "unknown"}:
        state = "unknown"
    return dict(item, relationship="related", state=state)


def strip_lead(text: str) -> str:
    text = re.sub(r"^\[[^\]]+\]\s*", "", str(text or ""))
    text = re.sub(r"^(?:我想|我想说|我|她|他)\s*", "", text)
    return text.strip()[:70]


def parse_review(
    text: str,
) -> dict[int | str, tuple[str, str]] | None:
    value = auxiliary.try_load_braced_json(str(text or ""))
    if value is None:
        return None
    entries = value.get("items")
    verdicts = {}
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            identifier = entry.get("id")
            if type(identifier) is int or (
                isinstance(identifier, str) and identifier.strip()
            ):
                verdicts[identifier] = (
                    str(entry.get("relationship") or ""),
                    str(entry.get("state") or ""),
                )
    return verdicts


def retrieve(
    search_query: str,
    *,
    runtime: Runtime,
    turn: AssociationTurn,
    gap_continuation: bool,
    explicit_history: bool,
) -> List[dict]:
    raw_items = runtime.event_store.association_search(
        {
            "query": search_query,
            "top_k": 10,
            **({"gap_continue": True} if gap_continuation else {}),
        },
        for_injection=bool(gap_continuation),
        explicit_history=explicit_history,
        access=turn.access,
    )

    event_embedding_real = any(item.get("embedding_real", False) for item in raw_items)
    if not gap_continuation and not event_embedding_real:
        raw_items = [
            item
            for item in raw_items
            if assistant_statement(item)
            or item.get("shared")
            or (explicit_history and item.get("tier") == "dormant")
        ]

    query_tokens = set(_tokens(search_query))
    items: List[dict] = []
    for item in raw_items:
        if assistant_statement(item) and _RETREAT_SELF_QUOTE_RE.search(
            str(item.get("raw") or "")
        ):
            continue
        if not credible_candidate(item, query_tokens):
            continue
        item.update(
            state=association_state(item),
            relationship="related",
            created_at=str(item.get("created_at") or item.get("ts") or ""),
        )
        if item.get("shared") or item.get("attribution") == "shared_experience":
            item.update(shared=True, attribution="shared_experience")
        items.append(item)
        if len(items) >= 3:
            break

    daily_items = daily_items_for_recall(runtime, turn, query_tokens)
    if daily_items:
        items.extend(daily_items)
        items.sort(key=lambda item: float(item.get("relevance") or 0.0), reverse=True)
        items = items[:4]

    if gap_continuation:
        items = items[:1]
    return items


def daily_items_for_recall(
    runtime: Runtime, turn: AssociationTurn, query_tokens: set[str]
) -> List[dict]:
    owner, profile = turn.daily_owner_key, turn.access.scope.profile_key
    if not (owner and profile and query_tokens and turn.access.write_owner == owner):
        return []
    from .daily_context import _view_noise as daily_view_noise

    since = (
        datetime.now().astimezone() - timedelta(days=_INJECTION_RECALL_WINDOW_DAYS)
    ).isoformat()
    rows = runtime.daily_context.recall_entries(
        owner_key=owner, profile_key=profile, since=since
    )
    today = sleep_day_iso()
    items: List[dict] = []
    for row in rows:
        if str(row["kind"] or "") == "OPEN_THREAD":
            continue
        if str(row["source_kind"] or "") not in _DAILY_SOURCE_KINDS:
            continue
        text = str(row["text"] or "").strip()
        quote = str(row["source_quote"] or "").strip()
        if not text or not quote:
            continue
        if daily_view_noise(text) or daily_view_noise(quote):
            continue
        overlap = len(query_tokens & set(_tokens(text + " " + quote)))
        if overlap < 2:
            continue
        opened = str(row["opened_on"] or "")
        status = str(row["status"] or "")
        if opened and opened < today or status in {"closed", "expired"}:
            state = "history"
        else:
            state = "unknown"
        entry_id = int(row["entry_id"])
        when = str(row["created_at"] or opened or "")
        author_kind = str(row["author_kind"] or "unknown")
        maintainer = author_kind == "maintainer"
        fact_subject = f"owner:{owner}" if maintainer else ""
        items.append(
            {
                "id": "daily:%d" % entry_id,
                "source_table": "daily",
                "created_at": when,
                "source_context": {
                    "kind": "maintainer" if maintainer else "unknown",
                    "author_id": "",
                    "platform": turn.daily_owner_platform,
                    "ref": "daily:%d" % entry_id,
                    "time": when,
                    "certainty": "observed" if maintainer else "unverified",
                    "visibility": "private",
                },
                "relationship": "related",
                "state": state,
                "raw": text,
                "experience_subject": f"owner:{owner}" if maintainer else "",
                "fact_subject": fact_subject,
                "attribution": "user_fact" if maintainer else "unknown",
                "occurrences": [],
                "source_kind": str(row["source_kind"] or ""),
                "source_turn": str(row["source_turn"] or ""),
                "quote": quote,
                "relevance": overlap / max(1, len(query_tokens)),
            }
        )
    items.sort(key=lambda item: float(item.get("relevance") or 0.0), reverse=True)
    return items[:2]


def credible_candidate(item: dict, query_tokens: set[str]) -> bool:
    if item.get("shared"):
        text = str(item.get("shared_view") or "")
    else:
        raw = re.sub(r"^\[[^\]]+\]\s*", "", str(item.get("raw") or ""))
        summary = str(item.get("summary") or "")
        text = " ".join([raw[:240], summary[:240], str(item.get("keywords") or "")])
        for occurrence in item.get("occurrences") or []:
            text += " " + str(occurrence.get("text") or "")[:120]
        if assistant_statement(item):
            text = raw.removeprefix("我说过：")[:240]
    return len(query_tokens.intersection(_tokens(text))) >= 2 or (
        bool(item.get("embedding_real"))
        and float(item.get("semantic") or 0.0) >= _EXPLICIT_INJECT_MIN_SEMANTIC
    )


def association_state(item: dict) -> str:
    if item.get("asked") or item.get("asked_at"):
        return "history"
    created = str(item.get("created_at") or "")
    try:
        if (
            created
            and datetime.fromisoformat(created).date()
            < datetime.now().astimezone().date()
        ):
            return "history"
    except ValueError:
        return "unknown"
    return "unknown"


def _apply_review(
    items: List[dict], verdicts: Mapping[int | str, tuple[str | None, str | None]]
) -> List[dict]:
    out = []
    for item in items:
        verdict = verdicts.get(item["id"])
        if verdict is None:
            out.append(conservative_item(item))
            continue
        relationship, state = verdict
        if relationship == "drop":
            continue
        reviewed = item.copy()
        if relationship in _RELATIONSHIPS:
            reviewed["relationship"] = relationship
        if state in _STATES:
            reviewed["state"] = state
        out.append(reviewed)
    return out


def _decision_review(
    items: List[dict],
    material: str,
    *,
    engine: DecisionEngine,
    data_dir: Path,
    timeout: float,
    confidence_floor: float,
) -> list[dict] | None:
    questions = []
    question_names = {}
    for index, item in enumerate(items):
        rel_name, state_name = (
            f"candidate_{index}_relationship",
            f"candidate_{index}_state",
        )
        question_names[item["id"]] = (rel_name, state_name)
        questions.extend(
            (
                ChoiceQuestion(
                    rel_name,
                    "判断候选与当前 query 的关系；仅相似且无证据关联应选 drop。",
                    (
                        ("same_event", "同一事件"),
                        ("related", "情境相关"),
                        ("drop", "无关或仅相似"),
                    ),
                ),
                ChoiceQuestion(
                    state_name,
                    "判断候选事件的时间状态；证据不足选 unknown。",
                    tuple((state, state) for state in sorted(_STATES)),
                ),
            )
        )
    decision = auxiliary.decide(
        engine, material, tuple(questions), data_dir=data_dir, timeout_seconds=timeout
    )
    answers = {answer.name: answer for answer in decision.answers}

    def confident(answer: DecisionAnswer) -> bool:
        return answer.confidence is not None and answer.confidence >= confidence_floor

    verdicts = {}
    for item in items:
        rel_name, state_name = question_names[item["id"]]
        relation = answers.get(rel_name)
        state = answers.get(state_name)
        if relation is None or state is None:
            return None
        # Judge confidence separately so an uncertain relationship can retain a reliable date.
        verdicts[item["id"]] = (
            relation.choice
            if confident(relation)
            else conservative_item(item)["relationship"],
            state.choice if confident(state) and state.choice in _STATES else "unknown",
        )
    write_component_status(
        data_dir, "association", ok=True, stage="decision", track_recovery=True
    )
    return _apply_review(items, verdicts)


def aux_review(
    items: List[dict],
    query: str,
    history: list[HistoryMessage],
    *,
    purpose: str,
    llm: AssociationLlm | None,
    data_dir: Path,
    deadline: float,
    decision_engine: DecisionEngine | None = None,
    confidence_floor: float = 0.55,
) -> list[dict] | None:
    payload = {
        "purpose": purpose,
        "query": query,
        "now": datetime.now().astimezone().isoformat(),
        "recent_conversation": history,
        "candidates": [
            {
                "id": item["id"],
                "time": item["created_at"],
                "relationship": item["relationship"],
                "state": item["state"],
                "source": {}
                if item.get("shared")
                else review_source(item.get("source_context")),
                "attribution": item.get("attribution", "unknown"),
                "experience_subject": ""
                if item.get("shared")
                else item.get("experience_subject", ""),
                "fact_subject": ""
                if item.get("shared")
                else item.get("fact_subject", ""),
                "source_table": item.get("source_table", "event"),
                "source_kind": item.get("source_kind", ""),
                "source_turn": item.get("source_turn", ""),
                "quote": item.get("quote", ""),
                "summary": recall_text(item)
                if item.get("shared")
                else str(item.get("summary") or recall_text(item)),
                "raw": "" if item.get("shared") else recall_text(item),
                "occurrences": [] if item.get("shared") else item["occurrences"],
            }
            for item in items
        ],
    }
    timeout = deadline - monotonic()
    if timeout <= 0:
        return None
    material = json.dumps(payload, ensure_ascii=False)
    if decision_engine is not None:
        # Reserve half the foreground budget for Flash on service failure.
        try:
            return _decision_review(
                items,
                material,
                engine=decision_engine,
                data_dir=data_dir,
                timeout=timeout / 2 if llm is not None else timeout,
                confidence_floor=confidence_floor,
            )
        except DecisionError:
            write_component_status(
                data_dir,
                "association",
                ok=False,
                stage="decision_fallback",
                error="decision_unavailable",
                track_recovery=True,
            )
    timeout = deadline - monotonic()
    if timeout <= 0:
        return None
    result = auxiliary.complete_simple(
        llm,
        [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": material},
        ],
        temperature=0.0,
        max_tokens=480,
        timeout=timeout,
        failure_message="association review unavailable",
    )
    if not isinstance(result, TextReply):
        return None
    verdicts = parse_review(result.text)
    return _apply_review(items, verdicts) if verdicts is not None else None


def render_association(
    items: List[dict],
    *,
    max_chars: Optional[int],
    gap: bool,
    public: bool,
    inject_max_chars: int,
    owner_key: str,
    read_owners: Tuple[str, ...] = (),
) -> Tuple[str, List[dict]]:
    header = _ASSOCIATION_GAP_HEADER if gap else _ASSOCIATION_HEADER
    budget = max(1, int(max_chars or inject_max_chars))
    used = len(header)
    lines: List[str] = []
    selected: List[dict] = []
    for item in items:
        provenance = association_provenance(
            item,
            public=public,
            owner_key=owner_key,
            read_owners=read_owners,
        )
        remaining = budget - used
        if remaining <= len(provenance) + 12:
            continue
        body_budget = remaining - len(provenance) - 2
        body = association_body(item, gap=gap, public=public, budget=body_budget)
        if not body:
            continue
        line = "- %s%s" % (provenance, body)
        if len(line) > remaining:
            line = line[:remaining]
        if len(line) <= len(provenance) + 4:
            continue
        lines.append(line)
        selected.append(item)
        used += len(line) + 1
        if len(selected) >= 3:
            break
    if not selected:
        return "", []
    return header + "\n".join(lines), selected


def association_provenance(
    item: dict,
    *,
    public: bool,
    owner_key: str,
    read_owners: Tuple[str, ...] = (),
) -> str:
    try:
        when = relative_date(str(item.get("created_at") or ""))
    except (TypeError, ValueError, OverflowError) as exc:
        logger.warning(
            "sanae_mem: association provenance relative time failed (%s)",
            type(exc).__name__,
        )
        when = ""
    source = parse_source(item.get("source_context")) or {}
    kind = str(source.get("kind") or "unknown")
    certainty = str(source.get("certainty") or "unverified")
    origin = video_origin(source, watch_row=item.get("source_table") == "video")
    if public:
        label = f"公开，{origin.label}" if origin else "公开"
        bits = [label] + ([when] if when else [])
        if origin and origin.ref:
            bits.append(origin.ref)
        return "〔%s〕" % "，".join(bits)
    if item.get("shared"):
        return SHARED_TOPIC_LABEL
    fact_subject = str(item.get("fact_subject") or "")
    if is_other_person_source(source, fact_subject, owner_key, read_owners=read_owners):
        return SHARED_TOPIC_LABEL
    label = {
        "user_statement": "他说过的",
        "user_fact": "他的事",
        "self": "我经历过",
    }.get(str(item.get("attribution") or "")) or {
        "video": "视频里看到的",
        "maintainer": "你提过",
        "self": "我经历过",
        "system": "系统",
    }.get(kind, "来源不明")
    platform = (
        origin.label if origin else source_label(str(source.get("platform") or ""))
    )
    if platform and label:
        label = f"{label}·{platform}"
    bits = [part for part in (when, label) if part]
    if origin and origin.ref:
        bits.append(origin.ref)
    if certainty == "unverified" and kind not in {"maintainer", "self"}:
        bits.append("未核实")
    faded = gist_provenance(item, bits)
    if faded:
        return faded
    if not bits:
        return ""
    return "〔我记着的，%s〕" % "，".join(bits)


def association_body(
    item: dict,
    *,
    gap: bool,
    public: bool,
    budget: Optional[int] = None,
) -> str:
    text = recall_text(item)
    if not text:
        return ""
    if not public and item.get("shared"):
        return clip(text, budget)
    if not public and assistant_statement(item):
        statement = re.sub(r"^\[[^\]]+\]\s*", "", text)
        return clip(statement[:70] if gap else statement, budget)
    relationship = str(item.get("relationship") or "related")
    state = str(item.get("state") or "unknown")
    if gap:
        source_text = (
            str(item.get("summary") or text) if prefers_summary(item) else text
        )
        snippet = strip_lead(source_text)
        topic = str(item.get("topic") or "").strip()
        body = ("%s方面：" % topic if topic and topic != "其他" else "") + snippet
        return clip(body[:70], budget)
    lead = "同一件事：" if relationship == "same_event" else "相关："
    if public:
        if relationship == "same_event" and video_origin(
            parse_source(item.get("source_context")) or {},
            watch_row=item.get("source_table") == "video",
        ):
            lead = "同一个视频："
        return clip(lead + text, budget)
    if state == "history":
        discussed = item.get("asked") or item.get("asked_at")
        suffix = "（已聊过）" if discussed else "（过去的事）"
    else:
        suffix = {"ongoing": "（进行中）", "ended": "（已结束）"}.get(state, "")
    if prefers_summary(item):
        summary = strip_her_retreat_tail(str(item.get("summary") or text))
        return clip(lead + summary + suffix, budget)
    entries = timeline_entries(item)
    rendered = [entry_text(entry) for entry in entries]
    timeline = entries[0][1] if len(entries) == 1 else "；".join(rendered)
    body = lead + strip_her_retreat_tail(timeline) + suffix
    if budget is None or len(body) <= budget:
        return body
    return compact_timeline(entries, rendered, lead, suffix, budget)
