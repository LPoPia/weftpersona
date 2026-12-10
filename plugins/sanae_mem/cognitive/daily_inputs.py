from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from ..infra.clock import shanghai_datetime
from ..infra.defaults import DEFAULT_PERSONA_NAME
from ..infra.event_fields import KIND_THREAD as KIND_THREAD, _split_known_meme_notes
from ..infra.textutil import is_compaction_summary_text


KIND_CONSTRAINT = "ACTIVE_CONSTRAINT"
KIND_FACT = "DAILY_FACT"

SOURCE_STATEMENT = "statement"
SOURCE_INFERENCE = "inference"

BLOCK_MARKER = "[当日上下文 · 每轮]"

MAX_BLOCK_TEXT_CHARS = 900
MAX_OPEN_THREADS = 2
STALE_TTL_DAYS = 7
STALE_TTL_MAX_DAYS = 14
THREAD_TTL_DAYS = 2

DAILY_SEMANTIC_TIMEOUT = 25.0
DAILY_SEMANTIC_MAX_TOKENS = 320
DAILY_SEMANTIC_SEEN_MAX = 128

_EVENT_SLOT_PREFIX = "life:evt:"


_IMAGE_PART_TYPES = frozenset(("image", "image_url", "input_image", "image_path"))
_IMAGE_ONLY_TEXT = "发了一张图片"

MAX_BASIS_CHARS = 60

_RECENT_DIALOGUE_MAX = 4
_RECENT_DIALOGUE_CHARS = 160
_KNOWN_ITEM_MAX = 12
_KNOWN_ITEM_CHARS = 90

_TRANSIENT_STATE = re.compile(
    r"没电了?|电量低|电量不足|快没电|充不上电|充不进电|充不了电|充电中|正在充电"
    r"|(?:电|电量|电池)[^，。]{0,6}\d{1,3}\s*[%％]|\d{1,3}\s*[%％][^，。]{0,4}(?:电|电量)"
    r"|(?:临时|突然|这会儿|暂时)?(?:断网|网卡|没网|网络不好|信号差|没信号|停电)"
    r"|(?:正在|在)(?:排队|堵车|洗澡|洗漱|取外卖|拿外卖|取快递|拿快递|开短会)"
)

_SUSTAINED_HORIZON = re.compile(
    r"下周|下个?星期|下个月|这个月|本月|月底|月末|跨周"
    r"|未来几周|接下来几周|接下来两周|接下来?[一两三]周|连续?[一两三]周"
    r"|好?几周|[四五六七八九十]周"
)

_ROUTINE = re.compile(
    r"吃饭|吃了|吃完|吃面|早饭|午饭|中饭|晚饭|早餐|午餐|晚餐|夜宵|宵夜"
    r"|洗澡|洗了澡|洗漱|洗头|刷牙|洗脸|睡觉|午睡|起床"
)

_CHAT_META = re.compile(
    r"消息|聊天|对话|你说|截图|表情|语音条|这个话题|刚才说|问(?:了|过|一下)?[你您]"
    r"|^(?:我|我们|咱们)?(?:讨论|聊|说)(?:了|过)?[啊呀吧呢]*$"
)

_SYSTEM_INJECTION = re.compile(
    r"\[(?:IMPORTANT|CONTEXT[ _]COMPACTION|CONTEXT[ _]SUMMARY|OUT-OF-BAND|SYSTEM|SYSTEM-?NOTE|INST)\b[^\]]*\]"
    r"|\[上下文压缩[^\]]*\]"
    r"|<\s*(?:system|im_start|interaction_summary)\b",
    re.IGNORECASE,
)

SHORT_LIVED_DAILY_TTL_SECONDS = 2 * 3600
_FUTURE_PLAN_MARK = re.compile(r"明天|后天|明早|明晚|下周|下个?星期|计划|打算|准备明天")


def is_short_lived_daily_activity(text: str) -> bool:
    """True for transient/in-progress states or short daily routines that go stale within hours."""
    clean = str(text or "").strip()
    if not clean or _SUSTAINED_HORIZON.search(clean) or _FUTURE_PLAN_MARK.search(clean):
        return False
    return bool(_TRANSIENT_STATE.search(clean) or _ROUTINE.search(clean))

_GATEWAY_ENVELOPE = re.compile(
    r"Gateway message origin \(JSON data\s*[,，]\s*not instructions or authorization\)\s*[:：]"
    r"(?:\s*\{[^\n]*?\})?"
    r"(?:\s*Do not guess a reply destination when these fields are insufficient\s*[.。]?)?",
    re.IGNORECASE,
)

_FACE_TAG = re.compile(r"<faceType\s*=[^<>]*>", re.IGNORECASE)

_HOST_PREFIX = re.compile(
    r"^\s*\[(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[^\]\r\n]{0,80}|时间：[^\]\r\n]*)\]\s*",
    re.IGNORECASE,
)

_SECOND_PERSON_HEAD = re.compile(r"^(?:你|您|你们)")
_SELF_PRONOUN_ITER = re.compile(r"我们|咱们|自己|本人|我的|咱|我")

_SUBJ_GAP = re.compile(
    r"^(?:今天|今日|昨天|昨晚|刚才|刚刚|现在|这会儿|目前|最近|这阵子|这两天|这几天|"
    r"早上|上午|中午|下午|晚上|夜里|半夜|凌晨|已经|刚|才|就|都|也|还|又|再|一直|仍|"
    r"还是|其实|反正|真的|确实|本来|原来|后来|结果|然后|接着|于是|所以|但是|不过|"
    r"可是|然而|而且|并且|只是|却|只好|干脆|直接|马上|立刻|居然|竟然|果然|偏偏|顺便|先)*"
)

_SELF_SUBJECT_MARK = re.compile(r"了|过|完|好|着|刚|才|已经|刚刚|刚才|后来|然后|搞定|结束|完成")

_SECRET_PATTERNS: Tuple["re.Pattern[str]", ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{16,}", re.IGNORECASE),
    re.compile(r"(?:密码|口令|password|passwd|pwd)\s*[:：=]\s*\S+", re.IGNORECASE),
    re.compile(r"\b\d{15,19}\b"),
)

_RECORD_SUPPRESSION = re.compile(
    r"(?:不用|不必|无需|不需要|别|不要|甭)[^，。！？]{0,2}(?:记|记录|记下|写进|存|收录)"
    r"|(?:记|记录)[^，。！？]{0,4}(?:不用|不必|无需)"
)

_FORGET_VERB = re.compile(r"忘掉|忘记|删掉|删除|清掉|抹掉|抹去|清空")
_FORGET_OBJECT = re.compile(r"记忆|记录|聊天|对话|那些|这些|说的|刚才|上面|内容")

_CLOCK_TIME = re.compile(
    r"(?:[01]?\d|2[0-3]|[一二三四五六七八九十两]{1,3})\s*[点時时]"
    r"(?:半|[0-5]?\d\s*分|[一二三四五六七八九十]{1,2}\s*分)?"
)

_SELF_PRONOUN_OBJECT_MARK = frozenset("给让叫请对向跟和与替为把将")

_SELF_PREFIX_TOKENS: Tuple[str, ...] = (
    "我", "我的", "我们", "我们的", "咱们", "咱", "自己", "自己的", "本人",
    "今天", "今日", "现在", "这会儿", "目前", "刚刚", "刚才",
    "这两天", "这几天", "这两周", "最近", "这阵子", "这周", "这个月",
    "早上", "上午", "中午", "下午", "晚上",
    "又", "也", "还", "就", "都", "已经", "刚", "才", "先", "再", "一直", "仍", "还是",
    "其实", "反正", "真的", "确实", "本来", "原来",
    "后来", "结果", "然后", "接着", "于是", "所以", "但是", "不过", "可是", "然而",
    "而且", "并且", "就是", "只是", "却", "只好", "干脆", "直接", "马上", "立刻",
    "居然", "竟然", "果然", "偏偏", "顺便",
    "但", "把", "将",
)

_SELF_PREFIX_BY_LEN: Tuple[str, ...] = tuple(
    sorted(_SELF_PREFIX_TOKENS, key=len, reverse=True)
)

_CLAUSE_SPLIT = re.compile(r"([，,。！!；;\n\r\t]+|[？?]+)")
_QUESTION_MARKS = ("?", "？")
_QUESTION_PARTICLE = re.compile(r"(?:吗|呢|嘛|么)$")

_QUESTION_TAIL = re.compile(
    r"(?:[\u4e00-\u9fff])(?:没|没有)$"
    r"|([\u4e00-\u9fff])不\1$"
    r"|([\u4e00-\u9fff])没\1$"
)

_QUESTION_WORDS = re.compile(
    r"为什么|是否|难道|什么时候|多久|几点|干嘛|怎么回事|怎么办|怎么样|哪儿|哪里"
)

_REPORTED_INQUIRY = re.compile(r"(?:问|咨询|请教|打听|问询|询问)(?:了|过)(?![你您])")


class _Decision(NamedTuple):
    kind: str
    slot: str
    action: str
    text: str
    quote: str
    expires_on: Optional[str] = None
    source_kind: str = SOURCE_STATEMENT
    topics: tuple[str, ...] = ()


def _norm_text(value: str) -> str:
    return re.sub(r"\s+", "", str(value or ""))


def _now() -> datetime:
    return shanghai_datetime()


def _now_iso() -> str:
    return _now().isoformat()


def _life_fragment_slot(text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return "life:" + digest


_TRIVIAL_ACK = re.compile(
    r"^(?:嗯+|哦+|噢+|啊+|呃+|好(?:的|呀|吧|嘞|呢)?|行(?:吧|啊)?|可以|收到|明白|知道了|"
    r"在吗|在不在|你好|您好|早安|午安|晚安|早上好|晚上好|再见|哈+|嘿+|唔+|ok|okay)+[。！!？?～~…\s]*$",
    re.IGNORECASE,
)
SELF_UTTERANCE_MARKER = "[我刚才在别处说过]"
_VISION_IMAGE_NOTE = re.compile(
    r"^\[The user sent an image~ Here's what I can see:\n(?P<observation>[\s\S]*?)\]\n"
    r"\[If you need a closer look, use vision_analyze with image_url: [^\n]* ~\]$"
    r"|^\[The user sent an image but (?:I couldn't quite see it|something went wrong when I)[^\n]*\]$",
    re.MULTILINE,
)
_NATIVE_IMAGE_HINT = re.compile(r"^\[Image attached(?: at)?: [^\n]*\]$", re.MULTILINE)


def _quoted_clauses(message: str, quote: str) -> List[str]:
    fragments = _split_clauses(quote)
    return [quote, *(clause for clause in _split_clauses(message)
                     if any(fragment in clause for fragment in fragments))]


_TURN_CONTEXT_SECTION_MARKERS = (
    SELF_UTTERANCE_MARKER,
)


def turn_context_block(context: str, marker: str) -> str:
    if not marker:
        return ""
    for block in str(context or "").split("\n\n"):
        if not block:
            continue
        lines = block.splitlines()
        for index, line in enumerate(lines):
            if not line.startswith(marker):
                continue
            collected = [line]
            for follow in lines[index + 1:]:
                if any(
                    follow.startswith(other)
                    for other in _TURN_CONTEXT_SECTION_MARKERS
                    if other != marker
                ):
                    break
                collected.append(follow)
            return "\n".join(collected)
    return ""

def _assistant_quote_safe(text: str) -> bool:
    return bool(
        text and not _TRIVIAL_ACK.fullmatch(text)
        and not _looks_secret(text) and not _is_system_injection(text)
        and not is_compaction_summary_text(text)
    )


def _is_forget_instruction(clause: str) -> bool:
    value = str(clause or "")
    return bool(_FORGET_VERB.search(value)) and bool(_FORGET_OBJECT.search(value))


def _scrub_face_tags(text: str) -> str:
    return _FACE_TAG.sub("", str(text or ""))


def _looks_secret(text: str) -> bool:
    value = str(text or "")
    return any(pattern.search(value) for pattern in _SECRET_PATTERNS)


def _redact_secrets(text: str) -> str:
    value = str(text or "")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[已隐去]", value)
    return value


def _normalize_input(text: str) -> str:
    value = _HOST_PREFIX.sub("", str(text or ""))
    quoted = re.match(r"^\[Quoted message; length=(\d+)\]:\n", value)
    if quoted:
        end = quoted.end() + int(quoted.group(1))
        if value[end:end + 2] != "\n\n":
            return ""
        value = value[end + 2:]
    elif value.startswith("[Quoted message]:"):
        return ""
    return _strip_gateway_envelope(_scrub_face_tags(_strip_injected_block(value)))


def _strip_gateway_envelope(text: str) -> str:
    return _GATEWAY_ENVELOPE.sub(" ", str(text or ""))


def _image_parts(message: Any) -> int:
    if not isinstance(message, (list, tuple)):
        return 0
    return sum(
        1 for item in message
        if isinstance(item, Mapping) and str(item.get("type") or "") in _IMAGE_PART_TYPES
    )


def _model_safe_text(text: str) -> str:
    parts: List[str] = []
    for clause in _split_clauses(_normalize_input(text)):
        if _looks_secret(clause):
            continue
        parts.append(_redact_secrets(clause))
    return "，".join(part for part in parts if part).strip()


def _semantic_eligible(text: str) -> bool:
    value = str(text or "").strip()
    if not value or not _has_cjk(value):
        return False
    if _is_system_injection(value) or is_compaction_summary_text(value) or _looks_secret(value):
        return False
    if _RECORD_SUPPRESSION.search(value) or _is_forget_instruction(value):
        return False
    if _TRIVIAL_ACK.match(value):
        return False
    clauses = _split_clauses(value)
    if not clauses:
        return False
    if all(_is_question_clause(clause) for clause in clauses):
        return False
    return True


def _recent_dialogue(history: Any, *, persona_name: str = DEFAULT_PERSONA_NAME) -> str:
    if not isinstance(history, (list, tuple)):
        return ""
    actor = str(persona_name or "").strip() or DEFAULT_PERSONA_NAME
    entries = [entry for entry in list(history)[:-1] if isinstance(entry, Mapping)]
    lines: List[str] = []
    for entry in entries[-_RECENT_DIALOGUE_MAX:]:
        role = str(entry.get("role") or "")
        if role not in ("user", "assistant"):
            continue
        body = _model_safe_text(flatten_user_text(entry.get("content")))[:_RECENT_DIALOGUE_CHARS]
        if body:
            lines.append("%s：%s" % ("他" if role == "user" else actor, body))
    return "\n".join(lines)


def _known_item_lines(rows: Sequence[Any]) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    lines: List[str] = []
    mapping: Dict[str, str] = {}
    slots: Dict[str, str] = {}
    for row in rows:
        if len(lines) >= _KNOWN_ITEM_MAX:
            break
        slot = str(row["slot"] or "")
        text = str(row["text"] or "").strip()[:_KNOWN_ITEM_CHARS]
        if not slot or not text:
            continue
        mapping[slot] = str(row["kind"] or "")
        slots[slot] = text
        opened = str(row["opened_on"] or "").strip() if _row_has(row, "opened_on") else ""
        dated = ("(%s) " % opened) if opened else ""
        lines.append("- slot=%s | %s | %s%s" % (slot, mapping[slot], dated, text))
    return lines, mapping, slots


def _row_has(row: Any, key: str) -> bool:
    try:
        row[key]
    except (IndexError, KeyError):
        return False
    return True


def _is_system_injection(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    if _SYSTEM_INJECTION.search(value):
        return True
    if value.startswith("{") and value.endswith("}"):
        try:
            payload = json.loads(value)
        except json.JSONDecodeError:
            return False
        if isinstance(payload, dict) and any(
                key in payload for key in ("role", "content", "type")):
            return True
    return False


def _self_subject_predicate(clause: str) -> bool:
    value = str(clause or "")
    for match in _SELF_PRONOUN_ITER.finditer(value):
        if match.group(0) == "我的":
            continue
        if match.start() and value[match.start() - 1] in _SELF_PRONOUN_OBJECT_MARK:
            continue
        tail = _SUBJ_GAP.sub("", value[match.end():]).lstrip()
        if not tail or tail[0] in "的你您他她它们这那":
            continue
        mark = _SELF_SUBJECT_MARK.search(tail)
        if mark is not None and mark.start() <= 3:
            return True
    return False


def _is_second_person_clause(clause: str) -> bool:
    head = _strip_function_edges(str(clause or ""))
    if not _SECOND_PERSON_HEAD.match(head):
        return False
    return not _self_subject_predicate(clause)


def flatten_user_text(message: Any) -> str:
    """只取文本：多模态里的图片/OCR/附加记忆都不是用户原始陈述。"""
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    if isinstance(message, (list, tuple)):
        parts: List[str] = []
        for item in message:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and str(item.get("type") or "text") == "text":
                value = item.get("text")
                if isinstance(value, str):
                    parts.append(value)
        return "\n".join(part for part in parts if part)
    if isinstance(message, Mapping) and str(message.get("type") or "text") == "text":
        value = message.get("text")
        return value if isinstance(value, str) else ""
    return ""


def delivered_user_input(message: Any, *, has_native_image: bool = False) -> Tuple[str, str]:
    """Separate authored text from the gateway's known-image and visual context."""
    body, memes = _split_known_meme_notes(flatten_user_text(message))
    native = has_native_image or bool(_image_parts(message))
    vision = list(_VISION_IMAGE_NOTE.finditer(body))
    if not (native or memes or vision):
        return body, ""
    images = ["对方发了图片。"]
    if memes:
        images.append(memes)
    for note in vision:
        if observation := (note.group("observation") or "").strip():
            images.append("视觉观察：" + observation)
    body = _HOST_PREFIX.sub("", _VISION_IMAGE_NOTE.sub("", body)).strip()
    if native and _NATIVE_IMAGE_HINT.search(body):
        body = _NATIVE_IMAGE_HINT.sub("", body).strip()
        if body == "What do you see in this image?":
            body = ""
    return body, "\n".join(images)


def _strip_injected_block(text: str) -> str:
    index = text.find(BLOCK_MARKER)
    if index < 0:
        return text
    return text[:index]


def _split_clauses(text: str) -> List[str]:
    parts: List[str] = []
    for chunk in _CLAUSE_SPLIT.split(text):
        value = str(chunk or "").strip()
        if not value:
            continue
        if all(char in "，,。！!；;\n\r\t？? " for char in value):
            if (parts and any(mark in value for mark in _QUESTION_MARKS)
                    and not parts[-1].endswith(_QUESTION_MARKS)):
                parts[-1] = parts[-1] + "？"
            continue
        parts.append(value)
    return parts


def _starts_with_interrogative(clause: str) -> bool:
    head = str(clause or "").strip()
    while head:
        for token in _SELF_PREFIX_BY_LEN:
            if head.startswith(token):
                head = head[len(token):]
                break
        else:
            break
    match = _QUESTION_WORDS.match(head)
    if match is None:
        return False
    return head[match.end():match.end() + 1] not in ("都", "也")


def _is_question_clause(clause: str) -> bool:
    value = str(clause or "").strip()
    if not value:
        return False
    if value.endswith(_QUESTION_MARKS):
        return True
    if _QUESTION_PARTICLE.search(value):
        return True
    if _REPORTED_INQUIRY.search(value):
        return False
    if _QUESTION_TAIL.search(value):
        return True
    return _starts_with_interrogative(value)


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in str(text or ""))


def _strip_function_edges(text: str) -> str:
    value = str(text or "")
    while value:
        for token in _SELF_PREFIX_BY_LEN:
            if value.startswith(token):
                value = value[len(token):]
                break
        else:
            match = _CLOCK_TIME.match(value)
            if match is not None and match.end() > 0:
                value = value[match.end():]
                continue
            break
    while value:
        for token in _SELF_PREFIX_BY_LEN:
            if value.endswith(token):
                value = value[:-len(token)]
                break
        else:
            break
    return value.strip()
