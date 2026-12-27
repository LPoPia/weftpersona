from __future__ import annotations

import datetime
import hashlib
import importlib
import logging
import os
import re
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .chat_scope import _owner_key as _owner_key
from .chat_scope import current_chat_scope
from .contracts import ViveMindError
from .status_store import report_component_failure

logger = logging.getLogger(__name__)


_EMBED_MODEL_SUBDIR = "models/bge-base-zh-v1.5"
_EMBED_LEGACY_MODEL_SUBDIR = "models/bge-small-zh-v1.5"
_EMBED_MODEL_SUBDIRS = (_EMBED_MODEL_SUBDIR, _EMBED_LEGACY_MODEL_SUBDIR)
_EMBED_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
_EMBED_MAX_TOKENS = 512
_WRITE_IMPORTANCE_FLOOR = 0.45
_IMPORTANCE_CEILING = 0.95

_RECALL_LEXICAL_WEIGHT = 0.65
_RECALL_SEMANTIC_WEIGHT = 0.35
_RECALL_RECENCY_WEIGHT = 0.15
_RECALL_RECENCY_DECAY_DAYS = 30

# Shared by lifecycle distillation; these labels are not used to admit private turns.
_EMOTION_WORDS = ("烦", "累", "崩溃", "焦虑", "开心", "难过", "失眠")
_RELATION_WORDS = (
    "内心",
    "走进",
    "珍视",
    "庇护",
    "重要的人",
    "珍惜",
    "深处",
    "信任",
    "依靠",
)

_EXPLICIT_INJECT_MIN_RELEVANCE = 0.34
_EXPLICIT_INJECT_MIN_SEMANTIC = 0.60

_GAP_RECALL_WINDOW_DAYS = 14
_INJECTION_RECALL_WINDOW_DAYS = 30

_CONFIDENCE_DECAY_AFTER_DAYS = 30
_DEFAULT_EVENT_TTL_DAYS = 14

_GAP_INJECT_MAX_CHARS = 100
_EXPLICIT_PAST_WORDS = (
    "上次",
    "之前",
    "那天",
    "那个",
    "还记得吗",
    "还记得",
    "我说过",
    "提过",
)
_TRIVIAL_MESSAGES = (
    "你好",
    "您好",
    "嗨",
    "哈喽",
    "在吗",
    "早",
    "早安",
    "晚安",
    "嗯",
    "嗯嗯",
    "哦",
    "好",
    "好的",
)
_BUSY_WORDS = (
    "忙",
    "工作",
    "开会",
    "加班",
    "赶工",
    "赶时间",
    "没空",
    "先处理",
    "晚点聊",
)
_CONFLICT_WORDS = ("吵架", "争吵", "冲突", "闹矛盾", "分手", "绝交")
_DISTILL_TOPICS = {"关系", "身份", "偏好"}
_SYSTEM_META_WORDS = (
    "系统提示",
    "提示词",
    "工具调用",
    "数据库记录",
    "服务器状态",
    "服务器部署",
    "部署完成",
    "运维任务",
    "日志输出",
    "报错信息",
    "API调用",
    "token用量",
    "上下文窗口",
    "cron任务",
    "插件配置",
)
_CN_RE = re.compile(r"[\u3400-\u9fff]")
_CN_RUN_RE = re.compile(r"[\u3400-\u9fff]+")
_EN_RE = re.compile(r"[A-Za-z0-9_]+")
_META_TOKEN_RE = re.compile(
    r"\b(?:hermes|harness|codex|cron|plugin|token|provider|user\.md|memory\.md|memory|user)\b",
    re.IGNORECASE,
)
_META_EXCLUDE_WORDS = (
    "记忆系统",
    "事件流",
    "蒸馏",
    "蒸馏层",
    "插件",
    "情绪模块",
    "记忆温度",
    "增添情绪",
    "影响后续言行",
)

_NOISE_OBSERVE_RE = re.compile(
    r"(?:^(?:用户|对方|她|他)(?:提及|转述|表示|回应)|语气(?:中|里)?(?:带着|透着|显出))"
)
_DEV_ROUTING_NOTE_RE = re.compile(
    r"(?:(?:这条|本条|该条)属于|(?:待|等)\s*[A-Za-z0-9_.-]+\.(?:md|py|json|ya?ml)\b|落地后分流|分流(?:进|到))"
)
_TOOL_WHISPER_HEAD_RE = re.compile(
    r"^(?:先)?(?:获取|查询|读取|调取|取)(?:一下)?(?:当前|现在|系统)?(?:的)?(?:时间|日期|时间戳)(?=[，,。！!；;\s]|$)"
)
_ONEOFF_QUERY_MARKERS = (
    "的价格",
    "多少钱",
    "什么价格",
    "价格多少",
    "收费标准",
    "哪个好",
    "哪个划算",
    "值不值得",
    "性价比",
    "贵不贵",
)
_ONEOFF_QUERY_HEAD_RE = re.compile(
    r"^(?:帮我|请|麻烦|替我)?(?:对比|比较|比一比|查一下|查查|看看|看下|搜一下|算一下|问一下)"
)
_ENTRUST_WORDS = ("记住", "记得", "别忘了", "记一下", "记下", "要记", "记着")
_SELFFOOTNOTE_RECORD_RE = re.compile(r"(?:留档|记档|存档|留底|备案|记录在案)")
_SELFFOOTNOTE_MODAL_RE = re.compile(
    r"(?:必须|一定|切记|每次|一律|很重要|重要|无论如何)"
)
_SELFFOOTNOTE_DEICTIC_RE = re.compile(
    r"(?:^(?:毕竟|反正|总之)?\s*(?:这种|这类|这些|这点|这事|这件事)|(?:这种|这类|这些|这点|这事|这件事)[^，。]{0,8}(?:重要|必须|一定|留档|存档))"
)


def _has_system_meta(text: str) -> bool:
    if _META_TOKEN_RE.search(text):
        return True
    return any(word in text for word in _META_EXCLUDE_WORDS) or any(
        word in text for word in _SYSTEM_META_WORDS
    )


def _is_oneoff_query(text: str) -> bool:
    if any(word in text for word in _ENTRUST_WORDS):
        return False
    if not any(marker in text for marker in _ONEOFF_QUERY_MARKERS):
        return False
    return bool(_ONEOFF_QUERY_HEAD_RE.search(text.strip()))


def _is_self_footnote(text: str, *, relax_deictic: bool) -> bool:
    if any(word in text for word in _ENTRUST_WORDS) or any(
        word in text for word in _EMOTION_WORDS
    ):
        return False
    if not (
        _SELFFOOTNOTE_RECORD_RE.search(text) and _SELFFOOTNOTE_MODAL_RE.search(text)
    ):
        return False
    return relax_deictic or bool(_SELFFOOTNOTE_DEICTIC_RE.search(text))


def _noise_shape(text: str, *, relax_deictic: bool = False) -> bool:
    if not text:
        return False
    stripped = text.strip()
    if _TOOL_WHISPER_HEAD_RE.search(stripped):
        return True
    if _is_oneoff_query(stripped):
        return True
    if _NOISE_OBSERVE_RE.search(stripped):
        return True
    if _DEV_ROUTING_NOTE_RE.search(stripped):
        return True
    return _is_self_footnote(stripped, relax_deictic=relax_deictic)


def _bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _candidate_text(raw: str) -> str:
    return re.sub(r"^\[[^]]+\]\s*", "", raw).strip()


def _tokens(text: str) -> List[str]:
    chinese = "".join(_CN_RE.findall(text))
    parts = [chinese[i : i + 2] for i in range(max(0, len(chinese) - 1))]
    if len(chinese) == 1:
        parts.append(chinese)
    parts.extend(word.lower() for word in _EN_RE.findall(text))
    return parts


def _contiguous_tokens(text: str) -> List[str]:
    """Tokenize contiguous CJK runs and lowercased ASCII words without cross-gap bigrams."""
    low = text.lower()
    parts: List[str] = []
    for run in _CN_RUN_RE.findall(low):
        if len(run) == 1:
            parts.append(run)
        else:
            parts.extend(run[i : i + 2] for i in range(len(run) - 1))
    parts.extend(word.lower() for word in _EN_RE.findall(low))
    return parts


def event_topic(text: str) -> str:
    return "其他"


def event_keywords(text: str) -> str:
    return " ".join(list(dict.fromkeys(_tokens(text)))[:16])


# BGE 的检索前缀只加在问句侧，文档侧不加。
EmbedDirLike = str | os.PathLike[str]


@dataclass(frozen=True)
class _EmbedRuntime:
    dir: str
    model_subdir: str
    session: Any
    tokenizer: Any
    numpy: Any
    inputs: Tuple[str, ...]


@dataclass
class _EmbedSlot:
    lock: threading.RLock = field(default_factory=threading.RLock)
    runtime: _EmbedRuntime | None = None
    load_error: str = ""


_EMBED_LOCK = threading.RLock()
_EMBED_SLOTS: Dict[str, _EmbedSlot] = {}
_EMBED_ADDED_SITE_DIRS: set[str] = set()


def _normalize_embed_dir(data_dir: EmbedDirLike) -> str:
    raw = os.fspath(data_dir)
    return str(Path(raw).expanduser().resolve()) if raw else ""


def _get_or_create_embed_slot(norm_dir: str) -> _EmbedSlot:
    with _EMBED_LOCK:
        slot = _EMBED_SLOTS.get(norm_dir)
        if slot is None:
            slot = _EmbedSlot()
            _EMBED_SLOTS[norm_dir] = slot
        return slot


def reset_embedding_state(data_dir: EmbedDirLike | None = None) -> None:
    if data_dir is None:
        with _EMBED_LOCK:
            _EMBED_SLOTS.clear()
            _EMBED_ADDED_SITE_DIRS.clear()
        return
    norm_dir = _normalize_embed_dir(data_dir)
    if not norm_dir:
        return
    with _EMBED_LOCK:
        _EMBED_SLOTS.pop(norm_dir, None)
        prefix = norm_dir + os.sep
        _EMBED_ADDED_SITE_DIRS.difference_update(
            {
                path
                for path in _EMBED_ADDED_SITE_DIRS
                if path == norm_dir or path.startswith(prefix)
            }
        )


def configure_embedding(directory: Path, configured: str) -> None:
    import site as _site
    import sys as _sys

    base = directory / "venv"
    candidates = [
        base
        / sub
        / f"python{_sys.version_info.major}.{_sys.version_info.minor}"
        / "site-packages"
        for sub in ("lib", "lib64")
    ]
    if configured:
        candidates.insert(0, Path(configured).expanduser())
    with _EMBED_LOCK:
        added = False
        for candidate in candidates:
            candidate_str = str(candidate)
            if candidate_str in _EMBED_ADDED_SITE_DIRS:
                continue
            if candidate.is_dir():
                _site.addsitedir(candidate_str)
                _EMBED_ADDED_SITE_DIRS.add(candidate_str)
                added = True
        if added:
            importlib.invalidate_caches()


def _resolve_embed_model(directory: Path) -> Optional[Tuple[str, Path, Path]]:
    """Resolve FP32 model.onnx + tokenizer.json, preferring bge-base over legacy bge-small."""
    for subdir in _EMBED_MODEL_SUBDIRS:
        model_dir = directory / subdir
        model_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        if model_path.is_file() and tokenizer_path.is_file():
            return subdir, model_path, tokenizer_path
    return None


def active_embed_model_subdir(data_dir: EmbedDirLike) -> str:
    """Return the loaded or resolved embedding model subdir (empty if unavailable)."""
    directory = _normalize_embed_dir(data_dir)
    if not directory:
        return ""
    slot = _get_or_create_embed_slot(directory)
    with slot.lock:
        if slot.runtime is not None:
            return slot.runtime.model_subdir
    resolved = _resolve_embed_model(Path(directory))
    return resolved[0] if resolved is not None else ""


def _load_embedder(directory: str) -> _EmbedRuntime | None:
    slot = _get_or_create_embed_slot(directory)
    with slot.lock:
        if slot.load_error or slot.runtime is not None:
            return slot.runtime
        try:
            resolved = _resolve_embed_model(Path(directory))
            if resolved is None:
                slot.load_error = "model_missing"
                logger.warning(
                    "sanae_mem: 本地语义模型文件缺失，跳过语义检索（dir=%s, model=%s）",
                    directory,
                    _EMBED_MODEL_SUBDIR,
                )
                return None
            model_subdir, model_path, tokenizer_path = resolved
            _np = importlib.import_module("numpy")
            _ort = importlib.import_module("onnxruntime")
            _Tokenizer = importlib.import_module("tokenizers").Tokenizer

            options = _ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.graph_optimization_level = (
                _ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            session = _ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            tokenizer = _Tokenizer.from_file(str(tokenizer_path))
            tokenizer.enable_truncation(max_length=_EMBED_MAX_TOKENS)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
            runtime = _EmbedRuntime(
                directory,
                model_subdir,
                session,
                tokenizer,
                _np,
                tuple(item.name for item in session.get_inputs()),
            )
            logger.info(
                "sanae_mem: 本地语义模型已加载（dir=%s, model=%s）",
                directory,
                model_subdir,
            )
            slot.runtime = runtime
            return runtime
        except Exception as exc:
            slot.load_error = type(exc).__name__
            logger.warning(
                "sanae_mem: 本地语义模型不可用，跳过语义检索（dir=%s, err=%s）",
                directory,
                slot.load_error,
            )
            return None


def _onnx_embed(texts: List[str], *, directory: str) -> Optional[List[List[float]]]:
    runtime = _load_embedder(directory)
    if runtime is None:
        return None
    if not texts:
        return []
    try:
        numpy = runtime.numpy
        encoded = runtime.tokenizer.encode_batch(list(texts))
        ids = numpy.array([item.ids for item in encoded], dtype=numpy.int64)
        mask = numpy.array([item.attention_mask for item in encoded], dtype=numpy.int64)
        feed: Dict[str, Any] = {}
        if "input_ids" in runtime.inputs:
            feed["input_ids"] = ids
        if "attention_mask" in runtime.inputs:
            feed["attention_mask"] = mask
        if "token_type_ids" in runtime.inputs:
            feed["token_type_ids"] = numpy.zeros_like(ids)
        output = runtime.session.run(None, feed)
        hidden = numpy.asarray(output[0], dtype=numpy.float32)
        pooled = hidden[:, 0]  # bge 系：cls 池化
        norm = numpy.clip(numpy.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
        return (pooled / norm).astype(numpy.float32).tolist()
    except Exception as exc:
        logger.warning(
            "sanae_mem: 本地语义模型推理失败，本次跳过语义检索（dir=%s, err=%s）",
            runtime.dir,
            type(exc).__name__,
        )
        _report_embedding_failure(
            runtime.dir, stage="inference", error=type(exc).__name__
        )
        return None


def _embed_text(
    text: str,
    *,
    query: bool = False,
    data_dir: EmbedDirLike,
) -> Tuple[List[float], bool]:
    directory = _normalize_embed_dir(data_dir)
    if not directory:
        return [], False
    payload = [(_EMBED_QUERY_PREFIX + text) if query else text]
    vectors = _onnx_embed(payload, directory=directory)
    if vectors and vectors[0]:
        return vectors[0], True
    slot = _get_or_create_embed_slot(directory)
    if slot.load_error:
        _report_embedding_failure(directory, stage="load", error=slot.load_error)
    return [], False


def _report_embedding_failure(directory: str, *, stage: str, error: str) -> None:
    report_component_failure(
        Path(directory),
        "embedding",
        stage=stage,
        error=error,
        session_id=current_chat_scope().session_id,
    )


def embed_batch(
    texts: List[str], *, data_dir: EmbedDirLike
) -> Optional[List[List[float]]]:
    directory = _normalize_embed_dir(data_dir)
    if not directory:
        return None
    if not texts:
        return []
    vectors = _onnx_embed(texts, directory=directory)
    if vectors is None:
        slot = _get_or_create_embed_slot(directory)
        if slot.load_error:
            _report_embedding_failure(directory, stage="load", error=slot.load_error)
        return None
    return vectors


def _embed(text: str, *, data_dir: EmbedDirLike) -> List[float]:
    return _embed_text(text, data_dir=data_dir)[0]


def _embed_query(text: str, *, data_dir: EmbedDirLike) -> List[float]:
    return _embed_text(text, query=True, data_dir=data_dir)[0]


def _pack_vector(vector: List[float] | None) -> bytes | None:
    return struct.pack(f"<{len(vector)}f", *vector) if vector else None


def _unpack_vector(blob: bytes | None, dimensions: int) -> list[float]:
    if not blob or len(blob) != dimensions * 4:
        return []
    return list(struct.unpack(f"<{dimensions}f", blob))


def _cosine(left: List[float], right: List[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right))


def _fingerprint(text: str) -> str:
    normalized = re.sub(r"\W+", "", text, flags=re.UNICODE).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


HOME_ENV = "HERMES_HOME"
HOME_OVERRIDE_ENV = "HERMES_HOME_OVERRIDE"

_HOME_DIAG_NAME = "home-resolution.log"

_HOME_DIAG_LOGGED = False


class HermesHomeConflict(ViveMindError, RuntimeError):
    """`HERMES_HOME` 与 `HERMES_HOME_OVERRIDE` 指向不同路径：不猜，直接停。"""


def _norm_home(value: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(value))))


def _env_home(name: str) -> str:
    return str(os.environ.get(name) or "").strip()


def _home_env_conflict():
    primary = _env_home(HOME_ENV)
    override = _env_home(HOME_OVERRIDE_ENV)
    if primary and override and _norm_home(primary) != _norm_home(override):
        raise HermesHomeConflict(
            "%s=%s 与 %s=%s 指向不同路径；根目录不唯一时拒绝启动，"
            "请让两者指向同一目录，或清掉其中之一。"
            % (HOME_ENV, primary, HOME_OVERRIDE_ENV, override)
        )
    return primary, override


def hermes_home(explicit: Any = None) -> str:
    """按固定优先级解析 Hermes 根目录，返回绝对路径串（唯一真源）。"""
    primary, override = _home_env_conflict()
    if explicit:
        return os.path.abspath(os.path.expanduser(str(explicit)))
    process_default = primary or override
    try:
        from . import host_bridge as _hb

        home = _hb.get_hermes_home(process_default=process_default)
        return os.path.abspath(os.path.expanduser(str(home)))
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.warning(
            "sanae_mem: hermes_home bridge lookup failed (%s)", type(exc).__name__
        )
    return os.path.abspath(
        os.path.expanduser(process_default or str(Path.home() / ".hermes"))
    )


def record_home_resolution(
    explicit: Any = None, resolved: Any = None, *, log_dir: Any = None
) -> str:
    """把"这次根目录从哪来、解析成什么"记一行（每进程一次，只有路径没有正文）。

    观察面不是必需的：留痕失败一律吞掉，绝不影响启动。
    """
    global _HOME_DIAG_LOGGED
    if _HOME_DIAG_LOGGED:
        return ""
    _HOME_DIAG_LOGGED = True
    try:
        home = str(resolved) if resolved else hermes_home(explicit)
        primary = _env_home(HOME_ENV)
        override = _env_home(HOME_OVERRIDE_ENV)
        source = (
            "explicit"
            if explicit
            else HOME_ENV
            if primary
            else HOME_OVERRIDE_ENV
            if override
            else "home-default"
        )
        line = "at=%s source=%s resolved=%s %s=%s %s=%s\n" % (
            datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            source,
            home,
            HOME_ENV,
            primary or "-",
            HOME_OVERRIDE_ENV,
            override or "-",
        )
        target = Path(str(log_dir)) if log_dir else Path(home) / "sanae-mem"
        target.mkdir(parents=True, exist_ok=True)
        with (target / _HOME_DIAG_NAME).open("a", encoding="utf-8") as handle:
            handle.write(line)
        return line
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        logger.warning(
            "sanae_mem: home resolution diagnostic write failed (%s)",
            type(exc).__name__,
        )
        return ""


def reset_home_diagnostics() -> None:
    global _HOME_DIAG_LOGGED
    _HOME_DIAG_LOGGED = False


COMPACTION_SUMMARY_PREFIXES: tuple[str, ...] = (
    "[context compaction",
    "[context summary]",
    "[上下文压缩",
    "## 会话压缩摘要",
)
_COMPACTION_DELIMITER = "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]"
_COMPACTION_XML_RE = re.compile(
    r"<\s*(?:summary|interaction_summary)\b[\s\S]{0,4000}</\s*(?:summary|interaction_summary)\s*>",
    re.IGNORECASE,
)


def is_compaction_summary_text(text: str) -> bool:
    """True when ``text`` is a structured English or Chinese context-compaction summary block."""
    stripped = str(text or "").lstrip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith(COMPACTION_SUMMARY_PREFIXES):
        return True
    if _COMPACTION_DELIMITER in stripped:
        tail = stripped.split(_COMPACTION_DELIMITER, 1)[1].lstrip().lower()
        if tail.startswith(COMPACTION_SUMMARY_PREFIXES):
            return True
    if "<interaction_summary>" in lowered or (
        "<summary>" in lowered
        and "</summary>" in lowered
        and _COMPACTION_XML_RE.search(stripped)
    ):
        return True
    return False
