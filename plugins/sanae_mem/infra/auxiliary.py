from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

from sanae_mem.infra.decision_client import (
    DecisionConfig,
    DecisionEngine,
    DecisionError,
    DecisionQuestion,
    DecisionResult,
    create_decision_engine,
)

from .status_store import write_component_status

_COMPLETION_ERRORS: tuple[type[Exception], ...] = (OSError, RuntimeError)
try:
    from openai import OpenAIError
except ModuleNotFoundError as exc:
    if exc.name != "openai":
        raise
else:
    _COMPLETION_ERRORS += (OpenAIError,)

logger = logging.getLogger(__name__)

# The optional decision engine handles closed choices. Daily Flash writes text and
# handles fallback assessments, so select a low-latency model with thinking disabled.
# Reserve the extract route for infrequent semantic and evidence reviews.
TASK = "sanae_extract"
DAILY_TASK = "sanae_daily_flash"
EXTRACT_MIN_TOKENS = 4096
EXTRACT_MIN_TIMEOUT = 60.0


def configured_decision_engine(
    config: DecisionConfig, *, data_dir: Path
) -> DecisionEngine | None:
    if not config.enabled:
        return None
    api_key = os.environ.get(config.api_key_env, "").strip()
    if not api_key:
        logger.warning(
            "sanae_mem: decision slot disabled category=missing_api_key key_env=%s",
            config.api_key_env,
        )
        write_component_status(
            data_dir, "decision", ok=False, stage="configure", error="missing_api_key"
        )
        return None
    return create_decision_engine(config, api_key=api_key)


def decide(
    engine: DecisionEngine,
    input_text: str,
    questions: tuple[DecisionQuestion, ...],
    *,
    data_dir: Path,
    timeout_seconds: float | None = None,
) -> DecisionResult:
    """Run a closed decision and account for one failure or recovery in this profile."""
    try:
        result = engine.decide(input_text, questions, timeout_seconds=timeout_seconds)
    except DecisionError as exc:
        if exc.error_code:
            logger.warning(
                "sanae_mem: decision request failed category=%s status=%s code=%s latency_ms=%d",
                exc.category,
                exc.status_code,
                exc.error_code,
                exc.latency_ms,
            )
        else:
            logger.warning(
                "sanae_mem: decision request failed category=%s status=%s latency_ms=%d",
                exc.category,
                exc.status_code,
                exc.latency_ms,
            )
        details: dict[str, object] = {
            "status_code": exc.status_code,
            "latency_ms": exc.latency_ms,
        }
        if exc.error_code:
            details["error_code"] = exc.error_code
        write_component_status(
            data_dir,
            "decision",
            ok=False,
            stage="request",
            error=exc.category,
            transport=True,
            track_recovery=True,
            details=details,
        )
        raise
    write_component_status(
        data_dir,
        "decision",
        ok=True,
        stage="request",
        transport=True,
        track_recovery=True,
        details={"latency_ms": result.latency_ms},
    )
    return result


@runtime_checkable
class TextReply(Protocol):
    @property
    def text(self) -> str: ...


class AuxiliaryModel(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        /,
        *,
        task: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        purpose: str,
    ) -> TextReply | str | None: ...


def _load_braced_json(text: str) -> Any | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    return json.loads(text[start : end + 1])


def try_load_braced_json(text: str) -> dict[str, object] | None:
    """Decode the outermost JSON object from *text*, returning ``None`` on malformed payloads."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        item = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return {str(k): v for k, v in item.items()} if isinstance(item, dict) else None


def register(ctx: Any) -> Any:
    """Register the offline evidence and long-term memory review slot."""
    ctx.register_auxiliary_task(
        TASK,
        display_name="ViveMind 离线记忆审核",
        description="核实原话证据、整理长期记忆与冷降级（可选独立慢槽，未配置时默认回退主脑兜底）",
        defaults={
            "reasoning_effort": "low",
            "timeout": EXTRACT_MIN_TIMEOUT,
        },
    )
    from .host_bridge import host_function

    resolve = host_function("resolve_plugin_context")
    if not hasattr(ctx, "llm") and resolve is not None:
        resolved = resolve(ctx, plugin_id="sanae_mem")
        if resolved is not None:
            ctx = resolved
    return ctx.llm


def register_daily(ctx: Any) -> None:
    """Register the high-frequency daily text slot (recommend DeepSeek V4.1 Flash, reasoning_effort='none')."""
    ctx.register_auxiliary_task(
        DAILY_TASK,
        display_name="ViveMind 每日记忆与内心延续 Flash",
        description="每日记忆整理、心里话续写及判轴回退（推荐 DeepSeek V4.1 Flash 关思考；勿配强制思考或笨重模型）",
        defaults={
            "provider": "deepseek",
            "model": "deepseek-flash",
            "base_url": "https://api.deepseek.com/v1",
            "api_mode": "chat_completions",
            "reasoning_effort": "none",
            "timeout": 25,
            "no_main_fallback": True,
        },
    )


def complete_simple(
    llm: Any,
    messages: list[dict],
    *,
    temperature: float,
    max_tokens: int,
    timeout: float,
    failure_message: str,
    purpose: Optional[str] = None,
) -> Optional[Any]:
    """Call the Flash slot directly; Hermes resolves its model and transport."""
    return _complete(
        llm,
        messages,
        task=DAILY_TASK,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        failure_message=failure_message,
        purpose=purpose,
    )


def complete_complex(
    llm: Any,
    messages: list[dict],
    *,
    temperature: float,
    max_tokens: int,
    timeout: float,
    failure_message: str,
    purpose: Optional[str] = None,
) -> Optional[Any]:
    """Call sanae_extract with enough room for reasoning and the structured answer."""
    return _complete(
        llm,
        messages,
        task=TASK,
        temperature=temperature,
        max_tokens=max(max_tokens, EXTRACT_MIN_TOKENS),
        timeout=max(timeout, EXTRACT_MIN_TIMEOUT),
        failure_message=failure_message,
        purpose=purpose,
    )


def _complete(
    llm: Any,
    messages: list[dict],
    *,
    task: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    failure_message: str,
    purpose: str | None,
) -> Any | None:
    if llm is None:
        return None
    kwargs = dict(
        task=task, temperature=temperature, max_tokens=max_tokens, timeout=timeout
    )
    if purpose is not None:
        kwargs["purpose"] = purpose
    try:
        return llm.complete(messages, **kwargs)
    except _COMPLETION_ERRORS as exc:
        logger.warning("sanae_mem: %s (%s)", failure_message, type(exc).__name__)
        return None
