"""Shared wire and response decoding for cognitive Flash requests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ...infra import auxiliary
from ...infra.auxiliary import try_load_braced_json
from ..daily_inputs import DAILY_SEMANTIC_TIMEOUT


class StateFlashModel(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        task: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        purpose: str,
    ) -> object: ...


@runtime_checkable
class _FlashTextReply(Protocol):
    @property
    def text(self) -> str: ...


def _extract_outer_json(raw: object) -> tuple[dict[str, object], str]:
    if raw is None:
        return {}, "flash_unavailable"
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}, ""
    if isinstance(raw, str):
        text = raw
    elif isinstance(raw, _FlashTextReply):
        text = raw.text
    else:
        return {}, "bad_json"
    if "{" not in text:
        return {}, "missing_json"
    item = try_load_braced_json(text)
    if item is None:
        return {}, "bad_json"
    return item, ""


@dataclass(frozen=True)
class StateFlashResult:
    fields: Mapping[str, object]
    error: str


def request_state_flash(
    model: StateFlashModel | None, *, system_prompt: str, payload: Mapping[str, object],
    purpose: str = "inner_state_update", failure_message: str = "inner state Flash unavailable",
) -> StateFlashResult:
    raw = auxiliary.complete_simple(
        model,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.0,
        max_tokens=768,
        timeout=DAILY_SEMANTIC_TIMEOUT,
        purpose=purpose,
        failure_message=failure_message,
    )
    fields, error = _extract_outer_json(raw)
    return StateFlashResult(fields=fields, error=error)
