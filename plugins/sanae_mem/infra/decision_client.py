"""Vendor-neutral HTTP client for typed decision APIs."""

from __future__ import annotations

import json
import re
import socket
import time
from collections.abc import Mapping
from dataclasses import dataclass
from http.client import HTTPException, IncompleteRead
from math import isfinite
from queue import Empty, Queue
from threading import Thread
from typing import ClassVar, Literal, NoReturn, Protocol, TypeAlias
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

DecisionKind: TypeAlias = Literal["choice", "noul", "score"]


@dataclass(frozen=True)
class ChoiceQuestion:
    kind: ClassVar[Literal["choice"]] = "choice"
    name: str
    instructions: str
    criteria: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class NoulQuestion:
    kind: ClassVar[Literal["noul"]] = "noul"
    name: str
    instructions: str


@dataclass(frozen=True)
class ScoreQuestion:
    kind: ClassVar[Literal["score"]] = "score"
    name: str
    instructions: str
    criteria: tuple[str, ...]


DecisionQuestion: TypeAlias = ChoiceQuestion | NoulQuestion | ScoreQuestion


@dataclass(frozen=True)
class DecisionAnswer:
    name: str
    kind: DecisionKind
    choice: str | None = None
    score: float | None = None
    noul: float | None = None
    confidence: float | None = None
    probabilities: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class DecisionResult:
    answers: tuple[DecisionAnswer, ...]
    latency_ms: int
    model: str

    def answer(self, name: str) -> DecisionAnswer:
        """Return the named answer or raise KeyError when it was not requested."""
        for answer in self.answers:
            if answer.name == name:
                return answer
        raise KeyError(name)


class DecisionEngine(Protocol):
    def decide(
        self,
        input_text: str,
        questions: tuple[DecisionQuestion, ...],
        *,
        timeout_seconds: float | None = None,
    ) -> DecisionResult: ...


class DecisionError(RuntimeError):
    """A transport, HTTP, or response-contract failure from a decision backend."""

    def __init__(
        self,
        category: str,
        status_code: int | None,
        latency_ms: int,
        *,
        error_code: str | None = None,
    ) -> None:
        super().__init__(category)
        self.category = category
        self.status_code = status_code
        self.latency_ms = latency_ms
        self.error_code = error_code


@dataclass(frozen=True)
class DecisionConfig:
    enabled: bool
    provider: str
    model: str
    base_url: str | None
    api_key_env: str
    timeout_seconds: float = 3.0
    confidence_floor: float = 0.55


def decision_config_from_mapping(config: Mapping[str, object]) -> DecisionConfig | None:
    """Read `plugins.sanae_mem.decision`; keep provider selection explicit."""
    raw = config.get("decision")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("plugins.sanae_mem.decision must be a mapping")
    enabled = raw.get("enabled", False)
    if type(enabled) is not bool:
        raise TypeError("plugins.sanae_mem.decision.enabled must be a boolean")
    if not enabled:
        return None

    def required_text(key: str) -> str:
        value = raw.get(key)
        if not isinstance(value, str) or not (text := value.strip()):
            raise ValueError(
                "enabled decision config requires provider, model, and api_key_env"
            )
        return text

    provider = required_text("provider")
    model = required_text("model")
    api_key_env = required_text("api_key_env")
    base_url_value = raw.get("base_url")
    if base_url_value is not None and (
        not isinstance(base_url_value, str) or not base_url_value.strip()
    ):
        raise TypeError(
            "plugins.sanae_mem.decision.base_url must be a non-empty string or null"
        )
    timeout = raw.get("timeout_seconds", DecisionConfig.timeout_seconds)
    confidence_floor = raw.get("confidence_floor", DecisionConfig.confidence_floor)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("decision timeout_seconds must be numeric")
    if isinstance(confidence_floor, bool) or not isinstance(
        confidence_floor, (int, float)
    ):
        raise TypeError("decision confidence_floor must be numeric")
    _validate_limits(timeout, confidence_floor)
    return DecisionConfig(
        enabled=True,
        provider=provider,
        model=model,
        base_url=base_url_value,
        api_key_env=api_key_env,
        timeout_seconds=float(timeout),
        confidence_floor=float(confidence_floor),
    )


def _validate_limits(timeout: float, confidence_floor: float) -> None:
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("decision timeout_seconds must be finite and positive")
    if not 0 <= confidence_floor <= 1:
        raise ValueError("decision confidence_floor must be between 0 and 1")


_DEFAULT_URLS = {
    "gemini-decisions": "https://generativelanguage.googleapis.com",
    "jev": "https://api.typesafe.ai/v1/systemone",
}


def create_decision_engine(config: DecisionConfig, *, api_key: str) -> DecisionEngine:
    """Select the endpoint and authentication scheme for a configured backend."""
    if config.provider not in ("gemini-decisions", "jev", "custom-decisions"):
        raise ValueError(f"unsupported decision provider: {config.provider}")
    _validate_limits(config.timeout_seconds, config.confidence_floor)
    base_url = config.base_url or _DEFAULT_URLS.get(config.provider)
    if not base_url:
        raise ValueError("custom-decisions requires base_url")
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("decision base_url must be an absolute HTTP(S) URL")
    base_url = base_url.rstrip("/")
    if config.provider == "gemini-decisions" and not base_url.endswith("/decisions"):
        base_url += (
            "/decisions" if base_url.endswith("/v1beta") else "/v1beta/decisions"
        )
    return _HttpDecisionEngine(config, base_url, api_key)


class _HttpDecisionEngine:
    def __init__(self, config: DecisionConfig, base_url: str, api_key: str) -> None:
        self._config = config
        self._base_url = base_url
        self._api_key = api_key

    def decide(
        self,
        input_text: str,
        questions: tuple[DecisionQuestion, ...],
        *,
        timeout_seconds: float | None = None,
    ) -> DecisionResult:
        started = time.monotonic()
        timeout = self._config.timeout_seconds
        if timeout_seconds is not None:
            if not isfinite(timeout_seconds) or timeout_seconds <= 0:
                raise ValueError("timeout_seconds must be finite and positive")
            timeout = min(timeout, timeout_seconds)
        if not input_text.strip():
            raise ValueError("input_text must not be empty")
        if not questions:
            raise ValueError("questions must not be empty")
        names = tuple(question.name for question in questions)
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("question names must be non-empty and unique")

        request_body = self._request_body(input_text, questions)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        url = self._base_url
        if self._config.provider == "gemini-decisions":
            headers["x-goog-api-key"] = self._api_key
        else:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = Request(
            url,
            data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        outcome_queue: Queue[_NetworkOutcome] = Queue(maxsize=1)
        Thread(
            target=_perform_http_request,
            args=(request, timeout, outcome_queue),
            name="sanae-decision-http",
            daemon=True,
        ).start()
        try:
            outcome = outcome_queue.get(
                timeout=max(0.0, started + timeout - time.monotonic())
            )
        except Empty:
            self._fail("timeout", None, started)
        if time.monotonic() - started > timeout:
            self._fail("timeout", None, started)
        if isinstance(outcome, _NetworkFailure):
            self._fail(
                outcome.category,
                outcome.status_code,
                started,
                error_code=outcome.error_code,
            )
        status, raw = outcome.status, outcome.body
        if status != 200:
            self._fail(
                "http_error",
                status,
                started,
                error_code=_extract_upstream_error_code(raw),
            )

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._fail("invalid_json", status, started)
        try:
            result = self._decode_response(decoded, questions, self._elapsed(started))
        except (KeyError, TypeError, ValueError):
            self._fail("invalid_response", status, started)
        return result

    def _request_body(
        self, input_text: str, questions: tuple[DecisionQuestion, ...]
    ) -> dict[str, object]:
        wire_questions: dict[str, object] = {}
        for question in questions:
            item: dict[str, object] = {
                "type": _question_kind(question, self._config.provider),
                "instructions": question.instructions,
            }
            if question.kind == "choice":
                item["criteria"] = dict(question.criteria)
            elif question.kind == "score":
                item["criteria"] = list(question.criteria)
            wire_questions[question.name] = item
        input_key = "input" if self._config.provider == "gemini-decisions" else "state"
        return {
            "model": self._config.model,
            input_key: input_text,
            "questions": wire_questions,
        }

    def _decode_response(
        self,
        payload: object,
        questions: tuple[DecisionQuestion, ...],
        latency_ms: int,
    ) -> DecisionResult:
        if not isinstance(payload, dict):
            raise TypeError("response root must be an object")
        raw_answers = payload["answers"]
        if not isinstance(raw_answers, dict):
            raise TypeError("answers must be an object")
        answers: list[DecisionAnswer] = []
        for question in questions:
            raw = raw_answers[question.name]
            if not isinstance(raw, dict):
                raise TypeError("answer must be an object")
            kind = question.kind
            if raw["type"] != kind:
                raise ValueError("answer type differs from question")
            confidence = _optional_probability(raw.get("confidence"))
            probabilities_raw = {} if kind == "noul" else raw["probabilities"]
            if not isinstance(probabilities_raw, dict):
                raise TypeError("probabilities must be an object")
            probabilities = tuple(
                (key, _probability(value)) for key, value in probabilities_raw.items()
            )
            if question.kind == "choice":
                choice = raw["choice"]
                if not isinstance(choice, str) or choice not in {
                    key for key, _ in question.criteria
                }:
                    raise ValueError("choice is outside declared criteria")
                if confidence is None:
                    raise ValueError("choice confidence is missing")
                if choice not in probabilities_raw:
                    raise ValueError("selected choice probability is missing")
                answers.append(
                    DecisionAnswer(
                        question.name,
                        kind,
                        choice=choice,
                        confidence=confidence,
                        probabilities=probabilities,
                    )
                )
            elif question.kind == "noul":
                if self._config.provider == "gemini-decisions" and confidence is None:
                    raise ValueError("noul confidence is missing")
                answers.append(
                    DecisionAnswer(
                        question.name,
                        kind,
                        noul=_probability(raw["noul"]),
                        confidence=confidence,
                        probabilities=probabilities,
                    )
                )
            else:
                if not probabilities:
                    raise ValueError("score probabilities are empty")
                score = raw["score"]
                if isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise TypeError("score must be numeric")
                if confidence is None:
                    raise ValueError("score confidence is missing")
                if not 0 <= score <= len(question.criteria) - 1:
                    raise ValueError("score is outside declared levels")
                answers.append(
                    DecisionAnswer(
                        question.name,
                        kind,
                        score=float(score),
                        confidence=confidence,
                        probabilities=probabilities,
                    )
                )
        model = payload.get("model", self._config.model)
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        return DecisionResult(tuple(answers), latency_ms, model)

    def _fail(
        self,
        category: str,
        status_code: int | None,
        started: float,
        *,
        error_code: str | None = None,
    ) -> NoReturn:
        raise DecisionError(
            category, status_code, self._elapsed(started), error_code=error_code
        )

    @staticmethod
    def _elapsed(started: float) -> int:
        return round((time.monotonic() - started) * 1000)


def _question_kind(question: DecisionQuestion, provider: str) -> DecisionKind:
    if question.kind == "choice":
        if len(question.criteria) < 2 or len(question.criteria) > 255:
            raise ValueError("choice criteria must contain between 2 and 255 options")
        if len({key for key, _ in question.criteria}) != len(question.criteria):
            raise ValueError("choice criteria keys must be unique")
        return "choice"
    if question.kind == "noul":
        return "noul"
    max_levels = 10 if provider == "jev" else 255
    if len(question.criteria) < 2 or len(question.criteria) > max_levels:
        raise ValueError(
            f"score criteria must contain between 2 and {max_levels} levels"
        )
    return "score"


def _probability(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
    ):
        raise ValueError("probability must be between 0 and 1")
    return float(value)


def _optional_probability(value: object) -> float | None:
    return None if value is None else _probability(value)


_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _extract_upstream_error_code(raw: bytes) -> str | None:
    """Extract only a short machine-readable error code; never log free-form upstream text."""
    if not raw:
        return None
    try:
        payload = json.loads(raw[:4096].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    for field in ("code", "status"):
        value = error.get(field)
        if isinstance(value, str) and _ERROR_CODE_RE.fullmatch(value):
            return value
    return None


@dataclass(frozen=True)
class _NetworkResponse:
    status: int
    body: bytes


@dataclass(frozen=True)
class _NetworkFailure:
    category: str
    status_code: int | None
    error_code: str | None = None


_NetworkOutcome: TypeAlias = _NetworkResponse | _NetworkFailure


def _perform_http_request(
    request: Request, timeout: float, outcome_queue: Queue[_NetworkOutcome]
) -> None:
    """Do network I/O off-thread so the caller enforces one total wall-clock deadline."""
    try:
        with build_opener(_NoRedirectHandler()).open(
            request, timeout=timeout
        ) as response:
            outcome_queue.put(_NetworkResponse(response.status, response.read()))
    except HTTPError as exc:
        try:
            raw = exc.read(4096)
        except OSError:
            raw = b""
        outcome_queue.put(
            _NetworkFailure("http_error", exc.code, _extract_upstream_error_code(raw))
        )
    except (URLError, TimeoutError, socket.timeout, OSError) as exc:
        timeout_error = isinstance(exc, (TimeoutError, socket.timeout)) or (
            isinstance(exc, URLError)
            and isinstance(exc.reason, (TimeoutError, socket.timeout))
        )
        outcome_queue.put(
            _NetworkFailure("timeout" if timeout_error else "transport_error", None)
        )
    except IncompleteRead:
        outcome_queue.put(_NetworkFailure("incomplete_response", None))
    except HTTPException:
        outcome_queue.put(_NetworkFailure("transport_error", None))


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None
