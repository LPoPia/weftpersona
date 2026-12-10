from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Literal
import unicodedata

from ..infra.source_descriptors import receipt_tables
from ..storage.sqlite_facade import connect_readonly


_SILENCE_TOKENS: frozenset[str] = frozenset({
    "[SILENT]",
    "SILENT",
    "NO_REPLY",
    "NO REPLY",
    "HEARTBEAT_OK",
    "[静默]",
    "静默",
    "[沉默]",
    "沉默",
})
_BRACKETED_SILENCE_PREFIXES: tuple[str, ...] = tuple(
    sorted(token for token in _SILENCE_TOKENS if token.startswith("["))
)
_MARKER_LENGTH_CAP = 64
_DIAGNOSTIC_ACTIVITY_CLASSES: frozenset[str] = frozenset({
    "failure",
    "error",
    "diagnostic",
    "alert",
    "cron_failure",
})
_CRON_WRAPPER_FOOTER_PREFIX = "To stop or manage this job, send me a new message"
_FAILURE_NOTICE_PREFIXES: tuple[str, ...] = (
    "⚠️ Cron ",
    "⛔ Cron ",
    "[CRON_FAILURE]",
    "[blocked_config]",
    "[blocked_config:silent]",
)


@dataclass(frozen=True)
class SourceReceipt:
    delivered_at: float
    label: str
    text: str
    visibility: str = ""


@dataclass(frozen=True)
class SourceUtterance:
    kind: Literal["speech", "blank", "silent", "failure"]
    body: str = ""


def _unwrap_cron_response_body(text: str) -> str:
    raw_lines = text.splitlines()
    if (
        len(raw_lines) >= 3
        and raw_lines[0].startswith("Cronjob Response:")
        and raw_lines[1].startswith("(job_id:")
        and raw_lines[2].strip() == "-------------"
    ):
        inner_lines = raw_lines[3:]
        while inner_lines and not inner_lines[0].strip():
            inner_lines.pop(0)
        while inner_lines and not inner_lines[-1].strip():
            inner_lines.pop()
        if inner_lines and inner_lines[-1].startswith(_CRON_WRAPPER_FOOTER_PREFIX):
            inner_lines.pop()
            while inner_lines and not inner_lines[-1].strip():
                inner_lines.pop()
        return "\n".join(inner_lines).strip()
    return text


def _is_failure_notice_text(text: str) -> bool:
    if text.startswith(_FAILURE_NOTICE_PREFIXES):
        return True
    if text.startswith("Cron '") and any(marker in text for marker in ("failed:", "did not run:")):
        return True
    return False


def _canonical_silence_candidate(text: str) -> str:
    return " ".join(text.strip().upper().split())


def _is_edge_silence_punct(ch: str) -> bool:
    return ch not in "[]" and unicodedata.category(ch).startswith("P")


def _strip_edge_silence_punctuation(text: str) -> str:
    start, end = 0, len(text)
    while start < end and _is_edge_silence_punct(text[start]):
        start += 1
    while end > start and _is_edge_silence_punct(text[end - 1]):
        end -= 1
    return text[start:end].strip()


def _is_silence_token(text: str) -> bool:
    stripped = text.strip()
    if not 0 < len(stripped) <= _MARKER_LENGTH_CAP:
        return False
    depunctuated = _strip_edge_silence_punctuation(stripped)
    forms = (stripped,) if depunctuated == stripped else (stripped, depunctuated)
    return any(_canonical_silence_candidate(form) in _SILENCE_TOKENS for form in forms)


def parse_source_utterance(text: str, *, activity_class: str = "") -> SourceUtterance:
    """Decode a verified source body and keep the line boundaries of real speech."""
    if activity_class.strip().lower() in _DIAGNOSTIC_ACTIVITY_CLASSES:
        return SourceUtterance("failure")
    text = _unwrap_cron_response_body(text.strip())
    if not text or text == "(No response generated)":
        return SourceUtterance("blank")
    if text.upper().startswith(_BRACKETED_SILENCE_PREFIXES) or _is_silence_token(text):
        return SourceUtterance("silent")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if _is_failure_notice_text(lines[0]):
        return SourceUtterance("failure")
    while lines and _is_silence_token(lines[0]):
        lines.pop(0)
    while lines and _is_silence_token(lines[-1]):
        lines.pop()
    if not lines:
        return SourceUtterance("silent")
    collapsed = " ".join(" ".join(lines).split())
    if collapsed == "(No response generated)":
        return SourceUtterance("blank")
    if _is_silence_token(collapsed):
        return SourceUtterance("silent")
    if _is_failure_notice_text(collapsed):
        return SourceUtterance("failure")
    return SourceUtterance("speech", "\n".join(lines))


def read_source_receipts(
    data_dir: Path | str | None, owners: tuple[str, ...], since: float, through: float, *,
    public_only: bool = False,
) -> list[SourceReceipt]:
    """Read historical source sends from ViveMind's own database."""
    if data_dir is None or not owners:
        return []
    db = Path(data_dir).resolve() / "sanae.db"
    if not db.is_file():
        return []
    receipts: list[SourceReceipt] = []
    with closing(connect_readonly(db)) as conn:
        for layout in receipt_tables():
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                            (layout.table,)).fetchone() is None:
                continue
            placeholders = ",".join("?" for _ in owners)
            visibility_filter = " AND visibility='public'" if public_only else ""
            rows = conn.execute(
                f"SELECT at, visibility, text FROM {layout.table} "
                f"WHERE owner_key IN ({placeholders}) AND at>? AND at<=?{visibility_filter}",
                (*owners, since, through),
            )
            receipts.extend(
                SourceReceipt(
                    stamp,
                    layout.private_label if visibility == "private" else layout.public_label,
                    text,
                    visibility=visibility if visibility in {"private", "public"} else "",
                )
                for stamp, visibility, text in rows
            )
    return receipts
