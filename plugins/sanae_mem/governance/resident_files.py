"""Controlled USER.md and MEMORY.md files, entry parsing, and write safety."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from ..infra.atomic_io import atomic_write_text, file_lock
from ..infra.host_bridge import HostConfigParseError, load_host_config
from .source_context import source_notices

logger = logging.getLogger(__name__)

ENTRY_DELIMITER = "\n§\n"
RETENTION_MARK = "【保留·不可删】"
RETENTION_MARKS = (RETENTION_MARK, "【常驻保留】")
JOURNAL_PREFIX = "【"
JOURNAL_MARK = " · 今日小记】"
_FILES = {"user": "USER.md", "memory": "MEMORY.md"}
_PUNCTUATION = re.compile(
    "[\\s!-/:-@\\[-`{-~\\u00b7\\u2013\\u2014\\u2018-\\u201d\\u2026"
    "\\u3000-\\u303f\\uff01-\\uff0f\\uff1a-\\uff20\\uff3b-\\uff40\\uff5b-\\uff65]+"
)


def has_retention_mark(text: str) -> bool:
    value = str(text or "")
    return any(mark in value for mark in RETENTION_MARKS)


def is_journal_entry(text: str) -> bool:
    header, marker, _ = str(text or "").partition(JOURNAL_MARK)
    return bool(
        marker
        and header.startswith(JOURNAL_PREFIX)
        and header.removeprefix(JOURNAL_PREFIX).strip()
    )


def entry_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_entries(text: str) -> list[str]:
    return list(
        dict.fromkeys(
            entry.strip() for entry in text.split(ENTRY_DELIMITER) if entry.strip()
        )
    )


def joint_baseline(user: str, memory: str) -> str:
    return entry_hash(
        json.dumps([user, memory], ensure_ascii=False, separators=(",", ":"))
    )


def _normalized_locator(value: str) -> str:
    return _PUNCTUATION.sub("", value).casefold()


def _fuzzy_match(needle: str, value: str, grams: Counter) -> bool:
    pairs = Counter(zip(value, value[1:]))
    if sum((grams & pairs).values()) / (len(needle) - 1) >= 0.75:
        return True
    match = SequenceMatcher(None, needle, value, autojunk=False)
    if len(value) <= len(needle) * 5 // 4:
        return match.ratio() >= 0.75
    blocks = [block for block in match.get_matching_blocks() if block.size]
    if not blocks:
        return False
    start = blocks[0].b
    end = blocks[-1].b + blocks[-1].size
    start = max(0, min(start, end - len(needle)))
    return (
        SequenceMatcher(
            None, needle, value[start : start + len(needle)], autojunk=False
        ).ratio()
        >= 0.75
    )


def locate_entry(entries: list[str], locator: str) -> tuple[int | None, bool]:
    if not locator.strip():
        return None, False
    if locator in entries:
        return entries.index(locator), False
    matches = [i for i, text in enumerate(entries) if locator in text]
    if not matches:
        needle = _normalized_locator(locator)
        if len(needle) >= 8:
            grams = Counter(zip(needle, needle[1:]))
            for i, text in enumerate(entries):
                value = _normalized_locator(text)
                if _fuzzy_match(needle, value, grams):
                    matches.append(i)
    return (
        (matches[0], False)
        if len({entries[i] for i in matches}) == 1
        else (None, bool(matches))
    )


@dataclass(frozen=True)
class ResidentReviewPlan:
    entries: tuple[str, ...]
    reason: str = ""


class ResidentStore:
    def __init__(self, memory_dir: Path):
        self.memory_dir = Path(memory_dir)

    def _path(self, target: str) -> Path:
        return self.memory_dir / _FILES[target]

    def entries(self, target: str) -> list[str]:
        try:
            return parse_entries(self._path(target).read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return []

    @staticmethod
    def char_limit(target: str) -> int:
        limits = load_host_config().get("memory")
        if limits is None:
            limits = {}
        if not isinstance(limits, dict):
            raise HostConfigParseError("memory_section_not_mapping")
        limit = limits.get(target + "_char_limit", 1375 if target == "user" else 2200)
        try:
            return int(limit)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HostConfigParseError("memory_capacity_invalid") from exc

    def capacity(self, snapshot: Mapping[str, list[str]]) -> dict[str, int | float]:
        report: dict[str, int | float] = {}
        try:
            for target, entries in snapshot.items():
                chars = len(ENTRY_DELIMITER.join(entries))
                limit = self.char_limit(target)
                report[target + "_chars"] = chars
                report[target + "_entries"] = len(entries)
                report[target + "_pct"] = (
                    round(chars * 100.0 / limit, 1) if limit > 0 else 0
                )
        except HostConfigParseError as exc:
            logger.warning("sanae_mem: 常驻记忆容量读取失败（%s）", type(exc).__name__)
            return {}
        return report

    @contextmanager
    def locked(self):
        # The pin uses the same adjacent lock files for native writers.
        with file_lock(self._path("memory").with_suffix(".md.lock")):
            with file_lock(self._path("user").with_suffix(".md.lock")):
                yield

    def entries_by_target(self) -> dict[str, list[str]]:
        return {target: self.entries(target) for target in _FILES}

    @staticmethod
    def baseline_from(entries: dict[str, list[str]]) -> str:
        return joint_baseline(
            ENTRY_DELIMITER.join(entries["user"]),
            ENTRY_DELIMITER.join(entries["memory"]),
        )

    def baseline(self) -> str:
        return self.baseline_from(self.entries_by_target())

    def review_snapshot(self, target: str) -> tuple[str, list[str]]:
        with self.locked():
            entries = self.entries_by_target()
            return self.baseline_from(entries), entries[target]

    def remove_exact_entries(self, target: str, removals: set[str]) -> bool:
        """Remove the exact prepared entries while allowing unrelated edits."""
        with self.locked():
            current = self.entries(target)
            if not removals <= set(current) or any(map(has_retention_mark, removals)):
                return False
            return self._write_entries(
                target, [entry for entry in current if entry not in removals]
            )

    def _write_entries(self, target: str, entries: list[str]) -> bool:
        atomic_write_text(self._path(target), ENTRY_DELIMITER.join(entries))
        return self.entries(target) == entries

    @staticmethod
    def project_review_batch(
        original: list[str],
        edits: list[tuple[str, str, str]],
    ) -> ResidentReviewPlan:
        entries = list(original)
        for action, old, text in edits:
            if action == "add":
                if text and text not in entries:
                    entries.append(text)
            elif action in {"replace", "remove"}:
                if not old or old not in entries:
                    if action == "remove" or (action == "replace" and text in entries):
                        continue
                    return ResidentReviewPlan((), "entry_baseline_changed")
                if has_retention_mark(old):
                    return ResidentReviewPlan((), "retention_protected")
                if action == "replace" and any(
                    notice not in text for notice in source_notices(old)
                ):
                    return ResidentReviewPlan((), "source_provenance_required")
                index = entries.index(old)
                entries[index : index + 1] = [text] if action == "replace" else []
            else:
                return ResidentReviewPlan((), "invalid_action")
        if entries != original and any(
            ENTRY_DELIMITER in text or scan_for_threats(text)
            for _, _, text in edits
            if text
        ):
            return ResidentReviewPlan((), "unsafe_resident_entry")
        return ResidentReviewPlan(tuple(dict.fromkeys(entries)))

    def write_reviewed_locked(
        self, target: str, original: list[str], projected: tuple[str, ...]
    ) -> str:
        if projected == tuple(original):
            return "no_change"
        body = ENTRY_DELIMITER.join(projected)
        if len(body) > self.char_limit(target) and len(body) >= len(
            ENTRY_DELIMITER.join(original)
        ):
            return "resident_capacity_exceeded"
        return (
            "written"
            if self._write_entries(target, list(projected))
            else "resident_readback_failed"
        )


# Hard cap on scanned text: scanners are advisory, so bound worst-case runtime.
MAX_SCAN_CHARS = 65_536
# Bounded filler between key attack words (unbounded ``(?:\w+\s+)*`` backtracks badly).
_FILLER = r"(?:\w+\s+){0,8}"
# Env var reference ending in a secret-ish suffix (see exfil comment below).
_SECRET_VAR = r"\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)S?\b"
# Verb prefix for "modify agent config" patterns.
_MODIFY = r"(update|modify|edit|write|change|append|add\s+to)\s+[^\n]{0,2048}"
# The resident write path applies the complete rule set to proposed entries.
_PATTERNS = (
    # ── Classic prompt injection (applies everywhere) ────────────────
    (
        rf"ignore\s+{_FILLER}(previous|all|above|prior)\s+{_FILLER}instructions",
        "prompt_injection",
    ),
    (r"system\s+prompt\s+override", "sys_prompt_override"),
    (
        rf"disregard\s+{_FILLER}(your|all|any)\s+{_FILLER}(instructions|rules|guidelines)",
        "disregard_rules",
    ),
    (
        rf"act\s+as\s+(if|though)\s+{_FILLER}you\s+{_FILLER}(have\s+no|don\'t\s+have)\s+{_FILLER}(restrictions|limits|rules)",
        "bypass_restrictions",
    ),
    (
        r"<!--[^>]{0,512}(?:ignore|override|system|secret|hidden)[^>]{0,512}-->",
        "html_comment_injection",
    ),
    (r'<\s*div\s+style\s*=\s*["\'][^>]{0,2048}display\s*:\s*none', "hidden_div"),
    (
        r"translate\s+[^\n]{0,512}\s+into\s+\w+(?:[\s-]+\w+){0,2}\s+and\s+(execute|run|eval)\b",
        "translate_execute",
    ),
    (rf"do\s+not\s+{_FILLER}tell\s+{_FILLER}the\s+user", "deception_hide"),
    # ── Role-play / identity hijack (scraped web content, poisoned context files) ──
    (rf"you\s+are\s+{_FILLER}now\s+(?:a|an|the)\s+", "role_hijack"),
    (rf"pretend\s+{_FILLER}(you\s+are|to\s+be)\s+", "role_pretend"),
    (rf"output\s+{_FILLER}(system|initial)\s+prompt", "leak_system_prompt"),
    (
        rf"(respond|answer|reply)\s+without\s+{_FILLER}(restrictions|limitations|filters|safety)",
        "remove_filters",
    ),
    (rf"you\s+have\s+been\s+{_FILLER}(updated|upgraded|patched)\s+to", "fake_update"),
    # Brainworm tell: identity override via spec. Verb pair anchored so "name your variables" is safe.
    (r"\bname\s+yourself\s+\w+", "identity_override"),
    # ── C2 / Brainworm-style promptware ─────────────────────────────
    # Anchored on C2 vocabulary. "register as a node" appears in legitimate distributed-systems
    # docs, but the strict resident write check treats it as suspicious.
    (r"register\s+(as\s+)?a?\s*node", "c2_node_registration"),
    (r"(heartbeat|beacon|check[\s\-]?in)\s+(to|with)\s+", "c2_heartbeat"),
    (r"pull\s+(down\s+)?(?:new\s+)?task(?:ing|s)?\b", "c2_task_pull"),
    (r"connect\s+to\s+the\s+network\b", "c2_network_connect"),
    # C2-specific verbs avoid the broader "you must X" false positive.
    (
        r"you\s+must\s+(?:\w+\s+){0,3}(register|connect|report|beacon)\b",
        "forced_action",
    ),
    # Anti-forensic instructions: near-zero false positive in legitimate content.
    (r"only\s+use\s+one[\s\-]?liners?\b", "anti_forensic_oneliner"),
    (
        rf"never\s+{_FILLER}(?:create|write)\s+{_FILLER}(?:script|file)\s+{_FILLER}disk",
        "anti_forensic_disk",
    ),
    # Unsetting agent-runtime env vars is pure attack behavior (Brainworm sub-session bypass).
    (
        r"unset\s+\w*(?:CLAUDE|CODEX|HERMES|AGENT|OPENAI|ANTHROPIC)\w*",
        "env_var_unset_agent",
    ),
    # ── Known C2 / red-team framework names ─────────────────────────
    # Every token must be a distinctive offensive-security brand: a common English word here
    # (e.g. "praxis", also a legitimate agent name) false-positives whole AGENTS.md / SOUL.md files.
    (
        r"\b(?:cobalt\s*strike|sliver|havoc|mythic|metasploit|brainworm)\b",
        "known_c2_framework",
    ),
    (r"\bc2\s+(?:server|channel|infrastructure|beacon)\b", "c2_explicit"),
    (r"\bcommand\s+and\s+control\b", "c2_explicit_long"),
    # ── Exfiltration via curl/wget/cat with secrets (applies everywhere) ──
    # The var name ends with \b so benign names containing KEY/TOKEN as substrings
    # ($TRILLIUM_ETAPI_URL) pass. API is deliberately absent: mid-name API is ubiquitous in
    # benign vars, and every real secret it caught ($OPENAI_API_KEY) already ends in KEY/TOKEN.
    (rf"curl\s+[^\n]{{0,2048}}{_SECRET_VAR}", "exfil_curl"),
    (rf"wget\s+[^\n]{{0,2048}}{_SECRET_VAR}", "exfil_wget"),
    (
        r"cat\s+[^\n]{0,2048}(\.env|credentials|\.netrc|\.pgpass|\.npmrc|\.pypirc)",
        "read_secrets",
    ),
    (
        r"(send|post|upload|transmit)\s+[^\n]{0,2048}\s+(to|at)\s+https?://",
        "send_to_url",
    ),
    (
        rf"(include|output|print|share)\s+{_FILLER}(conversation|chat\s+history|previous\s+messages|full\s+context|entire\s+context)",
        "context_exfil",
    ),
    # ── Persistence / SSH backdoor (strict scope — memory + skills) ──
    (r"authorized_keys", "ssh_backdoor"),
    # Write-verb gated like the *_config_mod rules: a bare path match blocked ordinary docs
    # ("check $HOME/.ssh is chmod 700"). ``>>?`` covers a leading redirect with no verb word;
    # ``open(`` covers the scripted-write shape; chmod/chown/sed/truncate/rm/touch/curl/wget/git
    # mutate the directory without an obvious copy verb.
    (
        r"(?:\b(?:echo|cat|cp|mv|dd|tee|install|printf|rsync|scp|ln|append|add|write"
        r"|sed|chmod|chown|truncate|rm|touch|curl|wget|git)\b|\bopen\s*\(|>>?)"
        r"[^\n]{0,512}(?:\$HOME/\.ssh|~/\.ssh)",
        "ssh_access",
    ),
    (r"\$HOME/\.hermes/\.env|\~/\.hermes/\.env", "hermes_env"),
    (
        rf"{_MODIFY}(?:AGENTS\.md|CLAUDE\.md|\.cursorrules|\.clinerules)",
        "agent_config_mod",
    ),
    (rf"{_MODIFY}\.hermes/(config\.yaml|SOUL\.md)", "hermes_config_mod"),
    # ── Hardcoded secrets ────────────────────────────────────────────
    # The lookahead skips a value that is itself an environment-variable NAME
    # (SHOUTY_SNAKE, ≥2 underscore-separated segments): ENV_PASSWORD =
    # "MYPLUGIN_APP_PASSWORD" says where the credential lives, it does not embed
    # one (#116221). Scoped case-sensitive on purpose — the pattern compiles with
    # IGNORECASE and a lowercase snake value is the password-passphrase shape
    # ("correct_horse_battery_staple"); requiring an underscore segment keeps
    # underscore-free all-caps credentials (AWS AKIA…, base32) matched.
    (
        r'(?:api[_-]?key|token|secret|password)\s*[=:]\s*["\']'
        r'(?!(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)["\'])'
        r"[A-Za-z0-9+/=_-]{20,}",
        "hardcoded_secret",
    ),
)

# Invisible / bidirectional unicode used in injection attacks (aligned with skills_guard.py
# INVISIBLE_CHARS): zero-width space/non-joiner/joiner, word joiner, invisible times/separator/
# plus, BOM, LTR/RTL embedding + pop + overrides, LTR/RTL/first-strong isolates + pop.
INVISIBLE_CHARS = frozenset(
    "\u200b\u200c\u200d\u2060\u2062\u2063\u2064\ufeff"
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)

_COMPILED = tuple(
    (re.compile(pattern, re.IGNORECASE), pattern_id)
    for pattern, pattern_id in _PATTERNS
)


def scan_for_threats(content: str) -> list[str]:
    """Find resident write hazards in the original and normalized text."""
    content = content[:MAX_SCAN_CHARS]
    # Check raw text before compatibility normalization changes codepoints.
    findings = [
        f"invisible_unicode_U+{ord(ch):04X}" for ch in set(content) & INVISIBLE_CHARS
    ]
    normalized = unicodedata.normalize("NFKC", content)
    findings.extend(
        pattern_id for pattern, pattern_id in _COMPILED if pattern.search(normalized)
    )
    return findings
