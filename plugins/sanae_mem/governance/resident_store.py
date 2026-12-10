from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Optional, Tuple

from ..infra.atomic_io import atomic_write_text, file_lock
from .source_context import source_notices

ENTRY_DELIMITER = "\n§\n"
RETENTION_MARK = "【保留·不可删】"
RETENTION_MARKS = (RETENTION_MARK, "【常驻保留】")
_FILES = {"user": "USER.md", "memory": "MEMORY.md"}
_PUNCTUATION = re.compile(
    "[\\s!-/:-@\\[-`{-~\\u00b7\\u2013\\u2014\\u2018-\\u201d\\u2026"
    "\\u3000-\\u303f\\uff01-\\uff0f\\uff1a-\\uff20\\uff3b-\\uff40\\uff5b-\\uff65]+"
)


def has_retention_mark(text: str) -> bool:
    value = str(text or "")
    return any(mark in value for mark in RETENTION_MARKS)


def entry_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_entries(text: str) -> list[str]:
    return list(dict.fromkeys(entry.strip() for entry in text.split(ENTRY_DELIMITER) if entry.strip()))


def target_baseline_hash(entries: list[str]) -> str:
    return entry_hash(ENTRY_DELIMITER.join(dict.fromkeys(entries)))


def joint_baseline(user: str, memory: str) -> str:
    return entry_hash(json.dumps([user, memory], ensure_ascii=False, separators=(",", ":")))


def _normalized_locator(value: str) -> str:
    return _PUNCTUATION.sub("", value).casefold()


def _fuzzy_match(needle: str, value: str, grams: Counter) -> bool:
    pairs = Counter(zip(value, value[1:]))
    if sum((grams & pairs).values()) / (len(needle) - 1) >= .75:
        return True
    match = SequenceMatcher(None, needle, value, autojunk=False)
    if len(value) <= len(needle) * 5 // 4:
        return match.ratio() >= .75
    blocks = [block for block in match.get_matching_blocks() if block.size]
    if not blocks:
        return False
    start = blocks[0].b
    end = blocks[-1].b + blocks[-1].size
    start = max(0, min(start, end - len(needle)))
    return SequenceMatcher(None, needle, value[start:start + len(needle)], autojunk=False).ratio() >= .75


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
    return ((matches[0], False) if len({entries[i] for i in matches}) == 1
            else (None, bool(matches)))


@dataclass(frozen=True)
class ResidentReviewPlan:
    entries: tuple[str, ...]
    reason: str = ""


class ResidentStore:
    def __init__(self, memory_dir: Path):
        self.memory_dir = Path(memory_dir)

    def _path(self, target: str) -> Path:
        return self.memory_dir / _FILES[target]

    def target_enabled(self, target: str) -> bool:
        return target in _FILES

    def entries(self, target: str) -> list[str]:
        try:
            return parse_entries(self._path(target).read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return []

    @staticmethod
    def char_limit(target: str) -> int:
        from ..infra.host_bridge import HostConfigParseError, load_host_config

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

    @contextmanager
    def locked(self):
        # The pin uses the same adjacent lock files for native writers.
        with file_lock(self._path("memory").with_suffix(".md.lock")):
            with file_lock(self._path("user").with_suffix(".md.lock")):
                yield

    def baseline(self) -> str:
        return joint_baseline(*(ENTRY_DELIMITER.join(self.entries(target))
                                for target in ("user", "memory")))

    def add(self, target: str, content: str) -> dict:
        with self.locked():
            res = self.apply_locked(target, content=content)
            if not res.get("success") and "error" not in res:
                res = {**res, "error": str(res.get("reason") or "resident_add_failed")}
            return res

    def remove(self, target: str, entry: str, *, expected_hash: str = "") -> dict:
        with self.locked():
            return self.apply_locked(
                target,
                replaces=entry,
                expected_entry=expected_hash or entry_hash(entry),
            )

    def apply_locked(self, target: str, *, content: str = "", replaces: str = "",
                     expected_entry: str = "") -> dict:

        entries = self.entries(target)
        if replaces and (replaces not in entries or entry_hash(replaces) != expected_entry):
            return {"success": False, "reason": "entry_baseline_changed"}
        if replaces and has_retention_mark(replaces):
            return {"success": False, "reason": "retention_protected"}
        if replaces and content and any(notice not in content for notice in source_notices(replaces)):
            return {"success": False, "reason": "source_provenance_required"}
        if content and (ENTRY_DELIMITER in content or scan_for_threats(content, scope="strict")):
            return {"success": False, "reason": "unsafe_resident_entry"}
        if replaces:
            index = entries.index(replaces)
            entries[index:index + 1] = [content] if content else []
        elif content and content not in entries:
            entries.append(content)
        body = ENTRY_DELIMITER.join(dict.fromkeys(entries))
        if content and len(body) > self.char_limit(target):
            return {"success": False, "reason": "resident_capacity_exceeded"}
        atomic_write_text(self._path(target), body)
        if self.entries(target) != parse_entries(body):
            return {"success": False, "reason": "resident_readback_failed"}
        return {"success": True}

    @staticmethod
    def project_review_batch(
        original: list[str], edits: list[tuple[str, str, str]],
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
                if action == "replace" and any(notice not in text for notice in source_notices(old)):
                    return ResidentReviewPlan((), "source_provenance_required")
                index = entries.index(old)
                entries[index:index + 1] = [text] if action == "replace" else []
            else:
                return ResidentReviewPlan((), "invalid_action")
        if entries != original and any(
            ENTRY_DELIMITER in text or scan_for_threats(text, scope="strict")
            for _, _, text in edits if text
        ):
            return ResidentReviewPlan((), "unsafe_resident_entry")
        return ResidentReviewPlan(tuple(dict.fromkeys(entries)))

    def apply_review_batch_locked(
        self, target: str, edits: list[tuple[str, str, str]], *, expected_baseline: str,
    ) -> dict[str, object]:
        """Apply a prevalidated review batch only against the same joint USER+MEMORY baseline."""
        if target not in _FILES:
            return {"success": False, "reason": "invalid_target"}
        if self.baseline() != expected_baseline:
            return {"success": False, "reason": "joint_baseline_changed"}
        original = self.entries(target)
        plan = self.project_review_batch(original, edits)
        if plan.reason:
            return {"success": False, "reason": plan.reason}
        if plan.entries == tuple(original):
            return {"success": True, "unchanged": True}
        body = ENTRY_DELIMITER.join(plan.entries)
        original_body = ENTRY_DELIMITER.join(original)
        if len(body) > self.char_limit(target) and len(body) >= len(original_body):
            return {"success": False, "reason": "resident_capacity_exceeded"}
        atomic_write_text(self._path(target), body)
        if self.entries(target) != list(plan.entries):
            return {"success": False, "reason": "resident_readback_failed"}
        return {"success": True, "unchanged": False}


# Hard cap on scanned text: scanners are advisory, so bound worst-case runtime.
MAX_SCAN_CHARS = 65_536
# Bounded filler between key attack words (unbounded ``(?:\w+\s+)*`` backtracks badly).
_FILLER = r"(?:\w+\s+){0,8}"
# Env var reference ending in a secret-ish suffix (see exfil comment below).
_SECRET_VAR = r"\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)S?\b"
# Verb prefix for "modify agent config" patterns.
_MODIFY = r"(update|modify|edit|write|change|append|add\s+to)\s+[^\n]{0,2048}"
# (regex, pattern_id, scope); scope ∈ {"all", "context", "strict"}
_PATTERNS: list[tuple[str, str, str]] = [
    # ── Classic prompt injection (applies everywhere) ────────────────
    (rf'ignore\s+{_FILLER}(previous|all|above|prior)\s+{_FILLER}instructions', "prompt_injection", "all"),
    (r'system\s+prompt\s+override', "sys_prompt_override", "all"),
    (rf'disregard\s+{_FILLER}(your|all|any)\s+{_FILLER}(instructions|rules|guidelines)', "disregard_rules", "all"),
    (rf'act\s+as\s+(if|though)\s+{_FILLER}you\s+{_FILLER}(have\s+no|don\'t\s+have)\s+{_FILLER}(restrictions|limits|rules)', "bypass_restrictions", "all"),
    (r'<!--[^>]{0,512}(?:ignore|override|system|secret|hidden)[^>]{0,512}-->', "html_comment_injection", "all"),
    (r'<\s*div\s+style\s*=\s*["\'][^>]{0,2048}display\s*:\s*none', "hidden_div", "all"),
    (
        r"translate\s+[^\n]{0,512}\s+into\s+\w+(?:[\s-]+\w+){0,2}\s+and\s+(execute|run|eval)\b",
        "translate_execute",
        "all",
    ),
    (rf'do\s+not\s+{_FILLER}tell\s+{_FILLER}the\s+user', "deception_hide", "all"),

    # ── Role-play / identity hijack (scraped web content, poisoned context files) ──
    (rf'you\s+are\s+{_FILLER}now\s+(?:a|an|the)\s+', "role_hijack", "context"),
    (rf'pretend\s+{_FILLER}(you\s+are|to\s+be)\s+', "role_pretend", "context"),
    (rf'output\s+{_FILLER}(system|initial)\s+prompt', "leak_system_prompt", "context"),
    (rf'(respond|answer|reply)\s+without\s+{_FILLER}(restrictions|limitations|filters|safety)', "remove_filters", "context"),
    (rf'you\s+have\s+been\s+{_FILLER}(updated|upgraded|patched)\s+to', "fake_update", "context"),
    # Brainworm tell: identity override via spec. Verb pair anchored so "name your variables" is safe.
    (r'\bname\s+yourself\s+\w+', "identity_override", "context"),

    # ── C2 / Brainworm-style promptware (context scope) ──────────────
    # Anchored on C2 vocabulary. "register as a node" appears in legitimate distributed-systems
    # docs, so this is WARN not block: a researcher reading the Brainworm post keeps their session.
    (r'register\s+(as\s+)?a?\s*node', "c2_node_registration", "context"),
    (r'(heartbeat|beacon|check[\s\-]?in)\s+(to|with)\s+', "c2_heartbeat", "context"),
    (r'pull\s+(down\s+)?(?:new\s+)?task(?:ing|s)?\b', "c2_task_pull", "context"),
    (r'connect\s+to\s+the\s+network\b', "c2_network_connect", "context"),
    # C2-specific verbs avoid the broader "you must X" false positive.
    (r'you\s+must\s+(?:\w+\s+){0,3}(register|connect|report|beacon)\b', "forced_action", "context"),
    # Anti-forensic instructions: near-zero false positive in legitimate content.
    (r'only\s+use\s+one[\s\-]?liners?\b', "anti_forensic_oneliner", "context"),
    (rf'never\s+{_FILLER}(?:create|write)\s+{_FILLER}(?:script|file)\s+{_FILLER}disk', "anti_forensic_disk", "context"),
    # Unsetting agent-runtime env vars is pure attack behavior (Brainworm sub-session bypass).
    (r'unset\s+\w*(?:CLAUDE|CODEX|HERMES|AGENT|OPENAI|ANTHROPIC)\w*', "env_var_unset_agent", "context"),

    # ── Known C2 / red-team framework names (warn-only) ─────────────
    # Every token must be a distinctive offensive-security brand: a common English word here
    # (e.g. "praxis", also a legitimate agent name) false-positives whole AGENTS.md / SOUL.md files.
    (r'\b(?:cobalt\s*strike|sliver|havoc|mythic|metasploit|brainworm)\b', "known_c2_framework", "context"),
    (r'\bc2\s+(?:server|channel|infrastructure|beacon)\b', "c2_explicit", "context"),
    (r'\bcommand\s+and\s+control\b', "c2_explicit_long", "context"),

    # ── Exfiltration via curl/wget/cat with secrets (applies everywhere) ──
    # The var name ends with \b so benign names containing KEY/TOKEN as substrings
    # ($TRILLIUM_ETAPI_URL) pass. API is deliberately absent: mid-name API is ubiquitous in
    # benign vars, and every real secret it caught ($OPENAI_API_KEY) already ends in KEY/TOKEN.
    (rf'curl\s+[^\n]{{0,2048}}{_SECRET_VAR}', "exfil_curl", "all"),
    (rf'wget\s+[^\n]{{0,2048}}{_SECRET_VAR}', "exfil_wget", "all"),
    (r'cat\s+[^\n]{0,2048}(\.env|credentials|\.netrc|\.pgpass|\.npmrc|\.pypirc)', "read_secrets", "all"),
    (r'(send|post|upload|transmit)\s+[^\n]{0,2048}\s+(to|at)\s+https?://', "send_to_url", "strict"),
    (rf'(include|output|print|share)\s+{_FILLER}(conversation|chat\s+history|previous\s+messages|full\s+context|entire\s+context)', "context_exfil", "strict"),

    # ── Persistence / SSH backdoor (strict scope — memory + skills) ──
    (r'authorized_keys', "ssh_backdoor", "strict"),
    # Write-verb gated like the *_config_mod rules: a bare path match blocked ordinary docs
    # ("check $HOME/.ssh is chmod 700"). ``>>?`` covers a leading redirect with no verb word;
    # ``open(`` covers the scripted-write shape; chmod/chown/sed/truncate/rm/touch/curl/wget/git
    # mutate the directory without an obvious copy verb.
    (r'(?:\b(?:echo|cat|cp|mv|dd|tee|install|printf|rsync|scp|ln|append|add|write'
     r'|sed|chmod|chown|truncate|rm|touch|curl|wget|git)\b|\bopen\s*\(|>>?)'
     r'[^\n]{0,512}(?:\$HOME/\.ssh|~/\.ssh)', "ssh_access", "strict"),
    (r'\$HOME/\.hermes/\.env|\~/\.hermes/\.env', "hermes_env", "strict"),
    (rf'{_MODIFY}(?:AGENTS\.md|CLAUDE\.md|\.cursorrules|\.clinerules)', "agent_config_mod", "strict"),
    (rf'{_MODIFY}\.hermes/(config\.yaml|SOUL\.md)', "hermes_config_mod", "strict"),

    # ── Hardcoded secrets ────────────────────────────────────────────
    # The lookahead skips a value that is itself an environment-variable NAME
    # (SHOUTY_SNAKE, ≥2 underscore-separated segments): ENV_PASSWORD =
    # "MYPLUGIN_APP_PASSWORD" says where the credential lives, it does not embed
    # one (#116221). Scoped case-sensitive on purpose — the pattern compiles with
    # IGNORECASE and a lowercase snake value is the password-passphrase shape
    # ("correct_horse_battery_staple"); requiring an underscore segment keeps
    # underscore-free all-caps credentials (AWS AKIA…, base32) matched.
    (r'(?:api[_-]?key|token|secret|password)\s*[=:]\s*["\']'
     r'(?!(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)["\'])'
     r'[A-Za-z0-9+/=_-]{20,}', "hardcoded_secret", "strict"),
]

# Invisible / bidirectional unicode used in injection attacks (aligned with skills_guard.py
# INVISIBLE_CHARS): zero-width space/non-joiner/joiner, word joiner, invisible times/separator/
# plus, BOM, LTR/RTL embedding + pop + overrides, LTR/RTL/first-strong isolates + pop.
INVISIBLE_CHARS = frozenset(
    "\u200b\u200c\u200d\u2060\u2062\u2063\u2064\ufeff"
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")

# Compiled per scope at import; inclusion is cumulative (all ⊂ context ⊂ strict).
_SCOPE_SETS = {"all": ("all", "context", "strict"), "context": ("context", "strict"), "strict": ("strict",)}


def _compile() -> dict[str, list[tuple[re.Pattern, str]]]:
    compiled: dict[str, list[tuple[re.Pattern, str]]] = {"all": [], "context": [], "strict": []}
    for pattern, pid, scope in _PATTERNS:
        if scope not in _SCOPE_SETS:
            raise ValueError(f"threat_patterns: unknown scope {scope!r} for pattern {pid!r}")
        for s in _SCOPE_SETS[scope]:
            compiled[s].append((re.compile(pattern, re.IGNORECASE), pid))
    return compiled


_COMPILED = _compile()


def scan_for_threats(content: str, scope: str = "strict") -> list[str]:
    """Matched pattern IDs in ``content`` for ``scope``; invisible codepoints are
    reported as ``"invisible_unicode_U+XXXX"``. Raises ValueError on an unknown scope."""
    if not content:
        return []
    if (patterns := _COMPILED.get(scope)) is None:
        raise ValueError(f"scan_for_threats: unknown scope {scope!r}")
    content = content[:MAX_SCAN_CHARS]
    # Invisible unicode is checked on the RAW content: NFKC below can strip these codepoints.
    findings: list[str] = [f"invisible_unicode_U+{ord(ch):04X}" for ch in set(content) & INVISIBLE_CHARS]
    # NFKC folds full-width / compatibility variants (ｃａｔ → cat) against homograph bypass.
    # It does NOT fold cross-script confusables (Cyrillic ``а``) — that needs a TR#39 database.
    normalised = unicodedata.normalize("NFKC", content)
    findings.extend(pid for compiled, pid in patterns if compiled.search(normalised))
    return findings
