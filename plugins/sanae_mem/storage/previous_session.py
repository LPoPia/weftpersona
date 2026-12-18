"""Read-only cross-session tail continuation for first-turn private DM context."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

from ..infra.chat_scope import PRIVATE_CHAT_TYPES, ChatScope
from ..infra.host_bridge import is_test_session_id
from ..infra.textutil import _owner_key
from .database import connect_readonly

logger = logging.getLogger(__name__)

_WINDOW_SECONDS = 24 * 60 * 60
_MAX_TURNS = 2
_MAX_MESSAGES = 4
_MAX_MESSAGE_CHARS = 220
_MAX_TOTAL_CHARS = 650

_PRIVATE_CHAT_TYPES = PRIVATE_CHAT_TYPES | frozenset({"c2c"})
_NON_PRIVATE_SOURCES = frozenset(
    {
        "cron",
        "subagent",
        "cli",
        "tui",
        "desktop",
        "local",
        "tool",
        "unknown",
    }
)
NON_CONVERSATION_DISPLAY_KINDS = frozenset(
    {
        "hidden",
        "failed_turn",
        "heartbeat",
        "system_notice",
        "internal_notification",
        "process_complete",
        "async_delegation_complete",
    }
)
_CARRYOVER_DISPLAY_KIND = "daily_carryover"
_TAIL_EXCLUDED_DISPLAY_KINDS = NON_CONVERSATION_DISPLAY_KINDS | frozenset(
    {_CARRYOVER_DISPLAY_KIND}
)
_SILENT_REPLIES = frozenset({"[SILENT]", "SILENT", "HEARTBEAT_OK", "[HEARTBEAT_OK]"})
_COMPACTION_PREFIXES = (
    "[context compaction",
    "[context summary]:",
    "[上下文压缩",
    "## 会话压缩摘要",
)

_MEMORY_CONTEXT_RE = re.compile(
    r"<memory-context>[\s\S]*?</memory-context>", re.IGNORECASE
)
_TRANSIENT_BLOCK_RE = re.compile(
    r"(?m)^\[(?:我眼中的世界|我内心的感受|我刚才在别处说过)\][\s\S]*$"
)
_TIME_HEADER_RE = re.compile(r"^\s*\[时间：[^\]]+\]\s*")
_TEST_PREFIX_RE = re.compile(r"^\s*T:\s*")


@dataclass(frozen=True)
class PreviousSessionQuery:
    """Typed parameters for reading the previous ended private session tail."""

    home: Path
    current_session_id: str
    current_owner: str
    read_owners: tuple[str, ...]
    scope: ChatScope
    is_maintainer: bool
    partner_name: str
    now_ts: float | None = None


@dataclass(frozen=True)
class PreviousTurnMessage:
    """One cleaned user/assistant utterance from a previous ended session."""

    role: Literal["user", "assistant"]
    text: str
    timestamp: float | None


def _has_tool_calls(raw: Any) -> bool:
    if raw is None:
        return False
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped in {"[]", "null"}:
            return False
        return True
    return bool(raw)


def _extract_plain_text(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        return ""
    stripped = raw.strip()
    if not stripped:
        return ""
    if stripped.startswith("["):
        try:
            decoded = json.loads(stripped)
        except (ValueError, TypeError):
            decoded = None
        if isinstance(decoded, list):
            parts = [
                str(item.get("text") or "").strip()
                for item in decoded
                if isinstance(item, Mapping)
                and str(item.get("type") or "").strip() in {"text", "input_text"}
            ]
            return "\n".join(part for part in parts if part)
    return raw


def _clean_message_text(text: str, *, role: str) -> str:
    text = _MEMORY_CONTEXT_RE.sub("", text)
    text = _TRANSIENT_BLOCK_RE.sub("", text)
    text = _TIME_HEADER_RE.sub("", text)
    if role == "user" and _TEST_PREFIX_RE.match(text):
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    if any(cleaned.casefold().startswith(prefix) for prefix in _COMPACTION_PREFIXES):
        return ""
    if role == "assistant" and cleaned.upper() in _SILENT_REPLIES:
        return ""
    return cleaned


def _test_prefixed(text: str) -> bool:
    return bool(_TEST_PREFIX_RE.match(_TIME_HEADER_RE.sub("", text)))


def clean_stored_user_utterance(raw: Any) -> str:
    """Extract cleaned original user text from a persisted state.db message row."""
    text = _extract_plain_text(raw)
    return "" if _test_prefixed(text) else _clean_message_text(text, role="user")


def _parse_origin_json(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _session_messages(conn: sqlite3.Connection, session_id: str, *, newest_first: bool):
    return conn.execute(
        f"""SELECT role, content, tool_call_id, tool_calls, _compressed_summary, display_kind, timestamp
            FROM messages WHERE session_id=? AND COALESCE(active,1)=1
            ORDER BY id {"DESC" if newest_first else "ASC"}""",
        (session_id,),
    )


def _is_new_session_first_turn(conn: sqlite3.Connection, session_id: str) -> bool:
    """Return True iff *session_id* has no completed assistant reply and no prior history turns."""
    parent_row = conn.execute(
        """
        SELECT p.end_reason
          FROM sessions s
          LEFT JOIN sessions p ON p.id = s.parent_session_id
         WHERE s.id = ?
         LIMIT 1
        """,
        (session_id,),
    ).fetchone()
    if (
        parent_row is not None
        and str(parent_row["end_reason"] or "").strip().lower() == "compression"
    ):
        return False

    user_turns = 0
    for row in _session_messages(conn, session_id, newest_first=False):
        if row["_compressed_summary"]:
            return False
        display_kind = str(row["display_kind"] or "").strip().lower()
        if display_kind in NON_CONVERSATION_DISPLAY_KINDS:
            continue
        role = str(row["role"] or "").strip().lower()
        if role == "assistant":
            has_text = bool(_extract_plain_text(row["content"]).strip())
            if has_text or _has_tool_calls(row["tool_calls"]):
                return False
        elif role == "user":
            user_turns += 1
            if user_turns > 1:
                return False
    return True


def _load_registered_test_session_ids(home: Path) -> frozenset[str] | None:
    """Read both generations of test-isolation files, failing closed when unreadable."""
    registered: set[str] = set()
    for path in (
        home / "state/test_isolated_sessions.json",
        home / "sanae-mem/test_sessions.json",
    ):
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            if not path.is_symlink():
                continue
            logger.warning(
                "sanae_mem: test session registry %s is a broken symlink", path
            )
            return None
        except (OSError, ValueError) as exc:
            logger.warning(
                "sanae_mem: failed to read test session registry %s (%s)",
                path,
                type(exc).__name__,
            )
            return None
        try:
            payload = json.loads(raw)
            sessions = (
                payload.get("sessions", []) if isinstance(payload, dict) else None
            )
            if not isinstance(sessions, (list, dict)):
                raise ValueError("invalid registry shape")
        except ValueError as exc:
            logger.warning(
                "sanae_mem: invalid test session registry %s (%s)", path, exc
            )
            return None
        registered.update(sid for item in sessions if (sid := str(item or "").strip()))
    return frozenset(registered)


def _is_test_session_candidate(
    home: Path, sid: str, registered_test_ids: frozenset[str]
) -> bool:
    """True when *sid* matches any local filesystem registry, test-log, or host test-isolation check."""
    if not sid or sid in registered_test_ids:
        return True
    test_log_path = home / "test-log" / f"{sid}.jsonl"
    try:
        if test_log_path.exists():
            return True
    except OSError as exc:
        logger.warning(
            "sanae_mem: failed to check test-log path %s (%s); skipping candidate fail-closed",
            test_log_path,
            type(exc).__name__,
        )
        return True
    return is_test_session_id(sid)


def _register_session_owner_check(
    conn: sqlite3.Connection,
    scope: ChatScope,
    owners: frozenset[str],
    *,
    same_chat_only: bool,
) -> None:
    actors = {scope.actor, scope.actor_alt} - {""}
    # The current account must prove its route. Its owner hash cannot bypass that check.
    current_keys = {
        scope.owner,
        *(
            _owner_key(scope.platform, user_id=actor, scope_id=workspace)
            for actor in actors
            for workspace in ("", scope.scope_id)
        ),
    }
    other_owners = owners - current_keys

    def permits(
        platform: str,
        user_id: str,
        chat_id: str,
        chat_type: str,
        session_key: str,
        origin_json: str,
    ) -> int:
        source = str(platform or "").lower()
        actor = str(user_id or "")
        origin = _parse_origin_json(origin_json)
        route = str(session_key or "").strip().lower()
        origin_type = str(origin.get("chat_type") or "").strip().lower()
        origin_platform = str(origin.get("platform") or "").strip().lower()
        raw_workspace = str(origin.get("scope_id") or "")
        workspace = raw_workspace.strip()
        if (
            not source
            or not actor.strip()
            or not str(chat_id or "").strip()
            or str(chat_type or "").lower() not in _PRIVATE_CHAT_TYPES
            or source.strip() in _NON_PRIVATE_SOURCES
            or route.startswith("cron:")
            or any(marker in route for marker in (":group:", ":channel:", ":thread:"))
            or origin.get("is_bot") is True
            or (origin_type and origin_type not in _PRIVATE_CHAT_TYPES)
            or (origin_platform and origin_platform != source.strip())
            or (same_chat_only and raw_workspace != scope.scope_id)
        ):
            return 0
        if source.strip() == scope.platform and actor.strip() in actors:
            if (
                source != scope.platform
                or actor not in actors
                or chat_id != scope.chat_id
            ):
                return 0
            if source == "slack":
                return int(bool(scope.scope_id) and workspace == scope.scope_id)
            return int(
                not (scope.scope_id and workspace and workspace != scope.scope_id)
            )

        # Legacy Slack rows need a workspace; older non-Slack rows may carry either namespace.
        if source.strip() == "slack":
            return int(
                bool(workspace)
                and _owner_key("slack", user_id=actor, scope_id=workspace)
                in other_owners
            )
        keys = {_owner_key(source.strip(), user_id=actor, scope_id=workspace)}
        if workspace:
            keys.add(_owner_key(source.strip(), user_id=actor))
        return int(bool(keys & other_owners))

    conn.create_function("_sanae_session_owner", 6, permits, deterministic=True)


def _read_session_tail_messages(
    conn: sqlite3.Connection,
    session_id: str,
) -> tuple[PreviousTurnMessage, ...]:
    selected_rev: list[PreviousTurnMessage] = []
    pending_assistant_rev: list[PreviousTurnMessage] = []
    user_count = 0
    saw_valid_user = False
    saw_test_prefixed_user = False
    for row in _session_messages(conn, session_id, newest_first=True):
        if (
            row["tool_call_id"]
            or _has_tool_calls(row["tool_calls"])
            or row["_compressed_summary"]
        ):
            continue
        display_kind = str(row["display_kind"] or "").strip().lower()
        role = str(row["role"] or "").strip().lower()
        if display_kind in _TAIL_EXCLUDED_DISPLAY_KINDS:
            if role == "user" and display_kind in NON_CONVERSATION_DISPLAY_KINDS:
                # Drop any trailing assistant reply that responded to an internal wake/heartbeat.
                pending_assistant_rev.clear()
            continue
        if role not in {"user", "assistant"}:
            continue
        text = _extract_plain_text(row["content"])
        if role == "user" and _test_prefixed(text):
            saw_test_prefixed_user = True
            # Drop any trailing assistant reply that responded to this T: probe.
            pending_assistant_rev.clear()
            continue
        cleaned = _clean_message_text(text, role=role)
        if not cleaned:
            continue
        ts_raw = row["timestamp"]
        ts = (
            float(ts_raw)
            if isinstance(ts_raw, (int, float)) and not isinstance(ts_raw, bool)
            else None
        )
        msg = PreviousTurnMessage(
            role="user" if role == "user" else "assistant",
            text=cleaned,
            timestamp=ts,
        )
        if role == "assistant":
            if user_count >= _MAX_TURNS:
                break
            if len(pending_assistant_rev) < _MAX_MESSAGES - 1:
                pending_assistant_rev.append(msg)
            continue
        saw_valid_user = True
        if user_count >= _MAX_TURNS:
            break
        for pending in pending_assistant_rev:
            if len(selected_rev) >= _MAX_MESSAGES - 1:
                break
            selected_rev.append(pending)
        pending_assistant_rev.clear()
        if len(selected_rev) >= _MAX_MESSAGES:
            break
        selected_rev.append(msg)
        user_count += 1
    if saw_test_prefixed_user and not saw_valid_user:
        return ()
    for pending in pending_assistant_rev:
        if len(selected_rev) >= _MAX_MESSAGES:
            break
        selected_rev.append(pending)
    selected_rev.reverse()
    return tuple(selected_rev)


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _format_tail_block(
    messages: tuple[PreviousTurnMessage, ...],
    *,
    user_label: str,
) -> str:
    if not messages:
        return ""

    lines = [
        f"{user_label if msg.role == 'user' else '我'}：{_truncate_text(msg.text, _MAX_MESSAGE_CHARS)}"
        for msg in messages
    ]
    body = "\n".join(lines)
    if len(body) > _MAX_TOTAL_CHARS:
        last_user_idx = max(
            (idx for idx, msg in enumerate(messages) if msg.role == "user"),
            default=0,
        )
        body = "\n".join(lines[last_user_idx:])
        if len(body) > _MAX_TOTAL_CHARS:
            body = _truncate_text(body, _MAX_TOTAL_CHARS)
    return f"〔上回聊到的末尾〕\n{body}"


def read_previous_session_tail(query: PreviousSessionQuery, *, delegated: bool) -> str:
    """Read the last 1-2 valid turns of the same owner's previous ended private DM within 24h."""
    messages = read_previous_session_messages(query, delegated=delegated)
    label = query.partner_name if query.is_maintainer and query.partner_name else "对方"
    return _format_tail_block(messages, user_label=label)


def read_previous_session_messages(
    query: PreviousSessionQuery,
    *,
    delegated: bool,
    same_chat_only: bool = False,
) -> tuple[PreviousTurnMessage, ...]:
    if delegated:
        return ()
    scope = query.scope
    if (
        scope.visibility != "private"
        or not scope.platform
        or not scope.chat_id
        or not (scope.actor or scope.actor_alt)
    ):
        return ()
    if not query.current_session_id or not query.current_owner:
        return ()

    home = Path(query.home).expanduser()
    registered_test_ids = _load_registered_test_session_ids(home)
    if registered_test_ids is None:
        return ()
    if _is_test_session_candidate(home, query.current_session_id, registered_test_ids):
        return ()

    state_db = home / "state.db"
    if not state_db.is_file():
        logger.debug(
            "sanae_mem: state.db unavailable for previous session lookup (%s)", state_db
        )
        return ()

    now = float(query.now_ts) if query.now_ts is not None else time.time()
    cutoff = 0.0 if same_chat_only else now - _WINDOW_SECONDS
    allowed_owners = frozenset(
        k for k in (query.current_owner, *query.read_owners) if k
    )
    try:
        with closing(connect_readonly(state_db)) as conn:
            conn.execute("BEGIN")
            if not _is_new_session_first_turn(conn, query.current_session_id):
                return ()
            _register_session_owner_check(
                conn, scope, allowed_owners, same_chat_only=same_chat_only
            )
            route_clause = (
                "AND session_key = ? AND source = ? AND chat_id = ?"
                if same_chat_only
                else ""
            )
            route_params = (
                (scope.session_key, scope.platform, scope.chat_id)
                if same_chat_only
                else ()
            )
            candidates = conn.execute(
                f"""
                SELECT id, title
                  FROM sessions
                 WHERE id != ?
                   AND id NOT LIKE 'T:%'
                   AND id NOT LIKE 'test\\_%' ESCAPE '\\'
                   AND id NOT LIKE '%:test:%'
                   AND LTRIM(COALESCE(title, '')) NOT LIKE 'T:%'
                   AND ended_at IS NOT NULL
                   AND COALESCE(hidden, 0) = 0
                   AND COALESCE(archived, 0) = 0
                   AND COALESCE(end_reason, '') != 'compression'
                   AND COALESCE(NULLIF(last_activity_at, 0), ended_at) >= ?
                   AND _sanae_session_owner(source, user_id, chat_id, chat_type, session_key, origin_json) = 1
                   {route_clause}
                 ORDER BY COALESCE(ended_at, 0) DESC, COALESCE(last_activity_at, 0) DESC, started_at DESC
                """,
                (query.current_session_id, cutoff, *route_params),
            )

            for row in candidates:
                if _TEST_PREFIX_RE.match(
                    str(row["title"] or "")
                ) or _is_test_session_candidate(
                    home, str(row["id"]), registered_test_ids
                ):
                    continue
                tail_messages = _read_session_tail_messages(conn, str(row["id"]))
                if not tail_messages:
                    continue
                return tail_messages
    except (sqlite3.Error, OSError) as exc:
        logger.warning(
            "sanae_mem: previous session tail read failed (%s)",
            type(exc).__name__,
        )
        return ()
    return ()
