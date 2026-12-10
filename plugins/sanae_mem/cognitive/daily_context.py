from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

logger = logging.getLogger(__name__)

from ..infra.event_fields import _split_known_meme_notes
from .daily_inputs import (
    SELF_UTTERANCE_MARKER, _assistant_quote_safe,
    _image_parts, _is_second_person_clause,
    _is_system_injection, _known_item_lines,
    _looks_secret, _model_safe_text, _normalize_input,
    _recent_dialogue,
    _row_has, _semantic_eligible, turn_context_block as _turn_context_block,
    flatten_user_text,
)
from sanae_mem.cognitive.state.contracts import CuriosityThreadItem, InboundMemeMatch
from .daily_inputs import (
    DAILY_SEMANTIC_MAX_TOKENS, DAILY_SEMANTIC_SEEN_MAX,
    DAILY_SEMANTIC_TIMEOUT, KIND_CONSTRAINT, KIND_FACT, KIND_THREAD,
    MAX_OPEN_THREADS,
    SOURCE_STATEMENT,
    _CHAT_META, _Decision, _EVENT_SLOT_PREFIX,
    _IMAGE_ONLY_TEXT, _RECORD_SUPPRESSION, _life_fragment_slot,
    _norm_text, _now_iso,
)
from ..infra.clock import sleep_day_iso
from ..infra.status_store import write_component_status
from ..governance.account_binding import daily_memory_identity as daily_memory_identity
from .daily_semantics import SemanticItem, validate_candidates
from .daily_state import KIND_PRIVATE_NOTE, DailyState, DailyWriteRejected, _row_source
from sanae_mem.cognitive.state.curiosity_slot import active_curiosity_items
from ..storage.sqlite_facade import SqliteFacade
from ..governance.source_context import (
    ChatIdentity,
    ChatScope,
    current_chat_scope,
    current_source_record,
    daily_profile_key as daily_profile_key,
    in_public_interaction,
    resolve_chat_identity,
)

from . import daily_semantics

_ASCII_SLOT_RE = re.compile(r"^[A-Za-z0-9_:-]{1,32}$")


def _event_slot(key: str) -> str:
    normalized = re.sub(r"\s+", "", str(key or ""))
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]
    return _EVENT_SLOT_PREFIX + digest


def _semantic_slot(item: SemanticItem, text: str) -> str:
    event_key = re.sub(r"\s+", "", item.event_key)
    if item.kind == KIND_CONSTRAINT:
        if event_key and _ASCII_SLOT_RE.fullmatch(event_key):
            return event_key
        seed = event_key or _norm_text(text)
        digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]
        return "constraint:" + digest
    if item.kind == KIND_THREAD:
        seed = event_key or _norm_text(text)
        digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]
        return "thread:" + digest
    if item.kind == KIND_PRIVATE_NOTE:
        return "note:" + event_key.casefold()
    if event_key:
        return _event_slot(event_key)
    return _life_fragment_slot(text)


def identity_matches(cached: tuple[str, ...], sender_id: str) -> bool:
    sender = str(sender_id or "").strip()
    return bool(sender) and sender in cached


@dataclass(frozen=True)
class DailyBinding:
    session_id: str
    agent_context: str
    platform: str
    owner_key: str
    profile_key: str
    owner_platform: str
    owner_accounts: tuple[str, ...]

    @property
    def scope(self) -> tuple[str, str] | None:
        if not self.owner_key or not self.profile_key:
            return None
        return self.owner_key, self.profile_key


class DailyModel(Protocol):
    def complete(
        self, messages: list[dict[str, str]], *, task: str, temperature: float,
        max_tokens: int, timeout: float, purpose: str,
    ) -> object: ...


@dataclass(frozen=True)
class DailyTurnResult:
    recorded: bool = False
    error: str = ""
    checked: bool = False


@dataclass(frozen=True)
class _DailyExtraction:
    decisions: tuple[_Decision, ...] = ()
    checked: bool = False
    error: str = ""
    entries: tuple[tuple[str, str, int, int], ...] = ()


def _entry_versions(rows: Sequence[sqlite3.Row]) -> tuple[tuple[str, str, int, int], ...]:
    return tuple(
        (str(row["kind"]), str(row["slot"]), int(row["entry_id"]), int(row["version"]))
        for row in rows
    )


class _DailyExtractionError(RuntimeError):
    """An operational failure or rejected result from daily extraction."""


def _format_inbound_memes(inbound_memes: Sequence[InboundMemeMatch]) -> str:
    """Format structured InboundMemeMatch items for semantic daily_context extraction."""
    lines: list[str] = []
    seen: set[tuple[int, str]] = set()
    for item in inbound_memes:
        key = (item.record_id, item.title)
        if key in seen:
            continue
        seen.add(key)
        title = str(item.title or "").strip() or "未命名"
        meaning = str(item.meaning or "").strip() or "（无文字解释，仅素材）"
        rid_prefix = f"记录#{int(item.record_id)}" if item.record_id > 0 else "记录"
        lines.append(f"- {rid_prefix}「{title}」：{meaning}")
    return "\n".join(lines)


class DailyContext:
    def __init__(
        self, sqlite: SqliteFacade, daily_state: DailyState, *,
        config: Mapping[str, object], current_binding: Callable[[], DailyBinding],
        current_model: Callable[[], DailyModel | None], persona_name: str,
    ) -> None:
        self._sqlite = sqlite
        self._daily_state = daily_state
        self._config = config
        self._current_binding = current_binding
        self._current_model = current_model
        self._persona_name = persona_name.strip()
        self._daily_semantic_seen: dict[tuple[str, str], None] = {}
        self._daily_semantic_lock = threading.Lock()

    def reconfigure(self, *, config: Mapping[str, object], persona_name: str) -> None:
        self._config = config
        self._persona_name = persona_name.strip()
        with self._daily_semantic_lock:
            self._daily_semantic_seen.clear()

    def check_pre_llm_identity(self, *, session_id: str, platform: str, sender_id: str) -> None:
        # Diagnose identity failures before generation. Daily writes use verified delivery.
        self._daily_turn_scope(session_id, platform, sender_id, require_current=True)

    def _resolve_daily_identity(self) -> tuple[ChatScope, ChatIdentity] | None:
        scope = current_chat_scope()
        if not isinstance(scope, ChatScope):
            raise TypeError(
                f"current_chat_scope returned {type(scope).__name__}, expected ChatScope"
            )
        if scope.visibility == "unknown":
            return None
        if self._sqlite.is_open:
            identity = self._sqlite.read(
                lambda conn: resolve_chat_identity(scope, self._config, connection=conn)
            )
        else:
            identity = resolve_chat_identity(scope, self._config, connection=None)
        if not isinstance(identity, ChatIdentity):
            raise TypeError(
                f"resolve_chat_identity returned invalid identity {type(identity).__name__}"
            )
        return scope, identity

    def _daily_turn_scope(
        self, session_id: str, platform: str, sender_id: str, *, require_current: bool = False,
    ) -> tuple[str, str] | None:
        if not session_id or in_public_interaction():
            return None
        binding = self._current_binding()
        if binding.agent_context != "primary":
            return None
        if require_current and session_id != binding.session_id:
            return None
        daily_scope = binding.scope
        if daily_scope is None:
            return None
        try:
            resolved = self._resolve_daily_identity()
        except (sqlite3.Error, RuntimeError, TypeError) as exc:
            logger.warning(
                "sanae_mem: daily identity resolution failed (%s)", type(exc).__name__
            )
            return None
        if resolved is not None:
            scope, identity = resolved
            if scope.visibility != "private" or not identity.maintainer:
                return None
            if identity.private_owner_key != daily_scope[0]:
                return None
            turn_platform = str(platform or scope.platform or "").strip().lower()
            if scope.platform and turn_platform and turn_platform != scope.platform:
                return None
            if binding.platform and scope.platform and scope.platform != binding.platform:
                return None
            if sender_id and not identity_matches((scope.actor, scope.actor_alt), sender_id):
                return None
            return daily_scope
        if platform != binding.platform or platform != binding.owner_platform:
            return None
        if platform == "slack":
            return None
        if not identity_matches(binding.owner_accounts, sender_id):
            return None
        return daily_scope

    def record_completed_turn(
        self,
        session_id: str,
        assistant_content: str,
        history: object,
        *,
        sender_id: str,
        platform: str,
        user_message: object,
        turn_id: str,
        plugin_user_context: str = "",
    ) -> bool:
        return self.record_completed_turn_result(
            session_id, assistant_content, history, sender_id=sender_id, platform=platform,
            user_message=user_message, turn_id=turn_id, plugin_user_context=plugin_user_context,
        ).recorded

    def record_completed_turn_result(
        self,
        session_id: str,
        assistant_content: str,
        history: object,
        *,
        sender_id: str,
        platform: str,
        user_message: object,
        turn_id: str,
        plugin_user_context: str = "",
        inbound_memes: Sequence[InboundMemeMatch] = (),
        delivered_at: float | None = None,
        authored_user_message: str | None = None,
    ) -> DailyTurnResult:
        sender_id = str(sender_id or "")
        platform = str(platform or "")
        scope = self._daily_turn_scope(session_id, platform, sender_id)
        if scope is None or not self._daily_source_allows(sender_id):
            return DailyTurnResult(error="identity_rejected")
        user_text, meme_notes = _split_known_meme_notes(flatten_user_text(user_message))
        if "[OUT-OF-BAND]【B站收件箱内部唤醒】" in user_text:
            return DailyTurnResult()
        today = sleep_day_iso(delivered_at)
        context = str(plugin_user_context or "")
        elsewhere = _turn_context_block(context, SELF_UTTERANCE_MARKER)
        meme_summary = _format_inbound_memes(inbound_memes)
        meme = "\n".join(part for part in (meme_notes, meme_summary) if part)
        key = (session_id, turn_id)
        with self._daily_semantic_lock:
            seen = self._daily_semantic_seen
            if turn_id and key in seen:
                return DailyTurnResult()
            try:
                extraction = self._daily_semantic_decisions(
                    user_text, history, today, scope=scope, assistant=assistant_content,
                    elsewhere=elsewhere, meme=meme, authored=(authored_user_message or "") if turn_id else "",
                )
            except _DailyExtractionError as exc:
                logger.warning("sanae_mem: daily semantics skipped (%s)", exc)
                extraction = _DailyExtraction(error=str(exc))
            except sqlite3.Error as exc:
                logger.warning("sanae_mem: daily semantics state read failed (%s)", type(exc).__name__)
                extraction = _DailyExtraction(error="db_read_failed")
            decisions = list(extraction.decisions)
            if _image_parts(user_message) or meme_notes:
                decisions.insert(0, _Decision(
                    KIND_FACT, "media:image:" + today, "set", _IMAGE_ONLY_TEXT, "", None,
                ))
            try:
                with self._sqlite.transaction():
                    stale_slots: frozenset[tuple[str, str]] = frozenset()
                    if extraction.checked and extraction.decisions:
                        owner, profile = scope
                        current = {
                            (kind, slot): (eid, version)
                            for kind, slot, eid, version in _entry_versions(
                                self._semantic_entries(owner, profile, today)
                            )
                        }
                        original = {
                            (kind, slot): (eid, version)
                            for kind, slot, eid, version in extraction.entries
                        }
                        stale_slots = frozenset(
                            key for key in original.keys() | current.keys()
                            if original.get(key) != current.get(key)
                        )
                    recorded = self._daily_state.apply(
                        scope, decisions, today, session_id, stale_slots=stale_slots, turn_id=turn_id,
                    )
            except (sqlite3.Error, DailyWriteRejected) as exc:
                logger.warning("sanae_mem: daily_context write failed (%s)", type(exc).__name__)
                return DailyTurnResult(error="db_write_failed", checked=extraction.checked)
            if turn_id:
                seen[key] = None
                while len(seen) > DAILY_SEMANTIC_SEEN_MAX:
                    seen.pop(next(iter(seen)))
            return DailyTurnResult(recorded=recorded, error=extraction.error, checked=extraction.checked)

    def _semantic_entries(self, owner: str, profile: str, today: str) -> list[sqlite3.Row]:
        return [
            *self._daily_state.list_active_daily_entries(owner_key=owner, profile_key=profile, today=today),
            *(row for row in self._daily_state.list_private_entries(
                owner_key=owner, profile_key=profile, today=today,
            ) if row["kind"] == KIND_PRIVATE_NOTE),
        ]

    def _daily_semantic_decisions(
        self, user_text: str, conversation_history: object, today: str,
        *, scope: tuple[str, str], assistant: str, elsewhere: str = "", meme: str = "", authored: str = "",
    ) -> _DailyExtraction:
        model_text = _model_safe_text(_normalize_input(user_text))
        if _looks_secret(authored) or _is_system_injection(authored):
            authored = ""
        if not _semantic_eligible(model_text):
            return _DailyExtraction()
        model = self._current_model()
        if model is None:
            raise _DailyExtractionError("model_failed")
        assistant = assistant.strip()
        assistant_safe = assistant if _assistant_quote_safe(assistant) else ""
        owner, profile = scope
        rows = self._sqlite.read(
            lambda _conn: self._semantic_entries(owner, profile, today)
        )
        note_rows = [row for row in rows if row["kind"] == KIND_PRIVATE_NOTE]
        slot_counts = Counter(str(row["slot"]) for row in rows)
        ambiguous = {str(row["slot"]) for row in note_rows if slot_counts[str(row["slot"])] > 1}
        known = [
            row for row in rows if row["kind"] != KIND_PRIVATE_NOTE and row["slot"] not in ambiguous
            and (row["kind"] != KIND_FACT or _row_source(row) == SOURCE_STATEMENT)
        ]
        notes = [row for row in note_rows if row["slot"] not in ambiguous] if authored else []
        if isinstance(conversation_history, (list, tuple)):
            for index in range(len(conversation_history) - 1, -1, -1):
                entry = conversation_history[index]
                if isinstance(entry, Mapping) and entry.get("role") == "user":
                    conversation_history = conversation_history[:index + 1]
                    break
        persona_name = self._persona_name
        recent = (
            _recent_dialogue(conversation_history, persona_name=persona_name)
            if persona_name else _recent_dialogue(conversation_history)
        )
        known_lines, known_map, known_slots = _known_item_lines(known)
        note_lines, note_map, note_slots = _known_item_lines(notes)
        known_lines.extend(note_lines)
        known_map.update(note_map)
        known_slots.update(note_slots)
        known_dates = {}
        for row in (*known, *notes):
            slot = str(row["slot"] or "")
            if slot not in known_slots:
                continue
            opened = str(row["opened_on"] or "").strip() if _row_has(row, "opened_on") else ""
            if opened:
                known_dates[slot] = opened
        raw = daily_semantics.call_llm(
            model, message=model_text, recent=recent, known_items=known_lines,
            timeout=DAILY_SEMANTIC_TIMEOUT, max_tokens=DAILY_SEMANTIC_MAX_TOKENS,
            assistant=assistant_safe, elsewhere=elsewhere, meme=meme,
            persona_name=persona_name, authored=authored,
        )
        if raw is None:
            raise _DailyExtractionError("model_failed")
        items = daily_semantics.parse_items(raw)
        if items is None:
            raise _DailyExtractionError("invalid_model_output")
        sources = daily_semantics.Sources(
            message=model_text,
            known_map=known_map,
            known_slots=known_slots,
            known_dates=known_dates,
            authored_message=authored,
        )
        validation = validate_candidates(items, sources=sources, today=today)
        return _DailyExtraction(
            decisions=tuple(self._semantic_items_to_decisions(validation.items, known_map)),
            checked=True,
            error="validation_rejected" if validation.rejected else "",
            entries=_entry_versions(rows),
        )

    @staticmethod
    def _semantic_items_to_decisions(
        items: Sequence[SemanticItem], known_map: dict[str, str],
    ) -> list[_Decision]:
        out: list[_Decision] = []
        for item in items:
            text = str(item.text or "").strip()
            expires = item.expires_on
            if item.action == "close":
                kind = known_map.get(item.target_slot, item.kind)
                out.append(_Decision(kind, item.target_slot, "clear", "", item.quote))
                continue
            if item.kind == KIND_FACT and (
                _CHAT_META.fullmatch(text) or _is_second_person_clause(text)
            ):
                continue
            if not text:
                continue
            if _looks_secret(text) or _is_system_injection(text):
                continue
            if item.action == "update":
                kind = known_map.get(item.target_slot, item.kind)
                action = "update" if kind == KIND_PRIVATE_NOTE else "set"
                out.append(_Decision(kind, item.target_slot, action, text, item.quote, expires, topics=item.topics))
                continue
            slot = _semantic_slot(item, text)
            out.append(_Decision(item.kind, slot, "set", text, item.quote, expires, topics=item.topics))
        return sorted(out, key=lambda decision: decision.kind == KIND_PRIVATE_NOTE and decision.action == "update")

    def _daily_source_allows(self, sender_id: str) -> bool:
        try:
            scope = current_chat_scope()
            if not isinstance(scope, ChatScope) or scope.visibility != "private":
                visibility = (
                    scope.visibility
                    if isinstance(scope, ChatScope)
                    and scope.visibility in {"unknown", "public", "local"}
                    else "invalid"
                )
                logger.warning("sanae_mem: daily source rejected (scope_visibility=%s)", visibility)
                return False
            identity = self._sqlite.read_optional(
                lambda conn: resolve_chat_identity(scope, self._config, connection=conn)
            )
            if not isinstance(identity, ChatIdentity) or not identity.maintainer:
                logger.warning("sanae_mem: daily source rejected (non_maintainer_identity)")
                return False
            daily_owner_key = self._current_binding().owner_key
            if not daily_owner_key or identity.private_owner_key != daily_owner_key:
                logger.warning("sanae_mem: daily source rejected (owner_key_mismatch)")
                return False
            source = current_source_record(maintainer=identity.maintainer, scope=scope)
            if not isinstance(source, dict) or str(source.get("kind") or "") != "maintainer":
                if source is None:
                    source_kind = "missing"
                elif isinstance(source, dict):
                    raw_kind = str(source.get("kind") or "")
                    source_kind = (
                        raw_kind
                        if raw_kind in {"external_user", "group_member", "self", "video", "unknown"}
                        else "invalid"
                    )
                else:
                    source_kind = "invalid"
                logger.warning("sanae_mem: daily source rejected (source_kind=%s)", source_kind)
                return False
            if sender_id and not identity_matches((scope.actor, scope.actor_alt), sender_id):
                logger.warning("sanae_mem: daily source rejected (sender_mismatch)")
                return False
            author = str(source.get("author_id") or "").strip()
            if not author or not identity_matches((scope.actor, scope.actor_alt), author):
                logger.warning("sanae_mem: daily source rejected (author_mismatch)")
                return False
            scope_platform = str(scope.platform or "").strip().lower()
            source_platform = str(source.get("platform") or "").strip().lower()
            if not scope_platform or not source_platform or source_platform != scope_platform:
                logger.warning("sanae_mem: daily source rejected (platform_mismatch)")
                return False
        except (sqlite3.Error, RuntimeError, TypeError, ValueError, KeyError) as exc:
            logger.warning("sanae_mem: daily source check failed (%s)", type(exc).__name__)
            return False
        return True

    def render_maintainer_daily_facts(self, *, now: float | datetime | None = None) -> str:
        scope = self._current_binding().scope
        if scope is None or not self._sqlite.is_open:
            return ""
        try:
            return self._daily_state.render(scope, sleep_day_iso(now), now=now)
        except (sqlite3.Error, RuntimeError) as exc:
            logger.warning("sanae_mem: daily_context render failed (%s)", type(exc).__name__)
            return ""

    def active_curiosity_thread_items(
        self, *, today: str | None = None,
    ) -> tuple[CuriosityThreadItem, ...]:
        """Structured open curiosity threads for Step-3 TurnStateSnapshot."""
        scope = self._current_binding().scope
        if scope is None:
            return ()
        day = today or sleep_day_iso()
        rows = self._daily_state.list_active_daily_entries(
            owner_key=scope[0], profile_key=scope[1], today=day,
        )
        return active_curiosity_items(rows, day)

    def active_curiosity_threads(self, *, today: str | None = None) -> list[str]:
        """她自己留着待空闲时查一查的好奇心小尾巴（不进每轮聊天尾注）。"""
        return [item.text for item in self.active_curiosity_thread_items(today=today)]

    def record_video_curiosity(
        self, title: str, content: str, *, session_id: str = "", today: str | None = None,
    ) -> DailyTurnResult:
        """Extract at most one OPEN_THREAD curiosity when she finishes watching a video."""
        model = self._current_model()
        if model is None or not self._sqlite.is_open:
            return DailyTurnResult()
        binding = self._current_binding()
        active_session = session_id or binding.session_id
        scope = binding.scope
        if scope is None:
            return DailyTurnResult()
        day = today or sleep_day_iso()
        material = _model_safe_text(_normalize_input(f"《{title}》：{content}"))
        if not material or _RECORD_SUPPRESSION.search(material):
            return DailyTurnResult()
        owner, profile = scope
        def failure(stage: str, error: str) -> DailyTurnResult:
            logger.warning("sanae_mem: video curiosity %s failed (%s)", stage, error)
            if (db_path := self._sqlite.db_path) is not None:
                write_component_status(
                    db_path.parent, "video_curiosity", ok=False, stage=stage,
                    error=error, session_id=active_session, track_recovery=True, transport=True,
                )
            return DailyTurnResult(error=error, checked=True)

        try:
            def _load_thread_snapshot(_conn: sqlite3.Connection) -> tuple[bool, list[sqlite3.Row]]:
                stats = self._daily_state.daily_active_stats(owner_key=owner, profile_key=profile)
                if stats["counts"].get(KIND_THREAD, 0) >= MAX_OPEN_THREADS:
                    return True, []
                return False, self._daily_state.list_active_daily_entries(
                    owner_key=owner, profile_key=profile, today=day,
                )

            at_limit, rows = self._sqlite.read(_load_thread_snapshot)
            if at_limit:
                return DailyTurnResult()
        except (sqlite3.Error, OSError) as exc:
            return failure("read", type(exc).__name__)
        known = [row for row in rows if str(row["kind"]) == KIND_THREAD]
        known_lines, known_map, known_slots = _known_item_lines(known)
        raw = daily_semantics.call_video_curiosity_llm(
            model, material=material, known_items=known_lines,
            timeout=DAILY_SEMANTIC_TIMEOUT, max_tokens=240,
        )
        parsed = daily_semantics.parse_items(raw)
        if parsed is None:
            return failure("extract", "model_unavailable" if raw is None else "invalid_model_output")
        items = [
            item for item in parsed
            if str(item.get("kind") or "").upper() == KIND_THREAD
            and str(item.get("action") or "set").lower() == "set"
        ]
        sources = daily_semantics.Sources(
            message=material,
            known_map=known_map, known_slots=known_slots,
        )
        validated = validate_candidates(items, sources=sources, today=day).items
        book_title = f"《{str(title or '').strip('《》 ')}》" if str(title or "").strip("《》 ") else ""
        decisions = []
        for d in self._semantic_items_to_decisions(validated, known_map):
            if d.kind == KIND_THREAD and d.action == "set":
                quote = d.quote or ""
                if book_title and book_title not in quote and book_title not in (d.text or ""):
                    quote = f"{book_title} {quote}".strip()
                decisions.append(_Decision(d.kind, d.slot, d.action, d.text, quote, d.expires_on))
                break
        if not decisions:
            if (db_path := self._sqlite.db_path) is not None:
                write_component_status(
                    db_path.parent, "video_curiosity", ok=True, stage="check",
                    session_id=active_session, track_recovery=True, transport=True,
                )
            return DailyTurnResult(checked=True)
        try:
            with self._sqlite.transaction():
                recorded = self._daily_state.apply(scope, decisions, day, active_session)
        except (sqlite3.Error, OSError, DailyWriteRejected) as exc:
            return failure("write", type(exc).__name__)
        if (db_path := self._sqlite.db_path) is not None:
            write_component_status(
                db_path.parent, "video_curiosity", ok=True, stage="write",
                session_id=active_session, track_recovery=True, transport=True,
            )
        return DailyTurnResult(recorded=recorded, checked=True)
