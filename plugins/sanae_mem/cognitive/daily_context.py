from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..infra.chat_scope import current_chat_scope
from ..infra.clock import shanghai_datetime, sleep_day_iso
from ..infra.event_fields import _split_known_meme_notes
from ..infra.status_store import write_component_status
from ..infra.turn_scope import TurnScope
from ..storage.database import connect_readonly, table_exists
from .daily_evidence import _DESIGN_INTENT_CLAUSE as _DESIGN_INTENT_CLAUSE
from .daily_evidence import (
    KIND_PRIVATE_NOTE,
    PRIVATE_CUE_TTL_DAYS,
    ExtractionError,
    _fact_rank,
    _resolve_daily_expiry,
    _row_source,
    _shares_content,
    extract_daily_decisions,
)
from .daily_evidence import _thread_same_topic as _thread_same_topic
from .daily_evidence import _view_noise as _view_noise
from .daily_evidence import private_topics as private_topics
from .daily_evidence import (
    strip_self_rule_and_design_intent as strip_self_rule_and_design_intent,
)
from .daily_inputs import (
    _IMAGE_ONLY_TEXT,
    _RECORD_SUPPRESSION,
    _ROUTINE,
    KIND_CONSTRAINT,
    KIND_FACT,
    KIND_THREAD,
    MAX_BASIS_CHARS,
    MAX_BLOCK_TEXT_CHARS,
    MAX_OPEN_THREADS,
    SELF_UTTERANCE_MARKER,
    SHORT_LIVED_DAILY_TTL_SECONDS,
    SOURCE_INFERENCE,
    SOURCE_STATEMENT,
    _Decision,
    _is_system_injection,
    _looks_secret,
    _model_safe_text,
    _now_iso,
    _scrub_face_tags,
    _semantic_eligible,
    is_short_lived_daily_activity,
)
from .state.contracts import (
    ChatDeliveryCompletion,
    CuriosityThreadItem,
    PrivateCue,
    TurnStateSnapshot,
)

if TYPE_CHECKING:
    from ..domains.commitments import Commitments
    from ..governance.turn_authority import TurnAuthority
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)

KIND_PRIVATE_SHARE = "PRIVATE_SHARE"
KIND_SELF_ACTIVITY = "SELF_ACTIVITY"
_INTERVENING_TURNS = 3


class DailyContext:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime
        self._sqlite = runtime.sqlite

    def _scope(self) -> tuple[str, str]:
        return self._runtime.daily_owner_key, self._runtime.daily_profile_key

    def record_delivery(
        self,
        snapshot: TurnStateSnapshot,
        completion: ChatDeliveryCompletion,
        user_input: tuple[str, str],
        authorized: Callable[[], bool],
    ) -> str:
        scope = snapshot.scope
        if scope.scene != "private_maintainer" or not scope.is_maintainer:
            return ""
        receipt = completion.receipt
        configured_scope = self._scope()
        actors = {scope.chat.actor, scope.chat.actor_alt} - {""}
        if (
            scope.is_delegated_child
            or not all(configured_scope)
            or (scope.write_owner_key, scope.profile_key) != configured_scope
            or (receipt.session_id, receipt.turn_id)
            != (scope.session_id, scope.turn_id)
            or completion.profile_home != scope.profile_home
            or receipt.platform != scope.chat.platform
            or receipt.sender_id not in actors
        ):
            return self._report_delivery(error="identity_rejected")
        chat = current_chat_scope()
        if (
            not chat.owner
            or (chat.actor_alt or chat.actor) not in actors
            or chat.platform != scope.chat.platform
        ):
            logger.warning("sanae_mem: daily source rejected")
            return self._report_delivery(error="identity_rejected")
        body, _ = _split_known_meme_notes(receipt.user_message)
        if "[OUT-OF-BAND]【B站收件箱内部唤醒】" in body:
            return ""
        text, media = user_input
        message = _model_safe_text(text)
        authored = completion.authored_user_message or "" if receipt.turn_id else ""
        if _looks_secret(authored) or _is_system_injection(authored):
            authored = ""
        today = sleep_day_iso(receipt.delivered_at)
        snapshot_rows = None
        decisions: list[_Decision] = []
        error = ""
        if _semantic_eligible(message):
            try:
                rows = self._sqlite.read(
                    lambda conn: (
                        None
                        if _past_delivery_day(conn, configured_scope[0], today)
                        else conn.execute(
                            _EXTRACTION_ROWS, (*configured_scope, today, today)
                        ).fetchall()
                    )
                )
            except sqlite3.Error as exc:
                logger.warning(
                    "sanae_mem: daily state read failed (%s)", type(exc).__name__
                )
                error = "db_read_failed"
            else:
                if rows is None:
                    return ""
                try:
                    model = self._runtime.runtime_llm()
                    if model is None:
                        raise ExtractionError("model_failed")
                    note = completion.plugin_user_context
                    memes = () if note else snapshot.inbound_memes
                    if not note and snapshot.self_utterances:
                        note = "\n".join(
                            (SELF_UTTERANCE_MARKER, *snapshot.self_utterances)
                        )
                    decisions, rejected = extract_daily_decisions(
                        model,
                        message,
                        rows,
                        today,
                        persona=self._runtime.settings.persona.name.strip(),
                        authored=authored,
                        context=(receipt, note, memes, media),
                    )
                    snapshot_rows = rows
                    if rejected:
                        error = "validation_rejected"
                except ExtractionError as exc:
                    logger.warning("sanae_mem: daily semantics skipped (%s)", exc)
                    error = str(exc)
        if media:
            decisions.insert(
                0,
                _Decision(
                    KIND_FACT, "media:image:" + today, "set", _IMAGE_ONLY_TEXT, ""
                ),
            )
        try:
            recorded = self._apply(
                configured_scope,
                decisions,
                today,
                receipt.session_id,
                authorized=authorized,
                snapshot=snapshot_rows,
                turn_id=receipt.turn_id,
            )
        except (sqlite3.Error, DailyWriteRejected) as exc:
            logger.warning(
                "sanae_mem: daily_context write failed (%s)", type(exc).__name__
            )
            return self._report_delivery(error="db_write_failed")
        if recorded is None:
            return self._report_delivery(error="identity_rejected")
        return (
            self._report_delivery(error=error, recorded=recorded)
            if (error or snapshot_rows is not None)
            else ""
        )

    def _report_delivery(self, *, error: str, recorded: bool = False) -> str:
        stage = (
            "daily_failed" if error else "daily_recorded" if recorded else "daily_noop"
        )
        self._runtime.status_store.write_maintenance(
            "daily_context", ok=not error, stage=stage, error=error, track_recovery=True
        )
        return error

    def render_maintainer_daily_facts(
        self, *, now: float | datetime | None = None
    ) -> str:
        scope = self._scope()
        if not all(scope) or not self._sqlite.is_open:
            return ""
        try:
            return self.render(scope, sleep_day_iso(now), now=now)
        except (sqlite3.Error, RuntimeError) as exc:
            logger.warning(
                "sanae_mem: daily_context render failed (%s)", type(exc).__name__
            )
            return ""

    def record_video_curiosity(
        self,
        title: str,
        content: str,
        *,
        session_id: str = "",
        today: str | None = None,
    ) -> None:
        model = self._runtime.runtime_llm()
        scope = self._scope()
        if model is None or not self._sqlite.is_open or not all(scope):
            return
        material = _model_safe_text(f"《{title}》：{content}")
        if not material or _RECORD_SUPPRESSION.search(material):
            return
        active_session = session_id or self._runtime.session_id
        day = today or sleep_day_iso()

        def finish(stage: str, *, error: str = "") -> None:
            if error:
                logger.warning(
                    "sanae_mem: video curiosity %s failed (%s)", stage, error
                )
            if (db_path := self._sqlite.db_path) is not None:
                write_component_status(
                    db_path.parent,
                    "video_curiosity",
                    ok=not error,
                    stage=stage,
                    error=error,
                    session_id=active_session,
                    track_recovery=True,
                    transport=True,
                )

        try:
            rows = self._sqlite.fetchall(
                _ACTIVE_ROWS + "AND kind=? ORDER BY entry_id", (*scope, KIND_THREAD)
            )
        except (sqlite3.Error, OSError) as exc:
            return finish("read", error=type(exc).__name__)
        if len(rows) >= MAX_OPEN_THREADS:
            return
        try:
            decisions, _ = extract_daily_decisions(
                model,
                material,
                rows,
                day,
                persona=self._runtime.settings.persona.name.strip(),
            )
        except ExtractionError as exc:
            return finish("extract", error=str(exc))
        if not decisions:
            return (
                finish("check")
                if scope == self._scope()
                else finish("write", error="identity_rejected")
            )
        decision = decisions[0]
        book_title = title.strip("《》 ")
        if book_title:
            book_title = f"《{book_title}》"
            if book_title not in decision.quote and book_title not in decision.text:
                decision = decision._replace(
                    quote=f"{book_title} {decision.quote}".strip()
                )
        try:
            recorded = self._apply(
                scope,
                (decision,),
                day,
                active_session,
                authorized=lambda: scope == self._scope(),
                snapshot=rows,
            )
        except (sqlite3.Error, OSError, DailyWriteRejected) as exc:
            return finish("write", error=type(exc).__name__)
        finish("write", error="identity_rejected" if recorded is None else "")

    def _apply(
        self,
        scope: tuple[str, str],
        decisions: Sequence[_Decision],
        today: str,
        session_id: str,
        *,
        authorized: Callable[[], bool],
        snapshot: Sequence[sqlite3.Row] | None = None,
        turn_id: str = "",
    ) -> bool | None:
        now = _now_iso()
        with self._sqlite.transaction() as conn:
            if not authorized():
                return None
            if turn_id and _past_delivery_day(conn, scope[0], today):
                return False
            rows = (
                {
                    (row["kind"], row["slot"]): row
                    for row in conn.execute(_EXTRACTION_ROWS, (*scope, today, today))
                }
                if decisions
                else {}
            )
            stale: set[tuple[str, str]] = set()
            if snapshot is not None:
                before = {
                    (row["kind"], row["slot"]): (row["entry_id"], row["version"])
                    for row in snapshot
                }
                current = {
                    key: (row["entry_id"], row["version"]) for key, row in rows.items()
                }
                stale = {
                    key
                    for key in rows.keys() | before.keys()
                    if before.get(key) != current.get(key)
                }
            conn.execute(
                "UPDATE daily_context SET status='expired', version=version+1, updated_at=? "
                "WHERE owner_key=? AND profile_key=? AND status='active' "
                "AND ((kind='DAILY_FACT' AND opened_on<?) OR (expires_on<>'' AND expires_on<?))",
                (now, *scope, today, today),
            )
            rows = {key: row for key, row in rows.items() if not _expired(row, today)}
            note_slots = set()
            if any(decision.kind == KIND_PRIVATE_NOTE for decision in decisions):
                if not turn_id:
                    raise DailyWriteRejected("private note missing source turn")
                note_slots.update(
                    row["slot"]
                    for row in conn.execute(
                        "SELECT slot FROM daily_context WHERE owner_key=? AND profile_key=? "
                        "AND kind=? AND source_turn=?",
                        (*scope, KIND_PRIVATE_NOTE, turn_id),
                    )
                )
            changed = False
            for decision in decisions:
                kind, slot, action = decision.kind, decision.slot, decision.action
                key = (kind, slot)
                if key in stale:
                    continue
                row = rows.get(key)
                source_turn = session_id
                if kind == KIND_PRIVATE_NOTE:
                    source_turn = turn_id
                    if (
                        action == "set"
                        and (row is not None or note_slots)
                        or action != "set"
                        and slot in note_slots
                        or action == "update"
                        and row is None
                    ):
                        continue
                if action == "clear":
                    if row is not None:
                        if not _close_entry(
                            conn,
                            scope,
                            row["entry_id"],
                            row["version"],
                            now,
                            kind=kind,
                        ):
                            raise DailyWriteRejected("daily_context close conflict")
                        del rows[key]
                        changed = True
                    continue

                text = _scrub_face_tags(decision.text).strip()
                quote = (
                    decision.quote
                    if kind == KIND_PRIVATE_NOTE
                    else _scrub_face_tags(decision.quote)
                )
                if (
                    kind == KIND_THREAD
                    and (not text or _ROUTINE.search(text))
                    or _looks_secret(text)
                    or _looks_secret(quote)
                ):
                    continue
                if kind == KIND_THREAD and row is None:
                    for candidate_key, candidate in rows.items():
                        if candidate_key[0] != KIND_THREAD:
                            continue
                        candidate_text = candidate["text"]
                        candidate_quote = candidate["source_quote"]
                        if (
                            _shares_content(text, candidate_text)
                            or _shares_content(quote, candidate_quote)
                            or _thread_same_topic(
                                f"{text} {quote}", f"{candidate_text} {candidate_quote}"
                            )
                        ):
                            key, row = candidate_key, candidate
                            break
                    if key in stale:
                        continue
                expires = _resolve_daily_expiry(decision, row, today)
                if row is None:
                    if not text or (
                        kind == KIND_THREAD
                        and sum(k == KIND_THREAD for k, _ in rows) >= MAX_OPEN_THREADS
                    ):
                        continue
                    rows[key] = _insert_entry(
                        conn,
                        scope,
                        decision._replace(
                            slot=key[1], text=text, quote=quote, expires_on=expires
                        ),
                        today=today,
                        now=now,
                        source_turn=source_turn,
                        author="maintainer",
                    )
                else:
                    if not text:
                        raise DailyWriteRejected("daily_context update not storable")
                    if (
                        row["text"] == text
                        and (row["expires_on"] or None) == expires
                        and (
                            kind != KIND_PRIVATE_NOTE
                            or tuple(json.loads(row["topics"])) == decision.topics
                        )
                        and _row_source(row) == decision.source_kind
                    ):
                        continue
                    version = (row["entry_id"], *scope, row["version"])
                    conn.execute(
                        f"INSERT INTO daily_context ({_ENTRY_FIELDS}, status, version, created_at, updated_at) "
                        f"SELECT {_ENTRY_FIELDS}, 'superseded', version, created_at, updated_at "
                        f"FROM daily_context WHERE {_ENTRY_VERSION}",
                        version,
                    )
                    updated = conn.execute(
                        f"UPDATE daily_context SET text=?, opened_on=?, expires_on=?, source_quote=?, "
                        f"source_turn=?, source_kind=?, topics=?, version=version+1, updated_at=? "
                        f"WHERE {_ENTRY_VERSION} RETURNING *",
                        (
                            text,
                            row["opened_on"] if kind == KIND_THREAD else today,
                            expires,
                            quote,
                            source_turn,
                            decision.source_kind,
                            json.dumps(decision.topics, ensure_ascii=False),
                            now,
                            *version,
                        ),
                    ).fetchone()
                    if updated is None:
                        raise DailyWriteRejected("daily_context update conflict")
                    rows[key] = updated
                if kind == KIND_PRIVATE_NOTE:
                    note_slots.add(slot)
                changed = True
            return changed

    def open_daily_entry(
        self,
        *,
        owner_key: str,
        profile_key: str,
        kind: str,
        slot: str,
        text: str,
        opened_on: str,
        now: str,
        expires_on: str | None = None,
        source_quote: str = "",
        source_turn: str = "",
        source_kind: str = "statement",
        author_kind: str = "unknown",
        topics: tuple[str, ...] = (),
        source_ref: str = "",
    ) -> int | None:
        if not owner_key or not profile_key:
            return None
        return self._sqlite.write(
            lambda conn: _insert_entry(
                conn,
                (owner_key, profile_key),
                _Decision(
                    kind,
                    slot,
                    "set",
                    text,
                    source_quote,
                    expires_on,
                    source_kind,
                    topics,
                ),
                today=opened_on,
                now=now,
                source_turn=source_turn,
                author=author_kind,
                source_ref=source_ref,
            )["entry_id"]
        )

    def record_self_activity(
        self,
        *,
        owner_key: str,
        profile_key: str,
        slot: str,
        text: str,
        day: str,
        now: str,
        source_turn: str = "",
    ) -> int | None:
        cleaned = text.strip()
        if not (owner_key and profile_key and slot and cleaned and day):
            return None
        with self._sqlite.transaction() as conn:
            seen = conn.execute(
                "SELECT 1 FROM daily_context WHERE owner_key=? AND profile_key=? "
                "AND kind=? AND slot=? LIMIT 1",
                (owner_key, profile_key, KIND_SELF_ACTIVITY, slot),
            ).fetchone()
            if seen is not None:
                return None
            return int(
                _insert_entry(
                    conn,
                    (owner_key, profile_key),
                    _Decision(
                        KIND_SELF_ACTIVITY,
                        slot,
                        "set",
                        cleaned,
                        "",
                        day,
                        SOURCE_STATEMENT,
                        (),
                    ),
                    today=day,
                    now=now,
                    source_turn=source_turn,
                    author="self",
                )["entry_id"]
            )

    def recent_self_activities(
        self,
        owner_key: str,
        profile_key: str,
        today: str,
        *,
        limit: int = 4,
    ) -> tuple[str, ...]:
        if (
            not (owner_key and profile_key and today)
            or limit <= 0
            or not self._sqlite.is_open
        ):
            return ()
        return self._sqlite.read(
            lambda conn: _fetch_recent_self_activities(
                conn, owner_key, profile_key, today, limit=limit
            )
        )

    def curiosity_threads(
        self,
        scope: TurnScope,
        day: str,
        *,
        observed: Sequence[tuple[int, int]] | None = None,
    ) -> tuple[CuriosityThreadItem, ...]:
        rows = self._sqlite.fetchall(
            _ACTIVE_ROWS
            + "AND kind=? AND COALESCE(NULLIF(expires_on,''),?)>=? ORDER BY entry_id",
            (scope.write_owner_key, scope.profile_key, KIND_THREAD, day, day),
        )
        items = {
            (row["entry_id"], row["version"]): CuriosityThreadItem(
                thread_id=f"daily:{row['entry_id']}",
                version=row["version"],
                text=row["text"].strip(),
                opened_on=row["opened_on"] or "",
                expires_on=row["expires_on"] or "",
                status="active",
            )
            for row in rows
            if row["text"].strip()
        }
        if observed is None:
            return tuple(items.values())
        return tuple(items[identity] for identity in observed if identity in items)

    def settle_free_think(
        self,
        turn: TurnScope,
        *,
        day: date,
        share: PrivateShareSeed | None,
        threads: Sequence[tuple[int, int]],
    ) -> bool:
        scope = turn.write_owner_key, turn.profile_key
        now = _now_iso()
        written = False
        with self._sqlite.transaction() as conn:
            if share is not None:
                if (
                    not all(scope)
                    or scope[0] != self._runtime.daily_owner_key
                    or not turn.turn_id.strip()
                    or not share.text.strip()
                    or not share.source_quote.strip()
                    or not share.source_ref.strip()
                    or not share.topics
                    or any(
                        _looks_secret(text)
                        for text in (share.text, share.source_quote, share.source_ref)
                    )
                    or _is_system_injection(share.text)
                ):
                    raise DailyWriteRejected(
                        "private share missing trusted scope or evidence"
                    )
                seen = conn.execute(
                    "SELECT 1 FROM daily_context WHERE owner_key=? AND profile_key=? "
                    "AND kind=? AND source_turn=?",
                    (*scope, KIND_PRIVATE_SHARE, turn.turn_id),
                ).fetchone()
                if seen is None:
                    _insert_entry(
                        conn,
                        scope,
                        _Decision(
                            KIND_PRIVATE_SHARE,
                            f"share:{share.material_kind}:{turn.turn_id}",
                            "set",
                            share.text,
                            share.source_quote,
                            (
                                day + timedelta(days=PRIVATE_CUE_TTL_DAYS - 1)
                            ).isoformat(),
                            SOURCE_INFERENCE
                            if share.material_kind == "thought"
                            else SOURCE_STATEMENT,
                            share.topics,
                        ),
                        today=day.isoformat(),
                        now=now,
                        source_turn=turn.turn_id,
                        author="self",
                        source_ref=share.source_ref,
                    )
                    written = True
                    if (
                        share.experience_id is not None
                        and 0 < len(share.impression) <= 300
                        and not _looks_secret(share.impression)
                        and not _is_system_injection(share.impression)
                    ):
                        conn.execute(
                            """UPDATE source_experiences SET impression=?
                               WHERE owner_key=? AND id=? AND impression=''""",
                            (share.impression, scope[0], share.experience_id),
                        )
            for entry_id, version in threads:
                if not _close_entry(
                    conn, scope, entry_id, version, now, kind=KIND_THREAD
                ):
                    raise DailyWriteRejected("free-think thread version changed")
        return written

    def prepare_private_cues(
        self,
        commitments: Commitments,
        snapshot: TurnStateSnapshot,
        authored_text: str | None,
        *,
        now: float,
        decision_enabled: bool,
    ) -> PrivateCueOptions:
        scope = snapshot.scope
        if (
            not _verified_scope(scope)
            or not authored_text
            or not authored_text.strip()
            or snapshot.spark is not None
            or snapshot.mood is None
        ):
            return PrivateCueOptions()
        axes = snapshot.mood.axes
        relaxed = (
            axes.private is not None
            and axes.private.defense < 20
            and not axes.private.conflict
            and axes.head.mood >= -15
            and axes.head.focus_out >= 35
            and axes.head.tension in {"relaxed", "play"}
        )
        if not (axes.private_recall_open if decision_enabled else relaxed):
            return PrivateCueOptions()
        candidates: list[PrivateCue] = []
        if scope.scene == "private_maintainer" and scope.is_maintainer:
            rows = self._sqlite.fetchall(
                _ACTIVE_ROWS + "AND kind=? AND expires_on>=? ORDER BY entry_id DESC",
                (
                    scope.write_owner_key,
                    scope.profile_key,
                    KIND_PRIVATE_NOTE,
                    sleep_day_iso(now),
                ),
            )
            for row in rows:
                candidates.append(
                    PrivateCue(
                        kind="note",
                        entry_id=int(row["entry_id"]),
                        version=int(row["version"]),
                        owner_key=scope.write_owner_key,
                        text=str(row["text"]),
                        topics=private_topics(json.loads(row["topics"])),
                    )
                )
        candidates.extend(
            commitments.private_probe_candidates(
                current_owner=scope.write_owner_key,
                now=shanghai_datetime(now),
            )
        )
        if not candidates:
            return PrivateCueOptions()
        worded = authored_text.casefold()
        literal_cue = next(
            (
                cue
                for cue in candidates
                if (
                    (
                        cue.kind == "note"
                        and any(topic.casefold() in worded for topic in cue.topics)
                    )
                    or (
                        cue.kind == "commitment"
                        and _thread_same_topic(cue.text, authored_text)
                    )
                )
            ),
            None,
        )
        if literal_cue is not None:
            return PrivateCueOptions(literal=literal_cue)
        if not relaxed or axes.head.tension != "play" or axes.head.focus_out < 65:
            return PrivateCueOptions()
        try:
            spacing = self._sqlite.fetchone(
                "SELECT intervening_turns FROM private_cue_spacing WHERE profile_key=? AND owner_key=?",
                (scope.profile_key, scope.write_owner_key),
            )
        except sqlite3.OperationalError as exc:
            # A read-only worker can open v8 before the writable worker has migrated it.
            if (
                exc.sqlite_errorcode == sqlite3.SQLITE_ERROR
                and "no such table: private_cue_spacing" in str(exc)
            ):
                return PrivateCueOptions()
            raise
        if (
            spacing is None
            or len(json.loads(spacing["intervening_turns"])) >= _INTERVENING_TURNS
        ):
            return PrivateCueOptions(fallback=candidates[0])
        return PrivateCueOptions()

    def settle_private_cue(
        self,
        commitments: Commitments,
        snapshot: TurnStateSnapshot,
        completion: ChatDeliveryCompletion,
    ) -> None:
        receipt = completion.receipt
        scope = snapshot.scope
        if (
            not _verified_scope(scope)
            or not receipt.turn_id
            or receipt.turn_id != scope.turn_id
            or not isfinite(receipt.delivered_at)
            or receipt.delivered_at <= 0
            or not receipt.delivered_text.strip()
        ):
            return
        cue = snapshot.private_cue
        owner, profile = scope.write_owner_key, scope.profile_key
        with self._sqlite.transaction() as conn:
            spacing = conn.execute(
                "SELECT turn_id, delivered_at, intervening_turns FROM private_cue_spacing "
                "WHERE profile_key=? AND owner_key=?",
                (profile, owner),
            ).fetchone()
            turn_id = receipt.turn_id
            at = receipt.delivered_at
            if spacing is not None and (
                at < spacing["delivered_at"] or turn_id == spacing["turn_id"]
            ):
                return
            intervening = (
                json.loads(spacing["intervening_turns"]) if spacing is not None else []
            )
            if turn_id in intervening:
                return
            consumed = False
            if (
                cue is not None
                and not snapshot.snapshot_unavailable
                and 0 < snapshot.captured_at <= at
            ):
                if cue.kind == "commitment":
                    consumed = commitments.consume_private_probe(
                        cue,
                        current_owner=owner,
                        turn_id=turn_id,
                        delivered_at=shanghai_datetime(receipt.delivered_at),
                    )
                elif scope.is_maintainer and cue.owner_key == owner:
                    consumed = _close_entry(
                        conn,
                        (owner, profile),
                        cue.entry_id,
                        cue.version,
                        _now_iso(),
                        kind=KIND_PRIVATE_NOTE,
                    )
            if consumed:
                conn.execute(
                    "INSERT INTO private_cue_spacing(profile_key, owner_key, turn_id, delivered_at) VALUES(?,?,?,?) "
                    "ON CONFLICT(profile_key, owner_key) DO UPDATE SET turn_id=excluded.turn_id, "
                    "delivered_at=excluded.delivered_at, intervening_turns='[]'",
                    (profile, owner, turn_id, at),
                )
            elif spacing is not None and len(intervening) < _INTERVENING_TURNS:
                conn.execute(
                    "UPDATE private_cue_spacing SET intervening_turns=? WHERE profile_key=? AND owner_key=?",
                    (json.dumps([*intervening, turn_id]), profile, owner),
                )

    def close_thread(
        self,
        *,
        owner_key: str,
        profile_key: str,
        entry_id: int,
        version: int,
        opened_on: str,
        now: str,
    ) -> Literal["closed", "already_closed", "conflict"]:
        scope = (owner_key, profile_key)
        with self._sqlite.transaction() as conn:
            if _close_entry(conn, scope, entry_id, version, now, kind=KIND_THREAD):
                return "closed"
            if (
                conn.execute(
                    "SELECT 1 FROM daily_context WHERE owner_key=? AND profile_key=? "
                    "AND kind=? AND entry_id=? AND version=? AND opened_on=? AND status='closed'",
                    (*scope, KIND_THREAD, entry_id, version + 1, opened_on),
                ).fetchone()
                is not None
            ):
                return "already_closed"
            return "conflict"

    def render(
        self,
        scope: tuple[str, str],
        today: str,
        *,
        now: float | datetime | None = None,
    ) -> str:
        owner, profile = scope
        rows = self._sqlite.fetchall(
            "SELECT * FROM daily_context WHERE owner_key=? AND profile_key=? "
            "AND status='active' AND opened_on=? AND kind IN (?,?) ORDER BY entry_id",
            (owner, profile, today, KIND_CONSTRAINT, KIND_FACT),
        )

        now_dt = shanghai_datetime(now)

        def stale_short_lived(row: Any, text: str) -> bool:
            if not is_short_lived_daily_activity(text):
                return False
            stamp = str(row["updated_at"] or row["created_at"] or "").strip()
            if not stamp:
                return False
            try:
                updated_dt = shanghai_datetime(
                    datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                )
            except ValueError:
                return False
            return (now_dt - updated_dt).total_seconds() > SHORT_LIVED_DAILY_TTL_SECONDS

        def rank(row: sqlite3.Row) -> tuple[int, int, int]:
            if row["kind"] == KIND_CONSTRAINT:
                return (0, 0, row["entry_id"])
            if _row_source(row) == SOURCE_INFERENCE:
                return (2, 0, row["entry_id"])
            return (1, *_fact_rank(row))

        lines: list[str] = []
        for row in sorted(rows, key=rank):
            text = str(row["text"] or "").strip()
            if not text or stale_short_lived(row, text):
                continue
            if row["kind"] == KIND_FACT and _row_source(row) == SOURCE_INFERENCE:
                basis = str(row["source_quote"] or "").strip()[:MAX_BASIS_CHARS]
                qualifier = f"未确认；依据「{basis}」" if basis else "未确认"
                lines.append(f"· {text}（{qualifier}）")
            elif not _view_noise(text):
                prefix = "眼下：" if row["kind"] == KIND_CONSTRAINT else ""
                lines.append(f"· {prefix}{text}")
        visible: list[str] = []
        remaining = MAX_BLOCK_TEXT_CHARS
        for line in lines:
            size = len(line) + bool(visible)
            if size <= remaining:
                visible.append(line)
                remaining -= size
        return "\n".join(visible)

    def private_share_rows(self, access: TurnAuthority) -> list[sqlite3.Row]:
        """Only confirmed, in-scope findings and thoughts compete with events."""
        owner, profile = self._scope()
        if (
            not owner
            or not profile
            or access.scene != "private_maintainer"
            or access.write_owner != owner
            or owner not in access.read_owners
            or access.scope.profile_key != profile
        ):
            return []
        return self._sqlite.fetchall(
            """SELECT entry_id AS id, version, text AS raw, created_at, updated_at,
                      source_kind, source_ref, 0 AS shared, '' AS summary,
                      '' AS keywords, '' AS last_active_at, 'short' AS tier,
                      0.5 AS importance
                 FROM daily_context
                WHERE owner_key=? AND profile_key=? AND kind=? AND author_kind='self'
                  AND status='active' AND expires_on>=? AND source_kind IN (?,?)
                  AND text<>'' AND source_turn<>'' AND source_quote<>'' AND source_ref<>''""",
            (
                owner,
                profile,
                KIND_PRIVATE_SHARE,
                sleep_day_iso(),
                SOURCE_STATEMENT,
                SOURCE_INFERENCE,
            ),
        )

    def recall_entries(
        self,
        *,
        owner_key: str,
        profile_key: str,
        since: str,
    ) -> list[sqlite3.Row]:
        """Read-only daily rows for association; scoped owner+profile required.

        Includes active/closed/expired rows (not the superseded old versions) so a
        closed exam or an old work state can still be understood as history. It
        never writes and never treats a daily row as a real-world ongoing state.
        `OPEN_THREAD` is her own first-person curiosity, not a fact about him, so it
        never enters association recall (read it in the curiosity queue).
        """
        assert self._sqlite.is_open
        if not (owner_key and profile_key and since):
            return []
        since_date = str(since)[:10]
        return self._sqlite.fetchall(
            "SELECT * FROM daily_context WHERE owner_key=? AND profile_key=? "
            "AND status<>'superseded' AND kind IN ('DAILY_FACT','ACTIVE_CONSTRAINT') "
            "AND (created_at>=? OR opened_on>=?) "
            "ORDER BY COALESCE(updated_at, created_at, opened_on) DESC, entry_id DESC",
            (owner_key, profile_key, str(since), since_date),
        )


@dataclass(frozen=True)
class PrivateShareSeed:
    text: str
    source_quote: str
    source_ref: str
    topics: tuple[str, ...]
    material_kind: Literal["finding", "thought"]
    experience_id: int | None = None
    impression: str = ""


class DailyWriteRejected(RuntimeError):
    pass


_ACTIVE_ROWS = """
    SELECT * FROM daily_context
    WHERE owner_key=? AND profile_key=? AND status='active'
"""

_EXTRACTION_ROWS = (
    _ACTIVE_ROWS
    + """
    AND (kind IN ('ACTIVE_CONSTRAINT', 'OPEN_THREAD')
        OR (kind='DAILY_FACT' AND opened_on=?)
        OR (kind='PRIVATE_NOTE' AND expires_on>=?))
    ORDER BY CASE kind WHEN 'ACTIVE_CONSTRAINT' THEN 0 WHEN 'OPEN_THREAD' THEN 1
        WHEN 'DAILY_FACT' THEN 2 ELSE 3 END,
        CASE WHEN kind='PRIVATE_NOTE' THEN -entry_id ELSE entry_id END
"""
)


_ENTRY_FIELDS = (
    "owner_key, profile_key, kind, slot, text, opened_on, expires_on, "
    "source_quote, source_turn, source_kind, author_kind, topics, source_ref"
)

_ENTRY_VERSION = """
    entry_id=? AND owner_key=? AND profile_key=? AND version=? AND status='active'
"""


def _past_delivery_day(conn: sqlite3.Connection, owner: str, day: str) -> bool:
    latest = conn.execute(
        "SELECT MAX(delivered_at) FROM session_reply_watermarks WHERE owner_key=?",
        (owner,),
    ).fetchone()[0]
    return latest is not None and sleep_day_iso(latest) > day


def _expired(row: sqlite3.Row, today: str) -> bool:
    return bool(row["expires_on"] and row["expires_on"] < today)


def _insert_entry(
    conn: sqlite3.Connection,
    scope: tuple[str, str],
    decision: _Decision,
    *,
    today: str,
    now: str,
    source_turn: str,
    author: str,
    source_ref: str = "",
) -> sqlite3.Row:
    return conn.execute(
        f"INSERT INTO daily_context ({_ENTRY_FIELDS}, status, version, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'active',1,?,?) RETURNING *",
        (
            *scope,
            decision.kind,
            decision.slot,
            decision.text,
            today,
            decision.expires_on,
            decision.quote,
            source_turn,
            decision.source_kind,
            author,
            json.dumps(decision.topics, ensure_ascii=False),
            source_ref,
            now,
            now,
        ),
    ).fetchone()


def _close_entry(
    conn: sqlite3.Connection,
    scope: tuple[str, str],
    entry_id: int,
    version: int,
    now: str,
    *,
    kind: str,
) -> bool:
    return (
        conn.execute(
            f"UPDATE daily_context SET status='closed', version=version+1, updated_at=? "
            f"WHERE {_ENTRY_VERSION} AND kind=?",
            (now, entry_id, *scope, version, kind),
        ).rowcount
        == 1
    )


def _verified_scope(scope: TurnScope) -> bool:
    return (
        scope.scene in {"private_maintainer", "private_external"}
        and not scope.is_delegated_child
        and bool(scope.profile_key and scope.write_owner_key)
        and bool(
            scope.chat.platform
            and scope.chat.chat_id
            and (scope.chat.actor or scope.chat.actor_alt)
        )
        and scope.chat.is_bot is not True
    )


@dataclass(frozen=True)
class PrivateCueOptions:
    literal: PrivateCue | None = None
    fallback: PrivateCue | None = None


def _fetch_recent_self_activities(
    conn: sqlite3.Connection,
    owner_key: str,
    profile_key: str,
    today: str,
    *,
    limit: int = 4,
) -> tuple[str, ...]:
    rows = conn.execute(
        "SELECT text FROM daily_context WHERE owner_key=? AND profile_key=? "
        "AND status='active' AND opened_on=? AND kind=? "
        "ORDER BY entry_id DESC LIMIT ?",
        (owner_key, profile_key, today, KIND_SELF_ACTIVITY, limit),
    ).fetchall()
    return tuple(
        text for row in reversed(rows) if (text := str(row["text"] or "").strip())
    )


def read_recent_self_activities(
    db_path: Path,
    owner_key: str,
    profile_key: str,
    today: str,
    *,
    limit: int = 4,
) -> tuple[str, ...]:
    if not (owner_key and profile_key and today) or limit <= 0 or not db_path.is_file():
        return ()
    with closing(connect_readonly(db_path)) as conn:
        if not table_exists(conn, "daily_context"):
            return ()
        return _fetch_recent_self_activities(
            conn, owner_key, profile_key, today, limit=limit
        )
