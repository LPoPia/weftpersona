"""Scoped event reads, ranking, and recall presentation."""

from __future__ import annotations

import logging
import math
import sqlite3
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, List, Mapping, Optional

from ..governance.shared_memory import SHARED_TOPIC_LABEL
from ..infra.clock import relative_date
from ..infra.event_fields import (
    SELF_SUBJECT,
    exclude_group_rows,
    parse_source,
    public_source_view,
    source_view,
)
from ..infra.status_store import write_component_status
from ..infra.textutil import (
    _CHROMA_BONUS_MIN_COSINE,
    _EXPLICIT_INJECT_MIN_SEMANTIC,
    _GAP_RECALL_WINDOW_DAYS,
    _INJECTION_RECALL_WINDOW_DAYS,
    _RECALL_CHROMA_BONUS,
    _RECALL_LEXICAL_WEIGHT,
    _RECALL_RECENCY_DECAY_DAYS,
    _RECALL_RECENCY_WEIGHT,
    _RECALL_SEMANTIC_WEIGHT,
    _bool,
    _cosine,
    _embed_text,
    _tokens,
    _unpack_vector,
    event_keywords,
)
from .database import owner_predicate
from .event_vectors import chroma_backend_errors, is_chroma_backend_failure

if TYPE_CHECKING:
    from ..governance.turn_authority import TurnAuthority
    from ..runtime.provider import Runtime
    from .event_vectors import EventVectorIndex

logger = logging.getLogger(__name__)

SUMMARY_SOURCE_HISTORICAL = "historical_summary_only"
SUMMARY_SOURCE_DISTILLED = "distilled"
SUMMARY_SOURCE_ORIGINAL = "original"
SUMMARY_SOURCE_GIST_FADED = "gist_faded"
GIST_FADED_NOTICE = "（大概印象，具体原话记不清了）"

_VISIBLE_TTL = """(ttl_expire IS NULL OR julianday(?) < CASE
    WHEN ttl_expire=curve_ttl THEN MAX(julianday(ttl_expire),
        julianday(COALESCE(NULLIF(last_active_at,''),NULLIF(updated_at,''),created_at))
        + half_life_days * log2(MAX(0.15,importance)/0.15))
    ELSE julianday(ttl_expire) END)"""

_RECALL_WINDOW = """(tier IN ('important', 'long', 'distilled') OR
    CASE WHEN recall_count>0 THEN COALESCE(NULLIF(last_active_at,''),
        NULLIF(updated_at,''),created_at) ELSE created_at END>=?)"""
_RECALL_ASKED = "(asked=0 OR asked_at='' OR asked_at<?)"


def gist_provenance(item: dict, bits: list[str], *, compact: bool = False) -> str:
    if item.get("tier") == "dormant":
        return "〔" + "，".join(["久远记忆｜被他提醒才想起来的大概印象", *bits]) + "〕"
    if item.get("summary_source") == SUMMARY_SOURCE_GIST_FADED:
        separator = "｜" if compact and bits else "，"
        return (
            "〔我记着的大概印象"
            + separator
            + "，".join([*bits, "具体原话记不清了"])
            + "〕"
        )
    return ""


HISTORICAL_LIMIT_NOTICE = "（历史概括，原话未单独留存）"


def _recall_age(stamp: str, now: datetime) -> float:
    active = datetime.fromisoformat(stamp)
    if active.tzinfo is None:
        active = active.replace(tzinfo=now.tzinfo)
    return max(0.0, (now - active).total_seconds() / 86400)


def _recall_relevance(lexical: float, semantic: float) -> float:
    return _RECALL_LEXICAL_WEIGHT * lexical + _RECALL_SEMANTIC_WEIGHT * max(
        0.0, semantic
    )


class EventRecall:
    def __init__(self, runtime: Runtime, vectors: EventVectorIndex) -> None:
        self._runtime = runtime
        self._sqlite = runtime.sqlite
        self._vectors = vectors

    def recall_rows(
        self,
        now: datetime,
        *,
        read_owners: tuple[str, ...],
        include_shared: bool,
        topic: str,
        created_after: str | None,
        window_start: str | None,
        include_dormant: bool,
        include_expiring: bool,
    ) -> list[sqlite3.Row]:
        """Read owner facts and neutral cross-owner projections from one snapshot."""
        conditions = ["blacklist=0", _VISIBLE_TTL]
        args: list[Any] = [now.isoformat()]
        if window_start is not None:
            conditions.extend((_RECALL_WINDOW, _RECALL_ASKED))
            args.extend((window_start, (now - timedelta(hours=24)).isoformat()))
        if topic:
            conditions.append("topic=?")
            args.append(topic)
        if created_after is not None:
            conditions.append("created_at>=?")
            args.append(created_after)
        filters = " AND ".join(conditions)
        owner_sql, owner_args = owner_predicate(read_owners)
        private_sql = f"{filters} AND {owner_sql}"
        private_args = [*args, *owner_args]
        if not include_dormant:
            private_sql += " AND tier<>'dormant'"
        if not include_expiring or window_start is not None:
            private_sql += " AND expired_at IS NULL"

        # Cross-owner rows use only the reviewed projection and its date, even inside the compound SQL.
        private_fields = (
            "raw summary keywords last_active_at updated_at tier topic ts session_id "
            "experience_subject fact_subject summary_source source_context asked_at"
        ).split()
        fields = ", ".join(
            (*private_fields, "vec", "importance", "half_life_days", "asked")
        )
        sql = f"SELECT id,created_at,{fields},0 AS shared,'' AS shared_view FROM events WHERE {private_sql}"
        if not include_shared:
            return self._sqlite.fetchall(sql, private_args)
        # Borrow the exact owner predicate from the private leg. Private fields in
        # cross-owner matches stay empty even when a source row has those fields.
        empty = ", ".join(f"'' AS {field}" for field in private_fields)
        return self._sqlite.fetchall(
            sql
            + f""" UNION ALL SELECT id,created_at,{empty},NULL,0.0,0.0,0,1 AS shared,shared_view FROM events
                      WHERE {filters} AND tier<>'dormant' AND expired_at IS NULL
                        AND shared_view<>'' AND NOT ({owner_sql}) AND {exclude_group_rows()}""",
            (*private_args, *args, *owner_args),
        )

    def query_event_occurrences(self, event_ids: List[int]) -> dict:
        """Recall-only read of the existing occurrence side records, oldest first.

        The event row keeps the first utterance; later utterances live in
        ``event_occurrences``. Retrieval must see the whole timeline instead of
        only the latest summary. This method never writes or backfills.
        """
        ids = sorted({int(item) for item in event_ids if not isinstance(item, bool)})
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self._sqlite.fetchall(
            "SELECT event_id, raw, observed_at FROM event_occurrences "
            f"WHERE event_id IN ({placeholders}) ORDER BY observed_at, id",
            ids,
        )
        grouped: dict = {}
        for row in rows:
            grouped.setdefault(int(row["event_id"]), []).append(
                {"time": str(row["observed_at"] or ""), "text": str(row["raw"] or "")}
            )
        return grouped

    def tool_search(
        self,
        args: Mapping[str, Any],
        *,
        authority: TurnAuthority,
    ) -> List[dict]:
        if self._runtime.shadow_enabled():
            return []
        if authority.public_search_only:
            return [
                {field: row[field] for field in ("id", "excerpt", "source")}
                for row in self.public_search(args, access=authority)
            ]
        scheduled = authority.scheduled_search and _bool(args.get("scheduled"), False)
        if scheduled and not self._runtime.read_gate.scheduled_allowed(authority):
            return []
        results = self.search(
            args,
            for_injection=scheduled,
            explicit_history=not scheduled,
            access=authority,
        )
        if scheduled and results:
            result = max(results, key=lambda item: item["importance"])
            results = [result]
            event_id = self._event_result_id(result)
            failed = self._runtime.read_gate.settle_delivered_recall(
                event_ids=(event_id,)
                if event_id and result.get("attribution") != "shared_experience"
                else (),
                via="scheduled",
                session_id=authority.scope.session_id,
                scheduled_ask=True,
            )
            if failed:
                raise RuntimeError(
                    f"Scheduled recall settlement failed: {', '.join(sorted(failed))}"
                )
        visible = []
        base_fields = "id created_at topic importance ts attribution".split()
        private_fields = (
            "raw session_id experience_subject fact_subject source_context".split()
        )
        gap = _bool(args.get("gap_continue"), False)
        for row in results:
            if row.get("source_table") == "video":
                visible.append(
                    {field: value for field, value in row.items() if field != "summary"}
                )
                continue
            item = {field: row[field] for field in base_fields}
            if row.get("shared"):
                item.update(
                    shared=True,
                    shared_view=row["shared_view"],
                    raw=SHARED_TOPIC_LABEL + row["shared_view"],
                )
            else:
                item.update((field, row[field]) for field in private_fields)
                gist = row["summary_source"] == SUMMARY_SOURCE_GIST_FADED
                if gist or gap:
                    item["tier"] = row["tier"]
                if gist:
                    item.update(
                        summary_source=SUMMARY_SOURCE_GIST_FADED,
                        evidence_limit=GIST_FADED_NOTICE,
                    )
                elif row["summary_source"] == SUMMARY_SOURCE_HISTORICAL:
                    item["evidence_limit"] = HISTORICAL_LIMIT_NOTICE
                if item.get("tier") == "dormant":
                    when = relative_date(item["created_at"])
                    item["provenance"] = gist_provenance(item, [when] if when else [])
            visible.append(item)
        return visible

    def public_search(
        self, args: Mapping[str, Any], *, access: TurnAuthority
    ) -> List[dict]:
        if (
            access.wake_audience != "public_clean"
            and access.scope.chat.visibility != "public"
        ):
            return []
        assert self._sqlite.is_open
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("query is required")
        top_k = max(1, min(10, int(args.get("top_k", 5))))
        now = datetime.now().astimezone()
        rows = self._sqlite.fetchall(
            "SELECT id,public_excerpt,source_context,created_at FROM events"
            " WHERE blacklist=0 AND tier<>'dormant' AND public_excerpt<>''"
            f" AND expired_at IS NULL AND {_VISIBLE_TTL} AND {exclude_group_rows()}"
            " ORDER BY id DESC",
            (now.isoformat(),),
        )
        query_tokens = set(_tokens(query) + event_keywords(query).split())
        query_vector, embedding_real = _embed_text(
            query, query=True, data_dir=self._runtime.data_dir
        )
        scored = []
        for row in rows:
            excerpt = str(row["public_excerpt"] or "")
            if not excerpt:
                continue
            excerpt_tokens = set(_tokens(excerpt))
            overlap = len(query_tokens & excerpt_tokens) / max(1, len(query_tokens))
            semantic = (
                _cosine(
                    query_vector,
                    _embed_text(excerpt, data_dir=self._runtime.data_dir)[0],
                )
                if embedding_real
                else 0.0
            )
            if embedding_real:
                credible = overlap > 0 or semantic >= _EXPLICIT_INJECT_MIN_SEMANTIC
            else:
                credible = overlap > 0
            if not credible:
                continue
            recency = math.exp(
                -_recall_age(row["created_at"], now) / _RECALL_RECENCY_DECAY_DAYS
            )
            score = (
                _recall_relevance(overlap, semantic) + _RECALL_RECENCY_WEIGHT * recency
            )
            scored.append(
                (
                    (score, overlap, recency, int(row["id"])),
                    row,
                    excerpt,
                    max(0.0, semantic),
                )
            )
        scored.sort(key=lambda entry: entry[0], reverse=True)
        return [
            {
                "id": int(row["id"]),
                "excerpt": excerpt,
                "created_at": str(row["created_at"] or ""),
                "source": public_source_view(parse_source(row["source_context"])),
                "_semantic": semantic,
                "_embedding_real": bool(embedding_real),
            }
            for _, row, excerpt, semantic in scored[:top_k]
        ]

    @staticmethod
    def _event_result_id(item: dict) -> Optional[int]:
        if (
            "raw" not in item
            or item.get("shared")
            or item.get("source_table") == "video"
        ):
            return None
        value = item.get("id")
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    @staticmethod
    def _attribution_for_row(row: sqlite3.Row) -> str:
        experience = str(row["experience_subject"] or "")
        fact = str(row["fact_subject"] or "")
        if experience == SELF_SUBJECT and fact == SELF_SUBJECT:
            return "self"
        if experience == SELF_SUBJECT and fact.startswith("owner:"):
            return "user_statement"
        if experience.startswith("owner:") or fact.startswith("owner:"):
            return "user_fact"
        return "unknown"

    def search(
        self,
        args: Mapping[str, Any],
        internal: bool = False,
        for_injection: bool = False,
        explicit_history: bool = False,
        *,
        access: TurnAuthority | None = None,
    ) -> List[dict]:
        authority = self._runtime.turn_authority() if access is None else access
        if authority.public_search_only:
            return self.public_search(args, access=authority)
        if authority.private_unbound:
            return []
        if self._runtime.shadow_enabled() and not internal:
            return []
        assert self._sqlite.is_open
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("query is required")
        top_k = max(1, min(10, int(args.get("top_k", 5))))
        topic = str(args.get("topic") or "")
        days = args.get("days")
        gap_continue = _bool(args.get("gap_continue"), False)
        group = authority.group is not None
        owners = authority.read_owners
        if authority.local_maintenance:
            owners = ("",)
        now = datetime.now().astimezone()
        created_after = (
            (now - timedelta(days=int(days))).isoformat() if days is not None else None
        )
        window_days = (
            _GAP_RECALL_WINDOW_DAYS
            if gap_continue
            else _INJECTION_RECALL_WINDOW_DAYS
            if for_injection
            else None
        )
        window_start = (
            (now - timedelta(days=window_days)).isoformat()
            if window_days is not None
            else None
        )
        rows = self.recall_rows(
            now,
            read_owners=owners,
            include_shared=not group,
            topic=topic,
            created_after=created_after,
            window_start=window_start,
            include_dormant=(
                explicit_history
                and window_start is None
                and authority.scene in {"private_maintainer", "private_external"}
            ),
            include_expiring=internal,
        )
        query_tokens = set(_tokens(query) + event_keywords(query).split())
        query_vector, embedding_real = _embed_text(
            query, query=True, data_dir=self._runtime.data_dir
        )
        vector_ids = [int(row["id"]) for row in rows if row["vec"]]
        chroma_ids: set[str] = set()
        collection = self._vectors.current_collection()
        if embedding_real and collection is not None and vector_ids:
            try:
                result = collection.query(
                    query_embeddings=[query_vector],
                    n_results=min(20, max(top_k, 1)),
                    where={"event_id": {"$in": vector_ids}},
                )
            except chroma_backend_errors() as exc:
                if not is_chroma_backend_failure(exc):
                    raise
                logger.warning(
                    "sanae_mem: Chroma query failed; using SQLite vectors (%s)",
                    type(exc).__name__,
                )
            else:
                chroma_ids.update((result.get("ids") or [[]])[0])
        query_words = set(_tokens(query))
        data_dir = self._runtime.data_dir
        scored = []
        for row in rows:
            shared = bool(row["shared"])
            if shared:
                row_tokens = set(_tokens(row["shared_view"]))
                vector = (
                    _embed_text(row["shared_view"], data_dir=data_dir)[0]
                    if embedding_real
                    else []
                )
            else:
                row_tokens = set(
                    _tokens(row["raw"])
                    + row["keywords"].split()
                    + _tokens(row["summary"] or "")
                )
                vector = _unpack_vector(row["vec"]) if embedding_real else []
            active_at = row["last_active_at"] or row["updated_at"] or row["created_at"]
            half_life = max(_RECALL_RECENCY_DECAY_DAYS, row["half_life_days"])
            tier, importance = row["tier"], float(row["importance"])
            semantic = _cosine(query_vector, vector)
            if tier == "dormant":
                comparable = bool(vector) and len(vector) == len(query_vector)
                matches = len(query_words & set(_tokens(row["summary"] or "")))
                if matches < (2 if comparable else 3) or (
                    comparable and semantic < _EXPLICIT_INJECT_MIN_SEMANTIC
                ):
                    continue
            bonus = (
                _RECALL_CHROMA_BONUS
                if row["vec"]
                and f"evt-{row['id']}" in chroma_ids
                and semantic >= _CHROMA_BONUS_MIN_COSINE
                else 0.0
            )
            lexical = (
                len(query_tokens & row_tokens) / len(query_tokens)
                if query_tokens
                else 0.0
            )
            relevance = _recall_relevance(lexical, semantic) + bonus
            if not gap_continue and relevance <= 0:
                continue
            idle_days = _recall_age(active_at, now)
            score = relevance + _RECALL_RECENCY_WEIGHT * math.exp(
                -idle_days / half_life
            )
            priority = int(
                idle_days <= 30 and tier in {"important", "long", "distilled"}
            )
            key = (priority, score, importance) if gap_continue else score
            scored.append((key, row, relevance, max(0.0, semantic), shared))

        scored.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)
        results = []
        text_fields = (
            "session_id experience_subject fact_subject asked_at updated_at keywords "
            "tier summary_source"
        ).split()
        for _, row, relevance, semantic, shared in scored[:top_k]:
            item = {
                "id": int(row["id"]),
                "created_at": str(row["created_at"] or "")
                if shared
                else row["created_at"],
                "raw": row["raw"],
                "summary": "" if shared else self._runtime.ingest.display_text(row),
                "importance": float(row["importance"]),
                "attribution": "shared_experience"
                if shared
                else self._attribution_for_row(row),
                "relevance": relevance,
                "semantic": semantic,
                "embedding_real": bool(embedding_real),
                "asked": int(row["asked"] or 0),
                **{field: row[field] for field in ("topic", "ts")},
                **{field: str(row[field] or "") for field in text_fields},
            }
            if shared:
                item.update(shared=True, shared_view=row["shared_view"])
            else:
                item["source_context"] = source_view(
                    parse_source(row["source_context"])
                )
            results.append(item)
        if len(results) < top_k and not group and authority.read_owners:
            try:
                video_items = self._runtime.video_memory.video_memory_items(
                    query, owners=authority.read_owners, limit=top_k - len(results)
                )
            except (OSError, sqlite3.OperationalError) as exc:
                if isinstance(
                    exc, sqlite3.OperationalError
                ) and exc.sqlite_errorcode & 0xFF not in {
                    sqlite3.SQLITE_BUSY,
                    sqlite3.SQLITE_LOCKED,
                }:
                    raise
                logger.warning(
                    "sanae_mem: video recall skipped (%s)", type(exc).__name__
                )
                write_component_status(
                    self._runtime.data_dir,
                    "video_recall",
                    ok=False,
                    stage="read",
                    error=type(exc).__name__,
                )
                video_items = []
            results.extend(video_items)
        return results

    def association_search(
        self,
        args: Mapping[str, Any],
        *,
        for_injection: bool,
        explicit_history: bool,
        access: TurnAuthority | None,
    ) -> list[dict]:
        results = self.search(
            args,
            for_injection=for_injection,
            explicit_history=explicit_history,
            access=access,
        )
        ids = [self._event_result_id(item) for item in results]
        grouped = self.query_event_occurrences(
            [event_id for event_id in ids if event_id is not None]
        )
        for item, event_id in zip(results, ids):
            item["occurrences"] = grouped.get(event_id, [])
        return results
