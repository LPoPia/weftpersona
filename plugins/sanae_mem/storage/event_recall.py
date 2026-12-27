"""Scoped event reads, ranking, and recall presentation."""

from __future__ import annotations

import importlib
import logging
import math
import re
import sqlite3
import struct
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
    _EXPLICIT_INJECT_MIN_SEMANTIC,
    _GAP_RECALL_WINDOW_DAYS,
    _INJECTION_RECALL_WINDOW_DAYS,
    _RECALL_LEXICAL_WEIGHT,
    _RECALL_RECENCY_DECAY_DAYS,
    _RECALL_RECENCY_WEIGHT,
    _RECALL_SEMANTIC_WEIGHT,
    _bool,
    _contiguous_tokens,
    _cosine,
    _embed_text,
    _tokens,
    _unpack_vector,
    active_embed_model_subdir,
    embed_batch,
    event_keywords,
)
from .database import owner_predicate

if TYPE_CHECKING:
    from ..governance.turn_authority import TurnAuthority
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)

SUMMARY_SOURCE_HISTORICAL = "historical_summary_only"
SUMMARY_SOURCE_DISTILLED = "distilled"
SUMMARY_SOURCE_ORIGINAL = "original"
SUMMARY_SOURCE_GIST_FADED = "gist_faded"
GIST_FADED_NOTICE = "（大概印象，具体原话记不清了）"

VISIBLE_TTL = """(ttl_expire IS NULL OR julianday(?) < CASE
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


_SEMANTIC_FLOOR = 0.25
_SEMANTIC_CEIL = 0.75
_HYBRID_LEXICAL_WEIGHT = 0.40
_HYBRID_SEMANTIC_WEIGHT = 0.60
_RRF_K = 15.0
_RECENCY_BOOST = 0.45
_BM25_LEN_B = 0.5
_PHRASE_BOOST = 0.35
_PHRASE_MIN_LEN = 4
_PHRASE_FULL_LEN = 8
_ASCII_WORD_RE = re.compile(r"[a-z0-9_]+")


def _is_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _contains_phrase(text: str, phrase: str) -> bool:
    """Check substring match while respecting ASCII word boundaries at edges."""
    if not text or not phrase:
        return False
    lead_word = _is_word_char(phrase[0])
    trail_word = _is_word_char(phrase[-1])
    start = 0
    plen = len(phrase)
    tlen = len(text)
    while True:
        pos = text.find(phrase, start)
        if pos < 0:
            return False
        end = pos + plen
        if (not lead_word or pos == 0 or not _is_word_char(text[pos - 1])) and (
            not trail_word or end == tlen or not _is_word_char(text[end])
        ):
            return True
        start = pos + 1


def _calibrate_semantic(semantic: float) -> float:
    return max(
        0.0,
        min(1.0, (semantic - _SEMANTIC_FLOOR) / (_SEMANTIC_CEIL - _SEMANTIC_FLOOR)),
    )


def _rrf_norm(scores: list[tuple[int, float]]) -> dict[int, float]:
    """Rank-normalize strictly positive scores onto (0, 1] via reciprocal rank fusion."""
    ranked = sorted(
        (pair for pair in scores if pair[1] > 0.0),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return {
        idx: (_RRF_K + 1.0) / (_RRF_K + rank) for rank, (idx, _) in enumerate(ranked, 1)
    }


def _valid_vector_blob(blob: object, expected_bytes: int) -> bytes | None:
    """Return contiguous bytes iff blob is 4-byte aligned and matches expected dim."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return None
    length = len(blob)
    if not length or length % 4 != 0 or length != expected_bytes:
        return None
    return blob if isinstance(blob, bytes) else bytes(blob)


def _batch_cosines(
    query_vector: list[float], rows: list[sqlite3.Row]
) -> tuple[list[float], list[bool]]:
    """Compute exact cosine similarities in one stateless batch; isolate bad blobs per row."""
    dim = len(query_vector)
    n_rows = len(rows)
    out = [0.0] * n_rows
    has_vec = [False] * n_rows
    if not dim or not n_rows:
        return out, has_vec
    expected = dim * 4
    try:
        np = importlib.import_module("numpy")
    except ImportError:
        for idx, row in enumerate(rows):
            if row["shared"]:
                continue
            raw_bytes = _valid_vector_blob(row["vec"], expected)
            if raw_bytes is None:
                continue
            try:
                vec = _unpack_vector(raw_bytes, dim)
            except struct.error:
                continue
            if len(vec) != dim:
                continue
            val = _cosine(query_vector, vec)
            if math.isfinite(val):
                out[idx] = val
                has_vec[idx] = True
        return out, has_vec
    indices: list[int] = []
    chunks: list[bytes] = []
    for idx, row in enumerate(rows):
        if row["shared"]:
            continue
        raw_bytes = _valid_vector_blob(row["vec"], expected)
        if raw_bytes is None:
            continue
        indices.append(idx)
        chunks.append(raw_bytes)
    if not indices:
        return out, has_vec
    mat = np.frombuffer(b"".join(chunks), dtype="<f4").reshape(len(indices), dim)
    q = np.asarray(query_vector, dtype=np.float32)
    sims = (mat @ q).tolist()
    for idx, sim in zip(indices, sims):
        val = float(sim)
        if math.isfinite(val):
            out[idx] = val
            has_vec[idx] = True
    return out, has_vec


def _recall_relevance(lexical: float, semantic: float) -> float:
    return _RECALL_LEXICAL_WEIGHT * lexical + _RECALL_SEMANTIC_WEIGHT * max(
        0.0, semantic
    )


class EventRecall:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime
        self._sqlite = runtime.sqlite
        self._share_vectors: dict[tuple[str, int, int], list[float]] = {}

    def _share_cosines(
        self, rows: list[sqlite3.Row], query_vector: list[float]
    ) -> tuple[list[float], list[bool]]:
        # Reuse local embeddings across both queries, only for still-visible rows.
        data_dir = self._runtime.data_dir
        model = active_embed_model_subdir(data_dir)
        keys = [(model, row["id"], row["version"]) for row in rows]
        cache = self._share_vectors
        missing = [
            (key, row["raw"]) for key, row in zip(keys, rows) if key not in cache
        ]
        vectors = {key: cache[key] for key in keys if key in cache}
        if missing:
            encoded = embed_batch([text for _, text in missing], data_dir=data_dir)
            if encoded is not None:
                vectors.update((key, vec) for (key, _), vec in zip(missing, encoded))
        self._share_vectors = vectors
        return (
            [_cosine(query_vector, vectors.get(key, [])) for key in keys],
            [key in vectors for key in keys],
        )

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
        explicit_history: bool = False,
    ) -> list[sqlite3.Row]:
        """Read owner facts and neutral cross-owner projections from one snapshot."""
        conditions = ["blacklist=0", "(superseded_by IS NULL OR ?)", VISIBLE_TTL]
        args: list[Any] = [int(explicit_history), now.isoformat()]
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
            "experience_subject fact_subject summary_source source_context asked_at "
            "superseded_by supersession_kind claim_kind claim_subject claim_certainty"
        ).split()
        fields = ", ".join(
            (*private_fields, "vec", "importance", "half_life_days", "asked")
        )
        sql = f"SELECT id,created_at,{fields},0 AS shared,'' AS shared_view FROM events WHERE {private_sql}"
        # Borrow the exact owner predicate from the private leg. Private fields in
        # cross-owner matches stay empty even when a source row has those fields.
        empty = ", ".join(
            "NULL AS superseded_by" if field == "superseded_by" else f"'' AS {field}"
            for field in private_fields
        )
        public_knowledge = """public_excerpt<>'' AND CASE WHEN json_valid(source_context)
                THEN json_extract(source_context, '$.kind') IS 'external_knowledge' ELSE 0 END"""
        cross_owner = f""" FROM events WHERE {filters} AND tier<>'dormant' AND expired_at IS NULL AND superseded_by IS NULL
                        AND NOT ({owner_sql}) AND {exclude_group_rows()}"""
        values = [*private_args, *args, *owner_args]
        sql += f""" UNION ALL SELECT id,created_at,{empty},NULL,0.0,0.0,0,2 AS shared,public_excerpt
                    {cross_owner} AND {public_knowledge}"""
        if include_shared:
            sql += f""" UNION ALL SELECT id,created_at,{empty},NULL,0.0,0.0,0,1 AS shared,shared_view
                        {cross_owner} AND shared_view<>'' AND NOT ({public_knowledge})"""
            values.extend((*args, *owner_args))
        return self._sqlite.fetchall(sql, values)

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
                if row.get("historical_status"):
                    item["historical_status"] = row["historical_status"]
                    item["superseded_by"] = row["superseded_by"]
                for field in ("claim_kind", "claim_subject", "claim_certainty"):
                    if row.get(field):
                        item[field] = row[field]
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
            " WHERE blacklist=0 AND superseded_by IS NULL AND tier<>'dormant' AND public_excerpt<>''"
            f" AND expired_at IS NULL AND {VISIBLE_TTL} AND {exclude_group_rows()}"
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
        include_private_shares: bool = False,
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
            explicit_history=explicit_history and window_start is None,
        )
        q_lower = query.lower()
        raw_q_tokens = _contiguous_tokens(query)
        kw_q_tokens = [
            tok.lower()
            for tok in event_keywords(query).split()
            if _contains_phrase(q_lower, tok.lower())
        ]
        query_tokens = set(raw_q_tokens + kw_q_tokens)
        query_vector, embedding_real = _embed_text(
            query, query=True, data_dir=self._runtime.data_dir
        )
        query_words = set(raw_q_tokens)
        data_dir = self._runtime.data_dir
        if embedding_real:
            cosines, has_vec = _batch_cosines(query_vector, rows)
        else:
            cosines, has_vec = [0.0] * len(rows), [False] * len(rows)

        event_count = len(rows)
        if include_private_shares:
            shares = self._runtime.daily_context.private_share_rows(authority)
            if shares and embedding_real:
                sims, comparable_rows = self._share_cosines(shares, query_vector)
                cosines.extend(sims)
                has_vec.extend(comparable_rows)
            else:
                cosines.extend([0.0] * len(shares))
                has_vec.extend([False] * len(shares))
                self._share_vectors.clear()
            rows.extend(shares)

        q_list = list(query_tokens)
        q_ascii = [tok.isascii() for tok in q_list]
        has_q_ascii = any(q_ascii)
        n_q = len(q_list)
        q_len = len(q_lower)
        check_phrase = q_len >= _PHRASE_MIN_LEN
        phrase_weight = (
            min(
                1.0,
                (q_len - (_PHRASE_MIN_LEN - 1))
                / (_PHRASE_FULL_LEN - _PHRASE_MIN_LEN + 1),
            )
            if check_phrase
            else 0.0
        )

        # Single stateless pass: binary presence across raw/summary/keywords (no triple count),
        # whole-word ASCII checks, and phrase match strictly on raw/summary/shared_view.
        df_counts = [0] * n_q
        candidates: list[
            tuple[int, sqlite3.Row, list[int], int, float, bool, bool, bool]
        ] = []
        for idx, row in enumerate(rows):
            shared = bool(row["shared"])
            tier = row["tier"]
            semantic = cosines[idx]
            comparable = has_vec[idx]
            if shared:
                shared_l = str(row["shared_view"] or "").lower()
                doc_len = len(shared_l)
                if embedding_real:
                    vector = _embed_text(row["shared_view"], data_dir=data_dir)[0]
                    comparable = bool(vector) and len(vector) == len(query_vector)
                    val = _cosine(query_vector, vector) if comparable else 0.0
                    if comparable and math.isfinite(val):
                        semantic = val
                    else:
                        comparable = False
                        semantic = 0.0
                ascii_words = (
                    set(_ASCII_WORD_RE.findall(shared_l)) if has_q_ascii else set()
                )
                matched_idx = [
                    ti
                    for ti, tok in enumerate(q_list)
                    if (tok in ascii_words if q_ascii[ti] else tok in shared_l)
                ]
                phrase_hit = check_phrase and _contains_phrase(shared_l, q_lower)
            else:
                raw_l = str(row["raw"] or "").lower()
                sum_l = str(row["summary"] or "").lower()
                kw_l = str(row["keywords"] or "").lower()
                doc_len = len(raw_l) + len(sum_l)
                if has_q_ascii:
                    ascii_words = (
                        set(_ASCII_WORD_RE.findall(raw_l))
                        | set(_ASCII_WORD_RE.findall(sum_l))
                        | set(kw_l.split())
                    )
                else:
                    ascii_words = set()
                kw_fallback = kw_l.split() if not (raw_l or sum_l) else ()
                matched_idx = [
                    ti
                    for ti, tok in enumerate(q_list)
                    if (
                        tok in ascii_words
                        if q_ascii[ti]
                        else (tok in raw_l or tok in sum_l or tok in kw_fallback)
                    )
                ]
                if tier == "dormant":
                    matches = len(query_words & set(_contiguous_tokens(sum_l)))
                    if matches < (2 if comparable else 3) or (
                        comparable and semantic < _EXPLICIT_INJECT_MIN_SEMANTIC
                    ):
                        continue
                phrase_hit = check_phrase and (
                    _contains_phrase(raw_l, q_lower) or _contains_phrase(sum_l, q_lower)
                )
            for ti in matched_idx:
                df_counts[ti] += 1
            candidates.append(
                (
                    idx,
                    row,
                    matched_idx,
                    doc_len,
                    semantic,
                    comparable,
                    phrase_hit,
                    shared,
                )
            )

        n_docs = len(candidates)
        avg_len = (sum(item[3] for item in candidates) / n_docs) if n_docs else 1.0
        idf = [
            math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) if n_docs else 0.0
            for df in df_counts
        ]
        idf_total = sum(idf)

        lex_scores: list[tuple[int, float]] = []
        sem_scores: list[tuple[int, float]] = []
        prepared: list[tuple[int, sqlite3.Row, float, float, bool, bool, bool]] = []
        for (
            idx,
            row,
            matched_idx,
            doc_len,
            semantic,
            comparable,
            phrase_hit,
            shared,
        ) in candidates:
            raw_lex = (
                sum(idf[ti] for ti in matched_idx) / idf_total if idf_total > 0 else 0.0
            )
            len_norm = 1.0 - _BM25_LEN_B + _BM25_LEN_B * (doc_len / max(1.0, avg_len))
            lexical = raw_lex / len_norm if matched_idx else 0.0
            if embedding_real and comparable:
                lex_scores.append((idx, lexical))
                sem_scores.append((idx, _calibrate_semantic(semantic)))
            prepared.append(
                (idx, row, lexical, semantic, comparable, phrase_hit, shared)
            )

        lex_rrf = _rrf_norm(lex_scores) if embedding_real else {}
        sem_rrf = _rrf_norm(sem_scores) if embedding_real else {}
        scored = []
        for idx, row, lexical, semantic, comparable, phrase_hit, shared in prepared:
            tier, importance = row["tier"], float(row["importance"])
            if embedding_real and comparable:
                sem_cal = _calibrate_semantic(semantic)
                lex_sig = 0.5 * lexical + 0.5 * lex_rrf.get(idx, 0.0)
                sem_sig = 0.5 * sem_cal + 0.5 * sem_rrf.get(idx, 0.0)
                rank_rel = (
                    _HYBRID_LEXICAL_WEIGHT * lex_sig + _HYBRID_SEMANTIC_WEIGHT * sem_sig
                )
            else:
                rank_rel = lexical
            if not gap_continue and rank_rel <= 0:
                continue
            active_at = row["last_active_at"] or row["updated_at"] or row["created_at"]
            idle_days = _recall_age(active_at, now)
            recency = math.exp(-idle_days / _RECALL_RECENCY_DECAY_DAYS)
            score = rank_rel * (1.0 + _RECENCY_BOOST * recency)
            if phrase_hit:
                score += _PHRASE_BOOST * phrase_weight
            priority = int(
                idle_days <= 30 and tier in {"important", "long", "distilled"}
            )
            key = (priority, score, importance) if gap_continue else score
            scored.append((key, row, max(0.0, semantic), shared, idx >= event_count))

        scored.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)
        baseline_q_tokens = set(_tokens(query) + event_keywords(query).split())
        results = []
        text_fields = (
            "session_id experience_subject fact_subject asked_at updated_at keywords "
            "tier summary_source claim_kind claim_subject claim_certainty"
        ).split()
        for _, row, semantic, shared, private_share in scored[:top_k]:
            if shared:
                baseline_row_tokens = set(_tokens(str(row["shared_view"] or "")))
            else:
                baseline_row_tokens = set(
                    _tokens(str(row["raw"] or ""))
                    + str(row["keywords"] or "").split()
                    + _tokens(str(row["summary"] or ""))
                )
            baseline_overlap = (
                len(baseline_q_tokens & baseline_row_tokens) / len(baseline_q_tokens)
                if baseline_q_tokens
                else 0.0
            )
            relevance = _recall_relevance(baseline_overlap, semantic)
            if private_share:
                results.append(
                    {
                        "id": f"daily:{row['id']}",
                        "source_table": "daily",
                        "created_at": row["created_at"],
                        "raw": row["raw"],
                        "source_kind": row["source_kind"],
                        "attribution": "self",
                        "experience_subject": SELF_SUBJECT,
                        "source_context": {
                            "kind": "self",
                            "ref": row["source_ref"],
                            "time": row["created_at"],
                            "certainty": "observed"
                            if row["source_kind"] == "statement"
                            else "unverified",
                            "visibility": "private",
                        },
                        "relevance": relevance,
                        "semantic": semantic,
                        "embedding_real": bool(embedding_real),
                    }
                )
                continue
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
            if row["shared"] == 2:
                item.update(
                    id=f"knowledge:{row['id']}",
                    raw=row["shared_view"],
                    attribution="self",
                    source_context={
                        "kind": "external_knowledge",
                        "visibility": "public",
                        "certainty": "observed",
                    },
                )
            elif shared:
                item.update(shared=True, shared_view=row["shared_view"])
            else:
                item["source_context"] = source_view(
                    parse_source(row["source_context"])
                )
            if not shared and row["superseded_by"] is not None:
                item["historical_status"] = str(
                    row["supersession_kind"] or "historical"
                )
                item["superseded_by"] = int(row["superseded_by"])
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
            include_private_shares=True,
        )
        ids = [self._event_result_id(item) for item in results]
        grouped = self.query_event_occurrences(
            [event_id for event_id in ids if event_id is not None]
        )
        for item, event_id in zip(results, ids):
            item["occurrences"] = grouped.get(event_id, [])
        return results
