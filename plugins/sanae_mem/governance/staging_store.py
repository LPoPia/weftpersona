from __future__ import annotations

import json
from datetime import date
from dataclasses import dataclass
from typing import Literal

from ..storage.sqlite_facade import SqliteFacade


class StagingWriteRefused(PermissionError):
    """A note was offered outside the private turn that could provide evidence."""


@dataclass(frozen=True)
class StagedEvidence:
    text: str
    owner_key: str
    source_context: str
    image_record_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class StagedNote:
    id: int
    note: str
    owner_key: str
    session_id: str
    evidence: tuple[StagedEvidence, ...]
    attempts: int
    target_hint: Literal["user", "memory"]


@dataclass(frozen=True)
class SleepStagingSubmission:
    owner_key: str
    profile: str
    sleep_day: date
    note: str
    evidence: tuple[StagedEvidence, ...]
    ready_at: float


class MemoryStagingStore:
    def __init__(self, sqlite: SqliteFacade) -> None:
        self._sqlite = sqlite

    def append(
        self, *, note: str, owner_key: str, session_id: str, turn_id: str,
        evidence: tuple[StagedEvidence, ...], target_hint: Literal["user", "memory"],
    ) -> int:
        if target_hint not in ("user", "memory"):
            raise ValueError("target_hint must be 'user' or 'memory'")
        if not note.strip() or not owner_key or not session_id or not turn_id:
            raise ValueError("note, owner_key, session_id and turn_id are required")
        encoded = self._encode_evidence(owner_key, evidence)
        with self._sqlite.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO memory_staging(note, owner_key, session_id, turn_id, evidence_json, target_hint, status) "
                "VALUES (?, ?, ?, ?, ?, ?, 'pending')",
                (note.strip(), owner_key, session_id, turn_id, encoded, target_hint),
            )
            assert cur.lastrowid is not None
            return cur.lastrowid

    def append_sleep_note(self, submission: SleepStagingSubmission) -> int | None:
        """Stage once per profile, owner and sleep day with no manufactured delivery."""
        if not submission.owner_key or not submission.profile or submission.ready_at <= 0:
            raise ValueError("Verified sleep-note binding and time are required")
        if not submission.note.strip() or not submission.evidence:
            return None
        session_id = f"vivemind:sleep-note:{submission.profile}"
        turn_id = submission.sleep_day.isoformat()
        for sample in submission.evidence:
            provenance = json.loads(sample.source_context)
            if provenance.get("profile") != submission.profile or provenance.get("certainty") != "verified":
                raise StagingWriteRefused("sleep_note_evidence_scope")
        encoded = self._encode_evidence(submission.owner_key, submission.evidence)
        with self._sqlite.transaction() as conn:
            row = conn.execute(
                "SELECT id FROM memory_staging WHERE owner_key=? AND session_id=? AND turn_id=?",
                (submission.owner_key, session_id, turn_id),
            ).fetchone()
            if row is not None:
                return int(row[0])
            cur = conn.execute(
                "INSERT INTO memory_staging(note,owner_key,session_id,turn_id,evidence_json,target_hint,status,review_ready_at) "
                "VALUES (?,?,?,?,?,'memory','pending',?)",
                (submission.note.strip(), submission.owner_key, session_id, turn_id, encoded, submission.ready_at),
            )
            assert cur.lastrowid is not None
            return cur.lastrowid

    @staticmethod
    def _encode_evidence(owner_key: str, evidence: tuple[StagedEvidence, ...]) -> str:
        refs: set[str] = set()
        encoded = []
        for item in evidence:
            provenance = json.loads(item.source_context)
            ref = str(provenance.get("ref") or "")
            if not item.text or item.owner_key != owner_key or not ref or ref in refs:
                raise ValueError("evidence must have matching owner and unique non-empty refs")
            refs.add(ref)
            encoded.append({
                "text": item.text, "owner_key": item.owner_key, "source_context": item.source_context,
                "image_record_ids": item.image_record_ids,
            })
        return json.dumps(encoded, ensure_ascii=False)

    def confirm_delivery(self, *, owner_key: str, session_id: str, turn_id: str, at: float) -> bool:
        with self._sqlite.transaction() as conn:
            return conn.execute(
                "UPDATE memory_staging SET delivered_at=? WHERE owner_key=? AND session_id=? AND turn_id=? "
                "AND status='pending' AND delivered_at IS NULL",
                (at, owner_key, session_id, turn_id),
            ).rowcount > 0

    def pending(self, owner_key: str, *, limit: int = -1) -> tuple[StagedNote, ...]:
        if not owner_key:
            return ()
        with self._sqlite.read_connection(required=True) as conn:
            assert conn is not None
            rows = conn.execute(
                "SELECT id,note,owner_key,session_id,evidence_json,attempts,target_hint FROM memory_staging "
                "WHERE owner_key=? AND status='pending' AND (delivered_at IS NOT NULL OR review_ready_at IS NOT NULL) ORDER BY id LIMIT ?",
                (owner_key, limit),
            ).fetchall()
        return tuple(StagedNote(
            int(row[0]), str(row[1]), str(row[2]), str(row[3]),
            tuple(StagedEvidence(
                item["text"], item["owner_key"], item["source_context"], tuple(item.get("image_record_ids", ())),
            ) for item in json.loads(row[4])),
            int(row[5]), "user" if row[6] == "user" else "memory",
        ) for row in rows)

    def finish(self, item: StagedNote, *, route: str, result: str) -> None:
        with self._sqlite.transaction() as conn:
            conn.execute("UPDATE memory_staging SET status='done',route=?,result=? WHERE id=? AND status='pending'",
                         (route, result, item.id))

    def reviewed_meme_hint_refs(self, owner_key: str) -> frozenset[str]:
        """Locate attachment-backed hints whose recognized image still exists."""
        rows = self._sqlite.fetchall(
            """SELECT DISTINCT json_extract(json_extract(sample.value,'$.source_context'),'$.ref')
               FROM memory_staging AS note
               JOIN json_each(note.evidence_json) AS sample
               JOIN json_each(sample.value,'$.image_record_ids') AS image
               JOIN meme_records AS record ON record.id=image.value
               JOIN meme_assets AS asset ON asset.record_id=record.id
               WHERE note.owner_key=? AND note.status='done' AND note.route='meme_hint'
                 AND note.result='verified_meme_candidate'
                 AND (record.owner_key=note.owner_key OR record.visibility_scope='public')""",
            (owner_key,),
        )
        return frozenset(str(row[0]) for row in rows if row[0])

    def fail(self, item: StagedNote, *, error: str) -> None:
        with self._sqlite.transaction() as conn:
            conn.execute("UPDATE memory_staging SET attempts=attempts+1, result=?, "
                         "status=CASE WHEN attempts+1>=3 THEN 'dead' ELSE 'pending' END "
                         "WHERE id=? AND status='pending'", (error, item.id))
