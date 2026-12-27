"""Offline atomic re-encoding for SQLite events.vec and meme_records.vec (Schema v14)."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path
from typing import Optional

from ..domains.meme_context import parse_aliases, record_text
from ..infra.textutil import (
    _candidate_text,
    _pack_vector,
    active_embed_model_subdir,
    configure_embedding,
    embed_batch,
)


def _event_encode_text(raw: object, summary: object, summary_source: object) -> str:
    summary_text = str(summary or "").strip()
    source_text = str(summary_source or "").strip()
    if source_text == "distilled" and summary_text:
        return summary_text
    raw_body = _candidate_text(str(raw or "")).strip()
    return raw_body or summary_text


def _encode_targets(
    targets: list[tuple[int, str]],
    *,
    table: str,
    model_root: Path,
    batch_size: int,
    expected_dim: Optional[int],
    vector_dim: int,
) -> tuple[list[tuple[bytes, int]], int]:
    updates: list[tuple[bytes, int]] = []
    for offset in range(0, len(targets), batch_size):
        chunk = targets[offset : offset + batch_size]
        vectors = embed_batch([text for _, text in chunk], data_dir=model_root)
        if vectors is None or len(vectors) != len(chunk):
            raise RuntimeError(f"embedding inference failed during {table} re-encoding")
        for (row_id, _), vector in zip(chunk, vectors):
            dim = len(vector)
            if dim == 0:
                raise RuntimeError(f"empty embedding returned for {table} row {row_id}")
            if expected_dim is not None and dim != expected_dim:
                raise RuntimeError(
                    f"embedding dimension mismatch for {table} row {row_id}: "
                    f"expected {expected_dim}, got {dim}"
                )
            if vector_dim == 0:
                vector_dim = dim
            elif dim != vector_dim:
                raise RuntimeError(
                    f"inconsistent embedding dimension for {table} row {row_id}: "
                    f"expected {vector_dim}, got {dim}"
                )
            if not all(math.isfinite(float(value)) for value in vector):
                raise RuntimeError(
                    f"non-finite embedding value returned for {table} row {row_id}"
                )
            packed = _pack_vector(vector)
            if packed is None:
                raise RuntimeError(f"failed to pack embedding for {table} row {row_id}")
            updates.append((packed, row_id))
    return updates, vector_dim


def reencode_event_vectors(
    db_path: str | Path,
    *,
    data_dir: str | Path,
    batch_size: int = 32,
    dry_run: bool = False,
    expected_dim: Optional[int] = None,
    site_packages: str = "",
) -> dict[str, object]:
    """Re-encode non-empty events and meme_records into vec in one atomic transaction.

    Clears stale non-NULL vectors on unencodable empty rows to NULL, rejects
    non-finite values, verifies all remaining non-NULL vectors match the target
    dimension before commit, and preserves SQLite schema version untouched.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    db = Path(db_path).expanduser().resolve()
    if not db.is_file():
        raise FileNotFoundError(f"database not found: {db}")
    model_root = Path(data_dir).expanduser().resolve()
    configure_embedding(model_root, site_packages)

    if dry_run:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10.0)
    else:
        conn = sqlite3.connect(str(db), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, raw, summary, summary_source, vec FROM events ORDER BY id ASC"
        ).fetchall()
        total_rows = len(rows)
        event_targets: list[tuple[int, str]] = []
        event_clear_ids: list[tuple[int]] = []
        skipped_empty = 0
        for row in rows:
            text = _event_encode_text(row["raw"], row["summary"], row["summary_source"])
            if not text:
                skipped_empty += 1
                if row["vec"] is not None:
                    event_clear_ids.append((int(row["id"]),))
                continue
            event_targets.append((int(row["id"]), text))

        has_memes = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meme_records'"
            ).fetchone()
            is not None
        )
        meme_total_rows = 0
        meme_targets: list[tuple[int, str]] = []
        meme_clear_ids: list[tuple[int]] = []
        if has_memes:
            meme_rows = conn.execute(
                "SELECT id, title, aliases, meaning, vec FROM meme_records ORDER BY id ASC"
            ).fetchall()
            meme_total_rows = len(meme_rows)
            for row in meme_rows:
                text = record_text(
                    str(row["title"] or ""),
                    parse_aliases(row["aliases"]),
                    str(row["meaning"] or ""),
                )
                if not text:
                    if row["vec"] is not None:
                        meme_clear_ids.append((int(row["id"]),))
                    continue
                meme_targets.append((int(row["id"]), text))

        vector_dim = 0
        event_updates, vector_dim = _encode_targets(
            event_targets,
            table="events",
            model_root=model_root,
            batch_size=batch_size,
            expected_dim=expected_dim,
            vector_dim=vector_dim,
        )
        meme_updates, vector_dim = _encode_targets(
            meme_targets,
            table="meme_records",
            model_root=model_root,
            batch_size=batch_size,
            expected_dim=expected_dim,
            vector_dim=vector_dim,
        )

        model_subdir = active_embed_model_subdir(model_root)
        check_dim = expected_dim if expected_dim is not None else vector_dim
        if not dry_run and (
            event_updates or event_clear_ids or meme_updates or meme_clear_ids
        ):
            with conn:
                if event_updates:
                    conn.executemany(
                        "UPDATE events SET vec = ? WHERE id = ?", event_updates
                    )
                if event_clear_ids:
                    conn.executemany(
                        "UPDATE events SET vec = NULL WHERE id = ?", event_clear_ids
                    )
                if meme_updates:
                    conn.executemany(
                        "UPDATE meme_records SET vec = ? WHERE id = ?", meme_updates
                    )
                if meme_clear_ids:
                    conn.executemany(
                        "UPDATE meme_records SET vec = NULL WHERE id = ?",
                        meme_clear_ids,
                    )
                if check_dim > 0:
                    expected_bytes = check_dim * 4
                    bad_events = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM events "
                            "WHERE vec IS NOT NULL AND length(vec) != ?",
                            (expected_bytes,),
                        ).fetchone()[0]
                    )
                    if bad_events:
                        raise RuntimeError(
                            f"post-update verification failed: {bad_events} events rows "
                            f"still have vec length != {expected_bytes}"
                        )
                    if has_memes:
                        bad_memes = int(
                            conn.execute(
                                "SELECT COUNT(*) FROM meme_records "
                                "WHERE vec IS NOT NULL AND length(vec) != ?",
                                (expected_bytes,),
                            ).fetchone()[0]
                        )
                        if bad_memes:
                            raise RuntimeError(
                                f"post-update verification failed: {bad_memes} meme_records rows "
                                f"still have vec length != {expected_bytes}"
                            )
        schema_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()

    return {
        "total_rows": total_rows,
        "reencoded": len(event_updates),
        "skipped_empty": skipped_empty,
        "cleared_empty": len(event_clear_ids),
        "meme_total_rows": meme_total_rows,
        "meme_reencoded": len(meme_updates),
        "meme_cleared_empty": len(meme_clear_ids),
        "dim": vector_dim,
        "model_subdir": model_subdir,
        "schema_version": schema_version,
        "dry_run": dry_run,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Re-encode non-empty SQLite events.vec and meme_records.vec rows "
            "with the local FP32 BGE model."
        )
    )
    parser.add_argument("--db", required=True, help="Path to sanae.db")
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to sanae-mem directory containing models/<name>/model.onnx",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--expected-dim", type=int, default=None)
    parser.add_argument("--site-packages", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    result = reencode_event_vectors(
        args.db,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        expected_dim=args.expected_dim,
        site_packages=args.site_packages,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
