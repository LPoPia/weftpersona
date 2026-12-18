"""Optional Chroma index for event storage and recall."""

from __future__ import annotations

import importlib
import logging
import site
import sqlite3
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Sequence, TypedDict, runtime_checkable

from ..infra.textutil import _COLLECTION

if TYPE_CHECKING:
    from ..runtime.provider import Runtime

logger = logging.getLogger(__name__)


def _chroma_site_packages(data_dir: Path, configured: str) -> None:
    candidates = [Path(configured).expanduser()] if configured else []
    venv = data_dir / "venv"
    candidates.extend(
        [
            venv
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages",
            venv
            / "lib64"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages",
        ]
    )
    for candidate in candidates:
        if candidate.is_dir():
            site.addsitedir(str(candidate))


class _VectorMatches(TypedDict, total=False):
    ids: list[list[str]] | None


class _VectorRecords(TypedDict):
    ids: list[str]
    documents: list[str] | None


class VectorCollection(Protocol):
    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, str | int | float]],
    ) -> None: ...

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, dict[str, list[int]]] | None = None,
    ) -> _VectorMatches: ...

    def get(self, *, ids: list[str]) -> _VectorRecords: ...

    def count(self) -> int: ...

    def delete(self, *, ids: list[str]) -> None: ...


@runtime_checkable
class _ClosableChromaClient(Protocol):
    def close(self) -> None: ...


def _release_chroma_client(client: object) -> None:
    if isinstance(client, _ClosableChromaClient):
        client.close()


def chroma_backend_errors() -> tuple[type[Exception], ...]:
    try:
        errors = importlib.import_module("chromadb.errors")
    except ImportError:
        return (OSError, sqlite3.OperationalError)
    return (
        OSError,
        sqlite3.OperationalError,
        errors.InternalError,
        errors.NotFoundError,
        errors.InvalidDimensionException,
        errors.InvalidArgumentError,
    )


def is_chroma_backend_failure(exc: Exception) -> bool:
    if isinstance(exc, (OSError, sqlite3.OperationalError)):
        return True
    errors = importlib.import_module("chromadb.errors")
    if isinstance(exc, errors.InvalidArgumentError):
        # The Rust backend reports an incompatible on-disk collection through this type.
        return str(exc).startswith("Collection expecting embedding with dimension of ")
    return isinstance(
        exc,
        (errors.InternalError, errors.NotFoundError, errors.InvalidDimensionException),
    )


def _open_vectors(
    data_dir: Path, configured: str
) -> tuple[object, VectorCollection] | None:
    try:
        _chroma_site_packages(data_dir, configured)
        chromadb = importlib.import_module("chromadb")
    except (ImportError, OSError) as exc:
        logger.warning(
            "sanae_mem: Chroma unavailable; using SQLite vectors (%s)",
            type(exc).__name__,
        )
        return None

    try:
        chroma_path = data_dir / "chroma"
        chroma_path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(chroma_path))
        try:
            collection = client.get_or_create_collection(
                name=_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
        except BaseException:
            _release_chroma_client(client)
            raise
    except chroma_backend_errors() as exc:
        if not is_chroma_backend_failure(exc):
            raise
        logger.warning(
            "sanae_mem: Chroma unavailable; using SQLite vectors (%s)",
            type(exc).__name__,
        )
        return None
    return client, collection


class EventVectorIndex:
    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime
        self._sqlite = runtime.sqlite
        self._vectors: tuple[object, VectorCollection] | None = None

    def ensure_vectors(self) -> VectorCollection | None:
        with self._sqlite.locked():
            settings = self._runtime.settings
            if (
                self._vectors is None
                and settings.chroma_enabled
                and self._sqlite.is_open
            ):
                self._vectors = _open_vectors(
                    self._runtime.data_dir, settings.chroma_site_packages
                )
            return self.current_collection()

    def current_collection(self) -> VectorCollection | None:
        vectors = self._vectors
        return vectors[1] if vectors is not None else None

    def upsert_vector(
        self,
        event_id: int,
        raw: str,
        topic: str,
        importance: float,
        ts: str,
        vector: list[float],
    ) -> None:
        if not vector:
            return
        with self._sqlite.locked():
            collection = self.ensure_vectors()
            if collection is None:
                return
            try:
                collection.upsert(
                    ids=[f"evt-{event_id}"],
                    documents=[raw],
                    embeddings=[vector],
                    metadatas=[
                        {
                            "event_id": event_id,
                            "ts": ts,
                            "topic": topic,
                            "importance": importance,
                        }
                    ],
                )
            except chroma_backend_errors() as exc:
                if not is_chroma_backend_failure(exc):
                    raise
                logger.warning(
                    "sanae_mem: Chroma write failed; SQLite retained event (%s)",
                    type(exc).__name__,
                )

    def delete_vectors(self, event_ids: Sequence[int]) -> None:
        with self._sqlite.locked():
            collection = self.ensure_vectors()
            if collection is None:
                return
            try:
                collection.delete(ids=[f"evt-{event_id}" for event_id in event_ids])
            except chroma_backend_errors() as exc:
                if not is_chroma_backend_failure(exc):
                    raise
                logger.warning(
                    "sanae_mem: Chroma delete failed (%s)", type(exc).__name__
                )

    def close(self) -> None:
        with self._sqlite.locked():
            vectors, self._vectors = self._vectors, None
            if vectors is not None:
                _release_chroma_client(vectors[0])
