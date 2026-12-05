"""Contracts and construction for immutable, published retrieval indexes.

Importing these contracts never imports Chroma, opens a model, or constructs an
index store. The default factory selects the existing local implementation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, Self

from kb_agent.retrieval.interfaces import SearchHit

if TYPE_CHECKING:
    from types import TracebackType

    from kb_agent.config import LocalSettings
    from kb_agent.retrieval.keyword import KeywordHit
    from kb_agent.storage.corpus import SnapshotRepository


class PublishedIndex(Protocol):
    """One published corpus generation; closing a handle never removes it.

    Dense search returns cosine distances; keyword search returns BM25 scores.
    Both return chunk identities. Text and provenance belong to Repository.
    """

    @property
    def corpus_id(self) -> str: ...

    reused: bool

    # ``within`` limits the hits to those chunk IDs (#88); None searches the whole index.
    supports_within: bool

    def search(
        self, query: str, top_k: int = 5, *, within: frozenset[str] | None = None
    ) -> tuple[SearchHit, ...]: ...

    def keyword_search(
        self, query: str, top_k: int = 5, *, within: frozenset[str] | None = None
    ) -> tuple[KeywordHit, ...]: ...

    def stored_vectors(self, chunk_ids: list[str]) -> list[list[float]]: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    # Positional-only, as the with statement calls it; implementations may take *exc.
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...


class IndexStore(Protocol):
    """Build or open one immutable materialized corpus/embedding combination.

    SnapshotRepository is the shared immutable materialized corpus DTO. The
    current local implementation does not accept arbitrary Repository handles.
    A successful build publishes the complete vector and keyword generation.
    Failed builds retain the previous published generation. Opening never builds.
    Progress receives phase, completed chunks, total chunks, and reused chunks.
    """

    progress: Callable[[str, int, int, int], None]

    def build(
        self,
        repository: SnapshotRepository,
        embedder: Any,
        *,
        rebuild: bool = False,
        reuse: bool | None = None,
        preserve_corpus_id: str | None = None,
    ) -> PublishedIndex: ...

    def open(self, repository: SnapshotRepository, embedder: Any) -> PublishedIndex: ...


def create_index_store(settings: LocalSettings) -> IndexStore:
    """Construct the library's store without building or opening an index."""
    from kb_agent.storage.postgres import read_binding

    binding = read_binding(settings.data_dir)
    if binding is not None:
        from kb_agent.retrieval.pg_index import PgIndexStore
        from kb_agent.storage.database import StorageError

        # pgvector searches exactly here; an HNSW index is not built (#46).
        if getattr(settings, "dense_search", "approximate") != "exact":
            raise StorageError("INDEX_SEARCH_UNSUPPORTED")
        return PgIndexStore(settings.data_dir, binding)

    from kb_agent.retrieval.persistent import IndexStore as LocalIndexStore

    # Exact dense search is the default since 2026-11-01 (#78); approximate keeps the plain
    # construction.
    if getattr(settings, "dense_search", "approximate") == "exact":
        return LocalIndexStore(settings.data_dir, exact=True)
    return LocalIndexStore(settings.data_dir)
