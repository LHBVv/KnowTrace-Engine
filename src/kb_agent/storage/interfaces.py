"""Metadata read contract for retrieval, independent of the database driver."""

from contextlib import AbstractContextManager
from types import TracebackType
from typing import TYPE_CHECKING, Protocol, Self

if TYPE_CHECKING:
    from kb_agent.config import LocalSettings
    from kb_agent.domain.catalog import Document, Source
    from kb_agent.storage.corpus import SnapshotRepository


class CorpusCatalog(Protocol):
    """Read current corpus metadata and detached content from one consistent view.

    A read transaction groups reads; it does not restrict write permissions.
    Backends currently share the immutable, materialized SnapshotRepository DTO.
    Its content remains valid after closing the catalog.
    """

    def read_transaction(self) -> AbstractContextManager[Self]: ...

    def corpus_descriptor(self) -> dict: ...

    def snapshot(self) -> "SnapshotRepository": ...

    def document(self, doc_id: str) -> "Document": ...

    def source(self, source_id: str) -> "Source": ...

    def archive_member_inactive(self, doc_id: str) -> bool: ...

    def run_conversation_deleted(self, run_id: str | None) -> bool: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    # Positional-only, as the with statement calls it; implementations may take *exc.
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...


def create_corpus_catalog(settings: "LocalSettings") -> CorpusCatalog:
    """Open the configured metadata backend without initialization or migration."""
    from kb_agent.storage.catalog import Catalog

    return Catalog(settings.data_dir)
