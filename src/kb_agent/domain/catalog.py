"""Local catalog metadata; constructing these values never opens source files."""

from dataclasses import dataclass, field
from typing import Literal

ProcessingState = Literal["pending", "succeeded", "retryable_failed", "permanent_failed", "skipped"]
PROCESSING_STATES = {"pending", "succeeded", "retryable_failed", "permanent_failed", "skipped"}


@dataclass(frozen=True)
class Source:
    source_id: str
    root_path: str = field(repr=False)
    source_type: Literal["local"] = "local"


@dataclass(frozen=True)
class Document:
    doc_id: str
    source_id: str
    relative_path: str = field(repr=False)
    # Compatibility with existing database rows; never used for access decisions.
    authorization: str = field(repr=False)
    processing_state: ProcessingState
    current_revision: int
    error_code: str | None
    deleted: int = 0


@dataclass(frozen=True)
class DocumentVersion:
    doc_id: str
    revision: int
    content_sha256: str
    parser_version: str
    chunker_version: str
    embedding_version: str
