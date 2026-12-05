"""Immutable parsed positions and chunks, each tied to a document revision."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Position:
    position_id: str
    doc_id: str
    revision: int
    ordinal: int
    location: str
    text: str = field(repr=False)
    context_prefix: str = field(repr=False)
    # JSON preserves parser-specific page/slide/table/worksheet/cell metadata
    # without retaining a mutable dictionary inside the domain object.
    metadata_json: str = field(repr=False)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    position_id: str
    ordinal: int
    text: str = field(repr=False)
    # None means the caller did not measure tokens; never estimate from chars.
    token_count: int | None = None
