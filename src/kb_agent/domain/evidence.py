"""Immutable evidence views; offsets are relative to the evidence parent text."""

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit


@dataclass(frozen=True)
class SourceReference:
    source_id: str
    source: str
    location: str
    record_text_sha256: str
    source_type: Literal["local", "web"] = "local"
    url: str | None = None
    fetched_at: str | None = None
    page: int | None = None
    worksheet: str | None = None
    cell_range: str | None = None

    @classmethod
    def from_record(cls, record: dict) -> "SourceReference":
        source_type = record.get("source_type", "local")
        url, fetched_at = record.get("url"), record.get("fetched_at")
        if source_type not in ("local", "web"):
            raise ValueError("Invalid source type")
        if source_type == "local":
            if url is not None or fetched_at is not None:
                raise ValueError("Local sources cannot have web provenance")
        else:
            # Reserved data fields only; this module never fetches a URL.
            if type(url) is not str or type(fetched_at) is not str:
                raise ValueError("Incomplete web provenance")
            parsed = urlsplit(url)
            stamp = datetime.fromisoformat(fetched_at)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or stamp.utcoffset() is None
            ):
                raise ValueError("Invalid web provenance")
        page = record.get("page")
        if page is not None and (type(page) is not int or page < 1):
            raise ValueError("Invalid source page")
        for name in ("worksheet", "cell_range"):
            if record.get(name) is not None and type(record[name]) is not str:
                raise ValueError("Invalid source position")
        return cls(
            source_id=record["source_id"],
            source=record.get("source", ""),
            location=record["location"],
            record_text_sha256=hashlib.sha256(record["text"].encode("utf-8")).hexdigest(),
            source_type=source_type,
            url=url,
            fetched_at=fetched_at,
            page=page,
            worksheet=record.get("worksheet"),
            cell_range=record.get("cell_range"),
        )


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    parent_evidence_id: str
    chunk_id: str
    text: str = field(repr=False)
    source: SourceReference
    scope: Literal["source_record", "chunk"]
    parent_text_sha256: str
    start: int
    end: int
    # Other locations of equivalent text; offsets apply only to the primary text.
    equivalent_sources: tuple[SourceReference, ...]


@dataclass(frozen=True)
class Citation:
    snapshot_id: str
    evidence: Evidence
    quote_origin: str = field(default="program_resolved_from_retrieval_snapshot", init=False)
    semantic_review: str = field(default="pending", init=False)

    @property
    def supporting_quote(self) -> str:
        return self.evidence.text
