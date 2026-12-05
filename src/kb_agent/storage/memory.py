"""Snapshot already-parsed, authorized records; never open source paths or URLs."""

import json
from copy import deepcopy

from kb_agent.domain.evidence import SourceReference
from kb_agent.retrieval.interfaces import RetrievalError


def snapshot_records(records: list[dict]) -> list[dict]:
    try:
        if type(records) is not list:
            raise ValueError
        # JSON roundtrip detaches every nested field; no live caller-owned metadata.
        snapshot = json.loads(json.dumps(records, ensure_ascii=False, allow_nan=False))
        positions = set()
        for record in snapshot:
            if type(record) is not dict or any(
                type(record.get(k)) is not str or not record[k].strip()
                for k in ("source_id", "location", "text")
            ):
                raise ValueError
            if type(record.get("source", "")) is not str:
                raise ValueError
            key = record["source_id"], record["location"]
            if key in positions:
                raise ValueError
            positions.add(key)
            prefix = record.get("context_prefix", "")
            if (
                type(prefix) is not str
                or not record["text"].startswith(prefix)
                or not record["text"][len(prefix) :].strip()
            ):
                raise ValueError
            SourceReference.from_record(record)
        return snapshot
    except (TypeError, ValueError, UnicodeError, RecursionError, OverflowError):
        raise RetrievalError("REPOSITORY_INVALID") from None


class MemoryRepository:
    def __init__(self, records: list[dict], chunks: list[dict]):
        rows = snapshot_records(records)
        self._records = {(r["source_id"], r["location"]): r for r in rows}
        self._chunks = {}
        try:
            if type(chunks) is not list:
                raise ValueError
            seen, covered = set(), set()
            for chunk in deepcopy(chunks):
                if (
                    type(chunk) is not dict
                    or set(chunk) != {"id", "text", "metadata"}
                    or type(chunk["id"]) is not str
                    or not chunk["id"]
                    or chunk["id"] in self._chunks
                    or type(chunk["text"]) is not str
                    or type(chunk["metadata"]) is not dict
                ):
                    raise ValueError
                meta = chunk["metadata"]
                position = meta["source_id"], meta["location"]
                row = self._records[position]
                ordinal = meta["chunk"]
                identity = (*position, ordinal)
                if type(ordinal) is not int or ordinal < 1 or identity in seen:
                    raise ValueError
                canonical = {k: v for k, v in row.items() if k not in {"text", "context_prefix"}}
                canonical["chunk"] = ordinal
                prefix = row.get("context_prefix", "")
                body = chunk["text"][len(prefix) :]
                if (
                    meta != canonical
                    or not chunk["text"].startswith(prefix)
                    or not body.strip()
                    or body not in row["text"][len(prefix) :]
                ):
                    raise ValueError
                self._chunks[chunk["id"]] = chunk
                seen.add(identity)
                covered.add(position)
            if covered != set(self._records):
                raise ValueError
        except (KeyError, TypeError, ValueError, RecursionError):
            raise RetrievalError("REPOSITORY_INVALID") from None

    def records(self) -> list[dict]:
        return deepcopy(list(self._records.values()))

    def chunks(self) -> list[dict]:
        return deepcopy(list(self._chunks.values()))

    def get_record(self, source_id: str, location: str) -> dict:
        try:
            return deepcopy(self._records[(source_id, location)])
        except (KeyError, TypeError):
            raise RetrievalError("RECORD_NOT_FOUND") from None

    def get_chunk(self, chunk_id: str) -> dict:
        try:
            return deepcopy(self._chunks[chunk_id])
        except (KeyError, TypeError):
            raise RetrievalError("CHUNK_NOT_FOUND") from None
