"""Publish parsed content atomically; materialize immutable retrieval snapshots.

No source file is opened here. Importers validate paths before parsing/hashing.
This module does not create embeddings or publish a vector/keyword index.
"""

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from kb_agent.domain.corpus import Chunk, Position
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.storage.database import StorageError, transaction
from kb_agent.storage.memory import MemoryRepository

# Provenance is owned by the catalog, never copied from parser-supplied paths.
PROVENANCE = {
    "source_id",
    "source",
    "source_path",
    "doc_id",
    "document_revision",
    "position_id",
    "parser_version",
    "chunker_version",
    "embedding_version",
    "archive_path",
    "archive_member",
    "archive_version",
}
MAX_SQLITE_INTEGER = (1 << 63) - 1


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _content_digest(positions, chunks):
    return _digest(
        {"positions": [asdict(p) for p in positions], "chunks": [asdict(c) for c in chunks]}
    )


def _prepare(doc_id, revision, records, chunks, token_counts):
    try:
        validated = MemoryRepository(records, chunks)
        rows, pieces = validated.records(), validated.chunks()
        if not rows or len({r["source_id"] for r in rows}) != 1:
            raise ValueError
        if any(r.get("source_type", "local") != "local" for r in rows):
            raise ValueError
        if token_counts is not None and (
            type(token_counts) is not dict
            or set(token_counts) != {c["id"] for c in pieces}
            or any(
                type(n) is not int or not 1 <= n <= MAX_SQLITE_INTEGER
                for n in token_counts.values()
            )
        ):
            raise ValueError
        by_location = defaultdict(list)
        for piece in pieces:
            by_location[piece["metadata"]["location"]].append(piece)
        positions, stored_chunks = [], []
        for ordinal, record in enumerate(rows, 1):
            position_id = "p_" + _digest([doc_id, revision, record["location"]])
            metadata = {
                k: v
                for k, v in record.items()
                if k not in PROVENANCE | {"text", "context_prefix", "location"}
            }
            # Explicit local provenance avoids two equivalent input encodings.
            metadata["source_type"] = "local"
            positions.append(
                Position(
                    position_id,
                    doc_id,
                    revision,
                    ordinal,
                    record["location"],
                    record["text"],
                    record.get("context_prefix", ""),
                    _json(metadata),
                )
            )
            for chunk in sorted(
                by_location[record["location"]],
                key=lambda c: c["metadata"]["chunk"],
            ):
                chunk_ordinal = chunk["metadata"]["chunk"]
                if chunk_ordinal > MAX_SQLITE_INTEGER:
                    raise ValueError
                stored_chunks.append(
                    Chunk(
                        "c_" + _digest([position_id, chunk_ordinal]),
                        position_id,
                        chunk_ordinal,
                        chunk["text"],
                        None if token_counts is None else token_counts[chunk["id"]],
                    )
                )
        return positions, stored_chunks, _content_digest(positions, stored_chunks)
    except (
        RetrievalError,
        KeyError,
        TypeError,
        ValueError,
        UnicodeError,
        RecursionError,
        OverflowError,
    ):
        raise StorageError("DOCUMENT_CONTENT_INVALID") from None


def publish_content(catalog, doc_id, *, expected_revision, records, chunks, token_counts=None):
    """Seal one complete version. Identical retries reuse the seal; edits conflict.

    Parser IDs are only used to validate the input. Persisted IDs are derived
    from doc_id/revision/location/ordinal, independent of input paths and UUIDs.
    """
    if type(expected_revision) is not int or expected_revision < 1:
        raise StorageError("STORAGE_VALUE_INVALID")
    connection = catalog._connection
    with transaction(connection):
        document = catalog.document(doc_id)
        if document.deleted:
            raise StorageError("DOCUMENT_DELETED")
        if document.current_revision != expected_revision:
            raise StorageError("DOCUMENT_VERSION_CONFLICT")
        positions, pieces, digest = _prepare(
            doc_id, expected_revision, records, chunks, token_counts
        )
        previous = connection.execute(
            "SELECT content_digest FROM version_contents WHERE doc_id = ? AND revision = ?",
            (doc_id, expected_revision),
        ).fetchone()
        if previous is not None and previous[0] != digest:
            raise StorageError("DOCUMENT_CONTENT_CONFLICT")
        if previous is None:
            connection.execute(
                "INSERT INTO version_contents VALUES (?, ?, ?)", (doc_id, expected_revision, digest)
            )
            connection.executemany(
                "INSERT INTO positions VALUES (:position_id, :doc_id, :revision, :ordinal, "
                ":location, :text, :context_prefix, :metadata_json)",
                [asdict(p) for p in positions],
            )
            connection.executemany(
                "INSERT INTO chunks VALUES (:chunk_id, :position_id, :ordinal, :text, :token_count)",
                [asdict(c) for c in pieces],
            )
        connection.execute(
            "UPDATE documents SET processing_state = 'succeeded', error_code = NULL WHERE doc_id = ?",
            (doc_id,),
        )
        return digest


class SnapshotRepository(MemoryRepository):
    """Detached corpus read once from SQLite; returned values are deep copies.

    A corpus_id identifies these records/provenance, NOT a RetrievalResult's
    per-query evidence snapshot_id. Open a new repository to observe changes.
    Revocation affects new snapshots, not already-returned immutable handles.
    """

    def __init__(self, records, chunks, corpus_id):
        super().__init__(records, chunks)
        self._corpus_id = corpus_id

    @property
    def corpus_id(self):
        return self._corpus_id


def _read_content(connection, doc_id, revision):
    positions = [
        Position(**dict(row))
        for row in connection.execute(
            "SELECT * FROM positions WHERE doc_id = ? AND revision = ? ORDER BY ordinal",
            (doc_id, revision),
        )
    ]
    chunks = [
        Chunk(**dict(row))
        for row in connection.execute(
            "SELECT c.* FROM chunks c JOIN positions p ON c.position_id = p.position_id "
            "WHERE p.doc_id = ? AND p.revision = ? ORDER BY p.ordinal, c.ordinal",
            (doc_id, revision),
        )
    ]
    return positions, chunks


def read_descriptor(catalog):
    """Current corpus identity and paths, without reading stored/source text."""
    with transaction(catalog._connection, write=False):
        documents = [
            dict(row)
            for row in catalog._connection.execute(
                "SELECT d.doc_id, d.current_revision, d.relative_path, s.root_path, "
                "v.parser_version, v.chunker_version, v.embedding_version, c.content_digest, "
                "a.version_json AS archive_version "
                "FROM documents d JOIN sources s ON s.source_id = d.source_id "
                "JOIN document_versions v ON v.doc_id = d.doc_id AND v.revision = d.current_revision "
                "JOIN version_contents c ON c.doc_id = v.doc_id AND c.revision = v.revision "
                "LEFT JOIN archive_sources a ON a.source_id=s.source_id "
                "LEFT JOIN archive_members m ON m.doc_id=d.doc_id "
                "WHERE d.deleted=0 AND d.processing_state = 'succeeded' "
                "AND coalesce(m.active,1)=1 "
                "ORDER BY d.doc_id"
            )
        ]
        # Preserve pre-migration corpus IDs for ordinary files and their existing indexes.
        for document in documents:
            if document["archive_version"] is None:
                document.pop("archive_version")
        return dict(corpus_id="corpus_" + _digest(documents), documents=documents)


def read_snapshot(catalog, *, excluding=frozenset()):
    """Read eligible current versions in ONE read transaction, then release it.

    Pending/failed/deleted or unsealed current versions are omitted; never
    fall back silently to earlier versions. No long-lived SQLite lock remains.
    """
    records, chunks, identities = [], [], []
    connection = catalog._connection
    try:
        with transaction(connection, write=False):
            documents = read_descriptor(catalog)["documents"]
            for document in documents:
                doc_id, revision = document["doc_id"], document["current_revision"]
                if (doc_id, revision) in excluding:
                    continue
                positions, pieces = _read_content(connection, doc_id, revision)
                if (
                    not positions
                    or _content_digest(positions, pieces) != document["content_digest"]
                ):
                    raise StorageError("DOCUMENT_CONTENT_INVALID")
                identities.append(dict(document))
                by_position = {}
                for position in positions:
                    record = {
                        **json.loads(position.metadata_json),
                        "source_id": doc_id,
                        "doc_id": doc_id,
                        "document_revision": revision,
                        "position_id": position.position_id,
                        "source": document["relative_path"],
                        "source_path": str(Path(document["root_path"]) / document["relative_path"]),
                        "location": position.location,
                        "text": position.text,
                        "parser_version": document["parser_version"],
                        "chunker_version": document["chunker_version"],
                        "embedding_version": document["embedding_version"],
                    }
                    if position.context_prefix:
                        record["context_prefix"] = position.context_prefix
                    if document.get("archive_version") is not None:
                        record.update(
                            source=f"{Path(document['root_path']).name} → {document['relative_path']}",
                            archive_path=document["root_path"],
                            archive_member=document["relative_path"],
                            archive_version=json.loads(document["archive_version"]),
                        )
                    records.append(record)
                    by_position[position.position_id] = record
                for piece in pieces:
                    record = by_position[piece.position_id]
                    metadata = {
                        k: v for k, v in record.items() if k not in {"text", "context_prefix"}
                    }
                    metadata["chunk"] = piece.ordinal
                    chunks.append({"id": piece.chunk_id, "text": piece.text, "metadata": metadata})
            return SnapshotRepository(records, chunks, "corpus_" + _digest(identities))
    except (
        RetrievalError,
        KeyError,
        TypeError,
        ValueError,
        UnicodeError,
        RecursionError,
        OverflowError,
    ) as exc:
        if isinstance(exc, StorageError):
            raise
        raise StorageError("DOCUMENT_CONTENT_INVALID") from None


def read_position_metadata(catalog):
    """Each current version's position metadata, without text, in ONE read transaction.

    For catalogs of what a library holds (#41): records carry doc_id, the document's
    relative path as ``source`` and their stored metadata; never text or chunks.
    """
    connection = catalog._connection
    try:
        with transaction(connection, write=False):
            records = []
            for document in read_descriptor(catalog)["documents"]:
                for (metadata,) in connection.execute(
                    "SELECT metadata_json FROM positions WHERE doc_id = ? AND revision = ? "
                    "ORDER BY ordinal",
                    (document["doc_id"], document["current_revision"]),
                ):
                    records.append(
                        {
                            **json.loads(metadata),
                            "doc_id": document["doc_id"],
                            "source": document["relative_path"],
                        }
                    )
            return records
    except (KeyError, TypeError, ValueError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, StorageError):
            raise
        raise StorageError("DOCUMENT_CONTENT_INVALID") from None
