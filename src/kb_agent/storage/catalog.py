"""Local catalog and parsed-content entrypoints; never scan or open source files."""

import re
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from kb_agent.config import local_path
from kb_agent.domain.catalog import (
    PROCESSING_STATES,
    Document,
    DocumentVersion,
    Source,
)
from kb_agent.storage.database import (
    StorageError,
    open_database,
    schema_version,
    storage_errors,
    transaction,
)


def _relative_path(value):
    if type(value) is not str or not value.strip():
        raise StorageError("STORAGE_VALUE_INVALID")
    value = value.replace("\\", "/")
    parts = value.split("/")
    path = PureWindowsPath(value)
    if (
        path.anchor
        or any(p in {"", ".", ".."} or p.endswith((" ", ".")) for p in parts)
        or any(PureWindowsPath(p).is_reserved() for p in parts)
        or any(ord(c) < 32 or c in '<>:"|?*' for c in value)
    ):
        raise StorageError("STORAGE_VALUE_INVALID")
    return value


def _root_path(value):
    # Lexical validation only: source paths need not exist and are never opened.
    try:
        return str(local_path(value, Path.cwd()))
    except (TypeError, ValueError):
        raise StorageError("STORAGE_VALUE_INVALID") from None


def _token(value):
    if type(value) is not str or not value.strip() or len(value) > 256:
        raise StorageError("STORAGE_VALUE_INVALID")
    return value


def _path_key(value):
    # Conservative, non-expanding case mapping. Full Unicode casefold would
    # collapse distinct Windows filenames such as 'straße' and 'strasse'.
    # Do not normalize accents, compatibility characters or the source spelling.
    return "".join(upper if len(upper := char.upper()) == 1 else char for char in value)


class Catalog:
    """One local catalog connection; use one handle per thread and close it.

    Management reads are live metadata. snapshot() returns a separate immutable
    Repository, detached from both this connection and subsequent catalog edits.
    """

    def __init__(self, data_dir, *, initialize=False):
        self._connection = open_database(data_dir, initialize=initialize)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._connection.close()

    @contextmanager
    def read_transaction(self):
        """Group related reads; nested calls retain transaction savepoint semantics."""
        with transaction(self._connection, write=False):
            yield self

    @storage_errors
    def source(self, source_id):
        row = self._connection.execute(
            "SELECT source_id, root_path, source_type FROM sources WHERE source_id = ?",
            (_token(source_id),),
        ).fetchone()
        if row is None:
            raise StorageError("SOURCE_NOT_FOUND")
        return Source(**dict(row))

    @storage_errors
    def document(self, doc_id):
        row = self._connection.execute(
            "SELECT doc_id, source_id, relative_path, authorization, processing_state, "
            "current_revision, error_code, deleted FROM documents WHERE doc_id = ?",
            (_token(doc_id),),
        ).fetchone()
        if row is None:
            raise StorageError("DOCUMENT_NOT_FOUND")
        return Document(**dict(row))

    @storage_errors
    def archive_member_inactive(self, doc_id):
        """Whether an existing archive membership is outside the current generation."""
        return (
            self._connection.execute(
                "SELECT 1 FROM archive_members WHERE doc_id=? AND active=0",
                (_token(doc_id),),
            ).fetchone()
            is not None
        )

    @storage_errors
    def run_conversation_deleted(self, run_id):
        """Check conversation tombstones; legacy runs without an ID have no membership."""
        if run_id is None:
            return False
        return (
            self._connection.execute(
                "SELECT 1 FROM conversation_turns t "
                "JOIN conversations c ON c.conversation_id=t.conversation_id "
                "WHERE t.run_id=? AND c.deleted=1",
                (_token(run_id),),
            ).fetchone()
            is not None
        )

    @storage_errors
    def documents_by_path(self):
        """Lexical source identities; never inspect originals or merge ambiguous rows."""
        result = {}
        for row in self._connection.execute(
            "SELECT d.doc_id, d.authorization, d.deleted, s.root_path, d.relative_path "
            "FROM documents d JOIN sources s ON s.source_id=d.source_id"
        ):
            key = _path_key(str(Path(row["root_path"]) / row["relative_path"]))
            result.setdefault(key, []).append(dict(row))
        return result

    @storage_errors
    def versions(self, doc_id):
        self.document(doc_id)
        return tuple(
            DocumentVersion(**dict(row))
            for row in self._connection.execute(
                "SELECT * FROM document_versions WHERE doc_id = ? ORDER BY revision", (doc_id,)
            )
        )

    def register_source(self, root_path):
        root = _root_path(root_path)
        with transaction(self._connection):
            self._connection.execute(
                "INSERT INTO sources (source_id, root_path, root_key) VALUES (?, ?, ?) "
                "ON CONFLICT (root_key) DO NOTHING",
                (uuid4().hex, root, _path_key(root)),
            )
            row = self._connection.execute(
                "SELECT source_id FROM sources WHERE root_key = ?", (_path_key(root),)
            ).fetchone()
            return self.source(row[0])

    def relocate_source(self, source_id, root_path):
        root = _root_path(root_path)
        with transaction(self._connection):
            self.source(source_id)
            self._connection.execute(
                "UPDATE sources SET root_path = ?, root_key = ? WHERE source_id = ?",
                (root, _path_key(root), source_id),
            )
            return self.source(source_id)

    def register_document(self, source_id, relative_path):
        """Idempotent path registration, ready for processing.

        Re-registration never resets processing results.
        Identical content at different paths is not implicitly merged.
        """
        relative = _relative_path(relative_path)
        with transaction(self._connection):
            self.source(source_id)
            self._connection.execute(
                "INSERT INTO documents (doc_id, source_id, relative_path, path_key) "
                "VALUES (?, ?, ?, ?) ON CONFLICT (source_id, path_key) DO NOTHING",
                (uuid4().hex, source_id, relative, _path_key(relative)),
            )
            row = self._connection.execute(
                "SELECT doc_id FROM documents WHERE source_id = ? AND path_key = ?",
                (source_id, _path_key(relative)),
            ).fetchone()
            return self.document(row[0])

    def rename_document(self, doc_id, relative_path):
        """Explicit identity-preserving rename; discovery belongs to the importer."""
        relative = _relative_path(relative_path)
        with transaction(self._connection):
            self.document(doc_id)
            self._connection.execute(
                "UPDATE documents SET relative_path = ?, path_key = ? WHERE doc_id = ?",
                (relative, _path_key(relative), doc_id),
            )
            return self.document(doc_id)

    def record_version(
        self,
        doc_id,
        content_sha256,
        *,
        parser_version,
        chunker_version,
        embedding_version,
        expected_revision=None,
    ):
        """Accept a caller-supplied hash and fingerprints; never read a document.

        The importer validates source paths before reading or hashing files.
        Only the current identical version is a no-op; reverting content creates
        a new revision too. Changed pipeline fingerprints require reprocessing.
        """
        if type(content_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}", content_sha256):
            raise StorageError("STORAGE_VALUE_INVALID")
        values = (
            content_sha256,
            _token(parser_version),
            _token(chunker_version),
            _token(embedding_version),
        )
        if expected_revision is not None and (
            type(expected_revision) is not int or expected_revision < 0
        ):
            raise StorageError("STORAGE_VALUE_INVALID")
        with transaction(self._connection):
            document = self.document(doc_id)
            if expected_revision is not None and document.current_revision != expected_revision:
                raise StorageError("DOCUMENT_VERSION_CONFLICT")
            if document.deleted:
                raise StorageError("DOCUMENT_DELETED")
            previous = self._connection.execute(
                "SELECT content_sha256, parser_version, chunker_version, embedding_version "
                "FROM document_versions WHERE doc_id = ? AND revision = ?",
                (doc_id, document.current_revision),
            ).fetchone()
            if previous is not None and tuple(previous) == values:
                return document
            revision = document.current_revision + 1
            self._connection.execute(
                "INSERT INTO document_versions VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, revision, *values),
            )
            self._connection.execute(
                "UPDATE documents SET current_revision = ?, processing_state = 'pending', "
                "error_code = NULL WHERE doc_id = ?",
                (revision, doc_id),
            )
            return self.document(doc_id)

    def set_processing_state(self, doc_id, state, *, expected_revision, error_code=None):
        if (
            type(state) is not str
            or state not in PROCESSING_STATES
            or type(expected_revision) is not int
            or expected_revision < 0
            or (
                error_code is not None
                and (
                    type(error_code) is not str
                    or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", error_code)
                )
            )
            or (state in {"retryable_failed", "permanent_failed"} and error_code is None)
            or (state in {"pending", "succeeded"} and error_code is not None)
        ):
            raise StorageError("STORAGE_VALUE_INVALID")
        with transaction(self._connection):
            document = self.document(doc_id)
            if document.current_revision != expected_revision:
                raise StorageError("DOCUMENT_VERSION_CONFLICT")
            if state != "skipped" and document.deleted:
                raise StorageError("DOCUMENT_DELETED")
            if state == "succeeded" and not expected_revision:
                raise StorageError("DOCUMENT_VERSION_REQUIRED")
            self._connection.execute(
                "UPDATE documents SET processing_state = ?, error_code = ? WHERE doc_id = ?",
                (state, error_code, doc_id),
            )
            return self.document(doc_id)

    def summary(self):
        # Only anonymous counts; no paths, source names, hashes or content.
        with transaction(self._connection):
            return {
                "schema_version": schema_version(self._connection),
                **{
                    table: self._connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                    for table in (
                        "sources",
                        "documents",
                        "document_versions",
                        "positions",
                        "chunks",
                    )
                },
            }

    def publish_content(self, doc_id, *, expected_revision, records, chunks, token_counts=None):
        from kb_agent.storage.corpus import publish_content

        return publish_content(
            self,
            doc_id,
            expected_revision=expected_revision,
            records=records,
            chunks=chunks,
            token_counts=token_counts,
        )

    def snapshot(self):
        from kb_agent.storage.corpus import read_snapshot

        return read_snapshot(self)

    def corpus_descriptor(self):
        from kb_agent.storage.corpus import read_descriptor

        return read_descriptor(self)
