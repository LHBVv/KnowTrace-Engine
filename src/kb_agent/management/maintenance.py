"""Ordinary maintenance operations with durable task results."""

import json
from contextlib import ExitStack

from kb_agent.ingestion import document_metadata
from kb_agent.retrieval.embedding import create_embedding
from kb_agent.retrieval.index_store import IndexStore, create_index_store
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.corpus import read_snapshot
from kb_agent.storage.database import StorageError, transaction
from kb_agent.storage.import_jobs import import_lock
from kb_agent.storage.maintenance import (
    delete_documents,
    delete_ids,
    duplicate_candidates,
    job_state,
    remove_revision_content,
)


def _checkpoint(check):
    if check is not None:
        check()


class _PublishedVectors:
    """Supply cache misses from the previous published generation without a model call."""

    def __init__(self, fingerprint, indexes, previous, stack):
        self.fingerprint = fingerprint
        self.indexes, self.previous, self.stack = indexes, previous, stack
        self.source = None
        self.ids_by_text = {}

    def encode_documents(self, texts):
        if self.source is None:
            self.source = self.stack.enter_context(self.indexes.open(self.previous, self))
            self.ids_by_text = {row["text"]: row["id"] for row in self.previous.chunks()}
        return self.source.stored_vectors([self.ids_by_text[text] for text in texts])


def remove_import_revisions(catalog, settings, revisions):
    if not revisions:
        return
    # All retrieval paths inspect the current catalog under the same OS lock. Publish the
    # surviving keyword and vector generation first; only the SQL commit makes it visible.
    with catalog.read_transaction():
        visible = {
            (doc["doc_id"], doc["current_revision"])
            for doc in catalog.corpus_descriptor()["documents"]
        }
        affected = bool(revisions & visible)
        if affected:
            previous = catalog.snapshot()
            remaining = read_snapshot(catalog, excluding=revisions)
    # Index publication owns its own writer transaction (including the PostgreSQL
    # per-library advisory lock). Do not nest it inside the catalog write transaction.
    if affected and remaining.records():
        indexes = create_index_store(settings)
        with ExitStack() as stack:
            vectors = _PublishedVectors(
                create_embedding(settings).fingerprint, indexes, previous, stack
            )
            with indexes.build(
                remaining, vectors, reuse=True, preserve_corpus_id=previous.corpus_id
            ):
                pass
    with transaction(catalog._connection):
        remove_revision_content(catalog, revisions)
        if affected and catalog.corpus_descriptor()["corpus_id"] != remaining.corpus_id:
            raise StorageError("DOCUMENT_VERSION_CONFLICT")


def rebuild(
    catalog,
    settings,
    *,
    migrate=False,
    embedder=None,
    indexes: IndexStore | None = None,
    reuse=False,
    check=None,
):
    _checkpoint(check)
    embedder = embedder if embedder is not None else create_embedding(settings)
    indexes = indexes if indexes is not None else create_index_store(settings)
    _checkpoint(check)
    progress = getattr(indexes, "progress", lambda *args: None)

    def checked_progress(*args):
        _checkpoint(check)
        progress(*args)
        _checkpoint(check)

    indexes.progress = checked_progress
    try:
        repository = catalog.snapshot()
        if migrate:
            grouped = {}
            for record in repository.records():
                grouped.setdefault(record["doc_id"], []).append(record)
            with transaction(catalog._connection):
                for doc_id, records in grouped.items():
                    _checkpoint(check)
                    old = catalog.versions(doc_id)[-1]
                    records = document_metadata.annotate(records)
                    chunks = embedder.chunk_records(records)
                    _checkpoint(check)
                    doc = catalog.record_version(
                        doc_id,
                        old.content_sha256,
                        parser_version=old.parser_version,
                        chunker_version=embedder.fingerprint["chunking"],
                        embedding_version=embedder.fingerprint["sha256"],
                        expected_revision=old.revision,
                    )
                    catalog.publish_content(
                        doc_id,
                        expected_revision=doc.current_revision,
                        records=records,
                        chunks=chunks,
                    )
                    # Same parse, new chunking: what the parse skipped is unchanged.
                    catalog._connection.execute(
                        "INSERT INTO version_skips SELECT doc_id, ?, counts_json FROM version_skips "
                        "WHERE doc_id=? AND revision=?",
                        (doc.current_revision, doc_id, old.revision),
                    )
                repository = catalog.snapshot()
                # A new generation, but not a repair: sealed vectors of the same fingerprint
                # and text, such as those an interrupted migrate committed, are reused (#77).
                with indexes.build(repository, embedder, rebuild=True, reuse=True):
                    pass
                _checkpoint(check)
        else:
            with indexes.build(repository, embedder, rebuild=True, reuse=reuse):
                pass
        _checkpoint(check)
    finally:
        indexes.progress = progress
    return {"documents": len(catalog.corpus_descriptor()["documents"]), "index_ready": True}


def execute(catalog, settings, action, params, *, check=None):
    _checkpoint(check)
    if action == "delete_run":
        from kb_agent.storage.run_artifacts import delete_run

        result = delete_run(catalog, settings.data_dir, params["run_id"])
        _checkpoint(check)
        return result
    if action == "delete":
        identifiers = delete_ids(params)
        embedder = create_embedding(settings)
        _checkpoint(check)
        delete_documents(catalog, identifiers, settings.data_dir, fingerprint=embedder.fingerprint)
        _checkpoint(check)
        result = rebuild(catalog, settings, embedder=embedder, reuse=True, check=check)
        return {**result, "removed_count": len(identifiers)}
    if action in {"rebuild", "migrate"}:
        return rebuild(catalog, settings, migrate=action == "migrate", check=check)
    if action == "duplicates":
        result = duplicate_candidates(catalog, settings)
        _checkpoint(check)
        return result
    raise StorageError("MAINTENANCE_REQUEST_INVALID")


def run(settings, job_id, *, check=None):
    with import_lock(settings.data_dir):
        with Catalog(settings.data_dir) as catalog:
            row = catalog._connection.execute(
                "SELECT * FROM maintenance_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if row is None:
                raise StorageError("MAINTENANCE_NOT_FOUND")
            row = dict(row)
            if row["state"] == "succeeded":
                return
            job_state(catalog, job_id, state="running", phase=row["action"])
        try:
            _checkpoint(check)
            params = json.loads(row["params_json"])
            with Catalog(settings.data_dir) as catalog:
                result = execute(catalog, settings, row["action"], params, check=check)
            _checkpoint(check)
            with Catalog(settings.data_dir) as catalog:
                job_state(catalog, job_id, state="succeeded", result=result)
        except Exception as exc:
            code = getattr(exc, "code", "MAINTENANCE_FAILED")
            with Catalog(settings.data_dir) as catalog:
                job_state(catalog, job_id, state="failed", code=code)
