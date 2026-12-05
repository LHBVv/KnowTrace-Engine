"""Recheck library identity, deletion and path safety at answer-read boundaries."""

from pathlib import Path

from kb_agent.ingestion.paths import checked_source
from kb_agent.retrieval.library import LibraryQueryError, require_current_corpus
from kb_agent.storage.interfaces import create_corpus_catalog


class LibraryAccess:
    def __init__(self, settings, *, catalog_factory=None):
        self.settings = settings
        self.catalog_factory = create_corpus_catalog if catalog_factory is None else catalog_factory

    def current(self, corpus_id):
        require_current_corpus(self.settings, corpus_id, catalog_factory=self.catalog_factory)

    def needs_review(self, run):
        if run.get("corpus") != "library":
            return False
        with self.catalog_factory(self.settings) as catalog, catalog.read_transaction():
            for item in run.get("sent_catalog", []):
                for meta in (item["metadata"], *item["equivalent_sources"]):
                    doc = catalog.document(meta["source_id"])
                    source = catalog.source(doc.source_id)
                    if (
                        doc.deleted
                        or doc.current_revision != meta.get("document_revision")
                        or str(Path(source.root_path) / doc.relative_path) != meta["source_path"]
                    ):
                        return True
                    if catalog.archive_member_inactive(doc.doc_id):
                        return True
        return False

    def citation_review(self, run):
        """Per-evidence read state of a frozen run: (removed, IDs needing review).

        ``removed`` is true when any sent source document is deleted or gone; a new
        revision, a moved file or an inactive archive member marks only the evidence
        that came from it. Frozen text is never re-read here.
        """
        review = set()
        if run.get("corpus") != "library":
            return False, review
        with self.catalog_factory(self.settings) as catalog, catalog.read_transaction():
            for item in run.get("sent_catalog", []):
                for meta in (item["metadata"], *item["equivalent_sources"]):
                    try:
                        doc = catalog.document(meta["source_id"])
                        source = catalog.source(doc.source_id)
                    except Exception:
                        return True, review
                    if doc.deleted:
                        return True, review
                    if (
                        doc.current_revision != meta.get("document_revision")
                        or str(Path(source.root_path) / doc.relative_path) != meta["source_path"]
                        or catalog.archive_member_inactive(doc.doc_id)
                    ):
                        review.add(item["id"])
        return False, review

    def historical(self, run):
        if run.get("corpus") != "library":
            return
        try:
            ids, paths = set(), set()
            for item in run.get("sent_catalog", []):
                for meta in (item["metadata"], *item["equivalent_sources"]):
                    ids.add(meta["source_id"])
                    path = Path(meta["source_path"])
                    if not path.is_absolute():
                        raise ValueError
                    paths.add(path)
                    if meta.get("archive_path"):
                        paths.add(Path(meta["archive_path"]))
            with (
                self.catalog_factory(self.settings) as catalog,
                catalog.read_transaction(),
            ):
                # Conversation tombstones revoke all associated runs even if
                # writing an individual run marker failed during batch deletion.
                if catalog.run_conversation_deleted(run.get("request_id")):
                    raise ValueError
                # Frozen and current paths retain link/secret-file protections.
                for path in paths:
                    checked_source(path)
                for doc_id in ids:
                    doc = catalog.document(doc_id)
                    if doc.deleted:
                        raise ValueError
                    source = catalog.source(doc.source_id)
                    checked_source(Path(source.root_path) / doc.relative_path)
        except Exception:
            raise LibraryQueryError("LIBRARY_ACCESS_BLOCKED") from None
