"""Public metadata reads shared by fixed retrieval, Agent and saved answers."""

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot

from kb_agent.config import LocalSettings
from kb_agent.qa import library_access
from kb_agent.retrieval import library
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.conversations import ConversationStore


class ReadCatalog:
    """Expose the port without a raw connection; require grouped reads."""

    def __init__(self, path, events):
        self._catalog = Catalog(path)
        self.events, self.active = events, False
        assert not hasattr(self, "_connection")

    def __enter__(self):
        return self

    def close(self):
        assert not self.active
        self._catalog.close()
        self.events.append("close")

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def read_transaction(self):
        with self._catalog.read_transaction():
            self.active = True
            self.events.append("enter")
            try:
                yield self
            finally:
                self.active = False
                self.events.append("exit")

    def corpus_descriptor(self):
        assert self.active
        return self._catalog.corpus_descriptor()

    def snapshot(self):
        assert self.active
        return self._catalog.snapshot()

    def document(self, doc_id):
        assert self.active
        return self._catalog.document(doc_id)

    def source(self, source_id):
        assert self.active
        return self._catalog.source(source_id)

    def archive_member_inactive(self, doc_id):
        assert self.active
        return self._catalog.archive_member_inactive(doc_id)

    def run_conversation_deleted(self, run_id):
        assert self.active
        return self._catalog.run_conversation_deleted(run_id)


class ReadFactory:
    def __init__(self):
        self.events, self.calls = [], []

    def __bool__(self):
        return False

    def __call__(self, settings):
        self.calls.append(settings)
        return ReadCatalog(settings.data_dir, self.events)


@pytest.mark.parametrize("explicit", [False, True])
def test_fixed_agent_and_answer_reads_share_public_ports(tmp_path, monkeypatch, explicit):
    config = LocalSettings(data_dir=tmp_path, rerank_enabled=False)
    encoder = SyntheticEmbedding()
    repository = make_snapshot(tmp_path, encoder)
    store = IndexStore(tmp_path, client_factory=FakeFactory())
    with store.build(repository, encoder):
        pass
    document_calls, index_calls = encoder.document_calls, []
    read_factory = ReadFactory()

    def index_factory(settings):
        index_calls.append(settings)
        return store

    def unexpected_default(_):
        pytest.fail("Explicit falsey catalog factory was replaced")

    default = unexpected_default if explicit else read_factory
    monkeypatch.setattr(library, "create_index_store", index_factory)
    monkeypatch.setattr(library, "create_corpus_catalog", default)
    monkeypatch.setattr(library_access, "create_corpus_catalog", default)
    options = {"catalog_factory": read_factory} if explicit else {}
    with library.LibraryRetriever(config, embedder=encoder, **options) as reader:
        assert reader.status["state"] == "ready"
        result = reader.retrieve("AX-17")
        evidence = result.evidence[0]
        citation = result.citation(evidence.evidence_id, snapshot_id=result.snapshot_id)
        assert citation.supporting_quote == repository.get_chunk(evidence.chunk_id)["text"]
        library.require_current_corpus(config, repository.corpus_id, **options)
        session = reader.tool_session()
        try:
            session.check_current()
        finally:
            session.close()

    access = library_access.LibraryAccess(config, **options)
    run = {"corpus": "library", "sent_catalog": result.catalog()}
    access.current(repository.corpus_id)
    access.historical(run)
    assert access.needs_review(run) is False
    assert index_calls == [config] and encoder.document_calls == document_calls
    assert read_factory.calls and all(item is config for item in read_factory.calls)
    assert read_factory.events.count("enter") == read_factory.events.count("exit")
    assert read_factory.events.count("enter") == read_factory.events.count("close")


def test_falsey_explicit_index_skips_default_factory(tmp_path, monkeypatch):
    class FalseyStore:
        def __bool__(self):
            return False

    config, store = LocalSettings(data_dir=tmp_path), FalseyStore()
    monkeypatch.setattr(library, "create_index_store", lambda _: pytest.fail("injected store"))
    reader = library.LibraryRetriever(config, embedder=SyntheticEmbedding(), indexes=store)
    assert reader.indexes is store


@pytest.mark.parametrize("change", ["revision", "rename", "inactive", "deleted", "conversation"])
def test_public_catalog_history_keeps_review_and_deletion_rules(tmp_path, change):
    settings, encoder = LocalSettings(data_dir=tmp_path), SyntheticEmbedding()
    repository = make_snapshot(tmp_path, encoder)
    meta = repository.records()[0]
    run = {
        "corpus": "library",
        "request_id": "a" * 32,
        "sent_catalog": [{"metadata": meta, "equivalent_sources": []}],
    }
    factory = ReadFactory()
    access = library_access.LibraryAccess(settings, catalog_factory=factory)
    access.historical(run)
    assert not access.needs_review(run)
    if change == "conversation":
        with ConversationStore(tmp_path) as store:
            conversation = store.create("self-authored history")
            assert store.append(
                conversation["conversation_id"], generation=0, revision=0, run_id=run["request_id"]
            )
            store.delete(conversation["conversation_id"], 0)
    else:
        with Catalog(tmp_path) as catalog:
            if change == "revision":
                catalog.record_version(
                    meta["doc_id"],
                    "b" * 64,
                    parser_version="synthetic-v1",
                    chunker_version=encoder.fingerprint["chunking"],
                    embedding_version=encoder.fingerprint["sha256"],
                )
            elif change == "rename":
                catalog.rename_document(meta["doc_id"], "renamed.txt")
            elif change == "inactive":
                catalog._connection.execute(
                    "INSERT INTO archive_members VALUES (?,0)", (meta["doc_id"],)
                )
            else:
                catalog._connection.execute(
                    "UPDATE documents SET deleted=1 WHERE doc_id=?", (meta["doc_id"],)
                )
    assert access.needs_review(run) is (change != "conversation")
    if change in {"deleted", "conversation"}:
        with pytest.raises(library.LibraryQueryError, match="LIBRARY_ACCESS_BLOCKED"):
            access.historical(run)
    else:
        access.historical(run)
    assert factory.events.count("enter") == factory.events.count("exit")
    assert factory.events.count("enter") == factory.events.count("close")


def test_non_library_history_never_constructs_catalog(tmp_path):
    access = library_access.LibraryAccess(
        LocalSettings(data_dir=tmp_path), catalog_factory=lambda _: pytest.fail("not library")
    )
    assert access.needs_review({}) is False
    assert access.historical({}) is None
