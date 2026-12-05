"""Backend construction and published indexes over synthetic vectors only."""

import builtins
import importlib
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot

from kb_agent.config import LocalSettings
from kb_agent.ingestion import import_pipeline
from kb_agent.management import maintenance
from kb_agent.retrieval import index_store, persistent
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage.catalog import Catalog


def test_contract_import_does_not_load_persistent_or_model_runtime(monkeypatch):
    original = builtins.__import__
    blocked = {
        "kb_agent.retrieval.persistent",
        "kb_agent.retrieval.embedding",
        "chromadb",
        "sentence_transformers",
        "torch",
    }

    def guarded(name, *args, **kwargs):
        assert name not in blocked, "Importing contracts must not load a backend"
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    importlib.reload(index_store)


def test_factory_only_constructs_the_selected_store(tmp_path, monkeypatch):
    settings = LocalSettings(data_dir=tmp_path / "synthetic-home")
    calls, sentinel = [], object()

    def construct(data_dir, **options):
        calls.append(data_dir)
        return sentinel

    monkeypatch.setattr(persistent, "IndexStore", construct)
    assert index_store.create_index_store(settings) is sentinel
    assert calls == [settings.data_dir]
    assert not settings.data_dir.exists()


class RecordingStore:
    def __init__(self):
        self.calls = []
        self.progress = lambda *args: None

    def __bool__(self):
        return False

    def build(self, repository, embedder, **kwargs):
        self.calls.append((repository, embedder, kwargs))
        return nullcontext()


@pytest.mark.parametrize("provided", [False, True])
def test_importer_keeps_falsey_explicit_store(tmp_path, monkeypatch, provided):
    settings, encoder, store = (
        LocalSettings(data_dir=tmp_path),
        SyntheticEmbedding(),
        RecordingStore(),
    )
    calls = []

    def construct(selected):
        calls.append(selected)
        return store

    monkeypatch.setattr(import_pipeline, "create_index_store", construct)
    runner = import_pipeline.ImportRunner(
        SimpleNamespace(_connection=object()),
        settings,
        encoder,
        indexes=store if provided else None,
    )
    assert runner.indexes is store
    assert calls == ([] if provided else [settings])


@pytest.mark.parametrize("provided", [False, True])
def test_maintenance_keeps_falsey_injection_and_restores_progress(tmp_path, monkeypatch, provided):
    class FalseyEmbedding(SyntheticEmbedding):
        def __bool__(self):
            return False

    settings, encoder, store = LocalSettings(data_dir=tmp_path), FalseyEmbedding(), RecordingStore()
    calls, checkpoints = [], []
    original_progress = store.progress
    repository = SimpleNamespace(records=lambda: [])
    catalog = SimpleNamespace(
        snapshot=lambda: repository,
        corpus_descriptor=lambda: {"documents": []},
    )

    def construct(selected):
        calls.append(selected)
        return store

    monkeypatch.setattr(maintenance, "create_index_store", construct)
    monkeypatch.setattr(maintenance, "create_embedding", lambda _: pytest.fail("injected encoder"))
    result = maintenance.rebuild(
        catalog,
        settings,
        embedder=encoder,
        indexes=store if provided else None,
        reuse=True,
        check=lambda: checkpoints.append("check"),
    )
    assert result == {"documents": 0, "index_ready": True}
    assert calls == ([] if provided else [settings])
    assert store.calls == [(repository, encoder, {"rebuild": True, "reuse": True})]
    assert store.progress is original_progress and checkpoints


def test_factory_build_and_open_preserve_rankers_and_citations(tmp_path, monkeypatch):
    # The fake collection's own query: exact search (the default since 11-01, #78) needs
    # numpy from the local extra, which CI does not install; its tests skip without it.
    settings = LocalSettings(data_dir=tmp_path, dense_search="approximate")
    encoder = SyntheticEmbedding()
    repository = make_snapshot(tmp_path, encoder)
    clients, original_store = FakeFactory(), persistent.IndexStore
    monkeypatch.setattr(
        persistent,
        "IndexStore",
        lambda data_dir, **options: original_store(data_dir, client_factory=clients, **options),
    )
    progress = []
    with Catalog(tmp_path) as catalog:
        runner = import_pipeline.ImportRunner(catalog, settings, encoder)
        runner.indexes.progress = lambda *values: progress.append(values)
        with runner.indexes.build(repository, encoder) as published:
            assert published.corpus_id == repository.corpus_id
            assert published.reused is False

    assert progress[-1] == ("ready", 2, 2, 0)
    encoder.encode_documents = lambda *args: pytest.fail("Opening must not encode documents")
    with index_store.create_index_store(settings).open(repository, encoder) as published:
        assert published.reused is True
        dense, keyword = published.search("库存", 1), published.keyword_search("AX-17", 1)
        assert dense[0].chunk_id == keyword[0].chunk_id
        assert dense[0].score_type == "cosine_distance" and keyword[0].score_type == "bm25"
        result = RetrievalService(repository, published).retrieve("库存", 1, strategy="dense")
        evidence = result.evidence[0]
        citation = result.citation(evidence.evidence_id, snapshot_id=result.snapshot_id)
        assert evidence.chunk_id == dense[0].chunk_id
        assert citation.supporting_quote == repository.get_chunk(evidence.chunk_id)["text"]
    assert all(client.closed for client in clients.clients)
