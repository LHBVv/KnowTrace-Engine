"""Persistent desktop QA over self-authored records; no real model loads."""

import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_library import until
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot
from test_qa_api import FakeGateway, FakeWorker

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.pipeline import freeze_retrieval
from kb_agent.retrieval.checkpoints import checkpoint
from kb_agent.retrieval.library import LibraryQueryError, LibraryRetriever
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.retrieval.runtime import RetrievalFailure, RetrievalRuntime
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.import_jobs import import_lock


class LocalWorker(RetrievalRuntime):
    def __init__(self, settings, embedder, indexes):
        super().__init__(
            settings,
            corpus="library",
            factory=lambda s: LibraryRetriever(s, embedder=embedder, indexes=indexes),
        )


def checkpoint_reranker(entered, stopped, *, held=1, failure=None):
    """Reranker stand-in that reaches a checkpoint between batches, as the real one does.

    Its first ``held`` calls wait there until the caller's cancel or deadline stops them
    (recording that code in ``stopped``), or raise ``failure`` instead; later calls score
    at once, so the next query shows whether the library still serves.
    """
    left = [held]

    class Reranker:
        def __init__(self, settings):
            pass

        def score(self, question, texts):
            if left[0] > 0:
                left[0] -= 1
                entered.set()
                if failure is not None:
                    raise failure
                for _ in range(3000):
                    try:
                        checkpoint()
                    except Exception as exc:
                        stopped.append(getattr(exc, "code", None))
                        raise
                    time.sleep(0.01)
            return [0.0] * len(texts)

        def close(self):
            pass

    return Reranker


@pytest.fixture
def library(tmp_path, monkeypatch):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False)
    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    repository = make_snapshot(tmp_path, embedding)
    with indexes.build(repository, embedding):
        pass
    monkeypatch.setattr("kb_agent.qa.pipeline.model_fingerprint", lambda *a: embedding.fingerprint)
    return settings, embedding, indexes, repository


def publish_next(settings, embedding, text="库存新版要求记录 AX-18 与复核人。"):
    with Catalog(settings.data_dir) as catalog:
        doc_id = catalog.snapshot().records()[0]["doc_id"]
        doc = catalog.record_version(
            doc_id,
            "b" * 64,
            parser_version="synthetic-v1",
            chunker_version=embedding.fingerprint["chunking"],
            embedding_version=embedding.fingerprint["sha256"],
        )
        row = dict(source="synthetic", source_id="input", location="第1段", text=text)
        chunks = [
            dict(
                id="input",
                text=text,
                metadata={k: v for k, v in row.items() if k != "text"} | {"chunk": 1},
            )
        ]
        catalog.publish_content(
            doc_id, expected_revision=doc.current_revision, records=[row], chunks=chunks
        )
        return catalog.snapshot()


def test_empty_library_opens_workbench_without_models_or_generation(tmp_path):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False)
    with Catalog(tmp_path, initialize=True):
        pass
    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    worker, gateway = LocalWorker(settings, embedding, indexes), FakeGateway()
    with TestClient(
        create_app(settings, worker=worker, gateway=gateway, corpus="library"),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/health").json()["initialized"])
        assert client.get("/").status_code == 200
        view = client.get("/ready")
        assert view.status_code == 503 and view.json()["library"]["state"] == "empty"
        assert client.post("/qa", json={"question": "库存编号?"}).status_code == 503
        assert not gateway.calls and embedding.document_calls == embedding.query_calls == 0
        assert not indexes.root.exists()


@pytest.mark.parametrize(
    "code",
    [
        "INDEX_NOT_BUILT",
        "INDEX_CONTENT_INVALID",
        "INDEX_MANIFEST_INVALID",
        "INDEX_FINGERPRINT_MISMATCH",
    ],
)
def test_unavailable_index_does_not_build_or_fall_back(library, monkeypatch, code):
    settings, embedding, indexes, _ = library
    monkeypatch.setattr(indexes, "open", lambda *a: (_ for _ in ()).throw(StorageError(code)))
    monkeypatch.setattr(indexes, "build", lambda *a: pytest.fail("QA attempted index build"))
    calls = embedding.document_calls
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
        assert engine.status["state"] == "unavailable"
        expected = (
            "LIBRARY_MODEL_MISMATCH" if code.endswith("MISMATCH") else "LIBRARY_INDEX_NOT_READY"
        )
        with pytest.raises(LibraryQueryError, match=expected):
            engine.retrieve("库存编号?")
    assert embedding.document_calls == calls


def test_reopen_does_not_encode_documents_and_tracks_current_corpus(library):
    settings, embedding, indexes, repository = library
    calls = embedding.document_calls
    snapshots = []
    for _ in range(2):
        with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
            result = engine.retrieve("库存编号?")
            assert engine.status["documents"] == 1
            assert engine.status["corpus_id"] == repository.corpus_id
            assert "AX-17" in result.evidence[0].text
            snapshots.append(result.snapshot_id)
    assert snapshots[0] != snapshots[1] and embedding.document_calls == calls


def test_published_update_without_new_index_refuses_old_cached_text(library):
    settings, embedding, indexes, _ = library
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
        engine.retrieve("库存编号?")
        current = publish_next(settings, embedding)
        with pytest.raises(LibraryQueryError, match="LIBRARY_INDEX_NOT_READY"):
            engine.retrieve("库存编号?")
        assert engine._service is None
        with indexes.build(current, embedding):
            pass
        assert "AX-18" in engine.retrieve("库存编号?").evidence[0].text


def test_unchanged_corpus_rereads_metadata_only_and_a_new_version_rebuilds_once(
    library, monkeypatch
):
    settings, embedding, indexes, _ = library
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
        builds, snapshot = [], engine._snapshot

        def counted():
            builds.append(1)
            return snapshot()

        monkeypatch.setattr(engine, "_snapshot", counted)
        for _ in range(3):
            assert "AX-17" in engine.retrieve("库存编号?").evidence[0].text
            engine.tool_session().close()
        assert builds == []  # opening the retriever read the stored text once
        with indexes.build(publish_next(settings, embedding), embedding):
            pass
        assert "AX-18" in engine.retrieve("库存编号?").evidence[0].text
        assert builds == [1]


def test_deletion_removes_cached_corpus_and_blocks_saved_citations(library):
    settings, embedding, indexes, repository = library
    worker, gateway = LocalWorker(settings, embedding, indexes), FakeGateway()
    with TestClient(
        create_app(settings, worker=worker, gateway=gateway, corpus="library"),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: worker.ready)
        answer = client.post("/qa", json={"question": "库存编号?"}).json()
        reference = answer["claims"][0]["citations"][0]
        with Catalog(settings.data_dir) as catalog:
            catalog._connection.execute(
                "UPDATE documents SET deleted=1 WHERE doc_id=?",
                (repository.records()[0]["doc_id"],),
            )
        response = client.post("/qa", json={"question": "库存编号?"})
        assert response.status_code == 503 and len(gateway.calls) == 1
        assert (
            client.get(
                f"/runs/{answer['request_id']}/citations/{reference['evidence_id']}"
            ).status_code
            == 503
        )
        assert client.get(f"/runs/{answer['request_id']}/trace").status_code == 503
        assert worker.library_status["state"] == "empty"


def test_unsafe_path_is_rejected_before_stored_text_read(library, monkeypatch):
    settings, embedding, indexes, repository = library
    engine = LibraryRetriever(settings, embedder=embedding, indexes=indexes)
    engine.initialize()
    monkeypatch.setattr(
        "kb_agent.retrieval.library.checked_source",
        lambda *a: (_ for _ in ()).throw(ValueError("unsafe source")),
    )
    monkeypatch.setattr(
        Catalog, "snapshot", lambda *a: pytest.fail("Read stored text before path validation")
    )
    try:
        with pytest.raises(LibraryQueryError, match="LIBRARY_ACCESS_BLOCKED"):
            engine.retrieve("库存编号?")
    finally:
        engine.close()


def test_changed_during_retrieval_drops_result_before_generation(library):
    settings, embedding, indexes, repository = library

    class DeletingReranker:
        def __init__(self, settings):
            pass

        def score(self, question, texts):
            with Catalog(settings.data_dir) as catalog:
                catalog._connection.execute(
                    "UPDATE documents SET deleted=1 WHERE doc_id=?",
                    (repository.records()[0]["doc_id"],),
                )
            return list(range(len(texts)))

        def close(self):
            pass

    settings = LocalSettings(**(settings.model_dump() | {"rerank_enabled": True}))
    with LibraryRetriever(
        settings, embedder=embedding, indexes=indexes, reranker_factory=DeletingReranker
    ) as engine:
        with pytest.raises(LibraryQueryError, match="LIBRARY_CORPUS_CHANGED"):
            engine.retrieve("库存编号?")


@pytest.mark.parametrize("ending", ["cancel", "deadline", "failure"])
def test_a_caller_stop_between_rerank_batches_keeps_the_library_serving(library, ending):
    """#22: a cancel or deadline at a rerank checkpoint is the caller's, not a library failure."""
    settings, embedding, indexes, _ = library
    entered, stopped = threading.Event(), []
    failure = RuntimeError("synthetic reranker failure") if ending == "failure" else None
    settings = LocalSettings(**(settings.model_dump() | {"rerank_enabled": True}))
    worker = RetrievalRuntime(
        settings,
        corpus="library",
        factory=lambda s: LibraryRetriever(
            s,
            embedder=embedding,
            indexes=indexes,
            reranker_factory=checkpoint_reranker(entered, stopped, failure=failure),
        ),
    )
    worker.start()
    try:
        service = worker._backend._service
        stop = dict(
            cancel=dict(cancelled=entered.is_set),
            deadline=dict(deadline=time.monotonic() + 0.3),
            failure={},
        )[ending]
        with pytest.raises(RetrievalFailure) as info:
            worker.search("库存编号?", **stop)
        if ending == "failure":
            # Any other failure is still the library's: unavailable until it is reopened.
            assert info.value.code == "LIBRARY_UNAVAILABLE" and not worker.ready
            return
        expected = "RETRIEVAL_CANCELLED" if ending == "cancel" else "RETRIEVAL_TIMEOUT"
        assert info.value.code == expected and stopped == [expected]
        assert worker.ready and worker.library_status["state"] == "ready"
        assert worker._backend._service is service  # Neither dropped nor rebuilt.
        assert worker.search("库存编号?").evidence
    finally:
        worker.close()


def test_generation_during_update_is_not_returned_as_current_answer(library):
    settings, embedding, indexes, _ = library

    class UpdatingGateway(FakeGateway):
        def complete_with_metadata(self, payload):
            result = super().complete_with_metadata(payload)
            publish_next(settings, embedding)
            return result

    worker, gateway = LocalWorker(settings, embedding, indexes), UpdatingGateway()
    with TestClient(
        create_app(settings, worker=worker, gateway=gateway, corpus="library"),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: worker.ready)
        response = client.post("/qa", json={"question": "库存编号?"})
        assert (
            response.status_code == 503
            and response.json()["error_code"] == "LIBRARY_CORPUS_CHANGED"
        )
        run = json.loads(
            (settings.data_dir / "app-runs" / (response.json()["request_id"] + ".json")).read_text(
                encoding="utf-8"
            )
        )
        assert run["state"] == "failed" and "answer" not in run


def test_api_update_restart_and_historical_citation_keep_original_version(library):
    settings, embedding, indexes, _ = library
    answers = []
    calls = embedding.document_calls
    for version in range(2):
        worker = LocalWorker(settings, embedding, indexes)
        with TestClient(
            create_app(settings, worker=worker, gateway=FakeGateway(), corpus="library"),
            base_url="http://127.0.0.1:8765",
        ) as client:
            until(lambda worker=worker: worker.ready)
            response = client.post("/qa", json={"question": "库存编号?"})
            assert response.status_code == 200, response.text
            answer = response.json()
            answers.append(answer)
            assert f"AX-{17 + version}" in answer["claims"][0]["citations"][0]["supporting_quote"]
            old = answers[0]
            ref = old["claims"][0]["citations"][0]
            saved = client.get(f"/runs/{old['request_id']}/citations/{ref['evidence_id']}").json()
            assert "AX-17" in saved["supporting_quote"]
            trace = client.get(f"/runs/{answer['request_id']}/trace").json()
            assert trace["corpus"] == "library" and trace["corpus_id"].startswith("corpus_")
            assert embedding.document_calls == calls
        if version == 0:
            with indexes.build(publish_next(settings, embedding), embedding):
                pass
            calls = embedding.document_calls
    assert answers[0]["snapshot_id"] != answers[1]["snapshot_id"]


def test_manual_mode_ignores_persistent_library_for_questions(library):
    settings, _, _, _ = library
    settings = LocalSettings(**(settings.model_dump() | {"retrieval_profile": "legacy-small"}))
    worker = FakeWorker()
    with TestClient(
        create_app(settings, worker=worker, gateway=FakeGateway()), base_url="http://127.0.0.1:8765"
    ) as client:
        until(lambda: worker.ready)
        assert client.get("/health").json()["corpus"] == "builtin-synthetic-v1"
        answer = client.post("/qa", json={"question": "库存编号?"}).json()
        assert answer["claims"][0]["citations"][0]["source"]["source_id"] == "synthetic"


def test_descriptor_matches_snapshot_without_reading_positions(library):
    settings, _, _, repository = library
    with Catalog(settings.data_dir) as catalog:
        catalog._connection.set_authorizer(
            lambda action, table, *args: 1 if table in {"positions", "chunks"} else 0
        )
        descriptor = catalog.corpus_descriptor()
        assert descriptor["corpus_id"] == repository.corpus_id and len(descriptor["documents"]) == 1
    LibraryAccess(settings).current(repository.corpus_id)


def test_historical_citations_mark_renamed_source_as_needing_review(library):
    settings, embedding, indexes, repository = library
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
        run = {"corpus": "library", "sent_catalog": engine.retrieve("库存编号?").catalog()}
    with Catalog(settings.data_dir) as catalog:
        catalog.rename_document(repository.records()[0]["doc_id"], "new-name.txt")
    LibraryAccess(settings).historical(run)
    assert LibraryAccess(settings).needs_review(run)


@pytest.mark.parametrize("value", [None, "builtin-synthetic-v1", "corpus_" + "x" * 64])
def test_worker_snapshot_rejects_invalid_corpus_identity(value):
    from test_qa_api import snapshot

    with pytest.raises(RetrievalFailure):
        freeze_retrieval(snapshot() | {"corpus_id": value})


def test_actual_library_runtime_keeps_empty_state_without_loading_models(tmp_path):
    with Catalog(tmp_path, initialize=True):
        pass
    worker = RetrievalRuntime(LocalSettings(data_dir=tmp_path), corpus="library")
    try:
        worker.start()
        assert not worker.ready and worker._backend is not None
        assert worker.library_status["state"] == "empty"
    finally:
        worker.close()
    assert worker._backend is None


@pytest.mark.integration
def test_real_chroma_reopens_in_two_runtimes_without_document_encoding(tmp_path):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False)
    embedding = SyntheticEmbedding()
    repository = make_snapshot(tmp_path, embedding)
    with IndexStore(tmp_path).build(repository, embedding):
        pass
    corpus_id = repository.corpus_id

    class ReadOnlyEmbedding(SyntheticEmbedding):
        def encode_documents(self, texts):
            raise AssertionError("QA must not encode documents")

    snapshots = []
    for _ in range(2):
        worker = LocalWorker(
            settings,
            ReadOnlyEmbedding(),
            IndexStore(tmp_path),
        )
        with TestClient(
            create_app(worker.settings, worker=worker, gateway=FakeGateway(), corpus="library"),
            base_url="http://127.0.0.1:8765",
        ) as client:
            until(lambda: client.get("/ready").status_code == 200)
            assert worker.ready and worker.library_status["corpus_id"] == corpus_id
            with Catalog(tmp_path) as catalog:
                doc_id = catalog.corpus_descriptor()["documents"][0]["doc_id"]
                catalog._connection.execute(
                    "UPDATE documents SET processing_state='pending' WHERE doc_id=?", (doc_id,)
                )
            assert client.get("/ready").json()["library"]["state"] == "empty"
            with Catalog(tmp_path) as catalog:
                catalog.set_processing_state(doc_id, "succeeded", expected_revision=1)
            with import_lock(tmp_path):
                assert client.get("/ready").status_code == 503
            assert client.get("/ready").status_code == 200
            value, evidence = freeze_retrieval(worker.retrieve("库存编号?"))
            assert value["corpus_id"] == corpus_id and "AX-17" in next(iter(evidence.values())).text
            snapshots.append(value["snapshot_id"])
        assert worker._backend is None
    assert snapshots[0] != snapshots[1]


def test_the_library_retriever_uses_the_11_01_retrieval_defaults(library, monkeypatch):
    """Fusion, library letter case and the company-period filter are on, company split off (#3, #38, #88)."""
    from kb_agent.retrieval import library as module

    settings, embedding, indexes, _ = library
    seen, original = {}, module.RetrievalService

    def capture(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "RetrievalService", capture)
    # Exact dense search needs numpy and reranking needs torch, neither of which CI installs;
    # the switches checked here depend on neither.
    settings = settings.model_copy(update=dict(dense_search="approximate"))
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
        # No company is named in this self-made library, so nothing is filtered or split.
        assert "AX-17" in engine.retrieve("库存编号?").evidence[0].text
    assert seen["keyword_fusion"] is True and seen["query_case"] is True
    assert seen["query_split"] is False and seen["retrieval_filter"] == "company_period"
    other = LocalSettings(
        data_dir=settings.data_dir,
        retrieval_filter="off",
        query_split="companies",
        dense_search="approximate",
        rerank_enabled=False,
    )
    with LibraryRetriever(other, embedder=embedding, indexes=indexes) as engine:
        engine.retrieve("库存编号?")
    assert seen["query_split"] is True and seen["retrieval_filter"] is None
