"""#75: the retrieval models run on the configured device and never fall back silently."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot
from test_qa_api import FakeGateway, FakeWorker

from kb_agent.asset_verification import AssetError
from kb_agent.config import LocalSettings
from kb_agent.qa.pipeline import PipelineError, QAPipeline
from kb_agent.retrieval.devices import checked_device
from kb_agent.retrieval.models import model_fingerprint
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage.database import StorageError
from kb_agent.storage.qa_runs import RunStore


def fake_torch(monkeypatch, available):
    # CI installs no torch; a stand-in module answers the one question asked of it.
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: available)
    monkeypatch.setitem(sys.modules, "torch", torch)


def test_cpu_is_always_usable_and_unknown_devices_are_refused():
    assert checked_device("cpu") == "cpu"
    with pytest.raises(AssetError, match="RETRIEVAL_DEVICE_INVALID"):
        checked_device("mps")


@pytest.mark.parametrize("available", [True, False])
def test_cuda_is_used_only_when_this_process_can_use_it(monkeypatch, available):
    fake_torch(monkeypatch, available)
    if available:
        assert checked_device("cuda") == "cuda"
    else:
        with pytest.raises(AssetError, match="RETRIEVAL_DEVICE_UNAVAILABLE"):
            checked_device("cuda")


def test_only_the_embedding_device_changes_the_index_identity():
    cpu = model_fingerprint(LocalSettings(), "")
    assert cpu["device"] == "cpu"
    assert model_fingerprint(LocalSettings(reranker_device="cuda"), "") == cpu
    gpu = model_fingerprint(LocalSettings(embedding_device="cuda"), "")
    assert gpu["device"] == "cuda" and gpu["sha256"] != cpu["sha256"]


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_index_accepts_cuda_vectors_and_rejects_other_devices(tmp_path, device):
    embedder = SyntheticEmbedding()
    embedder.fingerprint["device"] = device
    embedder.rehash()
    repository = make_snapshot(tmp_path, embedder)
    store = IndexStore(tmp_path, client_factory=FakeFactory())
    if device == "cuda":
        store.build(repository, embedder).close()
        store.open(repository, embedder).close()
    else:
        with pytest.raises(StorageError, match="INDEX_SPEC_INVALID"):
            store.build(repository, embedder)


@pytest.mark.parametrize("rerank_enabled", [True, False])
def test_the_run_records_the_reranker_device_and_dense_search(tmp_path, rerank_enabled):
    settings = LocalSettings(
        data_dir=tmp_path,
        reranker_device="cuda",
        rerank_enabled=rerank_enabled,
        dense_search="exact",
        keyword_fusion="rrf",
        query_case="library",
        query_split="companies",
    )
    worker = FakeWorker()
    worker.start()
    worker.result["retrieval"] = dict(
        index=model_fingerprint(settings, ""),
        candidate_count=7,
        selected_count=1,
        retrieval_ms=1.0,
        rerank_ms=2.0,
        rerank_enabled=rerank_enabled,
    )
    pipeline = QAPipeline(worker, FakeGateway(), RunStore(tmp_path / "runs"), settings)
    answer = pipeline.answer("先做什么？")
    run = RunStore(tmp_path / "runs").load(answer["request_id"])
    assert run["rerank_device"] == ("cuda" if rerank_enabled else None)
    assert run["dense_search"] == "exact"  # #78: the search mode is not in the fingerprint
    assert run["keyword_fusion"] == "rrf"  # #37
    assert run["query_case"] == "library"  # #3
    assert run["query_split"] == "companies"  # #38


def test_loaders_put_each_model_on_its_configured_device(monkeypatch, tmp_path):
    from kb_agent import asset_verification
    from kb_agent.retrieval import models

    fake_torch(monkeypatch, True)
    sys.modules["torch"].float32 = "float32"
    sys.modules["torch"].nn = SimpleNamespace(Identity=lambda: "identity")
    placed = {}

    class SentenceTransformer:
        def __init__(self, path, *, device, **kwargs):
            placed["embedding"] = device
            self.prompts = {"query": ""}

        def get_embedding_dimension(self):
            return 1024

    class LogitScore:
        pass

    class CrossEncoder:
        def __init__(self, path, *, device, **kwargs):
            placed["reranker"] = device
            self.prompts = {"query": "Judge:"}
            self.tokenizer = SimpleNamespace(padding_side="left")

        def __getitem__(self, index):
            return LogitScore()

        def eval(self):
            return self

    library = ModuleType("sentence_transformers")
    library.SentenceTransformer, library.CrossEncoder = SentenceTransformer, CrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    monkeypatch.setattr(asset_verification, "verify_embedding", lambda settings: None)
    monkeypatch.setattr(asset_verification, "verify_reranker", lambda settings: None)
    monkeypatch.setattr(models, "configure_offline", lambda path: None)
    settings = LocalSettings(data_dir=tmp_path, embedding_device="cuda", reranker_device="cpu")
    models.load_desktop_embedding(settings)
    reranker = models.QwenReranker(settings)
    assert placed == {"embedding": "cuda", "reranker": "cpu"} and reranker.device == "cpu"
    fake_torch(monkeypatch, False)
    with pytest.raises(AssetError, match="RETRIEVAL_DEVICE_UNAVAILABLE"):
        models.load_desktop_embedding(settings)


@pytest.mark.parametrize("split", [False, True])
def test_the_pipeline_takes_the_larger_pool_of_a_split_question_only_when_split_is_on(
    tmp_path, split
):
    settings = LocalSettings(data_dir=tmp_path, query_split="companies" if split else "off")
    worker = FakeWorker()
    worker.start()
    # Two companies of a split question (#38): 20 for the question, 10 for each company.
    worker.result["retrieval"] = dict(
        index=model_fingerprint(settings, ""),
        candidate_count=40,
        selected_count=1,
        retrieval_ms=1.0,
        rerank_ms=2.0,
        rerank_enabled=True,
    )
    pipeline = QAPipeline(worker, FakeGateway(), RunStore(tmp_path / "runs"), settings)
    if not split:
        with pytest.raises(PipelineError, match="RETRIEVAL_FAILED"):
            pipeline.answer("先做什么？")
        return
    answer = pipeline.answer("先做什么？")
    assert RunStore(tmp_path / "runs").load(answer["request_id"])["state"] == "completed"
