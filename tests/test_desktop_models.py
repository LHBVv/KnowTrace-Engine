"""Synthetic contracts for model choice, migration, scoring and citation identity."""

import hashlib
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_retrieval_service import fixture, record

from kb_agent import asset_verification as verification
from kb_agent.config import ConfigError, LocalSettings, load_settings, settings_text
from kb_agent.qa.pipeline import freeze_retrieval
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.models import model_fingerprint, query_prompt, ranked_indices
from kb_agent.retrieval.service import RetrievalService


def test_legacy_config_is_never_reinterpreted_as_m3(tmp_path):
    config = tmp_path / "settings.toml"
    config.write_text('bge_model_dir="small"\ncontext_tokens=8192\n', encoding="utf-8")
    old = load_settings(config)
    assert old.retrieval_profile == "legacy-small"
    assert old.bge_model_dir == tmp_path / "small"


def test_model_switch_creates_different_identity_even_with_same_dimensions():
    a = LocalSettings()
    b = LocalSettings(embedding_model="qwen3-embedding-0.6b")
    fa, fb = [model_fingerprint(s, query_prompt(s.embedding_model)) for s in (a, b)]
    assert fa["dimensions"] == fb["dimensions"] == 1024
    assert fa["sha256"] != fb["sha256"]
    assert fa["query_prompt"] == "" and fb["query_prompt"].startswith("Instruct:")


@pytest.mark.parametrize("model", ["bge-m3", "qwen3-embedding-0.6b", "qwen3-reranker-0.6b"])
def test_pinned_model_manifest_rejects_corruption_and_unknown_loader_files(
    tmp_path, monkeypatch, model
):
    files = {}
    for name in ("model.safetensors", "config.json", "1_Pooling/config.json"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        raw = name.encode()
        path.write_bytes(raw)
        files[name] = (len(raw), hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(verification, "RETRIEVAL_ASSETS", {model: {"files": files}})
    verification.verify_retrieval_model(tmp_path, model, "EMBEDDING_INVALID")
    (tmp_path / "added_tokens.json").write_text("{}")
    with pytest.raises(verification.AssetError):
        verification.verify_retrieval_model(tmp_path, model, "EMBEDDING_INVALID")
    (tmp_path / "added_tokens.json").unlink()
    (tmp_path / "1_Pooling/config.json").write_bytes(b"X" * files["1_Pooling/config.json"][0])
    with pytest.raises(verification.AssetError):
        verification.verify_retrieval_model(tmp_path, model, "EMBEDDING_INVALID")


def test_twenty_candidates_reranked_before_final_ids_and_quotes_are_assigned():
    rows = [record(str(i), f"虚构流程{i}：先核对第{i}项材料，再登记。") for i in range(20)]
    repo, backend, index, _ = fixture(rows)
    seen = []

    def score(q, texts):
        seen.extend(texts)
        return list(map(float, range(20)))

    ranker = SimpleNamespace(score=score, close=lambda: None)
    service = RetrievalService(repo, index, reranker=ranker, candidate_k=20)
    result = service.retrieve("如何登记？", 5, strategy="dense")
    assert backend.calls == [("如何登记？", 20)]
    assert seen == [r["text"] for r in rows]
    assert [c["metadata"]["source_id"] for c in result.catalog()] == ["19", "18", "17", "16", "15"]
    snapshot, evidence = freeze_retrieval(
        dict(
            snapshot_id=result.snapshot_id,
            catalog=result.catalog(),
            evidence=[asdict(e) for e in result.evidence],
        )
    )
    assert snapshot["catalog"][0]["parent_evidence_id"] == "E1"
    assert all(e.text == rows[int(e.source.source_id)]["text"] for e in evidence.values())
    assert result.metrics["candidate_count"] == 20 and result.metrics["selected_count"] == 5


@pytest.mark.parametrize("scores", [[float("nan")], [float("inf")], [], [True], ["1"]])
def test_invalid_reranker_scores_fail_without_falling_back(scores):
    repo, _, index, _ = fixture()
    service = RetrievalService(
        repo,
        index,
        candidate_k=20,
        reranker=SimpleNamespace(score=lambda q, t: scores, close=lambda: None),
    )
    with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
        service.retrieve("问题", 5, strategy="dense")


def test_equal_scores_keep_dense_order():
    assert ranked_indices([3.0, 3.0, 1.0, 3.0], 4) == [0, 1, 3, 2]


def test_boolean_config_serializes_as_toml_and_mixed_old_new_config_is_rejected(tmp_path):
    path = tmp_path / "config.toml"
    settings = LocalSettings(rerank_enabled=False)
    path.write_text(settings_text(settings), encoding="utf-8")
    assert load_settings(path) == settings
    path.write_text('embedding_model="bge-m3"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(path)


@pytest.mark.parametrize("kind", ["missing", "wrong-model", "wrong-count", "valid"])
def test_modern_pipeline_requires_matching_model_and_actual_selection(tmp_path, kind):
    from test_qa_api import FakeGateway, FakeWorker

    from kb_agent.qa.pipeline import PipelineError, QAPipeline
    from kb_agent.storage.qa_runs import RunStore

    settings = LocalSettings(data_dir=tmp_path)
    worker, gateway = FakeWorker(), FakeGateway()
    worker.start()
    if kind != "missing":
        worker.result["retrieval"] = dict(
            index=model_fingerprint(settings, ""),
            candidate_count=7,
            selected_count=1,
            retrieval_ms=1.0,
            rerank_ms=2.0,
            rerank_enabled=True,
        )
        if kind == "wrong-model":
            worker.result["retrieval"]["index"]["model"] = "wrong"
        if kind == "wrong-count":
            worker.result["retrieval"]["selected_count"] = 5
    pipeline = QAPipeline(worker, gateway, RunStore(tmp_path / "runs"), settings)
    if kind == "valid":
        assert pipeline.answer("先做什么？")["status"] == "supported"
        assert len(gateway.calls) == 1
    else:
        with pytest.raises(PipelineError, match="RETRIEVAL_FAILED"):
            pipeline.answer("先做什么？")
        assert not gateway.calls


def test_cleanup_attempts_both_resources_and_retries_failed_one():
    repo, _, _, _ = fixture()
    calls = []

    def close_index():
        calls.append("index")
        if calls.count("index") == 1:
            raise RuntimeError

    index = SimpleNamespace(close=close_index)
    ranker = SimpleNamespace(close=lambda: calls.append("ranker"))
    service = RetrievalService(repo, index, owns_index=True, reranker=ranker)
    with pytest.raises(RetrievalError):
        service.close()
    assert calls == ["index", "ranker"]
    service.close()
    assert calls == ["index", "ranker", "index"]


def test_normalize_compatibility_allows_only_empty_real_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(verification, "RETRIEVAL_ASSETS", {"bge-m3": {"files": {}}})
    path = tmp_path / "2_Normalize"
    path.mkdir()
    verification.verify_retrieval_model(tmp_path, "bge-m3", "EMBEDDING_INVALID")
    (path / "config.json").write_text("{}")
    with pytest.raises(verification.AssetError):
        verification.verify_retrieval_model(tmp_path, "bge-m3", "EMBEDDING_INVALID")
    (path / "config.json").unlink()
    path.rmdir()
    path.write_text("not a directory")
    with pytest.raises(verification.AssetError):
        verification.verify_retrieval_model(tmp_path, "bge-m3", "EMBEDDING_INVALID")
