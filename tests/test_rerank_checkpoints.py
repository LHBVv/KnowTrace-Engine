"""Reranker batches follow the library's own grouping and stop at checkpoints between batches."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_retrieval_runtime import library as library_fixture
from test_retrieval_runtime import runtime as runtime_fixture

from kb_agent.retrieval.checkpoints import checkpoint, checkpoints
from kb_agent.retrieval.local_demo import QueryTooLongError
from kb_agent.retrieval.models import RERANK_BATCH, QwenReranker
from kb_agent.retrieval.runtime import RetrievalFailure

library, runtime = library_fixture, runtime_fixture
numpy = pytest.importorskip("numpy")

TEXTS = ["短", "长长长长长", "中等文本", "更长的一段文本内容", "次", "一样长度", "一样长度"]


class StubModel:
    """Scores a pair by its text length and records the pairs of every predict call."""

    def __init__(self, flatten=False):
        self.calls, self.flatten = [], flatten

    def preprocess(self, pairs, prompt, processing_kwargs):
        return {"attention_mask": numpy.ones(sum(len(part) for part in pairs[0]))}

    def predict(self, pairs, *, prompt, batch_size, show_progress_bar, processing_kwargs):
        assert batch_size == RERANK_BATCH and not show_progress_bar
        self.calls.append(list(pairs))
        # Like the library: one score per pair, in the order the pairs were passed.
        return numpy.array([[float(len(text))] for _, text in pairs])

    def _can_flatten_inputs(self):
        return self.flatten

    @staticmethod
    def _interleave_sorted_indices(sorted_idx):
        count = len(sorted_idx)
        interleaved = numpy.empty(count, dtype=sorted_idx.dtype)
        interleaved[0::2] = sorted_idx[: (count + 1) // 2]
        interleaved[1::2] = sorted_idx[count - 1 : (count - 1) // 2 : -1]
        return interleaved


def reranker(model):
    value = QwenReranker.__new__(QwenReranker)
    value.model, value.prompt, value.processing = model, "", {}
    return value


def grouping(order):
    return [
        [("问", TEXTS[int(i)]) for i in order[start : start + RERANK_BATCH]]
        for start in range(0, len(TEXTS), RERANK_BATCH)
    ]


def test_scores_land_in_input_order_and_batches_follow_the_library_grouping():
    model = StubModel()
    assert reranker(model).score("问", TEXTS) == [float(len(text)) for text in TEXTS]
    # sentence-transformers sorts by character length, longest first, then batches.
    assert model.calls == grouping(numpy.argsort([-(1 + len(text)) for text in TEXTS]))
    assert sum(len(call) for call in model.calls) == len(TEXTS)


def test_flattened_models_use_the_interleaved_grouping():
    model = StubModel(flatten=True)
    assert reranker(model).score("问", TEXTS) == [float(len(text)) for text in TEXTS]
    order = numpy.argsort([-(1 + len(text)) for text in TEXTS])
    assert model.calls == grouping(StubModel._interleave_sorted_indices(order))


def test_cancellation_between_batches_stops_the_remaining_predictions():
    model = StubModel()

    def check():
        if len(model.calls) == 2:
            raise RuntimeError("stop")

    with checkpoints(check), pytest.raises(RuntimeError, match="stop"):
        reranker(model).score("问", TEXTS)
    assert len(model.calls) == 2  # The third and fourth batches never ran.


def test_too_long_pair_is_rejected_before_any_prediction():
    model = StubModel()
    with pytest.raises(QueryTooLongError):
        reranker(model).score("问", ["短", "长" * 9000])
    assert model.calls == []


def test_empty_and_oversized_inputs_keep_their_limits():
    model = StubModel()
    assert reranker(model).score("问", []) == []
    with pytest.raises(ValueError, match="RERANK_INVALID"):
        reranker(model).score("问", ["x"] * 21)
    assert model.calls == []


def test_checkpoint_is_a_no_op_outside_a_scope_and_scopes_nest_and_restore():
    checkpoint()
    calls = []
    with checkpoints(lambda: calls.append("outer")):
        checkpoint()
        with checkpoints(lambda: calls.append("inner")):
            checkpoint()
        checkpoint()
    checkpoint()
    assert calls == ["outer", "inner", "outer"]


def test_runtime_retrieve_installs_the_request_check_for_backend_work(runtime, monkeypatch):
    value, backend = runtime
    flags = {"cancel": False}
    original = backend.retrieve

    def retrieve(question, top_k, strategy):
        checkpoint()  # Not cancelled yet: passes.
        flags["cancel"] = True
        checkpoint()  # Raises the runtime's own cancellation.
        return original(question, top_k, strategy=strategy)

    monkeypatch.setattr(backend, "retrieve", retrieve)
    with pytest.raises(RetrievalFailure) as info:
        value.retrieve("自编问题", cancelled=lambda: flags["cancel"])
    assert info.value.code == "RETRIEVAL_CANCELLED"
    checkpoint()  # The scope was removed again after the call.
