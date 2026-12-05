"""#37: BM25 hits fused into the dense path by reciprocal rank (on by default since 11-01)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.retrieval import parent_child
from kb_agent.retrieval.interfaces import RetrievalError, SearchHit
from kb_agent.retrieval.keyword import KeywordHit, KeywordIndex, build_keyword
from kb_agent.retrieval.local_demo import make_chunks
from kb_agent.retrieval.service import RetrievalService, fuse
from kb_agent.storage.memory import MemoryRepository


class CharTokenizer:
    def encode(self, text, **_):
        return list(text)


def hit(location, chunk=1):
    return dict(text=location, metadata=dict(source_id="doc", location=location, chunk=chunk))


def test_fuse_sums_reciprocal_ranks_and_keeps_the_dense_order_on_ties():
    dense = [hit("a"), hit("b"), hit("c")]
    lexical = [hit("c"), hit("d")]
    fused = [h["metadata"]["location"] for h in fuse(dense, lexical, k=60)]
    # c: 1/63 + 1/61 beats a: 1/61; b (1/62) ties nothing; d (1/62) comes after b.
    assert fused == ["c", "a", "b", "d"]
    assert [h["metadata"]["location"] for h in fuse(dense, [])] == ["a", "b", "c"]


class TwoWayIndex:
    """Dense order is the stored order; the keyword index ranks one page first."""

    def __init__(self, chunks, keyword_first):
        self.chunks, self.keyword_first = chunks, keyword_first
        self.dense_calls, self.keyword_calls = [], []

    def search(self, query, top_k):
        self.dense_calls.append(top_k)
        return tuple(SearchHit(c["id"], i / 100) for i, c in enumerate(self.chunks[:top_k]))

    def keyword_search(self, query, top_k):
        self.keyword_calls.append(top_k)
        ordered = [c for c in self.chunks if c["metadata"]["location"] == self.keyword_first]
        return tuple(KeywordHit(c["id"], 9.0) for c in ordered[:top_k])

    def close(self):
        pass


def library(pages=8):
    records = [
        dict(
            source_id="doc",
            source="自编年报.pdf",
            location=f"第 {i} 页",
            page=i,
            text=f"第{i}页自编叙述，营业收入同比变化{i}.{i}%。",
        )
        for i in range(1, pages + 1)
    ]
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.LEGACY_PROFILE)
    return MemoryRepository(records, chunks)


@pytest.mark.parametrize("fusion", [False, True])
def test_the_dense_path_takes_bm25_hits_only_when_fusion_is_on(fusion):
    repository = library()
    # Candidates are 3; the dense pool holds pages 1-3, the keyword index favours page 8.
    index = TwoWayIndex(repository.chunks(), keyword_first="第 8 页")
    service = RetrievalService(repository, index, candidate_k=3, keyword_fusion=fusion)
    result = service.retrieve("营业收入同比变化", 3, strategy="dense")
    locations = {e.source.location for e in result.evidence}
    assert ("第 8 页" in locations) is fusion
    assert index.keyword_calls == ([3] if fusion else [])
    assert ("BM25 fused" in json.loads(result._legacy_json)["method"]) is fusion


def test_fusion_needs_an_index_with_a_keyword_search():
    repository = library()

    class DenseOnly(TwoWayIndex):
        keyword_search = None

    service = RetrievalService(
        repository, DenseOnly(repository.chunks(), "第 1 页"), candidate_k=3, keyword_fusion=True
    )
    with pytest.raises(RetrievalError, match="RETRIEVAL_INVALID"):
        service.retrieve("营业收入", 3, strategy="dense")


def test_a_question_too_long_for_the_keyword_index_keeps_its_dense_results(tmp_path):
    repository = library()
    path = tmp_path / "keyword.sqlite3"
    build_keyword(path, repository.chunks(), "binding")
    keyword = KeywordIndex(
        path, binding="binding", chunk_ids=[c["id"] for c in repository.chunks()]
    )

    class RealKeyword(TwoWayIndex):
        def keyword_search(self, query, top_k):
            self.keyword_calls.append(top_k)
            return keyword.search(query, top_k)

    # 300 distinct Han characters give 299 distinct two-character terms; the index takes 256.
    question = "".join(chr(0x4E00 + 7 * i) for i in range(300))
    try:
        for fusion in (False, True):
            index = RealKeyword(repository.chunks(), keyword_first="第 8 页")
            service = RetrievalService(repository, index, candidate_k=3, keyword_fusion=fusion)
            result = service.retrieve(question, 3, strategy="dense")
            method = json.loads(result._legacy_json)["method"]
            assert len(result.evidence) == 3
            assert ("BM25 skipped" in method) is fusion and "BM25 fused" not in method
        assert index.keyword_calls == [3]
    finally:
        keyword.close()
