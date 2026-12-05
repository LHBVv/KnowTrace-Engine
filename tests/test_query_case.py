"""#3: Latin words of a question in the library's own spelling, for retrieval only."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.retrieval import parent_child
from kb_agent.retrieval.interfaces import SearchHit
from kb_agent.retrieval.local_demo import make_chunks
from kb_agent.retrieval.query_case import canonical, spellings
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage.memory import MemoryRepository

TEXTS = [
    "海康威视 AIoT 业务；AIoT 产品；官网 www.aiot.example",
    "宁德时代 CTP 技术，ESG 报告；比亚迪 DM-i 超级混动",
    "i茅台 平台；第 I 部分",
]


def test_each_word_takes_its_most_used_spelling_and_single_letters_stay():
    table = spellings(TEXTS)
    assert table["aiot"] == "AIoT"  # 2 to 1 against the lower-case web address
    assert canonical("aiot 收入，esg 进展，ctp 与 dm-i，Ctp", table) == (
        "AIoT 收入，ESG 进展，CTP 与 DM-i，CTP"
    )
    # A single letter may be a Roman numeral or the i of i茅台; unknown words stay as typed.
    assert canonical("I茅台的 ROE 与 5G", table) == "I茅台的 ROE 与 5G"
    assert spellings(["Ab ab", "ab Ab"])["ab"] == "Ab"  # A tie keeps the first seen.


class CharTokenizer:
    def encode(self, text, **_):
        return list(text)


class RecordingIndex:
    def __init__(self, chunks):
        self.chunks, self.queries = chunks, []

    def search(self, query, top_k):
        self.queries.append(query)
        return tuple(SearchHit(c["id"], i / 100) for i, c in enumerate(self.chunks[:top_k]))

    def close(self):
        pass


class RecordingReranker:
    def __init__(self):
        self.queries = []

    def score(self, query, texts):
        self.queries.append(query)
        return [0.0] * len(texts)


def library():
    records = [
        dict(source_id="doc", source="自编年报.pdf", location=f"第 {i} 页", page=i, text=text)
        for i, text in enumerate(TEXTS, 1)
    ]
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.LEGACY_PROFILE)
    return MemoryRepository(records, chunks)


def test_retrieval_and_reranking_see_the_library_spelling_only_when_asked():
    for query_case, expected in ((False, "aiot 收入多少？"), (True, "AIoT 收入多少？")):
        repository = library()
        index, reranker = RecordingIndex(repository.chunks()), RecordingReranker()
        service = RetrievalService(
            repository, index, candidate_k=3, reranker=reranker, query_case=query_case
        )
        result = service.retrieve("aiot 收入多少？", 3, strategy="dense")
        assert index.queries == [expected] and reranker.queries == [expected]
        raw = json.loads(result._legacy_json)
        assert raw["queries"] == [expected]
        assert ("library's letter case" in raw["method"]) is query_case
