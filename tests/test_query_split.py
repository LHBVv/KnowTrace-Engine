"""#38: a question naming two or more companies is also searched once per company."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.retrieval import parent_child
from kb_agent.retrieval.companies import CompanyDirectory, company_queries
from kb_agent.retrieval.interfaces import SearchHit
from kb_agent.retrieval.local_demo import make_chunks
from kb_agent.retrieval.service import RetrievalService, covering, interleave
from kb_agent.storage.memory import MemoryRepository

# Self-made filings of two self-made companies; codes and names are not real issuers.
COMPANIES = {
    "a": dict(
        doc_company="甲乙新能源科技股份有限公司",
        doc_stock_code="900001",
        doc_stock_abbr="甲乙新能",
        profile="公司的外文名称缩写 JYNE",
    ),
    "b": dict(
        doc_company="丙丁汽车股份有限公司",
        doc_stock_code="900002",
        doc_stock_abbr="丙丁汽车",
        profile="公司的外文名称缩写（如有） BDQC",
    ),
}


def filing(key, pages=4):
    meta = {k: v for k, v in COMPANIES[key].items() if k != "profile"}
    meta.update(doc_meta_version="doc-meta-v2", doc_report_year=2025, doc_report_type="annual")
    texts = [
        f"{meta['doc_company']} 2025 年年度报告",
        COMPANIES[key]["profile"],
        *(
            f"{meta['doc_stock_abbr']}第{i}页自编叙述，营业收入{i}{i}亿元。"
            for i in range(3, pages + 1)
        ),
    ]
    return [
        dict(
            meta,
            source_id=f"doc-{key}",
            source=f"{meta['doc_stock_code']}_2025_annual.pdf",
            location=f"第 {i} 页",
            page=i,
            text=text,
        )
        for i, text in enumerate(texts, 1)
    ]


def test_the_directory_reads_names_codes_and_english_abbreviations_from_the_filings():
    directory = CompanyDirectory(filing("a") + filing("b"))
    assert directory.companies["900001"].spellings == (
        "甲乙新能源科技股份有限公司",
        "900001",
        "JYNE",
        "甲乙新能",
    )
    assert directory.companies["900002"].sources == frozenset({"doc-b"})
    # Latin abbreviations match as whole words in any letter case; codes as whole numbers.
    assert directory.named("jyne 与 BDQC 的营业收入") == ["900001", "900002"]
    assert directory.named("JYNEX 的 9000012 号文件") == []
    # The full name wins over the abbreviation inside it.
    [mention] = directory.mentions("甲乙新能源科技股份有限公司的营业收入")
    assert (mention.start, mention.end) == (0, 13)


def test_a_spelling_two_companies_share_names_neither():
    records = filing("a") + [dict(r, doc_stock_abbr="甲乙新能") for r in filing("b")]
    directory = CompanyDirectory(records)
    assert directory.named("甲乙新能的营业收入") == []
    assert directory.named("丙丁汽车股份有限公司的营业收入") == ["900002"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "2025 年甲乙新能和丙丁汽车的研发投入分别是多少？哪家更高？",
            ["2025 年甲乙新能的研发投入分别是多少？", "2025 年丙丁汽车的研发投入分别是多少？"],
        ),
        (
            "2026年上半年，甲乙新能、丙丁汽车两家公司的营业收入同比各是多少？",
            [
                "2026年上半年，甲乙新能的营业收入同比各是多少？",
                "2026年上半年，丙丁汽车的营业收入同比各是多少？",
            ],
        ),
        (
            "甲乙新能的营业收入是多少，丙丁汽车呢？",
            ["甲乙新能的营业收入是多少呢？", "的营业收入是多少，丙丁汽车呢？"],
        ),
        ("甲乙新能 2025 年的营业收入是多少？", []),
        ("JYNE 与 900001 的营业收入", []),  # Two spellings of one company.
    ],
)
def test_each_company_gets_the_question_without_the_others(question, expected):
    directory = CompanyDirectory(filing("a") + filing("b"))
    assert company_queries(question, directory.mentions(question)) == expected


def evidence(text, source="doc"):
    return dict(text=text, equivalent_sources=[dict(source_id=source, location=text)])


def test_interleave_takes_turns_and_folds_text_an_earlier_pick_holds():
    views = [
        [evidence("a1"), evidence("x", "doc-a")],
        [evidence("X", "doc-b"), evidence("b2")],
        [evidence("q1")],
    ]
    picked = interleave(views)
    # The second round's "x" is the first round's "X" again, so it only adds its source.
    assert [p["text"] for p in picked] == ["a1", "X", "q1", "b2"]
    folded = next(p for p in picked if p["text"] == "X")
    assert [s["source_id"] for s in folded["equivalent_sources"]] == ["doc-b", "doc-a"]
    assert [p["text"] for p in interleave(views, 2)] == ["a1", "X"]
    assert views[1][0]["equivalent_sources"] == [dict(source_id="doc-b", location="X")]


class CharTokenizer:
    def encode(self, text, **_):
        return list(text)


class CompanyIndex:
    """Dense search ranks company b's pages first unless the query names only company a."""

    def __init__(self, chunks):
        self.chunks, self.queries = chunks, []

    def search(self, query, top_k):
        self.queries.append(query)
        first = "doc-a" if "甲乙" in query and "丙丁" not in query else "doc-b"
        ordered = sorted(self.chunks, key=lambda c: c["metadata"]["source_id"] != first)
        return tuple(SearchHit(c["id"], i / 100) for i, c in enumerate(ordered[:top_k]))

    def close(self):
        pass


class RecordingReranker:
    def __init__(self):
        self.calls = []

    def score(self, query, texts):
        self.calls.append((query, len(texts)))
        return [0.0] * len(texts)


def library():
    records = filing("a", pages=8) + filing("b", pages=8)
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.LEGACY_PROFILE)
    return MemoryRepository(records, chunks)


@pytest.mark.parametrize("split", [False, True])
def test_a_split_question_hands_over_each_companys_best_in_turn(split):
    repository = library()
    index, reranker = CompanyIndex(repository.chunks()), RecordingReranker()
    service = RetrievalService(
        repository, index, candidate_k=12, reranker=reranker, query_split=split
    )
    question = "甲乙新能和丙丁汽车的营业收入分别是多少？"
    result = service.retrieve(question, 4, strategy="dense")
    sources = [e.source.source_id for e in result.evidence]
    raw = json.loads(result._legacy_json)
    if not split:
        assert set(sources) == {"doc-b"} and raw["queries"] == [question]
        assert reranker.calls == [(question, 12)]
        return
    assert raw["queries"] == [
        question,
        "甲乙新能的营业收入分别是多少？",
        "丙丁汽车的营业收入分别是多少？",
    ]
    assert index.queries == raw["queries"]
    # The question keeps the full pool; each company query adds its own smaller pool.
    assert reranker.calls == [(question, 12), (raw["queries"][1], 10), (raw["queries"][2], 10)]
    assert "doc-a" in sources and "doc-b" in sources
    assert "split by company into 2 queries" in raw["method"]


def test_a_question_naming_one_company_is_not_split():
    repository = library()
    index = CompanyIndex(repository.chunks())
    service = RetrievalService(repository, index, candidate_k=3, query_split=True)
    result = service.retrieve("JYNE 2025 年的营业收入是多少？", 3, strategy="dense")
    assert index.queries == ["JYNE 2025 年的营业收入是多少？"]
    assert "split by company" not in json.loads(result._legacy_json)["method"]


def test_a_split_hand_off_is_made_of_the_recorded_candidates():
    # The baseline evaluator requires every handed-over item among the candidates (#38).
    repository, seen = library(), []
    service = RetrievalService(
        repository,
        CompanyIndex(repository.chunks()),
        candidate_k=12,
        reranker=RecordingReranker(),
        query_split=True,
        observer=seen.append,
    )
    service.retrieve("甲乙新能和丙丁汽车的营业收入分别是多少？", 4, strategy="dense")
    [observed] = seen
    assert len(observed["selected"]) == 4 and len(observed["candidates"]) > 12
    assert all(item in observed["candidates"] for item in observed["selected"])


def _item(text, source):
    return dict(
        text=text, metadata=dict(source_id=source), equivalent_sources=[dict(source_id=source)]
    )


def _texts(items):
    return [item["text"] for item in items]


def test_covering_keeps_the_questions_hand_off_when_every_company_is_in_it():
    question = [_item("a1", "A"), _item("b1", "B"), _item("a2", "A")]
    owners = [({"A"}, [_item("a9", "A")]), ({"B"}, [_item("b9", "B")])]
    assert _texts(covering([question], owners, 3)) == ["a1", "b1", "a2"]


def test_a_missing_company_takes_the_lowest_place_that_can_give_way():
    # q58: the question's own five held no item of the third company.
    question = [
        _item(t, s) for t, s in (("a1", "A"), ("a2", "A"), ("a3", "A"), ("b1", "B"), ("b2", "B"))
    ]
    owners = [({"A"}, []), ({"B"}, []), ({"C"}, [_item("b1", "B"), _item("c1", "C")])]
    assert _texts(covering([question], owners, 5)) == ["a1", "a2", "a3", "b1", "c1"]
    two = [({"A"}, []), ({"B"}, [_item("b1", "B")])]
    assert _texts(covering([question[:3]], two, 3)) == ["a1", "a2", "b1"]


def test_no_company_loses_its_only_item_to_another():
    question = [_item("a1", "A"), _item("b1", "B")]
    owners = [({"A"}, []), ({"B"}, []), ({"C"}, [_item("c1", "C")])]
    assert _texts(covering([question], owners, 2)) == ["a1", "b1"]


def test_a_short_question_view_is_filled_from_the_company_views():
    owners = [({"A"}, [_item("a1", "A")]), ({"B"}, [_item("b1", "B")])]
    assert _texts(covering([[_item("a1", "A")], owners[0][1], owners[1][1]], owners, 3)) == [
        "a1",
        "b1",
    ]
