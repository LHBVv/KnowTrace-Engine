"""#88: a query naming the library's companies searches only their filings."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_persistent_index import FakeCollection, FakeFactory, SyntheticEmbedding, make_snapshot
from test_query_split import CharTokenizer, RecordingReranker, filing

from kb_agent.retrieval import parent_child, persistent
from kb_agent.retrieval.companies import (
    CompanyDirectory,
    event_types,
    months,
    periods,
    report_types,
)
from kb_agent.retrieval.interfaces import RetrievalError, SearchHit
from kb_agent.retrieval.keyword import KeywordHit, KeywordIndex, build_keyword
from kb_agent.retrieval.local_demo import make_chunks
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage.memory import MemoryRepository


def test_periods_are_the_years_named_and_whether_a_half_year_is_asked():
    assert periods("持股比例，2024 年年报和 2025 年年报各列示为多少？")[0] == {2024, 2025}
    assert periods("2024 年和 2025 年的研发投入各是多少？") == ({2024, 2025}, False)
    assert periods("2026年上半年营业收入同比增减多少？") == ({2026}, True)
    assert periods("截至2026年6月30日的总资产") == ({2026}, False)
    assert periods("1-6月营业收入") == (set(), True)
    assert periods("营业收入 12,025 年") == (set(), False)  # Part of a longer number.


def filings():
    """Company a: 2024 and 2025 annual reports and a 2026 half-year report; company b: one."""
    records = []
    for year, kind in ((2024, "annual"), (2025, "annual"), (2026, "half")):
        records += [
            dict(r, source_id=f"doc-a-{year}", doc_report_year=year, doc_report_type=kind)
            for r in filing("a")
        ]
    return records + filing("b")


@pytest.mark.parametrize(
    ("question", "sources", "period"),
    [
        (
            "甲乙新能 2025 年的营业收入",
            {"doc-a-2025"},
            dict(years=[2025], half=False, matched=True),
        ),
        (
            "甲乙新能 2026 年上半年的营业收入",
            {"doc-a-2026"},
            dict(years=[2026], half=True, matched=True),
        ),
        ("甲乙新能 2024 年和 2025 年的研发投入", {"doc-a-2024", "doc-a-2025"}, None),
        # A period the library lacks keeps the company's filings instead of none.
        (
            "甲乙新能 2025 年上半年的营业收入",
            {"doc-a-2024", "doc-a-2025", "doc-a-2026"},
            dict(years=[2025], half=True, matched=False),
        ),
        ("甲乙新能与 BDQC 的营业收入", {"doc-a-2024", "doc-a-2025", "doc-a-2026", "doc-b"}, None),
    ],
)
def test_the_scope_is_the_named_companies_narrowed_to_the_named_periods(question, sources, period):
    directory = CompanyDirectory(filings())
    scope = directory.scope(question, by_period=True)
    assert scope["sources"] == sources
    if period is not None:
        assert scope["period"] == period
    # Without by_period every filing of the named companies stays.
    assert directory.scope(question)["period"] is None
    assert directory.scope("2025 年的营业收入是多少？") is None


def test_report_types_are_named_types_and_half_year_words_are_not_annual():
    assert report_types("甲乙新能 2025 年报里的研发投入") == {"annual"}
    assert report_types("2026 年半年度报告的营业收入") == {"half"}
    assert report_types("半年报和年报各披露了什么") == {"half", "annual"}
    assert report_types("三季报的净利润") == {"q3"}
    assert report_types("2025 年度营业收入") == set()  # A year, not a report type.


@pytest.mark.parametrize(
    ("question", "sources", "kinds"),
    [
        # No year: the type alone narrows.
        ("甲乙新能半年度报告里的营业收入", {"doc-a-2026"}, dict(kinds=["half"], matched=True)),
        (
            "甲乙新能年报里的研发投入",
            {"doc-a-2024", "doc-a-2025"},
            dict(kinds=["annual"], matched=True),
        ),
        # Year and type together.
        ("甲乙新能 2025 年报的研发投入", {"doc-a-2025"}, dict(kinds=["annual"], matched=True)),
        # A type the library lacks keeps the period's filings.
        (
            "甲乙新能三季报的净利润",
            {"doc-a-2024", "doc-a-2025", "doc-a-2026"},
            dict(kinds=["q3"], matched=False),
        ),
    ],
)
def test_by_type_narrows_to_the_named_report_types(question, sources, kinds):
    directory = CompanyDirectory(filings())
    scope = directory.scope(question, by_period=True, by_type=True)
    assert scope["sources"] == sources and scope["report_types"] == kinds
    # Without by_type the record is unchanged.
    assert "report_types" not in directory.scope(question, by_period=True)


def test_keyword_hits_are_limited_to_the_given_chunks_and_keep_their_scores(tmp_path):
    chunks = [
        dict(id=f"c{i}", text=text)
        for i, text in enumerate(("营业收入增长", "营业收入下降", "研发投入"), 1)
    ]
    build_keyword(tmp_path / "k.sqlite3", chunks, "binding")
    index = KeywordIndex(tmp_path / "k.sqlite3", binding="binding", chunk_ids=["c1", "c2", "c3"])
    try:
        everything = {hit.chunk_id: hit.score for hit in index.search("营业收入", 5)}
        limited = index.search("营业收入", 5, within=frozenset({"c2", "c3"}))
        assert [hit.chunk_id for hit in limited] == ["c2"]
        assert limited[0].score == everything["c2"]  # Term statistics of the whole index.
    finally:
        index.close()


def test_both_dense_searches_return_only_the_given_chunks(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    encoder = SyntheticEmbedding()
    repo = make_snapshot(tmp_path, encoder, ("库存甲", "报销乙", "库存丙", "报销丁"))
    factory = FakeFactory()
    persistent.IndexStore(tmp_path, client_factory=factory).build(repo, encoder).close()
    ids = sorted(c["id"] for c in repo.chunks())
    within = frozenset(ids[1:3])
    exact = persistent.IndexStore(tmp_path, client_factory=factory, exact=True).open(repo, encoder)
    try:
        assert exact.supports_within is True
        assert {h.chunk_id for h in exact.search("库存", 4, within=within)} == within
        with pytest.raises(RetrievalError, match="RETRIEVAL_INVALID"):
            exact.search("库存", 4, within=frozenset({"not-a-chunk"}))
        assert {h.chunk_id for h in exact.keyword_search("库存", 4, within=within)} <= within
    finally:
        exact.close()
    asked = []

    def query(self, *, query_embeddings, n_results, include, ids=None):
        asked.append(ids)
        found = FakeCollection.original(
            self, query_embeddings=query_embeddings, n_results=99, include=include
        )
        keep = [
            (i, d)
            for i, d in zip(found["ids"][0], found["distances"][0], strict=True)
            if ids is None or i in ids
        ]
        return dict(
            ids=[[i for i, _ in keep[:n_results]]], distances=[[d for _, d in keep[:n_results]]]
        )

    monkeypatch.setattr(FakeCollection, "original", FakeCollection.query, raising=False)
    monkeypatch.setattr(FakeCollection, "query", query)
    approximate = persistent.IndexStore(tmp_path, client_factory=factory).open(repo, encoder)
    try:
        assert {h.chunk_id for h in approximate.search("库存", 4, within=within)} == within
        assert asked == [sorted(within)]
    finally:
        approximate.close()


class FilteringIndex:
    """Dense and keyword search in stored order, limited to ``within`` when given."""

    supports_within = True

    def __init__(self, chunks):
        self.chunks, self.calls = chunks, []

    def _limited(self, within):
        return [c for c in self.chunks if within is None or c["id"] in within]

    def search(self, query, top_k, within=None):
        self.calls.append(("dense", query, within))
        return tuple(
            SearchHit(c["id"], i / 100) for i, c in enumerate(self._limited(within)[:top_k])
        )

    def keyword_search(self, query, top_k, within=None):
        self.calls.append(("keyword", query, within))
        return tuple(KeywordHit(c["id"], 1.0) for c in self._limited(within)[:top_k])

    def close(self):
        pass


def library():
    records = filing("a", pages=6) + filing("b", pages=6)
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.LEGACY_PROFILE)
    return MemoryRepository(records, chunks)


def test_a_filtered_query_searches_only_the_named_companys_filings():
    repository, seen = library(), []
    index = FilteringIndex(repository.chunks())
    service = RetrievalService(
        repository,
        index,
        candidate_k=4,
        keyword_fusion=True,
        retrieval_filter="company",
        observer=seen.append,
    )
    result = service.retrieve("丙丁汽车的营业收入是多少？", 3, strategy="dense")
    b_chunks = frozenset(
        c["id"] for c in repository.chunks() if c["metadata"]["source_id"] == "doc-b"
    )
    assert [call[2] for call in index.calls] == [b_chunks, b_chunks]
    assert {e.source.source_id for e in result.evidence} == {"doc-b"}
    raw = json.loads(result._legacy_json)
    assert raw["scopes"] == [dict(companies=["900002"], documents=1, period=None)]
    assert "searched the named companies' filings" in raw["method"]
    assert seen[0]["scopes"] == raw["scopes"]


def test_without_a_named_company_or_a_filtering_index_nothing_is_filtered():
    repository, seen = library(), []
    index = FilteringIndex(repository.chunks())
    service = RetrievalService(
        repository, index, candidate_k=4, retrieval_filter="company", observer=seen.append
    )
    result = service.retrieve("营业收入是多少？", 3, strategy="dense")
    assert index.calls == [("dense", "营业收入是多少？", None)]
    assert "scopes" not in json.loads(result._legacy_json) and "scopes" not in seen[0]

    class Plain(FilteringIndex):
        supports_within = False

    plain = Plain(repository.chunks())
    RetrievalService(repository, plain, candidate_k=4, retrieval_filter="company").retrieve(
        "丙丁汽车的营业收入是多少？", 3, strategy="dense"
    )
    assert plain.calls == [("dense", "丙丁汽车的营业收入是多少？", None)]
    with pytest.raises(RetrievalError, match="RETRIEVAL_INVALID"):
        RetrievalService(repository, index, retrieval_filter="everything")


def test_split_queries_each_search_their_own_companys_filings():
    repository = library()
    index = FilteringIndex(repository.chunks())
    service = RetrievalService(
        repository,
        index,
        candidate_k=4,
        reranker=RecordingReranker(),
        query_split=True,
        retrieval_filter="company",
    )
    result = service.retrieve("甲乙新能和丙丁汽车的营业收入分别是多少？", 4, strategy="dense")
    by_source = {
        s: frozenset(c["id"] for c in repository.chunks() if c["metadata"]["source_id"] == s)
        for s in ("doc-a", "doc-b")
    }
    assert [call[2] for call in index.calls] == [
        by_source["doc-a"] | by_source["doc-b"],
        by_source["doc-a"],
        by_source["doc-b"],
    ]
    assert [s["companies"] for s in json.loads(result._legacy_json)["scopes"]] == [
        ["900001", "900002"],
        ["900001"],
        ["900002"],
    ]


def dated_filings():
    """filings() plus company a's dated documents (#90)."""
    records = filings()
    for source, kind, date, event in (
        ("doc-a-dividend", "announcement", "2026-06-22", "dividend"),
        ("doc-a-buyback", "announcement", "2025-12-25", "buyback"),
        ("doc-a-ir", "ir_record", "2026-09-30", None),
        ("doc-a-ipo", "prospectus", "2018-05-28", None),
    ):
        meta = dict(doc_report_type=kind, doc_announce_date=date)
        if event:
            meta["doc_event_type"] = event
        records += [dict(r, source_id=source, **meta) for r in filing("a")]
    return records


@pytest.mark.parametrize(
    ("question", "sources"),
    [
        # A dated document belongs to its year and the year before: the 2025 dividend is
        # announced in 2026.
        (
            "甲乙新能 2025 年的分红",
            {"doc-a-2025", "doc-a-dividend", "doc-a-buyback", "doc-a-ir"},
        ),
        # The half-year qualifier narrows the reports only.
        ("甲乙新能 2026 年上半年的情况", {"doc-a-2026", "doc-a-dividend", "doc-a-ir"}),
        # A prospectus reports on up to three years before it is signed.
        ("甲乙新能 2016 年的营业收入", {"doc-a-ipo"}),
    ],
)
def test_dated_documents_belong_to_their_year_and_the_year_before(question, sources):
    assert CompanyDirectory(dated_filings()).scope(question, by_period=True)["sources"] == sources


def test_events_and_months_the_question_names():
    assert event_types("甲乙新能的分红和回购") == {"dividend", "buyback"}
    assert event_types("比亚迪 2026 年 9 月产销快报的销量") == {"operating_data"}
    assert event_types("2025 年营业收入") == set()
    assert months("2026 年 9 月 29 日的投资者关系活动") == {(2026, 9)}
    assert months("2026年1-9月营业收入") == set()  # A range, not a month.
    assert months("截至2026年6月30日的总资产") == set()  # A balance date.
    assert months("2026年13月") == set()
    assert report_types("宁德时代招股说明书里的发行价") == {"prospectus"}
    assert report_types("海康威视投资者关系活动记录表") == {"ir_record"}


@pytest.mark.parametrize(
    ("question", "sources", "extra"),
    [
        # An event drops the announcements of other events; reports and records stay.
        (
            "甲乙新能的分红",
            {"doc-a-2024", "doc-a-2025", "doc-a-2026", "doc-a-dividend", "doc-a-ir", "doc-a-ipo"},
            dict(events=dict(kinds=["dividend"], matched=True)),
        ),
        # A month keeps the dated documents of that month or the next.
        (
            "甲乙新能 2026 年 9 月的投资者关系活动",
            {"doc-a-ir"},
            dict(months=dict(months=["2026-09"], matched=True)),
        ),
        (
            "甲乙新能 2025 年 11 月的回购",
            {"doc-a-2025", "doc-a-buyback"},
            dict(months=dict(months=["2025-11"], matched=True)),
        ),
        # A balance date is not a month to narrow to.
        ("截至2025年12月31日甲乙新能回购了多少股", {"doc-a-2025", "doc-a-buyback", "doc-a-ir"}, {}),
    ],
)
def test_by_type_narrows_dated_documents_by_event_and_month(question, sources, extra):
    directory = CompanyDirectory(dated_filings())
    scope = directory.scope(question, by_period=True, by_type=True)
    assert scope["sources"] == sources
    assert all(scope[k] == v for k, v in extra.items())
    without = directory.scope(question, by_period=True)
    assert "events" not in without and "months" not in without


def test_a_filing_without_a_stock_code_joins_the_company_of_its_full_name():
    # #90: a prospectus predates the listing and states no code; keyed by its full name it
    # would share that name with the coded company, and neither would keep the spelling.
    prospectus = [
        {k: v for k, v in r.items() if k not in {"doc_stock_code", "doc_stock_abbr"}}
        | dict(source_id="doc-a-ipo", doc_report_type="prospectus", doc_announce_date="2018-05-28")
        for r in filing("a")
    ]
    directory = CompanyDirectory(filings() + prospectus)
    key = directory.named("甲乙新能招股说明书里的发行价格")[0]
    assert "doc-a-ipo" in directory.companies[key].sources
    assert len(directory.companies) == 2
    scope = directory.scope("甲乙新能招股说明书里的发行价格", by_period=True, by_type=True)
    assert scope["sources"] == {"doc-a-ipo"}


def test_a_dated_document_whose_date_was_not_read_stays_in_every_years_scope():
    records = filings() + [
        dict(r, source_id="doc-a-undated", doc_report_type="announcement", doc_event_type="other")
        for r in filing("a")
    ]
    scope = CompanyDirectory(records).scope("甲乙新能 2025 年的营业收入", by_period=True)
    assert scope["sources"] == {"doc-a-2025", "doc-a-undated"}
