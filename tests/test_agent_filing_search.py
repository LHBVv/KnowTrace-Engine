"""#91 follow-up (11-04): search_each_filing searches one company's filings one by one."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_query_split import CharTokenizer, filing
from test_retrieval_filter import FilteringIndex

from kb_agent.agents.handles import PlannerHandles
from kb_agent.agents.planner import planning_view
from kb_agent.agents.tools import ToolError
from kb_agent.retrieval import parent_child
from kb_agent.retrieval.local_demo import make_chunks
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage.memory import MemoryRepository

# Company a: annual 2024 and 2025, half-year 2026; company b: annual 2025.
FILINGS = [("a", 2024, "annual"), ("a", 2025, "annual"), ("a", 2026, "half"), ("b", 2025, "annual")]
from kb_agent.agents.tools import FilingSearchArguments


def library():
    records = []
    for key, year, kind in FILINGS:
        source = f"doc-{key}-{year}-{kind}"
        for record in filing(key, pages=4):
            record.update(
                doc_report_year=year,
                doc_report_type=kind,
                source_id=source,
                source=f"{record['doc_stock_code']}_{year}_{kind}.pdf",
                doc_id=source,
                document_revision=1,
                position_id=f"{source}#{record['location']}",
            )
            records.append(record)
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.LEGACY_PROFILE)
    by_location = {(r["source_id"], r["location"]): r for r in records}
    for chunk in chunks:
        meta = chunk["metadata"]
        record = by_location[(meta["source_id"], meta["location"])]
        meta.update({k: record[k] for k in ("doc_id", "document_revision", "position_id")})
    repository = MemoryRepository(records, chunks)
    repository.corpus_id = "corpus-each"
    return repository


def session(**options):
    repository = library()
    index = FilteringIndex(repository.chunks())
    service = RetrievalService(repository, index, candidate_k=4)
    return service.tool_session(
        validate_current=lambda c: None, filing_search=True, **options
    ), index


def each(tool_session, **arguments):
    action = dict(tool="search_each_filing", arguments=dict(query="营业收入", **arguments))
    return tool_session.execute(action)["data"]


def test_each_filing_of_the_years_asked_gives_its_own_pages_newest_first():
    tool_session, index = session()
    data = each(tool_session, company="甲乙新能", years=[2024, 2025, 2026])
    assert [(f["year"], f["kind"]) for f in data["filings"]] == [
        (2026, "half"),
        (2025, "annual"),
        (2024, "annual"),
    ]
    assert data["company"] == "甲乙新能" and data["filings_total"] == 3
    docs = [hit["doc_id"] for hit in data["hits"]]
    assert set(docs) == {"doc-a-2025-annual", "doc-a-2024-annual", "doc-a-2026-half"}
    assert all(docs.count(d) <= 2 for d in set(docs))
    # Each filing was searched within its own chunks, keyword and vector.
    assert {kind for kind, _, within in index.calls if within} == {"keyword", "dense"}
    # The hits are locators the planner can read.
    read = tool_session.execute(
        dict(tool="read_context", arguments=dict(ref_id=data["hits"][0]["ref_id"]))
    )["data"]
    assert read["context"]["doc_id"] == docs[0]


def test_years_and_kinds_narrow_and_an_unknown_company_is_refused_as_an_observation():
    tool_session, _ = session()
    data = each(tool_session, company="900001", years=[2025])
    assert [(f["year"], f["kind"]) for f in data["filings"]] == [(2025, "annual")]
    data = each(tool_session, company="甲乙新能", kinds=["half"])
    assert [(f["year"], f["kind"]) for f in data["filings"]] == [(2026, "half")]
    data = each(tool_session, company="没有这家公司")
    assert data["refused"] == "COMPANY_NOT_IN_LIBRARY" and data["hits"] == []


def test_every_filing_kind_can_be_asked_for_at_once():
    # #123: the prompt lists eight kinds; a limit of four failed the first step of 27 turns.
    kinds = ["annual", "half", "q1", "q3", "announcement", "prospectus", "ir_record", "market"]
    assert FilingSearchArguments(query="营业收入", company="甲乙新能", kinds=kinds).kinds == kinds


def test_the_planner_sees_the_filings_and_reads_the_hits_by_alias():
    tool_session, _ = session()
    action = dict(tool="search_each_filing", arguments=dict(query="营业收入", company="甲乙新能"))
    history = [dict(action=action, result=tool_session.execute(action))]
    view = PlannerHandles(history).project(planning_view(history))[0]["data"]
    assert view["hits"][0]["ref_id"] == "L1" and view["hits"][0]["doc_id"] == "D1"
    assert len(view["filings"]) == 3 and "score" not in json.dumps(view["hits"])


def test_off_the_action_is_not_accepted():
    repository = library()
    service = RetrievalService(repository, FilteringIndex(repository.chunks()), candidate_k=4)
    plain = service.tool_session(validate_current=lambda c: None)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        each(plain, company="甲乙新能")


def test_a_specialist_searches_only_its_document_types():
    tool_session, _ = session(documents=frozenset({"annual"}))
    data = each(tool_session, company="甲乙新能", years=[2024, 2025, 2026])
    assert [(f["year"], f["kind"]) for f in data["filings"]] == [(2025, "annual"), (2024, "annual")]


def test_a_company_with_none_of_those_types_keeps_its_filings():
    tool_session, _ = session(documents=frozenset({"announcement"}))
    data = each(tool_session, company="甲乙新能", years=[2025])
    assert [f["kind"] for f in data["filings"]] == ["annual"]
