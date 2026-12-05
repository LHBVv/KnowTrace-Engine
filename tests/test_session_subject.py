"""An agent's searches keep a follow-up's conversation subject."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_query_split import CharTokenizer, filing
from test_retrieval_filter import FilteringIndex

from kb_agent.agents.planner import planning_view
from kb_agent.retrieval import parent_child
from kb_agent.retrieval.local_demo import make_chunks
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage.memory import MemoryRepository


def library():
    """Two self-made companies' filings, with the identity fields a tool session checks."""
    records = filing("a", pages=6) + filing("b", pages=6)
    for record in records:
        record.update(doc_id=record["source_id"], document_revision=1,
                      position_id=f"{record['source_id']}#{record['location']}")  # fmt: skip
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.LEGACY_PROFILE)
    by_location = {(r["source_id"], r["location"]): r for r in records}
    for chunk in chunks:
        meta = chunk["metadata"]
        record = by_location[(meta["source_id"], meta["location"])]
        meta.update({k: record[k] for k in ("doc_id", "document_revision", "position_id")})
    return MemoryRepository(records, chunks)


SUBJECT = "前五名供应商呢？\n指代语境（来自先前问题，非事实证据）：2025 年丙丁汽车前五名客户合计销售金额是多少？"


def session_and_index():
    repository = library()
    repository.corpus_id = "corpus-10"  # a tool session names its corpus
    index = FilteringIndex(repository.chunks())
    service = RetrievalService(repository, index, candidate_k=4, retrieval_filter="company")
    session = service.tool_session(validate_current=lambda corpus_id: None)
    b_chunks = frozenset(
        c["id"] for c in repository.chunks() if c["metadata"]["source_id"] == "doc-b"
    )
    return session, index, b_chunks


def search(session, tool, query):
    return session.execute(dict(tool=tool, arguments=dict(query=query)))["data"]


def test_a_query_naming_no_company_searches_the_subjects_filings_and_says_so():
    session, index, b_chunks = session_and_index()
    session.set_subject(SUBJECT)
    for tool, kind in (("vector_search", "dense"), ("keyword_search", "keyword")):
        data = search(session, tool, "前五名供应商 合计采购金额")
        assert index.calls[-1] == (kind, "前五名供应商 合计采购金额", b_chunks)
        assert data["scope"] == dict(source="conversation", companies=["900002"], documents=1)
        assert data["returned"] == len(data["hits"]) >= 1


def test_a_query_naming_a_company_and_a_session_without_subject_are_searched_as_before():
    session, index, _ = session_and_index()
    # No subject: an unscoped search, and the result has no scope field.
    data = search(session, "vector_search", "前五名供应商 合计采购金额")
    assert index.calls[-1] == ("dense", "前五名供应商 合计采购金额", None)
    assert "scope" not in data
    session.set_subject(SUBJECT)
    # The planner names a company itself: its query decides, as before.
    data = search(session, "vector_search", "甲乙新能 前五名供应商")
    assert index.calls[-1] == ("dense", "甲乙新能 前五名供应商", None) and "scope" not in data
    # Clearing the subject restores unscoped searches.
    session.set_subject(None)
    search(session, "vector_search", "前五名供应商")
    assert index.calls[-1][2] is None


def test_the_planner_sees_the_scope_only_when_a_search_was_scoped():
    session, _, _ = session_and_index()
    session.set_subject(SUBJECT)
    scoped = dict(action=dict(tool="vector_search", arguments=dict(query="前五名供应商")),
                  result=dict(data=search(session, "vector_search", "前五名供应商")))  # fmt: skip
    plain = dict(action=dict(tool="vector_search", arguments=dict(query="丙丁汽车")),
                 result=dict(data=search(session, "vector_search", "丙丁汽车")))  # fmt: skip
    projected = planning_view([scoped, plain])
    assert projected[0]["data"]["scope"]["companies"] == ["900002"]
    assert "scope" not in projected[1]["data"]
