"""#91 follow-up (11-04): the agent's own searches keep to the companies their query names."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_retrieval_filter import FilteringIndex
from test_session_subject import SUBJECT, library, search

from kb_agent.agents.tools import ToolError
from kb_agent.retrieval.service import RetrievalService


def session_and_chunks(search_filter):
    repository = library()
    repository.corpus_id = "corpus-91"
    index = FilteringIndex(repository.chunks())
    service = RetrievalService(repository, index, candidate_k=4)
    session = service.tool_session(
        validate_current=lambda corpus_id: None,
        **({"search_filter": search_filter} if search_filter else {}),
    )
    chunks = {
        name: frozenset(
            c["id"] for c in repository.chunks() if c["metadata"]["source_id"] == f"doc-{name}"
        )
        for name in "ab"
    }
    return session, index, chunks


def test_a_query_naming_a_company_searches_only_its_filings():
    session, index, chunks = session_and_chunks("company")
    for tool, kind in (("vector_search", "dense"), ("keyword_search", "keyword")):
        data = search(session, tool, "甲乙新能 营业收入")
        assert index.calls[-1] == (kind, "甲乙新能 营业收入", chunks["a"])
        assert data["scope"] == dict(source="query", companies=["900001"], documents=1)
        assert {hit["doc_id"] for hit in data["hits"]} == {"doc-a"}


def test_a_query_naming_no_company_is_unfiltered_unless_a_subject_scopes_it():
    session, index, chunks = session_and_chunks("company_period")
    data = search(session, "vector_search", "营业收入")
    assert index.calls[-1] == ("dense", "营业收入", None) and "scope" not in data
    session.set_subject(SUBJECT)
    data = search(session, "vector_search", "前五名供应商")
    assert index.calls[-1] == ("dense", "前五名供应商", chunks["b"])
    assert data["scope"]["source"] == "conversation"


def test_off_keeps_searches_as_before_and_unknown_filters_are_refused():
    session, index, _ = session_and_chunks(None)
    data = search(session, "vector_search", "甲乙新能 营业收入")
    assert index.calls[-1] == ("dense", "甲乙新能 营业收入", None) and "scope" not in data
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        session_and_chunks("everything")
