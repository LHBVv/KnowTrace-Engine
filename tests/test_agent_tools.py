"""M3 local tools against synthetic persistent content, with no model loads."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_library_qa import library as library_fixture
from test_library_qa import publish_next
from test_persistent_index import make_snapshot

from kb_agent.agents.tools import ToolError, ToolLimits, action_schema
from kb_agent.retrieval.interfaces import SearchHit
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.storage.catalog import Catalog

library = library_fixture


def call(session, tool, **arguments):
    return session.execute(dict(tool=tool, arguments=arguments))["data"]


@pytest.fixture
def engine(library):
    settings, embedding, indexes, _ = library
    with LibraryRetriever(
        settings,
        embedder=embedding,
        indexes=indexes,
        reranker_factory=lambda _: pytest.fail("Tool unexpectedly loaded reranker"),
    ) as result:
        yield result


def located(session, tool="keyword_search"):
    return call(session, tool, query="AX-17 库存")["hits"][0]


def read(session, ref):
    return call(session, "read_context", ref_id=ref["ref_id"])["context"]


def test_tools_search_navigate_read_and_finish_without_building(engine, library, monkeypatch):
    settings, embedding, indexes, repository = library
    before = (embedding.document_calls, embedding.query_calls)
    monkeypatch.setattr(indexes, "build", lambda *a: pytest.fail("Tool built indexes"))
    session = engine.tool_session()
    ref = located(session)
    assert ref["score_type"] == "bm25" and embedding.query_calls == before[1]
    vector = located(session, "vector_search")
    assert vector["score_type"] == "cosine_distance" and embedding.query_calls == before[1] + 1
    outline = call(session, "document_outline", doc_id=ref["doc_id"], limit=1)
    assert outline["total"] == 2 and outline["next_offset"] == 1
    context = read(session, outline["positions"][0])
    record = repository.get_record(ref["doc_id"], context["source"]["location"])
    assert context["text"] == record["text"]
    assert (
        context["source"]["record_text_sha256"]
        == hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
    )
    assert context["doc_id"] == ref["doc_id"] and context["document_revision"] == 1
    selected = call(session, "finish", status="sufficient", context_ids=[context["context_id"]])
    assert selected["contexts"] == [context]
    assert embedding.document_calls == before[0]
    assert not (settings.data_dir / "synthetic-source-never-opened").exists()
    assert "source_path" not in json.dumps(selected) and str(settings.data_dir) not in json.dumps(
        selected
    )
    with Catalog(settings.data_dir) as catalog:
        assert catalog.snapshot().corpus_id == repository.corpus_id
    with pytest.raises(ToolError, match="TOOL_SESSION_CLOSED"):
        located(session)


@pytest.mark.parametrize(
    "status,decision,has_context",
    [
        ("insufficient", "answer_ready", True),
        ("insufficient", "source_gap", True),
        ("sufficient", "lookup_incomplete", False),
        ("sufficient", "answer_ready", False),
        ("sufficient", "source_gap", False),
        ("insufficient", "lookup_incomplete", True),
        ("sufficient", "unknown", True),
    ],
)
def test_worker_rejects_conflicting_decision_status_or_contexts(
    engine, status, decision, has_context
):
    session = engine.tool_session()
    try:
        context = read(session, located(session))
        with pytest.raises(ToolError, match="TOOL_INVALID"):
            call(
                session,
                "finish",
                status=status,
                decision=decision,
                context_ids=[context["context_id"]] if has_context else [],
            )
    finally:
        session.close()


@pytest.mark.parametrize(
    "action",
    [
        {"tool": "delete_document", "arguments": {}},
        {"tool": "vector_search", "arguments": {"query": "库存", "path": "C:/secret"}},
        {"tool": "vector_search", "arguments": {"query": ""}},
        {"tool": "vector_search", "arguments": {"query": " "}},
        {"tool": "vector_search", "arguments": {"query": "a" * 1001}},
        *[
            {"tool": "keyword_search", "arguments": {"query": "库存", "top_k": value}}
            for value in (True, 1.5, "1", 0, 6)
        ],
        {"tool": "read_context", "arguments": {"ref_id": "C:/secret"}},
        {"tool": "document_outline", "arguments": {"doc_id": "sql", "limit": 1}},
        {"tool": "finish", "arguments": {"status": "sufficient", "context_ids": []}},
        {"tool": "keyword_search", "arguments": {"query": "库存"}, "extra": True},
    ],
)
def test_invalid_actions_never_search_or_read(engine, monkeypatch, action):
    session = engine.tool_session()
    monkeypatch.setattr(session.repository, "get_record", lambda *a: pytest.fail("Read text"))
    monkeypatch.setattr(session.index, "search", lambda *a: pytest.fail("Searched vectors"))
    monkeypatch.setattr(
        session.index, "keyword_search", lambda *a: pytest.fail("Searched keywords")
    )
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        session.execute(action)


@pytest.mark.parametrize(
    "tool", ["keyword_search", "vector_search", "read_context", "document_outline", "finish"]
)
def test_live_deletion_invalidates_every_tool(engine, library, tool):
    settings, _, _, repository = library
    session = engine.tool_session()
    ref = located(session)
    context = read(session, ref)
    with Catalog(settings.data_dir) as catalog:
        catalog._connection.execute(
            "UPDATE documents SET deleted=1 WHERE doc_id=?", (repository.records()[0]["doc_id"],)
        )
        catalog._connection.commit()
    arguments = {
        "keyword_search": {"query": "库存"},
        "vector_search": {"query": "库存"},
        "read_context": {"ref_id": ref["ref_id"]},
        "document_outline": {"doc_id": ref["doc_id"]},
        "finish": {"status": "sufficient", "context_ids": [context["context_id"]]},
    }[tool]
    with pytest.raises(ToolError, match="LIBRARY_CORPUS_CHANGED"):
        call(session, tool, **arguments)
    with pytest.raises(ToolError, match="TOOL_SESSION_CLOSED"):
        located(session)


@pytest.mark.parametrize("change", ["update", "delete"])
def test_update_and_deleted_document_cannot_reuse_a_cached_context(engine, library, change):
    settings, embedding, _, _ = library
    session = engine.tool_session()
    ref = located(session)
    if change == "update":
        publish_next(settings, embedding)
    else:
        with Catalog(settings.data_dir) as catalog:
            catalog._connection.execute("UPDATE documents SET deleted=1")
            catalog._connection.commit()
    with pytest.raises(ToolError, match="LIBRARY_CORPUS_CHANGED"):
        read(session, ref)


def test_deletion_is_checked_before_a_cached_read(engine, library, monkeypatch):
    settings, _, _, repository = library
    session = engine.tool_session()
    ref = located(session)
    with Catalog(settings.data_dir) as catalog:
        catalog._connection.execute(
            "UPDATE documents SET deleted=1 WHERE doc_id=?", (repository.records()[0]["doc_id"],)
        )
        catalog._connection.commit()
    monkeypatch.setattr(
        session.repository, "get_record", lambda *a: pytest.fail("Read deleted text")
    )
    with pytest.raises(ToolError, match="LIBRARY_CORPUS_CHANGED"):
        read(session, ref)


def test_change_inside_search_drops_the_entire_result(engine, library, monkeypatch):
    settings, _, _, repository = library
    session = engine.tool_session()
    search = session.index.keyword_search

    def revoke(*args):
        hits = search(*args)
        with Catalog(settings.data_dir) as catalog:
            catalog._connection.execute(
                "UPDATE documents SET deleted=1 WHERE doc_id=?",
                (repository.records()[0]["doc_id"],),
            )
            catalog._connection.commit()
        return hits

    monkeypatch.setattr(session.index, "keyword_search", revoke)
    with pytest.raises(ToolError, match="LIBRARY_CORPUS_CHANGED"):
        located(session)
    assert not session._locators and not session._contexts


def test_request_scoped_handles_and_detached_results(engine):
    first, second = engine.tool_session(), engine.tool_session()
    ref = located(first)
    context = read(first, ref)
    with pytest.raises(ToolError, match="TOOL_TARGET_NOT_FOUND"):
        read(second, ref)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        call(second, "finish", status="sufficient", context_ids=[context["context_id"]])
    context["text"] = "forged"
    selected = call(first, "finish", status="sufficient", context_ids=[context["context_id"]])
    assert "forged" not in selected["contexts"][0]["text"]


def test_visibility_hook_applies_to_navigation_and_cached_contexts(engine):
    allowed = {True}
    session = engine.tool_session(permitted_document=lambda _: bool(allowed))
    ref = located(session)
    allowed.clear()
    with pytest.raises(ToolError, match="LIBRARY_ACCESS_BLOCKED"):
        read(session, ref)
    hidden = engine.tool_session(permitted_document=lambda _: False)
    assert call(hidden, "keyword_search", query="库存")["hits"] == []
    with pytest.raises(ToolError, match="TOOL_TARGET_NOT_FOUND"):
        call(hidden, "document_outline", doc_id=ref["doc_id"])


def test_output_and_call_budgets_are_checked_without_publishing_handles(engine):
    small = engine.tool_session(limits=ToolLimits(max_result_bytes=100))
    with pytest.raises(ToolError, match="TOOL_RESULT_TOO_LARGE"):
        located(small)
    assert not small._locators and not small._seen_docs
    exhausted = engine.tool_session(limits=ToolLimits(max_calls=1))
    located(exhausted)
    with pytest.raises(ToolError, match="TOOL_BUDGET_EXCEEDED"):
        located(exhausted)
    total = engine.tool_session(limits=ToolLimits(max_total_bytes=1))
    with pytest.raises(ToolError, match="TOOL_BUDGET_EXCEEDED"):
        located(total)
    assert not total._locators


def test_successful_output_counts_toward_later_cumulative_limit(engine):
    action = dict(tool="keyword_search", arguments=dict(query="AX-17 库存"))
    probe = engine.tool_session().execute(action)
    size = len(json.dumps(probe, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    session = engine.tool_session(limits=ToolLimits(max_total_bytes=size + 10))
    session.execute(action)
    previous = dict(session._locators)
    with pytest.raises(ToolError, match="TOOL_BUDGET_EXCEEDED"):
        session.execute(action)
    assert session._bytes == size and session._locators == previous


def test_invalid_action_consumes_the_call_budget(engine):
    session = engine.tool_session(limits=ToolLimits(max_calls=1))
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        call(session, "delete_document")
    with pytest.raises(ToolError, match="TOOL_BUDGET_EXCEEDED"):
        located(session)


def test_long_context_is_contiguous_and_explicitly_truncated(library):
    settings, embedding, indexes, _ = library
    text = "库存" + "自编长材料" * 1200
    repository = make_snapshot(settings.data_dir, embedding, [text], digest="c" * 64)
    with indexes.build(repository, embedding):
        pass
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
        session = engine.tool_session()
        ref = located(session)
        assert len(ref["preview"]) == 256 and ref["preview_truncated"]
        context = call(session, "read_context", ref_id=ref["ref_id"], start=100, max_chars=80)[
            "context"
        ]
        assert context["text"] == text[100:180]
        assert context["start"] == 100 and context["end"] == context["next_start"] == 180
        assert context["truncated"]


def test_reading_past_a_position_goes_on_to_the_next_one(engine, library):
    # #91 follow-up: the planner asks for the page after one it has read in full.
    _, _, _, repository = library
    session = engine.tool_session()
    ref = located(session)
    outline = call(session, "document_outline", doc_id=ref["doc_id"])
    first, second = outline["positions"]
    whole = call(session, "read_context", ref_id=first["ref_id"], start=0, max_chars=4000)
    assert "continued" not in whole and whole["context"]["next_start"] is None
    end = whole["context"]["end"]
    data = call(session, "read_context", ref_id=first["ref_id"], start=end, max_chars=4000)
    assert data["context"]["source"]["location"] == second["location"]
    assert data["context"]["start"] == 0
    assert data["continued"]["location"] == second["location"]
    assert data["continued"]["ref_id"] not in {first["ref_id"], second["ref_id"]}
    record = repository.get_record(ref["doc_id"], second["location"])
    assert data["context"]["text"] == record["text"][:4000]
    last = call(session, "read_context", ref_id=data["continued"]["ref_id"], start=0)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        call(
            session,
            "read_context",
            ref_id=data["continued"]["ref_id"],
            start=last["context"]["end"] + 5000,
        )


@pytest.mark.parametrize("kind", ["unknown", "duplicate", "too_many"])
def test_index_cannot_invent_provenance_or_duplicate_hits(engine, monkeypatch, kind):
    session = engine.tool_session()
    chunk_id = session.repository.chunks()[0]["id"]
    hits = {
        "unknown": (SearchHit("unknown", 0.0),),
        "duplicate": (SearchHit(chunk_id, 0.0), SearchHit(chunk_id, 0.0)),
        "too_many": tuple(SearchHit(f"id-{i}", 0.0) for i in range(6)),
    }[kind]
    monkeypatch.setattr(session.index, "search", lambda *a: hits)
    code = "TOOL_FAILED" if kind == "unknown" else "TOOL_RESULT_INVALID"
    with pytest.raises(ToolError, match=code):
        located(session, "vector_search")
    assert not session._locators


def test_default_context_targets_the_match_late_in_a_long_position(library):
    settings, embedding, indexes, repository = library
    first = "自编前段" * 1000
    last = "库存必须记录 AX-17 和数量。"
    text = first + last
    row = dict(source="synthetic", source_id="input", location="第1段", text=text)
    with Catalog(settings.data_dir) as catalog:
        doc = catalog.record_version(
            repository.records()[0]["doc_id"],
            "d" * 64,
            parser_version="synthetic-v1",
            chunker_version=embedding.fingerprint["chunking"],
            embedding_version=embedding.fingerprint["sha256"],
        )
        chunks = [
            dict(
                id=str(i),
                text=piece,
                metadata={k: v for k, v in row.items() if k != "text"} | {"chunk": i},
            )
            for i, piece in enumerate((first, last), 1)
        ]
        catalog.publish_content(
            doc.doc_id, expected_revision=doc.current_revision, records=[row], chunks=chunks
        )
        current = catalog.snapshot()
    with indexes.build(current, embedding):
        pass
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
        session = engine.tool_session()
        ref = call(session, "keyword_search", query="AX-17", top_k=1)["hits"][0]
        assert ref["match_start"] == len(first) and ref["match_end"] == len(text)
        context = read(session, ref)
        assert context["start"] == len(first) - 256 and "AX-17" in context["text"]
        assert context["text"] == text[context["start"] : context["end"]]


def test_close_stops_context_reads_and_schema_is_detached(engine):
    session = engine.tool_session()
    ref = located(session)
    schema = action_schema()
    assert len(schema["oneOf"]) == 5
    schema.clear()
    assert action_schema()
    engine.close()
    with pytest.raises(ToolError, match="TOOL_SESSION_CLOSED"):
        read(session, ref)
