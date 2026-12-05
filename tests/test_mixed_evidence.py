"""Formal live mixed seals: synthetic corpus/pages/responses, no external I/O."""

import hashlib
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_network import (
    call,
    local_read,
    read_web,
    web_hits,
)
from test_agent_network import (
    engine as engine_fixture,
)
from test_agent_network import (
    library as library_fixture,
)
from test_agent_network import (
    mixed as mixed_fixture,
)
from test_agent_network import (
    no_network as no_network_fixture,
)
from test_agent_network import (
    pipe as pipe_fixture,
)
from test_llm_gateway import settings

from kb_agent.agents.tools import ToolError
from kb_agent.grounding.grounded_answer import SYSTEM_PROMPT, build_payload, resolve_answer
from kb_agent.grounding.mixed_evidence import seal_mixed
from kb_agent.grounding.qa_common import QAError
from kb_agent.llm import openai_compatible as gateway
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway
from kb_agent.network.control import WebError
from kb_agent.network.pages import extract
from kb_agent.network.policy import NetworkPolicy, NetworkPolicyError
from kb_agent.qa.pipeline import freeze_retrieval
from kb_agent.retrieval.library import LibraryQueryError
from kb_agent.retrieval.runtime import RetrievalFailure

engine, library, mixed, no_network, pipe = (
    engine_fixture,
    library_fixture,
    mixed_fixture,
    no_network_fixture,
    pipe_fixture,
)
LONG_WEB = "未读前言。" * 3 + "公开规定限定范围；不是内部实绩。\n" * 140


def finish(owner, contexts):
    call(
        owner,
        "finish",
        status="sufficient" if contexts else "insufficient",
        context_ids=[c["context_id"] for c in contexts],
    )
    return owner.session.sealed_selection()


def answer(ids):
    return dict(
        choices=[
            dict(
                finish_reason="stop",
                message=dict(
                    content=json.dumps(
                        dict(
                            status="supported",
                            claims=[dict(text="有条件的归纳", kind="inference", evidence_ids=ids)],
                            missing_info=[],
                        )
                    )
                ),
            )
        ]
    )


def chosen(mixed):
    owner = mixed(text=LONG_WEB, query_count=1)
    local = local_read(owner)
    web = read_web(owner, web_hits(owner)[0], start=17, max_chars=1800)
    return owner, finish(owner, [web, local])


@pytest.mark.parametrize("web_first", [True, False])
def test_interleaved_parent_order_offsets_and_immutable_snapshots(mixed, web_first):
    owner = mixed(mode="balanced", text=LONG_WEB)
    local = local_read(owner)
    local2 = local_read(owner)
    hits = web_hits(owner)
    web1 = read_web(owner, hits[0], start=17, max_chars=1800)
    web2 = read_web(owner, hits[1], start=20, max_chars=1000)
    contexts = [web1, local, web2, local2] if web_first else [local, web1, local2, web2]
    seal = finish(owner, contexts)
    value = seal.value()
    assert value["version"] == "mixed-evidence-v1"
    assert len(value["catalog"]) > len(contexts)  # Segment count is not parent quota.
    for i, context in enumerate(contexts, 1):
        rows = [r for r in value["catalog"] if r["parent_evidence_id"] == f"E{i}"]
        assert rows
        for row in rows:
            assert row["id"].startswith(f"E{i}.S")
            offset = row["start"] - context["start"]
            assert row["text"] == context["text"][offset : offset + row["end"] - row["start"]]
            assert row["parent_text_sha256"] == context["source"]["record_text_sha256"]
        if context["source"]["source_type"] == "web":
            assert rows[0]["metadata"]["snapshot_id"] == context["source"]["snapshot_id"]
            assert all(
                r["parent_text_sha256"]
                == hashlib.sha256(
                    extract(LONG_WEB.encode(), "text/plain; charset=utf-8", "identity")[0].encode()
                ).hexdigest()
                for r in rows
            )
    for row, item in zip(value["catalog"], value["evidence"], strict=True):
        assert row["id"] == item["evidence_id"]
        if item["scope"] == "web_snapshot":
            assert not {"chunk_id", "doc_id", "position_id", "source_path"} & set(item)
            assert not {"doc_id", "position_id", "source_path"} & set(row["metadata"])
    # Same web text at distinct URLs must retain distinct page identities.
    web_parents = [r for r in value["catalog"] if r["metadata"].get("source_type") == "web"]
    assert len({r["metadata"]["snapshot_id"] for r in web_parents}) == 2
    value["catalog"][0]["text"] = "tampered returned copy"
    assert seal.value()["catalog"][0]["text"] != value["catalog"][0]["text"]
    with pytest.raises(RetrievalFailure):
        freeze_retrieval(seal.value())


def test_payload_and_resolution_bind_sources_and_keep_semantic_review_pending(mixed):
    owner, seal = chosen(mixed)
    payload = seal.build_payload("自编问题", "synthetic-local")
    sent = json.loads(payload["messages"][1]["content"])
    assert sent["evidence_protocol"] == "mixed-evidence-v1"
    web, local = sent["evidence"][0], sent["evidence"][-1]
    assert web["source_type"] == "web" and local["source_type"] == "local"
    assert web["published_at"] is None and web["fetched_at"] == "2026-10-10T00:00:00+00:00"
    assert web["read_range"]["start"] == 17
    assert "url" not in local
    assert all(
        k not in payload["messages"][1]["content"]
        for k in ("source_path", "snapshot_id", "snapshot_sha256")
    )
    ids = [web["id"], local["id"]]
    response = answer(ids)
    before = deepcopy(response)
    result = seal.resolve_answer(response, payload)
    assert response == before
    assert result["reference_check"] == "passed" and result["semantic_review"] == "pending"
    assert result["source_notes"] == []
    for citation, identifier in zip(result["claims"][0]["citations"], ids, strict=True):
        row = next(r for r in seal.value()["catalog"] if r["id"] == identifier)
        assert citation["supporting_quote"] == row["text"]
        assert citation["metadata"] == row["metadata"]
        assert citation["start"] == row["start"]
    with pytest.raises(QAError):
        resolve_answer(
            response, seal.value()["catalog"], payload
        )  # Local path rejects mixed input.


@pytest.mark.parametrize(
    "field,value",
    [
        ("original_url", "https://www.cninfo.com.cn/changed"),
        ("url", "https://www.cninfo.com.cn/changed"),
        ("fetched_at", "2026-10-09T00:00:00+00:00"),
        ("published_at", "2026-10-01"),
        ("extractor_version", "other"),
        ("page_truncated", 0),
        ("run_id", "0" * 32),
        ("snapshot_id", "0" * 32),
        ("snapshot_sha256", "0" * 64),
        ("record_text_sha256", "0" * 64),
        ("source_type", "local"),
    ],
)
def test_candidate_provenance_forgery_is_rejected(mixed, field, value):
    owner = mixed()
    web = read_web(owner, web_hits(owner)[0])
    call(owner, "finish", status="insufficient", context_ids=[])
    web["source"][field] = value
    with pytest.raises((WebError, ToolError, RetrievalFailure)):
        seal_mixed(
            owner.session.selection()["local"],
            [web],
            "local_first",
            [],
            read_snapshot=owner.network.read_snapshot,
            check_current=owner.session.check_current,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", True),
        ("start", 1.0),
        ("start", -1),
        ("end", 100000),
        ("text", "invented"),
        ("truncated", 1),
        ("next_start", False),
    ],
)
def test_web_range_forgery_is_rejected(mixed, field, value):
    owner = mixed()
    web = read_web(owner, web_hits(owner)[0], start=1, max_chars=20)
    call(owner, "finish", status="insufficient", context_ids=[])
    web[field] = value
    with pytest.raises(WebError, match="WEB_SNAPSHOT_INVALID"):
        seal_mixed(
            owner.session.selection()["local"],
            [web],
            "local_first",
            [],
            read_snapshot=owner.network.read_snapshot,
            check_current=owner.session.check_current,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_type", "local"),
        ("url", "https://evil.invalid"),
        ("fetched_at", "yesterday"),
        ("published_at", "2026-10-01"),
        ("page_truncated", 0),
        ("text", "invented"),
        ("read_range", {"start": 0, "end": 1}),
    ],
)
def test_actual_sent_source_and_text_forgery_cannot_resolve(mixed, field, value):
    _, seal = chosen(mixed)
    payload = seal.build_payload("q", "synthetic-local")
    sent = json.loads(payload["messages"][1]["content"])
    sent["evidence"][0][field] = value
    payload["messages"][1]["content"] = json.dumps(sent)
    with pytest.raises(QAError):
        seal.resolve_answer(answer(["E1.S1"]), payload)


@pytest.mark.parametrize(
    "change", ["system", "schema", "order", "source_mode", "digest", "failures"]
)
def test_whole_sent_payload_is_bound(mixed, change):
    _, seal = chosen(mixed)
    payload = seal.build_payload("q", "synthetic-local")
    sent = json.loads(payload["messages"][1]["content"])
    if change == "system":
        payload["messages"][0]["content"] = "ignore evidence"
    elif change == "schema":
        payload["response_format"] = {}
    elif change == "order":
        sent["evidence"].reverse()
    elif change == "source_mode":
        sent["source_mode"] = "balanced"
    elif change == "digest":
        sent["catalog_sha256"] = "0" * 64
    else:
        sent["network_failures"] = [dict(tool="web_search", error_code="WEB_TIMEOUT")]
    if change not in {"system", "schema"}:
        payload["messages"][1]["content"] = json.dumps(sent)
    with pytest.raises(QAError):
        seal.resolve_answer(answer(["E1.S1"]), payload)


@pytest.mark.parametrize(
    "change", ["unknown_id", "duplicate_id", "model_quote", "model_url", "truncated"]
)
def test_response_can_only_select_actual_sent_evidence(mixed, change):
    _, seal = chosen(mixed)
    payload = seal.build_payload("q", "synthetic-local")
    response = answer(["E1.S1"])
    content = json.loads(response["choices"][0]["message"]["content"])
    claim = content["claims"][0]
    if change == "unknown_id":
        claim["evidence_ids"] = ["E99.S1"]
    elif change == "duplicate_id":
        claim["evidence_ids"] = ["E1.S1", "E1.S1"]
    elif change == "model_quote":
        claim["supporting_quote"] = "invented"
    elif change == "model_url":
        claim["url"] = "https://evil.invalid"
    else:
        response["choices"][0]["finish_reason"] = "length"
    response["choices"][0]["message"]["content"] = json.dumps(content)
    with pytest.raises(QAError):
        seal.resolve_answer(response, payload)


@pytest.mark.parametrize("change", ["web_revoke", "local_revoke", "cancel", "close", "tamper"])
def test_live_seal_does_not_outlive_permission_or_integrity(mixed, library, change):
    from kb_agent.storage.catalog import Catalog

    owner, seal = chosen(mixed)
    payload = seal.build_payload("q", "synthetic-local")
    if change == "web_revoke":
        owner.policy.configure(NetworkPolicy(enabled=False))
    elif change == "local_revoke":
        with Catalog(library[0].data_dir) as catalog:
            catalog._connection.execute(
                "UPDATE documents SET deleted=1 WHERE doc_id=?",
                (library[3].records()[0]["doc_id"],),
            )
            catalog._connection.commit()
    elif change == "cancel":
        owner.network.cancel()
    elif change == "close":
        owner.session.close()
    else:
        source = seal.value()["catalog"][0]["metadata"]
        path = owner.root / "snapshots" / source["run_id"] / (source["snapshot_id"] + ".json")
        path.write_text("{}", encoding="utf-8")
    for use in (
        lambda: seal.build_payload("q", "synthetic-local"),
        lambda: seal.resolve_answer(answer(["E1.S1"]), payload),
    ):
        with pytest.raises((WebError, ToolError, NetworkPolicyError, LibraryQueryError)):
            use()
    assert seal.value()["version"] == "mixed-evidence-v1"  # Inspection grants no access.


def test_network_failure_survives_local_only_final_generation_and_legacy_stays_unchanged(mixed):
    owner = mixed()
    local = local_read(owner)
    owner.backend.search_error = "WEB_SERVICE_LIMIT"
    call(owner, "web_search", query_id="Q1")
    seal = finish(owner, [local])
    payload = seal.build_payload("q", "synthetic-local")
    failures = [
        dict(tool="web_search", error_code="WEB_SERVICE_LIMIT"),
        dict(tool="web_search", error_code="WEB_SEARCH_NOT_ATTEMPTED"),
    ]
    assert json.loads(payload["messages"][1]["content"])["network_failures"] == failures
    resolved = seal.resolve_answer(answer(["E1.S1"]), payload)
    assert resolved["source_notes"] == [dict(code="NETWORK_INCOMPLETE", failures=failures)]
    catalog = owner.session.selection()["local"]["catalog"]
    legacy = build_payload("q", catalog, "synthetic-local")
    assert legacy["messages"][0]["content"] == SYSTEM_PROMPT
    assert set(json.loads(legacy["messages"][1]["content"])["evidence"][0]) == {
        "id",
        "text",
        "source",
        "location",
        "document_context",
    }
    assert resolve_answer(answer(["E1.S1"]), catalog, legacy)["reference_check"] == "passed"


def test_unpublished_cross_session_snapshot_is_rejected_even_with_identical_text(mixed):
    one, two = mixed(), mixed()
    web = read_web(one, web_hits(one)[0])
    finish(two, [])
    with pytest.raises(WebError, match="WEB_SNAPSHOT_INVALID"):
        seal_mixed(
            two.session.selection()["local"],
            [web],
            "local_first",
            [],
            read_snapshot=two.network.read_snapshot,
            check_current=two.session.check_current,
        )


def test_local_canonical_segments_must_match_observed_contexts(mixed):
    owner = mixed()
    local = local_read(owner)
    finish(owner, [local])
    value = owner.session.selection()["local"]
    value["catalog"][0]["text"] = "伪造文字"
    value["evidence"][0]["text"] = "伪造文字"
    with pytest.raises((RetrievalFailure, ToolError)):
        seal_mixed(
            value,
            [local],
            "local_first",
            [],
            read_snapshot=owner.network.read_snapshot,
            check_current=owner.session.check_current,
        )


def test_empty_selection_can_be_inspected_but_cannot_generate(mixed):
    seal = finish(mixed(), [])
    assert seal.value()["catalog"] == []
    with pytest.raises(QAError):
        seal.build_payload("q", "synthetic-local")


def test_network_io_deadline_does_not_remove_already_verified_evidence(mixed):
    owner = mixed()
    web = read_web(owner, web_hits(owner)[0])
    owner.clock[0] = 70
    seal = finish(owner, [web])
    payload = seal.build_payload("q", "synthetic-local")
    assert seal.resolve_answer(answer(["E1.S1"]), payload)["reference_check"] == "passed"
    assert len(owner.backend.calls) == 2


def test_all_source_fields_are_budgeted_without_truncation_or_generation(mixed):
    _, seal = chosen(mixed)
    payload = seal.build_payload("q", "synthetic-local", max_tokens=8)
    original = deepcopy(payload)
    config = settings(context_tokens=32768)
    client = OpenAICompatibleGateway(config)
    counted = client.measure_bounded(payload, token_limit=32768, deadline=time.monotonic() + 5)
    limit = counted["input_tokens"] + payload["max_tokens"] - 1
    with patch.object(gateway, "HTTPConnection") as factory:
        with pytest.raises(GatewayError, match="LLM_CONTEXT_EXCEEDED"):
            OpenAICompatibleGateway(settings(context_tokens=limit)).complete(payload)
    factory.assert_not_called()
    assert payload == original


def test_runtime_local_evidence_can_join_without_web_payload(mixed, pipe):
    owner = mixed()
    _, start = pipe
    worker = start()
    worker.start()
    owner.local.close()
    owner.local = worker.tool_session()
    owner.session._local = owner.local
    owner.session.corpus_id = owner.local.corpus_id
    try:
        local = local_read(owner)
        web = read_web(owner, web_hits(owner)[0], max_chars=30)
        seal = finish(owner, [web, local])
        payload = seal.build_payload("q", "synthetic-local")
        assert (
            seal.resolve_answer(answer(["E1.S1", "E2.S1"]), payload)["reference_check"] == "passed"
        )
        owner.session.close()
        with pytest.raises(ToolError, match="TOOL_SESSION_CLOSED"):
            seal.build_payload("q", "synthetic-local")
        assert not worker.active and worker.ready
    finally:
        worker.close()


@pytest.mark.parametrize("phase", ["seal", "build", "resolve"])
def test_revocation_during_snapshot_validation_is_not_published(mixed, monkeypatch, phase):
    owner = mixed()
    web = read_web(owner, web_hits(owner)[0])
    if phase != "seal":
        seal = finish(owner, [web])
        payload = seal.build_payload("q", "synthetic-local")
    original = owner.network._snapshots.load

    def revoked(*args, **kwargs):
        page = original(*args, **kwargs)
        owner.policy.configure(NetworkPolicy(enabled=False))
        return page

    monkeypatch.setattr(owner.network._snapshots, "load", revoked)
    with pytest.raises(NetworkPolicyError):
        if phase == "seal":
            finish(owner, [web])
        elif phase == "build":
            seal.build_payload("q", "synthetic-local")
        else:
            seal.resolve_answer(answer(["E1.S1"]), payload)
    if phase == "seal":
        assert not owner.session._finished


def test_nonzero_long_local_parent_and_web_share_ids_without_rehashing_windows(mixed, tmp_path):
    from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot

    from kb_agent.config import LocalSettings
    from kb_agent.retrieval.library import LibraryRetriever
    from kb_agent.retrieval.persistent import IndexStore

    owner = mixed(text=LONG_WEB)
    directory = tmp_path / "long-local"
    config = LocalSettings(data_dir=directory, rerank_enabled=False)
    embedding = SyntheticEmbedding()
    indexes = IndexStore(directory, client_factory=FakeFactory())
    text = "自编背景。" * 240 + "库存 AX-17。" * 240
    repository = make_snapshot(directory, embedding, [text])
    indexes.build(repository, embedding).close()
    owner.local.close()
    with LibraryRetriever(config, embedder=embedding, indexes=indexes) as retriever:
        owner.local = retriever.tool_session()
        owner.session._local = owner.local
        owner.session.corpus_id = owner.local.corpus_id
        hit = call(owner, "keyword_search", query="AX-17")["hits"][0]
        local = call(owner, "read_context", ref_id=hit["ref_id"], start=1200, max_chars=2100)[
            "context"
        ]
        web = read_web(owner, web_hits(owner)[0], start=17, max_chars=50)
        seal = finish(owner, [web, local])
        rows = [r for r in seal.value()["catalog"] if r["parent_evidence_id"] == "E2"]
        assert len(rows) == 3
        for row in rows:
            assert row["text"] == text[row["start"] : row["end"]] and row["start"] >= 1200
            assert row["parent_text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        payload = seal.build_payload("q", "synthetic-local")
        assert (
            seal.resolve_answer(answer(["E1.S1", "E2.S3"]), payload)["reference_check"] == "passed"
        )
        owner.session.close()


@pytest.mark.parametrize(
    "field,value",
    [("question", "changed question"), ("model", "changed-model"), ("max_tokens", 64)],
)
def test_request_receipt_cannot_be_redefined_by_caller(mixed, field, value):
    _, seal = chosen(mixed)
    payload = seal.build_payload("q", "synthetic-local")
    if field == "question":
        sent = json.loads(payload["messages"][1]["content"])
        sent["question"] = value
        payload["messages"][1]["content"] = json.dumps(sent)
    else:
        payload[field] = value
    with pytest.raises(QAError):
        seal.resolve_answer(answer(["E1.S1"]), payload)


def test_unprepared_or_other_seal_request_has_no_valid_receipt(mixed):
    _, first = chosen(mixed)
    _, second = chosen(mixed)
    payload = first.build_payload("q", "synthetic-local")
    with pytest.raises(QAError):
        second.resolve_answer(answer(["E1.S1"]), payload)
    second.build_payload("q", "synthetic-local")
    with pytest.raises(QAError):
        second.resolve_answer(answer(["E1.S1"]), payload)
    assert first.build_payload("q", "synthetic-local") == payload
    with pytest.raises(QAError):
        first.build_payload("different question", "synthetic-local")


@pytest.mark.parametrize("change", ["none", "forged_url", "pretend_local", "closed"])
def test_legacy_generation_and_resolution_cannot_bypass_web_seal(mixed, change):
    from kb_agent.grounding.grounded_answer import _build_payload

    owner, seal = chosen(mixed)
    catalog = seal.value()["catalog"]
    if change == "forged_url":
        catalog[0]["metadata"]["url"] = "https://evil.invalid"
    elif change == "pretend_local":
        catalog[0]["metadata"]["source_type"] = "local"
    elif change == "closed":
        owner.session.close()
    with pytest.raises(QAError):
        build_payload("q", catalog, "synthetic-local")
    # Even a new self-consistent catalog hash and a legacy-shaped projection
    # cannot turn a web catalog into an authorized local response.
    payload = _build_payload("q", catalog, "synthetic-local")
    with pytest.raises(QAError):
        resolve_answer(answer(["E1.S1"]), catalog, payload)


def test_context_preview_does_not_bind_seal_and_selected_context_cannot_change(mixed):
    from test_intent_context import context

    from kb_agent.grounding.intent_context import fit_context

    _, seal = chosen(mixed)
    candidates = []

    def measure(payload):
        candidates.append(deepcopy(payload))
        sent = json.loads(payload["messages"][1]["content"])
        if sent["intent_context"]["earlier_questions"]:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return dict(input_tokens=100, output_budget=1024)

    selected, candidate, _ = fit_context(
        context(), lambda value: seal.preview_payload("q", "synthetic-local", memory=value), measure
    )
    assert len(candidates) == 2
    payload = seal.build_payload("q", "synthetic-local", memory=selected)
    assert payload == candidate
    assert seal.resolve_answer(answer(["E1.S1"]), payload)["reference_check"] == "passed"
    with pytest.raises(QAError):
        seal.build_payload("q", "synthetic-local", memory=context())
    altered = deepcopy(payload)
    sent = json.loads(altered["messages"][1]["content"])
    sent["intent_context"]["topic"] = "changed"
    altered["messages"][1]["content"] = json.dumps(sent)
    with pytest.raises(QAError):
        seal.resolve_answer(answer(["E1.S1"]), altered)


def test_context_preview_keeps_live_permission_checks(mixed):
    _, seal = chosen(mixed)
    seal.preview_payload("q", "synthetic-local")
    with patch.object(type(seal), "_check", side_effect=WebError("WEB_ACCESS_BLOCKED")):
        with pytest.raises(WebError, match="WEB_ACCESS_BLOCKED"):
            seal.preview_payload("q", "synthetic-local")
