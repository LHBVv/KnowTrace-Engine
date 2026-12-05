"""Trial web recovery and display-only findings, entirely in-process fixtures."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_agent_network import PUBLIC_QUERY, WEB_TEXT, Model, call
from test_agent_network import engine as engine_fixture
from test_agent_network import library as library_fixture
from test_agent_network import mixed as mixed_fixture
from test_agent_network import no_network as no_network_fixture
from test_llm_gateway import settings
from test_mixed_history import saved as saved_fixture

from kb_agent.agents.loop import AgentLimits, PlannerLoop
from kb_agent.agents.network_planner import NetworkPlanner
from kb_agent.api.models import AnswerResponse
from kb_agent.network.control import WebError
from kb_agent.network.deepseek import SearchResponseError
from kb_agent.network.process import ProcessStore
from kb_agent.qa.mixed_access import _project_answer
from kb_agent.qa.pipeline import PipelineError
from kb_agent.qa.process import tool_step
from kb_agent.qa.web_findings import project_findings

engine, library, mixed, no_network = (
    engine_fixture,
    library_fixture,
    mixed_fixture,
    no_network_fixture,
)
saved = saved_fixture


def process():
    return [
        dict(
            action=dict(tool="web_search", arguments=dict(query_id="Q1")),
            result=dict(
                data=dict(
                    query="公开统计范围",
                    returned=1,
                    hits=[
                        dict(
                            result_id="W" + "1" * 32,
                            title="允许来源",
                            url="https://www.cninfo.com.cn/a",
                        )
                    ],
                    blocked_sources=[
                        dict(host="example.org", title="未打开", url="https://example.org/b")
                    ],
                    unverified_clues=[
                        dict(clue_id="H" + "a" * 32 + f"_Q1_{i}", text=text)
                        for i, text in enumerate(("已核对。", "不支持。", "尚未核对。"), 1)
                    ],
                )
            ),
        ),
        dict(
            action=dict(tool="review_web"),
            result=dict(
                data=dict(
                    clue_id="H" + "a" * 32 + "_Q1_1",
                    verdict="supported",
                    context=dict(text="实际原文"),
                )
            ),
        ),
        dict(
            action=dict(tool="review_web"),
            result=dict(data=dict(clue_id="H" + "a" * 32 + "_Q1_2", verdict="unsupported")),
        ),
    ]


def test_unverified_summary_is_distinct_from_claims_and_keeps_actual_review_state():
    steps = process()
    before = deepcopy(steps)
    result = project_findings(steps)
    assert [row["text"] for row in result["network_summary"]] == ["不支持。", "尚未核对。"]
    assert [row["reason"] for row in result["network_summary"]] == [
        "WEB_REVIEW_UNSUPPORTED",
        "WEB_REVIEW_INCOMPLETE",
    ]
    assert result["blocked_sources"] == [
        dict(host="example.org", title="未打开", url="https://example.org/b")
    ]
    assert len(result["network_summary"][0]["sources"]) == 2
    assert steps == before
    resolved = dict(
        status="insufficient",
        claims=[],
        missing_info=["本地资料不足"],
        reference_check="not_applicable",
        semantic_review="pending",
    )
    value = dict(
        evidence=[], network_failures=[], version="mixed-evidence-v1", snapshot_id="b" * 32
    )
    answer, citations = _project_answer("c" * 32, value, resolved, process=steps)
    assert not answer["claims"] and not citations
    public = AnswerResponse.model_validate(
        dict(answer, request_id="c" * 32, snapshot_id=value["snapshot_id"])
    )
    assert len(public.network_summary) == 2
    assert [row.model_dump() for row in public.network_queries] == [
        dict(query_id="Q1", query="公开统计范围")
    ]


def test_summary_sources_do_not_cross_queries_or_copy_unprojected_fields():
    steps = process()[:1]
    second = deepcopy(steps[0])
    second["action"]["arguments"]["query_id"] = "Q2"
    second["result"]["data"].update(
        hits=[],
        blocked_sources=[],
        unverified_clues=[dict(clue_id="H" + "a" * 32 + "_Q2_1", text="第二次搜索")],
    )
    steps[0]["result"]["data"]["hits"][0]["private"] = "PRIVATE-METADATA"
    result = project_findings([*steps, second])
    assert result["network_summary"][-1]["sources"] == []
    assert "PRIVATE-METADATA" not in str(result)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org/b",
        "https://user:password@example.org/b",
        "https://127.0.0.1/b",
        "javascript:alert(1)",
    ],
)
def test_summary_never_makes_an_unsafe_source_clickable(url):
    steps = process()
    steps[0]["result"]["data"]["blocked_sources"][0]["url"] = url
    with pytest.raises(WebError, match="WEB_WORKER_FAILED"):
        project_findings(steps)


@pytest.mark.parametrize("boundary", ["host", "query", "too_many"])
def test_summary_rejects_malformed_binding_and_oversize_audit(boundary):
    steps = process()
    if boundary == "host":
        steps[0]["result"]["data"]["blocked_sources"][0]["host"] = "evil.example.org"
    elif boundary == "query":
        steps[0]["result"]["data"]["unverified_clues"][0]["clue_id"] = "H" + "a" * 32 + "_Q2_1"
    else:
        steps *= 6
    with pytest.raises(WebError, match="WEB_WORKER_FAILED"):
        project_findings(steps)


def test_search_invalid_stage_is_retained_while_agent_continues_with_local_evidence(mixed):
    owner = mixed(query_count=1)
    diagnostics = dict(
        http_status=200,
        response_bytes=300,
        failure_stage="clue_fields",
        tool_error_code=None,
        usage_state="unknown",
        usage=None,
    )
    model = Model(
        [
            dict(tool="web_search", arguments=dict(query_id="Q1")),
            dict(tool="keyword_search", arguments=dict(query="AX-17")),
            dict(tool="read_context", arguments=dict(ref_id="L1")),
            dict(tool="finish", arguments=dict(decision="answer_ready", context_ids=["C1"])),
        ]
    )
    fallback_calls = []
    with patch.object(
        owner.backend, "search", side_effect=SearchResponseError("WEB_SEARCH_INVALID", diagnostics)
    ) as search:
        outcome = PlannerLoop(
            NetworkPlanner(settings(), owner.session, gateway=model),
            limits=AgentLimits(max_steps=4),
        ).run(
            "自编本地问题",
            owner.session,
            fallback=lambda q: fallback_calls.append(q) or dict(corpus_id=owner.session.corpus_id),
            retain_session=True,
        )
    assert outcome.mode == "agent" and len(outcome.value()["contexts"]) == 1
    assert len(model.requests) == 4 and not fallback_calls
    data = outcome.process()[0]["result"]["data"]
    assert data == dict(
        error_code="WEB_SEARCH_INVALID",
        available=False,
        failure_stage="clue_fields",
        query=PUBLIC_QUERY,
    )
    assert tool_step(outcome.process()[0], mixed=True)["result"] == data
    assert (
        dict(tool="web_search", error_code="WEB_SEARCH_INVALID") in owner.session.network_failures()
    )
    search.assert_called_once()
    assert owner.session.planning_scope()["pending_query_ids"] == []


@pytest.mark.parametrize(
    "failure",
    [
        "WEB_PAGE_UNAVAILABLE",
        "WEB_FETCH_LIMIT",
        "WEB_SEARCH_LIMIT",
        "WEB_TIMEOUT",
        "WEB_SERVICE_LIMIT",
    ],
)
def test_failed_page_keeps_verified_web_and_local_evidence_without_whole_run_fallback(
    mixed, failure
):
    owner = mixed(query_count=1)
    original_fetch = owner.backend.fetch

    def fetch(*args, **kwargs):
        if any(row[0] == "fetch" for row in owner.backend.calls):
            owner.backend.fetch_error = failure
        return original_fetch(*args, **kwargs)

    owner.backend.fetch = fetch
    model = Model(
        [
            dict(tool="web_search", arguments=dict(query_id="Q1")),
            dict(tool="fetch_page", arguments=dict(result_id="W1", max_chars=30)),
            dict(
                tool="review_web",
                arguments=dict(
                    clue_id="H1", context_id="C1", verdict="supported", quote=WEB_TEXT[:30]
                ),
            ),
            dict(tool="fetch_page", arguments=dict(result_id="W2", max_chars=30)),
            dict(tool="keyword_search", arguments=dict(query="AX-17")),
            dict(tool="read_context", arguments=dict(ref_id="L1")),
            dict(tool="finish", arguments=dict(decision="answer_ready", context_ids=["C2", "C3"])),
        ]
    )
    fallback_calls = []
    outcome = PlannerLoop(NetworkPlanner(settings(), owner.session, gateway=model)).run(
        "自编问题",
        owner.session,
        fallback=lambda q: fallback_calls.append(q) or dict(corpus_id=owner.session.corpus_id),
        retain_session=True,
    )
    assert outcome.mode == "agent" and not fallback_calls
    selection = owner.session.selection()
    assert len(selection["web_contexts"]) == 1 and selection["local"]["evidence"]
    assert dict(tool="fetch_page", error_code=failure) in selection["network_failures"]
    assert outcome.process()[3]["result"]["data"] == dict(available=False, error_code=failure)
    assert len(model.requests) == 7
    assert [row[0] for row in owner.backend.calls] == ["search", "fetch", "fetch"]


def test_blocked_sources_and_limited_clues_are_disclosed_without_read_handles(mixed):
    from kb_agent.network.provider import SearchHit, SearchResult

    owner = mixed(query_count=1)
    diag = dict(failure_stage="clue_limits", dropped_count=3, dropped_bytes=100)
    with patch.object(
        owner.backend,
        "search",
        return_value=SearchResult(
            (),
            ("未核实线索。",),
            clue_diagnostics=diag,
            blocked_hits=(SearchHit("未打开", "https://example.org/b"),),
        ),
    ):
        data = call(owner, "web_search", query_id="Q1")
    assert not data["hits"] and data["search_diagnostics"] == diag
    assert data["blocked_sources"][0]["host"] == "example.org"
    assert not owner.session.pending_web_fetch() and not owner.session._results
    assert {r["error_code"] for r in owner.session.network_failures()} >= {
        "WEB_ALL_SOURCES_BLOCKED",
        "WEB_CLUES_LIMITED",
        "WEB_REVIEW_INCOMPLETE",
    }


def _findings_run(saved, *, query=True):
    item = saved(web=False, local=True)
    run, steps = item.run, process()
    if not query:
        del steps[0]["result"]["data"]["query"]
    run.update(agent_process=steps, mixed_session_id="d" * 32)
    run["answer"], run["citations"] = _project_answer(
        run["request_id"], run["mixed_evidence"], run["answer"], process=steps
    )
    receipt_owner = SimpleNamespace(
        run_id=run["request_id"],
        check_current=lambda: None,
        history_dependencies=lambda: dict(urls=["https://www.cninfo.com.cn/a"], snapshots=[]),
    )
    run["network_process"] = ProcessStore(item.owner.root / "process").save(run, receipt_owner)
    item.store.save(run)
    return item, run


def test_findings_history_replays_immutable_process_and_rejects_tampered_display(saved):
    item, run = _findings_run(saved)
    assert (
        item.pipeline.result(run["request_id"])["network_summary"]
        == run["answer"]["network_summary"]
    )
    run["answer"]["network_summary"][0]["text"] = "伪造显示文字"
    item.store.save(run)
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.result(run["request_id"])
    assert not item.worker.calls and not item.gateway.calls


@pytest.mark.parametrize("damage", ["replace", "omit", "omit_all"])
def test_query_display_is_bound_to_immutable_receipt_not_current_input(saved, damage):
    item, run = _findings_run(saved)
    expected = [dict(query_id="Q1", query="公开统计范围")]
    assert item.pipeline.result(run["request_id"])["network_queries"] == expected
    if damage == "replace":
        run["answer"]["network_queries"][0]["query"] = "另一条未发送的输入"
    elif damage == "omit":
        del run["answer"]["network_queries"]
    else:
        for key in ("network_queries", "network_summary", "blocked_sources"):
            del run["answer"][key]
    item.store.save(run)
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.result(run["request_id"])
    assert not item.worker.calls and not item.gateway.calls


def test_old_receipt_without_query_never_infers_it_from_saved_question(saved):
    item, run = _findings_run(saved, query=False)
    del run["answer"]["network_queries"]
    item.store.save(run)
    assert item.pipeline.result(run["request_id"])["network_queries"] == []
    assert "query" not in tool_step(run["agent_process"][0], mixed=True)["result"]


def test_query_projection_includes_failure_without_claiming_delivery():
    step = dict(
        action=dict(tool="web_search", arguments=dict(query_id="Q1")),
        result=dict(data=dict(query="公开统计", error_code="WEB_TIMEOUT", available=False)),
    )
    assert project_findings([step])["network_queries"] == [dict(query_id="Q1", query="公开统计")]
    assert tool_step(step, mixed=True)["result"]["query"] == "公开统计"


@pytest.mark.parametrize("damage", ["steps", "receipt"])
def test_findings_are_hidden_but_answer_stays_readable_without_intact_receipt(saved, damage):
    item, run = _findings_run(saved)
    before = item.pipeline.result(run["request_id"])
    assert before["network_summary"] and "network_findings_hidden" not in before
    if damage == "steps":
        run["agent_process"][0]["result"]["data"]["blocked_sources"][0]["url"] = (
            "https://example.org/forged"
        )
        item.store.save(run)
    else:
        (item.owner.root / "process" / (run["request_id"] + ".json")).unlink()
    after = item.pipeline.result(run["request_id"])
    assert after["network_summary"] == [] and after["blocked_sources"] == []
    assert after["network_queries"] == []
    assert after["network_findings_hidden"] is True
    shown = {"network_summary", "blocked_sources", "network_queries", "network_findings_hidden"}
    assert {k: v for k, v in after.items() if k not in shown} == {
        k: v for k, v in before.items() if k not in shown
    }
    assert AnswerResponse.model_validate(after).network_findings_hidden is True
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.process(run["request_id"])
    assert not item.worker.calls and not item.gateway.calls
