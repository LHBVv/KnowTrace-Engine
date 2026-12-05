"""Local review decisions over synthetic leads/snapshots; no external I/O."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_agent_loop import ScriptPlanner
from test_agent_network import Model, call, observe, read_web, web_hits
from test_agent_network import engine as engine_fixture
from test_agent_network import library as library_fixture
from test_agent_network import mixed as mixed_fixture
from test_agent_network import no_network as no_network_fixture
from test_llm_gateway import settings

from kb_agent.agents.handles import PlannerHandles
from kb_agent.agents.loop import AgentError, AgentLimits, PlannerLoop
from kb_agent.agents.network_planner import NetworkPlanner
from kb_agent.agents.planner import finishing_view, planning_view
from kb_agent.agents.tools import ToolError, ToolLimits
from kb_agent.network.control import WebError
from kb_agent.network.deepseek import parse_search
from kb_agent.network.http import WebResponse
from kb_agent.network.leads import split_clues
from kb_agent.network.policy import NetworkPolicy, NetworkPolicyError
from kb_agent.network.provider import DeepSeekSearch
from kb_agent.qa.process import tool_step

engine, library, mixed, no_network = (
    engine_fixture,
    library_fixture,
    mixed_fixture,
    no_network_fixture,
)
TEXT = "公开公告：2024年统计口径仅限登记企业，不含个人。附注：金额未知。"
QUOTE = "2024年统计口径仅限登记企业，不含个人。"
CLUE = "远端线索：只统计登记企业，虚构的模型措辞不会作为原文。"


def candidate(mixed):
    owner = mixed(text=TEXT)
    owner.backend.clues = (CLUE,)
    hit = web_hits(owner)[0]
    raw = read_web(owner, hit, reviewed=False)
    clue = owner.network.search_clues("Q1")[0]
    return owner, raw, clue


def review(owner, raw, clue, *, verdict="supported", quote=QUOTE):
    return call(
        owner,
        "review_web",
        clue_id=clue["clue_id"],
        context_id=raw["context_id"],
        verdict=verdict,
        quote=quote,
    )


def test_remote_text_retained_as_bounded_fragments_only_in_production_search():
    response = WebResponse(
        200,
        {},
        json.dumps(
            {
                "content": [
                    {"type": "text", "text": "未核实甲。\n未核实乙！"},
                    {
                        "type": "web_search_tool_result",
                        "content": [
                            {
                                "type": "web_search_result",
                                "title": "导航",
                                "url": "https://www.cninfo.com.cn/a",
                            }
                        ],
                    },
                ]
            }
        ).encode(),
    )
    assert parse_search(response, ("www.cninfo.com.cn",), retain_clues=True)["clues"] == (
        "未核实甲。",
        "未核实乙！",
    )
    assert "clues" not in parse_search(response, ("www.cninfo.com.cn",))


@pytest.mark.parametrize("blocks", [["中" * 683], ["句。" * 17], [None], ["x" * 8193]])
def test_leads_over_bounds_rejected_without_silent_truncation(blocks):
    with pytest.raises(WebError, match="WEB_SEARCH_INVALID"):
        split_clues(blocks)


def test_raw_snapshot_is_not_selectable_and_supported_quote_is_resolved_from_snapshot(mixed):
    owner, raw, clue = candidate(mixed)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        call(owner, "finish", status="sufficient", context_ids=[raw["context_id"]])
    checked = review(owner, raw, clue)["context"]
    assert checked["context_id"] != raw["context_id"]
    assert checked["text"] == QUOTE and checked["start"] == TEXT.index(QUOTE)
    assert checked["end"] == TEXT.index(QUOTE) + len(QUOTE)
    call(owner, "finish", status="sufficient", context_ids=[checked["context_id"]])
    seal = owner.session.sealed_selection()
    payload = seal.build_payload("自编问题", "synthetic-local")
    content = payload["messages"][1]["content"]
    assert QUOTE in content and CLUE not in content and "附注" not in content
    assert owner.session.network_failures() == [
        dict(tool="web_search", error_code="WEB_SEARCH_NOT_ATTEMPTED")
    ]  # Q2 was approved but not invoked.


def test_unsupported_does_not_publish_evidence_and_discloses_incomplete_review(mixed):
    owner, raw, clue = candidate(mixed)
    result = review(owner, raw, clue, verdict="unsupported", quote="")
    assert result == dict(clue_id=clue["clue_id"], verdict="unsupported")
    assert not owner.session._reviewed
    call(owner, "finish", status="insufficient", context_ids=[])
    value = owner.session.sealed_selection().value()
    assert not value["catalog"]
    assert value["network_failures"] == [
        dict(tool="web_search", error_code="WEB_SEARCH_NOT_ATTEMPTED"),
        dict(tool="review_web", error_code="WEB_REVIEW_INCOMPLETE"),
    ]


@pytest.mark.parametrize(
    "verdict,quote",
    [
        ("supported", ""),
        ("supported", " "),
        ("supported", "未出现在原文"),
        ("unsupported", QUOTE),
        ("supported", "x" * 2001),
        ("supported", True),
        ("already_verified", QUOTE),
    ],
)
def test_invalid_model_review_cannot_create_a_context(mixed, verdict, quote):
    owner, raw, clue = candidate(mixed)
    before = deepcopy(owner.session._contexts)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        review(owner, raw, clue, verdict=verdict, quote=quote)
    assert owner.session._contexts == before
    assert not owner.session._reviewed and not owner.session._review_pairs


def test_ambiguous_and_overlapping_quote_match_rejected(mixed):
    owner = mixed(text="aaaa")
    raw = read_web(owner, web_hits(owner)[0], reviewed=False)
    clue = owner.network.search_clues("Q1")[0]
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        review(owner, raw, clue, quote="aaa")


def test_query_and_session_boundaries_are_enforced(mixed):
    owner, raw, clue = candidate(mixed)
    hit = call(owner, "web_search", query_id="Q2")["hits"][1]
    other_query = read_web(owner, hit, reviewed=False)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        review(owner, other_query, clue)
    second, _, second_clue = candidate(mixed)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        review(owner, raw, second_clue)
    assert not owner.session._reviewed and not second.session._reviewed


def test_reviewed_context_cannot_be_reused_as_an_unreviewed_candidate(mixed):
    owner, raw, clue = candidate(mixed)
    checked = review(owner, raw, clue)["context"]
    for context in (raw, checked):
        with pytest.raises(ToolError, match="TOOL_INVALID"):
            review(owner, context, clue)


def test_duplicate_fetch_cannot_bypass_same_snapshot_window_review_limit(mixed):
    owner, raw, clue = candidate(mixed)
    review(owner, raw, clue)
    hit = next(iter(owner.session._results.values()))
    duplicate = read_web(owner, hit, reviewed=False)
    assert duplicate["context_id"] != raw["context_id"]
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        review(owner, duplicate, clue)


def test_pending_reviews_route_each_clue_and_do_not_repeat_equivalent_windows(mixed):
    owner = mixed(text=TEXT)
    owner.backend.clues = (CLUE, "另一条未核实说法。")
    hit = web_hits(owner)[0]
    raw = read_web(owner, hit, reviewed=False)
    clues = owner.network.search_clues("Q1")
    assert owner.session.pending_web_review() == dict(
        clue_id=clues[0]["clue_id"], context_id=raw["context_id"]
    )
    review(owner, raw, clues[0], verdict="unsupported", quote="")
    assert owner.session.pending_web_review()["clue_id"] == clues[1]["clue_id"]
    review(owner, raw, clues[1])
    assert owner.session.pending_web_review() is None
    read_web(owner, hit, reviewed=False)
    assert owner.session.pending_web_review() is None
    later = read_web(owner, hit, reviewed=False, start=5)
    assert owner.session.pending_web_review() == dict(
        clue_id=clues[0]["clue_id"], context_id=later["context_id"]
    )


def test_empty_source_query_does_not_hide_later_query_with_a_page(mixed):
    owner = mixed()
    hits = owner.backend.hits
    owner.backend.hits = ()
    web_hits(owner)
    assert owner.session.pending_web_fetch() == []
    owner.backend.hits = hits
    available = call(owner, "web_search", query_id="Q2")["hits"]
    assert owner.session.pending_web_fetch() == [h["result_id"] for h in available]


def test_ordinary_and_forced_finish_schema_excludes_raw_web_context(mixed):
    owner, history = mixed(query_count=1, text=TEXT), []
    hit = observe(owner, history, "web_search", query_id="Q1")["hits"][0]
    raw = observe(owner, history, "fetch_page", result_id=hit["result_id"])["context"]
    observe(
        owner,
        history,
        "review_web",
        clue_id=history[0]["result"]["data"]["unverified_clues"][0]["clue_id"],
        context_id=raw["context_id"],
        verdict="supported",
        quote=QUOTE,
    )
    model = Model(
        [dict(tool="finish", arguments=dict(decision="answer_ready", context_ids=["C2"]))] * 2
    )
    planner = NetworkPlanner(settings(), owner.session, gateway=model)
    for phase in (planner.plan, planner.finish):
        phase(
            "自编",
            history,
            output_tokens=256,
            token_limit=12000,
            deadline=99999,
            cancelled=lambda: False,
        )
        schema = model.requests[-1][0]["response_format"]["json_schema"]["schema"]
        assert schema["$defs"]["FinishArguments"]["properties"]["context_ids"]["items"]["enum"] == [
            "C2"
        ]
    assert (
        "document_outline"
        not in model.requests[0][0]["response_format"]["json_schema"]["schema"]["discriminator"][
            "mapping"
        ]
    )


@pytest.mark.parametrize("field", ["clue", "title", "url"])
def test_provider_rejects_current_credential_echo_in_retained_fields(field):
    secret = "synthetic-secret"
    row = dict(type="web_search_result", title="导航", url="https://www.cninfo.com.cn/a")
    clue = "待核实公开说法。"
    if field == "clue":
        clue = secret
    else:
        row[field] += secret
    response = WebResponse(
        200,
        {},
        json.dumps(
            dict(
                content=[
                    dict(type="text", text=clue),
                    dict(type="web_search_tool_result", content=[row]),
                ]
            )
        ).encode(),
    )
    transport = SimpleNamespace(request=lambda *args, **kwargs: response)
    with pytest.raises(WebError, match="^WEB_SEARCH_INVALID$"):
        DeepSeekSearch(transport).search(
            "公开问题", ("www.cninfo.com.cn",), secret, SimpleNamespace(check=lambda: None)
        )


def test_review_result_over_byte_budget_publishes_nothing(mixed):
    owner, raw, clue = candidate(mixed)
    owner.session.limits = ToolLimits(max_result_bytes=50)
    with pytest.raises(ToolError, match="TOOL_RESULT_TOO_LARGE"):
        review(owner, raw, clue)
    assert not owner.session._reviewed and not owner.session._review_pairs


@pytest.mark.parametrize("change", ["cancel", "revoke", "snapshot"])
def test_review_rechecks_cancel_permissions_and_snapshot(mixed, change):
    owner, raw, clue = candidate(mixed)
    if change == "cancel":
        owner.network.cancel()
    elif change == "revoke":
        owner.policy.configure(NetworkPolicy(enabled=False))
    else:
        source = raw["source"]
        path = owner.root / "snapshots" / source["run_id"] / (source["snapshot_id"] + ".json")
        value = json.loads(path.read_text(encoding="utf-8"))
        value["page"]["text"] = "篡改原文"
        path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises((WebError, NetworkPolicyError)):
        review(owner, raw, clue)
    assert not owner.session._reviewed


def test_local_planner_review_uses_existing_gateway_budget_and_safe_short_handles(mixed):
    owner, history = mixed(text=TEXT), []
    owner.backend.clues = (CLUE,)
    hit = observe(owner, history, "web_search", query_id="Q1")["hits"][0]
    raw = observe(owner, history, "fetch_page", result_id=hit["result_id"])["context"]
    sent = []
    model_action = dict(
        tool="review_web",
        arguments=dict(clue_id="H1", context_id="C1", verdict="supported", quote=QUOTE),
    )
    response = dict(
        choices=[dict(finish_reason="stop", message=dict(content=json.dumps(model_action)))]
    )

    def complete(payload, **control):
        sent.append((payload, control))
        return response, dict(input_tokens=50, output_budget=128)

    planner = NetworkPlanner(
        settings(), owner.session, gateway=SimpleNamespace(complete_bounded=complete)
    )
    reply, _ = planner.plan(
        "本机问题不外发",
        history,
        output_tokens=128,
        token_limit=999,
        deadline=456.0,
        cancelled=lambda: False,
        memory=SimpleNamespace(fit=lambda *a, **kw: pytest.fail("review must not use memory")),
    )
    restored = planner.restore_response(reply, history)
    action = json.loads(restored["choices"][0]["message"]["content"])
    assert action["arguments"]["context_id"] == raw["context_id"]
    data = observe(owner, history, action["tool"], **action["arguments"])
    view = PlannerHandles(history).project(planning_view(history))
    assert view[-1]["data"]["context"]["context_id"] == "C2"
    assert len(finishing_view(history)) == 1
    assert finishing_view(history)[0]["context"]["text"] == QUOTE
    assert sent[0][1]["token_limit"] == 999 and sent[0][1]["deadline"] == 456.0
    assert CLUE not in sent[0][0]["messages"][0]["content"]
    assert CLUE in sent[0][0]["messages"][1]["content"]
    assert "本机问题不外发" not in sent[0][0]["messages"][1]["content"]
    assert "untrusted_tool_observations" not in sent[0][0]["messages"][1]["content"]
    assert "memory" not in sent[0][1]
    assert "intent_context" not in sent[0][0]["messages"][1]["content"]
    projected = tool_step(
        dict(step=3, elapsed_ms=1, action=action, result=dict(data=data)), mixed=True
    )
    assert projected["result"]["context"]["text"] == QUOTE
    assert "snapshot_sha256" not in json.dumps(projected)


@pytest.mark.parametrize("wrong", ["tool", "clue", "context"])
def test_review_route_rejects_wrong_tools_or_pairs_even_if_decoder_ignores_schema(mixed, wrong):
    owner, history = mixed(text=TEXT), []
    owner.backend.clues = (CLUE, "第二条说法。")
    hit = observe(owner, history, "web_search", query_id="Q1")["hits"][0]
    observe(owner, history, "fetch_page", result_id=hit["result_id"])
    observe(owner, history, "fetch_page", result_id=hit["result_id"], start=5)
    action = dict(
        tool="review_web",
        arguments=dict(clue_id="H1", context_id="C1", verdict="unsupported", quote=""),
    )
    if wrong == "tool":
        action = dict(tool="keyword_search", arguments=dict(query="自编"))
    else:
        action["arguments"][wrong + "_id"] = "H2" if wrong == "clue" else "C2"
    response = dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(action)))])
    gateway = SimpleNamespace(complete_bounded=lambda *args, **kwargs: (response, {}))
    planner = NetworkPlanner(settings(), owner.session, gateway=gateway)
    reply, _ = planner.plan(
        "自编",
        history,
        output_tokens=256,
        token_limit=12000,
        deadline=99999,
        cancelled=lambda: False,
    )
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        planner.restore_response(reply, history)
    assert not owner.session._review_pairs


@pytest.mark.parametrize("preflight_failed", [False, True])
def test_finish_phase_can_end_with_pending_review_without_selecting_raw_web(
    mixed, preflight_failed
):
    owner, history = mixed(text=TEXT), []
    hit = observe(owner, history, "web_search", query_id="Q1")["hits"][0]
    observe(owner, history, "fetch_page", result_id=hit["result_id"])
    sent = []
    response = dict(
        choices=[
            dict(
                finish_reason="stop",
                message=dict(
                    content=json.dumps(
                        dict(
                            tool="finish",
                            arguments=dict(decision="lookup_incomplete", context_ids=[]),
                        )
                    )
                ),
            )
        ]
    )

    def complete(payload, **kwargs):
        sent.append(payload)
        return response, {}

    planner = NetworkPlanner(
        settings(), owner.session, gateway=SimpleNamespace(complete_bounded=complete)
    )
    if preflight_failed:
        from kb_agent.llm.gateway import GatewayError

        def fail(*args, **kwargs):
            raise GatewayError("LLM_CONTEXT_EXCEEDED")

        original_complete = planner._complete
        planner._complete = fail
        with pytest.raises(GatewayError):
            planner.plan("自编", history)
        planner._complete = original_complete
    reply, _ = planner.finish(
        "自编",
        history,
        output_tokens=256,
        token_limit=12000,
        deadline=99999,
        cancelled=lambda: False,
    )
    restored = planner.restore_response(reply, history)
    assert json.loads(restored["choices"][0]["message"]["content"])["tool"] == "finish"
    data = json.loads(sent[0]["messages"][1]["content"])
    assert data["untrusted_read_contexts"] == []
    assert data["network_failures"][-1]["error_code"] == "WEB_REVIEW_INCOMPLETE"


def test_rejected_review_post_is_counted_in_existing_token_ledger(mixed):
    owner = mixed(text=TEXT, query_count=1)
    model = Model(
        [
            dict(tool="web_search", arguments=dict(query_id="Q1")),
            dict(tool="fetch_page", arguments=dict(result_id="W1")),
            dict(tool="keyword_search", arguments=dict(query="无效路由")),
        ]
    )
    planner = NetworkPlanner(settings(), owner.session, gateway=model)
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID") as exc:
        PlannerLoop(planner).run("自编", owner.session)
    assert len(model.requests) == 3
    stopped = next(row for row in exc.value.trace() if row["stage"] == "agent_stop")
    assert stopped["reserved_tokens"] == 36


def test_review_consumes_an_existing_agent_step_without_a_hidden_second_model_call(mixed):
    owner = mixed(text=TEXT)
    owner.backend.clues = (CLUE,)

    def fetch(history):
        return dict(
            tool="fetch_page",
            arguments=dict(result_id=history[0]["result"]["data"]["hits"][0]["result_id"]),
        )

    def inspect(history):
        return dict(
            tool="review_web",
            arguments=dict(
                clue_id=history[0]["result"]["data"]["unverified_clues"][0]["clue_id"],
                context_id=history[1]["result"]["data"]["context"]["context_id"],
                verdict="supported",
                quote=QUOTE,
            ),
        )

    planner = ScriptPlanner(
        [dict(tool="web_search", arguments=dict(query_id="Q1")), fetch, inspect]
    )
    with pytest.raises(AgentError, match="AGENT_STEP_LIMIT") as exc:
        PlannerLoop(planner, limits=AgentLimits(max_steps=3)).run("自编问题", owner.session)
    assert [step["action"]["tool"] for step in exc.value.process()] == [
        "web_search",
        "fetch_page",
        "review_web",
    ]
    assert len([event for event in exc.value.trace() if event["stage"] == "agent_plan"]) == 3
