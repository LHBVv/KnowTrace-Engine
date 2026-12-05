"""K7 (#45) step 1: the supervisor splits, specialists answer within its mandate, the program assembles."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_plain import PLAIN_AGENT

from kb_agent.agents.registry import OPTIONAL, ToolProfile, ToolProfileError
from kb_agent.llm.gateway import GatewayError
from kb_agent.workflows import multi_agent as ma
from kb_agent.workflows.multi_agent import Supervisor, SupervisorError

COMPANIES = ["甲公司", "乙公司"]
ALL_TOOLS = ToolProfile.of(OPTIONAL)
# Roles with different tools, as before 11-04, to exercise fitting and refusing roles.
DISTINCT_ROLES = dict(
    finance=frozenset({"calculate", "load_skill"}),
    events=frozenset({"relation_lookup"}),
    peers=frozenset({"relation_lookup"}),
)


def plan_reply(subtasks, finish="stop"):
    content = json.dumps(dict(subtasks=subtasks), ensure_ascii=False)
    return dict(choices=[dict(finish_reason=finish, message=dict(content=content))])


SPLIT = [
    dict(role="peers", company="甲公司", ask="经营活动产生的现金流量净额是多少"),
    dict(role="peers", company="乙公司", ask="经营活动产生的现金流量净额是多少"),
    dict(role="events", company="甲公司", ask="年度报告提示了哪些主要风险"),
]


class Specialists:
    """Answers each question with one cited claim; ``fail`` raises once on that call number."""

    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def __call__(self, question, tools):
        self.calls.append((question, tools))
        if self.fail == len(self.calls):
            self.fail = None
            raise RuntimeError("agent unavailable")
        claim = dict(
            text=f"{question[:3]}的结论。",
            kind="fact",
            evidence_ids=["E1.S1"],
            citations=[dict(evidence_id="E1.S1", supporting_quote="原文")],
        )
        return dict(
            request_id=f"run-{len(self.calls)}",
            status="supported",
            claims=[claim],
            missing_info=[],
        )


def part(company, status="supported", *texts):
    return dict(company=company, status=status, claims=[dict(text=t) for t in texts])


def test_coverage_names_the_company_no_part_answered():
    parts = [part("甲公司", "supported", "甲公司收入 1 亿。"), part("乙公司", "insufficient")]
    assert ma.coverage(
        "甲公司和乙公司的收入各是多少？", ["甲公司", "乙公司", "丙公司"], parts
    ) == dict(companies=["甲公司", "乙公司"], years=[], missing=["乙公司"])


def test_coverage_needs_each_named_year_in_what_came_back():
    parts = [part("甲公司", "supported", "2025 年收入 1 亿。")]
    found = ma.coverage("甲公司 2024 年和 2025 年的收入各是多少？", ["甲公司"], parts)
    assert found["missing"] == ["甲公司 2024 年"]
    one_year = ma.coverage(
        "甲公司 2025 年的收入是多少？", ["甲公司"], [part("甲公司", "supported", "收入 1 亿。")]
    )
    assert one_year["missing"] == []


def test_coverage_of_a_whole_question_answered_by_one_agent():
    whole = [part(None, "supported", "甲公司收入 1 亿，乙公司收入 2 亿。")]
    assert ma.coverage("甲公司和乙公司的收入？", ["甲公司", "乙公司"], whole)["missing"] == []
    assert ma.coverage("收入是多少？", ["甲公司"], [part(None, "insufficient")])["missing"] == [
        "整题"
    ]


def test_specialists_differ_by_what_they_may_search():
    full = ToolProfile.of(ma.ROLES["finance"])
    assert ma.mandate("finance", full).documents == ma.PERIODIC
    assert "announcement" in ma.mandate("events", full).documents
    assert ma.mandate("peers", full).documents is None
    record = ma.mandate("events", full).record()
    assert ma.profile_of(record) == ma.mandate("events", full)


def test_a_profile_with_no_document_limit_keeps_its_digest():
    assert "documents" not in ToolProfile.of(ma.ROLES["peers"]).record()
    narrowed = ToolProfile.of(ma.ROLES["finance"]).narrow(
        ma.ROLES["finance"], frozenset({"annual"})
    )
    with pytest.raises(ToolProfileError, match="WIDENED"):
        narrowed.narrow(ma.ROLES["finance"])
    with pytest.raises(ToolProfileError, match="WIDENED"):
        narrowed.narrow(ma.ROLES["finance"], frozenset({"annual", "half"}))


def test_a_mandate_only_narrows():
    finance = ma.mandate("finance", ALL_TOOLS)
    assert finance.enabled == frozenset({"search_each_filing"})
    assert finance.parent == ALL_TOOLS.digest
    assert ma.mandate("events", ALL_TOOLS).enabled == frozenset({"search_each_filing"})
    with pytest.raises(SupervisorError, match="TOOL_PROFILE_WIDENED"):
        ma.mandate("peers", ToolProfile.of(set(OPTIONAL) - {"search_each_filing"}))
    with pytest.raises(SupervisorError, match="ROLE_UNKNOWN"):
        ma.mandate("lawyer", ALL_TOOLS)


def test_a_plan_passes_only_its_checks_and_every_subtask_keeps_the_years():
    assert ma.parse_plan(plan_reply(SPLIT), set(COMPANIES))[0][0]["company"] == "甲公司"
    for change, why in (
        (dict(company="丙公司"), "company_unknown"),
        (dict(ask="现在是否值得买入"), "advice"),
        (dict(ask="2025年的现金流是多少"), "figures"),
        (dict(role="lawyer"), "malformed"),
    ):
        bad = [dict(SPLIT[0], **change), *SPLIT[1:]]
        assert ma.parse_plan(plan_reply(bad), set(COMPANIES)) == (None, why)
    assert ma.parse_plan(plan_reply([SPLIT[0], SPLIT[0]]), set(COMPANIES)) == (None, "duplicate")
    assert ma.parse_plan(plan_reply(SPLIT, finish="length"), set(COMPANIES)) == (None, "truncated")
    question = "甲公司和乙公司2024年与2025年上半年的现金流谁更好？"
    assert ma.subtask_question(SPLIT[0], question) == (
        "甲公司2024年、2025年上半年经营活动产生的现金流量净额是多少？"
    )


def test_the_supervisor_dispatches_within_mandates_and_assembles_by_company(tmp_path):
    payloads, specialists = [], Specialists()

    def plan(payload):
        payloads.append(payload)
        return plan_reply(SPLIT)

    question = "甲公司、乙公司2025年谁的经营现金流更好，甲公司有哪些主要风险？"
    with Supervisor(plan, specialists, COMPANIES, tmp_path / "cp.sqlite") as supervisor:
        answer = supervisor.answer("m1", question, ALL_TOOLS)
    sent = json.loads(payloads[0]["messages"][1]["content"])
    assert sent == dict(question=question, companies=sorted(COMPANIES))
    assert answer["plan"]["source"] == "supervisor" and answer["subtasks"] == 3
    assert [q for q, _ in specialists.calls] == [
        "甲公司2025年经营活动产生的现金流量净额是多少？",
        "乙公司2025年经营活动产生的现金流量净额是多少？",
        "甲公司2025年年度报告提示了哪些主要风险？",
    ]
    assert [tools.enabled for _, tools in specialists.calls] == [
        ma.ROLES["peers"],
        ma.ROLES["peers"],
        ma.ROLES["events"],
    ]
    assert {tools.parent for _, tools in specialists.calls} == {ALL_TOOLS.digest}
    [row] = answer["comparison"]
    assert set(row["by_company"]) == {"甲公司", "乙公司"}
    assert [p["run_id"] for p in answer["parts"]] == ["run-1", "run-2", "run-3"]
    assert all(c["citations"] and c["run_id"] for p in answer["parts"] for c in p["claims"])
    assert answer["status"] == "supported"


def test_a_failed_plan_or_a_mandate_too_wide_hands_the_question_to_one_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(ma, "ROLES", DISTINCT_ROLES)

    def down(_):
        raise GatewayError("LLM_TIMEOUT")

    narrow = ToolProfile.of(set(OPTIONAL) - {"calculate"})
    finance = [dict(role="finance", company="甲公司", ask="营业收入是多少")]
    for plan, tools, reason in (
        (down, ALL_TOOLS, "unavailable:LLM_TIMEOUT"),
        (lambda _: plan_reply(finance), narrow, "TOOL_PROFILE_WIDENED"),
    ):
        specialists = Specialists()
        path = tmp_path / f"{reason[:5]}.sqlite"
        with Supervisor(plan, specialists, COMPANIES, path) as supervisor:
            answer = supervisor.answer("m2", "甲公司营业收入是多少？", tools)
        assert answer["plan"]["source"] == "single" and answer["plan"]["reason"] == reason
        assert specialists.calls == [("甲公司营业收入是多少？", tools)]


def test_a_failed_specialist_resumes_without_rerunning_the_finished_ones(tmp_path):
    specialists = Specialists(fail=2)
    path = tmp_path / "cp.sqlite"
    question = "甲公司、乙公司2025年谁的经营现金流更好？"
    with Supervisor(lambda _: plan_reply(SPLIT[:2]), specialists, COMPANIES, path) as supervisor:
        with pytest.raises(RuntimeError, match="agent unavailable"):
            supervisor.answer("m3", question, ALL_TOOLS)
    with Supervisor(lambda _: plan_reply(SPLIT[:2]), specialists, COMPANIES, path) as supervisor:
        answer = supervisor.resume("m3")
        assert supervisor.resume("m3") == answer
        with pytest.raises(SupervisorError, match="RUN_EXISTS"):
            supervisor.answer("m3", question, ALL_TOOLS)
    # Calls: first subtask, the failed second, then only the second again.
    assert [q[:3] for q, _ in specialists.calls] == ["甲公司", "乙公司", "乙公司"]
    assert answer["subtasks"] == 2


def test_the_pipeline_specialist_asks_the_agent_with_the_profile_and_counts_its_own_split():
    from types import SimpleNamespace

    process = [
        dict(action=dict(tool="keyword_search", arguments=dict(query="甲公司 2025 现金流"))),
        dict(action=dict(tool="vector_search", arguments=dict(query="乙公司 2025 现金流"))),
        dict(action=dict(tool="keyword_search", arguments=dict(query="甲公司 2025 现金流量"))),
        dict(action=dict(tool="read_context", arguments=dict(ref_id="r1"))),
        dict(action=dict(tool="keyword_search", arguments=dict(query="现金流量净额"))),
    ]
    asked = []

    class Pipeline:
        store = SimpleNamespace(
            load=lambda rid: dict(agent_process=process, agent=dict(tools=dict(digest="d")))
        )

        def answer(self, question, *, strategy, tools):
            asked.append((question, strategy, tools))
            return dict(request_id="r", status="supported", claims=[], missing_info=[])

    specialist = ma.PipelineSpecialist(Pipeline(), COMPANIES)
    profile = ToolProfile.of(["calculate"])
    answer = specialist("问题？", profile)
    assert asked == [("问题？", "agent", profile)]
    # Four searches; two named targets (甲公司 2025, 乙公司 2025), the third repeats one.
    assert answer["self_split"] == dict(searches=4, targets=2)
    assert answer["agent_tools"] == dict(digest="d")


def test_the_single_arm_skips_the_plan_and_an_engine_plan_records_its_call(tmp_path):
    asked = []

    def never(_):
        raise AssertionError("the single arm sends no plan")

    specialists = Specialists()
    with Supervisor(never, specialists, COMPANIES, tmp_path / "s.sqlite") as supervisor:
        answer = supervisor.answer("s1", "甲公司营业收入是多少？", ALL_TOOLS, split=False)
        assert supervisor.status("s1")["state"] == "completed"
        assert supervisor.status("none") == dict(state="not_found")
    assert answer["plan"]["source"] == "single"
    assert answer["plan"]["reason"] == "single_requested"
    assert "model_calls" not in answer["plan"]
    assert specialists.calls == [("甲公司营业收入是多少？", ALL_TOOLS)]

    class Engine:
        calls: list = []

        def plan(self, payload):
            asked.append(payload)
            self.calls = [dict(stage="supervisor_plan", model="m", usage=None)]
            return plan_reply(SPLIT[:2])

    with Supervisor(Engine().plan, Specialists(), COMPANIES, tmp_path / "e.sqlite") as supervisor:
        answer = supervisor.answer("e1", "甲公司、乙公司2025年的现金流？", ALL_TOOLS)
        with pytest.raises(SupervisorError, match="SPLIT_INVALID"):
            supervisor.answer("e2", "问题？", ALL_TOOLS, split="no")
    assert len(asked) == 1
    assert answer["plan"]["model_calls"] == [dict(stage="supervisor_plan", model="m", usage=None)]


def test_the_api_runs_the_supervisor_in_the_background_and_reports_its_usage(tmp_path, monkeypatch):
    from test_library import until
    from test_report_api import client_for

    client, _ = client_for(tmp_path, monkeypatch)
    with client:
        until(lambda: client.get("/ready").status_code == 200)
        service = client.app.state.supervisor  # type: ignore[attr-defined]
        sent, specialists = [], Specialists()

        def plan(payload):
            sent.append(json.loads(payload["messages"][1]["content"]))
            return plan_reply([dict(role="finance", company="自编公司", ask="营业收入是多少")])

        service._plan, service._run = plan, specialists
        # One role: only the always policy splits it (mixed_roles would give it to one agent).
        service.pipeline.settings = service.pipeline.settings.model_copy(
            update=dict(multi_agent_split="always", **PLAIN_AGENT)
        )
        # The synthetic library carries no company metadata; a real one names its issuers.
        service.pipeline.worker.company_names = lambda: ["自编公司"]
        # First with every optional tool on, so the finance role fits the mandate.
        service._tools = lambda: ALL_TOOLS
        started = client.post("/multi-agent", json=dict(question="自编公司2025年营业收入？"))
        assert started.status_code == 202, started.text
        run_id = started.json()["run_id"]
        until(lambda: client.get(f"/multi-agent/{run_id}").json()["state"] != "running")
        done = client.get(f"/multi-agent/{run_id}").json()
        assert done["state"] == "completed", done
        # The supervisor saw the library's company names; the fake run is not in the store.
        assert sent == [dict(question="自编公司2025年营业收入？", companies=["自编公司"])]
        assert done["answer"]["plan"]["source"] == "supervisor"
        assert done["usage"]["runs"] == 1 and done["usage"]["missing_runs"] == 1
        assert specialists.calls[0][0] == "自编公司2025年营业收入是多少？"
        assert specialists.calls[0][1].enabled == ma.ROLES["finance"]
        # The engine's own settings turn no optional tool on: no role fits, so no plan is
        # asked for and the whole question goes to one agent with no optional tool.
        del service._tools
        stock = client.post("/multi-agent", json=dict(question="自编公司营业收入？")).json()
        until(lambda: client.get(f"/multi-agent/{stock['run_id']}").json()["state"] != "running")
        plan = client.get(f"/multi-agent/{stock['run_id']}").json()["answer"]["plan"]
        assert plan["source"] == "single" and plan["reason"] == "no_role_fits"
        assert len(sent) == 1 and specialists.calls[-1][1].enabled == frozenset()
        single = client.post("/multi-agent", json=dict(question="自编公司营业收入？", split=False))
        single_id = single.json()["run_id"]
        until(lambda: client.get(f"/multi-agent/{single_id}").json()["state"] != "running")
        assert len(sent) == 1
        assert client.get("/multi-agent/missing").status_code == 404
        assert client.post("/multi-agent", json=dict(question="", split=True)).status_code == 422
        assert client.post(f"/multi-agent/{run_id}/resume", json={}).status_code == 202


def test_the_whole_run_budget_stops_dispatching_and_lists_what_was_not_run(tmp_path):
    class Costly(Specialists):
        def __call__(self, question, tools):
            return dict(super().__call__(question, tools), usage=dict(calls=6, tokens=20_000))

    with pytest.raises(SupervisorError, match="BUDGET_INVALID"):
        Supervisor(None, None, COMPANIES, tmp_path / "x.sqlite", budget=dict(calls=0))
    with pytest.raises(SupervisorError, match="BUDGET_INVALID"):
        Supervisor(None, None, COMPANIES, tmp_path / "y.sqlite", budget=dict(steps=3))
    specialists = Costly()
    question = "甲公司、乙公司2025年谁的经营现金流更好，甲公司有哪些主要风险？"
    path = tmp_path / "b.sqlite"
    with Supervisor(
        lambda _: plan_reply(SPLIT), specialists, COMPANIES, path, budget=dict(calls=10)
    ) as supervisor:
        answer = supervisor.answer("b1", question, ALL_TOOLS)
    # Checked before each dispatch: 6 calls < 10 runs the second, 12 >= 10 stops the third.
    assert len(specialists.calls) == 2
    assert answer["subtasks"] == 3 and answer["skipped"] == 1
    skipped = answer["parts"][2]
    assert skipped["status"] == "skipped" and skipped["skipped"] == "budget_calls"
    assert skipped["missing_info"] == [
        "未回答（全程预算已用完）：甲公司2025年年度报告提示了哪些主要风险？"
    ]
    budget = answer["budget"]
    assert budget["stopped"] == "budget_calls"
    assert budget["limits"] == dict(ma.BUDGET, calls=10)
    assert budget["spent"]["calls"] == 12 and budget["spent"]["tokens"] == 40_000
    assert answer["status"] == "supported"
    # A finished run under the default budget reports no stop.
    with Supervisor(lambda _: plan_reply(SPLIT[:1]), Costly(), COMPANIES, path) as supervisor:
        assert supervisor.answer("b2", question, ALL_TOOLS)["budget"]["stopped"] is None


def test_calls_usage_counts_every_call_and_only_reported_tokens():
    calls = [
        dict(usage=dict(source="provider", input_tokens=100, output_tokens=7)),
        dict(usage=dict(source="conservative_estimate")),
        dict(usage=None),
    ]
    assert ma.calls_usage(calls) == dict(calls=3, tokens=107)


def test_a_run_that_fails_in_the_background_reports_it_and_resumes(tmp_path, monkeypatch):
    from test_library import until
    from test_report_api import client_for

    client, _ = client_for(tmp_path, monkeypatch)
    with client:
        until(lambda: client.get("/ready").status_code == 200)
        service = client.app.state.supervisor  # type: ignore[attr-defined]
        specialists = Specialists(fail=1)
        service._plan, service._run = (lambda _: plan_reply(SPLIT[:1])), specialists
        run_id = client.post("/multi-agent", json=dict(question="自编公司营业收入？")).json()[
            "run_id"
        ]
        until(lambda: client.get(f"/multi-agent/{run_id}").json()["state"] != "running")
        failed = client.get(f"/multi-agent/{run_id}").json()
        assert failed["state"] == "failed" and failed["error_code"] == "SUPERVISOR_FAILED"
        assert failed["next"] == ["dispatch"]
        assert client.post(f"/multi-agent/{run_id}/resume", json={}).status_code == 202
        until(lambda: client.get(f"/multi-agent/{run_id}").json()["state"] != "running")
        done = client.get(f"/multi-agent/{run_id}").json()
        assert done["state"] == "completed" and done["answer"]["subtasks"] == 1
        # The failed call, then only the resumed one; the plan was not asked again.
        assert len(specialists.calls) == 2


def test_the_planner_is_offered_only_the_roles_the_tools_can_serve(tmp_path, monkeypatch):
    monkeypatch.setattr(ma, "ROLES", DISTINCT_ROLES)
    payloads = []

    def plan(payload):
        payloads.append(payload)
        return plan_reply(SPLIT[2:])

    def role_enum(payload):
        schema = json.dumps(payload["response_format"], ensure_ascii=False)
        return [r for r in ma.ROLES if f'"{r}"' in schema]

    finance_only = ToolProfile.of(["calculate", "load_skill"])
    assert ma.fitting_roles(ALL_TOOLS) == list(ma.ROLES)
    assert ma.fitting_roles(finance_only) == ["finance"]
    assert ma.fitting_roles(ToolProfile.of([])) == []
    # Every role fits: the request is the one it always was.
    full = ma.plan_payload("问题", COMPANIES, "m", roles=list(ma.ROLES))
    assert full == ma.plan_payload("问题", COMPANIES, "m")
    with Supervisor(plan, Specialists(), COMPANIES, tmp_path / "r.sqlite") as supervisor:
        supervisor.answer("r1", "甲公司有哪些主要风险？", finance_only)
        answer = supervisor.answer("r2", "甲公司有哪些主要风险？", ToolProfile.of([]))
    # Only finance was offered; the plan named events anyway and the mandate refused it.
    assert role_enum(payloads[0]) == ["finance"]
    assert "这次只能用这些专职助手：finance" in payloads[0]["messages"][0]["content"]
    # No role fits: no plan request at all.
    assert len(payloads) == 1 and answer["plan"]["reason"] == "no_role_fits"


def test_mixed_roles_splits_only_a_plan_of_two_kinds(tmp_path):
    # #91 follow-up: several companies of one kind go to one agent under "mixed_roles".
    peers_only = [
        dict(role="peers", company="甲公司", ask="经营活动产生的现金流量净额是多少"),
        dict(role="peers", company="乙公司", ask="经营活动产生的现金流量净额是多少"),
    ]
    question = "2025年甲公司和乙公司经营活动产生的现金流量净额各是多少？"
    specialists = Specialists()
    with Supervisor(
        lambda _: plan_reply(peers_only),
        specialists,
        COMPANIES,
        tmp_path / "one.sqlite",
        split="mixed_roles",
    ) as supervisor:
        answer = supervisor.answer("s1", question, ALL_TOOLS)
    assert answer["plan"]["source"] == "single" and answer["plan"]["reason"] == "one_role"
    assert answer["plan"]["split_policy"] == "mixed_roles"
    assert specialists.calls == [(question, ALL_TOOLS)]
    specialists = Specialists()
    with Supervisor(
        lambda _: plan_reply(SPLIT), specialists, COMPANIES, tmp_path / "two.sqlite",
        split="mixed_roles",
    ) as supervisor:  # fmt: skip
        answer = supervisor.answer("s2", "甲乙两家现金流与甲公司风险", ALL_TOOLS)
    assert answer["plan"]["source"] == "supervisor" and answer["subtasks"] == 3
    with pytest.raises(SupervisorError, match="SPLIT_POLICY_INVALID"):
        Supervisor(lambda _: None, specialists, COMPANIES, tmp_path / "x.sqlite", split="maybe")
