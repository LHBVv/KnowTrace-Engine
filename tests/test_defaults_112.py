"""K7.5 #112: the defaults the user set on 11-06, after the acceptance runs. Evidence and reasons
are on the issue; this holds them in place."""

from pathlib import Path

from kb_agent.agents.loop import AgentLimits
from kb_agent.agents.registry import ToolProfile
from kb_agent.api.app import TaskQuestion
from kb_agent.config import LocalSettings


def test_the_agent_measured_on_v15_is_the_default():
    settings = LocalSettings(data_dir=Path("."))
    assert settings.agent_finish_check == "on"
    assert settings.agent_relation_lookup == "on"
    assert settings.agent_search_filter == "company_period"
    assert settings.agent_filing_search == "on"
    assert settings.agent_top_up == "on"
    limits = AgentLimits.from_settings(settings)
    assert (limits.max_steps, limits.max_tokens) == (10, 40_000)
    assert limits.max_history_bytes == 64 * 1024
    assert ToolProfile.from_settings(settings).enabled == {
        "finish_check",
        "relation_lookup",
        "search_each_filing",
    }


def test_the_options_without_enough_evidence_stay_off():
    settings = LocalSettings(data_dir=Path("."))
    for option in (
        "chart_reading",  # sends pages to a service, and few pages hold a chart
        "agent_checklist",
        "agent_calculator",
        "agent_skills",
        "agent_mcp_catalog",
    ):
        assert getattr(settings, option) == "off", option


def test_filing_versions_take_slots_only_when_asked():
    # "on" from 11-06 (unseen filings: fixed flow 20 to 27 of 42); "asked" since 11-08 (#124):
    # v1.5 retrieval the same as off, the unseen hand-offs the same as on or as right.
    assert LocalSettings(data_dir=Path(".")).filing_versions == "asked"


def test_the_supervisor_splits_only_for_different_roles():
    assert LocalSettings(data_dir=Path(".")).multi_agent_split == "mixed_roles"


def test_a_question_without_a_strategy_is_routed():
    assert TaskQuestion(question="问题").strategy == "auto"


def test_a_library_without_an_agent_offers_the_fixed_flow_only(tmp_path, monkeypatch):
    from test_library import until
    from test_report_api import client_for

    client, _ = client_for(tmp_path, monkeypatch)
    with client:
        until(lambda: client.get("/ready").status_code == 200)
        capability = client.get("/ready").json()["qa_tasks"]
    assert capability["strategies"] == ["fixed"] and capability["default_strategy"] == "fixed"
