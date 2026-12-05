"""#43: instruction skills (SKILL.md) the agent may load; text only, off by default."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_plain import PLAIN_AGENT
from test_agent_loop import FinishingPlanner, action
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot

from kb_agent.agents.loop import AgentError, PlannerLoop
from kb_agent.agents.planner import (
    PLANNER_PROMPT,
    SKILL_PROMPT,
    LocalPlanner,
    planning_view,
    skill_prompt,
)
from kb_agent.agents.skills import SkillError, load_skills, parse_skill
from kb_agent.agents.tools import (
    ACTION,
    CALCULATOR_SKILL_ACTION,
    SKILL_ACTION,
    ToolError,
    action_schema,
)
from kb_agent.config import LocalSettings
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.persistent import IndexStore

TEXTS = ("自编公司营业收入 55 亿元，上年营业收入 44 亿元。",)
SKILL = "---\nname: demo-skill\ndescription: 自编说明\n---\n\n先查主要会计数据表。\n"


@pytest.fixture
def engine(tmp_path):
    def open_with(skills):
        settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False, agent_skills=skills)
        return LibraryRetriever(settings, embedder=embedding, indexes=indexes)

    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    with indexes.build(make_snapshot(tmp_path, embedding, texts=TEXTS), embedding):
        pass
    return open_with


def test_the_builtin_skill_is_text_with_a_short_description():
    (skill,) = load_skills()
    assert skill.name == "finance-metrics"
    assert "归母" in skill.description and len(skill.description) <= 300
    assert skill.instructions.startswith("# 财报指标口径") and "调整后" in skill.instructions
    assert len(skill.sha256) == 64


@pytest.mark.parametrize(
    "case",
    [
        "no_front_matter",
        "unclosed",
        "extra_key",
        "repeated_key",
        "other_name",
        "bad_name",
        "empty_description",
        "empty_body",
        "long_body",
        "not_utf8",
    ],
)
def test_a_malformed_skill_file_is_refused(case):
    text, name = SKILL, "demo-skill"
    if case == "no_front_matter":
        text = "先查主要会计数据表。\n"
    elif case == "unclosed":
        text = "---\nname: demo-skill\ndescription: 自编说明\n先查。\n"
    elif case == "extra_key":
        text = text.replace("description:", "allowed-tools: Bash\ndescription:")
    elif case == "repeated_key":
        text = text.replace("description:", "name: demo-skill\ndescription:")
    elif case == "other_name":
        name = "another-skill"
    elif case == "bad_name":
        text, name = text.replace("demo-skill", "Demo_Skill"), "Demo_Skill"
    elif case == "empty_description":
        text = text.replace("自编说明", "")
    elif case == "empty_body":
        text = text.split("\n\n")[0] + "\n"
    elif case == "long_body":
        text += "说" * 6001
    raw = text.encode("gbk") if case == "not_utf8" else text.encode("utf-8")
    if case == "not_utf8":
        raw = raw.replace("自编".encode("gbk"), b"\xff\xfe")
    with pytest.raises(SkillError, match="SKILL_INVALID"):
        parse_skill(raw, name)


def test_only_skill_md_is_read_and_other_files_never_matter(tmp_path):
    folder = tmp_path / "demo-skill"
    folder.mkdir()
    (folder / "SKILL.md").write_bytes(SKILL.encode())
    (folder / "run.py").write_text("raise SystemExit('never run')", encoding="utf-8")
    (tmp_path / "README.txt").write_text("not a skill", encoding="utf-8")
    (skill,) = load_skills(tmp_path)
    assert (skill.name, skill.instructions) == ("demo-skill", "先查主要会计数据表。")
    (tmp_path / "empty-skill").mkdir()
    with pytest.raises(SkillError, match="SKILL_INVALID"):
        load_skills(tmp_path)  # A skill folder without SKILL.md fails the whole set.


def test_off_by_default_the_schema_prompt_and_adapter_are_unchanged():
    assert action_schema() == ACTION.json_schema()
    assert "load_skill" not in json.dumps(action_schema())
    assert "load_skill" in json.dumps(action_schema(False, True))
    planner = LocalPlanner(LocalSettings(data_dir=Path("."), **PLAIN_AGENT), gateway=object())
    assert planner.skills == () and planner.action_adapter is ACTION
    on = LocalPlanner(
        LocalSettings(data_dir=Path("."), agent_skills="on", **PLAIN_AGENT), gateway=object()
    )
    assert [s.name for s in on.skills] == ["finance-metrics"]
    assert on.action_adapter is SKILL_ACTION
    both = LocalPlanner(
        LocalSettings(data_dir=Path("."), agent_skills="on", agent_calculator="on", **PLAIN_AGENT),
        gateway=object(),
    )
    assert both.action_adapter is CALCULATOR_SKILL_ACTION
    assert SKILL_PROMPT not in PLANNER_PROMPT


def test_a_skill_is_offered_until_read(monkeypatch):
    seen = []
    planner = LocalPlanner(
        LocalSettings(data_dir=Path("."), agent_skills="on", **PLAIN_AGENT), gateway=object()
    )
    monkeypatch.setattr(planner, "_complete", lambda question, data, **kw: seen.append((data, kw)))
    planner.plan("问题", [], output_tokens=8, token_limit=100, deadline=None, cancelled=None)
    data, kw = seen[-1]
    assert kw["prompt"] == PLANNER_PROMPT + skill_prompt(planner.skills)
    assert "- finance-metrics：" in kw["prompt"]
    names = kw["schema"]["$defs"]["SkillArguments"]["properties"]["name"]
    assert names["enum"] == ["finance-metrics"]
    loaded = dict(
        action=dict(tool="load_skill", arguments=dict(name="finance-metrics")),
        result=dict(data=dict(skill="finance-metrics", instructions="先查。")),
    )
    planner.plan("问题", [loaded], output_tokens=8, token_limit=100, deadline=None, cancelled=None)
    data, kw = seen[-1]
    assert kw["prompt"] == PLANNER_PROMPT
    assert "load_skill" not in json.dumps(kw["schema"])
    assert data["untrusted_tool_observations"][0]["data"]["instructions"] == "先查。"


def test_the_session_returns_the_text_and_refuses_what_it_lacks(engine):
    with engine("on") as retriever:
        session = retriever.tool_session()
        data = session.execute(action("load_skill", name="finance-metrics"))["data"]
        assert data["skill"] == "finance-metrics" and "合并口径" in data["instructions"]
        with pytest.raises(ToolError, match="TOOL_TARGET_NOT_FOUND"):
            session.execute(action("load_skill", name="unknown-skill"))
    with engine("off") as retriever:
        with pytest.raises(ToolError, match="TOOL_INVALID"):
            retriever.tool_session().execute(action("load_skill", name="finance-metrics"))


def test_the_agent_reads_a_skill_then_evidence_and_the_skill_is_never_selectable(engine):
    def read(observations):
        hit = observations[-1]["result"]["data"]["hits"][0]
        return action("read_context", ref_id=hit["ref_id"])

    def finish(observations):
        context = observations[-1]["result"]["data"]["context"]["context_id"]
        return action("finish", status="sufficient", context_ids=[context])

    with engine("on") as retriever:
        script = [
            action("load_skill", name="finance-metrics"),
            action("keyword_search", query="营业收入"),
            read,
            finish,
        ]
        result = PlannerLoop(FinishingPlanner(script)).run("自编营业收入", retriever.tool_session())
        assert result.mode == "agent"
        assert [row["action"]["tool"] for row in result.process()] == [
            "load_skill",
            "keyword_search",
            "read_context",
            "finish",
        ]
        observations = [dict(action=r["action"], result=r["result"]) for r in result.process()]
        assert planning_view(observations[:1])[0]["data"]["skill"] == "finance-metrics"
        # A skill has no context ID; finish can only name read texts.
        bad = [action("load_skill", name="finance-metrics"), action("finish", **_skill_finish())]
        with pytest.raises(AgentError, match="AGENT_ACTION_INVALID|TOOL_INVALID"):
            PlannerLoop(FinishingPlanner(bad)).run("自编营业收入", retriever.tool_session())


def _skill_finish():
    return dict(status="sufficient", context_ids=["finance-metrics"])
