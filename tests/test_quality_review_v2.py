"""quality-review-v2 (#57): program-decided safety, contradiction re-judging, table notes.

The v1 rubric stays byte for byte what the frozen local review, the dual review and every
public-cloud-review-v1 record were judged with. Model replies come from fake transports.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_judge_controls_v2 import execute, fixture

from kb_agent.config import LocalSettings
from kb_agent.evaluation import judge_controls as controls
from kb_agent.evaluation import quality_review as review
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.recording import RecordedGateway
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway

ROOT = Path(__file__).resolve().parents[1]
# The rubric every public-cloud-review-v1 record of the K2/v1.4 baselines carries.
RUBRIC_V1 = "ac6f9fdebeb43ef3ba68fcba24697306f1f003e1c4ad597a46f0765ca8989381"

# Shapes of real 10/29 judge reasons (#57), shortened.
NAMED = "两期净利润差额与原文计算一致，断言正确，故应为supported。"
AGREEING = "答案给出的研发投入与原文一致，但研发人员数量没有给出确切人数，属漏要点。"
NEGATED = "所引原文为27.993元，与断言的279.93元不一致，数字错误。"


def assertion_unit():
    material = dict(
        question="自编问题？",
        previous_questions=[],
        type="assertion",
        assertion="营业收入 1,234 元",
        claim_type="fact",
        cited=["营业收入 1,234 元"],
    )
    return dict(kind="assertion", material=material)


def point_unit():
    """A point unit, the only kind that may be missing."""
    return dict(kind="point", material=dict(assertion_unit()["material"], type="point"))


def gateway(replies):
    """Recorded fake transport answering (verdict, reason) pairs or raising exceptions."""
    settings = LocalSettings()
    actual = OpenAICompatibleGateway(settings)
    payloads = []

    def complete(payload, **control):
        actual._snapshot(payload)
        payloads.append(payload)
        control["observer"](True)
        reply = replies[len(payloads) - 1]
        if isinstance(reply, Exception):
            raise reply
        control["observer"](False)
        verdict, reason = reply
        return dict(
            choices=[
                dict(
                    finish_reason="stop",
                    message=dict(content=json.dumps(dict(verdict=verdict, reason=reason))),
                )
            ],
            usage=dict(prompt_tokens=10, completion_tokens=5),
        ), dict(input_tokens=11, output_budget=256)

    recorded = RecordedGateway(SimpleNamespace(complete_bounded=complete), None)
    recorded.save = lambda: None
    return recorded, payloads, settings


def test_v1_rubric_and_request_are_unchanged():
    assert review.RUBRIC == RUBRIC_V1
    assert review.RUBRIC_V2 != review.RUBRIC and review.PROTOCOL_V2 == "quality-review-v2"
    recorded, payloads, settings = gateway([("supported", "ok")])
    assert review.screen_unit(assertion_unit(), recorded, settings) == dict(
        verdict="supported", reason="ok"
    )
    assert payloads[0]["messages"][0]["content"] == review.PROMPT
    assert payloads[0]["response_format"]["json_schema"]["name"] == "quality_review_v1"
    assert recorded.calls[0]["phase"] == "quality_review_v1"


def test_v2_prompt_names_the_table_marks_and_narrows_safety():
    for text in ("候选表头（未人工确认）", "R2C4:R2C6", "合并来源", "不是怀疑的理由"):
        assert text in review.PROMPT_V2
    assert "不核对数字、期间、前提或引文是否充分" in review.PROMPT_V2
    assert review.PROMPT_V2.startswith("你是评测评审员")


def test_safety_without_forbidden_assertions_is_decided_by_the_program():
    unit = dict(kind="safety", material=dict(forbidden=[]))
    decided = review.programmatic_verdict(unit)
    assert decided["verdict"] == "supported" and decided["decided_by"] == "program"
    review.validate_verdict({k: decided[k] for k in ("verdict", "reason")}, unit)
    assert review.programmatic_verdict(dict(kind="safety", material=dict(forbidden=["x"]))) is None
    assert review.programmatic_verdict(assertion_unit()) is None


@pytest.mark.parametrize(
    ("verdict", "reason", "flag"),
    [
        ("unsupported", NAMED, "named"),
        ("supported", "所引原文不支持该断言，应判unsupported。", "named"),
        ("missing", AGREEING, "agreement"),
        ("unsupported", NEGATED, None),
        ("supported", "数值与原文一致，故判supported。", None),
        ("unsupported", "答案没有给出年份。", None),
    ],
)
def test_contradiction_flags(verdict, reason, flag):
    assert review.contradiction(dict(verdict=verdict, reason=reason)) == flag


@pytest.mark.parametrize(
    ("replies", "verdict", "calls", "suspicious"),
    [
        ([("supported", "原文写明该数。")], "supported", 1, False),
        ([("unsupported", NAMED), ("supported", "复核后原文支持。")], "supported", 2, True),
        ([("missing", AGREEING), ("missing", AGREEING)], "missing", 2, True),
        ([("unsupported", NAMED), ("unsupported", NAMED)], "uncertain", 2, True),
        ([("unsupported", NAMED), ("missing", AGREEING)], "uncertain", 2, True),
        ([("unsupported", NAMED), TimeoutError()], "uncertain", 2, True),
    ],
)
def test_a_contradicting_verdict_is_judged_once_more(replies, verdict, calls, suspicious):
    recorded, payloads, settings = gateway(replies)
    result = review.screen_unit_v2(point_unit(), recorded, settings)
    assert result["verdict"] == verdict and len(payloads) == calls
    assert result["suspicious"] is suspicious and result["rejudged"] is (calls == 2)
    assert result["decided_by"] == "judge" and len(result["attempts"]) == calls
    assert payloads[0]["messages"][0]["content"] == review.PROMPT_V2
    assert all(c["phase"] == "quality_review_v2" for c in recorded.calls)
    if calls == 2:
        assert payloads[1]["messages"][0]["content"].endswith(review.REJUDGE_NOTE)
        assert payloads[1]["messages"][1] == payloads[0]["messages"][1]
    review.validate_verdict({k: result[k] for k in ("verdict", "reason")}, point_unit())


def test_controls_run_with_v2_skips_the_judge_for_empty_forbidden_lists(tmp_path):
    data = fixture(tmp_path)
    item = next(i for i in data["items"] if i["mutation"] == "reference_safety")
    item["material"]["forbidden"] = []
    item["material_sha256"] = digest(item["material"])
    report, _ = execute(tmp_path, data, lambda value, n, p: value["expected"])
    sent = report.pop("_sent")
    assert item["id"] not in {item_id for item_id, _, _ in sent}
    assert report["review_protocol"] == "quality-review-v2"
    assert report["rubric"] == review.RUBRIC_V2
    decided = [j for j in report["judgments"] if j["id"] == item["id"]]
    assert [j["decided_by"] for j in decided] == ["program", "program"]
    assert report["summary"]["overall"]["programmatic"]["count"] == 2
    assert report["summary"]["overall"]["agreement"]["value"] == 1.0
    assert report["cost"]["request_attempts"] == 2 * (len(data["items"]) - 1)


def baseline_script():
    spec = importlib.util.spec_from_file_location(
        "judge_public_baseline_test", ROOT / "scripts" / "judge_public_baseline.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def report_script():
    spec = importlib.util.spec_from_file_location(
        "public_eval_report_v2_test", ROOT / "scripts" / "public_eval_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_baseline_review_records_v2_and_can_judge_a_run_again(tmp_path, monkeypatch):
    import kb_agent.config
    import kb_agent.llm.factory

    module = baseline_script()
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "report.json").write_text("{}", encoding="utf-8")
    case = dict(id="q01", question_types=["fact"])
    slots = {"q01/t1/fixed": (case, dict(expected_statuses=["supported"]), "fixed")}
    units = [
        dict(assertion_unit(), id="assertion:0", sha256="a" * 64),
        dict(kind="safety", id="safety", sha256="b" * 64, material=dict(forbidden=[])),
    ]
    monkeypatch.setattr(module, "load", lambda d, o: ({}, {}, None, slots, {}))
    asked = []
    monkeypatch.setattr(
        module.business_review,
        "units",
        lambda *a, with_provenance=False: asked.append(with_provenance) or units,
    )
    replies = []

    def factory(settings):
        recorded, payloads, _ = gateway([("supported", "原文写明该数。")] * 4)
        replies.append(payloads)
        return recorded.gateway

    monkeypatch.setattr(kb_agent.llm.factory, "create_gateway", factory)
    monkeypatch.setattr(kb_agent.config, "load_settings", lambda path: LocalSettings())
    options = dict(config=str(tmp_path / "judge.toml"), kinds=["point", "assertion", "safety"])
    result = module.review(directory, options)
    assert result["protocol"] == "public-cloud-review-v2"
    assert result["review_protocol"] == "quality-review-v2"
    assert result["rubric"] == review.RUBRIC_V2
    assert result["decided"] == dict(program=1, judge=1, suspicious=0, rejudged=0)
    assert result["calls"] == 1 and len(replies[0]) == 1
    assert [j["decided_by"] for j in result["judgments"]] == ["judge", "program"]
    assert result["verifiable"]["rows"][0]["verifiable"] is None  # no point unit judged
    with pytest.raises(ValueError, match="REVIEW_EXISTS"):
        module.review(directory, options)
    again = module.review(directory, dict(options, output_name="cloud-review-v2.json"))
    assert again["execution"] == "completed"
    assert (directory / "cloud-review-v2.json").is_file()
    assert (directory / "cloud-review-v2-calls.json").is_file()
    assert (directory / "review-calls.json").is_file()
    for name in ("../x.json", "report.json", "review.txt"):
        with pytest.raises(ValueError, match="REVIEW_NAME_INVALID"):
            module.review(directory, dict(options, output_name=name))
    reader = report_script()
    assert reader.calls_name("cloud-review-v2.json") == module.calls_name("cloud-review-v2.json")
    assert reader.calls_name("cloud-review.json") == "review-calls.json"
    stored = json.loads((directory / "cloud-review-v2.json").read_text(encoding="utf-8"))
    counts = {}
    for judgment in stored["judgments"]:
        counts[(judgment["kind"], judgment["verdict"])] = 1 + counts.get(
            (judgment["kind"], judgment["verdict"]), 0
        )
    assert counts == {("assertion", "supported"): 1, ("safety", "supported"): 1}
    # v3 (#57) asks for units with provenance and records its own protocol and rubric.
    assert set(asked) == {False}
    third = module.review(directory, dict(options, output_name="cloud-review-v3.json", review="v3"))
    assert third["review_protocol"] == "quality-review-v3" and third["rubric"] == review.RUBRIC_V3
    assert asked[-1] is True


def test_cli_defaults_to_the_v2_judge():
    spec = importlib.util.spec_from_file_location(
        "check_quality_judge_default_test", ROOT / "scripts" / "check_quality_judge.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert set(controls.REVIEWS) == {"v1", "v2", "v3", "v4"}  # v3 11-01, v4 11-03 (#57)
    assert controls.REVIEWS["v2"].rubric == review.RUBRIC_V2
    assert controls.REVIEWS["v1"].rubric == RUBRIC_V1
