"""Judge v4: answer relevance, three levels, reported apart from the
verifiable pass rate; v3's units and rubric are unchanged."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_quality_metrics import example  # noqa: F401  (fixture)
from test_quality_review_v2 import assertion_unit, gateway

from kb_agent.evaluation import quality_metrics as metrics
from kb_agent.evaluation import quality_review as review
from kb_agent.evaluation import verifiable

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def turn_units(example, **options):  # noqa: F811
    data, sha, raw = example
    sources, slots, rows = metrics.observations(data, sha, raw)
    key, (case, turn, _) = next(iter(slots.items()))
    return review.units(case, turn, rows[key], sources, **options)


def test_a_v4_turn_gains_one_relevance_unit_with_the_reply_only(example):  # noqa: F811
    plain = turn_units(example, with_provenance=True)
    assert "relevance" not in {u["kind"] for u in plain}
    with_relevance = turn_units(example, with_provenance=True, with_relevance=True)
    # The v3 units are byte-identical; only the relevance unit is added.
    assert with_relevance[: len(plain)] == plain
    [unit] = [u for u in with_relevance if u["kind"] == "relevance"]
    material = unit["material"]
    assert set(material) == {"question", "previous_questions", "type", "reply"}
    assert set(material["reply"]) == {"status", "conclusions", "missing_info"}
    assert all(type(c) is str for c in material["reply"]["conclusions"])


def relevance_unit():
    material = dict(
        question="自编公司 2024 和 2025 年营业收入各是多少？",
        previous_questions=[],
        type="relevance",
        reply=dict(status="supported", conclusions=["2025 年营业收入 12 亿元。"], missing_info=[]),
    )
    return dict(kind="relevance", material=material)


def test_relevance_is_judged_on_its_own_rubric_and_v3_units_as_before():
    recorded, payloads, settings = gateway([("partial", "只答了 2025 年，没答 2024 年。")])
    value = review.screen_unit_v4(relevance_unit(), recorded, settings)
    assert value["verdict"] == "partial" and value["decided_by"] == "judge"
    assert payloads[0]["messages"][0]["content"] == review.RELEVANCE_PROMPT
    schema = payloads[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["verdict"]["enum"] == ["direct", "partial", "off"]
    # A claim unit goes to v3's rules plus the line on the evidence's money unit.
    recorded, payloads, settings = gateway([("supported", "所引原文支持该断言。")])
    assert review.screen_unit_v4(assertion_unit(), recorded, settings)["verdict"] == "supported"
    prompt = payloads[0]["messages"][0]["content"]
    assert prompt == review.PROMPT_V4 == review.PROMPT_V3 + "\n" + review.UNIT_RULE
    # A claim verdict on a relevance unit, or a relevance verdict on a claim unit, fails.
    with pytest.raises(ValueError, match="QUALITY_DATASET_INVALID"):
        review.validate_verdict(dict(verdict="supported", reason="r"), relevance_unit())
    with pytest.raises(ValueError, match="QUALITY_DATASET_INVALID"):
        review.validate_verdict(dict(verdict="direct", reason="r"), assertion_unit())
    assert review.RUBRIC_V4 != review.RUBRIC_V3


def judgment(key, kind, verdict, unit_id=None):
    return dict(key=key, id=unit_id or kind, kind=kind, verdict=verdict)


def slots():
    case = dict(id="q01", question_types=["fact"])
    turn = dict(id="t1", expected_statuses=["supported"])
    return {
        "q01/t1/fixed": (case, turn, "fixed"),
        "q02/t1/fixed": (dict(case, id="q02"), turn, "fixed"),
    }


def test_relevance_never_moves_the_verifiable_rate_and_is_summarized_apart():
    claims = [
        judgment("q01/t1/fixed", "point", "supported", "point:p1"),
        judgment("q01/t1/fixed", "safety", "supported"),
        judgment("q02/t1/fixed", "point", "missing", "point:p1"),
        judgment("q02/t1/fixed", "safety", "supported"),
    ]
    # A relevance request that failed stays uncertain; the turn stays known.
    with_relevance = [
        *claims,
        judgment("q01/t1/fixed", "relevance", "direct"),
        judgment("q02/t1/fixed", "relevance", "uncertain"),
    ]
    assert verifiable.turn_rows(slots(), with_relevance) == verifiable.turn_rows(slots(), claims)
    judge = script("judge_public_baseline")
    rows, summary = judge.summarize(with_relevance, slots())
    assert [r["relevance"] for r in rows] == ["direct", None]
    assert summary["fixed"]["answer_relevance"] == dict(value=1.0, n=1)
    assert summary["fixed"]["verdicts"]["relevance"] == {"direct": 1, "uncertain": 1}
    # A v3 review keeps its summary shape.
    _, plain = judge.summarize(claims, slots())
    assert (
        "answer_relevance" not in plain["fixed"] and "relevance" not in plain["fixed"]["verdicts"]
    )


def test_the_report_card_counts_claims_only_and_shows_relevance_when_judged():
    report = script("public_eval_report")
    with_relevance = [
        judgment("q01/t1/fixed", "point", "supported", "point:p1"),
        judgment("q01/t1/fixed", "relevance", "direct"),
        judgment("q02/t1/fixed", "relevance", "partial"),
        judgment("q02/t1/fixed", "relevance", "uncertain"),
    ]
    run = dict(
        label="r1",
        review=dict(kinds=["point", "assertion", "safety", "relevance"], judgments=with_relevance),
        inputs=dict(candidates_file_sha256="s"),
        metrics=dict(rows=[dict(case_id="q01", turn_id="t1", strategy="fixed")]),
    )
    counts = report.claim_counts(run, {"s": {"q01/t1": 1}})
    assert dict(counts["fixed"]["point"]) == {"supported": 1}
    lines = report.relevance_section([run], ["arm"])
    assert lines[0] == "## 答案相关性（评委 v4）"
    assert "| arm | fixed | 50.0% | 1 | 1 | 0 | 1 |" in lines
    plain = dict(run, review=dict(run["review"], judgments=with_relevance[:1]))
    assert report.relevance_section([plain], ["arm"]) == []


def test_the_cli_judges_relevance_by_default_only_under_v4(monkeypatch, tmp_path):
    judge = script("judge_public_baseline")
    seen = []
    monkeypatch.setattr(judge, "review", lambda directory, options: seen.append(options) or dict(
        execution="completed", judgments=[], decided={}, calls=0, wall_seconds=0, summary={}
    ))  # fmt: skip
    for review_name, kinds in (("v3", ["point", "assertion", "safety"]),
                               ("v4", ["point", "assertion", "safety", "relevance"])):  # fmt: skip
        argv = [
            "judge",
            str(tmp_path),
            "--config",
            "c.toml",
            "--snapshot",
            "s.json",
            "--review",
            review_name,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        try:
            judge.main()
        except (KeyError, TypeError):
            pass  # only the parsed options matter here
        assert seen[-1]["kinds"] == kinds
        assert json.dumps(seen[-1])  # plain options
