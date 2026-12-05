"""Quality-cost table from stored runs: synthetic rows, numbers and ids only (#118)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "eval_tradeoff_report", ROOT / "scripts/eval_tradeoff_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

PRICES = dict(input=1.0, output=2.0)


def row(passed, wall_ms=1000, tokens=(1000, 100), calls=1):
    return dict(
        passed=passed,
        wall_ms=wall_ms,
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        calls=calls,
        split="regression",
    )


def test_figures_average_rounds_per_question():
    rounds = [
        {"a": row(True), "b": row(False)},
        {"a": row(True), "b": row(True)},
    ]
    numbers = report.figures(rounds, ["a", "b"], PRICES)
    assert numbers["rate"] == pytest.approx(0.75)
    assert (numbers["rate_min"], numbers["rate_max"]) == (0.5, 1.0)
    assert numbers["cost"] == pytest.approx(1000 / 1e6 + 200 / 1e6)
    assert numbers["ci_low"] <= numbers["rate"] <= numbers["ci_high"]


def test_replay_takes_each_turn_from_its_routed_arm_in_the_same_round():
    fixed = [{"a": row(True, 1), "b": row(False, 2)}]
    agent = [{"a": row(False, 3), "b": row(True, 4)}]
    result = report.replayed(fixed, agent, {"a": "lookup", "b": "open"})
    assert result[0]["a"]["wall_ms"] == 1
    assert result[0]["b"]["wall_ms"] == 4


def test_a_configuration_is_dominated_only_when_no_better_on_anything():
    rows = dict(
        cheap=dict(rate=0.70, cost=1.0, p50=5.0),
        worse=dict(rate=0.69, cost=2.0, p50=6.0),
        dearer=dict(rate=0.75, cost=3.0, p50=9.0),
    )
    assert report.dominated(rows) == {"worse": "cheap"}


def test_a_tie_is_not_domination():
    rows = dict(a=dict(rate=0.7, cost=1.0, p50=5.0), b=dict(rate=0.7, cost=1.0, p50=5.0))
    assert report.dominated(rows) == {}


def test_paired_counts_questions_not_rounds():
    base = [{"a": row(False), "b": row(True)}, {"a": row(False), "b": row(True)}]
    other = [{"a": row(True), "b": row(True)}, {"a": row(False), "b": row(True)}]
    assert report.paired(base, other, ["a", "b"]) == dict(better=1, worse=0, p=1.0)


def test_insert_section_replaces_the_previous_one(tmp_path):
    path = tmp_path / "report.md"
    path.write_text("# Card\n", encoding="utf-8")
    first = f"{report.MARK_BEGIN}\none\n{report.MARK_END}"
    second = f"{report.MARK_BEGIN}\ntwo\n{report.MARK_END}"
    report.insert_section(path, first)
    report.insert_section(path, second)
    text = path.read_text(encoding="utf-8")
    assert text.count(report.MARK_BEGIN) == 1
    assert "two" in text and "one" not in text
    assert text.startswith("# Card")
