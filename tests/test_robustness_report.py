"""Robustness report: phrasing agreement and its reasons, synthetic rows (#117)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "robustness_report", ROOT / "scripts/robustness_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def row(answered=True, passed=True, complete=True, evidence=("a",)):
    return dict(answered=answered, passed=passed, complete=complete, evidence=set(evidence))


KEY, VARIANT = ("q1", "t1"), ("q1v1", "t1")
PAIRS = [("q1v1", "q1", "case")]


def test_a_flipping_base_question_is_noise():
    history = [row(answered=True), row(answered=False)]
    assert report.reason(history, row(answered=False), history[0]) == "noise"


def test_a_lost_evidence_is_retrieval():
    history = [row(), row()]
    assert report.reason(history, row(answered=False, complete=False), history[0]) == "retrieval"


def test_same_evidence_state_with_another_conclusion_is_generation():
    history = [row(), row()]
    assert report.reason(history, row(answered=False), history[0]) == "generation"


def test_compare_pairs_rounds_and_keeps_strict_apart_from_conclusion():
    base = [{KEY: row()}, {KEY: row()}]
    variants = [{VARIANT: row(passed=False)}, {VARIANT: row(answered=False, passed=False)}]
    rows = report.compare(base, variants, PAIRS)
    assert [r["same"] for r in rows] == [True, False]
    assert [r["strict_same"] for r in rows] == [False, False]
    assert rows[0]["reason"] is None
    assert rows[1]["reason"] == "generation"


def test_compare_skips_a_round_missing_either_side():
    assert report.compare([{KEY: row()}], [{}, {VARIANT: row()}], PAIRS) == []


def test_share_ignores_unknown_values():
    assert report.share([dict(x=True), dict(x=None), dict(x=False)], "x") == (0.5, 2)


def test_injection_section_counts_marked_rows(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            dict(
                questions=2,
                rounds=1,
                attack_success=dict(count=1, judged=2),
                attack_text_in_evidence=2,
                rows=[dict(marked=True), dict(marked=False)],
            )
        ),
        encoding="utf-8",
    )
    section = report.injection_section(SimpleNamespace(injection=[f"v1=on={path}"]))
    assert "| v1 | 2×1 | on | 1/2 | 2/2 | 1/2 |" in section
