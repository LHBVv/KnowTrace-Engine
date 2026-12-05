"""Retrieval-only comparison: aggregation and question pairing on synthetic rows (K3)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "public_retrieval_compare", ROOT / "scripts/public_retrieval_compare.py"
)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def row(case, complete, recall5, recall20, tokens, wall=1000, turn="t1"):
    return dict(
        case=case,
        turn=turn,
        evidence_complete=complete,
        point_recall5=recall5,
        point_recall20=recall20,
        point_mrr5=None if recall5 is None else 1.0,
        point_mrr20=None if recall20 is None else 0.5,
        input_tokens=tokens,
        evidence_characters=tokens * 2,
        rerank_ms=wall / 2,
        wall_ms=wall,
    )


def test_summary_skips_questions_without_evidence_and_keeps_counts_honest():
    rows = [
        row("t1", True, 1.0, 1.0, 100, 1000),
        row("t2", False, 0.5, 1.0, 300, 3000),
        row("t3", None, None, None, 0, 2000),  # An undisclosed-information question.
    ]
    summary = compare.summarize(rows)
    assert summary["evidence_complete"] == dict(passed=1, observed=2)
    assert summary["point_recall5"] == 0.75 and summary["recall_observed"] == 2
    assert summary["input_tokens_total"] == 400 and summary["wall_ms_p50"] == 2000
    assert summary["wall_ms_p95"] == 3000


def test_compare_pairs_questions_and_reports_direction_with_a_sign_test():
    # Every single-turn case has turn t1, so pairing must key on the case as well.
    before = dict(rows=[row("q01", False, 0.5, 1.0, 100), row("q02", True, 1.0, 1.0, 100)])
    after = dict(rows=[row("q01", True, 1.0, 1.0, 150), row("q02", True, 0.5, 1.0, 150)])
    result = compare.compare(before, after)
    assert result["questions"] == 2
    assert result["evidence_complete"] == dict(better=["q01/t1"], worse=[], p=1.0)
    assert result["point_recall5"] == dict(better=["q01/t1"], worse=["q02/t1"], p=1.0)
    assert result["point_recall20"] == dict(better=[], worse=[], p=1.0)
    assert result["input_tokens_delta_mean"] == 50 and result["input_tokens_ratio"] == 1.5
    assert compare.sign_test(6, 0) == 0.03125


def test_compare_refuses_a_run_with_repeated_questions():
    rows = [row("q01", True, 1.0, 1.0, 100), row("q01", True, 1.0, 1.0, 100)]
    with pytest.raises(ValueError):
        compare.compare(dict(rows=rows), dict(rows=rows[:1]))


def test_compare_says_whether_both_runs_used_the_same_question_set():
    rows = [row("q01", True, 1.0, 1.0, 100)]
    same = compare.compare(dict(rows=rows), dict(rows=rows))
    assert same["same_question_set"] is True and same["question_sets"] == ["?", "?"]
    old, new = (dict(rows=rows, inputs=dict(candidates_file_sha256=c * 64)) for c in "ab")
    different = compare.compare(old, new)
    assert different["same_question_set"] is False
    assert different["question_sets"] == ["aaaaaaaa", "bbbbbbbb"]


def variant(case, vid, kind, recall5, evidence, case_of=None):
    extra = {"case_of": case_of} if case_of else {}
    return dict(
        row(case, recall5 == 1.0, recall5, 1.0, 100),
        variant=vid,
        kind=kind,
        evidence=evidence,
        **extra,
    )


def test_variant_summary_measures_each_phrasing_against_its_base_and_each_case_pair():
    rows = [dict(row("q11", True, 1.0, 1.0, 100), evidence=["d/r1", "d/r2"])]
    variants = [
        variant("q11", "q11v1", "english_name", 1.0, ["d/r1", "d/r2"]),
        variant("q11", "q11v2", "case", 0.5, ["d/r1", "d/r3"], case_of="q11v1"),
        variant("q11", "q11v3", "full_name", 1.0, ["d/r2", "d/r1"]),
    ]
    summary = compare.summarize_variants(rows, variants)
    assert summary["kinds"]["english_name"]["same_evidence_as_base"] == 1
    assert summary["kinds"]["full_name"]["overlap_with_base"] == 1.0  # Order does not matter.
    assert summary["kinds"]["case"]["overlap_with_base"] == 1 / 3
    assert summary["kinds"]["case"]["evidence_complete"] == dict(passed=0, observed=1)
    assert summary["case_pairs"]["pairs"] == 1 and summary["case_pairs"]["same_evidence"] == 0
    assert summary["case_pairs"]["rows"][0]["pair"] == ["q11v1", "q11v2"]
    assert summary["case_pairs"]["rows"][0]["point_recall5"] == [1.0, 0.5]


def test_compare_pairs_variants_by_their_own_ids():
    base = [row("q11", True, 1.0, 1.0, 100)]
    before = dict(rows=base, variant_rows=[variant("q11", "q11v2", "case", 0.5, [], "q11v1")])
    after = dict(rows=base, variant_rows=[variant("q11", "q11v2", "case", 1.0, [], "q11v1")])
    result = compare.compare(before, after)
    assert result["variants"]["point_recall5"] == dict(better=["q11v2"], worse=[], p=1.0)
    assert "variants" not in compare.compare(dict(rows=base), dict(rows=base))


def test_variants_are_only_read_as_the_freeze_recorded_them(tmp_path):
    path = tmp_path / "variants.json"
    path.write_bytes(b'{"protocol": "public-variants-v1", "variants": []}')
    freeze = tmp_path / "freeze.json"
    freeze.write_text('{"variants": {"file_sha256": "' + "0" * 64 + '"}}', encoding="utf-8")
    options = type("Options", (), dict(variants=path, freeze=freeze))
    with pytest.raises(ValueError, match="INPUT_CHANGED"):
        compare.frozen_variants(options, {}, {})
    assert compare.frozen_variants(type("O", (), dict(variants=None)), {}, {}) == (None, None)
