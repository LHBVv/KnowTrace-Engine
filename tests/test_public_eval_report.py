"""Report card failure classes and noise band: synthetic rows, numbers and ids only (#53)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "public_eval_report", ROOT / "scripts/public_eval_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

FAILED = dict(verifiable=False, uncertain=False)
SET = "c" * 64  # The SHA-256 of the question set a synthetic run used.


def metric(case, **changes):
    row = dict(
        key=f"{case}:fixed",
        case_id=case,
        strategy="fixed",
        completed=True,
        structure_valid=True,
        evidence_complete=True,
    )
    return {**row, **changes}


def run(split, head, passed, p50=1000, recall5=None, citation=None):
    rows = [metric(f"q{number}") for number in (1, 2, 3)]
    reviews = [dict(row, verifiable=i < passed, uncertain=False) for i, row in enumerate(rows)]
    summary = dict(fixed=dict(efficiency=dict(latency_ms=dict(p50=p50))))
    if recall5 is not None:
        # Point-level recall arrived with business-metrics-v2; older runs have no such key.
        summary["fixed"]["effectiveness"] = dict(
            point_recall5=dict(value=recall5, observed=2, expected=3)
        )
    if citation is not None:
        summary["fixed"].setdefault("effectiveness", {})["citation_valid"] = dict(
            value=citation[0], observed=citation[1], expected=3
        )
    return dict(
        split=split,
        identity=dict(git_head=head),
        metrics=dict(rows=rows, summary=summary),
        review=dict(verifiable=dict(rows=reviews)),
    )


def test_each_question_that_did_not_pass_gets_one_class_in_order():
    assert report.failure_class(metric("q1"), dict(verifiable=True)) is None
    assert report.failure_class(metric("q2", completed=False), None) == "协议违规"
    assert report.failure_class(metric("q3", structure_valid=False), FAILED) == "协议违规"
    assert report.failure_class(metric("q4"), None) == "评委未知"
    unknown = dict(verifiable=None, uncertain=True)
    assert report.failure_class(metric("q5", evidence_complete=False), unknown) == "评委未知"
    assert report.failure_class(metric("q6", evidence_complete=False), FAILED) == "检索漏取"
    # Insufficient-information questions register no evidence to miss.
    assert report.failure_class(metric("q7", evidence_complete=None), FAILED) == "生成误用"
    assert report.failure_class(metric("q8"), FAILED) == "生成误用"


def test_noise_band_groups_repetitions_of_one_code_split_and_strategy():
    head = "a" * 40
    runs = [
        run("regression", head, 3, recall5=0.5),
        run("regression", head, 1, p50=3000),
        run("holdout", head, 2),  # another split: a group of one, not shown
        run("regression", "b" * 40, 2),  # other code: not a repetition
    ]
    groups = report.noise_groups(runs)
    assert list(groups) == [("fixed", "regression", "a" * 8)]
    rows = groups["fixed", "regression", "a" * 8]
    assert [(row["passed"], row["生成误用"], row["n"]) for row in rows] == [(3, 0, 3), (1, 2, 3)]
    assert report.band([row["passed"] for row in rows]) == "2（1–3）"
    assert report.band([row["p50"] for row in rows], 1) == "2.0（1.0–3.0）"
    assert report.band([None]) == "—"
    assert [row["recall5"] for row in rows] == [50.0, None]
    assert [row["recall_n"] for row in rows] == [2, None]
    assert report.band([row["recall5"] for row in rows], 1) == "50.0（50.0–50.0）"
    assert report.ratio(dict(value=0.76)) == "0.760" and report.ratio(None) == "—"


def test_pooled_merges_runs_by_observed_questions_and_skips_missing_keys():
    head = "a" * 40
    runs = [
        run("regression", head, 3, recall5=0.5, citation=(1.0, 2)),
        run("regression", head, 2, citation=(0.5, 1)),  # no recall key: older metrics file
        run("holdout", head, 1),  # nothing to pool but still counted as a run
    ]
    merged = report.pooled(runs)
    regression = merged["fixed", "regression"]
    # (1.0*2 + 0.5*1) / 3 question-runs with references; expected adds every run's turns.
    assert regression["runs"] == 2
    assert regression["citation_valid"] == dict(value=2.5 / 3, observed=3, expected=6)
    assert regression["point_recall5"] == dict(value=0.5, observed=2, expected=3)
    assert regression["evidence_complete"] == dict(value=None, observed=0, expected=0)
    assert merged["fixed", "holdout"]["runs"] == 1
    assert report.fraction_text(regression["citation_valid"]) == "83.3% (n=3/6)"


def cases_run(split, results, head="c" * 40):
    """One fixed run over the given questions; ``results`` maps question id to passed."""
    rows = [metric(case) for case in results]
    reviews = [dict(row, verifiable=results[row["case_id"]], uncertain=False) for row in rows]
    summary = dict(fixed=dict(efficiency=dict(latency_ms=dict(p50=1000, p95=1500))))
    return dict(
        split=split,
        identity=dict(git_head=head),
        inputs=dict(candidates_file_sha256=SET),
        metrics=dict(rows=rows, summary=summary),
        review=dict(verifiable=dict(rows=reviews)),
    )


def test_sign_test_is_exact_and_two_sided():
    assert report.sign_test(4, 0) == 0.125  # The K2 example in #71.
    assert report.sign_test(6, 0) == 0.03125
    assert report.sign_test(0, 4) == 0.125
    assert report.sign_test(3, 1) == 0.625
    assert report.sign_test(0, 0) == 1.0


def test_bootstrap_interval_is_reproducible_and_bounded():
    differences = [1.0, 0.0, 0.0, -1 / 3, 2 / 3]
    first = report.bootstrap_interval(differences, rounds=2000)
    assert first == report.bootstrap_interval(differences, rounds=2000)
    assert -1 / 3 <= first[0] <= first[1] <= 1.0
    assert report.bootstrap_interval([0.0, 0.0]) == (0.0, 0.0)
    assert report.bootstrap_interval([]) is None


def test_paired_comparison_matches_questions_across_splits_and_applies_the_wording_rule():
    before = [cases_run("regression", dict(q1=False, q2=True, q3=True), "a" * 40)] * 3
    # The later arm splits the same questions into regression and holdout runs.
    after = [cases_run("regression", dict(q1=True, q2=True), "b" * 40)] * 3 + [
        cases_run("holdout", dict(q3=passed), "b" * 40) for passed in (True, True, False)
    ]
    runs = before + after
    (item,) = report.paired(runs, ["before"] * 3 + ["after"] * 6)
    assert (item["before"], item["after"], item["strategy"]) == ("before", "after", "fixed")
    assert item["cases"] == ["q1", "q2", "q3"]
    assert item["better"] == ["q1"] and item["worse"] == ["q3"]
    assert item["counts"]["q1"] == ([0, 3], [3, 3]) and item["counts"]["q3"] == ([3, 3], [2, 3])
    assert item["totals"] == ([2, 2, 2], [3, 3, 2])
    assert item["p"] == 1.0 and item["verdict"] == "在噪声带内，不算结论"
    # By majority vote q3 still passes after (2/3), so only q1 changed.
    assert item["majority"] == dict(better=["q1"], worse=[], p=1.0)
    assert abs(item["difference"] - (1 - 1 / 3) / 3) < 1e-12
    assert report.verdict([33, 32, 33], [37, 36, 37], 0.125) == "有提升，样本还不足以确认"
    assert report.verdict([33, 32, 33], [37, 36, 37], 0.03) == "显著提升"
    assert report.verdict([33, 32, 33], [30, 31, 30], 0.2) == "有下降，样本还不足以确认"
    assert report.verdict([33], [37], 0.01) == "重复不足，只报数字"


def test_report_renders_the_paired_section_only_with_arms():
    runs = [cases_run("regression", dict(q1=False, q2=True))] * 2 + [
        cases_run("regression", dict(q1=True, q2=True), "d" * 40)
    ] * 2
    for run in runs:
        run.update(label="r", turns=2, execution=None, usage=report.usage_of([]))
        run["review_usage"] = report.usage_of([])
        run["metrics"]["summary"]["fixed"].update(
            status=dict(overall=None), effectiveness={}, by_type={}
        )
        run["metrics"]["summary"]["fixed"]["effectiveness"] = dict(
            evidence_complete=None, citation_valid=None, completed=None
        )
    text = report.render(runs, report.DEFAULT_PRICES, ["before", "before", "after", "after"])
    assert "## 配对比较（逐题，#71）" in text
    assert (
        "变好 q1（0/2→2/2）；变坏 无。多数票口径（过半次数通过算通过）：变好 1、变坏 0，p=1.000。"
        in text
    )
    assert "## 配对比较" not in report.render(runs, report.DEFAULT_PRICES)


def judged(case, *units, strategy="fixed"):
    """Review judgments of one question: (kind, verdict) pairs."""
    return [
        dict(key=f"{case}/t1/{strategy}", id=f"{kind}:{i}", kind=kind, verdict=verdict)
        for i, (kind, verdict) in enumerate(units)
    ]


def claims_run(split, judgments, cases=("q1", "q2", "q3")):
    run = cases_run(split, {case: True for case in cases})
    run["review"]["judgments"] = judgments
    return run


REGISTERED = {SET: {"q1/t1": 2, "q2/t1": 1, "q3/t1": 1}}


def test_claim_rates_count_unjudged_questions_and_keep_unknowns_out():
    judgments = judged(
        "q1",
        ("point", "supported"),
        ("point", "missing"),
        ("assertion", "supported"),
        ("assertion", "unsupported"),
        ("safety", "supported"),
    ) + judged("q2", ("point", "supported"), ("assertion", "uncertain"), ("safety", "unsupported"))
    # q3 was never judged (a protocol-rejected answer): its point still counts as registered.
    rates = report.claim_rates(
        report.claim_counts(claims_run("regression", judgments), REGISTERED)["fixed"]
    )
    assert rates["coverage"] == (2, 4)
    assert rates["unsupported"] == (1, 2) and rates["assertion_unknown"] == 1
    assert rates["violations"] == (1, 2) and rates["safety_unknown"] == 0
    assert report.pair_text((1, 2)) == "1/2（50.0%）" and report.pair_text((0, 0)) == "—"


def test_claim_repetitions_merge_the_splits_of_each_repetition():
    regression = [
        claims_run("regression", judged("q1", ("point", "supported"), ("point", verdict)), ("q1",))
        for verdict in ("supported", "missing", "supported")
    ]
    holdout = [
        claims_run("holdout", judged("q3", ("point", verdict)), ("q3",))
        for verdict in ("supported", "supported", "missing")
    ]
    runs = regression + holdout
    reps = report.claim_repetitions(runs, ["after"] * 6, "after", "fixed", REGISTERED)
    assert [r["coverage"] for r in reps] == [(3, 3), (2, 3), (2, 3)]
    assert report.spread([report.share(r["coverage"]) for r in reps]) == "66.7%（66.7–100.0%）"
    assert report.spread([None]) == "—"


def test_report_renders_the_claim_section_only_with_registered_points():
    runs = [claims_run("regression", judged("q1", ("point", "supported"), ("point", "missing")))]
    for run in runs:
        run.update(label="r", turns=3, execution=None, usage=report.usage_of([]))
        run["review_usage"] = report.usage_of([])
        run["metrics"]["summary"]["fixed"].update(status=dict(overall=None), by_type={})
        run["metrics"]["summary"]["fixed"]["effectiveness"] = dict(
            evidence_complete=None, citation_valid=None, completed=None
        )
    text = report.render(runs, report.DEFAULT_PRICES, registered=REGISTERED)
    assert "## 断言级指标（#70）" in text and "| r | fixed | 1/4（25.0%） | — | 0 | — | 0 |" in text
    assert "## 断言级指标" not in report.render(runs, report.DEFAULT_PRICES)


def headline_run(split, results, *, wall=1000, head="e" * 40, candidates="c" * 64):
    """A fixed run for the headline table: ``results`` maps question id to (passed, evidence)."""
    rows = [
        metric(
            case,
            evidence_complete=evidence,
            point_recall5=1.0 if evidence else 0.5,
            citation_valid=True,
            wall_ms=wall,
        )
        for case, (_, evidence) in results.items()
    ]
    reviews = [dict(row, verifiable=results[row["case_id"]][0], uncertain=False) for row in rows]
    return dict(
        split=split,
        directory=f"E:/x/baseline-20261031-0000{len(results)}-{split}",
        identity=dict(git_head=head, model_alias="m"),
        inputs=dict(candidates_file_sha256=candidates, snapshot_sha256="s" * 64),
        metrics=dict(protocol="business-metrics-v2", rows=rows, summary=dict(fixed={})),
        review=dict(
            protocol="public-cloud-review-v1",
            rubric="r" * 64,
            verifiable=dict(rows=reviews),
            judgments=[],
        ),
        usage=dict(input_tokens=1_000_000, output_tokens=0),
    )


def test_headline_recomputes_each_repetition_over_its_splits_and_names_the_source():
    before = [headline_run("regression", dict(q1=(False, False), q2=(True, True)))] * 2
    after = [
        headline_run("regression", dict(q1=(True, True)), wall=2000, candidates="f" * 64),
        headline_run("holdout", dict(q2=(True, True)), wall=4000, candidates="f" * 64),
    ] * 2
    registered = {digest: {"q1/t1": 1, "q2/t1": 1} for digest in ("c" * 64, "f" * 64)}
    freeze = dict(candidates_file_sha256="f" * 64, frozen_on="2026-10-31")
    text = report.headline(
        before + after,
        ["before"] * 2 + ["after"] * 4,
        registered,
        dict(input=1.0, output=2.0),
        freeze,
    )
    # Each repetition merges the regression and holdout run, so evidence is 2/2 after.
    assert "| 依据齐全率 | fixed | 50.0% | 100.0% |" in text
    # Faithfulness is 1 − the unsupported rate; precision needs business-metrics-v3 rows.
    assert "| 忠实度 | fixed |" in text and "| 上下文精确率 | fixed | — | — |" in text
    assert (
        "| 严格可核对通过率 | fixed | 50.0%（2 次） | 100.0%（2 次） | 1 升 0 降，p=1.000" in text
    )
    # The p50 of the merged walls (2 s and 4 s) is 2 s; a cost needs single-strategy runs.
    assert "| 每题耗时 p50 | fixed | 1.0 秒 | 2.0 秒 |" in text
    assert "| 每题生成费用 | fixed | 0.5000 | 1.0000 |" in text  # 1M tokens over 1 question
    assert "当前冻结版（冻结于 2026-10-31）" in text and "非当前冻结版" in text


def test_a_later_turn_of_a_case_keeps_its_own_outcome():
    run = cases_run("regression", {"q1": True})
    later = metric("q1", key="q1/t2:fixed", turn_id="t2")
    run["metrics"]["rows"].append(later)
    run["review"]["verifiable"]["rows"].append(dict(later, verifiable=False, uncertain=False))
    # First turns keep the bare case ID that reports and pairs already print.
    assert report.outcomes(run)["fixed"] == {"q1": None, "q1/t2": "生成误用"}


def test_each_run_takes_the_registered_points_of_its_own_question_set(tmp_path):
    path = tmp_path / "candidates.json"
    path.write_bytes(
        json.dumps(
            dict(cases=[dict(id="q1", turns=[dict(id="t1", required_points=[1, 2])])])
        ).encode()
    )
    old = hashlib.sha256(path.read_bytes()).hexdigest()
    registered = report.registered_points([path]) | {"b" * 64: {"q1/t1": 1}}
    assert registered[old] == {"q1/t1": 2}
    runs = []
    for digest in (old, "b" * 64):
        run = claims_run("regression", judged("q1", ("point", "supported")), ("q1",))
        run["inputs"] = dict(candidates_file_sha256=digest)
        runs.append(run)
    coverage = [
        report.claim_rates(report.claim_counts(r, registered)["fixed"])["coverage"] for r in runs
    ]
    assert coverage == [(1, 2), (1, 1)]
    with pytest.raises(SystemExit, match="CANDIDATES_MISSING"):
        report.claim_counts(runs[0], {"b" * 64: {"q1/t1": 1}})


def test_a_run_whose_review_judged_no_points_has_no_coverage_rather_than_zero():
    without_points = claims_run("regression", judged("q1", ("assertion", "supported")), ("q1",))
    without_points["review"]["kinds"] = ["assertion", "safety"]
    unreviewed = claims_run("regression", [], ("q1",))
    unreviewed["review"] = None
    for run in (without_points, unreviewed):
        rates = report.claim_rates(report.claim_counts(run, REGISTERED)["fixed"])
        assert report.pair_text(rates["coverage"]) == "—"
    # A repetition merging a judged and an unjudged split has no coverage either.
    judged_run = claims_run("holdout", judged("q1", ("point", "supported")), ("q1",))
    entries = [report.claim_counts(r, REGISTERED)["fixed"] for r in (judged_run, without_points)]
    assert report.share(report.claim_rates(report.merge_claims(entries))["coverage"]) is None
    assert report.claim_rates(entries[0])["coverage"] == (1, 2)


def test_the_gate_fails_a_decline_beyond_the_noise_band_and_cannot_pass_one_repetition():
    before = [cases_run("regression", dict(q1=True, q2=True, q3=True), "a" * 40)] * 3
    worse = [cases_run("regression", dict(q1=True, q2=False, q3=False), "b" * 40)] * 3
    # Two questions got worse: not significant (p=0.5), but below the noise band, so it fails.
    status, lines = report.gate(before + worse, ["before"] * 3 + ["after"] * 3)
    assert status == 1
    assert (
        "| before→after | fixed | 3、3、3 → 1、1、1 | 有下降，样本还不足以确认 | 不通过 |" in lines
    )
    assert report.gate(before + before, ["before"] * 3 + ["again"] * 3)[0] == 0
    status, lines = report.gate(before[:1] + worse[:1], ["before", "after"])
    assert status == 2 and any(line.endswith("| 无法判定 |") for line in lines)


def test_unjudged_runs_report_strict_passes_as_unknown_and_the_gate_cannot_tell():
    # #74: runs measured for speed only have no judge; their strict pass is unknown, not 0%.
    judged = [headline_run("regression", dict(q1=(True, True), q2=(False, True)))] * 2
    timed = dict(headline_run("regression", dict(q1=(True, True), q2=(True, True))), review=None)
    registered, prices = {"c" * 64: {"q1/t1": 1, "q2/t1": 1}}, dict(input=1.0, output=2.0)
    text = report.headline([timed, timed], ["cpu", "gpu"], registered, prices)
    assert "| 严格可核对通过率 | fixed | 未评审 | 未评审 |  |" in text
    assert "| 每题耗时 p50 | fixed | 1.0 秒 | 1.0 秒 |" in text
    assert report.paired([timed, timed], ["cpu", "gpu"]) == []
    status, lines = report.gate(judged + [timed] * 2, ["before"] * 2 + ["after"] * 2)
    assert status == 2 and "| before→after | 全部 | — | 有运行未评审 | 无法判定 |" in lines
    mixed = report.headline(
        judged + [timed] * 2, ["before"] * 2 + ["after"] * 2, registered, prices
    )
    assert "| 严格可核对通过率 | fixed | 50.0%（2 次） | 未评审 |  |" in mixed


GOLDEN = Path(__file__).resolve().parent / "golden" / "public-headline.md"


def golden_runs():
    """Two arms of three repetitions with every headline figure filled in."""
    runs = []
    for arm, outcome, precision, verdict in (
        ("before", dict(q1=(False, False), q2=(True, True)), 0.4, "unsupported"),
        ("after", dict(q1=(True, True), q2=(True, True)), 0.6, "supported"),
    ):
        for repetition in range(3):
            item = headline_run("regression", outcome, wall=1000 + 500 * repetition)
            for row in item["metrics"]["rows"]:
                row["context_precision"] = precision
            item["review"]["judgments"] = judged(
                "q1", ("point", "supported"), ("assertion", verdict)
            ) + judged("q2", ("point", "supported"), ("assertion", "supported"))
            item["label"] = f"{arm}-{repetition + 1}"
            runs.append(item)
    return runs, ["before"] * 3 + ["after"] * 3


def test_the_headline_and_gate_match_their_golden_copy():
    """#12: a change to how a figure is computed must show up as a reviewed golden diff.

    Regenerate with KNOWTRACE_UPDATE_GOLDEN=1 only when the change is intended.
    """
    import os

    runs, arms = golden_runs()
    registered = {"c" * 64: {"q1/t1": 1, "q2/t1": 1}}
    text = report.headline(runs, arms, registered, dict(input=1.0, output=2.0))
    status, lines = report.gate(runs, arms)
    text += "\n" + "\n".join(lines) + f"\n\n退出码 {status}\n"
    if os.environ.get("KNOWTRACE_UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_bytes(text.encode("utf-8"))
    assert text == GOLDEN.read_bytes().decode("utf-8")
