"""Offline paired statistics and the evidence boundaries of the K8 gate."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_k8_paths as comparison


def example():
    question = "a" * 64
    plan = {
        "protocol": "knowtrace-k8-pairs-plan-v1",
        "source_category": "public",
        "aggregation_unit": "turn",
        "per_turn_weight": 1,
        "history": "within_case_in_order",
        "counts": {"cases": 2, "turns": 3},
        "cases": [
            {
                "case_id": "c1",
                "partition": "main_regression",
                "turns": [
                    {"turn_id": "t1", "question_sha256": question},
                    {"turn_id": "t2", "question_sha256": question},
                ],
            },
            {
                "case_id": "v1",
                "partition": "variants",
                "turns": [{"turn_id": "t1", "question_sha256": question}],
            },
        ],
    }
    plan_sha = hashlib.sha256(json.dumps(plan).encode()).hexdigest()

    def receipt(path, label):
        return {
            "schema": "knowtrace-k8-path-v1",
            "path": path,
            "plan_sha256": plan_sha,
            "engine_commit": "b" * 40,
            "engine_config_sha256": "c" * 64,
            "corpus_sha256": "e" * 64,
            "judge_model": "sample-judge",
            "judge_protocol_sha256": "f" * 64,
            "rows": [
                {
                    "case_id": case["case_id"],
                    "turn_id": turn["turn_id"],
                    "question_sha256": question,
                    "answer_elapsed_ns": 2**55 + 1,
                    "verifiable": True,
                    "request_id": f"{label}_{case['case_id']}_{turn['turn_id']}",
                    "working_question_sha256": question,
                    "assistant_text_sha256": "9" * 64,
                    "history_pair_utf8_bytes": 22,
                    "history": []
                    if turn["turn_id"] == "t1"
                    else [
                        {"role": "ROLE_USER", "content_sha256": question, "request_id": ""},
                        {
                            "role": "ROLE_ASSISTANT",
                            "content_sha256": "9" * 64,
                            "request_id": f"{label}_c1_t1",
                        },
                    ],
                    **{key: question for key in comparison.FINGERPRINTS},
                    **{key: question for key in comparison.WIRE_BINDINGS},
                }
                for case in plan["cases"]
                for turn in case["turns"]
            ],
        }

    return plan, plan_sha, receipt("direct", "d"), receipt("gateway", "g"), [receipt("direct", "r")]


def test_pairs_by_turn_preserves_submillisecond_negative_deltas_and_separates_variants():
    plan, sha, direct, gateway, repeats = example()
    gateway["rows"][0]["answer_elapsed_ns"] -= 13
    gateway["rows"][1]["answer_elapsed_ns"] += 7
    gateway["rows"].reverse()
    repeats[0]["rows"][1]["verifiable"] = False
    report = comparison.compare(plan, sha, direct, gateway, repeats)
    assert report["status"] == "passed"
    assert report["cohorts"]["main"]["gateway_minus_direct_ns"] == {"p50": -13, "p95": 7}
    assert report["cohorts"]["main"]["quality"]["direct_pass_count_range"] == [1, 2]
    assert report["cohorts"]["variants"]["turns"] == 1
    assert [p["gateway_request_id"] for p in report["pairs"]] == ["g_c1_t1", "g_c1_t2", "g_v1_t1"]


def test_pending_judges_and_missing_repeats_keep_valid_evidence_and_timings():
    plan, sha, direct, gateway, _ = example()
    for row in gateway["rows"]:
        row["verifiable"] = None
    gateway["judge_model"] = gateway["judge_protocol_sha256"] = None
    report = comparison.compare(plan, sha, direct, gateway, [])
    assert report["status"] == "pending"
    main = report["cohorts"]["main"]
    assert main["deterministic_match"] and main["quality"]["status"] == "pending"
    assert main["quality"]["gateway_judged"] == 0
    assert main["gateway_minus_direct_ns"] == {"p50": 0, "p95": 0}


def test_different_evidence_or_unstable_direct_repeats_fail_even_if_all_grades_match():
    plan, sha, direct, gateway, repeats = example()
    gateway["rows"][0]["catalog_sha256"] = "0" * 64
    repeats[0]["rows"][1]["candidates_sha256"] = "1" * 64
    report = comparison.compare(plan, sha, direct, gateway, repeats)
    assert report["status"] == "failed"
    assert report["pairs"][0]["different_fingerprints"] == ["catalog_sha256"]
    assert report["pairs"][1]["different_direct_repeats"] == [1]
    assert report["cohorts"]["main"]["quality"]["status"] == "passed"


def test_a_complete_engine_run_without_wire_binding_cannot_pass():
    plan, sha, direct, gateway, repeats = example()
    del gateway["rows"][0]["wire_result_sha256"]
    with pytest.raises(ValueError, match="wire result binding"):
        comparison.compare(plan, sha, direct, gateway, repeats)


def test_different_judge_protocol_and_quality_outside_the_band():
    plan, sha, direct, gateway, repeats = example()
    gateway["rows"][0]["verifiable"] = False
    assert comparison.compare(plan, sha, direct, gateway, repeats)["status"] == "failed"
    gateway["judge_protocol_sha256"] = "0" * 64
    report = comparison.compare(plan, sha, direct, gateway, repeats)
    assert report["status"] != "passed"
    assert report["cohorts"]["main"]["quality"]["status"] == "incomparable"


def test_history_binds_actual_questions_and_assistant_ids_to_their_own_arm_and_case():
    plan, sha, direct, gateway, repeats = example()
    assistant = gateway["rows"][1]["history"][1]
    for identifier in ("d_c1_t1", "g_v1_t1", "g_c1_t2"):
        assistant["request_id"] = identifier
        with pytest.raises(ValueError, match="History does not match"):
            comparison.compare(plan, sha, direct, gateway, repeats)
    assistant["request_id"] = "g_c1_t1"
    gateway["rows"][1]["history"][0]["content_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="History does not match"):
        comparison.compare(plan, sha, direct, gateway, repeats)


def test_history_truncation_obeys_the_go_byte_limit_and_requires_evidence():
    plan, sha, direct, gateway, repeats = example()
    for receipt in (direct, gateway, *repeats):
        receipt["rows"][1]["history"] = []
        receipt["rows"][0]["history_pair_utf8_bytes"] = 65537
    assert comparison.compare(plan, sha, direct, gateway, repeats)["status"] == "passed"
    direct["rows"][0]["history_pair_utf8_bytes"] = 65536
    with pytest.raises(ValueError, match="Unexpected history truncation"):
        comparison.compare(plan, sha, direct, gateway, repeats)
    del direct["rows"][0]["history_pair_utf8_bytes"]
    report = comparison.compare(plan, sha, direct, gateway, repeats)
    assert report["status"] == "pending"
    assert report["cohorts"]["main"]["effective_inputs"] == "pending"


def test_quality_gate_requires_evidence_of_the_same_effective_question():
    plan, sha, direct, gateway, repeats = example()
    gateway["rows"][1]["working_question_sha256"] = "0" * 64
    report = comparison.compare(plan, sha, direct, gateway, repeats)
    assert report["status"] == "failed"
    assert report["cohorts"]["main"]["quality"]["status"] == "incomparable"
    del gateway["rows"][1]["working_question_sha256"]
    assert comparison.compare(plan, sha, direct, gateway, repeats)["status"] == "pending"


def test_go_history_preserves_a_contiguous_suffix_of_at_most_ten_whole_pairs():
    rows = {}
    for n in range(12):
        previous = list(rows.values())[-10:]
        history = []
        for prev in previous:
            history.extend(
                [
                    {
                        "role": "ROLE_USER",
                        "request_id": "",
                        "content_sha256": prev["question_sha256"],
                    },
                    {
                        "role": "ROLE_ASSISTANT",
                        "request_id": prev["request_id"],
                        "content_sha256": prev["assistant_text_sha256"],
                    },
                ]
            )
        key = ("one-case", f"turn-{n}")
        rows[key] = dict(
            turn_id=key[1],
            request_id=f"r-{n}",
            question_sha256=f"{n:064x}",
            working_question_sha256=f"{n:064x}",
            assistant_text_sha256=f"{n + 1:064x}",
            history=history,
            history_pair_utf8_bytes=12,
        )
    signatures = comparison.history_signatures(rows, rows)
    assert signatures[key][1] == tuple(f"turn-{n}" for n in range(1, 11))
    rows[key]["history"][0]["content_sha256"] = rows[("one-case", "turn-0")]["question_sha256"]
    with pytest.raises(ValueError, match="History does not match"):
        comparison.history_signatures(rows, rows)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda r: r["rows"].pop(),
        lambda r: r["rows"].append(dict(r["rows"][0])),
        lambda r: r["rows"][0].update(request_id="d_c1_t1"),
        lambda r: r["rows"][0].update(answer_elapsed_ns=1.5),
        lambda r: r["rows"][0].update(verifiable=1),
        lambda r: r["rows"][0].update(question_sha256="0" * 64),
        lambda r: r["rows"][0].update(selected_sha256=None),
        lambda r: r.update(engine_config_sha256="0" * 64),
        lambda r: r.update(plan_sha256="0" * 64),
    ],
)
def test_refuses_incomplete_or_unbound_comparisons(corrupt):
    plan, sha, direct, gateway, repeats = example()
    corrupt(gateway)
    with pytest.raises(ValueError):
        comparison.compare(plan, sha, direct, gateway, repeats)


def test_cli_binds_raw_input_files(tmp_path):
    plan, _, direct, gateway, repeats = example()
    args = []
    for name, data in zip(
        ("plan", "direct", "gateway", "direct-repeat"),
        (plan, direct, gateway, *repeats),
        strict=True,
    ):
        path = tmp_path / f"{name}.json"
        path.write_bytes(json.dumps(data).encode())
        args.extend(("--" + name, str(path)))
    output = tmp_path / "result.json"
    assert comparison.main([*args, "--output", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert (
        result["input_sha256"]["direct"]
        == hashlib.sha256((tmp_path / "direct.json").read_bytes()).hexdigest()
    )
    assert comparison.main([*args, "--output", str(output)]) != 0
