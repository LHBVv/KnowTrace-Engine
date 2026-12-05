"""Compare complete K8 direct and gateway path receipts offline, with one vote per turn.

--plan is the JSON from prepare_k8_pairs.py. --direct, --gateway and each --direct-repeat
take one complete JSON envelope containing schema="knowtrace-k8-path-v1", path ("direct"
or "gateway"), plan_sha256 (exact plan file bytes), engine_commit (full SHA),
engine_config_sha256, corpus_sha256, judge_model, judge_protocol_sha256, and rows.
The config digest covers the actual fixed strategy, models, generation, retrieval and
history settings. The judge digest pins the rubric, prompt, scoring code and settings.

Each row contains case_id, turn_id, question_sha256, request_id (unique wire Answer ID),
candidates_sha256, selected_sha256 (ordered actual Answer observer lists), catalog_sha256
(pre-fit retrieval catalog), sent_evidence_sha256 (all captured calls), answer_elapsed_ns
(monotonic request dispatch through successful EOF, excluding setup and retrospective
reads), and verifiable (boolean from the bound judge result, or null while pending).
For formal comparison each row must also provide the actual working_question_sha256 and
captured history. assistant_text_sha256 and history_pair_utf8_bytes bind that row as a
previous turn under Go's ten-pair and 64-KiB history selection.
If no turn has been judged, judge_model and judge_protocol_sha256 may both be null.
Only successful, validated transport receipts qualify. Missing turns invalidate the cohort.

One gateway run pairs with the designated direct run. Independent direct repeats establish
the observed quality range and must reproduce the deterministic evidence. Main and variant
cohorts have separate denominators. Status pending leaves quality open; failed signals an
observed mismatch. No model, index, service or sealed question set is accessed.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from eval_tradeoff_report import percentile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.evaluation.common import read_json  # noqa: E402

HASH = re.compile(r"[a-f0-9]{64}")
ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
FINGERPRINTS = ("candidates_sha256", "selected_sha256", "catalog_sha256", "sent_evidence_sha256")
WIRE_BINDINGS = ("wire_result_sha256", "wire_model_usage_sha256", "wire_receipt_sha256")
VERSIONS = ("engine_commit", "engine_config_sha256", "corpus_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def plan_turns(plan):
    require(
        isinstance(plan, dict)
        and plan.get("protocol") == "knowtrace-k8-pairs-plan-v1"
        and plan.get("aggregation_unit") == "turn"
        and plan.get("per_turn_weight") == 1
        and plan.get("history") == "within_case_in_order"
        and plan.get("source_category") == "public",
        "Invalid plan schema",
    )
    slots = {}
    case_ids = set()
    for case in plan["cases"]:
        case_id = case["case_id"]
        require(
            matches(ID, case_id) and case_id not in case_ids and case["turns"],
            "Invalid or duplicate plan case",
        )
        case_ids.add(case_id)
        partition = case["partition"]
        require(partition in ("main_regression", "holdout", "variants"), "Unknown plan partition")
        for turn in case["turns"]:
            key = (case_id, turn["turn_id"])
            require(
                matches(ID, key[1]) and key not in slots and matches(HASH, turn["question_sha256"]),
                "Invalid or duplicate plan turn",
            )
            slots[key] = (partition, turn["question_sha256"])
    require(
        slots
        and len(slots) == plan["counts"]["turns"]
        and len(case_ids) == plan["counts"]["cases"],
        "Plan count mismatch",
    )
    return slots


def validated_rows(receipt, path, plan_sha, slots, seen_ids):
    require(
        isinstance(receipt, dict)
        and receipt.get("schema") == "knowtrace-k8-path-v1"
        and receipt.get("path") == path,
        "Invalid receipt schema or path",
    )
    require(receipt.get("plan_sha256") == plan_sha, "Receipt belongs to another plan")
    require(
        matches(re.compile(r"[a-f0-9]{40}"), receipt["engine_commit"])
        and all(matches(HASH, receipt[field]) for field in VERSIONS[1:]),
        "Invalid engine or corpus version",
    )
    judge = receipt["judge_model"], receipt["judge_protocol_sha256"]
    require(
        judge == (None, None)
        or (isinstance(judge[0], str) and judge[0].strip() and matches(HASH, judge[1])),
        "Invalid judge identity",
    )
    by_key = {}
    for row in receipt["rows"]:
        key = row["case_id"], row["turn_id"]
        require(
            key in slots and key not in by_key and slots[key][1] == row["question_sha256"],
            "Unexpected, duplicate or mismatched turn",
        )
        request_id = row["request_id"]
        require(
            matches(ID, request_id) and request_id not in seen_ids,
            "Invalid or reused Answer request ID",
        )
        seen_ids.add(request_id)
        # Natural model outputs may differ between arms. Each must independently
        # match the corresponding result delivered over the wire.
        require(
            all(matches(HASH, row.get(name)) for name in WIRE_BINDINGS),
            "Missing or invalid wire result binding",
        )
        require(
            all(matches(HASH, row[name]) for name in FINGERPRINTS),
            "Missing or invalid evidence fingerprint",
        )
        require(
            type(row["answer_elapsed_ns"]) is int and row["answer_elapsed_ns"] > 0,
            "Invalid Answer elapsed nanoseconds",
        )
        require(
            row["verifiable"] is None or (type(row["verifiable"]) is bool and judge[0] is not None),
            "Invalid or unbound judge result",
        )
        by_key[key] = row
    require(by_key.keys() == slots.keys(), "Incomplete cohort")
    return by_key


def history_signatures(slots, rows):
    """Check each path against its own preceding answers, ignoring path-specific IDs across arms."""
    previous = {}
    signatures = {}
    for key in slots:
        row = rows[key]
        case_rows = previous.setdefault(key[0], [])
        recent = case_rows[-10:]
        case_rows.append(row)
        signatures[key] = None
        working = row.get("working_question_sha256")
        if working is not None:
            require(matches(HASH, working), "Invalid effective question digest")
        if "history_pair_utf8_bytes" in row:
            size = row["history_pair_utf8_bytes"]
            require(type(size) is int and size > 0, "Invalid history byte count")
        if "assistant_text_sha256" in row:
            require(matches(HASH, row["assistant_text_sha256"]), "Invalid assistant text digest")
        history = row.get("history")
        if history is None:
            continue
        require(type(history) is list and len(history) % 2 == 0, "Invalid path history")
        count = len(history) // 2
        require(count <= len(recent), "Unexpected history in this case")
        selected = recent[len(recent) - count :]
        for i, predecessor in enumerate(selected):
            user, assistant = history[2 * i : 2 * i + 2]
            require(
                user["role"] == "ROLE_USER"
                and user["request_id"] == ""
                and user["content_sha256"] == predecessor["question_sha256"]
                and assistant["role"] == "ROLE_ASSISTANT"
                and assistant["request_id"] == predecessor["request_id"]
                and matches(HASH, assistant["content_sha256"]),
                "History does not match preceding turns of this path and case",
            )
            if "assistant_text_sha256" in predecessor:
                require(
                    assistant["content_sha256"] == predecessor["assistant_text_sha256"],
                    "History assistant content mismatch",
                )
        expected = total_bytes = 0
        rule_verified = True
        for earlier in reversed(recent):
            size = earlier.get("history_pair_utf8_bytes")
            if size is None:
                require(count >= expected, "History dropped a known admissible pair")
                # Older captures can verify a full suffix directly, but cannot justify a trim.
                rule_verified = count == len(recent)
                break
            total_bytes += size
            if total_bytes > 65536:
                break
            expected += 1
        else:
            require(expected == count, "Unexpected history truncation")
        if total_bytes > 65536:
            require(expected == count, "History does not follow the Go byte limit")
        if working and rule_verified:
            signatures[key] = (working, tuple(p["turn_id"] for p in selected))
    return signatures


def quality(rows, keys, judges):
    # Each count uses the same predeclared denominator. Never round rates for the gate.
    passes = [sum(r[k]["verifiable"] is True for k in keys) for r in rows]
    judged = [sum(r[k]["verifiable"] is not None for k in keys) for r in rows]
    report = {
        "turns": len(keys),
        "direct_judged": judged[0],
        "gateway_judged": judged[1],
        "repeat_judged": judged[2:],
        "direct_passed": passes[0],
        "gateway_passed": passes[1],
        "repeat_passed": passes[2:],
    }
    if len({j for j in judges if j != (None, None)}) > 1:
        return dict(report, status="incomparable", reason="different_judges")
    if len(rows) < 3 or min(judged) < len(keys):
        return dict(report, status="pending", reason="direct_repeat_or_judgments_missing")
    low, high = min(passes[0], *passes[2:]), max(passes[0], *passes[2:])
    return dict(
        report,
        direct_pass_count_range=[low, high],
        status="passed" if low <= passes[1] <= high else "failed",
    )


def compare(plan, plan_sha, direct, gateway, repeats):
    slots = plan_turns(plan)
    receipts = [direct, gateway, *repeats]
    seen_ids = set()
    rows = [
        validated_rows(receipt, "gateway" if i == 1 else "direct", plan_sha, slots, seen_ids)
        for i, receipt in enumerate(receipts)
    ]
    require(
        all(all(r[k] == direct[k] for k in VERSIONS) for r in receipts),
        "Different engine, configuration or corpus versions",
    )
    judges = [(r["judge_model"], r["judge_protocol_sha256"]) for r in receipts]
    histories = [history_signatures(slots, arm) for arm in rows]
    cohorts = {}
    pairs = []
    for key, (partition, _) in slots.items():
        first, second = rows[0][key], rows[1][key]
        differences = [field for field in FINGERPRINTS if first[field] != second[field]]
        unstable = [
            i
            for i, repeat in enumerate(rows[2:], 1)
            if any(first[field] != repeat[key][field] for field in FINGERPRINTS)
        ]
        pair = {
            "case_id": key[0],
            "turn_id": key[1],
            "partition": partition,
            "direct_request_id": first["request_id"],
            "gateway_request_id": second["request_id"],
            "direct_verifiable": first["verifiable"],
            "gateway_verifiable": second["verifiable"],
            "direct_answer_elapsed_ns": first["answer_elapsed_ns"],
            "gateway_answer_elapsed_ns": second["answer_elapsed_ns"],
            "different_fingerprints": differences,
            "different_direct_repeats": unstable,
            "effective_input": (
                "different"
                if len({h[key] for h in histories if h[key] is not None}) > 1
                else "pending"
                if any(h[key] is None for h in histories)
                else "matched"
            ),
            "gateway_minus_direct_ns": second["answer_elapsed_ns"] - first["answer_elapsed_ns"],
        }
        pairs.append(pair)
        cohort = "variants" if partition == "variants" else "main"
        cohorts.setdefault(cohort, []).append((key, pair))
    summaries = {}
    for cohort, members in cohorts.items():
        keys, details = zip(*members, strict=True)
        deltas = [p["gateway_minus_direct_ns"] for p in details]
        deterministic = all(
            not p["different_fingerprints"] and not p["different_direct_repeats"] for p in details
        )
        judged = quality(rows, keys, judges)
        input_states = {p["effective_input"] for p in details}
        if "different" in input_states:
            judged.update(status="incomparable", reason="different_effective_question_or_history")
        elif "pending" in input_states:
            judged.update(status="pending", reason="effective_inputs_unverified")
        summaries[cohort] = dict(
            turns=len(keys),
            deterministic_match=deterministic,
            effective_inputs=(
                "different"
                if "different" in input_states
                else "pending"
                if "pending" in input_states
                else "matched"
            ),
            quality=judged,
            gateway_minus_direct_ns={
                "p50": percentile(deltas, 0.50),
                "p95": percentile(deltas, 0.95),
            },
        )
    levels = {s["quality"]["status"] for s in summaries.values()}
    if (
        any(
            not s["deterministic_match"] or s["effective_inputs"] == "different"
            for s in summaries.values()
        )
        or "failed" in levels
    ):
        status = "failed"
    elif levels == {"passed"}:
        status = "passed"
    else:
        status = "pending"
    return {
        "schema": "knowtrace-k8-comparison-v1",
        "status": status,
        "plan_sha256": plan_sha,
        "versions": {k: direct[k] for k in VERSIONS},
        "judges": [
            {
                "path": r["path"],
                "model": r["judge_model"],
                "protocol_sha256": r["judge_protocol_sha256"],
            }
            for r in receipts
        ],
        "cohorts": summaries,
        "pairs": pairs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("plan", "direct", "gateway"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--direct-repeat", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, help="save to a new file")
    args = parser.parse_args(argv)
    try:
        plan, plan_sha = read_json(args.plan, None, maximum_bytes=16 * 1024 * 1024)
        inputs = [
            read_json(p, None, maximum_bytes=16 * 1024 * 1024)
            for p in (args.direct, args.gateway, *args.direct_repeat)
        ]
        report = compare(plan, plan_sha, inputs[0][0], inputs[1][0], [r for r, _ in inputs[2:]])
        report["input_sha256"] = {
            "direct": inputs[0][1],
            "gateway": inputs[1][1],
            "direct_repeats": [h for _, h in inputs[2:]],
        }
        output = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as dest:
                dest.write(output + "\n")
        else:
            print(output)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        print(f"Cannot compare K8 receipts: {exc}", file=sys.stderr)
        return 2
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
