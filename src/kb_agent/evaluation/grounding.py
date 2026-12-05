"""Replay frozen local responses without calling a model or rejudging semantics."""

import html
import json
import re
from datetime import UTC, datetime

from kb_agent.evaluation.common import digest, read_json
from kb_agent.grounding.grounded_answer import (
    build_payload,
    catalog_digest,
    make_catalog,
    resolve_answer,
)
from kb_agent.grounding.qa_common import QAError


def validate_materials(data):
    if (
        not isinstance(data, dict)
        or set(data) != {"description", "cases"}
        or not isinstance(data["cases"], list)
        or not 1 <= len(data["cases"]) <= 100
    ):
        raise ValueError("Invalid grounding materials")
    ids = set()
    for case in data["cases"]:
        if (
            not isinstance(case, dict)
            or set(case) != {"id", "question", "evidence", "review_expectations"}
            or not isinstance(case["id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", case["id"])
            or case["id"] in ids
            or not isinstance(case["question"], str)
            or not case["question"].strip()
            or not isinstance(case["evidence"], list)
            or not 1 <= len(case["evidence"]) <= 20
            or not isinstance(case["review_expectations"], list)
            or any(not isinstance(x, str) for x in case["review_expectations"])
        ):
            raise ValueError("Invalid grounding case")
        ids.add(case["id"])
        make_catalog(case["evidence"])
    return data["cases"]


def replay(materials, dataset_sha256, responses=None):
    cases = validate_materials(materials)
    records = {}
    if responses is not None:
        if (
            not isinstance(responses, dict)
            or set(responses) != {"dataset_sha256", "protocol", "cases"}
            or responses["dataset_sha256"] != dataset_sha256
            or responses["protocol"] != "evidence_ids_v1"
            or not isinstance(responses["cases"], list)
        ):
            raise ValueError("Responses must match the frozen dataset and protocol")
        for item in responses["cases"]:
            if (
                not isinstance(item, dict)
                or set(item)
                != {"id", "sent_catalog", "sent_payload", "response", "semantic_review"}
                or not isinstance(item["id"], str)
                or item["id"] in records
                or item["semantic_review"] not in {"pending", "passed", "partial", "failed"}
            ):
                raise ValueError("Invalid replay record")
            records[item["id"]] = item
        if set(records) != {case["id"] for case in cases}:
            raise ValueError("Replay cases must match the dataset exactly")
    rows, private = [], []
    for ordinal, case in enumerate(cases, 1):
        item = records.get(case["id"])
        row = {
            "id": f"g{ordinal:04d}",
            "mechanical": "not_run",
            "semantic": "pending",
            "semantic_provenance": "not_reviewed",
        }
        if item is not None:
            bound = False
            try:
                expected = make_catalog(case["evidence"])
                if catalog_digest(item["sent_catalog"]) != catalog_digest(expected):
                    raise QAError("Replay catalog differs from the frozen materials")
                sent = json.loads(item["sent_payload"]["messages"][1]["content"])
                if sent["question"] != case["question"]:
                    raise QAError("Replay question mismatch")
                expected_sent = json.loads(
                    build_payload(case["question"], expected, item["sent_payload"]["model"])[
                        "messages"
                    ][1]["content"]
                )
                if sent != expected_sent:
                    raise QAError("Replay payload does not match the frozen catalog")
                bound = True
                resolve_answer(item["response"], item["sent_catalog"], item["sent_payload"])
                row["mechanical"] = "passed"
            except (QAError, ValueError, KeyError, TypeError, IndexError):
                row.update(
                    mechanical="failed",
                    failure_stage="generation" if bound else "undetermined",
                    failure_code="STRUCTURE_OR_CITATION_INVALID"
                    if bound
                    else "REPLAY_BINDING_INVALID",
                )
            row.update(
                semantic=item["semantic_review"],
                semantic_provenance="supplied_review_not_reassessed",
            )
        rows.append(row)
        private.append({"materials": case, "replay": item, "result": row})
    report = {
        "schema_version": 2,
        "mode": "grounding_replay" if responses is not None else "grounding_registration",
        "execution": "replayed" if responses is not None else "registered",
        "identity": {
            "dataset_sha256": dataset_sha256,
            "corpus_sha256": digest([c["evidence"] for c in cases]),
            "scoring_protocol": "evidence_ids_v1",
        },
        "cases": rows,
        "mechanical": {
            "passed": sum(r["mechanical"] == "passed" for r in rows),
            "failed": sum(r["mechanical"] == "failed" for r in rows),
            "not_run": sum(r["mechanical"] == "not_run" for r in rows),
        },
        "semantic": {
            "status": "not_reassessed",
            "supplied_review_counts": {
                s: sum(r["semantic"] == s for r in rows)
                for s in ("pending", "passed", "partial", "failed")
            },
        },
        "failure_attribution": [
            {"case_id": r["id"], "stage": r["failure_stage"], "code": r["failure_code"]}
            for r in rows
            if "failure_code" in r
        ],
        "limitations": [
            "No model executed; no new semantic review",
            "Mechanical citation validity is not semantic support",
            "Supplied review labels are historical assertions, not reverified verdicts",
        ],
    }
    return report, private


def comparison(report, baseline, baseline_hash):
    if baseline is None:
        return {"status": "no_baseline"}
    result = {"status": "incompatible", "baseline_sha256": baseline_hash}
    if (
        not isinstance(baseline, dict)
        or report["identity"] != baseline.get("identity")
        or report["execution"] != "replayed"
        or baseline.get("execution") != "replayed"
    ):
        return result
    previous = baseline.get("cases", [])
    if not isinstance(previous, list) or len(previous) != len(report["cases"]):
        return result
    for a, b in zip(previous, report["cases"], strict=True):
        if (
            not isinstance(a, dict)
            or a.get("id") != b["id"]
            or a.get("mechanical") not in {"passed", "failed"}
        ):
            return result
    result.update(
        status="comparable",
        regressed_cases=[
            b["id"]
            for a, b in zip(previous, report["cases"], strict=True)
            if a["mechanical"] == "passed" and b["mechanical"] == "failed"
        ],
    )
    return result


def evaluate(args, *, settings, output_root, stream=None, run_id=None):
    materials, dataset_hash = read_json(args.dataset, settings)
    responses, responses_hash = (
        read_json(args.responses, settings) if args.responses else (None, None)
    )
    report, private = replay(materials, dataset_hash, responses)
    baseline, baseline_hash = read_json(args.baseline, settings) if args.baseline else (None, None)
    report.update(
        run_id=run_id,
        created_at=datetime.now(UTC).isoformat(),
        responses_sha256=responses_hash,
    )
    report["comparison"] = comparison(report, baseline, baseline_hash)
    folder = output_root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    review = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'"><title>本机生成回放审阅</title><pre>'
        + html.escape(json.dumps(private, ensure_ascii=False, indent=2))
        + "</pre></html>"
    )
    (folder / "review.html").write_text(review, encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(folder / "report.json"),
                "execution": report["execution"],
                "mechanical": report["mechanical"],
                "comparison": report["comparison"],
            },
            ensure_ascii=False,
        ),
        file=stream,
    )
    return int(
        bool(report["mechanical"]["failed"])
        or report["comparison"]["status"] == "incompatible"
        or bool(report["comparison"].get("regressed_cases"))
    )
