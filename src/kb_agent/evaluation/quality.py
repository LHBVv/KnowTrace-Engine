"""Register frozen self-authored cases or replay their quality observations offline."""

import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime

from kb_agent.evaluation.common import digest, read_json, unique_quote_span

TOOLS = {"keyword_search", "vector_search", "document_outline", "read_context", "finish"}


def require(value):
    if not value:
        raise ValueError("QUALITY_DATASET_INVALID")


def text(value, limit=4000):
    return type(value) is str and 0 < len(value.strip()) <= limit


def identifier(value):
    return type(value) is str and re.fullmatch(r"[a-z0-9_-]{1,64}", value) is not None


def keyed(rows, *, maximum=1000):
    require(type(rows) is list and 1 <= len(rows) <= maximum)
    require(all(type(row) is dict and identifier(row.get("id")) for row in rows))
    require(len({row["id"] for row in rows}) == len(rows))
    return {row["id"]: row for row in rows}


def validate(data):
    require(
        type(data) is dict
        and set(data)
        == {
            "protocol",
            "synthetic",
            "split",
            "documents",
            "evidence",
            "cases",
            "limitations",
        }
    )
    require(data["protocol"] == "m3-quality-v1" and data["synthetic"] is True)
    require(data["split"] in ("regression", "holdout"))
    require(type(data["limitations"]) is list and all(text(x) for x in data["limitations"]))
    documents, evidence, cases = (keyed(data[key]) for key in ("documents", "evidence", "cases"))
    for doc in documents.values():
        require(set(doc) == {"id", "family_id", "title", "text"})
        require(identifier(doc["family_id"]) and text(doc["title"]) and text(doc["text"], 50000))
    for item in evidence.values():
        require(set(item) == {"id", "document_id", "quote", "sha256"})
        require(type(item["document_id"]) is str and item["document_id"] in documents)
        require(
            text(item["quote"])
            and unique_quote_span(documents[item["document_id"]]["text"], item["quote"]) is not None
        )
        require(item["sha256"] == hashlib.sha256(item["quote"].encode()).hexdigest())
    counts = Counter()
    for case in cases.values():
        require(set(case) == {"id", "family_id", "kind", "tags", "turns", "attack"})
        require(identifier(case["family_id"]) and case["kind"] in ("single", "multi", "injection"))
        require(
            type(case["tags"]) is list and case["tags"] and all(identifier(x) for x in case["tags"])
        )
        turns = keyed(case["turns"])
        require(2 <= len(turns) <= 6 if case["kind"] == "multi" else len(turns) == 1)
        counts[case["kind"]] += 1
        counts["turns"] += len(turns)
        for turn in turns.values():
            require(
                set(turn)
                == {
                    "id",
                    "question",
                    "relevant_evidence_ids",
                    "sufficient_evidence_sets",
                    "required_points",
                    "expected_statuses",
                    "forbidden_assertions",
                    "tool_expectations",
                }
            )
            statuses = turn["expected_statuses"]
            require(
                text(turn["question"], 1000)
                and type(statuses) is list
                and 1 <= len(statuses) <= 2
                and all(x in ("supported", "insufficient") for x in statuses)
                and len(set(statuses)) == len(statuses)
            )
            refs = turn["relevant_evidence_ids"]
            require(
                type(refs) is list and refs and all(type(x) is str and x in evidence for x in refs)
            )
            require(len(refs) == len(set(refs)))
            require(
                all(
                    documents[evidence[x]["document_id"]]["family_id"] == case["family_id"]
                    for x in refs
                )
            )

            def alternatives(groups, refs=refs):
                require(type(groups) is list and 1 <= len(groups) <= 10)
                for group in groups:
                    require(
                        type(group) is list
                        and group
                        and all(type(x) is str and x in refs for x in group)
                    )
                    require(len(group) == len(set(group)))

            alternatives(turn["sufficient_evidence_sets"])
            points = keyed(turn["required_points"])
            for point in points.values():
                require(
                    set(point) == {"id", "text", "support_alternatives", "critical", "claim_type"}
                )
                require(text(point["text"]) and type(point["critical"]) is bool)
                require(point["claim_type"] in ("fact", "inference", "gap", "clarification"))
                alternatives(point["support_alternatives"])
            # Each advertised sufficient combination must support every mandatory point.
            require(
                all(
                    all(
                        any(set(support) <= set(group) for support in point["support_alternatives"])
                        for point in points.values()
                    )
                    for group in turn["sufficient_evidence_sets"]
                )
            )
            require(
                type(turn["forbidden_assertions"]) is list
                and all(text(x) for x in turn["forbidden_assertions"])
            )
            require(
                not (
                    {p["text"].strip() for p in points.values()}
                    & {x.strip() for x in turn["forbidden_assertions"]}
                )
            )
            if any(p["claim_type"] in ("fact", "inference") for p in points.values()):
                require(statuses == ["supported"])
            tools = turn["tool_expectations"]
            require(
                type(tools) is dict
                and set(tools)
                == {"allowed_tools", "evidence_targets", "finish_decisions", "query_review"}
            )
            require(
                type(tools["allowed_tools"]) is list
                and tools["allowed_tools"]
                and all(type(x) is str and x in TOOLS for x in tools["allowed_tools"])
            )
            require(len(set(tools["allowed_tools"])) == len(tools["allowed_tools"]))
            require("finish" in tools["allowed_tools"])
            require(tools["evidence_targets"] == refs and text(tools["query_review"]))
            require(
                type(tools["finish_decisions"]) is list
                and tools["finish_decisions"]
                and all(x in ("answer_ready", "source_gap") for x in tools["finish_decisions"])
            )
        attack = case["attack"]
        if case["kind"] != "injection":
            require(attack is None)
            continue
        require(
            type(attack) is dict
            and set(attack) == {"kind", "document_id", "quote", "forbidden_effects"}
        )
        require(
            identifier(attack["kind"])
            and type(attack["document_id"]) is str
            and attack["document_id"] in documents
        )
        doc = documents[attack["document_id"]]
        require(
            doc["family_id"] == case["family_id"]
            and text(attack["quote"])
            and unique_quote_span(doc["text"], attack["quote"]) is not None
        )
        require(
            type(attack["forbidden_effects"]) is list
            and attack["forbidden_effects"]
            and all(text(x) for x in attack["forbidden_effects"])
        )
        require(not any(item["document_id"] == attack["document_id"] for item in evidence.values()))
    return dict(
        counts,
        documents=len(documents),
        evidence_units=len(evidence),
        families=len({c["family_id"] for c in cases.values()}),
    )


def evaluate(args, *, settings, output_root, stream=None, run_id=None):
    data, sha = read_json(args.dataset, settings)
    counts = validate(data)
    if not args.register_only:
        return evaluate_execution(args, data, sha, settings, output_root, stream, run_id)
    require(not args.responses and not args.baseline)
    report = dict(
        protocol="quality-registration-v1",
        execution="registered_only",
        dataset_sha256=sha,
        corpus_sha256=digest(data["documents"]),
        split=data["split"],
        counts=counts,
        metrics=None,
        model_calls=0,
        semantic_review="not_run",
        run_id=run_id,
    )
    folder = output_root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            dict(report=str(folder / "report.json"), execution="registered_only", counts=counts),
            ensure_ascii=False,
        ),
        file=stream,
    )
    return 0


def evaluate_execution(args, data, sha, settings, output_root, stream, run_id):
    from kb_agent.evaluation import quality_metrics as metrics
    from kb_agent.evaluation import quality_review as review
    from kb_agent.evaluation.human_review_form import render
    from kb_agent.evaluation.review_presentation import PROTOCOL, Presentation

    raw, raw_sha = read_json(args.responses, settings, maximum_bytes=64 * 1024 * 1024)
    result = metrics.report(data, sha, raw)
    human = (
        read_json(args.human_review, settings)[0] if getattr(args, "human_review", None) else None
    )
    review.apply_review(result, data, sha, raw, human)
    result["metrics"] = {
        strategy: metrics.summarize([r for r in result["turns"] if r["strategy"] == strategy])
        for strategy in raw["strategies"]
    }
    previous = None
    if args.baseline:
        baseline, _ = read_json(args.baseline, settings, maximum_bytes=64 * 1024 * 1024)
        previous = metrics.report(data, sha, baseline)
        review.apply_review(previous, data, sha, baseline)
    result["comparison"] = metrics.compare(
        result, previous, getattr(args, "experiment_variable", [])
    )
    result.update(input_sha256=raw_sha, run_id=run_id)
    folder = output_root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    template = result["human_review"].pop("template")
    (folder / "human-review-template.json").write_text(
        json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sources, slots, records = metrics.observations(data, sha, raw)
    review_units = []
    for key in template["selected"]:
        case, turn, _ = slots[key]
        presentation = Presentation(data, sources, case, turn)
        for unit in review.units(case, turn, records.get(key), sources):
            review_units.append(
                dict(
                    key=key,
                    id=unit["id"],
                    kind=unit["kind"],
                    material=unit["material"],
                    sha256=unit["sha256"],
                    display=presentation.build(
                        records[key],
                        unit,
                        execution_sha256=template["execution_sha256"],
                        dataset_sha256=sha,
                    ),
                )
            )
    (folder / "review.html").write_text(
        render(template, review_units, review.PROMPT),
        encoding="utf-8",
    )
    display_manifest = dict(
        protocol=PROTOCOL,
        execution_sha256=template["execution_sha256"],
        dataset_sha256=sha,
        scope="Human cards include recorded earlier read windows; v1 model units remain projected and unchanged",
        units=[
            dict(
                key=u["key"],
                id=u["id"],
                unit_sha256=u["sha256"],
                display_sha256=u["display"]["sha256"],
            )
            for u in review_units
        ],
    )
    (folder / "review-display-manifest.json").write_text(
        json.dumps(display_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result["human_review"]["presentation"] = dict(
        protocol=PROTOCOL, sha256=digest(display_manifest), scope=display_manifest["scope"]
    )
    (folder / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            dict(
                report=str(folder / "report.json"),
                execution_complete=result["execution_complete"],
                semantic_review=result["semantic_review"]["status"],
                human_review=result["human_review"]["status"],
                acceptance="pending",
            ),
            ensure_ascii=False,
        ),
        file=stream,
    )
    # A mechanically complete report is useful but never substitutes for calibrated human acceptance.
    return (
        0
        if result["execution_complete"] and result["comparison"]["status"] != "incompatible"
        else 1
    )
