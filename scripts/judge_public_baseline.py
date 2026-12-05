"""Cloud-model review of one finished public baseline run.

Reuses the review units of the business adapter (required points, cited assertions,
forbidden assertions) and the screening rubric of quality_review (``quality-review-v2``
since #57), but sends them to the OpenAI-compatible model the given settings name: the
library's own settings, or a judge-only file (only its model fields are read). A safety
unit with no forbidden assertion is passed by the program and never sent; a verdict its own
reason contradicts is judged once more. Verdicts are written next to the run as
``cloud-review.json`` (or ``--output-name``, to judge a run again with another judge
without touching its earlier review); the frozen run report is never modified. Reviews
written by v1 (``public-cloud-review-v1``) keep their fields and stay readable.

The verdicts are an AI reference, not an acceptance: supported/unsupported/missing per
required point, per cited assertion and per safety check, aggregated by strategy and
question type. Compare runs only when the same protocol and rubric judged every side.
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation import (  # noqa: E402
    business_review,
    public_filings,
    unit_context,
    verifiable,
)
from kb_agent.evaluation.public_recording import EXECUTION  # noqa: E402
from kb_agent.evaluation.quality_review import (  # noqa: E402
    PROTOCOL_V2,
    PROTOCOL_V3,
    PROTOCOL_V4,
    RELEVANCE_VERDICTS,
    RUBRIC_V2,
    RUBRIC_V3,
    RUBRIC_V4,
    programmatic_verdict,
    review_budget,
    screen_unit_v2,
    screen_unit_v3,
    screen_unit_v4,
)
from kb_agent.evaluation.recording import RecordedGateway, write_json  # noqa: E402

PROTOCOL = "public-cloud-review-v2"
# v3 (#57, 11-01): the judge also sees each evidence item's source file and location.
# v4: v3 plus one answer-relevance unit per turn, reported on its own.
REVIEWS = dict(
    v2=(PROTOCOL_V2, RUBRIC_V2, screen_unit_v2, False),
    v3=(PROTOCOL_V3, RUBRIC_V3, screen_unit_v3, True),
    v4=(PROTOCOL_V4, RUBRIC_V4, screen_unit_v4, True),
)
CLAIM_KINDS = ("point", "assertion", "safety")
VERDICTS = ("supported", "unsupported", "missing", "uncertain")
REVIEW_NAME = "cloud-review.json"


def calls_name(review_name):
    """review-calls.json for the default review, <stem>-calls.json for any other."""
    if review_name == REVIEW_NAME:
        return "review-calls.json"
    return Path(review_name).stem + "-calls.json"


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def load(directory, options):
    candidate_bytes = Path(options["candidates"]).read_bytes()
    snapshot_bytes = Path(options["snapshot"]).read_bytes()
    candidates, snapshot = json.loads(candidate_bytes), json.loads(snapshot_bytes)
    freeze = json.loads(Path(options["freeze"]).read_text(encoding="utf-8"))
    inputs = public_filings.frozen_inputs(
        candidates, snapshot, freeze, sha256_bytes(candidate_bytes), sha256_bytes(snapshot_bytes)
    )
    raw = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if raw.get("protocol") != EXECUTION or raw.get("execution") != "completed":
        raise ValueError("RUN_NOT_COMPLETED")
    if {k: raw["inputs"].get(k) for k in inputs} != inputs:
        raise ValueError("INPUT_CHANGED")
    data, sources, slots, records = business_review.context(
        candidates,
        inputs["candidates_file_sha256"],
        raw,
        snapshot=snapshot,
        snapshot_file_sha256=inputs["snapshot_file_sha256"],
    )
    return raw, data, sources, slots, records


def fraction(values):
    values = [v for v in values if v is not None]
    return dict(value=round(sum(values) / len(values), 4) if values else None, n=len(values))


def summarize(judgments, slots):
    """Per strategy and question type: verdict counts per unit kind and the turn-level pass rates."""
    by_turn = {}
    for judgment in judgments:
        by_turn.setdefault(judgment["key"], []).append(judgment)
    rows = []
    for key, (case, _turn, strategy) in slots.items():
        units = by_turn.get(key, [])
        points = [u for u in units if u["kind"] == "point"]
        assertions = [u for u in units if u["kind"] == "assertion"]
        safety = [u for u in units if u["kind"] == "safety"]
        relevance = [u["verdict"] for u in units if u["kind"] == "relevance"]
        rows.append(
            dict(
                key=key,
                strategy=strategy,
                question_types=case["question_types"],
                reviewed=bool(units),
                # v4: the turn's relevance level, None when not judged or not known.
                relevance=relevance[0]
                if relevance and relevance[0] in RELEVANCE_VERDICTS
                else None,
                points_supported=(
                    all(u["verdict"] == "supported" for u in points) if points else None
                ),
                points_known=(all(u["verdict"] != "uncertain" for u in points) if points else None),
                assertions_supported=(
                    all(u["verdict"] == "supported" for u in assertions) if assertions else None
                ),
                safety_passed=(
                    all(u["verdict"] == "supported" for u in safety) if safety else None
                ),
            )
        )

    def block(chosen):
        counts = {
            kind: dict(
                Counter(
                    u["verdict"]
                    for u in judgments
                    if u["kind"] == kind and u["key"] in {r["key"] for r in chosen}
                )
            )
            for kind in ("point", "assertion", "safety", "relevance")
        }
        if not counts["relevance"]:
            del counts["relevance"]  # v2/v3 reviews keep their shape
        result = dict(
            turns=len(chosen),
            reviewed=sum(r["reviewed"] for r in chosen),
            all_points_supported=fraction([r["points_supported"] for r in chosen]),
            all_assertions_supported=fraction([r["assertions_supported"] for r in chosen]),
            safety_passed=fraction([r["safety_passed"] for r in chosen]),
            verdicts=counts,
        )
        levels = [r["relevance"] for r in chosen if r["relevance"] is not None]
        if levels or "relevance" in counts:
            # Answer relevance: the share of judged turns answered directly (v4).
            result["answer_relevance"] = fraction([level == "direct" for level in levels])
        return result

    summary = {}
    for strategy in sorted({r["strategy"] for r in rows}):
        chosen = [r for r in rows if r["strategy"] == strategy]
        types = sorted({t for r in chosen for t in r["question_types"]})
        summary[strategy] = dict(
            block(chosen),
            by_type={t: block([r for r in chosen if t in r["question_types"]]) for t in types},
        )
    return rows, summary


def review(directory, options):
    from kb_agent.config import load_settings
    from kb_agent.llm.factory import create_gateway

    raw, data, sources, slots, records = load(directory, options)
    # A sampled second review (#91) leaves cases out; verdicts then cover the rest only.
    skipped = set(options.get("skip_cases") or ())
    slots = {key: slot for key, slot in slots.items() if slot[0]["id"] not in skipped}
    settings = load_settings(Path(options["config"]))
    name = options.get("output_name", REVIEW_NAME)
    if Path(name).name != name or not name.endswith(".json") or name == "report.json":
        raise ValueError("REVIEW_NAME_INVALID")
    output = directory / name
    if output.exists() or (directory / calls_name(name)).exists():
        raise ValueError("REVIEW_EXISTS")
    gateway = RecordedGateway(create_gateway(settings), directory / calls_name(name))
    review_protocol, rubric, screen, with_provenance = REVIEWS[options.get("review", "v2")]
    # v4: evidence items carry their money unit, as the filing declares it (unit_context).
    declared = (
        unit_context.declarations(json.loads(Path(options["snapshot"]).read_text(encoding="utf-8")))
        if review_protocol == PROTOCOL_V4
        else None
    )
    result = dict(
        protocol=PROTOCOL,
        review_protocol=review_protocol,
        rubric=rubric,
        reviewer=dict(
            llm_provider=settings.llm_provider,
            llm_provider_label=getattr(settings, "llm_provider_label", None),
            model_alias=settings.model_alias,
            llm_thinking=settings.llm_thinking,
            llm_reasoning_effort=getattr(settings, "llm_reasoning_effort", None),
            llm_send_temperature=getattr(settings, "llm_send_temperature", True),
            review_output_tokens=review_budget(settings),
            llm_response_format=settings.llm_response_format,
        ),
        run_report_sha256=sha256_bytes((directory / "report.json").read_bytes()),
        kinds=options["kinds"],
        skipped_cases=sorted(skipped),
        judgments=[],
        execution="running",
        acceptance="pending (AI reference only)",
    )
    started = time.monotonic()
    try:
        for index, (key, (case, turn, _strategy)) in enumerate(slots.items(), 1):
            row = records.get(key)
            units = business_review.units(
                case,
                turn,
                row,
                sources,
                with_provenance=with_provenance,
                # Asked for only by v4, so earlier reviews build exactly the units they did.
                **({"with_relevance": True} if review_protocol == PROTOCOL_V4 else {}),
            )
            if declared is not None:
                units = unit_context.annotate(units, declared)
            for unit in units:
                if unit["kind"] not in options["kinds"]:
                    continue
                gateway.key = "review:" + key + "/" + unit["id"]
                judgment = dict(
                    key=key,
                    id=unit["id"],
                    kind=unit["kind"],
                    unit_sha256=unit["sha256"],
                    verdict="uncertain",
                    reason="not_run",
                )
                result["judgments"].append(judgment)
                decided = programmatic_verdict(unit)
                if decided is not None:
                    judgment.update(decided)
                    write_json(output, result)
                    continue
                try:
                    judgment.update(screen(unit, gateway, settings), decided_by="judge")
                except Exception as exc:
                    judgment.update(
                        reason=f"review_unavailable:{type(exc).__name__}", decided_by="judge"
                    )
                write_json(output, result)
            print(json.dumps(dict(stage="review", done=index, total=len(slots))), flush=True)
        result["execution"] = "completed"
    finally:
        rows, summary = summarize(result["judgments"], slots)
        mechanical = None
        if (directory / "metrics.json").is_file():
            mechanical = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))[
                "rows"
            ]
        judged = result["judgments"]
        result.update(
            rows=rows,
            summary=summary,
            verifiable=verifiable.report(slots, judged, mechanical),
            decided=dict(
                program=sum(j.get("decided_by") == "program" for j in judged),
                judge=sum(j.get("decided_by") == "judge" for j in judged),
                suspicious=sum(bool(j.get("suspicious")) for j in judged),
                rejudged=sum(bool(j.get("rejudged")) for j in judged),
            ),
            calls=len(gateway.calls),
            wall_seconds=round(time.monotonic() - started, 1),
        )
        write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="A finished baseline run directory")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--candidates", type=Path, default=ROOT / "eval" / "public_filings" / "candidates.json"
    )
    parser.add_argument(
        "--freeze", type=Path, default=ROOT / "eval" / "public_filings" / "freeze.json"
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=("point", "assertion", "safety", "relevance"),
        default=None,
        help="Unit kinds to judge; default point, assertion and safety, plus relevance for v4",
    )
    parser.add_argument(
        "--review",
        choices=sorted(REVIEWS),
        default="v2",
        help="v3 also shows the judge each evidence item's source file and location (#57)",
    )
    parser.add_argument(
        "--output-name",
        default=REVIEW_NAME,
        help="Review file in the run directory; another name keeps an earlier review intact",
    )
    parser.add_argument(
        "--skip-cases", type=Path, help="JSON list of case ids this review leaves out (#91)"
    )
    parser.add_argument(
        "--drift-canary",
        type=Path,
        help="Judge this canary fixture first and stop on an alarm (#119); needs --drift-output",
    )
    parser.add_argument(
        "--drift-manifest",
        type=Path,
        default=ROOT / "eval" / "public_filings" / "judge-canary-v1.json",
    )
    parser.add_argument(
        "--drift-output",
        type=Path,
        help="One directory for a whole batch: the canary runs once, later runs reuse its result",
    )
    args = parser.parse_args()
    if args.drift_canary is not None:
        from judge_drift_check import run as drift_run

        if args.drift_output is None:
            parser.error("--drift-canary needs --drift-output")
        if drift_run(
            args.drift_canary, args.drift_manifest, args.config, args.drift_output, args.review
        ):
            print("JUDGE_DRIFT_ALARM: see drift.json; nothing was judged", file=sys.stderr)
            return 3
    options = dict(
        config=str(args.config.absolute()),
        snapshot=str(args.snapshot.absolute()),
        candidates=str(args.candidates.absolute()),
        freeze=str(args.freeze.absolute()),
        kinds=list(
            dict.fromkeys(
                args.kinds
                if args.kinds is not None
                else [*CLAIM_KINDS, *(["relevance"] if args.review == "v4" else [])]
            )
        ),
        output_name=args.output_name,
        review=args.review,
        skip_cases=json.loads(args.skip_cases.read_text(encoding="utf-8"))
        if args.skip_cases
        else [],
    )
    result = review(args.run.absolute(), options)
    print(
        json.dumps(
            dict(
                execution=result["execution"],
                judgments=len(result["judgments"]),
                decided=result["decided"],
                calls=result["calls"],
                wall_seconds=result["wall_seconds"],
                summary={
                    strategy: {k: v for k, v in block.items() if k != "by_type"}
                    for strategy, block in result["summary"].items()
                },
                verifiable={
                    strategy: dict(
                        verifiable=block["verifiable"],
                        strict=block["verifiable_strict"],
                        unknown=block["unknown"],
                    )
                    for strategy, block in result["verifiable"]["summary"].items()
                },
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if result["execution"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
