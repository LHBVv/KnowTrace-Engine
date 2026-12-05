"""Read frozen business inputs or recompute historical metrics without models.

The private live baseline remains frozen at v0.4-offline-final. This entry
never copies a library, launches a model or sends a model request.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation import business  # noqa: E402

PROGRESS = {"stage", "case", "strategy", "state", "phase", "step", "elapsed_ms", "error_code"}
ERRORS = {
    "OUTPUT_INVALID",
    "LIBRARY_COPY_FAILED",
    "MODEL_START_FAILED",
    "WARMUP_FAILED",
    "RESOURCE_RECOVERY_REQUIRED",
    "SOURCE_CHANGED",
    "INPUT_CHANGED",
    "CORPUS_CHANGED",
    "INDEX_CHANGED",
    "EVALUATION_RUN_INVALID",
    "EVALUATION_HISTORY_INVALID",
    "BUSINESS_EVALUATION_INVALID",
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # The owner may be reading progress; keep atomic replacement through that brief race.
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError as exc:
            if (
                os.name != "nt"
                or getattr(exc, "winerror", None) not in {5, 32, 33}
                or attempt == 19
            ):
                raise
            time.sleep(0.025)


def load_inputs(options):
    """Frozen inputs are bound before the library or any model is touched."""
    candidate_bytes = Path(options["candidates"]).read_bytes()
    snapshot_bytes = Path(options["snapshot"]).read_bytes()
    candidates = json.loads(candidate_bytes)
    snapshot = json.loads(snapshot_bytes)
    freeze = json.loads(Path(options["freeze"]).read_text(encoding="utf-8"))
    inputs = business.frozen_inputs(
        candidates, snapshot, freeze, hashlib.sha256(candidate_bytes).hexdigest()
    )
    snapshot_file = hashlib.sha256(snapshot_bytes).hexdigest()
    business.require(freeze.get("snapshot_file_sha256") == snapshot_file)
    inputs["snapshot_file_sha256"] = snapshot_file
    chosen = business.selected(candidates, options["split"], options["cases"])
    return candidates, snapshot, inputs, chosen


def metrics(directory, options):
    """Offline recomputation; prints numbers only, never questions, answers or quotes."""
    raw = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    candidates, snapshot, inputs, _ = load_inputs(
        options | dict(split=raw["split"], cases=raw["selected_case_ids"])
    )
    business.require({k: raw["inputs"].get(k) for k in inputs} == inputs)
    result = business.report(raw, candidates, snapshot)
    write_json(directory / "metrics.json", result)
    summary = {}
    for strategy, block in result["summary"].items():
        effect, efficiency = block["effectiveness"], block["efficiency"]
        summary[strategy] = dict(
            turns=effect["completed"]["expected"],
            completed=effect["completed"]["value"],
            status=block["status"]["overall"]["value"],
            evidence_complete=effect["evidence_complete"]["value"],
            citation_valid=effect["citation_valid"]["value"],
            p50_ms=efficiency["latency_ms"]["p50"],
            p95_ms=efficiency["latency_ms"]["p95"],
            support={k: v for k, v in block["support"].items() if k != "checked_turns"},
        )
    return dict(
        execution_complete=result["execution_complete"],
        support_check=result["support_check"],
        summary=summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Retired live entry; use the frozen v0.4-offline-final tag",
    )
    parser.add_argument(
        "--metrics", type=Path, help="Recompute metrics for one finished run directory; no models"
    )
    parser.add_argument("--config", type=Path, help="Settings of the existing evaluation library")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--split", choices=("regression", "holdout"), default="regression")
    parser.add_argument("--strategies", nargs="+", choices=("fixed", "agent"))
    parser.add_argument("--support-check", choices=("on", "off"))
    parser.add_argument("--cases", nargs="+", help="Subset of frozen case IDs; default: the split")
    args = parser.parse_args()
    if args.run:
        parser.error(
            "The private live baseline is frozen at v0.4-offline-final; new code does not run it."
        )
    options = dict(
        candidates=str(args.candidates.absolute()),
        snapshot=str(args.snapshot.absolute()),
        freeze=str(args.freeze.absolute()),
        split=args.split,
        strategies=args.strategies or ["fixed", "agent"],
        cases=args.cases,
    )
    if len(set(options["strategies"])) != len(options["strategies"]):
        parser.error("Duplicate strategies")
    if args.metrics:
        if args.run:
            parser.error("--metrics never runs models")
        print(json.dumps(metrics(args.metrics.absolute(), options)), flush=True)
        return 0
    if args.config is None or args.support_check is None:
        parser.error("--config and an explicit --support-check arm are required")
    options.update(config=str(args.config.absolute()), support_check=args.support_check == "on")
    try:
        _, _, inputs, chosen = load_inputs(options)
    except (OSError, ValueError):
        parser.error("Frozen inputs, split or case selection are invalid")
    if not args.run:
        print(
            json.dumps(
                dict(
                    cases=len(chosen),
                    turns=sum(len(case["turns"]) for _, case in chosen),
                    strategies=options["strategies"],
                    split=options["split"],
                    support_check=options["support_check"],
                    candidates_file_sha256=inputs["candidates_file_sha256"],
                    model_started=False,
                )
            )
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
