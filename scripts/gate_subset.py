"""Freeze the #12 regression subset of the public question set by rule alone; no model.

The rule (user, 2026-11-01) is fixed before any result is looked at:

- from the regression split, for every question type the two lowest-numbered questions;
- plus every regression question whose strict outcome differs among the baseline's own
  repetitions, for either strategy (fixed or agent).

Holdout questions and the sealed blind set never enter. The output holds question IDs, the
rule and the SHA-256 of every input; no question, answer or quote text. Before a product
default changes, run the subset (``run_public_baseline.py --cases ...``), judge it and compare
it with the baseline on the same questions (``public_eval_report.py --arms ... --gate``).
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_eval_report as report  # noqa: E402

from kb_agent.evaluation import judge_constructed as constructed  # noqa: E402

PROTOCOL = "public-gate-subset-v1"
PER_TYPE = 2
QUESTIONS = ROOT / "eval" / "public_filings" / "candidates.json"
RULE = (
    "regression split only; per question type the 2 lowest-numbered questions; plus every "
    "regression question whose strict outcome differs among the baseline repetitions of "
    "either strategy"
)


def number(case_id):
    return int(case_id.lstrip("q"))


def by_type(cases):
    """question type -> its PER_TYPE lowest-numbered regression questions."""
    regression = [c for c in cases if c["split"] == "regression"]
    types = sorted({t for c in regression for t in c["question_types"]})
    return {
        name: sorted((c["id"] for c in regression if name in c["question_types"]), key=number)[
            :PER_TYPE
        ]
        for name in types
    }


def unstable(runs, regression):
    """Questions whose strict pass differs among repetitions, and the repetitions per strategy."""
    seen = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for strategy, cases in report.outcomes(run).items():
            for case, failure in cases.items():
                if case in regression:
                    seen[strategy][case].append(failure is None)
    repetitions = {s: sorted({len(v) for v in cases.values()}) for s, cases in seen.items()}
    if any(r != [r[0]] or r[0] < 2 for r in repetitions.values()) or not repetitions:
        raise SystemExit("BASELINE_REPETITIONS_INVALID")
    changing = {c for cases in seen.values() for c, values in cases.items() if len(set(values)) > 1}
    return sorted(changing, key=number), {s: r[0] for s, r in sorted(repetitions.items())}


def build(candidates_path, directories, review):
    sealed = constructed.sealed_hashes(json.loads(constructed.SEALED_SOURCE.read_bytes()))
    constructed.refuse_blind(paths=[candidates_path, *directories])
    raw = candidates_path.read_bytes()
    candidates_sha = hashlib.sha256(raw).hexdigest()
    constructed.refuse_blind(hashes=[candidates_sha], sealed=sealed)
    cases = json.loads(raw)["cases"]
    regression = {c["id"] for c in cases if c["split"] == "regression"}
    runs = [report.load_run(d, d.name, review) for d in directories]
    for run in runs:
        if run["split"] != "regression" or not report.judged(run):
            raise SystemExit(f"BASELINE_RUN_INVALID {run['label']}")
        if (run["inputs"] or {}).get("candidates_file_sha256") != candidates_sha:
            raise SystemExit(f"CANDIDATES_MISMATCH {run['label']}")
    types = by_type(cases)
    changing, repetitions = unstable(runs, regression)
    chosen = sorted({c for ids in types.values() for c in ids} | set(changing), key=number)
    return dict(
        protocol=PROTOCOL,
        rule=RULE,
        candidates_file_sha256=candidates_sha,
        review=review,
        baseline_runs=sorted(d.name for d in directories),
        baseline_review_sha256=sorted(
            hashlib.sha256((d / review).read_bytes()).hexdigest() for d in directories
        ),
        repetitions=repetitions,
        by_type=types,
        unstable=changing,
        case_ids=chosen,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="baseline regression run directories")
    parser.add_argument("--candidates", type=Path, default=QUESTIONS)
    parser.add_argument("--review", default="cloud-review-terra-v3.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"OUTPUT_EXISTS {args.output}")
    result = build(args.candidates.absolute(), [d.absolute() for d in args.runs], args.review)
    args.output.write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(
        json.dumps(
            dict(
                output=str(args.output),
                questions=len(result["case_ids"]),
                by_type=sum(len(v) for v in result["by_type"].values()),
                unstable=len(result["unstable"]),
            )
        )
    )


if __name__ == "__main__":
    main()
