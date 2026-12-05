"""Validate the public frozen K8 inputs and write an ordered, text-free pairing plan.

No library, model, credential or sealed-set file is opened. The snapshot is always an
explicit argument; the default package is the public v1.5 set, not the older root set.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.evaluation import public_filings  # noqa: E402

DEFAULT_PACKAGE = ROOT / "eval" / "public_filings" / "v1.5"
SIDECARS = ("cases-main-regression.json", "cases-variants.json", "variants.json")
SUITES = {
    "main": ("main_regression", "holdout"),
    "variants": ("variants",),
    "all": ("main_regression", "holdout", "variants"),
}


class PreflightFailed(ValueError):
    """A local fixed diagnostic; never echo question or source contents."""


def require(condition, code):
    if not condition:
        raise PreflightFailed(code)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def counts(cases):
    return {
        "cases": len(cases),
        "turns": sum(len(case["turns"]) for case in cases),
        "multi_cases": sum(case["kind"] == "multi" for case in cases),
    }


def prepare(package, snapshot_path, *, suite="main"):
    require(suite in SUITES, "INVALID_SUITE")
    package, snapshot_path = Path(package), Path(snapshot_path)
    freeze_bytes = (package / "freeze.json").read_bytes()
    candidate_bytes = (package / "candidates.json").read_bytes()
    snapshot_bytes = snapshot_path.read_bytes()
    freeze, candidates, snapshot = (
        json.loads(raw) for raw in (freeze_bytes, candidate_bytes, snapshot_bytes)
    )
    require(snapshot.get("source_category") == "public", "PUBLIC_SNAPSHOT_REQUIRED")
    try:
        inputs = public_filings.frozen_inputs(
            candidates, snapshot, freeze, sha256(candidate_bytes), sha256(snapshot_bytes)
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise PreflightFailed("FROZEN_INPUT_INVALID") from exc

    # Read only these named public sidecars. In particular, never follow freeze.sealed
    # or a file name supplied by the freeze record or the variants map.
    sidecars, sidecar_hashes = {}, {}
    frozen_sidecars = freeze.get("sidecars")
    require(type(frozen_sidecars) is dict, "SIDECAR_HASH_MISSING")
    for name in SIDECARS:
        raw = (package / name).read_bytes()
        digest = sha256(raw)
        require(frozen_sidecars.get(name) == digest, "SIDECAR_HASH_MISMATCH")
        sidecars[name], sidecar_hashes[name] = json.loads(raw), digest

    selections = {}
    for partition, name in zip(("main_regression", "variants"), SIDECARS[:2], strict=True):
        ids = sidecars[name]
        require(
            type(ids) is list and ids and all(type(identifier) is str for identifier in ids),
            "INVALID_CASE_SELECTION",
        )
        require(len(ids) == len(set(ids)), "DUPLICATE_CASE_SELECTION")
        selections[partition] = set(ids)
    regression = {case["id"] for case in candidates["cases"] if case["split"] == "regression"}
    main_ids, variant_ids = selections["main_regression"], selections["variants"]
    require(main_ids <= regression and variant_ids <= regression, "CASE_OUTSIDE_REGRESSION")
    require(not main_ids & variant_ids, "OVERLAPPING_CASE_SELECTION")
    require(main_ids | variant_ids == regression, "INCOMPLETE_CASE_SELECTION")

    partitions = {
        "main_regression": [],
        "holdout": [],
        "variants": [],
    }
    for case in candidates["cases"]:
        partition = (
            "holdout"
            if case["split"] == "holdout"
            else "main_regression"
            if case["id"] in main_ids
            else "variants"
        )
        partitions[partition].append(
            {
                "case_id": case["id"],
                "split": case["split"],
                "partition": partition,
                "kind": case["kind"],
                # The frozen order is the conversation order. Never split a case
                # or sort its turn IDs, and never normalize the question for hashing.
                "turns": [
                    {
                        "turn_id": turn["id"],
                        "question_sha256": sha256(turn["question"].encode("utf-8")),
                    }
                    for turn in case["turns"]
                ],
            }
        )
    selected = [case for partition in SUITES[suite] for case in partitions[partition]]
    return {
        "protocol": "knowtrace-k8-pairs-plan-v1",
        "source_category": "public",
        "suite": suite,
        "aggregation_unit": "turn",
        "per_turn_weight": 1,
        "history": "within_case_in_order",
        "inputs": {
            **inputs,
            "freeze_file_sha256": sha256(freeze_bytes),
            "sidecars": sidecar_hashes,
        },
        "counts": counts(selected),
        "partition_counts": {name: counts(cases) for name, cases in partitions.items()},
        "cases": selected,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--snapshot", type=Path, required=True, help="the explicit public snapshot")
    parser.add_argument("--suite", choices=tuple(SUITES), default="main")
    parser.add_argument("--output", type=Path, required=True, help="a new local JSON file")
    args = parser.parse_args(argv)
    try:
        require(not args.output.exists(), "OUTPUT_EXISTS")
        plan = prepare(args.package, args.snapshot, suite=args.suite)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(plan, ensure_ascii=True, indent=2) + "\n")
    except PreflightFailed as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    except FileExistsError:
        print(json.dumps({"ok": False, "error": "OUTPUT_EXISTS"}))
        return 1
    except (OSError, ValueError, KeyError, TypeError):
        print(json.dumps({"ok": False, "error": "PREFLIGHT_FAILED"}))
        return 1
    print(json.dumps({"ok": True, "suite": plan["suite"], "counts": plan["counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
