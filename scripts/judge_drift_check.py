"""Judge drift canary: a small fixed gold set judged before every judged evaluation (#119).

The judge is a cloud model and its vendor can change it without notice. ``build`` picks the
canary from the calibrated gold (#57): items every calibrated judge got right in both passes,
stratified, so one wrong verdict here is a change and not the item's usual noise. ``run``
judges the canary with the model a configuration names, compares it with the expected labels
and writes ``drift.json``; the exit code is 3 on an alarm, before any money goes into judging.
``check`` does the comparison alone on a finished run directory.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation import judge_controls as controls  # noqa: E402

PROTOCOL = "judge-drift-canary-v1"
SEED = "judge-drift-canary-v1"
# Calibration: about 3% of judgments wrong each way, so 3 of 30 by chance alone is about 6% for
# an average item, and far less on items no judge has ever got wrong.
ALARM_ERRORS = 3
QUOTAS = {
    "number_digit": 3,
    "unit_swap": 2,
    "period_shift": 2,
    "adjacent_page": 2,
    "extra_sentence": 2,
    "fabricated_number": 2,
    "point_removed": 1,
    "gap_filled": 1,
    "reference_assertion": 5,
    "reference_point": 4,
    "reference_safety": 1,
    "natural/assertion": 3,
    "natural/point": 2,
}


def stratum(item):
    return item.get("mutation") or f"natural/{item['kind']}"


def rank(item):
    return hashlib.sha256(f"{SEED}/{item['id']}".encode()).hexdigest()


def right(item, verdict):
    return (verdict == "supported") == (item["expected"] == "supported") and verdict != "unknown"


def stable_ids(data, reports):
    """Items every given judge got right in every pass."""
    items = {item["id"]: item for item in data["items"]}
    seen, wrong = set(), set()
    for report in reports:
        for judgment in report["judgments"]:
            item = items.get(judgment["id"])
            if item is None:
                continue
            seen.add(item["id"])
            if not right(item, judgment["verdict"]):
                wrong.add(item["id"])
    return seen - wrong


def choose(data, stable):
    """The canary items: each stratum's quota, by a fixed order that ignores the model's output."""
    picked = []
    for name, quota in QUOTAS.items():
        group = sorted(
            (i for i in data["items"] if stratum(i) == name and i["id"] in stable), key=rank
        )
        if len(group) < quota:
            raise ValueError(f"CANARY_SHORT {name}")
        picked += group[:quota]
    return picked


def versions(report):
    """The model names and fingerprints the service reported for this run."""
    seen = Counter()
    for judgment in report["judgments"]:
        for raw in judgment.get("raw_responses") or []:
            if isinstance(raw, dict):
                seen[raw.get("model"), raw.get("system_fingerprint")] += 1
    return [dict(model=m, fingerprint=f, responses=n) for (m, f), n in seen.most_common()]


def evaluate(data, report, baseline_models=None):
    """Errors on the canary and whether they call for an alarm."""
    items = {item["id"]: item for item in data["items"]}
    counts = Counter()
    wrong = []
    for judgment in report["judgments"]:
        item = items[judgment["id"]]
        positive = item["expected"] == "supported"
        counts["positive" if positive else "negative"] += 1
        if judgment["verdict"] == "unknown":
            counts["unknown"] += 1
        elif not right(item, judgment["verdict"]):
            counts["false_reject" if positive else "false_accept"] += 1
            wrong.append(dict(id=item["id"], stratum=stratum(item), verdict=judgment["verdict"]))
    models = versions(report)
    changed = baseline_models is not None and sorted(m["model"] or "" for m in models) != sorted(
        baseline_models
    )
    alarms = [
        f"{name} {counts[name]}"
        for name in ("false_accept", "false_reject", "unknown")
        if counts[name] >= ALARM_ERRORS
    ]
    if changed:
        alarms.append("model name changed")
    return dict(
        protocol=PROTOCOL,
        judgments=len(report["judgments"]),
        positive=counts["positive"],
        negative=counts["negative"],
        false_accept=counts["false_accept"],
        false_reject=counts["false_reject"],
        unknown=counts["unknown"],
        wrong=wrong,
        models=models,
        alarm_at=ALARM_ERRORS,
        alarms=alarms,
    )


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build(options):
    data = load_json(options.gold)
    reports = [load_json(Path(run) / "report.json") for run in options.baseline]
    items = choose(data, stable_ids(data, reports))
    canary = dict(data, items=items)
    controls.validate_v2(canary)
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(
        json.dumps(canary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    # The list that goes with the repository: identities only, no filing text.
    manifest = dict(
        protocol=PROTOCOL,
        items=[
            dict(
                id=i["id"],
                stratum=stratum(i),
                expected=i["expected"],
                material_sha256=i["material_sha256"],
            )
            for i in items
        ],
        baseline_models=sorted({m["model"] for r in reports[:1] for m in versions(r)}),
    )
    Path(options.manifest).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(Counter(stratum(i) for i in items), ensure_ascii=False))
    return 0


def check(canary, manifest, directory):
    data = load_json(canary)
    known = {i["id"]: i["material_sha256"] for i in load_json(manifest)["items"]}
    if {i["id"]: i["material_sha256"] for i in data["items"]} != known:
        raise ValueError("CANARY_CHANGED")
    report = load_json(Path(directory) / "report.json")
    result = evaluate(data, report, load_json(manifest).get("baseline_models"))
    result["cost"] = report.get("cost")
    Path(directory, "drift.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "wrong"}, ensure_ascii=False))
    return 3 if result["alarms"] else 0


def run(canary, manifest, config, output, review="v4"):
    """Judge the canary once; a directory already there means this batch has done so."""
    if Path(output, "drift.json").exists():
        return 3 if load_json(Path(output, "drift.json"))["alarms"] else 0
    command = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "scripts" / "check_quality_judge.py"),
        "--fixture",
        str(canary),
        "--run",
        "--config",
        str(config),
        "--output",
        str(output),
        "--review",
        review,
        "--label",
        "drift-canary",
    ]
    subprocess.run(command, check=True)
    return check(canary, manifest, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("--gold", type=Path, required=True)
    make.add_argument("--baseline", type=Path, nargs="+", required=True)
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--manifest", type=Path, required=True)
    for name in ("run", "check"):
        command = commands.add_parser(name)
        command.add_argument("--canary", type=Path, required=True)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "run":
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--review", default="v4")
    options = parser.parse_args()
    if options.command == "build":
        return build(options)
    if options.command == "check":
        return check(options.canary, options.manifest, options.output)
    return run(options.canary, options.manifest, options.config, options.output, options.review)


if __name__ == "__main__":
    sys.exit(main())
