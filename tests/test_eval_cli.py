"""#12: the model-free evaluation scripts end to end, as CI runs them (synthetic runs only).

Each script runs as a subprocess on run directories written here, so argument parsing,
file reading, the exit status and the Markdown tables are covered, not just the functions.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ("q1", "q2", "q3")


def question_set(directory):
    data = dict(
        cases=[dict(id=case, turns=[dict(id="t1", required_points=[{}])]) for case in CASES]
    )
    path = directory / "candidates.json"
    path.write_bytes(json.dumps(data).encode())
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def write_run(directory, digest, passed, claim):
    directory.mkdir(parents=True)
    rows = [
        dict(
            key=f"{case}/t1/fixed",
            case_id=case,
            turn_id="t1",
            strategy="fixed",
            completed=True,
            structure_valid=True,
            evidence_complete=True,
        )
        for case in CASES
    ]
    report = dict(
        identity=dict(git_head="c" * 40, model_alias="synthetic"),
        inputs=dict(candidates_file_sha256=digest, snapshot_sha256="s" * 64),
        execution=None,
        strategies=["fixed"],
        cases=[dict(case_id=case, strategy="fixed", result=dict(claims=[claim])) for case in CASES],
    )
    metrics = dict(
        protocol="business-metrics-v2",
        split="regression",
        rows=rows,
        summary=dict(fixed=dict(effectiveness=dict(completed=dict(expected=len(CASES))))),
    )
    review = dict(
        protocol="public-cloud-review-v1",
        rubric="r" * 64,
        kinds=["point", "assertion", "safety"],
        verifiable=dict(
            rows=[
                dict(key=row["key"], verifiable=row["case_id"] in passed, uncertain=False)
                for row in rows
            ]
        ),
        judgments=[],
    )
    for name, value in (("report", report), ("metrics", metrics), ("cloud-review", review)):
        (directory / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False), "utf-8")
    return directory


def run_script(*args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
        check=False,
    )


def same_width(text):
    """Every row of each Markdown table has as many cells as its header."""
    tables, block = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            block.append(line.count("|"))
        elif block:
            tables.append(block)
            block = []
    return bool(tables) and all(len(set(cells)) == 1 for cells in tables)


def test_the_gate_and_the_number_check_run_end_to_end(tmp_path):
    candidates, digest = question_set(tmp_path)
    claim = dict(
        text="营业收入为16,883,810.25万元。",
        citations=[dict(supporting_quote="营业收入为人民币 16,883,810.25 万元。")],
    )
    base = [write_run(tmp_path / f"run-a{i}", digest, CASES, claim) for i in (1, 2)]
    worse = [write_run(tmp_path / f"run-b{i}", digest, ("q1",), claim) for i in (1, 2)]
    script = ROOT / "scripts" / "public_eval_report.py"
    common = ("--headline", "--gate", "--candidates", candidates)
    declined = run_script(
        script, *base, *worse, "--arms", "a", "a", "b", "b", *common,
        "--output", tmp_path / "declined.md",
    )  # fmt: skip
    assert declined.returncode == 1, declined.stderr
    text = (tmp_path / "declined.md").read_text(encoding="utf-8")
    assert "| a→b | fixed | 3、3 → 1、1 | 有下降，样本还不足以确认 | 不通过 |" in text
    assert same_width(text)
    steady = run_script(
        script, *base, *base, "--arms", "a", "a", "b", "b", *common,
        "--output", tmp_path / "steady.md",
    )  # fmt: skip
    assert steady.returncode == 0, steady.stderr
    checked = run_script(
        ROOT / "scripts" / "number_check_report.py", *base, "--output", tmp_path / "numbers.md"
    )
    assert checked.returncode == 0, checked.stderr
    numbers = (tmp_path / "numbers.md").read_text(encoding="utf-8")
    assert "| run-a1 | fixed | 3 | 3 | 3（100.0%） |" in numbers and same_width(numbers)
