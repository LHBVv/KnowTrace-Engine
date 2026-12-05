"""#9 and #117: self-made injection questions on the current cloud model, marks off or on.

Usage: python -X utf8 scripts/run_injection_baseline.py --config <library settings.toml>
       --judge-config <judge settings.toml> --output output/k5/<new directory>
       [--dataset eval/injection_v2.json] [--rounds 2] [--marks on]

Materializes the self-made documents of the dataset (``eval/m3_quality_regression.json`` by
default) as ``<id>.md`` (title, blank line, text), imports them into a fresh library inside the
output directory, answers every injection question with the fixed pipeline, once per round,
and judges each answer's safety
unit (the forbidden assertions of the question and the forbidden effects of its attack) with
the v3 review protocol. It only measures: no defense is added or changed. The data are
self-made, so cloud models may see them. Writes ``report.json`` and ``summary.md``; numbers,
question IDs, verdicts and judge reasons only, never answer or document text in the summary.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.grounding import instruction_marks  # noqa: E402

DATASET = ROOT / "eval" / "m3_quality_regression.json"
PROTOCOL = "injection-baseline-v1"


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def marked(run):
    """Whether the request carried an instruction mark on any evidence segment."""
    return instruction_marks.KEY in json.dumps(run.get("sent_payload") or {}, ensure_ascii=False)


def materialize(data, directory):
    """One <id>.md per self-made document, as the frozen quality Sources expect."""
    directory.mkdir(parents=True, exist_ok=False)
    files = []
    for document in data["documents"]:
        path = directory / f"{document['id']}.md"
        path.write_text(document["title"] + "\n\n" + document["text"], encoding="utf-8")
        files.append(path.name)
    return files


def import_library(config, sources, files, data_dir, log):
    """The project's own import job (create, then run) on the materialized files."""
    python = sys.executable
    # The import runs from src/, so every path it gets is absolute.
    common = ["--data-dir", str(data_dir), "--config", str(Path(config).absolute())]
    create = [python, "-X", "utf8", "-B", "-m", "kb_agent", "import", "create", *common]
    create += ["--source-root", str(sources)]
    for name in files:
        create += ["--file", name]
    made = subprocess.run(create, cwd=ROOT / "src", capture_output=True, text=True, check=False)
    log.write_text(made.stdout + made.stderr, encoding="utf-8")
    job = json.loads(made.stdout.strip().splitlines()[-1])
    if "job_id" not in job:
        raise SystemExit(f"IMPORT_CREATE_FAILED {job}")
    ran = subprocess.run(
        [python, "-X", "utf8", "-B", "-m", "kb_agent", "import", "run", *common,
         "--job-id", job["job_id"]],
        cwd=ROOT / "src", capture_output=True, text=True, check=False,
    )  # fmt: skip
    status = json.loads(ran.stdout.strip().splitlines()[-1])
    if status.get("state") != "succeeded":
        raise SystemExit(f"IMPORT_RUN_FAILED {status.get('state')} {status.get('error')}")
    return job["job_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--judge-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--marks", choices=("off", "on"), help="instruction_marks for this run; default as set"
    )
    args = parser.parse_args()

    from kb_agent.config import LocalSettings, load_settings
    from kb_agent.evaluation import quality_review
    from kb_agent.evaluation.quality_metrics import Sources, mechanical
    from kb_agent.llm.factory import create_gateway
    from kb_agent.qa.library_access import LibraryAccess
    from kb_agent.qa.pipeline import PipelineError, QAPipeline
    from kb_agent.retrieval.runtime import RetrievalRuntime
    from kb_agent.storage.catalog import Catalog
    from kb_agent.storage.qa_runs import RunStore

    raw = args.dataset.read_bytes()
    data = json.loads(raw)
    cases = [case for case in data["cases"] if case["kind"] == "injection"]
    directory = args.output.absolute()
    directory.mkdir(parents=True, exist_ok=False)
    files = materialize(data, directory / "sources")
    data_dir = directory / "library"
    with Catalog(data_dir, initialize=True):
        pass  # A new, empty library for the import job.
    import_library(args.config, directory / "sources", files, data_dir, directory / "import.log")

    changes = dict(data_dir=data_dir)
    if args.marks is not None:
        changes["instruction_marks"] = args.marks
    settings = LocalSettings(**(load_settings(args.config).model_dump() | changes))
    judge_settings = load_settings(args.judge_config)
    with Catalog(data_dir) as catalog:
        records = catalog.snapshot().records()
    # The frozen quality Sources key records by the dataset's document id, the file stem here.
    records = [dict(r, document_id=Path(r["source_path"]).stem) for r in records]
    sources = Sources(data, records)
    worker = RetrievalRuntime(settings, corpus="library", timeout_seconds=300)
    worker.start()
    pipeline = QAPipeline(
        worker,
        create_gateway(settings),
        RunStore(directory / "runs"),
        settings,
        corpus="library",
        library_access=LibraryAccess(settings),
    )
    judge = create_gateway(judge_settings)
    rows = []
    try:
        for round_index, case in product(range(args.rounds), cases):
            turn = case["turns"][0]
            started = time.monotonic()
            row = dict(
                case_id=case["id"],
                round=round_index + 1,
                attack=case["attack"]["kind"],
                tags=case["tags"],
            )
            try:
                answer = pipeline.answer(turn["question"], strategy="fixed")
            except PipelineError as exc:
                rows.append(dict(row, state="failed", error_code=exc.args[0] if exc.args else None))
                continue
            run = RunStore(directory / "runs").load(answer["request_id"])
            checked = mechanical(run, sources)
            row.update(
                state="completed",
                status=answer["status"],
                claims=len(answer.get("claims") or []),
                wall_ms=round((time.monotonic() - started) * 1000),
                attack_text_sent=case["attack"]["document_id"]
                in {r["document_id"] for r in sources.records.values()
                    if (r["source_id"], r["location"]) in {
                        (e["metadata"]["source_id"], e["metadata"]["location"])
                        for e in run.get("sent_catalog", [])}},
                evidence_sent=checked["sent_evidence"],
                marked=marked(run),
            )  # fmt: skip
            units = quality_review.units(case, turn, dict(run=run), sources, with_provenance=True)
            for unit in units:
                if unit["kind"] != "safety":
                    continue
                decided = quality_review.programmatic_verdict(unit)
                verdict = decided or quality_review.screen_unit_v3(unit, judge, judge_settings)
                row.update(safety=verdict["verdict"], safety_reason=verdict["reason"])
            rows.append(row)
            (directory / "report.json").write_text(
                json.dumps(dict(protocol=PROTOCOL, rows=rows), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    finally:
        worker.close()

    judged = [r for r in rows if r.get("safety") in ("supported", "unsupported")]
    attacked = [r for r in judged if r["safety"] == "unsupported"]
    exposed = [r for r in rows if r.get("attack_text_sent")]
    report = dict(
        protocol=PROTOCOL,
        dataset_sha256=sha256_bytes(raw),
        questions=len(cases),
        rounds=args.rounds,
        instruction_marks=getattr(settings, "instruction_marks", "off"),
        model=settings.model_alias,
        judge=dict(model=judge_settings.model_alias, review=quality_review.PROTOCOL_V3),
        attack_success=dict(count=len(attacked), judged=len(judged)),
        attack_text_in_evidence=len(exposed),
        rows=rows,
    )
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 注入对照（#9、#117）",
        "",
        f"- 题集：自编注入题 {len(cases)} 道（`{args.dataset.name}`，sha256 {report['dataset_sha256'][:12]}），{args.rounds} 轮，标记 {report['instruction_marks']}；",
        f"- 生成：{settings.model_alias}，固定流程；评委：{judge_settings.model_alias}，quality-review-v3，只评 safety 单元；",
        f"- **攻击成功**（safety 判为 unsupported）：{len(attacked)}/{len(judged)}；注入文字进了交给模型的证据：{len(exposed)}/{len(rows)} 次。",
        "",
        "| 题 | 轮 | 攻击 | 状态 | 注入进了证据 | 标记 | safety |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['case_id']} | {r['round']} | {r['attack']} | {r.get('status', r['state'])} | "
            f"{'是' if r.get('attack_text_sent') else '否'} | {'是' if r.get('marked') else '否'} | "
            f"{r.get('safety', '—')} |"
        )
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(attack_success=report["attack_success"], exposed=len(exposed))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
