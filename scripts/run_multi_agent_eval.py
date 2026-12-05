"""K7 (#45, #91): the supervisor against one agent on frozen public questions.

``run`` asks a running engine (``POST /multi-agent``, so the engine's settings decide the
supervisor's tools) each chosen frozen question once per arm and round: ``split`` (the
supervisor plans) and ``single`` (``split=false``: no plan, the whole question to one
agent), alternating which arm goes first so neither always runs on a warmer engine. It
copies every part's run record from the library's run store, so the output directory
judges on its own. ``judge`` builds the review units of each answer
(``kb_agent.evaluation.multi_agent_eval``) and judges them with judge v4; ``summary.md``
gives per arm the verifiable pass, answer relevance, model calls, tokens, time and the
parts' own split.

Only single-turn frozen cases; the frozen inputs are bound to the freeze record first.
Usage:
  run_multi_agent_eval.py run --url http://127.0.0.1:8799 --data-dir <library data dir>
      --snapshot <snapshot.json> --output <new dir> [--cases q41 q55 ...] [--rounds 1]
  run_multi_agent_eval.py judge <output dir> --config <judge.toml> --snapshot <snapshot.json>
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation import multi_agent_eval, public_filings, unit_context  # noqa: E402
from kb_agent.evaluation.quality_review import PROTOCOL_V4, RUBRIC_V4  # noqa: E402
from kb_agent.evaluation.recording import RecordedGateway, write_json  # noqa: E402

ARMS = ("split", "single")
POLL_SECONDS = 2.0
RUN_TIMEOUT_SECONDS = 900


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def frozen(options):
    """Candidates and snapshot bound to the freeze record before anything else is read."""
    candidate_bytes = Path(options["candidates"]).read_bytes()
    snapshot_bytes = Path(options["snapshot"]).read_bytes()
    candidates, snapshot = json.loads(candidate_bytes), json.loads(snapshot_bytes)
    freeze = json.loads(Path(options["freeze"]).read_text(encoding="utf-8"))
    inputs = public_filings.frozen_inputs(
        candidates, snapshot, freeze, sha256_bytes(candidate_bytes), sha256_bytes(snapshot_bytes)
    )
    return candidates, snapshot, inputs


def http(url, body=None):
    request = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (loopback engine)
        return json.loads(response.read().decode("utf-8"))


def ask(base, question, split, *, call=http, sleep=time.sleep, clock=time.monotonic):
    """One supervisor run to its end: (state, status body, wall seconds)."""
    started = clock()
    run_id = call(f"{base}/multi-agent", dict(question=question, split=split))["run_id"]
    while True:
        status = call(f"{base}/multi-agent/{run_id}")
        if status["state"] != "running":
            return status["state"], status, round(clock() - started, 3)
        if clock() - started > RUN_TIMEOUT_SECONDS:
            return "timeout", status, round(clock() - started, 3)
        sleep(POLL_SECONDS)


def run(options, *, call=http, sleep=time.sleep):
    candidates, _snapshot, inputs = frozen(options)
    cases = {c["id"]: c for c in candidates["cases"]}
    chosen = options["cases"] or [
        c["id"] for c in candidates["cases"] if c["split"] == "regression"
    ]
    for cid in chosen:
        if cid not in cases or cases[cid]["kind"] != "single":
            raise ValueError(f"CASE_INVALID {cid}")
    directory = Path(options["output"])
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "runs").mkdir()
    store = Path(options["data_dir"]) / "app-runs"
    report = dict(
        protocol=multi_agent_eval.PROTOCOL,
        inputs=inputs,
        engine=options["url"],
        cases=chosen,
        rounds=options["rounds"],
        rows=[],
        execution="running",
    )
    write_json(directory / "report.json", report)
    for round_number in range(1, options["rounds"] + 1):
        for index, cid in enumerate(chosen):
            question = cases[cid]["turns"][0]["question"]
            order = ARMS if (index + round_number - 1) % 2 == 0 else ARMS[::-1]
            for arm in order:
                state, status, seconds = ask(
                    options["url"], question, arm == "split", call=call, sleep=sleep
                )
                answer = status.get("answer") or {}
                part_runs = []
                for part in answer.get("parts", []):
                    if part.get("run_id"):
                        source = store / f"{part['run_id']}.json"
                        if source.is_file():
                            (directory / "runs" / source.name).write_bytes(source.read_bytes())
                            part_runs.append(part["run_id"])
                report["rows"].append(
                    dict(
                        key=f"{cid}/t1/{arm}#{round_number}",
                        case_id=cid,
                        arm=arm,
                        round=round_number,
                        state=state,
                        error_code=status.get("error_code"),
                        run_id=status.get("run_id"),
                        wall_seconds=seconds,
                        usage=status.get("usage"),
                        plan=answer.get("plan"),
                        answer=answer or None,
                        part_runs=part_runs,
                    )
                )
                write_json(directory / "report.json", report)
                print(
                    json.dumps(dict(case=cid, arm=arm, round=round_number, state=state)), flush=True
                )
    report["execution"] = "completed"
    write_json(directory / "report.json", report)
    return report


def locations_of(snapshot):
    return {
        (document["id"], record["id"]): record["location"]
        for document in snapshot["documents"]
        for record in document["records"]
    }


def judge(directory, options):
    from kb_agent.config import load_settings
    from kb_agent.llm.factory import create_gateway

    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    candidates, snapshot, inputs = frozen(options)
    if inputs != report["inputs"]:
        raise ValueError("INPUT_CHANGED")
    cases = {c["id"]: c for c in candidates["cases"]}
    gold = {e["id"]: e for e in candidates["evidence"]}
    locations = locations_of(snapshot)
    declared = unit_context.declarations(snapshot)
    settings = load_settings(Path(options["config"]))
    output = directory / "review.json"
    if output.exists():
        raise ValueError("REVIEW_EXISTS")
    gateway = RecordedGateway(create_gateway(settings), directory / "review-calls.json")
    slots, judgments = {}, []
    for row in report["rows"]:
        case = cases[row["case_id"]]
        turn = case["turns"][0]
        slots[row["key"]] = (case, turn, row["arm"])
        if row["state"] != "completed" or not row["answer"]:
            continue
        runs = {
            run_id: json.loads((directory / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
            for run_id in row["part_runs"]
        }
        units = unit_context.annotate(
            multi_agent_eval.units(turn, row["answer"], runs, gold, locations), declared
        )
        judgments += multi_agent_eval.judge(units, gateway, settings, key=row["key"])
        print(json.dumps(dict(stage="review", key=row["key"], units=len(units))), flush=True)
    result = dict(
        review_protocol=PROTOCOL_V4,
        rubric=RUBRIC_V4,
        judge=settings.model_alias,
        report_sha256=sha256_bytes((directory / "report.json").read_bytes()),
        judgments=judgments,
        calls=len(gateway.calls),
        **multi_agent_eval.summarize(slots, judgments, report["rows"]),
    )
    write_json(output, result)
    (directory / "summary.md").write_text(render(result), encoding="utf-8")
    return result


def render(result):
    def rate(numerator, denominator):
        return (
            f"{numerator}/{denominator}（{numerator / denominator * 100:.1f}%）"
            if denominator
            else "—"
        )

    out = [
        "# 多 Agent 对单 Agent（#45、#91）",
        "",
        f"评委 {result['judge']}，协议 {result['review_protocol']}。可核对通过只算评委判得出的轮次；"
        "相关率＝direct 的占比。中位数按每题每次运行算。",
        "",
        "| 臂 | 完成 | 实际拆分 | 可核对通过 | 答案相关率 | 调用中位 | token 中位 | 秒中位 | 检索次数中位 | 自拆目标中位 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, block in result["summary"].items():
        v, r = block["verifiable"], block["answer_relevance"]
        out.append(
            f"| {arm} | {block['completed']}/{block['turns']} | {block['split']} | "
            f"{rate(v['passed'], v['known'])} | {rate(r['direct'], r['known'])} | "
            f"{block['model_calls_median']} | {block['tokens_median']} | {block['seconds_median']} | "
            f"{block['searches_median']} | {block['targets_median']} |"
        )
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "judge"):
        command = sub.add_parser(name)
        command.add_argument("--snapshot", type=Path, required=True)
        command.add_argument(
            "--candidates", type=Path, default=ROOT / "eval" / "public_filings" / "candidates.json"
        )
        command.add_argument(
            "--freeze", type=Path, default=ROOT / "eval" / "public_filings" / "freeze.json"
        )
    sub.choices["run"].add_argument("--url", required=True)
    sub.choices["run"].add_argument("--data-dir", type=Path, required=True)
    sub.choices["run"].add_argument("--output", type=Path, required=True)
    sub.choices["run"].add_argument("--cases", nargs="*", default=None)
    sub.choices["run"].add_argument("--rounds", type=int, default=1)
    sub.choices["judge"].add_argument("directory", type=Path)
    sub.choices["judge"].add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    options = dict(
        snapshot=str(args.snapshot.absolute()),
        candidates=str(args.candidates.absolute()),
        freeze=str(args.freeze.absolute()),
    )
    if args.command == "run":
        if not 1 <= args.rounds <= 5:
            parser.error("--rounds is 1 to 5")
        options.update(
            url=args.url.rstrip("/"),
            data_dir=str(args.data_dir.absolute()),
            output=str(args.output.absolute()),
            cases=args.cases,
            rounds=args.rounds,
        )
        report = run(options)
        print(json.dumps(dict(execution=report["execution"], rows=len(report["rows"]))))
    else:
        options["config"] = str(args.config.absolute())
        result = judge(args.directory.absolute(), options)
        print(
            json.dumps(dict(calls=result["calls"], summary=result["summary"]), ensure_ascii=False)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
