"""Run frozen public cases over direct gRPC and the Go gateway on the same engine.

The job directory contains prepare_k8_pairs manifests, a previously verified library,
the deployed engine's TOML, and its observations. Local checkpoints contain public
answers for reconstructing each independent conversation and must stay outside Git.
An interrupted paid Answer is never silently reissued. Stop safely between turns by
creating the file PAUSE in the job directory.
"""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from k8_engine_receipt import collect_row
from k8_pair_transport import Direct, Gateway, next_history
from serve_k8_pairs import GenerationBudget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.config import load_settings  # noqa: E402
from kb_agent.evaluation.recording import write_json  # noqa: E402


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exclusive(path, value):
    with path.open("x", encoding="utf8") as out:
        json.dump(value, out, ensure_ascii=False)
        out.flush()
        os.fsync(out.fileno())


class Paused(Exception):
    """An earlier call needs reconciliation, or the caller requested a pause."""


def check_budget(job, output_cap):
    path = job / "observations/generation.sqlite3"
    if not path.is_file():
        raise Paused("Missing generation budget")
    with sqlite3.connect(path) as db:
        # Earlier live jobs enforce the same cap inside the engine. Reconciliation
        # of a received wire response never needs a new generation reservation.
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='policy'"
        ).fetchone():
            return
        limit, stopped = db.execute("SELECT limit_micro_cny,reconciliation FROM policy").fetchone()
        total = db.execute("SELECT COALESCE(SUM(amount),0) FROM calls").fetchone()[0]
    if stopped or total + GenerationBudget.ceiling(output_cap) > limit:
        raise Paused("Reached the generation allocation")


def execute_suite(
    job, suite, candidates, settings, direct, gateway, engine_commit, arms, limit_cases=None
):
    plan_path = job / (suite + ".json")
    plan = read(plan_path)
    if plan["suite"] != suite or plan["inputs"]["candidates_file_sha256"] != sha(
        candidates.read_bytes()
    ):
        raise ValueError("Plan binding failed")
    question_cases = {c["id"]: c for c in read(candidates)["cases"]}
    base = dict(
        schema="knowtrace-k8-path-v1",
        plan_sha256=sha(plan_path.read_bytes()),
        engine_commit=engine_commit,
        engine_config_sha256=sha((job / "engine.toml").read_bytes()),
        corpus_sha256=read(job / "library-preflight.json")["corpus_id"].removeprefix("corpus_"),
        workspace_id=settings.grpc_workspace_id,
        knowledge_base_id=settings.grpc_knowledge_base_id,
        judge_model=None,
        judge_protocol_sha256=None,
    )
    work = job / ("runs-" + suite)
    work.mkdir(exist_ok=True)
    binding = work / "binding.json"
    if not binding.exists():
        exclusive(binding, base)
    elif read(binding) != base:
        raise Paused("Existing receipts belong to a different plan, configuration or engine")
    rows = {arm: [] for arm in arms}

    def export():
        for arm in arms:
            write_json(
                job / (suite + "-" + arm + ".json"),
                base | dict(path="gateway" if arm == "gateway" else "direct", rows=rows[arm]),
            )

    for case_number, case in enumerate(plan["cases"]):
        if limit_cases is not None and case_number >= limit_cases:
            break
        case_id = case["case_id"]
        case_dir = work / case_id
        case_dir.mkdir(exist_ok=True)
        previous = {arm: [] for arm in arms}
        questions = {t["id"]: t["question"] for t in question_cases[case_id]["turns"]}
        for turn_number, turn in enumerate(case["turns"]):
            tid = turn["turn_id"]
            question = questions[tid]
            if sha(question.encode()) != turn["question_sha256"]:
                raise ValueError("Frozen question mismatch")
            rotation = (case_number + turn_number) % len(arms)
            for arm in arms[rotation:] + arms[:rotation]:
                prefix = case_dir / (arm + "-" + tid)
                final = prefix.with_suffix(".json")
                if final.exists():
                    saved = read(final)
                else:
                    sent = prefix.with_suffix(".sent")
                    transport_path = prefix.with_suffix(".transport")
                    if not transport_path.exists():
                        if (job / "PAUSE").exists():
                            raise Paused("Pause requested")
                        if sent.exists():
                            raise Paused(
                                "Unresolved Answer intent: " + prefix.name + " in " + case_id
                            )
                        check_budget(
                            job, max(settings.max_output_tokens, settings.repair_max_tokens)
                        )
                        conv = None
                        if arm == "gateway":
                            conv_file = case_dir / "gateway-conversation.json"
                            if not conv_file.exists():
                                conv = gateway.create_conversation("K8 " + suite + " " + case_id)
                                exclusive(conv_file, conv)
                            conv = read(conv_file)
                        intent = dict(arm=arm, case_id=case_id, turn_id=tid, conversation_id=conv)
                        ids = {}
                        if arm != "gateway":
                            ids = dict(request_id=uuid4().hex, trace_id=uuid4().hex)
                        exclusive(sent, intent | ids)
                        if arm == "gateway":
                            result = gateway.answer(conv, question)
                        else:
                            result = direct.answer(
                                question, history=next_history(previous[arm]), **ids
                            )
                        exclusive(transport_path, result)
                    wire = read(transport_path)
                    if not wire.get("ok"):
                        raise Paused(
                            "Transport failed for "
                            + case_id
                            + "/"
                            + arm
                            + "/"
                            + tid
                            + " ("
                            + str(wire.get("error", "unknown"))
                            + ")"
                        )
                    row = collect_row(
                        job=job,
                        workspace=settings.grpc_workspace_id,
                        kb=settings.grpc_knowledge_base_id,
                        case_id=case_id,
                        turn_id=tid,
                        question=question,
                        request_id=wire["request_id"],
                        answer_elapsed_ns=wire["answer_elapsed_ns"],
                        wire=wire,
                    )
                    saved = {"row": row, "assistant_text": wire["assistant_text"]}
                    exclusive(final, saved)
                rows[arm].append(saved["row"])
                previous[arm].append(
                    (question, saved["assistant_text"], saved["row"]["request_id"])
                )
        export()
        print(suite, case_number + 1, "/", len(plan["cases"]), flush=True)
    export()


def direct_endpoint(job, settings, target, config_path):
    """Bind an alternate local listener to the same evaluation settings."""
    default = f"127.0.0.1:{settings.grpc_port}"
    target = target or default
    if config_path is None:
        config_path = job / ("engine.toml" if target == default else "reference-engine.toml")
    deployed = load_settings(config_path)
    if (
        deployed.grpc_host != "127.0.0.1"
        or target != f"127.0.0.1:{deployed.grpc_port}"
        or deployed.model_dump(exclude={"grpc_port"}) != settings.model_dump(exclude={"grpc_port"})
    ):
        raise ValueError("Direct listener and job must use identical settings except for the port")
    binding = {
        "target": target,
        "engine_config_sha256": sha((job / "engine.toml").read_bytes()),
        "deployed_config_sha256": sha(config_path.read_bytes()),
    }
    path = job / f"direct-runtime-{deployed.grpc_port}.json"
    if path.exists():
        if read(path) != binding:
            raise ValueError("Direct listener configuration changed across resume")
    else:
        exclusive(path, binding)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument(
        "--candidates", type=Path, default=ROOT / "eval/public_filings/v1.5/candidates.json"
    )
    parser.add_argument("--suite", choices=["main", "variants", "both"], default="both")
    parser.add_argument("--phase", choices=["all", "reference", "paired"], default="all")
    parser.add_argument(
        "--direct-target", help="TLS address for the direct arm, defaults to the job configuration"
    )
    parser.add_argument(
        "--direct-engine-config",
        type=Path,
        help="TOML of the direct engine; an alternate port defaults to the job's reference-engine.toml",
    )
    parser.add_argument("--limit-cases", type=int)
    args = parser.parse_args()
    job = args.job.resolve()
    settings = load_settings(job / "engine.toml")
    version_file = job / "engine-version.json"
    if not version_file.exists():
        exclusive(
            version_file,
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        )
    commit = read(version_file)
    subprocess.run(
        ["git", "diff", "--exit-code", "--quiet", commit, "--", "src", "proto"],
        cwd=ROOT,
        check=True,
    )
    direct = Direct(
        direct_endpoint(job, settings, args.direct_target, args.direct_engine_config),
        settings.grpc_tls_cert_file,
        os.environ["KNOWTRACE_ENGINE_TOKEN"],
        settings.grpc_workspace_id,
        settings.grpc_knowledge_base_id,
        timeout=180,
    )
    arms = {
        "all": ["direct", "gateway", "direct-repeat"],
        "reference": ["direct-repeat"],
        "paired": ["direct", "gateway"],
    }[args.phase]
    gateway = None
    if "gateway" in arms:
        gateway = Gateway(
            os.environ["K8_HTTP_BASE"].rstrip("/").removesuffix("/api/v1"),
            os.environ["K8_HTTP_TOKEN"],
            os.environ["K8_HTTP_WS"],
            os.environ["K8_HTTP_KB"],
            timeout=180,
        )
    try:
        for suite in ["main", "variants"] if args.suite == "both" else [args.suite]:
            execute_suite(
                job,
                suite,
                args.candidates,
                settings,
                direct,
                gateway,
                commit,
                arms,
                args.limit_cases,
            )
    except Paused as exc:
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        direct.close()
        if gateway is not None:
            gateway.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
