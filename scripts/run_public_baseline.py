"""Run the frozen public filings question set against an existing library.

The generation model is whatever the library settings configure (an OpenAI-compatible
service, or a local llama-server address); this script never starts, downloads or stops
a model. Each run works on a private copy of the library under the main checkout's
``output/public-eval/``, records every model call and every retrieval observation, and
recomputes the mechanical metrics offline afterwards (``--metrics`` repeats only that).

Inputs are bound to ``eval/public_filings/freeze.json`` before the library is touched;
a candidate file, snapshot or source tree that changes during the run fails it.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation import business, public_filings  # noqa: E402
from kb_agent.evaluation.public_recording import EXECUTION, public_output  # noqa: E402
from kb_agent.evaluation.recording import write_json  # noqa: E402

PROGRESS = {"stage", "case", "strategy", "state", "phase", "step", "elapsed_ms", "error_code"}
ERRORS = {
    "OUTPUT_INVALID",
    "LIBRARY_COPY_FAILED",
    "MODEL_NOT_READY",
    "WARMUP_FAILED",
    "SOURCE_CHANGED",
    "INPUT_CHANGED",
    "CORPUS_CHANGED",
    "INDEX_CHANGED",
    "EVALUATION_RUN_INVALID",
    "EVALUATION_HISTORY_INVALID",
    "BUSINESS_EVALUATION_INVALID",
}


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def source_digest():
    sources = sorted((ROOT / "src" / "kb_agent").rglob("*.py")) + [Path(__file__).resolve()]
    return sha256_bytes(
        json.dumps(
            {str(p.relative_to(ROOT)): sha256_bytes(p.read_bytes()) for p in sources},
            sort_keys=True,
        ).encode()
    )


def load_inputs(options):
    """Frozen inputs are bound before the library or any model is touched."""
    candidate_bytes = Path(options["candidates"]).read_bytes()
    snapshot_bytes = Path(options["snapshot"]).read_bytes()
    candidates, snapshot = json.loads(candidate_bytes), json.loads(snapshot_bytes)
    freeze = json.loads(Path(options["freeze"]).read_text(encoding="utf-8"))
    inputs = public_filings.frozen_inputs(
        candidates, snapshot, freeze, sha256_bytes(candidate_bytes), sha256_bytes(snapshot_bytes)
    )
    chosen = business.selected(candidates, options["split"], options["cases"])
    return candidates, snapshot, inputs, chosen


def driver(directory, options):
    from urllib.parse import urlsplit

    from kb_agent.agents.loop import AgentLimits, PlannerLoop
    from kb_agent.agents.planner import (
        CATALOG_PROMPT,
        FINISH_PROMPT,
        NATIVE_BATCH_PROMPT,
        NATIVE_PARALLEL_CALLS,
        NATIVE_PROMPT,
        PLANNER_PROMPT,
        SKILL_PROMPT,
        planning_schema,
    )
    from kb_agent.agents.registry import BY_NAME, PROVIDED
    from kb_agent.agents.skills import load_skills
    from kb_agent.agents.tools import FinishAction, action_schema
    from kb_agent.asset_verification import checked_path
    from kb_agent.config import LocalSettings, load_settings, settings_text
    from kb_agent.evaluation.public_recording import observed_retrieval
    from kb_agent.evaluation.quality_execution import execute
    from kb_agent.evaluation.recording import RecordedGateway, RecordedPlanner
    from kb_agent.graph.tool import store_path as graph_store_path
    from kb_agent.grounding import support_check
    from kb_agent.llm.factory import create_gateway
    from kb_agent.management.library import LibraryService
    from kb_agent.mcp_catalog import CONTRACTS as CATALOG_CONTRACTS
    from kb_agent.qa.conversations import ConversationService
    from kb_agent.qa.library_access import LibraryAccess
    from kb_agent.qa.pipeline import QAPipeline
    from kb_agent.qa.tasks import QuestionTasks
    from kb_agent.retrieval import rewrite as rewrite_protocol
    from kb_agent.retrieval.library import require_current_corpus
    from kb_agent.retrieval.models import model_fingerprint, query_prompt
    from kb_agent.retrieval.runtime import RetrievalRuntime
    from kb_agent.retrieval_assets import RETRIEVAL_ASSETS
    from kb_agent.storage.catalog import Catalog
    from kb_agent.storage.qa_runs import RunStore

    def sha(value):
        return sha256_bytes(value.encode("utf-8"))

    directory = checked_path(directory)
    if directory.parent != checked_path(public_output()):
        raise ValueError("OUTPUT_INVALID")
    initial_source_digest = source_digest()
    candidates, snapshot, inputs, chosen = load_inputs(options)
    base = load_settings(Path(options["config"]))
    settings = LocalSettings(
        **(
            base.model_dump()
            | dict(data_dir=directory / "library", support_check=options["support_check"])
        )
    )
    (directory / "settings.toml").write_text(settings_text(settings), encoding="utf-8")
    report = dict(
        protocol=EXECUTION,
        synthetic_only=False,
        source_category="public",
        inputs=inputs,
        split=options["split"],
        strategies=options["strategies"],
        selected_case_ids=[case["id"] for _, case in chosen],
        evaluation_mode=dict(
            memory="isolated-case-conversation" if options["history"] else business.NO_MEMORY,
            network="disabled",
        ),
        order="alternating within question, question order frozen",
        rounds=1,
        cases=[],
        cleanup={},
        semantic_review="pending",
        human_acceptance="pending",
    )
    write_json(directory / "report.json", report)
    write_json(directory / "public-manifest.json", report)
    worker = tasks = library = observation = None

    def progress(stage, **metadata):
        write_json(directory / "progress.json", dict(stage=stage, **metadata))

    try:
        # A private copy keeps the frozen library unchanged and conversations isolated per run.
        progress("copying_library")
        try:
            # Transient staging directories and per-process lock files never belong to a copy.
            shutil.copytree(
                checked_path(base.data_dir),
                settings.data_dir,
                ignore=shutil.ignore_patterns("import-staging", "library-staging", "*.lock"),
            )
            with Catalog(settings.data_dir) as catalog:
                repository = catalog.snapshot()
                distractors = options.get("distractors", False)
                mapping = business.RecordMap(
                    snapshot, repository.records(), distractors=distractors
                )
                report["library"] = dict(
                    corpus_id=repository.corpus_id,
                    documents=len(snapshot["documents"]),
                    records=len(repository.records()),
                    chunks=len(repository.chunks()),
                )
                if distractors:
                    # #85: files outside the snapshot; recorded (keys and file names, no text)
                    # so offline metrics and judging recognise evidence drawn from them.
                    report["library"].update(
                        distractor_documents=len(set(mapping.distractors.values())),
                        distractor_records=len(mapping.distractors),
                    )
                    report["distractor_records"] = mapping.distractor_manifest()
            business.BusinessSources(mapping, candidates["evidence"])
        except (OSError, ValueError) as exc:
            raise ValueError("LIBRARY_COPY_FAILED") from exc
        report["source_records"] = mapping.manifest()
        progress("checking_model")
        gateway = create_gateway(settings)
        deadline = time.monotonic() + 60
        while not gateway.ready():
            if time.monotonic() >= deadline:
                raise ValueError("MODEL_NOT_READY")
            time.sleep(1)
        progress("loading_worker")
        gateway = RecordedGateway(
            gateway,
            directory / "model-calls.json",
            planning_directory=directory / "planning-inputs",
        )
        report["planning_inputs"] = dict(
            protocol="quality-planning-input-v1",
            scope="final planner payload after aliases and memory selection",
            directory="planning-inputs",
            binding="calls[].planning_input; attempted/returned remain in the call receipt",
        )
        observation = observed_retrieval(directory / "retrieval-observations")
        observation.__enter__()
        worker = RetrievalRuntime(settings, corpus="library", timeout_seconds=180)
        worker.start()
        activity = threading.Lock()
        store = RunStore(settings.data_dir / "app-runs")
        pipeline = QAPipeline(
            worker,
            gateway,
            store,
            settings,
            activity_lock=activity,
            corpus="library",
            library_access=LibraryAccess(settings),
            agent=PlannerLoop(
                RecordedPlanner(settings, gateway=gateway),
                limits=AgentLimits.from_settings(settings),
            ),
        )
        tasks = QuestionTasks(pipeline)
        library = LibraryService(settings)
        library.bind(activity, worker)
        library._run_store = store
        library.initialize()
        library._available()
        pipeline.conversations = ConversationService(pipeline, library)
        report["identity"] = dict(
            llm_provider=settings.llm_provider,
            llm_base_url=settings.llm_base_url,
            model_alias=settings.model_alias,
            llm_thinking=settings.llm_thinking,
            llm_response_format=settings.llm_response_format,
            llm_action_mode=settings.llm_action_mode,
            context_tokens=settings.context_tokens,
            max_output_tokens=settings.max_output_tokens,
            embedding_model=settings.embedding_model,
            rerank_enabled=settings.rerank_enabled,
            reranker_device=settings.reranker_device,
            dense_search=settings.dense_search,
            keyword_fusion=settings.keyword_fusion,
            query_case=settings.query_case,
            query_split=settings.query_split,
            retrieval_filter=settings.retrieval_filter,
            query_rewrite=settings.query_rewrite,
            answer_evidence_limit=settings.answer_evidence_limit,
            instruction_marks=settings.instruction_marks,
            query_rewrite_prompt_sha256=sha(rewrite_protocol.PROMPT),
            retrieval_profile=settings.retrieval_profile,
            support_check=settings.support_check,
            support_version=support_check.VERSION,
            support_prompt_sha256=sha(support_check.PROMPT),
            planner=vars(AgentLimits.from_settings(settings)),
            question_seconds=600,
            embedding_fingerprint=model_fingerprint(
                settings, query_prompt(settings.embedding_model)
            ),
            retrieval_assets_sha256=sha256_bytes(
                json.dumps(RETRIEVAL_ASSETS, sort_keys=True).encode()
            ),
            planner_prompt_sha256=sha(PLANNER_PROMPT),
            finish_prompt_sha256=sha(FINISH_PROMPT),
            finish_schema_sha256=sha256_bytes(
                json.dumps(
                    planning_schema(FinishAction.model_json_schema()), sort_keys=True
                ).encode()
            ),
            planner_schema_sha256=sha256_bytes(
                json.dumps(
                    planning_schema(
                        action_schema(
                            settings.agent_calculator == "on",
                            settings.agent_skills == "on",
                            settings.agent_mcp_catalog == "on",
                            tuple(
                                name
                                for name in PROVIDED
                                if getattr(settings, BY_NAME[name].option) == "on"
                            ),
                        )
                    ),
                    sort_keys=True,
                ).encode()
            ),
            agent_calculator=settings.agent_calculator,
            # #40: native function calls add their own prompt prefixes and batch limit.
            **(
                dict(
                    native_prompt_sha256=sha(NATIVE_PROMPT),
                    native_batch_prompt_sha256=sha(NATIVE_BATCH_PROMPT),
                    native_parallel_calls=NATIVE_PARALLEL_CALLS,
                )
                if settings.llm_action_mode == "tools"
                else {}
            ),
            # #43: which instruction skills the planner could load, by content hash.
            **(
                dict(
                    agent_skills=settings.agent_skills,
                    skills={skill.name: skill.sha256 for skill in load_skills()},
                    skill_prompt_sha256=sha(SKILL_PROMPT),
                )
                if settings.agent_skills == "on"
                else {}
            ),
            # #41: the catalog MCP tool and its pinned contract.
            **(
                dict(
                    agent_mcp_catalog=settings.agent_mcp_catalog,
                    catalog_prompt_sha256=sha(CATALOG_PROMPT),
                    catalog_contract_sha256=sha256_bytes(
                        json.dumps(CATALOG_CONTRACTS, sort_keys=True).encode()
                    ),
                )
                if settings.agent_mcp_catalog == "on"
                else {}
            ),
            # #42: the conversation history's token budget.
            **(
                dict(history_token_budget=settings.history_token_budget)
                if settings.history_token_budget
                else {}
            ),
            # #92, #95: the relation lookup, its prompt and the store it reads (by content).
            **(
                dict(
                    agent_relation_lookup=settings.agent_relation_lookup,
                    relation_prompt_sha256=sha(BY_NAME["relation_lookup"].prompt),
                    relation_store_sha256=(
                        sha256_bytes(relation_store.read_bytes())
                        if (relation_store := graph_store_path(settings)).is_file()
                        else None
                    ),
                )
                if settings.agent_relation_lookup == "on"
                else {}
            ),
            # #98: a hosted reranker's model and provider (the local one is in the assets).
            **(
                dict(
                    reranker_backend="api",
                    reranker_api_model=settings.reranker_api_model,
                    reranker_api_host=urlsplit(settings.reranker_api_base_url).hostname,
                )
                if settings.reranker_backend == "api"
                else {}
            ),
            # #64: the finish coverage check (years and companies the question names).
            **(
                dict(agent_finish_check=settings.agent_finish_check)
                if settings.agent_finish_check == "on"
                else {}
            ),
            # #91 follow-up: the filter of the agent's own searches, and the filing search.
            **(
                dict(agent_search_filter=settings.agent_search_filter)
                if settings.agent_search_filter != "off"
                else {}
            ),
            **(
                dict(agent_filing_search=settings.agent_filing_search)
                if settings.agent_filing_search == "on"
                else {}
            ),
            **(dict(agent_top_up=settings.agent_top_up) if settings.agent_top_up == "on" else {}),
            **(
                dict(agent_checklist=settings.agent_checklist)
                if settings.agent_checklist == "on"
                else {}
            ),
            planner_handles="request-local-aliases-v1",
            finish_decisions="evidence-sufficiency-v1",
            source_sha256=initial_source_digest,
            git_head=options.get("git_head"),
            git_dirty=options.get("git_dirty"),
        )
        write_json(directory / "public-manifest.json", report)
        # Warm index, reranker and the model once with a self-authored question; not scored.
        progress("warming")
        warm = tasks.submit("请说明资料中是否有关于暖机测试编号 WARM-0 的规定。", "fixed")
        while tasks.read(warm["task_id"], result=False)["state"] not in {
            "completed",
            "failed",
            "cancelled",
        }:
            time.sleep(0.2)
        report["warmup"] = tasks.read(warm["task_id"], result=False)
        if report["warmup"]["state"] != "completed":
            raise ValueError("WARMUP_FAILED")

        def check():
            if source_digest() != initial_source_digest:
                raise ValueError("SOURCE_CHANGED")
            if (
                sha256_bytes(Path(options["candidates"]).read_bytes())
                != inputs["candidates_file_sha256"]
            ):
                raise ValueError("INPUT_CHANGED")
            require_current_corpus(settings, report["library"]["corpus_id"])

        execute(
            directory=directory,
            data=candidates,
            chosen=chosen,
            strategies=report["strategies"],
            tasks=tasks,
            gateway=gateway,
            report=report,
            progress=progress,
            check=check,
            title="Public filings evaluation",
            history=options["history"],
        )
        check()
        report["frozen_identity_check"] = "passed"
        report["execution"] = "completed"
        progress("completed")
    except Exception as exc:
        report["exception_type"] = type(exc).__name__
        if isinstance(exc, OSError):
            report["os_error_code"] = exc.winerror if os.name == "nt" else exc.errno
        report["execution"] = "failed"
        report["error_code"] = getattr(
            exc, "code", str(exc) if str(exc) in ERRORS else "PUBLIC_RUN_FAILED"
        )
        progress("failed", error_code=report["error_code"])
    finally:
        if tasks is not None:
            tasks.stop()
        cleanup = report["cleanup"]
        for name, operation in (
            ("worker", lambda: worker.close() if worker else None),
            ("tasks", lambda: tasks.close() if tasks else None),
            ("library", lambda: library.close() if library else None),
        ):
            try:
                operation()
                cleanup[name] = "stopped"
            except Exception:
                cleanup[name] = "unconfirmed"
        if observation is not None:
            observation.__exit__(None, None, None)
        report["owner_cleanup"] = (
            "stopped" if all(v == "stopped" for v in cleanup.values()) else "unconfirmed"
        )
        write_json(directory / "report.json", report)
    return (
        0 if report.get("execution") == "completed" and report["owner_cleanup"] == "stopped" else 1
    )


def model_usage(directory):
    """Token totals over every recorded call; provider-reported counts only."""
    rows = json.loads((directory / "model-calls.json").read_text(encoding="utf-8"))
    rows = rows if isinstance(rows, list) else rows.get("calls", [])
    totals = dict(calls=len(rows), reported=0, input_tokens=0, output_tokens=0)
    for row in rows:
        usage = row.get("usage") or {}
        if usage.get("status") == "reported":
            totals["reported"] += 1
            totals["input_tokens"] += usage["input_tokens"]
            totals["output_tokens"] += usage["output_tokens"]
    return totals


def metrics(directory, options):
    """Offline recomputation; prints numbers only, never questions, answers or quotes."""
    raw = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    candidates, snapshot, inputs, _ = load_inputs(
        options | dict(split=raw["split"], cases=raw["selected_case_ids"])
    )
    business.require({k: raw["inputs"].get(k) for k in inputs} == inputs)
    result = business.report(raw, candidates, snapshot)
    result["model_usage"] = (
        model_usage(directory) if (directory / "model-calls.json").is_file() else None
    )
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
            point_recall5=effect["point_recall5"]["value"],
            point_recall20=effect["point_recall20"]["value"],
            point_mrr5=effect["point_mrr5"]["value"],
            point_mrr20=effect["point_mrr20"]["value"],
            recall_observed=effect["point_recall5"]["observed"],
            p50_ms=efficiency["latency_ms"]["p50"],
            p95_ms=efficiency["latency_ms"]["p95"],
            by_type={k: v["status"]["value"] for k, v in block["by_type"].items()},
        )
    return dict(
        execution_complete=result["execution_complete"],
        support_check=result["support_check"],
        model_usage=result["model_usage"],
        summary=summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the questions (model calls)")
    parser.add_argument(
        "--metrics", type=Path, help="Recompute metrics for one finished run directory; no models"
    )
    parser.add_argument("--config", type=Path, help="Settings of the existing evaluation library")
    parser.add_argument(
        "--candidates", type=Path, default=ROOT / "eval" / "public_filings" / "candidates.json"
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--freeze", type=Path, default=ROOT / "eval" / "public_filings" / "freeze.json"
    )
    parser.add_argument("--split", choices=("regression", "holdout"), default="regression")
    parser.add_argument("--strategies", nargs="+", choices=("fixed", "agent"))
    parser.add_argument("--support-check", choices=("on", "off"))
    parser.add_argument("--cases", nargs="+", help="Subset of frozen case IDs; default: the split")
    parser.add_argument(
        "--distractors",
        action="store_true",
        help="The library also holds files outside the snapshot (#85); they never count as gold",
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="No-memory baseline (#10): send every turn of a multi-turn case alone",
    )
    args = parser.parse_args()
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
    options.update(
        config=str(args.config.absolute()),
        support_check=args.support_check == "on",
        distractors=args.distractors,
        history=not args.no_history,
    )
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
                    model_called=False,
                )
            )
        )
        return 0
    options.update(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        git_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
    )
    arm = "support-on" if options["support_check"] else "support-off"
    directory = public_output() / "-".join(
        (
            "baseline",
            datetime.now(UTC).strftime("%Y%m%d-%H%M%S"),
            uuid4().hex[:8],
            options["split"],
            arm,
            *(() if options["history"] else ("no-history",)),
        )
    )
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "options.json", options)
    stop = threading.Event()

    def notices():
        while not stop.wait(20):
            try:
                current = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
                print(json.dumps({k: v for k, v in current.items() if k in PROGRESS}), flush=True)
            except (OSError, ValueError):
                print("Preparing public baseline.", flush=True)

    reporter = threading.Thread(target=notices, daemon=True)
    reporter.start()
    try:
        code = driver(directory, options)
    finally:
        stop.set()
        reporter.join(timeout=1)
    summary = None
    try:
        summary = metrics(directory, options)
    except Exception:
        summary = dict(metrics="failed")
    print(json.dumps(dict(exit_code=code, output=str(directory), metrics=summary)), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
