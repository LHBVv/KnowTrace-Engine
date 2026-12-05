"""Run frozen turns through the existing tasks/conversation lifecycle, once each."""

import json
import time

from kb_agent.evaluation.common import digest
from kb_agent.evaluation.recording import write_json


def readback(detail, expected, generation_calls):
    rows = [
        dict(
            run_id=item["run_id"],
            error_code=item.get("error_code"),
            result_sha256=digest(item.get("result")),
        )
        for item in detail["turns"]
    ]
    return dict(
        conversation_id=detail["conversation_id"],
        turns=rows,
        generation_calls=generation_calls,
        valid=generation_calls == 0
        and len(rows) == len(expected)
        and {item["run_id"]: item["result_sha256"] for item in rows} == expected
        and all(item["error_code"] is None for item in rows),
    )


def execute(
    *,
    directory,
    data,
    chosen,
    strategies,
    tasks,
    gateway,
    report,
    progress,
    check,
    title="Synthetic evaluation",
    history=True,
):
    """``history=False`` is the no-memory baseline (#10): every turn goes alone, so a
    follow-up is asked exactly as written and a failed turn does not stop the next one."""
    pipeline = tasks.pipeline
    for index, case in chosen:
        order = ("fixed", "agent") if index % 2 == 0 else ("agent", "fixed")
        for strategy in order:
            if strategy not in strategies:
                continue
            conversation = None
            if case["kind"] == "multi" and history:
                conversation = pipeline.conversations.create(title=title)["conversation_id"]
            dependency_failed = False
            completed = {}
            for turn in case["turns"]:
                check()
                key = f"{case['id']}/{turn['id']}/{strategy}"
                row = dict(
                    case_id=case["id"],
                    turn_id=turn["id"],
                    strategy=strategy,
                    key=key,
                    state="not_run",
                    reason="previous_turn_failed",
                    calls=[],
                    run=None,
                    retrieval_observation=None,
                    wall_ms=None,
                    requires_restart=False,
                )
                if dependency_failed:
                    report["cases"].append(row)
                    write_json(directory / "report.json", report)
                    continue
                gateway.key = key
                started = time.monotonic()
                active = tasks.submit(turn["question"], strategy, conversation_id=conversation)
                active = tasks.read(active["task_id"], result=False)
                while active["state"] not in {"completed", "failed", "cancelled"}:
                    active = tasks.read(active["task_id"], result=False)
                    progress(
                        "question",
                        case=case["id"],
                        strategy=strategy,
                        state=active["state"],
                        phase=active["stage"],
                        step=active["step"],
                        elapsed_ms=active["elapsed_ms"],
                    )
                    time.sleep(0.1)
                row.update(
                    state=active["state"],
                    reason=active.get("error_code"),
                    request_id=active["task_id"],
                    requires_restart=active["requires_restart"],
                    wall_ms=round((time.monotonic() - started) * 1000, 3),
                )
                # Preserve failures before reading optional artifacts; never rerun a failed turn.
                report["cases"].append(row)
                try:
                    stored = pipeline.store.load(active["task_id"])
                    row["run"] = stored
                    if (
                        stored.get("request_id") != active["task_id"]
                        or stored.get("question") != turn["question"]
                    ):
                        raise ValueError("EVALUATION_RUN_INVALID")
                    if stored.get("corpus_id") not in (None, report["library"]["corpus_id"]):
                        raise ValueError("CORPUS_CHANGED")
                    info = stored.get("agent_retrieval") or stored.get("retrieval")
                    if (
                        info is not None
                        and info.get("index") != report["identity"]["embedding_fingerprint"]
                    ):
                        raise ValueError("INDEX_CHANGED")
                    if stored.get("retrieval") is not None:
                        path = (
                            directory / "retrieval-observations" / (stored["snapshot_id"] + ".json")
                        )
                        row["retrieval_observation"] = json.loads(path.read_text(encoding="utf-8"))
                    if active["state"] == "completed":
                        row["result"] = tasks.read(active["task_id"])["result"]
                        if conversation:
                            completed[active["task_id"]] = digest(row["result"])
                            before = len(gateway.calls)
                            detail = pipeline.conversations.detail(conversation)
                            row["conversation_readback"] = readback(
                                detail,
                                completed,
                                len(gateway.calls) - before,
                            )
                            if (
                                detail["conversation_id"] != conversation
                                or not row["conversation_readback"]["valid"]
                            ):
                                raise ValueError("EVALUATION_HISTORY_INVALID")
                finally:
                    row["calls"] = gateway.rows(key)
                    row["calls_complete"] = not gateway.write_failed
                    budget = tasks._get(active["task_id"]).planning_budget
                    row["planning_steps"] = budget.steps if budget is not None else 0
                    row["run_sha256"] = digest(row["run"])
                    write_json(directory / "report.json", report)
                if gateway.write_failed or active["requires_restart"] or not pipeline.worker.ready:
                    raise ValueError("RESOURCE_RECOVERY_REQUIRED")
                dependency_failed = bool(conversation) and active["state"] != "completed"
