"""Bind one successful fixed Answer to its locally observed request, retrieval and evidence.

Used by the K8 batch runner for both transports after successful wire EOF. No network,
model or re-retrieval. Input files contain source/model text; returned rows contain only
identifiers, counts, hashes and the timing measured by the caller.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from google.protobuf.json_format import MessageToDict, ParseDict, ParseError
from k8_pair_transport import next_history

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.evaluation.common import digest, read_json  # noqa: E402
from kb_agent.evaluation.recording import write_json  # noqa: E402
from kb_agent.grounding.grounded_answer import catalog_digest, make_catalog  # noqa: E402
from kb_agent.grpc_service import runs  # noqa: E402
from kb_agent.grpc_service.answer import REQUEST_ID, run_key  # noqa: E402
from kb_agent.grpc_service.imports import ImportQueue  # noqa: E402
from kb_agent.storage.qa_runs import MAX_RUN_BYTES, RunStore  # noqa: E402
from knowtrace.engine.v1 import engine_pb2 as pb  # noqa: E402

SHA = re.compile(r"[0-9a-f]{64}")
WIRE_FIELDS = ("wire_result_sha256", "wire_model_usage_sha256", "wire_receipt_sha256")


def require(condition, code):
    if not condition:
        raise ValueError(code)


def text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def fields(message):
    return MessageToDict(message, preserving_proto_field_name=True, use_integers_for_enums=True)


def bind_wire(record, wire, *, request_id, answer_elapsed_ns):
    """Bind the received Done to this exact persisted run, with no text in the returned proof."""
    require(
        type(wire) is dict
        and wire.get("ok") is True
        and wire.get("request_id") == request_id == record.request_id
        and type(wire.get("answer_elapsed_ns")) is int
        and wire["answer_elapsed_ns"] == answer_elapsed_ns,
        "WIRE_RECEIPT_UNBOUND",
    )
    try:
        require(type(wire.get("answer")) is dict, "WIRE_RESULT_MISSING")
        result = ParseDict(wire["answer"], pb.AnswerResult())
        require(type(wire.get("model_usage")) is list, "WIRE_USAGE_MISSING")
        usages = [ParseDict(item, pb.ModelUsage()) for item in wire["model_usage"]]
    except (ParseError, TypeError, AttributeError, ValueError):
        raise ValueError("WIRE_PROTOJSON_INVALID") from None
    require(result == record.result, "WIRE_RESULT_MISMATCH")
    require(usages == [call.usage for call in record.model_calls], "WIRE_USAGE_MISMATCH")
    assistant = "\n".join([c.text for c in result.claims] + list(result.missing_info))
    require(wire.get("assistant_text") == assistant, "WIRE_ASSISTANT_TEXT_MISMATCH")
    require(
        type(wire.get("citation_count")) is int and wire["citation_count"] == len(result.citations),
        "WIRE_CITATION_COUNT_MISMATCH",
    )
    return {
        "wire_result_sha256": digest(fields(result)),
        "wire_model_usage_sha256": digest([fields(item) for item in usages]),
        "wire_receipt_sha256": digest(wire),
    }


def observation(path, missing):
    try:
        return read_json(path, None, maximum_bytes=4 * 1024 * 1024)
    except FileNotFoundError:
        raise ValueError(missing) from None


def source_position(meta, documents):
    require(
        isinstance(meta.get("source_id"), str)
        and meta["source_id"]
        and isinstance(meta.get("location"), str)
        and meta["location"]
        and type(meta.get("chunk")) is int
        and meta["chunk"] >= 0,
        "INVALID_RETRIEVAL_POSITION",
    )
    # This exact triple is the retrieval service's index into the frozen library's chunks.
    return {
        "document_id": documents.get(meta["source_id"], meta["source_id"]),
        **{
            k: meta[k]
            for k in ("source_id", "source", "location", "chunk", "page", "worksheet", "cell_range")
            if k in meta
        },
    }


def ranked_identity(hit, documents):
    require(isinstance(hit.get("text"), str) and hit["text"].strip(), "EMPTY_RETRIEVAL_HIT")
    return {
        "source": source_position(hit["metadata"], documents),
        "equivalent_sources": [source_position(s, documents) for s in hit["equivalent_sources"]],
        "scope": hit["evidence_scope"],
        "text_sha256": text_hash(hit["text"]),
    }


def frozen_fingerprint(record):
    """Same ordered [stage, Evidence ProtoJSON[]] digest as #126, excluding call IDs."""
    entries, calls, ordered = {}, set(), []
    generation = None
    for call in record.model_calls:
        require(
            call.call_id and call.call_id == call.usage.call_id and call.call_id not in calls,
            "INVALID_MODEL_CALL_ID",
        )
        calls.add(call.call_id)
        require(call.evidence_captured, "SENT_EVIDENCE_UNAVAILABLE")
        values = []
        for segment in call.sent_evidence:
            key = (call.call_id, segment.evidence_id)
            require(segment.evidence_id and key not in entries, "INVALID_SENT_EVIDENCE_ID")
            entries[key] = segment
            values.append(
                MessageToDict(
                    segment, preserving_proto_field_name=True, use_integers_for_enums=True
                )
            )
        ordered.append([call.stage, values])
        if call.stage == "generation":
            generation = call.call_id
    citations = record.result.citations
    cited = {c.evidence_id for c in citations}
    require(len(cited) == len(citations) and "" not in cited, "INVALID_CITATION_ID")
    claims = record.result.claims
    if record.result.status == pb.ANSWER_STATUS_SUPPORTED:
        require(claims, "SUPPORTED_WITHOUT_CLAIMS")
    else:
        require(
            record.result.status == pb.ANSWER_STATUS_INSUFFICIENT
            and not claims
            and record.result.missing_info,
            "INVALID_INSUFFICIENT_RESULT",
        )
    for claim in claims:
        require(
            claim.text.strip()
            and claim.evidence_ids
            and len(set(claim.evidence_ids)) == len(claim.evidence_ids),
            "INVALID_CLAIM",
        )
    require(cited == {ref for c in claims for ref in c.evidence_ids}, "UNBOUND_CLAIM")
    for citation in citations:
        segment = entries.get((citation.model_call_id, citation.sent_evidence_id))
        require(
            segment is not None
            and citation.model_call_id == generation
            and citation.sent_evidence_id == citation.evidence_id
            and citation.quote
            and segment.text == citation.quote
            and citation.source == segment.source
            and citation.document_id
            and citation.document_id == segment.source.document_id
            and citation.chunk_id == segment.chunk_id
            and citation.HasField("anchor")
            and segment.HasField("anchor")
            and citation.anchor == segment.anchor,
            "CITATION_BACKING_MISMATCH",
        )
    return digest(ordered)


def collect_row(
    *, job, workspace, kb, case_id, turn_id, question, request_id, answer_elapsed_ns, wire
):
    require(
        REQUEST_ID.fullmatch(request_id)
        and type(answer_elapsed_ns) is int
        and answer_elapsed_ns > 0,
        "INVALID_ANSWER_ID_OR_DURATION",
    )
    job = Path(job)
    observations = job / "observations"
    library = job / "library"
    key = run_key(workspace, request_id)
    binding_file = text_hash(workspace + "\n" + request_id)
    captured, request_sha = observation(
        observations / (binding_file + ".json"), "REQUEST_OBSERVATION_MISSING"
    )
    question_sha = text_hash(question)
    require(
        captured["request_id"] == request_id
        and captured["question_sha256"] == question_sha
        and captured["workspace_id"] == workspace
        and captured["knowledge_base_ids"] == [kb],
        "REQUEST_OBSERVATION_MISMATCH",
    )
    history = captured["history"]
    require(type(history) is list and len(history) % 2 == 0, "INVALID_HISTORY_OBSERVATION")
    for index, turn in enumerate(history):
        expected_role = "ROLE_ASSISTANT" if index % 2 else "ROLE_USER"
        require(
            set(turn) == {"role", "content_sha256", "request_id"}
            and turn["role"] == expected_role
            and SHA.fullmatch(turn["content_sha256"])
            and (
                REQUEST_ID.fullmatch(turn["request_id"]) if index % 2 else turn["request_id"] == ""
            ),
            "INVALID_HISTORY_OBSERVATION",
        )
    store = RunStore(library / "app-runs")
    run = store.load(key)
    stored, raw_sha = read_json(
        store.directory / (key + ".json"), None, maximum_bytes=MAX_RUN_BYTES
    )
    require(stored == run and not store.is_deleted(key), "RUN_CHANGED")
    binding = run["engine_request"]
    require(
        binding["request_id"] == request_id
        and binding["workspace_id"] == workspace
        and binding["knowledge_base_ids"] == [kb]
        and binding["strategy"] == pb.STRATEGY_FAST
        and binding["support_check"] is False
        and binding.get("question", run["question"]) == question.strip()
        and run["state"] == "completed"
        and run["qa_mode"] == "fixed",
        "RUN_BINDING_MISMATCH",
    )
    snapshot = run["snapshot_id"]
    require(re.fullmatch("[0-9a-f]{32}", snapshot), "INVALID_SNAPSHOT_ID")
    ranks, ranks_sha = observation(
        observations / "retrieval" / (snapshot + ".json"), "RETRIEVAL_OBSERVATION_MISSING"
    )
    require(ranks["snapshot_id"] == snapshot, "RETRIEVAL_SNAPSHOT_MISMATCH")
    candidates, selected = ranks["candidates"], ranks["selected"]
    require(
        len(candidates) == run["retrieval"]["candidate_count"]
        and len(selected) == run["retrieval"]["selected_count"],
        "RETRIEVAL_COUNT_MISMATCH",
    )
    traces = [t for t in run["trace"] if t["stage"] == "retrieval"]
    catalog = make_catalog(selected)
    require(
        len(traces) == 1
        and traces[0]["catalog_sha256"] == catalog_digest(catalog)
        and traces[0]["evidence_ids"] == [entry["id"] for entry in catalog],
        "RETRIEVAL_CATALOG_MISMATCH",
    )
    settings = SimpleNamespace(
        data_dir=library, grpc_workspace_id=workspace, grpc_knowledge_base_id=kb
    )
    documents = ImportQueue(settings, None).documents()
    candidate_hashes = [digest(ranked_identity(hit, documents)) for hit in candidates]
    selected_hashes = [digest(ranked_identity(hit, documents)) for hit in selected]
    require(set(selected_hashes) <= set(candidate_hashes), "SELECTION_OUTSIDE_CANDIDATES")
    record = runs.run_record(run, documents=documents)
    require(
        record.state == pb.RUN_STATE_SUCCEEDED
        and record.result.actual_strategy == pb.STRATEGY_FAST
        and not record.result.fallback_reason_code,
        "UNEXPECTED_RUN_OUTCOME",
    )
    wire_binding = bind_wire(
        record, wire, request_id=request_id, answer_elapsed_ns=answer_elapsed_ns
    )
    # Go's answerText stores this string in the conversation's successful answer row.
    assistant_text = "\n".join(
        [c.text for c in record.result.claims] + list(record.result.missing_info)
    )
    return {
        "case_id": case_id,
        "turn_id": turn_id,
        "question_sha256": question_sha,
        "working_question_sha256": text_hash(run["question"]),
        "history": history,
        "assistant_text_sha256": text_hash(assistant_text),
        "history_pair_utf8_bytes": len(question.encode("utf-8"))
        + len(assistant_text.encode("utf-8")),
        "request_id": request_id,
        "run_key": key,
        "raw_run_sha256": raw_sha,
        "snapshot_id": snapshot,
        "request_observation_sha256": request_sha,
        "retrieval_observation_sha256": ranks_sha,
        "candidates_sha256": digest(candidate_hashes),
        "selected_sha256": digest(selected_hashes),
        "catalog_sha256": traces[0]["catalog_sha256"],
        "sent_evidence_sha256": frozen_fingerprint(record),
        "answer_elapsed_ns": answer_elapsed_ns,
        "verifiable": None,
        **wire_binding,
    }


def verify_checkpoint(saved, expected, wire, *, allow_legacy=False):
    """Strict offline acceptance for a checkpoint regenerated with collect_row(wire=...)."""
    require(type(saved) is dict and set(saved) == {"row", "assistant_text"}, "CHECKPOINT_INVALID")
    require(saved["assistant_text"] == wire["assistant_text"], "CHECKPOINT_HISTORY_MISMATCH")
    row = saved["row"]
    require(type(row) is dict, "CHECKPOINT_INVALID")
    require(
        not any(name in row for name in WIRE_FIELDS) or all(name in row for name in WIRE_FIELDS),
        "PARTIAL_WIRE_BINDING",
    )
    if not all(name in row for name in WIRE_FIELDS):
        require(allow_legacy, "WIRE_BINDING_MISSING")
        require(
            row == {k: v for k, v in expected.items() if k not in WIRE_FIELDS}, "CHECKPOINT_CHANGED"
        )
    else:
        require(row == expected, "CHECKPOINT_CHANGED")
    return {"row": expected, "assistant_text": wire["assistant_text"]}


def audit_job(
    job, candidates, *, suites=("main", "variants"), upgrade=False, require_complete=False
):
    """Audit/upgrade only this explicit public job, using stored transports and runs; no requests."""
    job, candidates = Path(job), Path(candidates)
    candidate_bytes = candidates.read_bytes()
    cases = {case["id"]: case for case in json.loads(candidate_bytes)["cases"]}
    changes, checked, pending = [], 0, 0
    for suite in suites:
        plan_path = job / (suite + ".json")
        plan, plan_sha = read_json(plan_path, None, maximum_bytes=4 * 1024 * 1024)
        require(
            plan["suite"] == suite
            and plan["source_category"] == "public"
            and plan["inputs"]["candidates_file_sha256"]
            == hashlib.sha256(candidate_bytes).hexdigest(),
            "PLAN_BINDING_MISMATCH",
        )
        work = job / ("runs-" + suite)
        base, _ = read_json(work / "binding.json", None, maximum_bytes=4 * 1024 * 1024)
        require(base["plan_sha256"] == plan_sha, "PLAN_BINDING_MISMATCH")
        rows = {arm: [] for arm in ("direct", "gateway", "direct-repeat")}
        for case in plan["cases"]:
            previous = {arm: [] for arm in rows}
            incomplete = set()
            questions = {t["id"]: t["question"] for t in cases[case["case_id"]]["turns"]}
            for turn in case["turns"]:
                question = questions[turn["turn_id"]]
                require(text_hash(question) == turn["question_sha256"], "QUESTION_CHANGED")
                for arm in rows:
                    prefix = work / case["case_id"] / (arm + "-" + turn["turn_id"])
                    final, transport = prefix.with_suffix(".json"), prefix.with_suffix(".transport")
                    if not transport.exists():
                        require(not final.exists(), "CHECKPOINT_TRANSPORT_MISSING")
                        require(
                            not prefix.with_suffix(".sent").exists(), "UNRESOLVED_ANSWER_INTENT"
                        )
                        incomplete.add(arm)
                        pending += 1
                        continue
                    require(arm not in incomplete, "HISTORY_PREDECESSOR_MISSING")
                    with transport.open("rb") as stream:
                        raw_transport = stream.read(16 * 1024 * 1024 + 1)
                    require(len(raw_transport) <= 16 * 1024 * 1024, "TRANSPORT_TOO_LARGE")
                    wire = json.loads(raw_transport)
                    expected = collect_row(
                        job=job,
                        workspace=base["workspace_id"],
                        kb=base["knowledge_base_id"],
                        case_id=case["case_id"],
                        turn_id=turn["turn_id"],
                        question=question,
                        request_id=wire["request_id"],
                        answer_elapsed_ns=wire["answer_elapsed_ns"],
                        wire=wire,
                    )
                    expected_history = [
                        {
                            "role": "ROLE_USER" if turn.role == pb.ROLE_USER else "ROLE_ASSISTANT",
                            "content_sha256": text_hash(turn.content),
                            "request_id": turn.request_id,
                        }
                        for turn in next_history(previous[arm])
                    ]
                    require(expected["history"] == expected_history, "CHECKPOINT_HISTORY_UNBOUND")
                    updated = {"row": expected, "assistant_text": wire["assistant_text"]}
                    if final.exists():
                        saved, _ = read_json(final, None, maximum_bytes=4 * 1024 * 1024)
                        verify_checkpoint(saved, expected, wire, allow_legacy=upgrade)
                        if saved != updated:
                            changes.append((final, updated))
                    else:
                        require(upgrade, "CHECKPOINT_NOT_FINALIZED")
                        changes.append((final, updated))
                    rows[arm].append(expected)
                    previous[arm].append((question, wire["assistant_text"], wire["request_id"]))
                    checked += 1
        for arm, completed in rows.items():
            export = job / (suite + "-" + arm + ".json")
            if not export.exists():
                continue
            envelope, _ = read_json(export, None, maximum_bytes=16 * 1024 * 1024)
            path = "gateway" if arm == "gateway" else "direct"
            require(
                {k: v for k, v in envelope.items() if k != "rows"} == base | {"path": path},
                "EXPORT_BINDING_MISMATCH",
            )
            by_key = {(r["case_id"], r["turn_id"]): r for r in completed}
            for old in envelope["rows"]:
                key = old["case_id"], old["turn_id"]
                require(key in by_key, "EXPORT_CHECKPOINT_MISSING")
                verify_checkpoint(
                    {"row": old, "assistant_text": ""},
                    by_key[key],
                    {"assistant_text": ""},
                    allow_legacy=upgrade,
                )
            updated_export = base | {"path": path, "rows": completed}
            if envelope != updated_export:
                require(upgrade, "EXPORT_NOT_CURRENT")
                changes.append((export, updated_export))
    require(checked > 0, "NO_COMPLETED_CHECKPOINTS")
    require(not require_complete or pending == 0, "INCOMPLETE_COHORT")
    # Validate the entire job before replacing any file. A crash during these atomic replacements
    # is safe: the next audit independently rechecks already upgraded and remaining legacy files.
    for path, value in changes:
        write_json(path, value)
    return {"checked_checkpoints": checked, "pending_slots": pending, "updated_files": len(changes)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify stored K8 wire/run bindings offline.")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "eval/public_filings/v1.5/candidates.json",
    )
    parser.add_argument("--suite", choices=("main", "variants", "both"), default="both")
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="atomically upgrade verified legacy checkpoints/exports",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="require every planned turn in all three arms",
    )
    args = parser.parse_args(argv)
    try:
        result = audit_job(
            args.job,
            args.candidates,
            suites=("main", "variants") if args.suite == "both" else (args.suite,),
            upgrade=args.upgrade,
            require_complete=args.require_complete,
        )
    except (OSError, ValueError, KeyError, TypeError):
        print("K8 offline wire/run audit failed; no requests were sent.", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
