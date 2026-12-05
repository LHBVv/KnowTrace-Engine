"""Bind actual fixed gRPC runs on the self-authored indexed test library to their observations."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from google.protobuf.json_format import MessageToDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import k8_engine_receipt as receipt
from test_grpc_answer import KB, QUESTION, WS, answer_request, auth, events, read_request
from test_grpc_answer import make_engine as make_engine_fixture
from test_library_qa import library as library_fixture

from kb_agent.evaluation.public_recording import observed_retrieval
from knowtrace.engine.v1 import engine_pb2 as pb

library, make_engine = library_fixture, make_engine_fixture


@pytest.fixture
def captured(tmp_path, make_engine):
    job = tmp_path / "job"
    observation = job / "observations"
    observation.mkdir(parents=True)
    with observed_retrieval(observation / "retrieval"):
        engine = make_engine()
        request = answer_request(strategy=pb.STRATEGY_FAST)
        captured_events = events(engine.stub, request)
        assert captured_events[-1].HasField("done")
    frozen = engine.stub.GetRun(read_request(), metadata=auth()).run
    request_id = request.request_id
    key = receipt.run_key(WS, request_id)
    copied = receipt.RunStore(job / "library" / "app-runs")
    copied.save(engine.store.load(key))
    request_path = observation / (receipt.text_hash(WS + "\n" + request_id) + ".json")
    request_path.write_text(
        json.dumps(
            {
                "request_id": request_id,
                "workspace_id": WS,
                "knowledge_base_ids": [KB],
                "question_sha256": receipt.text_hash(QUESTION),
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    args = dict(
        job=job,
        workspace=WS,
        kb=KB,
        case_id="example",
        turn_id="t1",
        question=QUESTION,
        request_id=request_id,
        answer_elapsed_ns=20001,
        wire={
            "ok": True,
            "request_id": request_id,
            "answer_elapsed_ns": 20001,
            "answer": receipt.fields(captured_events[-1].done.result),
            "assistant_text": "\n".join(
                [c.text for c in captured_events[-1].done.result.claims]
                + list(captured_events[-1].done.result.missing_info)
            ),
            "model_usage": [receipt.fields(u) for u in captured_events[-1].done.model_usage],
            "citation_count": len(captured_events[-1].done.result.citations),
        },
    )
    return args, frozen, copied


def test_local_fingerprints_match_wire_getrun_and_ignore_ranking_scores(captured):
    args, wire, _ = captured
    row = receipt.collect_row(**args)
    projections = [
        [
            c.stage,
            [
                MessageToDict(e, preserving_proto_field_name=True, use_integers_for_enums=True)
                for e in c.sent_evidence
            ],
        ]
        for c in wire.model_calls
    ]
    assert row["sent_evidence_sha256"] == receipt.digest(projections)
    assert (
        row["raw_run_sha256"] and row["request_id"] == wire.request_id and row["verifiable"] is None
    )
    assert row["history"] == [] and QUESTION not in json.dumps(row, ensure_ascii=False)
    assert row["working_question_sha256"] == row["question_sha256"]
    assert all(receipt.SHA.fullmatch(row[name]) for name in receipt.WIRE_FIELDS)
    ranked = args["job"] / "observations" / "retrieval" / (row["snapshot_id"] + ".json")
    data = json.loads(ranked.read_text(encoding="utf-8"))
    data["candidates"][0]["distance"] = 77.25
    ranked.write_text(json.dumps(data), encoding="utf-8")
    changed = receipt.collect_row(**args)
    assert changed["candidates_sha256"] == row["candidates_sha256"]
    assert changed["retrieval_observation_sha256"] != row["retrieval_observation_sha256"]


def test_misbound_or_missing_rank_records_and_changed_original_question_fail(captured):
    args, _, copied = captured
    row = receipt.collect_row(**args)
    ranked = args["job"] / "observations" / "retrieval" / (row["snapshot_id"] + ".json")
    data = json.loads(ranked.read_text(encoding="utf-8"))
    data["selected"][0]["text"] += "来源改变"
    ranked.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="RETRIEVAL_CATALOG_MISMATCH"):
        receipt.collect_row(**args)
    ranked.unlink()
    with pytest.raises(ValueError, match="RETRIEVAL_OBSERVATION_MISSING"):
        receipt.collect_row(**args)
    wrong = copied.load(row["run_key"])
    wrong["engine_request"]["question"] = "不是这道题"
    copied.save(wrong)
    with pytest.raises(ValueError, match="RUN_BINDING_MISMATCH"):
        receipt.collect_row(**args)


def test_binding_uses_caller_document_ids_and_complete_sent_evidence(captured):
    args, wire, _ = captured
    row = receipt.collect_row(**args)
    internal_id = wire.result.citations[0].document_id
    directory = args["job"] / "library" / "grpc-imports" / "documents"
    directory.mkdir(parents=True)
    (directory / (internal_id + ".json")).write_text(
        json.dumps({"document_id": "caller-id", "version": "1"})
    )
    # A changed external document mapping is also a changed wire result, never silently accepted.
    with pytest.raises(ValueError, match="WIRE_RESULT_MISMATCH"):
        receipt.collect_row(**args)
    for citation in args["wire"]["answer"]["citations"]:
        citation["document_id"] = "caller-id"
        citation["source"]["document_id"] = "caller-id"
    remapped = receipt.collect_row(**args)
    assert remapped["sent_evidence_sha256"] != row["sent_evidence_sha256"]
    assert remapped["selected_sha256"] != row["selected_sha256"]
    wire.result.citations[0].quote = "不相同"
    with pytest.raises(ValueError, match="CITATION_BACKING_MISMATCH"):
        receipt.frozen_fingerprint(wire)
    wire.model_calls[0].evidence_captured = False
    with pytest.raises(ValueError, match="SENT_EVIDENCE_UNAVAILABLE"):
        receipt.frozen_fingerprint(wire)


@pytest.mark.parametrize(
    "change", ["claim", "citation", "usage", "history", "id", "duration", "failed"]
)
def test_modified_wire_cannot_pass_using_unchanged_engine_run(captured, change):
    args, _, _ = captured
    args = deepcopy(args)
    wire = args["wire"]
    if change == "claim":
        wire["answer"]["claims"][0]["text"] += "被平台改写"
        wire["assistant_text"] += "被平台改写"
    elif change == "citation":
        wire["answer"]["citations"][0]["quote"] += "被平台改写"
    elif change == "usage":
        wire["model_usage"][0]["model"] = "a-different-model"
    elif change == "history":
        wire["assistant_text"] += "错误的会话历史"
    elif change == "id":
        wire["request_id"] = "different-wire-request"
    elif change == "duration":
        wire["answer_elapsed_ns"] += 1
    else:
        wire["ok"] = False
    with pytest.raises(ValueError, match="WIRE_"):
        receipt.collect_row(**args)


def test_protojson_normalization_and_legacy_checkpoint_acceptance(captured):
    args, _, _ = captured
    # Go ProtoJSON emits enum names, while the direct receipt emits integers.
    args["wire"]["answer"]["actual_strategy"] = "STRATEGY_FAST"
    args["wire"]["answer"]["status"] = "ANSWER_STATUS_SUPPORTED"
    expected = receipt.collect_row(**args)
    legacy = {k: v for k, v in expected.items() if k not in receipt.WIRE_FIELDS}
    saved = {"row": legacy, "assistant_text": args["wire"]["assistant_text"]}
    with pytest.raises(ValueError, match="WIRE_BINDING_MISSING"):
        receipt.verify_checkpoint(saved, expected, args["wire"])
    upgraded = receipt.verify_checkpoint(saved, expected, args["wire"], allow_legacy=True)
    assert upgraded["row"] == expected
    receipt.verify_checkpoint(upgraded, expected, args["wire"])
    saved["assistant_text"] += "被改写"
    with pytest.raises(ValueError, match="CHECKPOINT_HISTORY_MISMATCH"):
        receipt.verify_checkpoint(saved, expected, args["wire"], allow_legacy=True)


def make_legacy_job(args):
    job = args["job"]
    candidates = job / "public-candidates.json"
    receipt.write_json(
        candidates, {"cases": [{"id": "example", "turns": [{"id": "t1", "question": QUESTION}]}]}
    )
    plan = {
        "suite": "main",
        "source_category": "public",
        "inputs": {
            "candidates_file_sha256": receipt.hashlib.sha256(candidates.read_bytes()).hexdigest()
        },
        "cases": [
            {
                "case_id": "example",
                "turns": [{"turn_id": "t1", "question_sha256": receipt.text_hash(QUESTION)}],
            }
        ],
    }
    receipt.write_json(job / "main.json", plan)
    base = {
        "plan_sha256": receipt.hashlib.sha256((job / "main.json").read_bytes()).hexdigest(),
        "workspace_id": WS,
        "knowledge_base_id": KB,
    }
    directory = job / "runs-main" / "example"
    directory.mkdir(parents=True)
    receipt.write_json(directory.parent / "binding.json", base)
    current = receipt.collect_row(**args)
    legacy = {k: v for k, v in current.items() if k not in receipt.WIRE_FIELDS}
    final = directory / "direct-t1.json"
    receipt.write_json(final, {"row": legacy, "assistant_text": args["wire"]["assistant_text"]})
    receipt.write_json(directory / "direct-t1.transport", args["wire"])
    exported = job / "main-direct.json"
    receipt.write_json(exported, base | {"path": "direct", "rows": [legacy]})
    return candidates, final, exported


def test_offline_upgrade_binds_legacy_checkpoint_and_export_then_verifies(captured):
    args, _, _ = captured
    candidates, final, exported = make_legacy_job(args)
    before = final.read_bytes()
    with pytest.raises(ValueError, match="WIRE_BINDING_MISSING"):
        receipt.audit_job(args["job"], candidates, suites=("main",))
    assert final.read_bytes() == before
    result = receipt.audit_job(args["job"], candidates, suites=("main",), upgrade=True)
    assert result == {"checked_checkpoints": 1, "pending_slots": 2, "updated_files": 2}
    assert json.loads(final.read_bytes())["row"] == json.loads(exported.read_bytes())["rows"][0]
    assert receipt.audit_job(args["job"], candidates, suites=("main",))["updated_files"] == 0
    with pytest.raises(ValueError, match="INCOMPLETE_COHORT"):
        receipt.audit_job(args["job"], candidates, suites=("main",), require_complete=True)


def test_offline_upgrade_validates_everything_before_writing_and_recovers_transport(captured):
    args, _, _ = captured
    candidates, final, exported = make_legacy_job(args)
    before = final.read_bytes()
    damaged = json.loads(exported.read_bytes())
    damaged["rows"][0]["answer_elapsed_ns"] += 1
    receipt.write_json(exported, damaged)
    with pytest.raises(ValueError, match="CHECKPOINT_CHANGED"):
        receipt.audit_job(args["job"], candidates, suites=("main",), upgrade=True)
    assert final.read_bytes() == before
    exported.unlink()
    final.unlink()  # Successful transport survived a process crash before finalization.
    result = receipt.audit_job(args["job"], candidates, suites=("main",), upgrade=True)
    assert result["updated_files"] == 1 and final.is_file()
    (final.parent / "gateway-t1.sent").write_text("{}")
    with pytest.raises(ValueError, match="UNRESOLVED_ANSWER_INTENT"):
        receipt.audit_job(args["job"], candidates, suites=("main",), upgrade=True)


def test_offline_audit_rejects_injected_history_even_with_matching_legacy_row(captured):
    args, _, _ = captured
    observation = (
        args["job"] / "observations" / (receipt.text_hash(WS + "\n" + args["request_id"]) + ".json")
    )
    record = json.loads(observation.read_bytes())
    record["history"] = [
        {"role": "ROLE_USER", "content_sha256": receipt.text_hash("别的会话"), "request_id": ""},
        {
            "role": "ROLE_ASSISTANT",
            "content_sha256": receipt.text_hash("别的回答"),
            "request_id": "other-answer",
        },
    ]
    receipt.write_json(observation, record)
    candidates, final, _ = make_legacy_job(args)
    before = final.read_bytes()
    with pytest.raises(ValueError, match="CHECKPOINT_HISTORY_UNBOUND"):
        receipt.audit_job(args["job"], candidates, suites=("main",), upgrade=True)
    assert final.read_bytes() == before
