"""Direct-path evidence fingerprints and stream checks on a self-authored library."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_grpc_direct as direct
from test_grpc_answer import KB, QUESTION, TOKEN, WS, auth
from test_grpc_answer import make_engine as make_engine_fixture
from test_library_qa import library as library_fixture

from knowtrace.engine.v1 import engine_pb2 as pb

library, make_engine = library_fixture, make_engine_fixture


@pytest.mark.parametrize("checked", [False, True])
def test_direct_check_records_only_fingerprints_for_real_rpc_calls(make_engine, checked):
    engine = make_engine(grpc_checked_events=checked)
    args = dict(workspace=WS, knowledge_base=KB, question=QUESTION, metadata=auth())
    first = direct.check_direct(engine.stub, **args)
    second = direct.check_direct(engine.stub, **args)
    assert first["ok"] and first["answer_request_id"] != second["answer_request_id"]
    assert first["answer_status"] == "ANSWER_STATUS_SUPPORTED"
    assert first["retrieve_count"] and first["sent_evidence_counts"][0]
    assert first["checked_claim_count"] == int(checked)
    assert first["evidence_found_count"] == int(checked)
    assert first["answer_rpc_ms"] > 0
    for key in ("retrieve_sha256", "sent_evidence_sha256"):
        assert first[key] == second[key] and len(first[key]) == 64
    summary = json.dumps(first, ensure_ascii=False)
    for private in (QUESTION, "先审核", TOKEN):
        assert private not in summary


def test_order_score_and_missing_capture():
    chunks = [pb.RetrievedChunk(chunk_id=str(n), text="same", score=0.5) for n in (1, 2)]
    before = direct.retrieval_fingerprint(chunks)
    chunks[0].score = 0.7
    assert before == direct.retrieval_fingerprint(chunks)
    assert before != direct.retrieval_fingerprint(reversed(chunks))
    captured = pb.ModelCall(stage="generation", evidence_captured=True)
    for n in (1, 2):
        captured.sent_evidence.add(evidence_id=f"E{n}.S1", text="same")
    before = direct.evidence_fingerprint([captured])
    captured.sent_evidence.reverse()
    assert before != direct.evidence_fingerprint([captured])
    captured.evidence_captured = False
    with pytest.raises(direct.CheckFailed, match="SENT_EVIDENCE_UNAVAILABLE"):
        direct.evidence_fingerprint([captured])


def test_fingerprint_golden_for_cross_language_clients():
    chunk = pb.RetrievedChunk(chunk_id="c", text="甲\n乙", score=0.25)
    call = pb.ModelCall(stage="generation", call_id="excluded", evidence_captured=True)
    call.sent_evidence.add(
        evidence_id="E1.S1",
        text=chunk.text,
        chunk_id="c",
        anchor=pb.EvidenceAnchor(scope=pb.EVIDENCE_SCOPE_RECORD, start=0, end=3),
    )
    assert (
        direct.retrieval_fingerprint([chunk])
        == "1a27a633f38c48a04b5f9f6a39bb9f51047ef2087d3a708e22adb8cc9235f5d8"
    )
    assert (
        direct.evidence_fingerprint([call])
        == "7b2329670d186a72ff9d318d680bf1c95f8b3dd2893fcd066f4feb8b85c635b8"
    )


def test_rejects_missing_done_repeated_done_and_mismatched_checked_claim():
    citation = pb.Citation(evidence_id="E1.S1")
    claim = pb.Claim(text="self-authored", evidence_ids=["E1.S1"])
    final = pb.AnswerResponse(
        done=pb.Done(
            request_id="r",
            finish_reason=pb.FINISH_REASON_STOP,
            result=pb.AnswerResult(
                status=pb.ANSWER_STATUS_SUPPORTED,
                actual_strategy=pb.STRATEGY_FAST,
                citations=[citation],
                claims=[claim],
            ),
        )
    )
    first = pb.AnswerResponse(citation=citation)
    checked = pb.AnswerResponse(
        claim_checked=pb.ClaimChecked(text="altered", evidence_ids=["E1.S1"])
    )
    for events, code in (
        ([first], "MISSING_DONE"),
        ([first, final, final], "EVENT_AFTER_DONE"),
        ([first, checked, final], "CHECKED_CLAIM_MISMATCH"),
        ([final], "CITATION_MISMATCH"),
        ([pb.AnswerResponse(delta=pb.Delta(text="provisional"))], "UNEXPECTED_ENGINE_DELTA"),
        (
            [
                pb.AnswerResponse(stage=pb.Stage(name="generation")),
                pb.AnswerResponse(evidence_found=pb.EvidenceFound()),
            ],
            "LATE_EVIDENCE_FOUND",
        ),
    ):
        with pytest.raises(direct.CheckFailed, match=code):
            direct.checked_done(events, "r")
    final.done.result.missing_info.append("尚缺一项")
    direct.checked_done([first, final], "r")  # A supported partial answer is legal.
    del final.done.result.claims[:]
    del final.done.result.citations[:]
    with pytest.raises(direct.CheckFailed, match="SUPPORTED_WITHOUT_CLAIMS"):
        direct.checked_done([final], "r")
    final.done.result.status = pb.ANSWER_STATUS_INSUFFICIENT
    direct.checked_done([final], "r")
    direct.verify_backing([], [])  # No evidence can mean no model call at all.


def test_getrun_must_return_the_same_result_and_citation_backing(make_engine):
    engine = make_engine()
    args = dict(workspace=WS, knowledge_base=KB, question=QUESTION, metadata=auth())

    def stub(changed):
        def get_run(*args, **kwargs):
            response = engine.stub.GetRun(*args, **kwargs)
            changed(response.run)
            return response

        return SimpleNamespace(
            Retrieve=engine.stub.Retrieve, Answer=engine.stub.Answer, GetRun=get_run
        )

    def change_segment(run):
        citation = run.result.citations[0]
        call = next(c for c in run.model_calls if c.call_id == citation.model_call_id)
        segment = next(e for e in call.sent_evidence if e.evidence_id == citation.sent_evidence_id)
        segment.text += "补"

    def duplicate_call(run):
        run.model_calls.append(run.model_calls[0])

    for change, code in (
        (lambda run: run.result.missing_info.append("不同"), "RUN_RESULT_MISMATCH"),
        (change_segment, "CITATION_BACKING_MISMATCH"),
        (duplicate_call, "RUN_USAGE_MISMATCH"),
    ):
        progress = {}
        with pytest.raises(direct.CheckFailed, match=code):
            direct.check_direct(stub(change), progress=progress, **args)
        assert progress["operation"] == "GetRun" and progress["answer_request_id"]


def test_cli_token_errors_do_not_expose_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KNOWTRACE_ENGINE_TOKEN", "invalid secret value")
    output = tmp_path / "summary.json"
    args = [
        "--target",
        "localhost:1",
        "--ca-cert",
        "unused",
        "--workspace",
        WS,
        "--knowledge-base",
        KB,
        "--question",
        "secret question",
        "--output",
        str(output),
    ]
    assert direct.main(args) == 1
    expected = {"ok": False, "error": "INVALID_TOKEN"}
    assert json.loads(capsys.readouterr().out) == expected
    assert json.loads(output.read_text(encoding="utf-8")) == expected
    monkeypatch.setattr(
        direct, "probe", lambda args: pytest.fail("must reserve output before RPCs")
    )
    assert direct.main(args) == 1
    assert json.loads(capsys.readouterr().out) == {"ok": False, "error": "WRITE_OUTPUT_FAILED"}
    assert json.loads(output.read_text(encoding="utf-8")) == expected


def test_failed_answer_keeps_the_local_id_without_retry_or_remote_error_text(
    tmp_path, monkeypatch, capsys
):
    class UpstreamError(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

    requests = []

    def fail_answer(request, **kwargs):
        requests.append(request.request_id)
        raise UpstreamError("sensitive model diagnostics")

    stub = SimpleNamespace(
        Retrieve=lambda request, **kwargs: pb.RetrieveResponse(request_id=request.request_id),
        Answer=fail_answer,
    )
    monkeypatch.setenv("KNOWTRACE_ENGINE_TOKEN", "test-token")
    monkeypatch.setattr(direct.grpc, "secure_channel", lambda *args, **kwargs: nullcontext(stub))
    monkeypatch.setattr(direct, "EngineServiceStub", lambda channel: channel)
    ca = tmp_path / "ca.crt"
    ca.write_bytes(b"test")
    assert (
        direct.main(
            [
                "--target",
                "localhost:1",
                "--ca-cert",
                str(ca),
                "--workspace",
                WS,
                "--knowledge-base",
                KB,
                "--question",
                "private question",
            ]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert requests == [report["answer_request_id"]]
    assert report == {
        "ok": False,
        "operation": "Answer",
        "answer_request_id": requests[0],
        "error": "RPC_FAILED",
        "grpc_status": "UNAVAILABLE",
    }
