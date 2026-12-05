"""Check one fixed-pipeline question directly against a TLS gRPC engine.

Use a self-authored or public question and library. The check calls the configured
model. The summary contains fingerprints and counts, never question, answer or source text.
It measures only the direct Answer RPC, from dispatch through successful end of stream.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
import uuid
from contextlib import nullcontext
from pathlib import Path

import grpc
from google.protobuf.json_format import MessageToDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from knowtrace.engine.v1 import engine_pb2 as pb  # noqa: E402
from knowtrace.engine.v1.engine_pb2_grpc import EngineServiceStub  # noqa: E402


class CheckFailed(Exception):
    """A fixed local diagnostic code, safe to include in a shareable report."""


def require(condition, code):
    if not condition:
        raise CheckFailed(code)


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def proto_fields(message):
    return MessageToDict(message, preserving_proto_field_name=True, use_integers_for_enums=True)


def retrieval_fingerprint(chunks):
    # Rank is the list position. A retriever's float score is not a stable identity.
    ordered = []
    for chunk in chunks:
        fields = proto_fields(chunk)
        fields.pop("score", None)
        ordered.append(fields)
    return fingerprint(ordered)


def evidence_fingerprint(calls):
    ordered = []
    for call in calls:
        require(call.evidence_captured, "SENT_EVIDENCE_UNAVAILABLE")
        ordered.append([call.stage, [proto_fields(item) for item in call.sent_evidence]])
    return fingerprint(ordered)


def verify_backing(calls, citations):
    # A support-check call can repeat generation's E*.S* IDs. Keep the call scope.
    by_call = {}
    final_generation = None
    for call in calls:
        require(
            call.call_id and call.call_id not in by_call and call.call_id == call.usage.call_id,
            "INVALID_MODEL_CALL_ID",
        )
        segments = {item.evidence_id: item for item in call.sent_evidence}
        require(
            len(segments) == len(call.sent_evidence) and "" not in segments,
            "INVALID_SENT_EVIDENCE_ID",
        )
        by_call[call.call_id] = segments
        if call.stage == "generation":
            final_generation = call.call_id
    for citation in citations:
        segment = by_call.get(citation.model_call_id, {}).get(citation.sent_evidence_id)
        require(
            segment is not None
            and citation.model_call_id == final_generation
            and citation.evidence_id == citation.sent_evidence_id
            and citation.quote
            and citation.quote == segment.text
            and citation.document_id
            and citation.document_id == segment.source.document_id
            and citation.chunk_id == segment.chunk_id
            and citation.source == segment.source
            and citation.HasField("anchor")
            and segment.HasField("anchor")
            and citation.anchor == segment.anchor,
            "CITATION_BACKING_MISMATCH",
        )


def checked_done(stream, request_id):
    citations = []
    checked = []
    preview_count = 0
    before_generation = True
    done = None
    for event in stream:
        kind = event.WhichOneof("event")
        require(done is None, "EVENT_AFTER_DONE")
        require(kind or event.ByteSize(), "EMPTY_EVENT")
        if kind is None:
            continue  # Unknown future event.
        if checked:
            require(kind in ("claim_checked", "done"), "EVENT_AFTER_CHECKED_CLAIM")
        if kind == "stage" and event.stage.name in ("generate", "generation", "citation"):
            before_generation = False
        elif kind == "delta":
            raise CheckFailed("UNEXPECTED_ENGINE_DELTA")  # The current fixed engine emits none.
        elif kind == "evidence_found":
            require(before_generation, "LATE_EVIDENCE_FOUND")
            preview_count += 1
            require(preview_count == 1, "DUPLICATE_EVIDENCE_FOUND")
        elif kind == "citation":
            before_generation = False
            citations.append(event.citation)
        elif kind == "claim_checked":
            claim = event.claim_checked
            require(claim.index == len(checked), "CHECKED_CLAIM_ORDER")
            checked.append((claim.text, list(claim.evidence_ids)))
        elif kind == "done":
            done = event.done
    eof_ns = time.monotonic_ns()
    require(done is not None, "MISSING_DONE")
    require(done.request_id == request_id, "ANSWER_ID_MISMATCH")
    require(
        done.finish_reason in (pb.FINISH_REASON_STOP, pb.FINISH_REASON_LENGTH),
        "INVALID_FINISH_REASON",
    )
    result = done.result
    require(
        result.actual_strategy == pb.STRATEGY_FAST and not result.fallback_reason_code,
        "UNEXPECTED_STRATEGY",
    )
    require(
        result.status in (pb.ANSWER_STATUS_SUPPORTED, pb.ANSWER_STATUS_INSUFFICIENT),
        "INVALID_ANSWER_STATUS",
    )
    require(all(info.strip() for info in result.missing_info), "INVALID_MISSING_INFO")
    if result.status == pb.ANSWER_STATUS_SUPPORTED:
        require(result.claims, "SUPPORTED_WITHOUT_CLAIMS")
    else:
        require(result.missing_info and not result.claims, "INVALID_INSUFFICIENT_RESULT")
    require(citations == list(result.citations), "CITATION_MISMATCH")
    ids = {citation.evidence_id for citation in citations}
    require(len(ids) == len(citations) and "" not in ids, "INVALID_CITATION_ID")
    for claim in result.claims:
        references = list(claim.evidence_ids)
        require(
            claim.text.strip()
            and references
            and len(set(references)) == len(references)
            and ids.issuperset(references),
            "INVALID_CLAIM",
        )
    require(
        ids == {ref for claim in result.claims for ref in claim.evidence_ids}, "UNUSED_CITATION"
    )
    if checked:
        expected = [(claim.text, list(claim.evidence_ids)) for claim in result.claims]
        require(checked == expected, "CHECKED_CLAIM_MISMATCH")
    return done, len(checked), preview_count, eof_ns


def check_direct(
    stub, *, workspace, knowledge_base, question, timeout=120, top_k=5, metadata=(), progress=None
):
    # Only these locally generated diagnostics may escape on a failed RPC.
    if progress is None:
        progress = {}
    scope = {"workspace_id": workspace, "knowledge_base_ids": [knowledge_base]}
    options = {"metadata": metadata, "timeout": timeout}
    retrieve_id = uuid.uuid4().hex
    progress["operation"] = "Retrieve"
    retrieved = stub.Retrieve(
        pb.RetrieveRequest(request_id=retrieve_id, query=question, top_k=top_k, **scope), **options
    )
    require(retrieved.request_id == retrieve_id, "RETRIEVE_ID_MISMATCH")
    answer = pb.AnswerRequest(
        request_id=uuid.uuid4().hex, question=question, strategy=pb.STRATEGY_FAST, **scope
    )
    progress.update(operation="Answer", answer_request_id=answer.request_id)
    started = time.monotonic_ns()
    done, checked_count, preview_count, eof_ns = checked_done(
        stub.Answer(answer, **options), answer.request_id
    )
    elapsed_ms = (eof_ns - started) / 1_000_000
    progress["operation"] = "GetRun"
    run = stub.GetRun(
        pb.GetRunRequest(
            request_id=uuid.uuid4().hex, workspace_id=workspace, target_request_id=answer.request_id
        ),
        **options,
    ).run
    require(
        run.request_id == answer.request_id
        and run.workspace_id == workspace
        and run.request == answer,
        "RUN_IDENTITY_MISMATCH",
    )
    require(run.state == pb.RUN_STATE_SUCCEEDED and not run.HasField("error"), "RUN_NOT_SUCCEEDED")
    require(run.result == done.result, "RUN_RESULT_MISMATCH")
    require(
        [call.usage for call in run.model_calls] == list(done.model_usage), "RUN_USAGE_MISMATCH"
    )
    sent_digest = evidence_fingerprint(run.model_calls)
    verify_backing(run.model_calls, done.result.citations)
    return {
        "ok": True,
        "schema": "knowtrace-direct-grpc-v1",
        "answer_request_id": answer.request_id,
        "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
        "top_k": top_k,
        "retrieve_count": len(retrieved.chunks),
        "retrieve_sha256": retrieval_fingerprint(retrieved.chunks),
        "answer_rpc_ms": round(elapsed_ms, 3),
        "answer_status": pb.AnswerStatus.Name(done.result.status),
        "citation_count": len(done.result.citations),
        "evidence_found_count": preview_count,
        "checked_claim_count": checked_count,
        "model_call_count": len(run.model_calls),
        "sent_evidence_counts": [len(call.sent_evidence) for call in run.model_calls],
        "sent_evidence_sha256": sent_digest,
    }


def probe(args):
    progress = {}
    try:
        require(math.isfinite(args.timeout) and args.timeout > 0, "INVALID_TIMEOUT")
        token = os.environ.get("KNOWTRACE_ENGINE_TOKEN", "")
        require(0 < len(token) <= 4096 and all(32 < ord(c) < 127 for c in token), "INVALID_TOKEN")
        roots = args.ca_cert.read_bytes()
        require(roots, "EMPTY_CA_CERT")
        creds = grpc.composite_channel_credentials(
            grpc.ssl_channel_credentials(roots), grpc.access_token_call_credentials(token)
        )
        with grpc.secure_channel(
            args.target, creds, options=[("grpc.enable_retries", 0)]
        ) as channel:
            return check_direct(
                EngineServiceStub(channel),
                workspace=args.workspace,
                knowledge_base=args.knowledge_base,
                question=args.question.strip(),
                timeout=args.timeout,
                top_k=args.top_k,
                progress=progress,
            )
    except grpc.RpcError as exc:
        return {"ok": False, **progress, "error": "RPC_FAILED", "grpc_status": exc.code().name}
    except CheckFailed as exc:
        return {"ok": False, **progress, "error": str(exc)}
    except OSError:
        return {"ok": False, **progress, "error": "READ_CA_FAILED"}
    except ValueError:
        return {"ok": False, **progress, "error": "INVALID_INPUT"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="TLS engine address (host:port)")
    parser.add_argument("--ca-cert", required=True, type=Path)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--knowledge-base", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--timeout", default=120.0, type=float, help="seconds per RPC")
    parser.add_argument("--top-k", default=5, type=int, choices=range(1, 21))
    parser.add_argument("--output", type=Path, help="also save the summary to a new JSON file")
    args = parser.parse_args(argv)
    report = {}
    try:
        # Reserve the optional evidence file before the model can incur a charge.
        with args.output.open("x", encoding="utf-8") if args.output else nullcontext() as output:
            report = probe(args)
            if output is not None:
                output.write(json.dumps(report, indent=2) + "\n")
    except OSError:
        report.update(ok=False, error="WRITE_OUTPUT_FAILED")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
