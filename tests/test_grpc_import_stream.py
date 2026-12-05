"""Stream original bytes through authenticated loopback gRPC into the durable import queue."""

import hashlib
import threading
import time
from contextlib import contextmanager

import grpc
import pytest
from test_grpc_imports import KB, TEXT, WS, document, submit
from test_grpc_imports import engine as engine
from test_grpc_service import TOKEN, auth, failure
from test_grpc_version_delete import absent, deletion, wait_job

from kb_agent.grpc_service import imports as queue_module
from kb_agent.grpc_service.server import EngineServer
from knowtrace.engine.v1 import engine_pb2 as pb
from knowtrace.engine.v1 import engine_pb2_grpc

MIB = 1024 * 1024
Frame = pb.SubmitImportStreamRequest


@pytest.fixture
def rpc(engine, monkeypatch):
    queue, runner, _ = engine
    monkeypatch.setenv("KNOWTRACE_ENGINE_TOKEN", TOKEN)
    server = EngineServer(queue.settings, None, imports=queue, port=0)
    with grpc.insecure_channel(f"127.0.0.1:{server.start()}") as channel:
        try:
            yield engine_pb2_grpc.EngineServiceStub(channel), queue, runner
        finally:
            server.stop(0)


def header(data=TEXT, **overrides):
    fields = dict(
        request_id="upload",
        workspace_id=WS,
        knowledge_base_id=KB,
        document_id="doc-1",
        version="v1",
        filename="a.txt",
        media_type="text/plain",
        size_bytes=len(data),
        content_sha256=hashlib.sha256(data).hexdigest(),
    )
    return Frame(header=pb.ImportStreamHeader(**(fields | overrides)))


def chunk(offset, data):
    return Frame(chunk=pb.ImportStreamChunk(offset=offset, data=data))


def frames(data=TEXT, *, width=MIB, **fields):
    yield header(data, **fields)
    for offset in range(0, len(data), width):
        yield chunk(offset, data[offset : offset + width])


def send(stub, messages):
    return stub.SubmitImportStream(iter(messages), metadata=auth(), timeout=10).job


def expect_error(call, grpc_code, wire, request_id="upload"):
    code, detail = failure(call)
    assert (code, detail.code, detail.request_id) == (grpc_code, wire, request_id)


def wait_for_uploads(queue, count):
    directory = queue.root / "uploads"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if len(list(directory.iterdir())) == count:
            return
        time.sleep(0.01)
    pytest.fail(f"Expected {count} pending upload(s)")


@contextmanager
def before_eof(stub, queue, *, pending=1):
    """Send a complete payload, observing the receiver's temp file before allowing EOF."""
    finish = threading.Event()

    def messages():
        yield from frames()
        assert finish.wait(15)

    call = stub.SubmitImportStream.future(messages(), metadata=auth(), timeout=15)
    try:
        wait_for_uploads(queue, pending)
        yield call, finish
    finally:
        finish.set()
        if not call.done():
            call.cancel()


def test_large_stream_replays_with_different_chunks_only_after_verification(rpc):
    stub, queue, runner = rpc
    data = b"".join(bytes([n]) * MIB for n in range(4)) + b"last original byte"
    first = send(stub, frames(data))
    completed = wait_job(stub, first.job_id)
    assert completed.attempt == 1
    assert [(f.document_id, f.version) for f in completed.files] == [("doc-1", "v1")]
    stored = queue.root / "staged" / first.job_id / "1"
    with stored.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == hashlib.sha256(data).hexdigest()
    assert send(stub, frames(data, width=151_003)).job_id == first.job_id
    # A prior acceptance cannot turn a truncated retry into a successful receipt.
    expect_error(
        lambda: send(stub, [header(data)]), grpc.StatusCode.INVALID_ARGUMENT, "INVALID_ARGUMENT"
    )
    expect_error(
        lambda: send(stub, frames(data, filename="different.txt")),
        grpc.StatusCode.ALREADY_EXISTS,
        "REQUEST_ID_CONFLICT",
    )
    assert len(queue._all()) == len(runner.started) == 1
    wait_for_uploads(queue, 0)


def test_empty_original_accepts_exact_header_and_eof(rpc):
    stub, queue, _ = rpc
    job = send(stub, frames(b""))
    assert (queue.root / "staged" / job.job_id / "1").read_bytes() == b""
    assert send(stub, frames(b"")).job_id == job.job_id


@pytest.mark.parametrize(
    "messages,request_id",
    [
        pytest.param([], "", id="empty-stream"),
        pytest.param([chunk(0, TEXT)], "", id="missing-header"),
        pytest.param([header(), header()], "upload", id="second-header"),
        pytest.param([header(), Frame()], "upload", id="missing-frame"),
        pytest.param([header(), chunk(0, b"")], "upload", id="empty-chunk"),
        pytest.param([header(), chunk(1, TEXT)], "upload", id="gap"),
        pytest.param([header(), chunk(0, TEXT[:1]), chunk(0, TEXT[1:])], "upload", id="overlap"),
        pytest.param([header(), chunk(0, TEXT[:-1])], "upload", id="short"),
        pytest.param([header(), chunk(0, TEXT + b"x")], "upload", id="long"),
        pytest.param([header(), chunk(0, bytes(len(TEXT)))], "upload", id="wrong-digest"),
        pytest.param([header(content_sha256="bad")], "upload", id="invalid-sha-field"),
    ],
)
def test_invalid_stream_leaves_key_and_version_available(rpc, messages, request_id):
    stub, queue, _ = rpc
    expect_error(
        lambda: send(stub, messages),
        grpc.StatusCode.INVALID_ARGUMENT,
        "INVALID_ARGUMENT",
        request_id,
    )
    wait_for_uploads(queue, 0)
    assert not queue._all()
    # A different digest on the same version/key also proves no version was reserved.
    assert send(stub, frames(b"corrected original")).job_id


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([header(size_bytes=200 * MIB + 1)], id="original-too-large"),
        pytest.param([header(size_bytes=MIB + 1), chunk(0, bytes(MIB + 1))], id="chunk-too-large"),
    ],
)
def test_limits_at_header_and_chunk_admission(rpc, messages):
    stub, queue, _ = rpc
    expect_error(
        lambda: send(stub, messages),
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        "ENGINE_RESOURCE_EXHAUSTED",
    )
    wait_for_uploads(queue, 0)
    assert not queue._all()


def test_transport_still_limits_a_serialized_frame_to_four_mib(rpc):
    stub, queue, _ = rpc
    oversized = chunk(0, bytes(4 * MIB))
    assert oversized.ByteSize() > 4 * MIB
    with pytest.raises(grpc.RpcError) as caught:
        send(stub, [header(size_bytes=4 * MIB), oversized])
    # gRPC enforces its own message limit before the application's per-chunk check.
    assert caught.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    wait_for_uploads(queue, 0)
    assert not queue._all()


@pytest.mark.parametrize(
    "fields,metadata,code,wire,echo",
    [
        ({}, (), grpc.StatusCode.UNAUTHENTICATED, "AUTH_REQUIRED", ""),
        ({"workspace_id": "other"}, auth(), grpc.StatusCode.NOT_FOUND, "NOT_FOUND", "upload"),
        ({"knowledge_base_id": "other"}, auth(), grpc.StatusCode.NOT_FOUND, "NOT_FOUND", "upload"),
        (
            {"request_id": "invalid id"},
            auth(),
            grpc.StatusCode.INVALID_ARGUMENT,
            "INVALID_ARGUMENT",
            "",
        ),
    ],
)
def test_auth_and_scope_precede_durable_admission(rpc, fields, metadata, code, wire, echo):
    stub, queue, _ = rpc
    expect_error(
        lambda: stub.SubmitImportStream(frames(**fields), metadata=metadata, timeout=5),
        code,
        wire,
        echo,
    )
    wait_for_uploads(queue, 0)
    assert not queue._all()


def test_unauthenticated_stream_can_be_refused_before_the_first_frame(rpc):
    stub, queue, _ = rpc
    release = threading.Event()

    def delayed_header():
        if release.wait(10):
            yield header()

    call = stub.SubmitImportStream.future(delayed_header(), timeout=5)
    try:
        expect_error(call.result, grpc.StatusCode.UNAUTHENTICATED, "AUTH_REQUIRED", "")
    finally:
        release.set()
    assert not queue._all()


def test_cancelled_upload_discards_partial_file_without_spending_the_key(rpc):
    stub, queue, _ = rpc
    with before_eof(stub, queue) as (call, _):
        assert not queue._all()
        assert call.cancel()
        assert call.code() == grpc.StatusCode.CANCELLED
    wait_for_uploads(queue, 0)
    assert not queue._all()
    assert send(stub, frames(b"replacement")).job_id


def test_concurrent_streams_with_same_key_admit_one_job(rpc):
    stub, queue, runner = rpc
    with before_eof(stub, queue) as (first, end_first):
        with before_eof(stub, queue, pending=2) as (second, end_second):
            assert not queue._all()
            end_first.set()
            end_second.set()
            first_id = first.result(timeout=5).job.job_id
            assert second.result(timeout=5).job.job_id == first_id
    assert wait_job(stub, first_id).attempt == 1
    assert len(queue._all()) == len(runner.started) == 1
    wait_for_uploads(queue, 0)


def test_delete_during_upload_fences_final_admission(rpc):
    stub, queue, _ = rpc
    with before_eof(stub, queue) as (call, finish):
        assert not queue._all()
        absent(stub, deletion(document()))
        finish.set()
        expect_error(call.result, grpc.StatusCode.FAILED_PRECONDITION, "DOCUMENT_VERSION_DELETED")
    assert not queue._all()
    wait_for_uploads(queue, 0)


def test_stream_key_conflicts_across_mutations_and_replays_after_delete(rpc):
    stub, queue, runner = rpc
    job = send(stub, frames())
    wait_job(stub, job.job_id)
    control = dict(request_id="upload", workspace_id=WS, job_id=job.job_id)
    calls = [
        lambda: stub.SubmitImport(submit("upload"), metadata=auth(), timeout=5),
        lambda: stub.StopImport(pb.StopImportRequest(**control), metadata=auth(), timeout=5),
        lambda: stub.ResumeImport(pb.ResumeImportRequest(**control), metadata=auth(), timeout=5),
        lambda: stub.DeleteDocumentVersion(
            deletion(document(), "upload"), metadata=auth(), timeout=5
        ),
    ]
    for call in calls:
        expect_error(call, grpc.StatusCode.ALREADY_EXISTS, "REQUEST_ID_CONFLICT")
    absent(stub, deletion(document()))
    assert send(stub, frames()).job_id == job.job_id
    expect_error(
        lambda: send(stub, frames(request_id="fresh")),
        grpc.StatusCode.FAILED_PRECONDITION,
        "DOCUMENT_VERSION_DELETED",
        "fresh",
    )
    assert len(queue._all()) == len(runner.started) == 1


def test_unary_import_rpcs_hide_ledger_io_errors_and_allow_same_key_retry(rpc, monkeypatch):
    stub, queue, runner = rpc

    def retry_after_disk_error(method, request, io):
        operation = getattr(queue_module, io)
        failed = []

        def disk_io(path, *args):
            if (
                not failed
                and path.parent == queue.root / "jobs"
                and threading.current_thread() is not queue._thread
            ):
                failed.append(path)
                raise OSError(f"simulated disk error reading or writing {path}")
            return operation(path, *args)

        with monkeypatch.context() as fault:
            fault.setattr(queue_module, io, disk_io)
            expect_error(
                lambda: method(request, metadata=auth(), timeout=5),
                grpc.StatusCode.UNAVAILABLE,
                "ENGINE_UNAVAILABLE",
                request.request_id,
            )
        assert len(failed) == 1
        return method(request, metadata=auth(), timeout=5).job

    runner.outcome = "retryable_failed"
    job = retry_after_disk_error(stub.SubmitImport, submit("legacy-submit"), "_write")
    wait_job(stub, job.job_id, expected=pb.IMPORT_STATE_RETRYABLE_FAILED)
    scope = dict(workspace_id=WS, job_id=job.job_id)
    for method, request, io in (
        (stub.GetImport, pb.GetImportRequest(request_id="read", **scope), "_read"),
        (stub.StopImport, pb.StopImportRequest(request_id="stop", **scope), "_write"),
        (stub.ResumeImport, pb.ResumeImportRequest(request_id="resume", **scope), "_write"),
    ):
        runner.outcome = "succeeded"
        assert retry_after_disk_error(method, request, io).job_id == job.job_id
    assert wait_job(stub, job.job_id).attempt == 2
    assert len(queue._all()) == 1
