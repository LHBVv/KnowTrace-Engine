"""Stage one streamed original and pass it to the import queue after verified EOF."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import grpc

from kb_agent.grpc_service.errors import EngineFailure
from kb_agent.grpc_service.imports import (
    IDENTIFIER,
    MAX_FILE_BYTES,
    MAX_REQUEST_BYTES,
    SHA256,
    safe_filename,
)
from kb_agent.storage.database import checked_local_path
from knowtrace.engine.v1 import engine_pb2

MAX_CHUNK_BYTES = 1024 * 1024


def _stage_chunks(frames, header, upload, active):
    request_id = header.request_id
    received = 0
    digest = hashlib.sha256()
    for frame in frames:
        if not active():
            raise EngineFailure("IMPORT_CANCELLED", request_id)
        if frame.ByteSize() > MAX_REQUEST_BYTES:
            raise EngineFailure("IMPORT_REQUEST_TOO_LARGE", request_id)
        if frame.WhichOneof("frame") != "chunk":
            raise EngineFailure("IMPORT_REQUEST_INVALID", request_id)
        chunk = frame.chunk
        data = chunk.data
        end = received + len(data)
        if len(data) > MAX_CHUNK_BYTES or end > MAX_FILE_BYTES:
            raise EngineFailure("IMPORT_REQUEST_TOO_LARGE", request_id)
        if not data or chunk.offset != received or end > header.size_bytes:
            raise EngineFailure("IMPORT_REQUEST_INVALID", request_id)
        upload.write(data)
        digest.update(data)
        received = end
    if not active():
        raise EngineFailure("IMPORT_CANCELLED", request_id)
    if received != header.size_bytes or digest.hexdigest() != header.content_sha256:
        raise EngineFailure("IMPORT_REQUEST_INVALID", request_id)
    upload.flush()
    os.fsync(upload.fileno())


def receive_import(frames, check_scope, active):
    request_id = ""
    try:
        frames = iter(frames)
        first = next(frames, None)
        if not active():
            raise EngineFailure("IMPORT_CANCELLED")
        if first is None or first.WhichOneof("frame") != "header":
            raise EngineFailure("IMPORT_REQUEST_INVALID")
        header = first.header
        queue = check_scope(header, header.knowledge_base_id)
        request_id = header.request_id
        if first.ByteSize() > MAX_REQUEST_BYTES or header.size_bytes > MAX_FILE_BYTES:
            raise EngineFailure("IMPORT_REQUEST_TOO_LARGE", request_id)
        if (
            not IDENTIFIER.fullmatch(header.document_id)
            or not IDENTIFIER.fullmatch(header.version)
            or safe_filename(header.filename) is None
            or not SHA256.fullmatch(header.content_sha256)
        ):
            raise EngineFailure("IMPORT_REQUEST_INVALID", request_id)
        with NamedTemporaryFile(
            dir=checked_local_path(queue.root / "uploads"),
            prefix="import-",
            suffix=".part",
            delete_on_close=False,
        ) as upload:
            _stage_chunks(frames, header, upload, active)
            # Windows requires a closed handle to move this file into the job.
            # The context removes it on failure or when replay reuses an older job.
            upload.close()
            job = queue.submit_stream(header, Path(upload.name), active=active)
        return engine_pb2.SubmitImportStreamResponse(job=queue.message(job, request_id))
    except EngineFailure:
        raise
    except grpc.RpcError:
        raise EngineFailure("IMPORT_CANCELLED", request_id) from None
    except Exception:
        # A transport, staging or queue failure must never expose a local path.
        raise EngineFailure("ENGINE_NOT_READY", request_id) from None
