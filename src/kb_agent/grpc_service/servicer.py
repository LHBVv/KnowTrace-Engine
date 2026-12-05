"""EngineService over the engine's retrieval runtime, QA pipeline and run store.

#22 serves Retrieve, Answer (fixed pipeline and read-only agent, with history), GetRun and,
with a queue, the import RPCs. The agent strategy answers UNIMPLEMENTED on a pipeline without
the gRPC agent (agent.RequestLimitedAgent), which alone applies each request's AgentLimits. Scope checks are the same for every method:
request_id syntax first (an invalid ID is never echoed), then the single configured
workspace and knowledge base, otherwise NOT_FOUND as the contract requires. GetRun reads
frozen records without the question lock, so it stays readable while an answer runs.
"""

import queue
import re
import threading
import time
from contextlib import contextmanager

from kb_agent.domain.evidence import SourceReference
from kb_agent.grpc_service import runs
from kb_agent.grpc_service.agent import RequestLimitedAgent
from kb_agent.grpc_service.answer import (
    ANSWER_SECONDS,
    AnswerControl,
    agent_limits,
    checked_question,
    claims_checked,
    engine_request,
    run_key,
    with_history,
)
from kb_agent.grpc_service.errors import EngineFailure, abort, answer_code
from kb_agent.grpc_service.import_stream import receive_import
from kb_agent.grpc_service.sources import source_message
from kb_agent.observability import tracing
from kb_agent.qa.pipeline import PipelineError
from kb_agent.retrieval.runtime import RetrievalFailure
from kb_agent.storage.qa_runs import RunStoreError
from knowtrace.engine.v1 import engine_pb2, engine_pb2_grpc

REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TOP_K_DEFAULT, TOP_K_MAX = 5, 20
MAX_QUERY_CHARACTERS = 1000
RETRIEVAL_CODES = {
    "RETRIEVAL_TIMEOUT": "RETRIEVAL_TIMEOUT",
    "RETRIEVAL_CANCELLED": "RETRIEVAL_CANCELLED",
    "RETRIEVAL_NOT_READY": "ENGINE_NOT_READY",
    "LIBRARY_EMPTY": "ENGINE_NOT_READY",
    "TOOL_SESSION_BUSY": "ENGINE_BUSY",
    "QUESTION_TOO_LONG": "QUERY_INVALID",
}


def safe_request_id(value):
    """The caller's ID for error details, or empty when it is not even well formed."""
    return value if type(value) is str and REQUEST_ID.fullmatch(value) else ""


@contextmanager
def import_errors(context, request_id):
    """Keep storage and ledger failures inside the fixed import RPC contract."""
    try:
        yield
    except EngineFailure as failure:
        abort(context, failure)
    except (OSError, ValueError, KeyError, TypeError):
        abort(context, EngineFailure("ENGINE_NOT_READY", safe_request_id(request_id)))


class EngineServicer(engine_pb2_grpc.EngineServiceServicer):
    def __init__(
        self,
        worker,
        *,
        workspace_id,
        knowledge_base_id,
        pipeline=None,
        busy=None,
        clock=None,
        unhealthy=None,
        imports=None,
        checked_events=False,
    ):
        self.worker, self.pipeline = worker, pipeline
        # #96: EvidenceFound and ClaimChecked, only once every receiver understands them.
        self.checked_events = checked_events
        self.imports = imports
        # Called when the pipeline needs a restart, so health stops routing traffic here.
        self.unhealthy = unhealthy if unhealthy is not None else lambda: None
        self.workspace_id, self.knowledge_base_id = workspace_id, knowledge_base_id
        # Answer and Retrieve refuse while an import runs.
        if busy is None:
            busy = imports.busy if imports is not None else lambda: False
        self.busy = busy
        self.clock = clock if clock is not None else time.monotonic

    def _scope(self, request_id, workspace_id, knowledge_base_ids):
        if not REQUEST_ID.fullmatch(request_id):
            raise EngineFailure("REQUEST_ID_INVALID")
        if workspace_id != self.workspace_id:
            raise EngineFailure("WORKSPACE_NOT_FOUND", request_id)
        if list(knowledge_base_ids) != [self.knowledge_base_id]:
            raise EngineFailure("KNOWLEDGE_BASE_NOT_FOUND", request_id)

    def _ready(self):
        """Whether retrieval can serve; a library left unavailable gets one refresh first.

        The local API refreshes the library on every readiness poll, and nothing polls this
        service, so the next request reopens a library that became unavailable (a version
        change, a failed read) instead of every call refusing until a restart. One attempt
        per request and never while an import runs; a refresh that fails changes nothing.
        """
        if self.worker.ready:
            return True
        refresh = getattr(self.worker, "refresh", None)
        if callable(refresh) and not self.busy():
            try:
                refresh()
            except Exception:
                return False
        return self.worker.ready

    def Retrieve(self, request, context):
        try:
            return self._retrieve(request, context)
        except EngineFailure as failure:
            abort(context, failure)

    def _retrieve(self, request, context):
        # #23: the caller's trace, when its metadata carries one, takes the retrieval span.
        parent = tracing.extract(context.invocation_metadata())
        with tracing.attached(parent), tracing.span("grpc.retrieve") as current:
            try:
                return self._retrieve_in_trace(request, context)
            except EngineFailure as failure:
                tracing.fail(current, failure.code)
                raise

    def _retrieve_in_trace(self, request, context):
        self._scope(request.request_id, request.workspace_id, request.knowledge_base_ids)
        request_id, query = request.request_id, request.query
        if not 1 <= len(query.strip()) <= MAX_QUERY_CHARACTERS:
            raise EngineFailure("QUERY_INVALID", request_id)
        top_k = request.top_k or TOP_K_DEFAULT
        if top_k > TOP_K_MAX:
            raise EngineFailure("TOP_K_INVALID", request_id)
        if self.busy():
            raise EngineFailure("ENGINE_BUSY", request_id)
        if not self._ready():
            raise EngineFailure("ENGINE_NOT_READY", request_id)
        remaining = context.time_remaining()
        deadline = self.clock() + remaining if remaining is not None else None
        try:
            result = self.worker.search(
                query.strip(),
                top_k=top_k,
                deadline=deadline,
                cancelled=lambda: not context.is_active(),
            )
        except RetrievalFailure as exc:
            code = RETRIEVAL_CODES.get(exc.code, "RETRIEVAL_FAILED")
            raise EngineFailure(code, request_id) from None
        return engine_pb2.RetrieveResponse(
            request_id=request_id, chunks=list(chunks(result, self._documents(request_id)))
        )

    def Answer(self, request, context):
        try:
            yield from self._answer(request, context)
        except EngineFailure as failure:
            abort(context, failure)

    def _answer(self, request, context):
        self._scope(request.request_id, request.workspace_id, request.knowledge_base_ids)
        request_id = request.request_id
        question = checked_question(request)
        pipeline = self.pipeline
        agent = request.strategy == engine_pb2.STRATEGY_AGENT
        if agent and pipeline is not None and not isinstance(pipeline.agent, RequestLimitedAgent):
            raise EngineFailure("STRATEGY_NOT_SUPPORTED", request_id)
        if pipeline is None or pipeline.recovery_required or not self._ready():
            raise EngineFailure("ENGINE_NOT_READY", request_id)
        if self.busy():
            raise EngineFailure("ENGINE_BUSY", request_id)
        if not pipeline.gateway.ready():
            raise EngineFailure("MODEL_UNAVAILABLE", request_id)
        limits = agent_limits(request, pipeline.agent.limits) if agent else None
        identifier = run_key(self.workspace_id, request_id)
        binding = engine_request(request, context.invocation_metadata())
        working = with_history(request, question, self._company_names())
        if working != question:
            binding["question"] = question  # GetRun echoes what was asked.
        remaining = context.time_remaining()
        seconds = ANSWER_SECONDS if remaining is None else min(ANSWER_SECONDS, remaining)
        if not pipeline._busy.acquire(blocking=False):
            raise EngineFailure("ENGINE_BUSY", request_id)
        try:
            try:
                used = pipeline.store.exists(identifier)
            except RunStoreError:
                raise EngineFailure("ANSWER_FAILED", request_id) from None
            if used:
                raise EngineFailure("REQUEST_ID_CONFLICT", request_id)
            if seconds <= 0:
                raise EngineFailure("ANSWER_TIMEOUT", request_id)
            documents = self._documents(request_id)
            control = AnswerControl(
                identifier,
                seconds,
                binding,
                strategy="agent" if agent else "fixed",
                limits=limits,
                preview=self.checked_events,
            )
            threading.Thread(
                target=self._run_answer,
                args=(
                    pipeline,
                    working,
                    control,
                    request.support_check,
                    tracing.extract(context.invocation_metadata()),
                ),
                name="engine-answer",
                daemon=True,
            ).start()
        except BaseException:
            pipeline._busy.release()
            raise
        if not context.add_callback(control.rpc_ended):
            control.rpc_ended()
        while True:
            try:
                kind, value = control.events.get(timeout=0.05)
            except queue.Empty:
                if not context.is_active():
                    return  # The run stops at its next check; nobody reads further events.
                continue
            if kind == "done":
                break
            if kind == "evidence":
                yield engine_pb2.AnswerResponse(evidence_found=value)
                continue
            yield engine_pb2.AnswerResponse(stage=value)
        if value is not None:
            raise EngineFailure(answer_code(value), request_id)
        try:
            run = pipeline.store.load(identifier)
            result = runs.answer_result(run, documents=documents)
            final = runs.done(run, result, request_id)
        except (RunStoreError, KeyError, TypeError, ValueError):
            raise EngineFailure("ANSWER_FAILED", request_id) from None
        for citation in result.citations:
            yield engine_pb2.AnswerResponse(citation=citation)
        if self.checked_events:
            for claim in claims_checked(final.result):
                yield engine_pb2.AnswerResponse(claim_checked=claim)
        yield engine_pb2.AnswerResponse(done=final)

    def _run_answer(self, pipeline, question, control, support_check, parent=None):
        code = None
        try:
            # The answer runs in this thread: the caller's trace context is attached here.
            with tracing.attached(parent):
                pipeline.answer(
                    question,
                    strategy=control.strategy,
                    control=control,
                    _reserved=True,
                    support_check=support_check,
                )
        except PipelineError as exc:
            code = exc.code
        except Exception:
            code = "QA_FAILED"
        finally:
            if pipeline.recovery_required:
                self.unhealthy()
            control.done(code)

    def GetRun(self, request, context):
        try:
            return self._get_run(request)
        except EngineFailure as failure:
            abort(context, failure)

    def _get_run(self, request):
        request_id, target = request.request_id, request.target_request_id
        if not REQUEST_ID.fullmatch(request_id):
            raise EngineFailure("REQUEST_ID_INVALID")
        if request.workspace_id != self.workspace_id:
            raise EngineFailure("WORKSPACE_NOT_FOUND", request_id)
        if not REQUEST_ID.fullmatch(target):
            raise EngineFailure("REQUEST_ID_INVALID", request_id)
        pipeline = self.pipeline
        if pipeline is None:
            raise EngineFailure("RUN_NOT_FOUND", request_id)
        try:
            run = pipeline.store.load(run_key(self.workspace_id, target))
        except RunStoreError:
            raise EngineFailure("RUN_NOT_FOUND", request_id) from None
        binding = run.get("engine_request")
        if (
            type(binding) is not dict
            or binding.get("workspace_id") != self.workspace_id
            or binding.get("request_id") != target
        ):
            raise EngineFailure("RUN_NOT_FOUND", request_id)
        review = self._review(pipeline.library_access, run, request_id)
        try:
            sources = (entry["metadata"] for entry in run.get("sent_catalog", ()))
            return engine_pb2.GetRunResponse(
                run=runs.run_record(run, review, self._documents(request_id, sources))
            )
        except (KeyError, TypeError, ValueError):
            raise EngineFailure("RUN_NOT_FOUND", request_id) from None

    @staticmethod
    def _review(access, run, request_id):
        """Evidence IDs needing review; a deleted source blocks the whole record."""
        if access is None or not run.get("sent_catalog"):
            return frozenset()
        try:
            removed, review = access.citation_review(run)
        except Exception:
            raise EngineFailure("RUN_ACCESS_BLOCKED", request_id) from None
        if removed:
            raise EngineFailure("RUN_SOURCE_REMOVED", request_id)
        try:
            access.historical(run)  # Link/secret-path and conversation-deletion protections.
        except Exception:
            raise EngineFailure("RUN_ACCESS_BLOCKED", request_id) from None
        return frozenset(review)

    def _company_names(self):
        names = getattr(self.worker, "company_names", None)
        try:
            return names() if callable(names) else ()
        except Exception:
            return ()

    def _documents(self, request_id, frozen_sources=None):
        """Engine document IDs to the IDs a caller imported them under."""
        try:
            if self.imports is None:
                return None
            if frozen_sources is None:
                return self.imports.documents(live=True)
            return self.imports.documents(frozen_sources=frozen_sources)
        except (OSError, ValueError, KeyError, TypeError):
            raise EngineFailure("ENGINE_NOT_READY", request_id) from None

    def _import_scope(self, request, knowledge_base_id=None):
        """The checks of every import RPC; a job is only ever served in its own workspace."""
        if self.imports is None:
            raise EngineFailure("NOT_IMPLEMENTED", safe_request_id(request.request_id))
        if not REQUEST_ID.fullmatch(request.request_id):
            raise EngineFailure("REQUEST_ID_INVALID")
        if request.workspace_id != self.workspace_id:
            raise EngineFailure("WORKSPACE_NOT_FOUND", request.request_id)
        if knowledge_base_id is not None and knowledge_base_id != self.knowledge_base_id:
            raise EngineFailure("KNOWLEDGE_BASE_NOT_FOUND", request.request_id)
        if not self.imports.ready:
            # The gRPC port accepts calls while the library is warming. A stored receipt
            # is authoritative only after the queue verifies this process owns its scope.
            raise EngineFailure("ENGINE_NOT_READY", request.request_id)
        return self.imports

    def SubmitImport(self, request, context):
        with import_errors(context, request.request_id):
            queue = self._import_scope(request, request.knowledge_base_id)
            message = queue.message(queue.submit(request), request.request_id)
            return engine_pb2.SubmitImportResponse(job=message)

    def SubmitImportStream(self, request_iterator, context):
        try:
            return receive_import(request_iterator, self._import_scope, context.is_active)
        except EngineFailure as failure:
            abort(context, failure)

    def GetImport(self, request, context):
        with import_errors(context, request.request_id):
            queue = self._import_scope(request)
            job = queue.load(request.job_id, request.request_id)
            message = queue.message(job, request.request_id)
            return engine_pb2.GetImportResponse(job=message)

    def DeleteDocumentVersion(self, request, context):
        with import_errors(context, request.request_id):
            queue = self._import_scope(request, request.knowledge_base_id)
            queue.delete_version(request)
        return engine_pb2.DeleteDocumentVersionResponse(
            request_id=request.request_id,
            workspace_id=request.workspace_id,
            knowledge_base_id=request.knowledge_base_id,
            document_id=request.document_id,
            version=request.version,
            content_sha256=request.content_sha256,
            state=engine_pb2.DOCUMENT_VERSION_STATE_ABSENT,
        )

    def StopImport(self, request, context):
        with import_errors(context, request.request_id):
            queue = self._import_scope(request)
            job = queue.stop(request.request_id, request.job_id)
            message = queue.message(job, request.request_id)
            return engine_pb2.StopImportResponse(job=message)

    def ResumeImport(self, request, context):
        with import_errors(context, request.request_id):
            queue = self._import_scope(request)
            job = queue.resume(request.request_id, request.job_id)
            message = queue.message(job, request.request_id)
            return engine_pb2.ResumeImportResponse(job=message)


def chunks(result, documents=None):
    """RetrievedChunk per hit, best first; the hit's first segment names chunk and source."""
    first = {}
    for item in result.evidence:
        first.setdefault(item.parent_evidence_id, item)
    for index, row in enumerate(result.legacy_result()["results"], 1):
        item = first.get(f"E{index}")
        reference = (
            item.source
            if item is not None
            else SourceReference.from_record({**row["metadata"], "text": row["text"]})
        )
        yield engine_pb2.RetrievedChunk(
            chunk_id=item.chunk_id if item is not None else "",
            text=row["text"],
            source=source_message(row["metadata"], reference, documents),
        )
