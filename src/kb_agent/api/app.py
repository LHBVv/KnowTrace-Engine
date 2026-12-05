"""Loopback-only, single-generation API with an explicit corpus mode."""

import asyncio
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from kb_agent import __version__
from kb_agent.api.conversations import memory_router as project_memory_router
from kb_agent.api.conversations import router as conversation_router
from kb_agent.api.library import router as library_router
from kb_agent.api.models import (
    AnswerResponse,
    CitationBoxesResponse,
    CitationLookupResponse,
    ErrorResponse,
    QuestionTaskResponse,
    TaskDiscoveryResponse,
    TaskQuestionResponse,
)
from kb_agent.api.multi_agent import STATUS as SUPERVISOR_STATUS
from kb_agent.api.multi_agent import router as supervisor_router
from kb_agent.api.network import ERRORS as NETWORK_ERRORS
from kb_agent.api.network import QueryBody
from kb_agent.api.network import router as network_router
from kb_agent.api.reports import STATUS as REPORT_STATUS
from kb_agent.api.reports import router as report_router
from kb_agent.api.support import router as support_router
from kb_agent.config import LocalSettings
from kb_agent.llm.factory import create_gateway
from kb_agent.management.library import LibraryService
from kb_agent.network.control import WebError
from kb_agent.network.policy import NetworkPolicyError
from kb_agent.network.service import capabilities as network_capabilities
from kb_agent.qa.conversations import ConversationError, ConversationService
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.pipeline import PipelineError, QAPipeline
from kb_agent.qa.tasks import QuestionTasks
from kb_agent.retrieval.library import LIBRARY_ERRORS
from kb_agent.retrieval.runtime import RetrievalRuntime
from kb_agent.storage.qa_runs import RunStore, RunStoreError
from kb_agent.web.routes import router as web_router
from kb_agent.workflows.multi_agent import SupervisorError
from kb_agent.workflows.report import ReportError


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Empty question")
        return value.strip()


class TaskQuestion(Question):
    # auto (default since #112): the engine picks by the kind of question, and a library
    # without an agent answers through the fixed flow.
    strategy: Literal["fixed", "agent", "auto"] = "auto"
    network: QueryBody | None = None
    conversation_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class EmptyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class LocalBoundary:
    """Enforce numeric loopback Host and same origin before parsing any body.

    This is not OS user authentication. Local processes may access the API.
    """

    def __init__(self, app, port):
        self.app = app
        self.authority = f"127.0.0.1:{port}"

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {}
        for key, value in scope["headers"]:
            name = key.decode("latin-1").lower()
            if name in headers:
                await JSONResponse({"error_code": "REQUEST_INVALID"}, 400)(scope, receive, send)
                return
            headers[name] = value.decode("latin-1")
        if (
            headers.get("host") != self.authority
            or headers.get("origin", "http://" + self.authority) != "http://" + self.authority
            or headers.get("sec-fetch-site") == "cross-site"
        ):
            await JSONResponse({"error_code": "LOCAL_ACCESS_ONLY"}, 403)(scope, receive, send)
            return
        if scope["method"] in {"POST", "PATCH", "DELETE"}:
            if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                await JSONResponse({"error_code": "JSON_REQUIRED"}, 415)(scope, receive, send)
                return
            data = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                data.extend(message.get("body", b""))
                if len(data) > 8192:
                    await JSONResponse({"error_code": "REQUEST_TOO_LARGE"}, 413)(
                        scope, receive, send
                    )
                    return
                if not message.get("more_body", False):
                    break
            consumed = False
            original_receive = receive

            async def bounded_receive():
                nonlocal consumed
                if not consumed:
                    consumed = True
                    return {"type": "http.request", "body": bytes(data), "more_body": False}
                return await original_receive()

            receive = bounded_receive

        async def private_send(message):
            if message["type"] == "http.response.start":
                message["headers"] += [
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                ]
            await send(message)

        await self.app(scope, receive, private_send)


def create_app(
    settings=None,
    *,
    worker=None,
    gateway=None,
    store=None,
    library=None,
    corpus="builtin-synthetic-v1",
    agent=None,
    enable_agent=False,
    network=None,
):
    if corpus not in {"library", "builtin-synthetic-v1"}:
        raise ValueError("Unknown corpus")
    settings = settings or LocalSettings()
    from kb_agent.observability import tracing

    tracing.configure(settings)  # #23: no-op unless tracing = "file"
    worker = worker if worker is not None else RetrievalRuntime(settings, corpus=corpus)
    gateway = gateway if gateway is not None else create_gateway(settings)
    store = store if store is not None else RunStore(settings.data_dir / "app-runs")
    activity = threading.Lock()
    tasks_enabled = corpus == "library" and settings.retrieval_profile != "legacy-small"
    if enable_agent:
        if not tasks_enabled:
            raise ValueError("Agent mode requires a persistent modern library")
        from kb_agent.agents.loop import AgentLimits, PlannerLoop
        from kb_agent.agents.planner import LocalPlanner

        agent = (
            agent
            if agent is not None
            else PlannerLoop(
                LocalPlanner(settings, gateway=gateway), limits=AgentLimits.from_settings(settings)
            )
        )
    pipeline = QAPipeline(
        worker,
        gateway,
        store,
        settings,
        activity_lock=activity,
        corpus=corpus,
        library_access=LibraryAccess(settings) if corpus == "library" else None,
        agent=agent,
        network=network,
        network_admission=isinstance(library, LibraryService)
        and library.settings.data_dir == settings.data_dir
        and enable_agent,
    )
    if library is not None:
        library.bind(activity, worker)
        library._run_store = store
    tasks = QuestionTasks(pipeline, network=network)
    conversations = ConversationService(pipeline, library)
    pipeline.conversations = conversations
    # K7 (#44): briefings over the library's fixed flow; a test corpus has none.
    reports = supervisor = None
    if tasks_enabled:
        from kb_agent.workflows.service import ReportService, SupervisorService

        reports = ReportService(pipeline, settings.data_dir / "reports")
        # K7 (#45): compound questions split among specialist agents.
        supervisor = SupervisorService(pipeline, settings.data_dir / "multi-agent")

    @asynccontextmanager
    async def lifespan(app):
        if library is not None:
            await run_in_threadpool(library.initialize)

        def initialize():
            try:
                if library is not None and not library._initialized:
                    return
                # A record can only be "started" while its process is alive, so
                # anything still started now belongs to a run this process lost.
                settle = getattr(store, "settle_interrupted", None)
                if callable(settle):
                    settle()
                worker.start()
            except Exception:
                # Health remains available for diagnosis; ready stays false.
                app.state.worker_failed = True
            finally:
                activity.release()
                app.state.initialized = True

        app.state.worker_failed = False
        # Reserve before exposing routes, including before the task is scheduled.
        # Initialization holds the shared gate until the actual model call returns.
        activity.acquire()
        initialization = asyncio.create_task(run_in_threadpool(initialize))
        try:
            yield
        finally:
            tasks.stop()
            failed = False
            for service in (reports, supervisor):
                if service is None:
                    continue
                try:
                    await run_in_threadpool(service.close)
                except Exception:
                    failed = True
            # Signal network cancellation, then wait for work before closing the
            # shared index. Cooperative cancellation cannot kill model/SDK calls.
            for owner in (network, tasks):
                if owner is not None:
                    try:
                        await run_in_threadpool(owner.close)
                    except Exception:
                        failed = True
            settled, _ = await asyncio.wait({initialization}, timeout=10)
            failed |= not settled
            if library is not None:
                try:
                    await run_in_threadpool(library.close, retain_lease=True, close_retrieval=False)
                except Exception:
                    failed = True
            if not failed:
                try:
                    await run_in_threadpool(worker.close)
                except Exception:
                    failed = True
            if library is not None and not failed:
                await run_in_threadpool(library.close, close_retrieval=False)
            if failed:
                raise PipelineError("QA_CLEANUP_FAILED")

    app = FastAPI(
        title="KnowTrace API",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url="/openapi.json",
    )
    app.state.pipeline = pipeline
    app.state.library = library
    app.state.question_tasks = tasks
    app.state.network = network
    app.state.conversations = conversations
    app.state.reports = reports
    app.state.supervisor = supervisor
    app.state.initialized = False
    app.add_middleware(LocalBoundary, port=settings.api_port)
    app.include_router(web_router)
    app.include_router(library_router)
    app.include_router(support_router)
    app.include_router(network_router)
    app.include_router(conversation_router)
    app.include_router(project_memory_router)
    app.include_router(report_router)
    app.include_router(supervisor_router)

    @app.exception_handler(ConversationError)
    async def conversation_error(request: Request, exc):
        status = (
            404
            if exc.code == "CONVERSATION_NOT_FOUND"
            else 409
            if exc.code
            in {"CONVERSATION_CHANGED", "CONVERSATION_CONFLICT", "CONVERSATION_CONTEXT_UNAVAILABLE"}
            else 503
            if exc.code == "CONVERSATION_UNAVAILABLE"
            else 422
            if exc.code == "CONVERSATION_INVALID"
            else 500
        )
        return JSONResponse({"error_code": exc.code}, status_code=status)

    @app.exception_handler(SupervisorError)
    async def supervisor_error(request: Request, exc):
        return JSONResponse(
            {"error_code": exc.code}, status_code=SUPERVISOR_STATUS.get(exc.code, 422)
        )

    @app.exception_handler(ReportError)
    async def report_error(request: Request, exc):
        return JSONResponse({"error_code": exc.code}, status_code=REPORT_STATUS.get(exc.code, 422))

    @app.exception_handler(WebError)
    @app.exception_handler(NetworkPolicyError)
    async def network_error(request: Request, exc):
        code = exc.code if exc.code in NETWORK_ERRORS else "WEB_SUBMISSION_FAILED"
        status = 503 if code in {"WEB_SETTINGS_UNAVAILABLE", "WEB_QA_UNAVAILABLE"} else 409
        return JSONResponse({"error_code": code}, status_code=status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc):
        return JSONResponse({"error_code": "REQUEST_INVALID"}, status_code=422)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc):
        return JSONResponse(
            {"error_code": "NOT_FOUND" if exc.status_code == 404 else "REQUEST_INVALID"},
            status_code=exc.status_code,
        )

    @app.exception_handler(PipelineError)
    async def pipeline_error(request: Request, exc):
        status = (
            403
            if exc.code == "WEB_ACCESS_BLOCKED"
            else 429
            if exc.code in {"QA_BUSY", "LLM_RATE_LIMITED"}
            else 503
            if exc.code
            in {
                "QA_NOT_READY",
                "RETRIEVAL_NOT_READY",
                "RETRIEVAL_FAILED",
                "LLM_CONNECTION_FAILED",
                "LLM_NOT_READY",
                "LLM_CONFIGURATION_REQUIRED",
                "LLM_AUTH_FAILED",
                *LIBRARY_ERRORS,
            }
            else 504
            if exc.code in {"RETRIEVAL_TIMEOUT", "LLM_TIMEOUT", "AGENT_TIME_LIMIT", "QA_TIMEOUT"}
            else 409
            if exc.code
            in {"AGENT_CANCELLED", "RETRIEVAL_CANCELLED", "LLM_CANCELLED", "QA_CANCELLED"}
            else 422
            if exc.code
            in {
                "QUESTION_INVALID",
                "QUESTION_OUT_OF_SCOPE",
                "QUESTION_TOO_LONG",
                "LLM_CONTEXT_EXCEEDED",
                "QA_STRATEGY_INVALID",
            }
            else 500
            if exc.code in {"RUN_STORAGE_FAILED", "QA_FAILED"}
            else 502
        )
        return JSONResponse(
            dict(error_code=exc.code, request_id=exc.request_id), status_code=status
        )

    @app.exception_handler(RunStoreError)
    async def missing_run(request: Request, exc):
        return JSONResponse(
            {"error_code": "RUN_DELETED" if str(exc) == "RUN_DELETED" else "RUN_NOT_FOUND"},
            status_code=404,
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc):
        return JSONResponse({"error_code": "QA_FAILED"}, status_code=500)

    @app.get("/health")
    def health():
        return {"status": "ok", "corpus": corpus, "initialized": app.state.initialized}

    @app.get("/ready")
    def ready():
        if hasattr(worker, "refresh"):
            worker.refresh()
        index_ready = worker.ready
        model_ready = not pipeline.recovery_required and gateway.ready()
        importing = library is not None and library.busy
        available = index_ready and model_ready and not importing
        return JSONResponse(
            dict(
                ready=available,
                index_ready=index_ready,
                model_ready=model_ready,
                busy=pipeline.busy,
                importing=importing,
                corpus=corpus,
                library=getattr(worker, "library_status", None) if corpus == "library" else None,
                qa_tasks=dict(
                    enabled=tasks_enabled,
                    strategies=["auto", "fixed", "agent"] if agent is not None else ["fixed"],
                    default_strategy="auto" if agent is not None else "fixed",
                ),
                requires_restart=pipeline.recovery_required,
                conversations=dict(enabled=tasks_enabled and conversations.supported),
                network=network_capabilities(
                    network is not None, network_qa=pipeline.network_supported
                ),
            ),
            status_code=200 if available else 503,
        )

    @app.post(
        "/qa",
        response_model=AnswerResponse,
        responses={
            code: {"model": ErrorResponse} for code in (403, 413, 415, 422, 429, 500, 502, 503, 504)
        },
    )
    def answer(body: Question):
        return pipeline.answer(body.question, **({"strategy": "fixed"} if enable_agent else {}))

    @app.post("/qa/tasks", response_model=QuestionTaskResponse, status_code=202)
    def start_question(body: TaskQuestion):
        if not tasks_enabled:
            raise PipelineError("QA_STRATEGY_INVALID")
        return tasks.submit(
            body.question,
            pipeline.resolve_strategy(body.question, body.strategy),
            conversation_id=body.conversation_id,
            network=body.network.model_dump() if body.network is not None else None,
        )

    @app.get("/qa/tasks", response_model=TaskDiscoveryResponse)
    def latest_question():
        return dict(task=tasks.latest() if tasks_enabled else None)

    @app.get("/qa/tasks/{task_id}/question", response_model=TaskQuestionResponse)
    def saved_question(task_id: str):
        if not tasks_enabled:
            raise PipelineError("QA_STRATEGY_INVALID")
        return tasks.question(task_id)

    @app.get("/qa/tasks/{task_id}", response_model=QuestionTaskResponse)
    def question_progress(task_id: str):
        return tasks.read(task_id)

    @app.post("/qa/tasks/{task_id}/cancel", response_model=QuestionTaskResponse)
    def cancel_question(task_id: str, body: EmptyRequest):
        return tasks.cancel(task_id)

    @app.get("/runs/{request_id}/citations/{evidence_id}", response_model=CitationLookupResponse)
    def citation(request_id: str, evidence_id: str):
        if not activity.acquire(blocking=False):
            raise PipelineError("QA_BUSY")
        try:
            return pipeline.citation(request_id, evidence_id)
        finally:
            activity.release()

    @app.get(
        "/runs/{request_id}/citations/{evidence_id}/boxes", response_model=CitationBoxesResponse
    )
    def citation_boxes(request_id: str, evidence_id: str):
        # #97: the same checks as the citation itself, then its place on the original page.
        if not activity.acquire(blocking=False):
            raise PipelineError("QA_BUSY")
        try:
            citation = pipeline.citation(request_id, evidence_id)
            if corpus != "library":
                return dict(page=citation["source"].get("page"), found=False, boxes=[])
            from kb_agent.qa.citation_boxes import citation_boxes as boxes

            return boxes(settings, citation)
        finally:
            activity.release()

    @app.get("/runs/{request_id}/network-usage")
    def network_usage(request_id: str):
        # Numeric counters only; never grants access to failed/revoked content.
        return pipeline.network_usage(request_id)

    @app.get("/runs/{request_id}/trace")
    def trace(request_id: str):
        if not activity.acquire(blocking=False):
            raise PipelineError("QA_BUSY")
        try:
            return pipeline.trace(request_id)
        finally:
            activity.release()

    @app.get("/runs/{request_id}/process")
    def process(request_id: str):
        if not activity.acquire(blocking=False):
            raise PipelineError("QA_BUSY")
        try:
            return pipeline.process(request_id)
        finally:
            activity.release()

    return app
