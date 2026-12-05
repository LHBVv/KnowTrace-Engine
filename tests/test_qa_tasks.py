"""Owned question tasks against a shared retriever with synthetic data."""

import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_loop import SEARCH, ScriptPlanner, finish_previous, read_previous
from test_agent_runtime import pipe as pipe_fixture
from test_library import until
from test_library_qa import checkpoint_reranker
from test_library_qa import library as library_fixture
from test_qa_api import FakeGateway

from kb_agent.agents.loop import AgentLimits, PlannerLoop
from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.llm.gateway import GatewayError
from kb_agent.qa.pipeline import PipelineError
from kb_agent.qa.tasks import RequestControl
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.runtime import RetrievalRuntime
from kb_agent.storage.catalog import Catalog

pipe, library = pipe_fixture, library_fixture
QUESTION = "自编库存 AX-17 要求"


class BoundedGateway(FakeGateway):
    def __init__(self, pause=None):
        super().__init__()
        self.pause, self.entered = pause, threading.Event()

    def complete_bounded(self, payload, *, cancelled, observer, **kwargs):
        if self.pause != "preflight":
            observer(True)
        self.entered.set()
        if self.pause is not None:
            until(cancelled)
            raise GatewayError("LLM_CANCELLED")
        result = self.complete_with_metadata(payload)
        observer(False)
        return result


class PausedPlanner:
    def __init__(self, hold=False):
        self.entered, self.release = threading.Event(), threading.Event()
        self.hold = hold

    def plan(self, *args, cancelled, **kwargs):
        self.entered.set()
        until(cancelled)
        if self.hold:
            assert self.release.wait(3)
        raise GatewayError("LLM_CANCELLED")


def application(pipe, *, planner=None, gateway=None, **kwargs):
    settings, start = pipe
    worker = start()
    planner = planner or ScriptPlanner([SEARCH, read_previous, finish_previous] * 3)
    gateway = gateway or BoundedGateway()
    app = create_app(
        settings,
        worker=worker,
        gateway=gateway,
        corpus="library",
        agent=PlannerLoop(planner),
        enable_agent=True,
        **kwargs,
    )
    return app, worker, gateway, planner


def settled(client, identifier):
    result = []

    def check():
        response = client.get(f"/qa/tasks/{identifier}")
        if response.status_code == 429:
            return False
        assert response.status_code == 200, response.text
        if response.json()["state"] not in {"completed", "cancelled", "failed"}:
            return False
        result.append(response.json())
        return True

    until(check)
    return result[0]


def submit(client, **kwargs):
    response = client.post("/qa/tasks", json={"question": QUESTION, **kwargs})
    assert response.status_code == 202, response.text
    return response.json()["task_id"]


def test_auto_default_routes_a_lookup_to_fixed_and_opt_in_agent_with_live_result(pipe):
    app, worker, gateway, planner = application(pipe)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        capability = client.get("/ready").json()["qa_tasks"]
        assert capability == dict(
            enabled=True, strategies=["auto", "fixed", "agent"], default_strategy="auto"
        )
        for strategy in (None, "agent"):
            identifier = submit(client, **({"strategy": strategy} if strategy else {}))
            view = settled(client, identifier)
            assert view["state"] == "completed" and view["request_id"] == identifier
            assert view["strategy"] == (strategy or "fixed")
            assert view["result"]["request_id"] == identifier
            assert view["requires_restart"] is False
            trace = client.get(f"/runs/{identifier}/trace").json()
            assert trace["qa_mode"] == (strategy or "fixed")
            assert ("agent" in trace) == bool(strategy)
            metadata = {k: v for k, v in view.items() if k != "result"}
            assert QUESTION not in json.dumps(metadata, ensure_ascii=False)
            assert str(app.state.pipeline.settings.data_dir) not in json.dumps(view)
            assert "sent_payload" not in view and "source_path" not in json.dumps(view)
        # The old synchronous desktop endpoint keeps its original fixed default.
        previous = len(planner.calls)
        response = client.post("/qa", json={"question": QUESTION})
        assert response.status_code == 200, response.text
        assert len(planner.calls) == previous and len(gateway.calls) == 3
        with Catalog(app.state.pipeline.settings.data_dir) as catalog:
            doc_id = catalog.snapshot().records()[0]["doc_id"]
            catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (doc_id,))
            catalog._connection.commit()
        blocked = client.get(f"/qa/tasks/{identifier}")
        assert (
            blocked.status_code == 503 and blocked.json()["error_code"] == "LIBRARY_ACCESS_BLOCKED"
        )
    assert worker._backend is None and not worker.active


@pytest.mark.parametrize(
    "body",
    [
        {"question": " "},
        {"question": "a" * 1001},
        {"question": QUESTION, "strategy": "internet"},
        {"question": QUESTION, "strategy": True},
        {"question": QUESTION, "source_path": "unexpected"},
    ],
)
def test_invalid_task_body_never_owns_activity(pipe, body):
    app, _, gateway, _ = application(pipe)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        assert client.post("/qa/tasks", json=body).status_code == 422
        assert not app.state.pipeline.busy and not gateway.calls
        assert client.get("/qa/tasks/" + "f" * 32).status_code == 404
        assert client.post("/qa/tasks/" + "f" * 32 + "/cancel", json={}).status_code == 404
        for question in (" ", "a" * 1001, None):
            with pytest.raises(PipelineError, match="QUESTION_INVALID"):
                app.state.question_tasks.submit(question, "fixed")
            assert not app.state.pipeline.busy


def test_cancel_is_owned_waits_for_cleanup_and_old_id_cannot_cancel_next_task(pipe):
    planner = PausedPlanner(hold=True)
    app, worker, gateway, _ = application(pipe, planner=planner)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        identifier = submit(client, strategy="agent")
        assert planner.entered.wait(2)
        view = client.get(f"/qa/tasks/{identifier}").json()
        assert view["stage"] == "agent_plan" and view["step"] == 1
        assert (
            client.post(f"/qa/tasks/{identifier}/cancel", json={"extra": True}).status_code == 422
        )
        cancel = client.post(f"/qa/tasks/{identifier}/cancel", json={}).json()
        assert cancel["state"] == "cancelling" and cancel["cancel_requested"]
        assert client.post("/qa/tasks", json={"question": QUESTION}).status_code == 429
        assert client.post("/qa", json={"question": QUESTION}).status_code == 429
        assert not app.state.pipeline._busy.acquire(blocking=False)
        assert not gateway.calls and worker.active
        planner.release.set()
        terminal = settled(client, identifier)
        assert terminal["state"] == "cancelled" and terminal["result"] is None
        assert terminal["error_code"] == "QA_CANCELLED" and not terminal["requires_restart"]
        assert not app.state.pipeline.busy and not worker.active
        app.state.pipeline.agent = PlannerLoop(
            ScriptPlanner([SEARCH, read_previous, finish_previous])
        )
        new_id = submit(client, strategy="agent")
        assert client.post(f"/qa/tasks/{identifier}/cancel", json={}).json()["state"] == "cancelled"
        assert settled(client, new_id)["state"] == "completed" and new_id != identifier


@pytest.mark.parametrize("phase", ["preflight", "generation"])
def test_cancel_model_preflight_or_generation_preserves_resource_boundary(pipe, phase):
    # #22 0f: a cancel during generation no longer asks for a restart either.
    app, worker, gateway, _ = application(pipe, gateway=BoundedGateway(pause=phase))
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        identifier = submit(client)
        assert gateway.entered.wait(2)
        client.post(f"/qa/tasks/{identifier}/cancel", json={})
        view = settled(client, identifier)
        assert view["state"] == "cancelled" and view["error_code"] == "QA_CANCELLED"
        assert view["requires_restart"] is False and not app.state.pipeline.busy
        assert not gateway.calls and not worker.active
        ready = client.get("/ready")
        assert ready.json()["requires_restart"] is False and ready.status_code == 200
        gateway.pause = None
        assert settled(client, submit(client))["state"] == "completed"


def test_request_deadline_includes_first_stage_and_releases_idle_models(pipe, monkeypatch):
    app, _, gateway, _ = application(pipe)
    monkeypatch.setattr(
        "kb_agent.qa.tasks.RequestControl", lambda strategy: RequestControl(strategy, seconds=-1)
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        view = settled(client, submit(client))
        assert view["state"] == "failed" and view["error_code"] == "QA_TIMEOUT"
        assert not view["requires_restart"] and not app.state.pipeline.busy and not gateway.calls


def test_cancel_after_commit_claim_does_not_revoke_saved_answer(pipe, monkeypatch):
    app, _, _, _ = application(pipe)
    entered, release = threading.Event(), threading.Event()
    original = app.state.pipeline.store.save

    def save(run):
        if run["state"] == "completed":
            entered.set()
            assert release.wait(3)
        return original(run)

    monkeypatch.setattr(app.state.pipeline.store, "save", save)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        identifier = submit(client)
        assert entered.wait(2)
        view = client.post(f"/qa/tasks/{identifier}/cancel", json={}).json()
        assert view["stage"] == "saving" and not view["cancel_requested"]
        release.set()
        assert settled(client, identifier)["state"] == "completed"


def test_shutdown_waits_for_question_then_closes_index_before_releasing_owner(pipe, monkeypatch):
    events = []

    class LibraryOwner:
        _initialized, busy = False, False

        def bind(self, *args):
            pass

        def initialize(self):
            self._initialized = True

        def close(self, *, retain_lease=False, close_retrieval=True):
            assert app.state.question_tasks._active is None
            assert not worker.active
            assert close_retrieval is False
            if retain_lease:
                assert worker._backend is not None
                events.append("imports-stopped")
            else:
                assert worker._backend is None
                events.append("owner-released")
                self._initialized = False

    owner = LibraryOwner()
    app, worker, gateway, _ = application(pipe, planner=PausedPlanner(), library=owner)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        backend = worker._backend
        close = backend.close

        def close_index():
            assert app.state.question_tasks._active is None and not worker.active
            events.append("index-closed")
            close()

        monkeypatch.setattr(backend, "close", close_index)
        identifier = submit(client, strategy="agent")
        until(lambda: app.state.question_tasks.read(identifier)["stage"] == "agent_plan")
    assert app.state.question_tasks._active is None
    assert not owner._initialized
    assert worker._backend is None and not gateway.calls
    assert events == ["imports-stopped", "index-closed", "owner-released"]
    assert app.state.question_tasks.read(identifier)["state"] == "cancelled"
    with pytest.raises(PipelineError, match="QA_BUSY"):
        app.state.question_tasks.submit(QUESTION, "fixed")


def test_shutdown_waits_for_in_progress_initialization_before_closing_index(pipe, monkeypatch):
    settings, start = pipe
    worker = start()
    backend = worker.factory(settings)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    initialize, close = backend.initialize, backend.close
    events, errors = [], []

    def initializing():
        entered.set()
        assert release.wait(5)
        initialize()
        events.append("initialized")

    def closing():
        assert not worker.active
        events.append("index-closed")
        close()

    monkeypatch.setattr(backend, "initialize", initializing)
    monkeypatch.setattr(backend, "close", closing)
    app = create_app(settings, worker=worker, gateway=BoundedGateway(), corpus="library")
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    client.__enter__()

    def shutdown():
        try:
            client.__exit__(None, None, None)
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    thread = threading.Thread(target=shutdown)
    try:
        assert entered.wait(2)
        thread.start()
        assert not finished.wait(0.05)
        assert worker.active and worker._backend is backend
        assert app.state.pipeline.busy and "index-closed" not in events
    finally:
        release.set()
        if thread.ident is None:
            client.__exit__(None, None, None)
        else:
            thread.join(5)
    assert finished.is_set() and not thread.is_alive()
    if errors:
        raise errors[0]
    assert events == ["initialized", "index-closed"]
    assert worker._backend is None and not worker.active


def test_cancel_during_fixed_retrieval_keeps_index_and_gate_until_late_call_returns(
    pipe, monkeypatch
):
    settings, start = pipe
    worker, gateway = start("slow-query"), BoundedGateway()
    app = create_app(settings, worker=worker, gateway=gateway, corpus="library", enable_agent=True)
    saved = []
    save = app.state.pipeline.store.save

    def observe_save(run):
        saved.append(run["state"])
        return save(run)

    monkeypatch.setattr(app.state.pipeline.store, "save", observe_save)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        identifier = submit(client)
        try:
            assert worker.entered.wait(2)
            backend = worker._backend
            assert worker.active and backend._service is not None
            cancel = client.post(f"/qa/tasks/{identifier}/cancel", json={}).json()
            assert cancel["state"] == "cancelling"
            assert worker.active and app.state.pipeline.busy
            assert worker._backend is backend and backend._service is not None
            assert not gateway.calls and "completed" not in saved
            assert client.post("/qa/tasks", json={"question": QUESTION}).status_code == 429
        finally:
            worker.release.set()
        view = settled(client, identifier)
        assert view["state"] == "cancelled" and view["error_code"] == "QA_CANCELLED"
        assert worker._backend is backend and backend._service is not None
        assert not worker.active and not gateway.calls
        assert "completed" not in saved
        assert not app.state.pipeline.busy and not app.state.pipeline.recovery_required
        assert client.get("/ready").status_code == 200 and worker.ready
        assert settled(client, submit(client))["state"] == "completed"


def test_cancel_inside_reranking_leaves_the_library_ready_without_a_refresh(library):
    """#22: the library is ready by itself afterwards; /ready no longer has to reopen it."""
    settings, embedding, indexes, _ = library
    entered, stopped = threading.Event(), []
    settings = LocalSettings(**(settings.model_dump() | {"rerank_enabled": True}))
    worker = RetrievalRuntime(
        settings,
        corpus="library",
        factory=lambda s: LibraryRetriever(
            s,
            embedder=embedding,
            indexes=indexes,
            reranker_factory=checkpoint_reranker(entered, stopped),
        ),
    )
    gateway = BoundedGateway()
    app = create_app(settings, worker=worker, gateway=gateway, corpus="library")
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: worker.ready)
        identifier = submit(client)
        assert entered.wait(10)
        client.post(f"/qa/tasks/{identifier}/cancel", json={})
        view = settled(client, identifier)
        assert view["state"] == "cancelled" and view["error_code"] == "QA_CANCELLED"
        assert stopped == ["RETRIEVAL_CANCELLED"] and not gateway.calls
        assert worker.ready and worker.library_status["state"] == "ready"
        assert settled(client, submit(client))["state"] == "completed"


def test_planner_time_running_out_inside_a_planning_call_now_falls_back(pipe):
    """#22 rule B over HTTP: the task answers from one fixed retrieval instead of failing."""

    class LatePlanner:
        def __init__(self):
            self.calls = 0

        def plan(self, question, observations, *, deadline, cancelled, **kwargs):
            self.calls += 1
            while time.monotonic() < deadline and not cancelled():
                time.sleep(0.01)
            raise GatewayError("LLM_TIMEOUT")  # The gateway gives up at the planner's deadline.

    settings, start = pipe
    worker, gateway, planner = start(), BoundedGateway(), LatePlanner()
    app = create_app(
        settings,
        worker=worker,
        gateway=gateway,
        corpus="library",
        agent=PlannerLoop(planner, limits=AgentLimits(seconds=0.3)),
        enable_agent=True,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        view = settled(client, submit(client, strategy="agent"))
        assert view["state"] == "completed" and view["result"]["claims"]
        trace = client.get(f"/runs/{view['request_id']}/trace").json()
        assert trace["agent"]["mode"] == "fallback"
        reasons = [t["reason"] for t in trace["trace"] if t["stage"] == "agent_fallback"]
        assert reasons == ["AGENT_TIME_LIMIT"]
        assert planner.calls == 1 and len(gateway.calls) == 1


def test_unconfirmed_retrieval_cleanup_preserves_lease_and_reports_failure(pipe, monkeypatch):
    app, worker, gateway, _ = application(pipe)
    open_session = worker.tool_session
    held = []

    def unconfirmed_session(**kwargs):
        session = open_session(**kwargs)
        close = session.session.close

        def fail_close():
            raise RuntimeError("synthetic cleanup failure")

        monkeypatch.setattr(session.session, "close", fail_close)
        held.append((session, close))
        return session

    monkeypatch.setattr(worker, "tool_session", unconfirmed_session)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        try:
            view = settled(client, submit(client))
            assert view["state"] == "failed" and view["error_code"] == "QA_CLEANUP_FAILED"
            assert view["requires_restart"] and app.state.pipeline.busy and worker.active
            assert not app.state.pipeline.model_uncertain and not gateway.calls
            assert client.post("/qa/tasks", json={"question": QUESTION}).status_code == 429
        finally:
            for session, close in held:
                monkeypatch.setattr(session.session, "close", close)
                session.close()


def test_task_registry_is_bounded_and_terminal_clock_is_frozen(pipe):
    app, _, _, _ = application(pipe)
    tasks = app.state.question_tasks
    controls = [RequestControl("fixed") for _ in range(32)]
    for control in controls:
        control.finish("QA_CANCELLED")
        tasks._records[control.identifier] = control
    before = controls[-1].view()["elapsed_ms"]
    time.sleep(0.02)
    assert controls[-1].view()["elapsed_ms"] == before
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        assert settled(client, submit(client))["state"] == "completed"
        assert len(tasks._records) == 32
        assert client.get(f"/qa/tasks/{controls[0].identifier}").status_code == 404
