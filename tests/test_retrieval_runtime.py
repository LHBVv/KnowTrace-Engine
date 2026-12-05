"""Shared retriever lifecycle and cooperative request controls; synthetic data."""

import json
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_library_qa import library as library_fixture

from kb_agent.config import LocalSettings
from kb_agent.qa.pipeline import freeze_retrieval
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.runtime import RetrievalFailure, RetrievalRuntime

library = library_fixture


class RuntimeImportTests(unittest.TestCase):
    def test_importing_api_and_pipeline_does_not_load_model_or_install_offline_hook(self):
        script = r"""
import sys,importlib.abc
sys.path.insert(0,sys.argv[1])
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','sentence_transformers','chromadb'}:
            raise AssertionError('model import')
sys.meta_path.insert(0,Guard())
def deny(*args): raise AssertionError('audit hook installation')
sys.addaudithook=deny
from kb_agent.api.app import create_app
app=create_app()
assert not app.state.pipeline.worker.ready
print('import-only passed')
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", script, str(Path(__file__).resolve().parents[1] / "src")],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "import-only passed")


@pytest.fixture
def runtime(library):
    settings, embedder, indexes, _ = library
    backend = LibraryRetriever(settings, embedder=embedder, indexes=indexes)
    value = RetrievalRuntime(settings, corpus="library", factory=lambda _: backend)
    value.start()
    yield value, backend
    value.close()


def test_retrieval_reuses_index_and_query_limit_does_not_destroy_it(runtime, monkeypatch):
    value, backend = runtime
    first, evidence = freeze_retrieval(value.retrieve("库存 AX-17"))
    assert evidence
    original = backend.retrieve

    def too_long(*args, **kwargs):
        raise RetrievalError("QUESTION_TOO_LONG")

    monkeypatch.setattr(backend, "retrieve", too_long)
    with pytest.raises(RetrievalFailure, match="QUESTION_TOO_LONG"):
        value.retrieve("synthetic")
    assert value.ready and not value.active
    monkeypatch.setattr(backend, "retrieve", original)
    second, _ = freeze_retrieval(value.retrieve("库存 AX-17"))
    assert value._backend is backend and first["snapshot_id"] != second["snapshot_id"]


@pytest.mark.parametrize("cancel", [False, True])
def test_late_retrieval_is_rejected_only_after_actual_return(runtime, monkeypatch, cancel):
    value, backend = runtime
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
    clock = [10.0]
    value.clock = lambda: clock[0]
    original = backend.retrieve

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "retrieve", delayed)
    failures = []

    def retrieve():
        try:
            value.retrieve("库存", deadline=11, cancelled=stopped.is_set)
        except Exception as exc:
            failures.append(exc)

    thread = threading.Thread(target=retrieve)
    thread.start()
    try:
        assert entered.wait(3)
        stopped.set() if cancel else clock.__setitem__(0, 12)
        assert thread.is_alive() and value.active
        with pytest.raises(RetrievalFailure, match="TOOL_SESSION_BUSY"):
            value.tool_session()
        assert backend._service is not None
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not value.active
    assert len(failures) == 1
    assert failures[0].code == ("RETRIEVAL_CANCELLED" if cancel else "RETRIEVAL_TIMEOUT")
    assert value.ready


def test_close_during_retrieval_keeps_index_until_call_returns(runtime, monkeypatch):
    value, backend = runtime
    entered, release = threading.Event(), threading.Event()
    original = backend.retrieve

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "retrieve", delayed)
    errors = []

    def retrieve():
        try:
            value.retrieve("库存")
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=retrieve)
    thread.start()
    try:
        assert entered.wait(3)
        index = backend._service
        with pytest.raises(RetrievalFailure, match="TOOL_SESSION_BUSY"):
            value.close()
        assert value.active and backend._service is index
    finally:
        release.set()
        thread.join(5)
    assert errors[0].code == "RETRIEVAL_NOT_READY"
    assert backend._service is index
    value.close()
    assert backend._service is None and value._backend is None


def test_initialization_keeps_owned_backend_when_shutdown_requests_close():
    entered, release = threading.Event(), threading.Event()
    backend = SimpleNamespace(closed=False, status=dict(state="empty"))

    def initialize():
        entered.set()
        assert release.wait(5)

    backend.initialize = initialize
    backend.close = lambda: setattr(backend, "closed", True)
    value = RetrievalRuntime(LocalSettings(), corpus="library", factory=lambda _: backend)
    errors = []

    def initialize_runtime():
        try:
            value.start()
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=initialize_runtime)
    thread.start()
    try:
        assert entered.wait(3)
        with pytest.raises(RetrievalFailure, match="TOOL_SESSION_BUSY"):
            value.close()
        assert not backend.closed and value.active
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and backend.closed
    assert errors[0].code == "RETRIEVAL_NOT_READY"
    value.close()


def test_session_close_waits_for_actual_tool_return(runtime, monkeypatch):
    value, backend = runtime
    session = value.tool_session()
    entered, release, closing, closed = (threading.Event() for _ in range(4))
    original = session.session.execute

    def delayed(action):
        entered.set()
        assert release.wait(5)
        return original(action)

    monkeypatch.setattr(session.session, "execute", delayed)
    errors = []

    def execute():
        try:
            session.execute(dict(tool="keyword_search", arguments=dict(query="库存")))
        except Exception as exc:
            errors.append(exc)

    call = threading.Thread(target=execute)

    def close():
        closing.set()
        session.close()
        closed.set()

    call.start()
    assert entered.wait(3)
    closer = threading.Thread(target=close)
    closer.start()
    try:
        assert closing.wait(3)
        assert not closed.wait(0.05) and value.active
        with pytest.raises(RetrievalFailure, match="TOOL_SESSION_BUSY"):
            value.pause()
        assert backend._service is not None
    finally:
        release.set()
        call.join(5)
        closer.join(5)
    assert closed.is_set() and not value.active
    assert len(errors) == 1 and errors[0].code == "RETRIEVAL_NOT_READY"
    value.pause()
    assert backend._service is None


def test_session_fallback_keeps_overall_deadline(runtime):
    value, _ = runtime
    value.clock = lambda: 10
    session = value.tool_session()
    try:
        session.set_control(9, lambda: False, overall_deadline=11)
        with pytest.raises(RetrievalFailure, match="RETRIEVAL_TIMEOUT"):
            session.check_current()
        session.prepare_fallback()
        assert session.deadline == 11
        freeze_retrieval(session.fixed_retrieve("库存"))
    finally:
        session.close()


@pytest.mark.integration
class RealWorkerTests(unittest.TestCase):
    def test_twenty_frozen_questions_dense_quality_and_long_query_recovery(self):
        worker = RetrievalRuntime(LocalSettings(retrieval_profile="legacy-small"))
        try:
            worker.start()
            questions = json.loads(
                (Path(__file__).resolve().parents[1] / "eval/retrieval_synthetic.json").read_text(
                    encoding="utf-8"
                )
            )
            scored = 0
            for question in questions:
                snapshot, evidence = freeze_retrieval(worker.retrieve(question["query"]))
                self.assertTrue(evidence)
                if question["expected_source_ids"]:
                    self.assertIn(
                        snapshot["catalog"][0]["metadata"]["source_id"],
                        question["expected_source_ids"],
                    )
                    scored += 1
            self.assertEqual(scored, 18)
            with self.assertRaises(RetrievalFailure) as caught:
                worker.retrieve("测试" * 400)
            self.assertEqual(caught.exception.code, "QUESTION_TOO_LONG")
            self.assertTrue(worker.ready)
            freeze_retrieval(worker.retrieve("报销流程"))
        finally:
            worker.close()
        self.assertIsNone(worker._backend)
