"""Synthetic API contracts: no real model, no customer files, real local run storage."""

import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.domain.evidence import Evidence, SourceReference
from kb_agent.grounding.grounded_answer import make_catalog
from kb_agent.llm.gateway import GatewayError
from kb_agent.qa.pipeline import PipelineError, QAPipeline
from kb_agent.retrieval.runtime import RetrievalFailure
from kb_agent.storage.qa_runs import RunStore, RunStoreError


def snapshot():
    row = dict(
        source_id="synthetic",
        source="自编报销",
        location="第1段",
        text="报销须先由负责人审核，再交财务。",
        source_path="private-source-path",
    )
    catalog = make_catalog(
        [dict(text=row["text"], metadata={k: v for k, v in row.items() if k != "text"})]
    )
    entry = catalog[0]
    evidence = Evidence(
        entry["id"],
        entry["parent_evidence_id"],
        "a" * 64,
        entry["text"],
        SourceReference.from_record(row),
        "source_record",
        entry["parent_text_sha256"],
        entry["start"],
        entry["end"],
        (),
    )
    return dict(snapshot_id=uuid4().hex, catalog=catalog, evidence=[asdict(evidence)])


class FakeWorker:
    def __init__(self):
        self.ready = False
        self.closed = 0
        self.calls = []
        self.result = snapshot()

    def start(self):
        self.ready = True

    def close(self):
        self.ready = False
        self.closed += 1

    def retrieve(self, question):
        self.calls.append(question)
        result = deepcopy(self.result)
        result["snapshot_id"] = uuid4().hex
        return result


class FakeGateway:
    def __init__(self):
        self.available = True
        self.calls = []
        self.support_calls = []
        self.finish = "stop"
        self.mode = "supported"

    def ready(self):
        return self.available

    def complete_with_metadata(self, payload):
        if payload["response_format"]["json_schema"]["name"] == "claim_support_v1":
            self.support_calls.append(deepcopy(payload))
            return dict(
                choices=[dict(finish_reason="stop", message=dict(content='{"verdict":"direct"}'))]
            ), dict(
                input_tokens=42,
                output_budget=payload["max_tokens"],
                context_tokens=4096,
                preflight_ms=1,
                generation_ms=2,
            )
        self.calls.append(deepcopy(payload))
        ids = json.loads(payload["messages"][1]["content"])["evidence"]
        answer = dict(
            status="supported",
            claims=[
                dict(
                    text="先审核，再交财务。",
                    kind="fact",
                    evidence_ids=[ids[0]["id"] if self.mode != "invalid_id" else "E999.S1"],
                )
            ],
            missing_info=[],
        )
        if self.mode == "insufficient":
            answer = dict(status="insufficient", claims=[], missing_info=["资料未提供住宿金额。"])
        if self.mode == "partial":  # #64: cited claims, and a stated gap
            answer["missing_info"] = ["资料未提供上年数值，无法计算同比。"]
        return dict(
            choices=[dict(finish_reason=self.finish, message=dict(content=json.dumps(answer)))],
            usage=dict(prompt_tokens=42, completion_tokens=20),
        ), dict(
            input_tokens=42,
            output_budget=payload["max_tokens"],
            context_tokens=4096,
            preflight_ms=1,
            generation_ms=2,
        )

    def complete_bounded(self, payload, *, observer=None, **kwargs):
        if observer is not None:
            observer(True)
        result = self.complete_with_metadata(payload)
        if observer is not None:
            observer(False)
        return result


class APIContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic-api-")
        self.addCleanup(self.temp.cleanup)
        self.settings = LocalSettings(
            data_dir=Path(self.temp.name), retrieval_profile="legacy-small"
        )
        self.worker, self.gateway = FakeWorker(), FakeGateway()
        self.store = RunStore(Path(self.temp.name) / "app-runs")
        self.app = create_app(
            self.settings, worker=self.worker, gateway=self.gateway, store=self.store
        )
        self.client = self.enterContext(TestClient(self.app, base_url="http://127.0.0.1:8765"))
        for _ in range(20):
            if self.client.get("/ready").status_code == 200:
                break

    def test_supported_answer_resolves_only_its_sent_snapshot_and_persists_trace(self):
        response = self.client.post("/qa", json={"question": "任意自编报销问题"})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(self.worker.calls, ["任意自编报销问题"])
        identifier = result["request_id"]
        citation = result["claims"][0]["citations"][0]
        url = f"/runs/{identifier}/citations/{citation['evidence_id']}"
        looked_up = self.client.get(url).json()
        # Lookup adds the frozen paragraph context around the same quote (3ad10c3).
        self.assertEqual({k: v for k, v in looked_up.items() if k != "context"}, citation)
        self.assertEqual(looked_up["context"]["origin"], "saved_sent_catalog")
        self.assertEqual(citation["quote_origin"], "program_resolved_from_sent_evidence")
        self.assertEqual(result["semantic_review"], "pending")
        self.assertNotIn("source_path", response.text)
        self.assertNotIn("private-source-path", response.text)
        run = self.store.load(identifier)
        self.assertEqual(run["sent_payload"], self.gateway.calls[0])
        self.assertEqual(run["raw_response"]["usage"]["prompt_tokens"], 42)
        trace = self.client.get(f"/runs/{identifier}/trace")
        self.assertEqual(trace.status_code, 200)
        for forbidden in ("任意自编", "报销须先", "private-source-path", "raw_response"):
            self.assertNotIn(forbidden, trace.text)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_insufficient_answer_is_a_business_result_not_http_error(self):
        self.gateway.mode = "insufficient"
        result = self.client.post("/qa", json={"question": "住宿报销金额？"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["status"], "insufficient")
        self.assertEqual(result.json()["claims"], [])

    def test_a_supported_answer_that_names_a_gap_is_marked_partial(self):
        # #64: the status stays supported (its claims are cited); the answer says it is
        # partial, and the run keeps the mark. A complete answer carries no mark.
        self.gateway.mode = "partial"
        result = self.client.post("/qa", json={"question": "自编部分回答"}).json()
        self.assertEqual(result["status"], "supported")
        self.assertTrue(result["claims"])
        self.assertIs(result["partial"], True)
        self.assertIs(self.store.load(result["request_id"])["answer"]["partial"], True)
        self.gateway.mode = "supported"
        whole = self.client.post("/qa", json={"question": "自编完整回答"}).json()
        self.assertIs(whole["partial"], False)
        self.assertNotIn("partial", self.store.load(whole["request_id"])["answer"])

    def test_process_is_separate_content_view_with_no_private_paths(self):
        answer = self.client.post("/qa", json={"question": "自编过程查看"}).json()
        view = self.client.get(f"/runs/{answer['request_id']}/process")
        self.assertEqual(view.status_code, 200)
        self.assertEqual(view.headers["cache-control"], "no-store")
        self.assertEqual(view.json()["question"], "自编过程查看")
        self.assertTrue(view.json()["evidence"])
        for text in ("source_path", "private-source-path", "raw_response", "sent_payload"):
            self.assertNotIn(text, view.text)

    def test_final_save_failure_after_valid_citations_never_returns_success(self):
        original = self.store.save
        observed = []

        def save(run):
            observed.append(run["state"])
            if run["state"] == "completed":
                self.assertTrue(run["citations"])
                raise RunStoreError("RUN_STORAGE_FAILED")
            original(run)

        with patch.object(self.store, "save", side_effect=save):
            response = self.client.post("/qa", json={"question": "自编最终保存失败"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(observed[-2:], ["completed", "failed"])
        self.assertEqual(self.store.load(response.json()["request_id"])["state"], "failed")
        self.assertFalse(self.app.state.pipeline.busy)
        self.assertEqual(len(self.gateway.calls), 1)

    def test_empty_evidence_does_not_call_model_or_claim_reference_passed(self):
        self.worker.result.update(catalog=[], evidence=[])
        result = self.client.post("/qa", json={"question": "没有材料"}).json()
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["reference_check"], "not_applicable")
        self.assertEqual(self.gateway.calls, [])

    def test_two_runs_with_same_evidence_id_keep_distinct_snapshots(self):
        first = self.client.post("/qa", json={"question": "第一题"}).json()
        second = self.client.post("/qa", json={"question": "第二题"}).json()
        self.assertNotEqual(first["request_id"], second["request_id"])
        self.assertNotEqual(first["snapshot_id"], second["snapshot_id"])
        self.assertEqual(
            self.client.get(f"/runs/{first['request_id']}/citations/E1.S1").json()["snapshot_id"],
            first["snapshot_id"],
        )
        for url in (
            f"/runs/{first['request_id']}/citations/E2.S1",
            f"/runs/{'f' * 32}/citations/E1.S1",
            "/runs/not-a-run/trace",
        ):
            self.assertEqual(self.client.get(url).status_code, 404)

    def test_truncated_and_invalid_reference_answers_are_saved_before_rejection(self):
        for finish, mode in (("length", "supported"), ("stop", "invalid_id")):
            self.gateway.finish, self.gateway.mode = finish, mode
            result = self.client.post("/qa", json={"question": "自编失败题"})
            self.assertEqual(result.status_code, 502)
            self.assertEqual(result.json()["error_code"], "ANSWER_INVALID")
            identifier = result.json()["request_id"]
            run = self.store.load(identifier)
            self.assertEqual(run["state"], "failed")
            self.assertEqual(run["raw_response"]["choices"][0]["finish_reason"], finish)
            self.assertTrue(run["sent_catalog"])
            self.assertEqual(
                self.client.get(f"/runs/{identifier}/citations/E1.S1").status_code, 404
            )

    def test_readiness_is_live_and_health_does_not_mean_ready(self):
        self.gateway.available = False
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/ready").status_code, 503)
        failed = self.client.post("/qa", json={"question": "模型不在"})
        self.assertEqual(failed.status_code, 503)
        self.assertEqual(self.worker.calls, [])
        self.gateway.available = True
        self.worker.ready = False
        self.assertFalse(self.client.get("/ready").json()["index_ready"])

    def test_busy_request_rejected_without_blocking_health_or_interleaving(self):
        entered, release = threading.Event(), threading.Event()
        original = self.gateway.complete_with_metadata

        def block(payload):
            entered.set()
            self.assertTrue(release.wait(5))
            return original(payload)

        with (
            patch.object(self.gateway, "complete_with_metadata", side_effect=block),
            ThreadPoolExecutor(1) as pool,
        ):
            future = pool.submit(self.client.post, "/qa", json={"question": "第一题"})
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(self.client.get("/health").status_code, 200)
                response = self.client.post("/qa", json={"question": "第二题"})
                self.assertEqual(response.status_code, 429)
            finally:
                release.set()
            self.assertEqual(future.result().status_code, 200)
        self.assertEqual(self.worker.calls, ["第一题"])

    def test_input_errors_do_not_echo_values_or_accept_model_paths(self):
        for payload in (
            {"question": " "},
            {"question": 1},
            {"question": "x" * 1001},
            {"question": "private-query", "model": "private-model"},
            {"question": "private-query", "path": "private-path"},
        ):
            response = self.client.post("/qa", json=payload)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json(), {"error_code": "REQUEST_INVALID"})
        malformed = self.client.post(
            "/qa", content='{"private-query"', headers={"Content-Type": "application/json"}
        )
        self.assertEqual(malformed.status_code, 422)
        oversized = self.client.post(
            "/qa", content=b"x" * 8193, headers={"Content-Type": "application/json"}
        )
        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(self.worker.calls, [])

    def test_host_origin_form_and_external_docs_boundaries(self):
        for headers in (
            {"Host": "evil.invalid"},
            {"Origin": "https://evil.invalid"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            self.assertEqual(
                self.client.post("/qa", json={"question": "自编"}, headers=headers).status_code, 403
            )
        self.assertEqual(self.client.post("/qa", data={"question": "自编"}).status_code, 415)
        self.assertEqual(self.client.get("/docs").status_code, 404)
        self.assertEqual(self.client.get("/openapi.json").status_code, 200)

    def test_budget_worker_and_unexpected_failures_are_controlled(self):
        with patch.object(
            self.gateway, "complete_with_metadata", side_effect=GatewayError("LLM_CONTEXT_EXCEEDED")
        ):
            response = self.client.post("/qa", json={"question": "预算"})
        self.assertEqual(response.status_code, 422)
        with patch.object(
            self.worker, "retrieve", side_effect=RetrievalFailure("RETRIEVAL_TIMEOUT")
        ):
            response = self.client.post("/qa", json={"question": "超时"})
        self.assertEqual(response.status_code, 504)
        with patch.object(self.worker, "retrieve", side_effect=RuntimeError("private-exception")):
            response = self.client.post("/qa", json={"question": "意外"})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private", response.text)

    def test_misaligned_worker_catalog_does_not_reach_model(self):
        self.worker.result["evidence"][0]["text"] = "forged"
        response = self.client.post("/qa", json={"question": "证据"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.gateway.calls, [])

    def test_store_failure_before_generation_fails_closed(self):
        with patch.object(self.store, "save", side_effect=RunStoreError("private-error")):
            result = self.client.post("/qa", json={"question": "写盘"})
        self.assertEqual(result.status_code, 500)
        self.assertEqual(result.json()["error_code"], "RUN_STORAGE_FAILED")
        self.assertEqual(self.gateway.calls, [])

    def test_wrong_source_fields_are_rejected_before_generation(self):
        for name, value in (
            ("source", "forged-title"),
            ("page", 99),
            ("url", "https://example.invalid"),
        ):
            self.worker.result = snapshot()
            self.worker.result["evidence"][0]["source"][name] = value
            result = self.client.post("/qa", json={"question": "自编来源"})
            self.assertEqual(result.status_code, 503)
        self.assertEqual(self.gateway.calls, [])

    def test_save_failure_after_generation_never_returns_success_and_releases_busy(self):
        original = self.store.save
        calls = 0

        def save(run):
            nonlocal calls
            calls += 1
            if calls >= 3:
                raise RunStoreError("RUN_STORAGE_FAILED")
            original(run)

        with patch.object(self.store, "save", side_effect=save):
            response = self.client.post("/qa", json={"question": "自编写盘失败"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error_code"], "RUN_STORAGE_FAILED")
        self.assertEqual(len(self.gateway.calls), 1)
        self.assertNotEqual(self.store.load(response.json()["request_id"])["state"], "completed")
        self.assertFalse(self.app.state.pipeline.busy)
        self.assertEqual(self.client.post("/qa", json={"question": "下一题"}).status_code, 200)


class PipelineLifecycleTests(unittest.TestCase):
    def test_shutdown_during_start_waits_for_owned_startup_to_finish(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        worker = FakeWorker()

        def start():
            entered.set()
            release.wait(5)
            finished.set()

        def close():
            self.assertTrue(finished.is_set())
            worker.closed += 1

        with (
            patch.object(worker, "start", side_effect=start),
            patch.object(worker, "close", side_effect=close),
        ):
            with TestClient(
                create_app(worker=worker, gateway=FakeGateway()), base_url="http://127.0.0.1:8765"
            ) as client:
                self.assertTrue(entered.wait(3))
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/ready").status_code, 503)
                threading.Timer(0.05, release.set).start()
            self.assertTrue(finished.is_set())
            self.assertEqual(worker.closed, 1)

    def test_worker_start_failure_leaves_health_available_and_closes_owned_worker(self):
        worker = FakeWorker()
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(worker, "start", side_effect=RetrievalFailure()),
        ):
            app = create_app(
                LocalSettings(data_dir=Path(root), retrieval_profile="legacy-small"),
                worker=worker,
                gateway=FakeGateway(),
            )
            with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/ready").status_code, 503)
            self.assertEqual(worker.closed, 1)

    def test_store_survives_reopening_and_rejects_traversal_or_links(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RunStore(Path(directory) / "runs")
            identifier = uuid4().hex
            store.save({"request_id": identifier, "answer": "synthetic"})
            self.assertEqual(RunStore(store.directory).load(identifier)["answer"], "synthetic")
            for value in ("../secret", "", "a" * 33):
                with self.assertRaises(RunStoreError):
                    store.load(value)
            with (
                patch.object(Path, "is_symlink", return_value=True),
                self.assertRaises(RunStoreError),
            ):
                store.save({"request_id": identifier})

    def test_invalid_question_rejected_before_lock_or_dependencies(self):
        pipeline = QAPipeline(None, None, None, None)
        for value in (None, "", " ", "x" * 1001):
            with self.assertRaises(PipelineError):
                pipeline.answer(value)
