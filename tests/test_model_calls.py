"""Per-call model records (#22 step 0d): IDs, labels, raw bodies and usage; synthetic only."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_library import until
from test_library_qa import LocalWorker
from test_library_qa import library as library_fixture
from test_openai_compatible import connection, payload
from test_openai_compatible import settings as cloud_settings
from test_qa_api import FakeGateway

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.llm import calls
from kb_agent.llm import openai_compatible as cloud
from kb_agent.llm.gateway import GatewayError
from kb_agent.storage.qa_runs import RunStore

library = library_fixture
CONFIG = SimpleNamespace(llm_provider="openai_compatible", model_alias="synthetic/model:1")
PREFLIGHT = dict(input_tokens=30, output_budget=64, context_tokens=4096, preflight_ms=1)


def accounted(source, prompt=30, completion=5):
    reported = source == "provider"
    return PREFLIGHT | dict(
        generation_ms=2,
        input_tokens_source="utf8_upper_bound",
        usage_source=source,
        usage_prompt_tokens=prompt if reported else 30,
        usage_completion_tokens=completion if reported else 64,
        usage_total_tokens=prompt + completion if reported else 94,
        accounted_tokens=prompt + completion if reported else 94,
    )


def test_nothing_is_recorded_without_an_installed_run():
    with calls.model_call("generation", CONFIG) as call:
        assert call is None
        calls.mark_submitted()
        calls.capture_body(b"{}")


def test_entry_records_label_reported_model_and_validated_provider_usage():
    recorded = []
    token = calls.install(recorded)
    try:
        with calls.model_call("generation", CONFIG, evidence_ids=["E1.S1", "E2.S1"]) as call:
            calls.finish(call, {"model": "provider-model-v4"}, accounted("provider"))
        with calls.model_call("support_check", CONFIG, evidence_ids=["E1.S1"]) as call:
            calls.finish(call, {"model": "bad model name!"}, accounted("conservative_estimate"))
        with calls.model_call("plan", CONFIG, evidence_ids=[], request={"q": 1}) as call:
            calls.finish(call, {}, PREFLIGHT | dict(generation_ms=2))
    finally:
        calls.reset(token)
    first, second, third = recorded
    assert len({first["call_id"], second["call_id"], third["call_id"]}) == 3
    assert first == dict(
        call_id=first["call_id"],
        stage="generation",
        provider="openai_compatible",
        model="provider-model-v4",
        evidence_ids=["E1.S1", "E2.S1"],
        usage=dict(source="provider", input_tokens=30, output_tokens=5),
    )
    # An unusable reported name keeps the configured one; estimates never carry counts.
    assert second["model"] == "synthetic/model:1"
    assert second["usage"] == dict(source="conservative_estimate")
    assert third["usage"] == dict(source="unreported") and third["request"] == {"q": 1}
    labelled = SimpleNamespace(**vars(CONFIG), llm_provider_label="deepseek")
    assert calls.provider_label(labelled) == "deepseek"


def test_failure_before_submission_is_dropped_but_a_sent_request_stays():
    recorded = []
    token = calls.install(recorded)
    try:
        with pytest.raises(GatewayError), calls.model_call("generation", CONFIG):
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        assert recorded == []
        with pytest.raises(GatewayError), calls.model_call("generation", CONFIG):
            calls.mark_submitted()
            raise GatewayError("LLM_TIMEOUT")
    finally:
        calls.reset(token)
    assert len(recorded) == 1 and recorded[0]["submitted"] is True
    assert "raw_response" not in recorded[0] and "usage" not in recorded[0]


def test_transport_keeps_the_exact_body_not_reserialized_json():
    # Spacing and key order that json.dumps would change prove the bytes are verbatim.
    body = (
        b'{ "model" : "provider-model-v4",\n  "choices": [{"finish_reason": "stop", '
        b'"message": {"content": "{}"}}],\n  "usage": {"total_tokens": 35, '
        b'"prompt_tokens": 30, "completion_tokens": 5} }'
    )
    recorded = []
    token = calls.install(recorded)
    try:
        with (
            patch.dict(cloud.os.environ, {"YOUR_API_KEY": "synthetic-secret"}, clear=True),
            patch.object(cloud, "HTTPSConnection", return_value=connection(raw=body)),
            calls.model_call(
                "generation", cloud_settings(llm_provider="openai_compatible")
            ) as call,
        ):
            response, metadata = cloud.OpenAICompatibleGateway(
                cloud_settings()
            ).complete_with_metadata(payload())
            calls.finish(call, response, metadata)
    finally:
        calls.reset(token)
    (entry,) = recorded
    assert entry["raw_response"] == body.decode() and json.loads(entry["raw_response"]) == response
    assert entry["submitted"] is True and entry["model"] == "provider-model-v4"
    assert entry["usage"] == dict(source="provider", input_tokens=30, output_tokens=5)


def test_oversized_or_undecodable_bodies_are_not_captured():
    recorded = []
    token = calls.install(recorded)
    try:
        with calls.model_call("generation", CONFIG):
            calls.capture_body(b"x" * (calls.MAX_CAPTURE_BYTES + 1))
        with calls.model_call("generation", CONFIG):
            calls.capture_body(b"\xff\xfe")
    finally:
        calls.reset(token)
    assert all("raw_response" not in entry for entry in recorded)


def test_pipeline_records_generation_and_support_calls_with_sent_evidence(library):
    settings, embedding, indexes, _ = library
    settings = LocalSettings(
        data_dir=settings.data_dir,
        rerank_enabled=False,
        support_check=True,
        llm_provider_label="synthetic-cloud",
    )
    worker, gateway = LocalWorker(settings, embedding, indexes), FakeGateway()
    with TestClient(
        create_app(settings, worker=worker, gateway=gateway, corpus="library"),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: worker.ready)
        answer = client.post("/qa", json={"question": "库存编号?"}).json()
    run = RunStore(settings.data_dir / "app-runs").load(answer["request_id"])
    generation, *support = run["model_calls"]
    sent = [entry["id"] for entry in run["sent_catalog"]]
    assert generation["stage"] == "generation" and generation["evidence_ids"] == sent
    assert generation["provider"] == "synthetic-cloud"
    # The fake gateway is not a transport: nothing proves a body, so none is claimed.
    assert "raw_response" not in generation and "submitted" not in generation
    assert [call["stage"] for call in support] == ["support_check"] * len(answer["claims"])
    assert support[0]["evidence_ids"] == answer["claims"][0]["evidence_ids"]
    assert set(run["evidence_refs"]) == set(sent)
    for evidence_id, ref in run["evidence_refs"].items():
        assert ref["chunk_id"] and ref["scope"] in {"source_record", "chunk"}
        assert len(ref["record_text_sha256"]) == 64, evidence_id
    # The parsed reply other readers rely on is unchanged.
    assert run["raw_response"]["choices"][0]["finish_reason"] == "stop"
