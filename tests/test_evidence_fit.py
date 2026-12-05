"""Fitting the final request: reservation first, then lowest-ranked whole evidence items."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_conversation_api import MemoryGateway, create
from test_conversation_api import pipe as pipe_fixture
from test_library import until
from test_qa_tasks import application, settled, submit

from kb_agent.api.models import AnswerResponse
from kb_agent.llm.gateway import GatewayError
from kb_agent.management.library import LibraryService
from kb_agent.qa.evidence_fit import OUTPUT_FLOOR, fit_final

pipe = pipe_fixture
CONTEXT, BASE, PER_ITEM = 4096, 500, 1500


def catalog(items, segments=1):
    return [
        dict(id=f"E{i}.S{s}", parent_evidence_id=f"E{i}", text=f"自编片段{i}-{s}")
        for i in range(1, items + 1)
        for s in range(1, segments + 1)
    ]


def sizer(per_item):
    def sized(rows, max_tokens):
        """Synthetic tokenizer: a fixed prompt plus a fixed cost per evidence item."""
        used = BASE + per_item * len({row["parent_evidence_id"] for row in rows})
        if used + max_tokens > CONTEXT:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return dict(input_tokens=used, output_budget=max_tokens, context_tokens=CONTEXT)

    return sized


sized = sizer(PER_ITEM)
# Two synthetic library items cannot fit together even at the reservation floor.
LIBRARY_ITEM = 2000


def test_request_that_fits_is_left_untouched():
    rows = catalog(1)
    assert fit_final(rows, 1024, sized) == (rows, 1024, [])


def test_reservation_shrinks_before_any_evidence_is_dropped():
    rows = catalog(2)
    fitted, max_tokens, omitted = fit_final(rows, 1024, sized)
    assert fitted == rows and omitted == []
    assert OUTPUT_FLOOR <= max_tokens == CONTEXT - BASE - 2 * PER_ITEM < 1024


def test_lowest_ranked_whole_items_go_first_and_segments_stay_together():
    rows = catalog(4, segments=2)
    fitted, max_tokens, omitted = fit_final(rows, 1024, sized)
    assert omitted == ["E3", "E4"]
    assert fitted == rows[:4]  # Both segments of E1 and E2, in rank order, untouched.
    assert max_tokens == CONTEXT - BASE - 2 * PER_ITEM


def test_top_item_is_never_dropped_and_other_errors_are_not_retried():
    def tiny(rows, max_tokens):
        raise GatewayError("LLM_CONTEXT_EXCEEDED")

    with pytest.raises(GatewayError, match="LLM_CONTEXT_EXCEEDED"):
        fit_final(catalog(3), 1024, tiny)
    calls = []

    def broken(rows, max_tokens):
        calls.append(len(rows))
        raise GatewayError("LLM_CANCELLED")

    with pytest.raises(GatewayError, match="LLM_CANCELLED"):
        fit_final(catalog(3), 1024, broken)
    assert calls == [3]


class SizedGateway(MemoryGateway):
    """Rejects any request whose synthetic size exceeds the context, like the real preflight."""

    @staticmethod
    def check(payload):
        evidence = json.loads(payload["messages"][1]["content"])["evidence"]
        return sizer(LIBRARY_ITEM)(
            [dict(parent_evidence_id=item["id"].split(".")[0]) for item in evidence],
            payload["max_tokens"],
        )

    def measure_bounded(self, payload, **control):
        super().measure_bounded(payload, **control)
        return self.check(payload)

    def complete_bounded(self, payload, **control):
        self.check(payload)
        return super().complete_bounded(payload, **control)


@pytest.fixture
def sized_session(pipe):
    settings, _ = pipe
    app, worker, gateway, _ = application(
        pipe, library=LibraryService(settings), gateway=SizedGateway()
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").json().get("ready"))
        yield client, app, gateway


@pytest.mark.parametrize("conversation", [False, True])
def test_overlong_local_answer_is_fitted_disclosed_and_read_back(sized_session, conversation):
    client, app, gateway = sized_session
    extra = {}
    if conversation:
        extra["conversation_id"] = create(client)["conversation_id"]
    task = settled(client, submit(client, strategy="fixed", **extra))
    assert task["state"] == "completed", task
    identifier = task["task_id"]
    run = app.state.pipeline.store.load(identifier)
    selected = run["retrieval"]["selected_count"]
    assert selected >= 2  # Without fitting this request would fail its capacity preflight.
    assert {row["parent_evidence_id"] for row in run["sent_catalog"]} == {"E1"}
    assert run["sent_payload"]["max_tokens"] == min(1024, CONTEXT - BASE - LIBRARY_ITEM)
    result = task["result"]
    assert result["omitted_evidence"] == selected - 1
    assert run["evidence_fit"]["omitted"] == [f"E{i}" for i in range(2, selected + 1)]
    assert any(
        event["stage"] == "evidence_fit" and event["omitted_evidence"] == selected - 1
        for event in run["trace"]
    )
    # The saved request rebuilds exactly on readback; the response contract accepts the note.
    assert (
        AnswerResponse.model_validate(app.state.pipeline.result(identifier)).model_dump() == result
    )
    if conversation:
        turns = client.get("/conversations/" + extra["conversation_id"]).json()["turns"]
        assert turns[0]["result"] == result
