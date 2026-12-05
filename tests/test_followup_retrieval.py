"""Conversation retrieval focus with synthetic IPC and intentionally wrong history.

The fake generator does not measure semantic answer quality. These cases bind
the actual fixed/fallback query and verify fresh evidence and readback behavior.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_loop import ScriptPlanner
from test_conversation_api import create
from test_conversation_api import pipe as pipe_fixture
from test_conversation_api import session as session_fixture
from test_qa_tasks import settled, submit

from kb_agent.agents.loop import PlannerLoop
from kb_agent.api.models import AnswerResponse

pipe, session = pipe_fixture, session_fixture
FIRST = "AX-17 库存要求有哪些？"
OLD_FACT = "ZX-99 的限额为9999，已批准。"


@pytest.mark.parametrize("strategy", ["fixed", "agent"])
@pytest.mark.parametrize("followup", ["它有哪些要求？", "现在改问 ZX-14 的要求？"])
def test_followup_worker_query_uses_current_object_without_old_answer_facts(
    session, monkeypatch, strategy, followup
):
    client, app, gateway = session
    pipeline = app.state.pipeline
    assert pipeline.settings.support_check is False
    if strategy == "agent":
        # A complete but malformed plan forces the ordinary single fixed fallback.
        pipeline.agent = PlannerLoop(ScriptPlanner(["not-json"] * 2))

    queries = []
    start_session = pipeline.worker.tool_session

    def tool_session(**control):
        owned = start_session(**control)
        retrieve = owned.fixed_retrieve

        def fixed_retrieve(question):
            queries.append(question)
            return retrieve(question)

        monkeypatch.setattr(owned, "fixed_retrieve", fixed_retrieve)
        return owned

    monkeypatch.setattr(pipeline.worker, "tool_session", tool_session)
    complete = gateway.complete_with_metadata

    def wrong_first_answer(payload):
        raw, metadata = complete(payload)
        if len(gateway.calls) == 1:
            content = json.loads(raw["choices"][0]["message"]["content"])
            content["claims"][0]["text"] = OLD_FACT
            raw["choices"][0]["message"]["content"] = json.dumps(content, ensure_ascii=False)
        return raw, metadata

    monkeypatch.setattr(gateway, "complete_with_metadata", wrong_first_answer)
    conversation = create(client, topic="AX-99 的旧讨论")
    identifiers, results, runs = [], [], []
    for question in (FIRST, followup):
        identifier = submit(
            client,
            question=question,
            strategy=strategy,
            conversation_id=conversation["conversation_id"],
        )
        task = settled(client, identifier)
        assert task["state"] == "completed", task
        identifiers.append(identifier)
        results.append(task["result"])
        runs.append(pipeline.store.load(identifier))

    assert queries[0] == FIRST and len(queries) == 2
    if followup.startswith("它"):
        assert followup in queries[1] and FIRST in queries[1]
    else:
        assert queries[1] == followup and "AX-17" not in queries[1]
    assert all(
        "AX-99" not in query and "ZX-99" not in query and "9999" not in query for query in queries
    )
    assert results[0]["claims"][0]["text"] == OLD_FACT
    sent = [json.loads(payload["messages"][1]["content"]) for payload in gateway.calls]
    assert [payload["question"] for payload in sent] == [FIRST, followup]
    assert sent[1]["intent_context"]["recent_turns"][0]["answer"] == [OLD_FACT]
    assert len(gateway.calls) == 2 and gateway.support_calls == []
    assert results[0]["snapshot_id"] != results[1]["snapshot_id"]

    for identifier, result, run in zip(identifiers, results, runs, strict=True):
        sources = {row["id"]: row for row in run["sent_catalog"]}
        assert run["snapshot_id"] == result["snapshot_id"]
        if strategy == "agent":
            assert run["agent"]["mode"] == "fallback"
        for claim in result["claims"]:
            assert claim["citations"]
            for citation in claim["citations"]:
                assert citation["request_id"] == identifier
                assert citation["snapshot_id"] == result["snapshot_id"]
                assert citation["supporting_quote"] == sources[citation["evidence_id"]]["text"]

    before = (len(gateway.calls), len(gateway.support_calls), len(queries))
    assert [
        AnswerResponse.model_validate(pipeline.result(identifier)).model_dump()
        for identifier in identifiers
    ] == results
    turns = client.get("/conversations/" + conversation["conversation_id"]).json()["turns"]
    assert [turn["result"] for turn in turns] == results
    assert (len(gateway.calls), len(gateway.support_calls), len(queries)) == before
