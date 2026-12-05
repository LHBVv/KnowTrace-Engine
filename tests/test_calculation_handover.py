"""#86 step 2b: the agent's calculations go to the answer with the evidence, marked 推算."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_loop import ScriptPlanner, action
from test_library import until
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot
from test_qa_api import FakeGateway

from kb_agent.agents.loop import PlannerLoop
from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.grounding.grounded_answer import (
    CALCULATION_PROMPT,
    QAError,
    build_payload,
    calculation_entries,
    make_catalog,
    resolve_answer,
)
from kb_agent.grounding.number_check import mark_unsupported
from kb_agent.grounding.prompt_guard import equivalent_payload
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.retrieval.runtime import RetrievalRuntime

# Self-made figures; no real issuer.
TEXTS = ("自编公司营业收入 55 亿元，上年营业收入 44 亿元。", "报销流程由负责人审批。")
CALCULATION = dict(
    calculation_id="K1",
    op="yoy",
    result="25.00%",
    formula="(55亿元 − 44亿元) ÷ 44亿元 × 100% = 25.00%",
    inputs=[dict(evidence="E1", figure="55亿元"), dict(evidence="E1", figure="44亿元")],
)


def catalog():
    hits = [
        dict(text=TEXTS[0], metadata=dict(source_id="s1", location="第1段")),
        dict(text=TEXTS[1], metadata=dict(source_id="s2", location="第2段")),
    ]
    return make_catalog(hits)


def test_entries_name_the_segments_that_give_each_input_and_drop_what_is_not_sent():
    c = catalog()
    [entry] = calculation_entries([CALCULATION], c)
    assert entry == dict(
        id="K1",
        op="yoy",
        result="25.00%",
        formula=CALCULATION["formula"],
        evidence_ids=["E1.S1"],
    )
    assert calculation_entries([CALCULATION], c[1:]) is None  # E1 dropped to fit
    assert calculation_entries([], c) is None and calculation_entries(None, c) is None


def test_a_request_changes_only_when_it_carries_calculations():
    c = catalog()
    plain = build_payload("问题", c, "m")
    assert build_payload("问题", c, "m", calculations=None) == plain
    entries = calculation_entries([CALCULATION], c)
    carried = build_payload("问题", c, "m", calculations=entries)
    assert (
        carried["messages"][0]["content"]
        == plain["messages"][0]["content"] + "\n" + CALCULATION_PROMPT
    )
    sent = json.loads(carried["messages"][1]["content"])
    assert sent["calculations"] == entries
    assert {k: v for k, v in sent.items() if k != "calculations"} == json.loads(
        plain["messages"][1]["content"]
    )
    # A replay rebuilds it from the recorded request alone.
    again = build_payload("问题", c, "m", calculations=sent["calculations"])
    assert equivalent_payload(carried, again)
    for bad in (
        [dict(entries[0], evidence_ids=["E9.S1"])],
        [dict(entries[0], id="X1")],
        [dict(entries[0], op="median")],
        [entries[0], entries[0]],
    ):
        with pytest.raises(QAError):
            build_payload("问题", c, "m", calculations=bad)


def test_an_answer_to_a_request_with_calculations_resolves_and_its_result_is_not_unsupported():
    c = catalog()
    payload = build_payload("问题", c, "m", calculations=calculation_entries([CALCULATION], c))
    content = json.dumps(
        dict(
            status="supported",
            claims=[
                dict(
                    text="营业收入同比增长 25.00%（推算）。",
                    kind="inference",
                    evidence_ids=["E1.S1"],
                )
            ],
            missing_info=[],
        ),
        ensure_ascii=False,
    )
    reply = dict(choices=[dict(finish_reason="stop", message=dict(content=content))])
    answer = resolve_answer(reply, c, payload)
    sent = json.loads(payload["messages"][1]["content"])["calculations"]
    claims = deepcopy(answer["claims"])
    assert mark_unsupported(claims, calculated=sent) == 0
    assert claims[0]["calculations"] == [
        dict(id="K1", result="25.00%", formula=CALCULATION["formula"])
    ]
    # Without the calculation the same figure is one the cited text does not give.
    assert mark_unsupported(deepcopy(answer["claims"])) == 1
    # A claim not citing the calculation's evidence does not take its result.
    other = [dict(answer["claims"][0], citations=[])]
    assert mark_unsupported(other, calculated=sent) == 1 and "calculations" not in other[0]


class CalculatingGateway(FakeGateway):
    """Answers with the calculated growth, citing the first evidence item."""

    def complete_with_metadata(self, payload):
        if payload["response_format"]["json_schema"]["name"] != "grounded_answer":
            return super().complete_with_metadata(payload)
        self.calls.append(deepcopy(payload))
        ids = json.loads(payload["messages"][1]["content"])["evidence"]
        answer = dict(
            status="supported",
            claims=[
                dict(
                    text="营业收入同比增长 25.00%（推算）。",
                    kind="inference",
                    evidence_ids=[ids[0]["id"]],
                )
            ],
            missing_info=[],
        )
        return dict(
            choices=[dict(finish_reason="stop", message=dict(content=json.dumps(answer)))],
            usage=dict(prompt_tokens=42, completion_tokens=20),
        ), dict(input_tokens=42, output_budget=payload["max_tokens"], context_tokens=4096)


def test_the_agent_calculates_and_the_answer_shows_the_formula(tmp_path, monkeypatch):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False, agent_calculator="on")
    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    indexes.build(make_snapshot(tmp_path, embedding, texts=TEXTS), embedding).close()
    monkeypatch.setattr("kb_agent.qa.pipeline.model_fingerprint", lambda *a: embedding.fingerprint)
    retriever = LibraryRetriever(settings, embedder=embedding, indexes=indexes)
    worker = RetrievalRuntime(
        settings, corpus="library", factory=lambda _: retriever, timeout_seconds=8
    )

    def read(observations):
        hit = observations[-1]["result"]["data"]["hits"][0]
        return action("read_context", ref_id=hit["ref_id"])

    def context_of(observations):
        return next(
            o["result"]["data"]["context"]["context_id"]
            for o in observations
            if o["action"]["tool"] == "read_context"
        )

    def calculate(observations):
        read_id = context_of(observations)
        return action(
            "calculate",
            op="yoy",
            inputs=[
                dict(context_id=read_id, figure="55亿元"),
                dict(context_id=read_id, figure="44亿元"),
            ],
        )

    def finish(observations):
        return action("finish", status="sufficient", context_ids=[context_of(observations)])

    planner = ScriptPlanner([action("keyword_search", query="营业收入"), read, calculate, finish])
    gateway = CalculatingGateway()
    with TestClient(
        create_app(
            settings, worker=worker, gateway=gateway, corpus="library", agent=PlannerLoop(planner)
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        response = client.post("/qa", json={"question": "自编公司营业收入同比增长多少？"})
        assert response.status_code == 200, response.text
        answer = response.json()
    [claim] = answer["claims"]
    assert claim["calculations"] == [
        dict(id="K1", result="25.00%", formula="(55亿元 − 44亿元) ÷ 44亿元 × 100% = 25.00%")
    ]
    assert claim["unsupported_figures"] == []
    sent = json.loads(gateway.calls[0]["messages"][1]["content"])
    assert sent["calculations"][0]["evidence_ids"] == [claim["evidence_ids"][0]]
    assert gateway.calls[0]["messages"][0]["content"].endswith(CALCULATION_PROMPT)
