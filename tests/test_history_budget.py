"""#42: a conversation's history compressed into a token budget, replayable as saved."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_conversation_api import create
from test_conversation_api import pipe as pipe_fixture
from test_conversation_api import session as session_fixture
from test_conversation_context import graph as graph_fixture
from test_qa_tasks import settled, submit

from kb_agent.llm.input_tokens import count_text_tokens

pipe, session, graph = pipe_fixture, session_fixture, graph_fixture
QUESTIONS = ("自编库存 AX-17 要求", "AX-18 呢？", "它们的复核人是谁？", "还有别的条件吗？")


def converse(client, app, budget):
    pipeline = app.state.pipeline
    pipeline.settings = pipeline.settings.model_copy(update=dict(history_token_budget=budget))
    cid = create(client, topic="AX-17", constraints="保留适用条件")["conversation_id"]
    runs = []
    for question in QUESTIONS:
        runs.append(submit(client, conversation_id=cid, question=question))
        assert settled(client, runs[-1])["state"] == "completed"
    last = pipeline.store.load(runs[-1])
    sent = json.loads(last["sent_payload"]["messages"][1]["content"])["intent_context"]
    return runs, last, sent


def size(context, settings):
    text = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    return count_text_tokens(text, settings)[0]


def test_off_keeps_three_full_turns_and_no_budget_fields(session):
    client, app, _ = session
    runs, last, sent = converse(client, app, 0)
    assert [t["question"] for t in sent["recent_turns"]] == list(QUESTIONS[:3])
    assert sent["earlier_questions"] == []
    assert "history_budget" not in last["memory_context"]


def test_a_tight_budget_keeps_questions_before_dropping_turns(session):
    client, app, _ = session
    _, _, full = converse(client, app, 0)
    settings = app.state.pipeline.settings
    budget = size(full, settings) - 1  # Just over: one step of compression is enough.
    runs, last, sent = converse(client, app, budget)
    # The oldest recent turn keeps only its question; nothing is dropped.
    assert [t["question"] for t in sent["recent_turns"]] == list(QUESTIONS[1:3])
    assert sent["earlier_questions"] == [QUESTIONS[0]]
    assert last["memory"]["earlier_run_ids"] == [runs[0]]
    assert last["memory"]["consulted_run_ids"] == runs[:3]
    report = last["memory_context"]
    assert report["history_budget"] == budget and report["history_tokens"] <= budget
    assert (report["compressed"], report["budget_dropped"]) == (1, 0)
    assert (report["final_retained"], report["final_dropped"]) == (3, 0)
    # Reopening rebuilds the same compressed context from the saved receipt.
    assert app.state.pipeline.result(runs[-1])["request_id"] == runs[-1]


def test_an_impossible_budget_keeps_topic_constraints_and_the_latest_turn(session):
    client, app, _ = session
    runs, last, sent = converse(client, app, 1)
    assert sent["topic"] == "AX-17" and sent["constraints"] == "保留适用条件"
    assert [t["question"] for t in sent["recent_turns"]] == [QUESTIONS[2]]
    assert sent["earlier_questions"] == []
    report = last["memory_context"]
    assert report["history_tokens"] > 1  # Over budget: the mandatory part still goes.
    assert report["compressed"] + report["budget_dropped"] >= 2
    assert (report["final_retained"], report["final_dropped"]) == (1, 2)
    assert last["memory"]["consulted_run_ids"] == runs[:3]  # Dependencies stay.
    assert app.state.pipeline.result(runs[-1])["request_id"] == runs[-1]
    trace = client.get(f"/runs/{runs[-1]}/trace").json()
    assert trace["memory_context"]["final_retained"] == 1


def test_with_a_summary_the_whole_summary_goes_before_recent_turns(tmp_path, graph):
    from types import SimpleNamespace

    from test_conversation_context import OWNER, synthetic_run
    from test_history_summary import receipt as summary_receipt

    from kb_agent.qa.conversation_context import ConversationContext
    from kb_agent.storage.catalog import Catalog
    from kb_agent.storage.conversations import ConversationStore, context_receipt

    p, _, _ = graph
    p.settings = SimpleNamespace(data_dir=tmp_path / "library", history_token_budget=1)
    with Catalog(p.settings.data_dir, initialize=True):
        pass
    with ConversationStore(p.settings.data_dir) as store:
        meta = store.create("自编讨论", project_scope="分组甲")
    owner = {k: meta[k] for k in OWNER}
    rows = [synthetic_run(p.store, owner=owner, number=i) for i in range(4)]
    ctx = ConversationContext(p, owner, meta, rows, 0, lambda: None)
    ctx.attach_summary(summary_receipt(rows[:1]))
    stored = context_receipt(ctx.value())
    assert stored["summary"]["retained"] is False
    assert stored["recent_run_ids"] == [rows[-1]["request_id"]]
    assert len(stored["consulted_run_ids"]) == 4  # Every consulted run stays a dependency.
    assert ctx.context()["summary_turns"] == [] and len(ctx.context()["recent_turns"]) == 1
    assert ctx.report["final_retained"] == 1 and ctx.report["compressed"] == 0
    ctx.check()  # The saved receipt still rebuilds the context.
