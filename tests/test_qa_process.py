"""Process content stays local, version-gated and separate from metadata traces."""

import json
import sys
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_loop import SEARCH, ScriptPlanner, finish_previous, read_previous
from test_agent_tools import engine as engine_fixture
from test_library_qa import library as library_fixture
from test_library_qa import publish_next
from test_qa_api import FakeGateway, FakeWorker

from kb_agent.agents.loop import AgentError, PlannerLoop
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.pipeline import PipelineError, QAPipeline
from kb_agent.qa.process import process_view
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.qa_runs import RunStore

engine, library = engine_fixture, library_fixture


def test_tool_audit_survives_finish_fallback_and_terminal_error(engine):
    for ending in (finish_previous, "invalid", AgentError("AGENT_CANCELLED")):
        session = engine.tool_session()
        planner = ScriptPlanner([SEARCH, read_previous, ending])

        def fallback(question, session=session):
            return dict(corpus_id=session.corpus_id, catalog=[])

        if isinstance(ending, Exception):
            with pytest.raises(AgentError) as failed:
                PlannerLoop(planner).run("AX-17", session, fallback=fallback)
            outcome = failed.value
        else:
            outcome = PlannerLoop(planner).run("AX-17", session, fallback=fallback)
        steps = outcome.process()
        assert len(steps) == (3 if ending is finish_previous else 2)
        assert steps[0]["action"]["arguments"]["query"] == "AX-17 库存"
        assert steps[1]["result"]["data"]["context"]["text"]
        assert all(s["elapsed_ms"] >= 0 for s in steps)
        steps.clear()
        assert outcome.process()
        assert "AX-17" not in json.dumps(outcome.trace(), ensure_ascii=False)


def test_failed_tool_preserves_only_controlled_error(engine):
    session = engine.tool_session()
    planner = ScriptPlanner(
        [dict(tool="read_context", arguments={"ref_id": "L" + "a" * 32 + "_1"})]
    )
    with pytest.raises(AgentError) as failed:
        PlannerLoop(planner).run("自编", session)
    step = failed.value.process()[0]
    assert step["error_code"] == "TOOL_TARGET_NOT_FOUND" and "result" not in step


def test_projection_drops_private_nested_metadata(engine):
    outcome = PlannerLoop(ScriptPlanner([SEARCH, read_previous, finish_previous])).run(
        "AX-17", engine.tool_session()
    )
    steps = outcome.process()
    steps[0]["result"]["data"]["hits"][0]["source_path"] = "private-path"
    steps[1]["result"]["data"]["context"]["source"]["source_path"] = "private-path"
    view = process_view(dict(request_id="a" * 32, agent_process=steps, raw_response="private-raw"))
    encoded = json.dumps(view, ensure_ascii=False)
    assert "AX-17" in encoded and "private-" not in encoded


@pytest.mark.parametrize("change", ["revision", "delete"])
def test_all_corpus_gate_covers_content_absent_from_final_catalog(library, change):
    settings, embedding, _, repository = library
    store = RunStore(settings.data_dir / "test-runs")
    identifier = uuid4().hex
    # Empty sent_catalog deliberately makes historical citation checks vacuous.
    record = dict(
        request_id=identifier,
        state="failed",
        corpus="library",
        corpus_id=repository.corpus_id,
        sent_catalog=[],
        agent_process=[],
        question="自编未选中资料",
    )
    store.save(record)
    pipeline = QAPipeline(
        FakeWorker(),
        FakeGateway(),
        store,
        settings,
        corpus="library",
        library_access=LibraryAccess(settings),
    )
    assert pipeline.process(identifier)["question"] == record["question"]
    if change == "revision":
        publish_next(settings, embedding)
    else:
        with Catalog(settings.data_dir) as catalog:
            catalog._connection.execute(
                "UPDATE documents SET deleted=1 WHERE doc_id=?",
                (repository.records()[0]["doc_id"],),
            )
            catalog._connection.commit()
    with pytest.raises(PipelineError, match="LIBRARY_(CORPUS_CHANGED|ACCESS_BLOCKED)"):
        pipeline.process(identifier)


def test_deletion_during_projection_is_rechecked(library, monkeypatch):
    settings, _, _, repository = library
    store = RunStore(settings.data_dir / "projection-runs")
    identifier = uuid4().hex
    store.save(
        dict(
            request_id=identifier,
            state="completed",
            corpus="library",
            corpus_id=repository.corpus_id,
            sent_catalog=[],
        )
    )
    pipeline = QAPipeline(
        FakeWorker(),
        FakeGateway(),
        store,
        settings,
        corpus="library",
        library_access=LibraryAccess(settings),
    )

    def change_then_project(run):
        with Catalog(settings.data_dir) as catalog:
            catalog._connection.execute(
                "UPDATE documents SET deleted=1 WHERE doc_id=?",
                (repository.records()[0]["doc_id"],),
            )
            catalog._connection.commit()
        return {"private": "must not be returned"}

    monkeypatch.setattr("kb_agent.qa.process.process_view", change_then_project)
    with pytest.raises(PipelineError, match="LIBRARY_CORPUS_CHANGED"):
        pipeline.process(identifier)


@pytest.mark.parametrize("change", ["delete", "rename"])
def test_unselected_second_document_blocks_process_but_not_first_citation(library, change):
    from kb_agent.retrieval.library import LibraryRetriever

    settings, embedding, indexes, _ = library
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as engine:
        selected = engine.retrieve("库存编号?").catalog()
    with Catalog(settings.data_dir) as catalog:
        source = catalog.register_source(settings.data_dir / "other-synthetic")
        doc = catalog.register_document(source.source_id, "unselected.md")
        doc = catalog.record_version(
            doc.doc_id,
            "f" * 64,
            parser_version="synthetic-v1",
            chunker_version=embedding.fingerprint["chunking"],
            embedding_version=embedding.fingerprint["sha256"],
        )
        row = dict(
            source="另一自编资料",
            source_id="other",
            source_path=str(Path(source.root_path) / doc.relative_path),
            location="第1段",
            text="未被最终选中的正文。",
        )
        catalog.publish_content(
            doc.doc_id,
            expected_revision=doc.current_revision,
            records=[row],
            chunks=[
                dict(
                    id="other",
                    text=row["text"],
                    metadata={k: v for k, v in row.items() if k != "text"} | {"chunk": 1},
                )
            ],
        )
        corpus_id = catalog.snapshot().corpus_id
    store = RunStore(settings.data_dir / "process-runs")
    identifier = uuid4().hex
    store.save(
        dict(
            request_id=identifier,
            state="completed",
            corpus="library",
            corpus_id=corpus_id,
            sent_catalog=selected,
            citations={"E1.S1": {"supporting_quote": selected[0]["text"]}},
            agent_process=[],
        )
    )
    pipeline = QAPipeline(
        FakeWorker(),
        FakeGateway(),
        store,
        settings,
        corpus="library",
        library_access=LibraryAccess(settings),
    )
    assert pipeline.process(identifier)["evidence"]
    with Catalog(settings.data_dir) as catalog:
        if change == "delete":
            catalog._connection.execute(
                "UPDATE documents SET deleted=1 WHERE doc_id=?", (doc.doc_id,)
            )
            catalog._connection.commit()
        else:
            catalog.rename_document(doc.doc_id, "renamed.md")
    assert pipeline.citation(identifier, "E1.S1")["supporting_quote"] == selected[0]["text"]
    with pytest.raises(PipelineError, match="LIBRARY_(CORPUS_CHANGED|ACCESS_BLOCKED)"):
        pipeline.process(identifier)


def test_calculator_and_skill_steps_project_and_report_progress():
    # #86 / #43: optional local steps; they once failed the progress whitelist (AGENT_FAILED).
    from kb_agent.qa.process import tool_step
    from kb_agent.qa.tasks import RequestControl

    calc = dict(
        step=2,
        action=dict(
            tool="calculate",
            arguments=dict(
                op="yoy",
                inputs=[
                    dict(context_id="C" + "a" * 32 + "_1", figure="55亿元"),
                    dict(context_id="C" + "a" * 32 + "_1", figure="44亿元"),
                ],
            ),
        ),
        result=dict(data=dict(calculation=dict(calculation_id="K1", result="25.00%"))),
    )
    skill = dict(
        step=1,
        action=dict(tool="load_skill", arguments=dict(name="finance-metrics")),
        result=dict(data=dict(skill="finance-metrics", instructions="自编说明")),
    )
    assert tool_step(calc)["result"] == dict(calculation=dict(calculation_id="K1", result="25.00%"))
    assert tool_step(skill)["result"] == dict(skill="finance-metrics")
    control = RequestControl("agent")
    for tool in ("calculate", "load_skill"):
        control.update("agent_tool", step=1, tool=tool)
