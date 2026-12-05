"""Observers must not change QA, hide unknown usage, retry, or leak answer labels."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_retrieval_service import fixture, record

from kb_agent.agents.loop import AgentError
from kb_agent.config import LocalSettings
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.quality_execution import execute, readback
from kb_agent.evaluation.recording import RecordedGateway, RecordedPlanner, usage
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.service import RetrievalService


@pytest.mark.parametrize(
    "raw,status",
    [
        (None, "unknown"),
        ({}, "invalid"),
        ({"prompt_tokens": True, "completion_tokens": 1}, "invalid"),
        ({"prompt_tokens": -1, "completion_tokens": 1}, "invalid"),
        ({"prompt_tokens": 12, "completion_tokens": 3}, "reported"),
    ],
)
def test_usage_never_substitutes_preflight_or_accepts_bool(raw, status):
    assert usage({"usage": raw})["status"] == status


@pytest.mark.parametrize("failure", ["preflight", "after_send", None])
def test_gateway_preserves_metadata_observer_and_unknown_attempts(failure):
    events = []
    response = {"usage": {"prompt_tokens": 9, "completion_tokens": 2}}
    metadata = dict(
        input_tokens=10, output_budget=256, context_tokens=4096, preflight_ms=1, generation_ms=2
    )

    def complete(payload, **control):
        if failure == "preflight":
            raise ValueError("PREFLIGHT")
        control["observer"](True)
        if failure == "after_send":
            raise ValueError("UNKNOWN")
        control["observer"](False)
        return response, metadata

    gateway = RecordedGateway(SimpleNamespace(complete_bounded=complete), Path("unused.json"))
    with patch("kb_agent.evaluation.recording.write_json"):
        if failure:
            with pytest.raises(ValueError):
                gateway.complete_bounded({}, observer=events.append)
        else:
            returned, meta = gateway.complete_bounded({}, observer=events.append)
            assert returned is response and meta is metadata
    row = gateway.calls[0]
    assert row["attempted"] is (failure != "preflight")
    assert row["returned"] is (failure is None)
    assert row["usage"]["input_tokens"] == (9 if failure is None else None)
    assert events == ([] if failure == "preflight" else [True] if failure else [True, False])


def test_record_failure_prevents_generation_and_future_calls():
    underlying = MagicMock()
    gateway = RecordedGateway(underlying, Path("unused.json"))
    with patch("kb_agent.evaluation.recording.write_json", side_effect=OSError):
        with pytest.raises(OSError):
            gateway.complete_bounded({})
        with pytest.raises(ValueError, match="RECORD_FAILED"):
            gateway.complete_bounded({})
    underlying.complete_bounded.assert_not_called()


def test_rejected_action_is_in_schema_denominator():
    gateway = MagicMock(calls=[dict(returned=True, schema_valid=None)])
    planner = RecordedPlanner(LocalSettings(), gateway=gateway)
    with pytest.raises(AgentError) as failed:
        planner.restore_response({"choices": [{"message": {"content": "bad-json"}}]}, [])
    assert failed.value.code == "AGENT_ACTION_INVALID"
    assert gateway.calls[-1]["schema_valid"] is False


def test_finish_stage_search_is_schema_invalid_even_when_action_is_valid():
    gateway = MagicMock(calls=[dict(returned=True, phase="readonly_agent_finish")])
    planner = RecordedPlanner(LocalSettings(), gateway=gateway)
    response = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps(
                        dict(tool="keyword_search", arguments=dict(query="test", top_k=5))
                    )
                },
            }
        ]
    }
    planner.restore_response(response, [])
    assert gateway.calls[-1]["schema_valid"] is False


@pytest.mark.parametrize("error,calls", [("CONVERSATION_HISTORY_UNAVAILABLE", 0), (None, 1)])
def test_correct_history_count_does_not_hide_unreadable_result_or_generation(error, calls):
    detail = dict(conversation_id="a", turns=[dict(run_id="r", error_code=error, result={})])
    assert not readback(detail, {"r": digest({})}, calls)["valid"]


def test_same_retrieval_records_both_rankings_and_detaches_observer():
    rows = [record(str(i), text=f"自编资料{i}，要求人工确认。") for i in range(7)]
    repository, backend, adapter, _ = fixture(rows)
    seen = []

    def observe(value):
        seen.append(json.loads(json.dumps(value)))
        value["selected"][0]["text"] = "must not change QA"

    service = RetrievalService(
        repository,
        adapter,
        candidate_k=7,
        reranker=SimpleNamespace(score=lambda q, texts: list(range(len(texts)))),
        observer=observe,
    )
    result = service.retrieve("自编", 5, strategy="dense")
    assert backend.calls == [("自编", 7)]
    assert len(seen[0]["candidates"]) == 7 and len(seen[0]["selected"]) == 5
    assert seen[0]["selected"][0]["metadata"]["source_id"] == "6"
    assert result.snapshot_id == seen[0]["snapshot_id"]
    assert result.catalog()[0]["text"] != "must not change QA"
    service._observer = MagicMock(side_effect=OSError)
    with pytest.raises(RetrievalError):
        service.retrieve("自编", 5, strategy="dense")


def run_multi_turn_case(failed, **options):
    calls, histories, runs, active_rows = [], {}, {}, {}

    def create(**kwargs):
        identifier = str(len(histories))
        histories[identifier] = []
        return dict(conversation_id=identifier)

    conversations = SimpleNamespace(
        create=create,
        detail=lambda cid: dict(
            conversation_id=cid, turns=[dict(run_id=r, result={}) for r in histories[cid]]
        ),
    )
    pipeline = SimpleNamespace(
        conversations=conversations,
        worker=SimpleNamespace(ready=True),
        store=SimpleNamespace(load=lambda identifier: runs[identifier]),
    )

    def submit(question, strategy, *, conversation_id):
        identifier = str(len(calls))
        calls.append((question, strategy, conversation_id))
        if conversation_id is not None:
            histories[conversation_id].append(identifier)
        runs[identifier] = dict(request_id=identifier, question=question)
        active_rows[identifier] = dict(
            task_id=identifier,
            state="failed" if failed else "completed",
            error_code="QA_FAILED" if failed else None,
            requires_restart=False,
        )
        return dict(task_id=identifier, state=active_rows[identifier]["state"])

    tasks = SimpleNamespace(
        pipeline=pipeline,
        submit=submit,
        _get=lambda identifier: SimpleNamespace(planning_budget=None),
        read=lambda identifier, result=True: dict(result={}) if result else active_rows[identifier],
    )
    gateway = SimpleNamespace(calls=[], rows=lambda key: [], write_failed=False)
    case = dict(
        id="case",
        kind="multi",
        turns=[
            dict(id="one", question="问题一", required_points=["secret-label"]),
            dict(id="two", question="那它呢？", required_points=["secret-label"]),
        ],
    )
    report = dict(cases=[], library=dict(corpus_id="corpus"))
    with patch("kb_agent.evaluation.quality_execution.write_json"):
        execute(
            directory=Path("unused"),
            data={},
            chosen=[(0, case)],
            strategies=["fixed", "agent"],
            tasks=tasks,
            gateway=gateway,
            report=report,
            progress=MagicMock(),
            check=MagicMock(),
            **options,
        )
    return calls, histories, report


@pytest.mark.parametrize("failed", [False, True])
def test_case_conversations_are_isolated_and_failed_turns_not_retried(failed):
    calls, histories, report = run_multi_turn_case(failed)
    assert len(histories) == 2
    assert len(calls) == (2 if failed else 4)
    assert len(report["cases"]) == 4
    assert all("secret-label" not in question for question, *_ in calls)
    assert [r["state"] for r in report["cases"]] == (
        ["failed", "not_run"] * 2 if failed else ["completed"] * 4
    )
    if not failed:
        assert calls[0][2] == calls[1][2] != calls[2][2] == calls[3][2]


@pytest.mark.parametrize("failed", [False, True])
def test_the_no_memory_baseline_sends_every_turn_alone(failed):
    calls, histories, report = run_multi_turn_case(failed, history=False)
    assert histories == {}
    assert [conversation for *_, conversation in calls] == [None] * 4
    assert [question for question, *_ in calls[:2]] == ["问题一", "那它呢？"]
    assert all("conversation_readback" not in row for row in report["cases"])
    assert [r["state"] for r in report["cases"]] == ["failed" if failed else "completed"] * 4


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing violations only")
@pytest.mark.parametrize("failures", [1, 20])
def test_record_write_retries_brief_windows_sharing_violation(tmp_path, monkeypatch, failures):
    from kb_agent.evaluation import recording

    original = type(tmp_path).replace
    seen = []

    def flaky(self, target):
        seen.append(1)
        if len(seen) <= failures:
            raise OSError(0, "synthetic sharing violation", None, 32)
        return original(self, target)

    monkeypatch.setattr(type(tmp_path), "replace", flaky)
    monkeypatch.setattr(recording.time, "sleep", lambda seconds: None)
    target = tmp_path / "calls.json"
    if failures < 20:
        recording.write_json(target, {"calls": []})
        assert json.loads(target.read_text(encoding="utf-8")) == {"calls": []}
    else:
        with pytest.raises(PermissionError):
            recording.write_json(target, {"calls": []})
        assert not target.exists()
