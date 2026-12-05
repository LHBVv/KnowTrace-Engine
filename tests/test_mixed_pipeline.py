"""Shared retrieval + owned mixed QA with synthetic web/model transport only."""

import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_loop import SEARCH, ScriptPlanner, action, read_previous
from test_agent_runtime import pipe as pipe_fixture
from test_mixed_history import no_external_io as no_external_io_fixture
from test_qa_api import FakeGateway

from kb_agent.agents.loop import PlannerLoop, planning_budget
from kb_agent.agents.tools import ToolError
from kb_agent.management.library import LibraryService
from kb_agent.network.control import WebError
from kb_agent.network.pages import PageSnapshot, extract
from kb_agent.network.policy import NetworkPolicy
from kb_agent.network.provider import SearchHit, SearchResult
from kb_agent.network.service import NetworkService
from kb_agent.network.snapshots import SnapshotStore
from kb_agent.qa.conversations import ConversationService
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.pipeline import PipelineError, QAPipeline
from kb_agent.qa.tasks import RequestControl
from kb_agent.storage.conversations import ConversationStore
from kb_agent.storage.qa_runs import RunStore, RunStoreError

no_external_io = no_external_io_fixture
pipe = pipe_fixture


def fetch(observations):
    return action(
        "fetch_page",
        result_id=observations[-1]["result"]["data"]["hits"][0]["result_id"],
        max_chars=37,
    )


def finish(observations):
    return action(
        "finish",
        status="sufficient",
        context_ids=[
            o["result"]["data"]["context"]["context_id"]
            for o in observations
            if o["action"]["tool"] in {"read_context", "review_web"}
            and "context" in o["result"]["data"]
        ],
    )


def review(observations):
    context = observations[-1]["result"]["data"]["context"]
    clues = next(
        o["result"]["data"]["unverified_clues"]
        for o in observations
        if o["action"]["tool"] == "web_search"
    )
    return action(
        "review_web",
        clue_id=clues[0]["clue_id"],
        context_id=context["context_id"],
        verdict="supported",
        quote=context["text"],
    )


def script():
    return [action("web_search", query_id="Q1"), fetch, review, SEARCH, read_previous, finish]


@pytest.fixture
def rig(pipe, monkeypatch):
    settings, start = pipe
    worker = start()
    worker.start()
    root = settings.data_dir / "network"
    network = NetworkService(root, key_env="KNOWTRACE_TEST_SEARCH_KEY")
    monkeypatch.setattr(network._credentials, "configured", lambda: True)
    network.configure(network.state()["revision"], NetworkPolicy(enabled=True))
    owners = []

    class Backend:
        active = False

        def __init__(self, **paths):
            self.store = SnapshotStore(paths["snapshots"])
            self.calls, self.closed = [], False
            self.on_close = lambda: None

        def search(self, query, allowed, control):
            self.calls.append(("search", query))
            return SearchResult(
                (
                    SearchHit("公开统计", "https://www.sse.com.cn/a"),
                    SearchHit("未采用政策", "https://www.cninfo.com.cn/b"),
                ),
                ("公开统计范围，仅作合成测试。",),
            )

        def fetch(self, url, allowed, run_id, control):
            self.calls.append(("fetch", url))
            raw = ("公开统计范围，仅作合成测试。" * 20).encode()
            text, truncated, charset = extract(raw, "text/plain; charset=utf-8", "identity")
            return self.store.save(
                run_id,
                PageSnapshot(
                    url,
                    url,
                    "2026-10-10T00:00:00+00:00",
                    "text/plain; charset=utf-8",
                    "identity",
                    charset,
                    text,
                    raw,
                    truncated,
                ),
                allowed,
                control,
            )

        def close(self):
            self.on_close()
            self.closed = True

    monkeypatch.setattr("kb_agent.network.service.NetworkBackend", Backend)

    def create(actions=None, limits=None):
        control = RequestControl("agent")
        network.submit(
            ["公开统计"],
            source_mode="local_first",
            selected_domains=["www.cninfo.com.cn", "www.sse.com.cn"],
            submit=lambda scope: network.attach(scope, control),
        )
        lease = control._network
        gateway = FakeGateway()
        gateway.hook = lambda: None

        def bounded(payload, **options):
            options["observer"](True)
            try:
                gateway.hook()
                return gateway.complete_with_metadata(payload)
            finally:
                options["observer"](False)

        gateway.complete_bounded = bounded
        planner = ScriptPlanner(script() if actions is None else actions)
        sessions, fixed_snapshots = [], []

        def loop(session):
            sessions.append(session)
            fixed = session._local.fixed_retrieve

            def capture(question):
                result = fixed(question)
                fixed_snapshots.append(deepcopy(result))
                return result

            session._local.fixed_retrieve = capture
            return PlannerLoop(planner, limits=limits)

        pipeline = QAPipeline(
            worker,
            gateway,
            RunStore(settings.data_dir / "qa-runs"),
            settings,
            corpus="library",
            library_access=LibraryAccess(settings),
            agent=PlannerLoop(planner),
            network=network,
            network_agent_factory=loop,
        )
        item = SimpleNamespace(
            pipeline=pipeline,
            network=network,
            control=control,
            lease=lease,
            backend=lease._backend,
            gateway=gateway,
            planner=planner,
            sessions=sessions,
            fixed_snapshots=fixed_snapshots,
            settings=settings,
            root=root,
            worker=worker,
        )
        owners.append(item)
        return item

    yield create
    for item in owners:
        try:
            item.control.close_network()
        except Exception:
            pass
        item.control.release_network()
    worker.close()
    try:
        network.close()
    except Exception:
        pass


def run(item):
    return item.pipeline.answer("自编库存问题", strategy="agent", control=item.control)


def test_mixed_planner_reuses_preparation_allowance_without_reopening_budget(rig):
    item = rig()
    budget = planning_budget(item.pipeline.agent.limits, item.control)
    budget.begin_step()
    budget.reserve(356, 10976)
    result = run(item)
    assert result["status"] == "supported"
    assert item.control.planning_budget is budget
    assert budget.steps == 7 and budget.reserved_tokens == 428
    assert item.planner.calls[0]["token_limit"] == 11644
    assert all(c["deadline"] == budget.deadline for c in item.planner.calls)
    record = item.pipeline.store.load(item.control.identifier)
    assert record["state"] == "completed"
    assert [step["step"] for step in record["agent_process"]] == list(range(2, 8))


def bind_conversation(item, conversation=None):
    p = item.pipeline
    p.store = RunStore(item.settings.data_dir / "app-runs")
    p.conversations = ConversationService(p, LibraryService(item.settings))
    if conversation is None:
        with ConversationStore(item.settings.data_dir) as store:
            conversation = store.create(
                title="自编会话", project_scope="甲", topic="库存", constraints="仅自编"
            )
    item.control.conversation = {
        k: conversation[k] for k in ("conversation_id", "generation", "revision")
    }
    item.gateway.measure_bounded = lambda payload, **kw: dict(
        input_tokens=100, output_budget=payload["max_tokens"]
    )
    return conversation


def test_mixed_memory_frozen_history_and_ancestor_web_revoke(rig):
    first = rig()
    conversation = bind_conversation(first)
    run(first)
    second = rig()
    bind_conversation(second, conversation)
    result = run(second)
    p, rid = second.pipeline, second.control.identifier
    record = p.store.load(rid)
    assert record["memory"]["consulted_run_ids"] == [first.control.identifier]
    payload = json.loads(record["sent_payload"]["messages"][1]["content"])
    assert payload["intent_context"]["recent_turns"][0]["question"] == "自编库存问题"
    assert p.result(rid) == result
    assert second.backend.calls == [("search", "公开统计"), ("fetch", "https://www.sse.com.cn/a")]
    second.network.configure(second.network.state()["revision"], NetworkPolicy(enabled=False))
    with pytest.raises(PipelineError, match="CONVERSATION_CONTEXT_UNAVAILABLE"):
        p.result(rid)


def test_mixed_projection_rechecks_conversation_tombstone_without_run_marker(rig):
    from kb_agent.retrieval.library import LibraryQueryError

    item = rig()
    conversation = bind_conversation(item)
    run(item)
    p, rid = item.pipeline, item.control.identifier
    view = p._historical_access(p.store.load(rid))
    with ConversationStore(item.settings.data_dir) as store:
        store.delete(conversation["conversation_id"], 0)
    assert not p.store.is_deleted(rid)
    with pytest.raises(LibraryQueryError, match="LIBRARY_ACCESS_BLOCKED"):
        view.check()


def test_owned_mixed_generation_persistence_history_and_complete_process(rig):
    item = rig()
    identifier = item.control.identifier

    def during_generation():
        assert item.pipeline.busy and not item.backend.closed
        assert not item.sessions[0]._closed
        assert item.sessions[0]._generation
        with pytest.raises(ToolError, match="TOOL_SESSION_CLOSED"):
            item.sessions[0]._execute(SEARCH)

    item.gateway.hook = during_generation
    result = run(item)
    assert result["status"] == "supported"
    assert len(item.gateway.calls) == 1 and item.backend.closed
    assert not item.pipeline.busy and not item.network._leases
    assert item.sessions[0]._closed
    assert item.pipeline.result(identifier) == result
    view = item.pipeline.process(identifier)
    assert len(view["steps"]) == 6
    assert view["steps"][0]["result"]["hits"][1]["url"] == "https://www.cninfo.com.cn/b"
    raw = json.dumps(view)
    assert "source_path" not in raw and "snapshot_sha256" not in raw
    assert item.pipeline.citation(identifier, "E1.S1")["scope"] == "web_snapshot"
    assert not item.pipeline.network_supported


def test_real_fixed_fallback_keeps_scopes_and_uses_independent_history(rig):
    item = rig([action("web_search", query_id="Q1"), "bad JSON"])
    result = run(item)
    record = item.pipeline.store.load(item.control.identifier)
    assert record["agent"]["mode"] == "fallback"
    assert record["mixed_evidence"]["version"] == "mixed-local-fallback-v1"
    assert result["source_notes"][0]["code"] == "LOCAL_FALLBACK"
    assert record["mixed_evidence"]["evidence"] == item.fixed_snapshots[0]["evidence"]
    assert record["mixed_evidence"]["catalog"] == item.fixed_snapshots[0]["catalog"]
    assert item.pipeline.result(item.control.identifier) == result
    assert item.pipeline.process(item.control.identifier)["mode"] == "fallback"
    assert len(item.gateway.calls) == 1


def test_empty_selection_never_calls_final_model(rig):
    item = rig([action("finish", status="insufficient", context_ids=[])])
    result = run(item)
    assert result["status"] == "insufficient" and not item.gateway.calls
    assert item.pipeline.result(item.control.identifier) == result
    assert item.pipeline.process(item.control.identifier)["evidence"] == []


@pytest.mark.parametrize("point", ["generation", "resolve", "cleanup", "commit"])
@pytest.mark.parametrize("change", ["cancel", "revoke", "timeout"])
def test_interruption_never_commits_or_retries(rig, monkeypatch, point, change):
    item = rig()

    def stop():
        if change == "cancel":
            item.control.cancel()
        elif change == "revoke":
            item.network.configure(item.network.state()["revision"], NetworkPolicy())
        else:
            item.control.deadline = time.monotonic() - 1

    if point == "generation":
        item.gateway.hook = stop
    elif point == "resolve":
        from kb_agent.grounding.mixed_evidence import SealedMixedEvidence

        original = SealedMixedEvidence.resolve_answer

        def resolving(*args, **kwargs):
            result = original(*args, **kwargs)
            stop()
            return result

        monkeypatch.setattr(SealedMixedEvidence, "resolve_answer", resolving)
    elif point == "cleanup":
        item.backend.on_close = stop
    else:
        original = item.lease.begin_commit

        def commit():
            stop()
            original()

        item.lease.begin_commit = commit
    with pytest.raises(PipelineError):
        run(item)
    assert item.pipeline.store.load(item.control.identifier)["state"] != "completed"
    assert len(item.gateway.calls) <= 1 and item.backend.closed
    assert not item.pipeline.busy and not item.network._leases


def test_local_session_close_failure_retains_activity_gate(rig, monkeypatch):
    item = rig()
    original = item.worker.tool_session

    def session(**kwargs):
        result = original(**kwargs)
        close = result.close

        def failed_close():
            close()
            raise WebError("WEB_CLEANUP_FAILED")

        result.close = failed_close
        return result

    monkeypatch.setattr(item.worker, "tool_session", session)
    with pytest.raises(PipelineError, match="QA_CLEANUP_FAILED"):
        run(item)
    assert item.pipeline.busy and item.pipeline.recovery_required
    assert item.pipeline.store.load(item.control.identifier)["state"] == "failed"


def test_unselected_search_domain_revocation_blocks_only_process(rig):
    item = rig()
    result = run(item)
    item.network.configure(
        item.network.state()["revision"],
        NetworkPolicy(enabled=True, allowed_domains=("www.sse.com.cn",)),
    )
    assert item.pipeline.result(item.control.identifier) == result
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.process(item.control.identifier)


@pytest.mark.parametrize(
    "change", ["steps", "clue", "verdict", "quote", "offset", "receipt", "cross_run", "missing"]
)
def test_complete_process_receipt_cannot_be_replaced_by_selected_citations(rig, change):
    item = rig()
    run(item)
    identifier = item.control.identifier
    record = item.pipeline.store.load(identifier)
    path = item.root / "process" / (identifier + ".json")
    if change == "steps":
        record["agent_process"][0]["result"]["data"]["hits"][0]["title"] = "forged"
    elif change == "clue":
        record["agent_process"][0]["result"]["data"]["unverified_clues"][0]["text"] = "forged"
    elif change in {"verdict", "quote", "offset"}:
        data = record["agent_process"][2]["result"]["data"]
        if change == "verdict":
            data["verdict"] = "unsupported"
        elif change == "quote":
            data["context"]["text"] = "forged"
        else:
            data["context"]["start"] += 1
    elif change == "receipt":
        path.write_text("{}", encoding="utf-8")
    elif change == "cross_run":
        record["network_process"]["run_id"] = "f" * 32
    else:
        path.unlink()
    item.pipeline.store.save(record)
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.process(identifier)
    assert item.pipeline.citation(identifier, "E1.S1")["scope"] == "web_snapshot"


def test_process_before_close_rejects_controller_forged_observation(rig):
    item = rig()
    original = item.pipeline.network_agent_factory

    def factory(session):
        loop = original(session)
        old = loop.run

        def changed(*args, **kwargs):
            from dataclasses import replace

            result = old(*args, **kwargs)
            steps = result.process()
            steps[0]["result"]["data"]["hits"][0]["title"] = "forged"
            return replace(result, _process_json=json.dumps(steps))

        loop.run = changed
        return loop

    item.pipeline.network_agent_factory = factory
    with pytest.raises(PipelineError, match="TOOL_RESULT_INVALID"):
        run(item)
    assert not list((item.root / "process").glob("*.json"))


def test_generation_guards_outlive_planner_without_renewing_web_io(rig, monkeypatch):
    item = rig()
    original = time.monotonic

    def later():
        session = item.sessions[0]
        web_deadline = session._network._control.deadline
        assert session._local.deadline == item.control.deadline
        assert web_deadline < item.control.deadline
        monkeypatch.setattr(time, "monotonic", lambda: original() + 125)
        session._network._control.deadline = original() - 1
        session.check_current()
        with pytest.raises(WebError, match="WEB_TIMEOUT"):
            session._network.search("Q2")
        assert session._network._control.deadline < original()

    item.gateway.hook = later
    assert run(item)["status"] == "supported"
    assert len(item.gateway.calls) == 1


def test_revision_change_before_cancel_delivery_cannot_claim_commit(rig):
    item = rig()
    original = item.lease.begin_commit

    def racing_commit():
        # Simulate a policy revision becoming visible before cancellation delivery.
        with item.network._lock:
            item.network._revision = uuid4().hex
        assert not item.control.cancelled()
        original()

    item.lease.begin_commit = racing_commit
    with pytest.raises(PipelineError, match="WEB_POLICY_CHANGED"):
        run(item)
    assert not item.control._committing
    assert item.pipeline.store.load(item.control.identifier)["state"] == "failed"


@pytest.mark.parametrize("change", ["delete", "tamper", "revoke_domain"])
def test_unselected_fetched_page_is_required_for_process_only(rig, change):
    def second(observations):
        return action(
            "fetch_page",
            result_id=observations[0]["result"]["data"]["hits"][1]["result_id"],
            max_chars=25,
        )

    def only_first(observations):
        return action(
            "finish",
            status="sufficient",
            context_ids=[observations[2]["result"]["data"]["context"]["context_id"]],
        )

    item = rig([action("web_search", query_id="Q1"), fetch, review, second, only_first])
    result = run(item)
    identifier = item.control.identifier
    record = item.pipeline.store.load(identifier)
    assert item.pipeline.citation(identifier, "E1.S1")["scope"] == "web_snapshot"
    source = record["agent_process"][3]["result"]["data"]["context"]["source"]
    path = item.root / "snapshots" / identifier / (source["snapshot_id"] + ".json")
    if change == "delete":
        path.unlink()
    elif change == "tamper":
        path.write_text("{}", encoding="utf-8")
    else:
        item.network.configure(
            item.network.state()["revision"],
            NetworkPolicy(enabled=True, allowed_domains=("www.sse.com.cn",)),
        )
    assert item.pipeline.result(identifier) == result
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.process(identifier)


def test_process_projection_revocation_discards_result(rig, monkeypatch):
    from kb_agent.qa import process

    item = rig()
    run(item)
    original = process.process_view

    def changed(*args, **kwargs):
        value = original(*args, **kwargs)
        item.network.configure(item.network.state()["revision"], NetworkPolicy())
        return value

    monkeypatch.setattr(process, "process_view", changed)
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.process(item.control.identifier)


def test_final_save_failure_releases_owner_without_an_extra_generation(rig, monkeypatch):
    from kb_agent.storage.qa_runs import RunStoreError

    item = rig()
    original = item.pipeline.store.save

    def save(record):
        if record["state"] == "completed":
            raise RunStoreError("RUN_STORAGE_FAILED")
        return original(record)

    monkeypatch.setattr(item.pipeline.store, "save", save)
    with pytest.raises(PipelineError, match="RUN_STORAGE_FAILED"):
        run(item)
    assert item.backend.closed and not item.pipeline.busy and not item.network._leases
    assert len(item.gateway.calls) == 1
    assert item.pipeline.store.load(item.control.identifier)["state"] == "failed"


def test_fallback_chunk_and_equivalents_are_preserved_without_web_coercion(rig):
    item = rig(["bad JSON"])
    original = item.pipeline.network_agent_factory

    def factory(session):
        loop = original(session)
        fixed = session._local.fixed_retrieve

        def alternate(question):
            snapshot = fixed(question)
            for row, evidence in zip(snapshot["catalog"], snapshot["evidence"], strict=True):
                evidence["scope"] = "chunk"
                row["equivalent_sources"] = [deepcopy(row["metadata"])]
                evidence["equivalent_sources"] = [deepcopy(evidence["source"])]
            return snapshot

        session._local.fixed_retrieve = alternate
        return loop

    item.pipeline.network_agent_factory = factory
    result = run(item)
    citation = item.pipeline.citation(
        item.control.identifier, result["claims"][0]["evidence_ids"][0]
    )
    assert citation["scope"] == "chunk" and len(citation["equivalent_sources"]) == 1
    assert item.pipeline.result(item.control.identifier) == result


@pytest.mark.parametrize("kind", ["web", "url", "snapshot"])
def test_fallback_rejects_disguised_web_equivalent_before_generation(rig, kind):
    item = rig(["bad JSON"])
    original = item.pipeline.network_agent_factory

    def factory(session):
        loop = original(session)
        fixed = session._local.fixed_retrieve

        def tamper(question):
            snapshot = fixed(question)
            row, evidence = snapshot["catalog"][0], snapshot["evidence"][0]
            meta, source = deepcopy(row["metadata"]), deepcopy(evidence["source"])
            if kind == "web":
                meta["source_type"] = source["source_type"] = "web"
            elif kind == "url":
                meta["url"] = source["url"] = "https://www.cninfo.com.cn/forged"
            else:
                meta["original_url"] = "https://www.cninfo.com.cn/forged"
            row["equivalent_sources"] = [meta]
            evidence["equivalent_sources"] = [source]
            return snapshot

        session._local.fixed_retrieve = tamper
        return loop

    item.pipeline.network_agent_factory = factory
    with pytest.raises(PipelineError):
        run(item)
    assert not item.gateway.calls
    assert item.backend.closed and not item.pipeline.busy


def test_unselected_redirect_final_domain_is_independently_rechecked(rig):
    from dataclasses import replace

    def only_local(observations):
        return action(
            "finish",
            status="sufficient",
            context_ids=[observations[-1]["result"]["data"]["context"]["context_id"]],
        )

    item = rig([action("web_search", query_id="Q1"), fetch, SEARCH, read_previous, only_local])
    item.backend.search = lambda *args: SearchResult(
        (SearchHit("公开跳转", "https://www.cninfo.com.cn/redirect"),), ("公开统计范围。",)
    )
    original = item.backend.fetch

    def redirect(url, allowed, run_id, control):
        ref = original(url, allowed, run_id, control)
        page = item.backend.store.load(ref, allowed, control)
        return item.backend.store.save(
            run_id, replace(page, final_url="https://www.sse.com.cn/final"), allowed, control
        )

    item.backend.fetch = redirect
    result = run(item)
    item.network.configure(
        item.network.state()["revision"],
        NetworkPolicy(enabled=True, allowed_domains=("www.cninfo.com.cn",)),
    )
    assert item.pipeline.result(item.control.identifier) == result
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.process(item.control.identifier)


def test_constructor_cleanup_failure_retains_gate(rig, monkeypatch):
    from kb_agent.agents.network_tools import CombinedToolSession

    item = rig()
    original = item.worker.tool_session

    def session(**kwargs):
        local = original(**kwargs)
        close = local.close

        def failed_close():
            close()
            raise WebError("WEB_CLEANUP_FAILED")

        local.close = failed_close
        return local

    monkeypatch.setattr(item.worker, "tool_session", session)
    monkeypatch.setattr(
        CombinedToolSession,
        "check_current",
        lambda _: (_ for _ in ()).throw(WebError("WEB_CANCELLED")),
    )
    with pytest.raises(PipelineError, match="QA_CLEANUP_FAILED"):
        run(item)
    assert item.pipeline.busy and item.pipeline.recovery_required
    assert item.backend.closed and not item.gateway.calls


def test_unknown_final_model_transport_releases_the_gate_without_retry(rig):
    from kb_agent.llm.gateway import GatewayError

    item = rig()
    count = []

    def uncertain(payload, **options):
        count.append(True)
        options["observer"](True)
        raise GatewayError("LLM_TIMEOUT")

    item.gateway.complete_bounded = uncertain
    with pytest.raises(PipelineError, match="LLM_TIMEOUT"):
        run(item)
    assert len(count) == 1 and item.backend.closed
    # #22 0f: the model service is external, so the next question may go ahead.
    assert not item.pipeline.busy and not item.pipeline.recovery_required


@pytest.mark.parametrize("ending", ["success", "generation_failure", "cancel", "revoke"])
def test_accepted_network_usage_survives_terminal_paths_without_entering_model(rig, ending):
    from dataclasses import replace

    item = rig()
    original = item.backend.search
    item.backend.search = lambda *a: replace(
        original(*a), usage={"input_tokens": 12, "server_tool_use": {"web_search_requests": 2}}
    )

    def fail():
        raise RuntimeError("synthetic failure")

    if ending == "generation_failure":
        item.gateway.hook = fail
    elif ending == "cancel":
        item.gateway.hook = item.control.cancel
    elif ending == "revoke":
        item.gateway.hook = lambda: item.network.configure(
            item.network.state()["revision"], NetworkPolicy(enabled=False)
        )
    if ending == "success":
        run(item)
    else:
        with pytest.raises(PipelineError):
            run(item)
    record = item.pipeline.store.load(item.control.identifier)
    receipt = item.pipeline.network_usage(item.control.identifier)
    assert receipt["recorded"] and receipt["receipt"] == record["network_usage"]
    assert receipt["receipt"]["queries"][0]["usage"] == {
        "input_tokens": 12,
        "server_tool_use": {"web_search_requests": 2},
    }
    for key in ("sent_payload", "mixed_evidence", "network_process", "answer"):
        assert "server_tool_use" not in json.dumps(record.get(key))
    before = list(item.backend.calls)
    item.pipeline.network_usage(item.control.identifier)
    assert item.backend.calls == before


def test_overlong_mixed_request_drops_its_lowest_item_and_reads_back(rig):
    """#15: web plus local evidence is fitted like local evidence, through the seal."""
    from kb_agent.llm.gateway import GatewayError

    item = rig()
    measured = []

    def measure(payload, **control):
        evidence = json.loads(payload["messages"][1]["content"])["evidence"]
        parents = list(dict.fromkeys(e["id"].split(".")[0] for e in evidence))
        measured.append((parents, payload["max_tokens"]))
        if len(parents) > 1:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return dict(input_tokens=3500, output_budget=payload["max_tokens"], context_tokens=4096)

    item.gateway.measure_bounded = measure
    result = run(item)
    record = item.pipeline.store.load(item.control.identifier)
    # The selection was web page E1 then the local read E2; the local tail went first.
    assert [p[0] for p in measured] == [["E1", "E2"], ["E1", "E2"], ["E1"]]
    assert measured[-1][1] == 512  # Measured at the output floor, then given the room left.
    assert record["evidence_fit"] == dict(
        version=1, configured_output_tokens=1024, output_tokens=596, omitted=["E2"]
    )
    sent = json.loads(record["sent_payload"]["messages"][1]["content"])
    assert {e["id"].split(".")[0] for e in sent["evidence"]} == {"E1"}
    assert sent["evidence"][0]["source_type"] == "web"
    assert record["sent_payload"]["max_tokens"] == 596
    assert {r["parent_evidence_id"] for r in record["sent_catalog"]} == {"E1"}
    assert len(record["mixed_evidence"]["catalog"]) > len(record["sent_catalog"])
    assert result["status"] == "supported" and result["omitted_evidence"] == 1
    assert len(item.gateway.calls) == 1
    # History rebuilds the fitted request exactly; the dropped item cannot be cited.
    assert item.pipeline.result(item.control.identifier) == result
    with pytest.raises(RunStoreError, match="RUN_NOT_FOUND"):
        item.pipeline.citation(item.control.identifier, "E2.S1")
