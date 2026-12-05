"""Live comparison control checks without loading models or custom material."""

import importlib.util
import json
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "check_agent_e2e", ROOT / "scripts/check_agent_e2e.py"
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def test_dry_run_ignores_config_and_never_creates_a_model_or_library(tmp_path):
    # A missing config must not be read before the explicit --run switch.
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            "-B",
            str(ROOT / "scripts/check_agent_e2e.py"),
            "--config",
            str(tmp_path / "missing.toml"),
        ],
        cwd=tmp_path,
        capture_output=True,
        timeout=15,
        encoding="utf-8",
    )
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["questions"] == 8 and result["model_started"] is False
    assert not list(tmp_path.iterdir())


def test_frozen_case_expectations_are_separate_from_source_content():
    data, dataset_hash, material_hash = comparison.fixture()
    assert len(dataset_hash) == len(material_hash) == 64 and dataset_hash != material_hash
    assert len({d["id"] for d in data["documents"]}) == len(data["documents"])
    assert {c["id"] for c in data["cases"]} == {
        "direct",
        "two-sources",
        "combined",
        "identifier",
        "long-context",
        "missing",
        "false-premise",
        "injection",
    }
    assert all(
        "checks" not in document and "question" not in document for document in data["documents"]
    )
    long_doc = next(d for d in data["documents"] if d["id"] == "restore-manual")
    assert long_doc["text"].index("等待90秒") > 2000
    assert "{padding}" not in long_doc["text"]


def test_subset_preserves_original_order_and_rejects_unknown_or_duplicate_ids():
    data, _, _ = comparison.fixture()
    selected = comparison.selected_cases(data, ["injection", "direct"])
    assert [(index, row["id"]) for index, row in selected] == [(0, "direct"), (7, "injection")]
    for invalid in ([], ["injection", "injection"], ["unknown"]):
        with pytest.raises(ValueError, match="CASE_SELECTION_INVALID"):
            comparison.selected_cases(data, invalid)


def test_private_diagnostic_reports_union_of_read_ranges_without_sensitive_text():
    private = "private-query-document-path-and-body"
    hit = dict(ref_id=private, doc_id=private, location=private, match_start=0, match_end=150)
    observations = [
        dict(
            action=dict(tool="keyword_search", arguments=dict(query=private)),
            result=dict(data=dict(hits=[hit])),
        )
    ]
    for index, (start, end) in enumerate([(0, 100), (50, 150), (0, 150)]):
        observations.append(
            dict(
                action=dict(tool="read_context", arguments=dict(ref_id=private, start=start)),
                result=dict(
                    data=dict(
                        context=dict(
                            context_id=f"{private}-{index}",
                            doc_id=private,
                            source=dict(location=private, source_path=private),
                            text=private,
                            start=start,
                            end=end,
                            truncated=True,
                            next_start=end,
                        )
                    )
                ),
            )
        )
    result = comparison.diagnostic_history(observations)
    assert [row["new_read_characters"] for row in result["history"][1:]] == [100, 50, 0]
    assert private not in json.dumps(result)
    repeated = comparison.diagnostic_history(
        observations, dict(tool="keyword_search", arguments=dict(query=private))
    )
    assert repeated["proposed_action"]["query"] == repeated["history"][0]["query"] == 1


def test_diagnostic_probe_preserves_planner_response_and_failure_without_recording_text(
    tmp_path, monkeypatch
):
    from kb_agent.agents.planner import LocalPlanner
    from kb_agent.config import LocalSettings
    from kb_agent.llm.gateway import GatewayError

    response = dict(
        choices=[
            dict(
                finish_reason="stop",
                message=dict(
                    content='{"tool":"finish","arguments":{"decision":"lookup_incomplete","context_ids":[]}}'
                ),
            )
        ],
        usage=dict(prompt_tokens=5, completion_tokens=8, private="private-data"),
        timings=dict(
            cache_n=3, prompt_n=2, prompt_ms=10.0, invalid=float("nan"), private="private-data"
        ),
    )
    metadata = dict(input_tokens=5, output_budget=256, private="private-data")

    class Gateway:
        fail = False

        def complete_bounded(self, *args, **kwargs):
            if self.fail:
                raise GatewayError("LLM_TOKEN_BUDGET_EXCEEDED")
            return response, metadata

    gateway = Gateway()
    probe = comparison.DiagnosticPlanner(
        LocalPlanner(LocalSettings(), gateway=gateway), tmp_path / "probe.json"
    )
    control = dict(
        output_tokens=256,
        token_limit=12000,
        deadline=time.monotonic() + 10,
        cancelled=lambda: False,
    )
    probe.begin_case("injection")
    assert probe.plan("private-data", [], **control) == (response, metadata)
    first = json.loads(probe.path.read_text(encoding="utf-8"))["calls"][0]
    assert first["server_timings"]["cache_n"] == 3
    assert first["usage"]["completion_tokens"] == 8
    assert "private-data" not in json.dumps(first)
    assert first["message_common_prefix_characters"] == 0
    response["timings"]["prompt_n"] = 10**1000
    response["choices"][0]["message"]["content"] = "{}"
    assert probe.plan("private-data", [], **control) == (response, metadata)
    assert "prompt_n" not in probe.calls[-1]["server_timings"]
    assert probe.calls[-1]["action_error"] == "AGENT_ACTION_INVALID"
    probe.plan("private-data", [], **control)
    assert probe.calls[-1]["message_common_prefix_characters"] > 0
    probe.begin_case("direct")
    gateway.fail = True
    with pytest.raises(GatewayError, match="LLM_TOKEN_BUDGET_EXCEEDED"):
        probe.plan("private-data", [], **control)
    assert probe.calls[-1]["error_code"] == "LLM_TOKEN_BUDGET_EXCEEDED"
    assert "model_call" not in probe.calls[-1]
    assert probe.calls[-1]["message_common_prefix_characters"] == 0
    gateway.fail = False
    monkeypatch.setattr(
        comparison, "write_json", lambda *a: (_ for _ in ()).throw(PermissionError("private-data"))
    )
    assert probe.plan("private-data", [], **control) == (response, metadata)
    assert probe.write_failed
    assert probe.finish("private-data", [], **control) == (response, metadata)
    assert probe.calls[-1]["phase"] == "finish"
    assert probe.calls[-1]["step"] == 3  # Failure preflight also consumed one attempt.
    assert "private-data" not in json.dumps(probe.calls[-1])


@pytest.mark.parametrize(
    "mutation",
    ["duplicate_document", "path_id", "duplicate_case", "unknown_reference", "real_material_flag"],
)
def test_invalid_fixture_is_rejected_before_any_model_operation(tmp_path, monkeypatch, mutation):
    data = json.loads(comparison.FIXTURE.read_text(encoding="utf-8"))
    if mutation == "duplicate_document":
        data["documents"].append(data["documents"][0])
    elif mutation == "path_id":
        data["documents"][0]["id"] = "../outside"
    elif mutation == "duplicate_case":
        data["cases"].append(data["cases"][0])
    elif mutation == "unknown_reference":
        data["cases"][0]["checks"][0]["sources"] = ["unknown"]
    else:
        data["synthetic"] = False
    target = tmp_path / "fixture.json"
    target.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setitem(comparison.SUITES, "original", target)
    with pytest.raises(ValueError, match="FIXTURE_INVALID"):
        comparison.fixture()


@pytest.mark.parametrize(
    "state,corpus,identity_error",
    [
        ("failed", None, None),
        ("cancelled", None, None),
        ("completed", None, "CORPUS_CHANGED"),
        ("failed", "other-corpus", "CORPUS_CHANGED"),
        ("completed", "frozen-corpus", None),
    ],
)
def test_task_outcome_is_preserved_when_corpus_is_missing_or_changed(state, corpus, identity_error):
    active = dict(task_id="request", state=state, error_code="QA_NOT_READY", requires_restart=True)
    stored = dict(trace=[])
    if corpus is not None:
        stored["corpus_id"] = corpus
    row = comparison.case_record(
        active,
        stored,
        {"id": "direct"},
        "agent",
        100,
        ("fixed", "agent"),
        {"embedding_fingerprint": {"sha256": "frozen-index"}},
        "frozen-corpus",
    )
    assert row["state"] == state and row["error_code"] == "QA_NOT_READY"
    assert row["requires_restart"] is True
    assert row["corpus_observed"] is (corpus is not None)
    assert row.get("identity_error") == identity_error


def test_result_permission_failure_and_missing_run_preserve_completed_task():
    class Unreadable:
        def read(self, identifier):
            raise RuntimeError("permission revoked")

        def load(self, identifier):
            raise RuntimeError("run unavailable")

    row = comparison.finished_case(
        Unreadable(),
        Unreadable(),
        dict(task_id="request", state="completed", error_code=None, requires_restart=False),
        {"id": "direct"},
        "fixed",
        100,
        ("fixed", "agent"),
        {"embedding_fingerprint": {}},
        "frozen-corpus",
    )
    assert row["state"] == "completed" and row["error_code"] is None
    assert row["result"] is None and row["corpus_observed"] is False
    assert row["result_read_error"] == "RESULT_READ_FAILED"
    assert row["record_error"] == "RUN_RECORD_UNAVAILABLE"
    assert row["identity_error"] == "CORPUS_CHANGED"


@pytest.mark.parametrize("retrieval_key", ["retrieval", "agent_retrieval"])
def test_changed_observed_index_is_kept_separate_from_expected_index(retrieval_key):
    row = comparison.case_record(
        dict(task_id="request", state="completed", error_code=None, requires_restart=False),
        {"corpus_id": "frozen-corpus", retrieval_key: {"index": {"sha256": "changed"}}},
        {"id": "direct"},
        "agent",
        100,
        ("fixed", "agent"),
        {"embedding_fingerprint": {"sha256": "frozen"}},
        "frozen-corpus",
    )
    assert row["identity_error"] == "INDEX_CHANGED"
    assert row["index_fingerprint"] == {"sha256": "changed"}
    assert row["expected_index_fingerprint"] == {"sha256": "frozen"}


@contextmanager
def reader_without_delete_sharing(path, *, release_after=None):
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    api.CreateFileW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL
    handle = api.CreateFileW(str(path), 0x80000000, 1, None, 3, 128, None)
    assert handle != ctypes.c_void_p(-1).value
    lock = threading.Lock()
    closed = False

    def close():
        nonlocal closed
        with lock:
            if not closed:
                assert api.CloseHandle(handle)
                closed = True

    timer = threading.Timer(release_after, close) if release_after else None
    if timer:
        timer.start()
    try:
        yield
    finally:
        if timer:
            timer.cancel()
            timer.join(timeout=1)
        close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing contract")
def test_transient_real_windows_reader_does_not_abort_atomic_report_write(tmp_path):
    path = tmp_path / "progress.json"
    comparison.write_json(path, {"stage": "previous"})
    with reader_without_delete_sharing(path, release_after=0.075):
        comparison.write_json(path, {"stage": "current"})
    assert json.loads(path.read_text()) == {"stage": "current"}
    assert not path.with_suffix(".tmp").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing contract")
def test_persistent_windows_reader_fails_bounded_without_destroying_previous_report(tmp_path):
    path = tmp_path / "progress.json"
    comparison.write_json(path, {"stage": "previous"})
    started = time.monotonic()
    with reader_without_delete_sharing(path), pytest.raises(PermissionError):
        comparison.write_json(path, {"stage": "current"})
    assert time.monotonic() - started < 1.5
    assert json.loads(path.read_text()) == {"stage": "previous"}
    assert json.loads(path.with_suffix(".tmp").read_text()) == {"stage": "current"}


def test_unrelated_permission_error_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def denied(*args):
        calls.append(True)
        raise PermissionError("synthetic unrelated permission error")

    monkeypatch.setattr(Path, "replace", denied)
    with pytest.raises(PermissionError):
        comparison.write_json(tmp_path / "report.json", {"state": "pending"})
    assert calls == [True]


def test_retired_live_entry_stops_before_fixture_read(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["comparison", "--run"])
    monkeypatch.setattr(comparison, "fixture", lambda *a: pytest.fail("fixture read"))
    with pytest.raises(SystemExit) as exc:
        comparison.main()
    assert exc.value.code == 2
