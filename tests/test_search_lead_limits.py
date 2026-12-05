"""Synthetic summaries exceeding lead limits retain independently validated URLs."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_deepseek_search import payload, response
from test_network_backend import HOSTS, URL, FakeTransport, make_session

from kb_agent.network.backend import NetworkBackend
from kb_agent.network.control import NetworkControl, WebError
from kb_agent.network.deepseek import SearchResponseError, parse_search
from kb_agent.network.leads import (
    MAX_CLUE_BYTES,
    MAX_CLUES,
    MAX_CLUES_BYTES,
    bounded_clues,
    validate_clue_diagnostics,
)
from kb_agent.network.provider import DeepSeekSearch, SearchHit, SearchResult


@pytest.mark.parametrize(
    "texts,expected,dropped",
    [
        (["完整条件应保留。\n另一个结论。"], ("完整条件应保留。", "另一个结论。"), []),
        (
            ["\n".join(f"事实{i}" for i in range(MAX_CLUES + 3))],
            tuple(f"事实{i}" for i in range(MAX_CLUES)),
            [f"事实{i}" for i in range(MAX_CLUES, MAX_CLUES + 3)],
        ),
        (["甲" * 1000 + "\n短句保留"], ("短句保留",), ["甲" * 1000]),
        (
            ["\n".join(["a" * MAX_CLUE_BYTES] * 5)],
            tuple(["a" * MAX_CLUE_BYTES] * 4),
            ["a" * MAX_CLUE_BYTES],
        ),
    ],
)
def test_complete_fragments_are_kept_with_explicit_dropped_counts(texts, expected, dropped):
    clues, diagnostics = bounded_clues(texts)
    assert clues == expected
    assert len(clues) <= MAX_CLUES
    assert sum(len(text.encode()) for text in clues) <= MAX_CLUES_BYTES
    assert diagnostics == (
        dict(
            failure_stage="clue_limits",
            dropped_count=len(dropped),
            dropped_bytes=sum(len(text.encode()) for text in dropped),
        )
        if dropped
        else None
    )


def test_valid_search_sources_survive_all_oversized_remote_fragments():
    value = payload()
    value["content"][0]["text"] = "甲" * 1000
    parsed = parse_search(response(value), HOSTS, retain_clues=True)
    assert [source["url"] for source in parsed["sources"]] == [URL]
    assert parsed["clues"] == ()
    assert parsed["clue_diagnostics"] == dict(
        failure_stage="clue_limits", dropped_count=1, dropped_bytes=3000
    )
    assert "甲" not in json.dumps(parsed, ensure_ascii=False)


def test_provider_makes_one_post_and_retains_sources_and_count_diagnostics():
    value = payload()
    value["content"][0]["text"] = "\n".join(f"要点{i}" for i in range(MAX_CLUES + 1))
    transport = FakeTransport([response(value)])
    result = DeepSeekSearch(transport).search(
        "公开统计", HOSTS, "synthetic-secret", NetworkControl()
    )
    assert result.hits == (SearchHit("<script>untrusted</script>", URL),)
    assert len(result.clues) == MAX_CLUES and result.clue_diagnostics["dropped_count"] == 1
    assert len(transport.calls) == 1 and transport.calls[0][0] == "POST"
    sent = json.loads(transport.calls[0][2]["body"])
    assert sent["messages"] == [{"role": "user", "content": [{"type": "text", "text": "公开统计"}]}]
    assert "synthetic-secret" not in sent["system"]


def test_malformed_clue_has_its_own_fixed_failure_stage_and_no_response_text():
    value = payload()
    value["content"][0]["text"] = {"private": "synthetic-secret"}
    with pytest.raises(SearchResponseError) as exc:
        parse_search(response(value), HOSTS, retain_clues=True)
    assert exc.value.diagnostics["failure_stage"] == "clue_fields"
    assert "synthetic-secret" not in json.dumps(exc.value.diagnostics)


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"failure_stage": "private-text", "dropped_count": 1, "dropped_bytes": 1},
        {"failure_stage": "clue_limits", "dropped_count": True, "dropped_bytes": 1},
        {"failure_stage": "clue_limits", "dropped_count": 1, "dropped_bytes": 0},
        {"failure_stage": "clue_limits", "dropped_count": 1, "dropped_bytes": 2**31 + 1},
    ],
)
def test_dropped_diagnostics_reject_extensions_or_unbounded_values(value):
    with pytest.raises(WebError, match="WEB_SEARCH_INVALID"):
        validate_clue_diagnostics(value)


def test_session_retains_diagnostics_without_exposing_mutable_internal_state(tmp_path):
    diagnostic = dict(failure_stage="clue_limits", dropped_count=1, dropped_bytes=3000)

    class Provider:
        def search(self, *args):
            return SearchResult((SearchHit("来源", URL),), (), clue_diagnostics=diagnostic)

    session, _, _ = make_session(tmp_path, provider=Provider())
    assert session.search("Q1")
    assert session.search_clues("Q1") == []
    obtained = session.search_diagnostics("Q1")
    assert obtained == diagnostic
    obtained["dropped_count"] = 99
    assert session.search_diagnostics("Q1")["dropped_count"] == 1
    with pytest.raises(WebError, match="WEB_SEARCH_LIMIT"):
        session.search("Q1")


def test_untrusted_public_sources_are_reported_without_authorizing_or_fetching():
    value = payload("https://public.example/record")
    value["content"][-1]["content"].append(
        dict(type="web_search_result", title="private", url="https://127.0.0.1/")
    )
    transport = FakeTransport([response(value)])
    result = DeepSeekSearch(transport).search(
        "公开统计", HOSTS, "synthetic-secret", NetworkControl()
    )
    assert result.hits == ()
    assert result.blocked_hits == (
        SearchHit("<script>untrusted</script>", "https://public.example/record"),
    )
    assert len(transport.calls) == 1


def test_blocked_sources_have_no_handle_or_history_access(tmp_path):
    class Provider:
        def search(self, *args):
            return SearchResult(
                (), (), blocked_hits=(SearchHit("来源", "https://public.example/x"),)
            )

    session, _, _ = make_session(tmp_path, provider=Provider())
    assert session.search("Q1") == []
    assert session.blocked_sources("Q1") == [
        dict(host="public.example", title="来源", url="https://public.example/x")
    ]
    assert session.history_dependencies() == dict(urls=[], snapshots=[])
    assert not session._results
    with pytest.raises(WebError, match="WEB_RESULT_HANDLE_INVALID"):
        session.fetch("https://public.example/x")


def test_blocked_source_collection_remains_small_and_has_no_raw_body():
    value = payload("https://public.example/record")
    value["content"][-1]["content"] = [
        dict(type="web_search_result", title="source" + str(i), url=f"https://public.example/{i}")
        for i in range(10)
    ]
    parsed = parse_search(response(value), HOSTS, retain_clues=True)
    assert len(parsed["blocked_sources"]) == 5 and parsed["sources"] == []
    assert len(json.dumps(parsed["blocked_sources"]).encode()) <= 4096


def test_backend_preserves_scope_and_small_diagnostics(tmp_path, monkeypatch):
    scope = dict(
        domains=["stats.gov.cn"],
        include_subdomains=True,
        denied_domains=["private.stats.gov.cn"],
        temporary_domains=[],
    )
    diagnostics = dict(failure_stage="clue_limits", dropped_count=1, dropped_bytes=3000)
    expected = SearchResult(
        (SearchHit("官方来源", URL),),
        ("需核对的线索。",),
        clue_diagnostics=diagnostics,
        blocked_hits=(SearchHit("其他来源", "https://public.example/x"),),
    )
    observed = []

    def search(query, allowed, credential, control):
        observed.append((query, allowed, credential))
        return expected

    backend = NetworkBackend(
        credential_env="KNOWTRACE_TEST_SEARCH_KEY",
        usage=tmp_path / "usage",
        snapshots=tmp_path / "snapshots",
        search_provider=SimpleNamespace(search=search),
    )
    monkeypatch.setattr(
        backend, "_credentials", SimpleNamespace(read_for_request=lambda: "synthetic-secret")
    )
    monkeypatch.setattr(backend, "_usage", SimpleNamespace(reserve=lambda: None))
    assert backend.search("公开统计", scope, NetworkControl()) == expected
    assert observed == [("公开统计", scope, "synthetic-secret")]
