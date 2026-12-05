"""Numeric usage receipts never become evidence or account-wide billing."""

import threading
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_network_backend import make_session

from kb_agent.network.control import WebError
from kb_agent.network.deepseek import SearchResponseError, validate_usage
from kb_agent.network.provider import SearchHit, SearchResult
from kb_agent.network.usage import RECEIPT_VERSION, usage_receipt

URL = "https://www.sse.com.cn/public"


@pytest.mark.parametrize(
    "usage",
    [
        True,
        {},
        {"input_tokens": True},
        {"input_tokens": -1},
        {"input_tokens": 10**9 + 1},
        {"secret": "private"},
        {"input_tokens": 1, "extra": "private"},
        {"server_tool_use": {}},
        {"server_tool_use": {"web_search_requests": 2, "secret": "private"}},
    ],
)
def test_usage_internal_boundary_rejects_noncanonical_counters(usage):
    with pytest.raises(ValueError):
        validate_usage(usage)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"input_tokens": 0},
        {"output_tokens": 3, "server_tool_use": {"web_search_requests": 2}},
    ],
)
def test_session_copies_partial_counters_and_does_not_repeat_handles(tmp_path, usage):
    result = SearchResult((SearchHit("Synthetic", URL),), (), usage)
    provider = SimpleNamespace(search=lambda *a: result)
    session, _, _ = make_session(tmp_path, provider=provider)
    assert session.usage_receipt()["queries"] == []
    session.search("Q1")
    expected = session.usage_receipt()
    assert expected["queries"] == [
        dict(query_id="Q1", usage_state="unknown" if usage is None else "reported", usage=usage)
    ]
    if result.usage is not None:
        result.usage["input_tokens"] = 999
    returned = session.usage_receipt()
    returned["queries"].clear()
    assert session.usage_receipt() == expected
    with pytest.raises(WebError, match="WEB_SEARCH_LIMIT"):
        session.search("Q1")
    with pytest.raises(WebError, match="WEB_QUERY_HANDLE_INVALID"):
        session.search("Q2")
    assert session.usage_receipt() == expected
    session.cancel()
    assert session.usage_receipt() == expected


@pytest.mark.parametrize(
    "state,usage",
    [
        ("reported", {"server_tool_use": {"web_search_requests": 6}}),
        ("invalid", None),
        ("unknown", None),
    ],
)
def test_no_sources_or_failed_response_preserves_numeric_diagnostics(tmp_path, state, usage):
    def fail(*args):
        raise SearchResponseError(
            "WEB_SEARCH_NO_SOURCES",
            dict(
                http_status=200,
                response_bytes=50,
                failure_stage="no_sources",
                tool_error_code=None,
                usage_state=state,
                usage=usage,
            ),
        )

    session, _, _ = make_session(tmp_path, provider=SimpleNamespace(search=fail))
    with pytest.raises(WebError, match="WEB_SEARCH_NO_SOURCES"):
        session.search("Q1")
    assert session.usage_receipt()["queries"][0] == dict(
        query_id="Q1", usage_state=state, usage=usage
    )


def test_receipt_read_does_not_block_on_search_and_cancel_retains_accepted_counts(tmp_path):
    entered, release = threading.Event(), threading.Event()
    errors = []

    def search(*args):
        entered.set()
        assert release.wait(3)
        return SearchResult((), (), {"input_tokens": 4})

    session, _, _ = make_session(tmp_path, provider=SimpleNamespace(search=search))

    def run():
        try:
            session.search("Q1")
        except WebError as e:
            errors.append(e.code)

    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(3)
    try:
        assert session.usage_receipt()["queries"][0]["usage_state"] == "unknown"
        session.cancel()
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive() and errors == ["WEB_CANCELLED"]
    assert session.usage_receipt()["queries"][0]["usage"] == {"input_tokens": 4}


@pytest.mark.parametrize(
    "change",
    ["extra", "duplicate", "invalid_state", "reported_null", "unknown_counts", "third_handle"],
)
def test_persisted_receipt_rejects_inconsistent_or_content_bearing_data(change):
    receipt = dict(
        version=RECEIPT_VERSION, queries=[dict(query_id="Q1", usage_state="unknown", usage=None)]
    )
    if change == "extra":
        receipt["question"] = "private"
    elif change == "duplicate":
        receipt["queries"] *= 2
    elif change == "invalid_state":
        receipt["queries"][0]["usage_state"] = "private"
    elif change == "reported_null":
        receipt["queries"][0]["usage_state"] = "reported"
    elif change == "unknown_counts":
        receipt["queries"][0]["usage"] = {"input_tokens": 1}
    else:
        receipt["queries"][0]["query_id"] = "Q3"
    with pytest.raises(ValueError):
        usage_receipt(deepcopy(receipt))
