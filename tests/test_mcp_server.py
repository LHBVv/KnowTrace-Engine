"""K6: the MCP server publishes the library's search, read-only and with sources."""

import asyncio
import contextlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("mcp")
from mcp import Client  # noqa: E402

from kb_agent import mcp_server  # noqa: E402


def result(*items):
    return SimpleNamespace(
        evidence=[
            SimpleNamespace(
                evidence_id=f"E{n}.S1",
                parent_evidence_id=f"E{n}",
                text=text,
                source=SimpleNamespace(source=source, location=location, page=page),
            )
            for n, (text, source, location, page) in enumerate(items, 1)
        ]
    )


def server(calls):
    def search(question, top_k):
        calls.append((question, top_k))
        return result(
            ("自编公司 2025 年营业收入 12.3 亿元。", "900001_2025_annual.pdf", "第 7 页", 7),
            ("自编公司 2024 年营业收入 10.1 亿元。", "900001_2024_annual.pdf", "第 7 页", None),
        )

    return mcp_server.build_server(search)


def run(coroutine):
    return asyncio.run(coroutine)


def test_one_read_only_tool_is_listed():
    async def go():
        async with Client(server([])) as client:
            return (await client.list_tools()).tools

    [tool] = run(go())
    assert tool.name == "search_filings"
    assert tool.annotations.read_only_hint is True and tool.annotations.destructive_hint is False
    assert set(tool.input_schema["properties"]) == {"question", "top_k"}


def test_the_tool_returns_each_evidence_item_with_its_source():
    calls = []

    async def go():
        async with Client(server(calls)) as client:
            return await client.call_tool(
                "search_filings", {"question": " 自编公司营业收入 ", "top_k": 2}
            )

    reply = run(go())
    assert not reply.is_error and calls == [("自编公司营业收入", 2)]
    evidence = reply.structured_content["evidence"]
    assert reply.structured_content["question"] == "自编公司营业收入"
    assert [e["source"] for e in evidence] == ["900001_2025_annual.pdf", "900001_2024_annual.pdf"]
    assert evidence[0] == dict(
        evidence_id="E1",
        text="自编公司 2025 年营业收入 12.3 亿元。",
        source="900001_2025_annual.pdf",
        location="第 7 页",
        page=7,
    )
    assert evidence[1]["page"] is None


@pytest.mark.parametrize("arguments", [{"question": "   "}, {"question": "问题", "top_k": 11}])
def test_invalid_arguments_are_errors_and_never_search(arguments):
    calls = []

    async def go():
        async with Client(server(calls)) as client:
            return await client.call_tool("search_filings", arguments)

    assert run(go()).is_error and calls == []


def test_it_does_not_start_without_the_public_library_declaration(tmp_path, capsys):
    # Nothing is loaded: the refusal comes before the configuration is read.
    assert mcp_server.main(["--config", str(tmp_path / "missing.toml")]) == 2
    assert "--public-library" in capsys.readouterr().err


def test_the_segments_of_one_evidence_item_are_joined_back():
    segments = result(("第一段，", "a.pdf", "第 1 页", 1), ("第二段。", "a.pdf", "第 1 页", 1))
    for segment, number in zip(segments.evidence, (1, 2), strict=True):
        segment.evidence_id, segment.parent_evidence_id = f"E1.S{number}", "E1"
    [item] = mcp_server.search_result("问题", segments).evidence
    assert item.evidence_id == "E1" and item.text == "第一段，第二段。"


# --- #93: streamable HTTP --------------------------------------------------------------


@contextlib.contextmanager
def http_server(app):
    import socket
    import threading

    import uvicorn

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    served = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=served.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not served.started:
            assert thread.is_alive() and time.monotonic() < deadline, "server did not start"
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        served.should_exit = True
        thread.join(timeout=20)


def test_over_http_the_same_read_only_tool_answers_with_its_sources():
    calls = []

    async def go(url):
        async with Client(f"{url}/mcp") as client:
            tools = (await client.list_tools()).tools
            reply = await client.call_tool("search_filings", {"question": "营业收入", "top_k": 2})
            return tools, reply

    with http_server(mcp_server.http_app(server(calls))) as url:
        [tool], reply = run(go(url))
    assert tool.name == "search_filings" and tool.annotations.read_only_hint is True
    assert not reply.is_error and calls == [("营业收入", 2)]
    assert reply.structured_content["evidence"][0]["source"] == "900001_2025_annual.pdf"


def test_over_http_a_foreign_host_name_is_refused():
    import httpx

    calls = []
    request = dict(jsonrpc="2.0", id=1, method="tools/list", params={})
    headers = {"accept": "application/json, text/event-stream"}
    with http_server(mcp_server.http_app(server(calls))) as url:
        foreign = httpx.post(
            f"{url}/mcp", json=request, headers={**headers, "host": "evil.example"}
        )
    with http_server(
        mcp_server.http_app(server(calls), host="0.0.0.0", allowed_hosts=["engine:8001"])
    ) as url:
        named = httpx.post(f"{url}/mcp", json=request, headers={**headers, "host": "engine:8001"})
        loopback = httpx.post(f"{url}/mcp", json=request, headers=headers)
    assert foreign.status_code >= 400 and loopback.status_code >= 400
    assert named.status_code < 400 and calls == []


def test_it_will_not_listen_beyond_loopback_without_allowed_host_names(tmp_path, capsys):
    argv = ["--config", str(tmp_path / "missing.toml"), "--public-library", "--transport", "http"]
    assert mcp_server.main([*argv, "--host", "0.0.0.0"]) == 2
    assert "--allowed-host" in capsys.readouterr().err
