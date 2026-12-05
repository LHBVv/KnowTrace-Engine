"""#41: the catalog MCP server and the engine's MCP client, without a library or a process."""

import asyncio
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_plain import PLAIN_AGENT
from mcp import Client

from kb_agent.agents.mcp_client import McpError, McpTools, accepted
from kb_agent.mcp_catalog import CONTRACTS, Filing, build_server, catalog_entries, main, matching
from kb_agent.retrieval.checkpoints import checkpoints


def record(doc_id, source, **meta):
    return dict(doc_id=doc_id, source=source, **meta)


def filings():
    rows = [
        record(
            "b",
            "自编/B公司_2025_annual.pdf",
            doc_company="自编乙股份有限公司",
            doc_stock_code="000002",
            doc_stock_abbr="自编乙",
            doc_report_year=2025,
            doc_report_type="annual",
        ),
        record("b", "自编/B公司_2025_annual.pdf", pdf_table_id="t1"),
        record("b", "自编/B公司_2025_annual.pdf"),
        record(
            "a",
            "自编\\A公司_2026_half.pdf",
            doc_company="自编甲股份有限公司",
            doc_stock_code="000001",
            doc_report_year=2026,
            doc_report_type="half",
        ),
        record("a", "自编\\A公司_2026_half.pdf"),
        record("c", "自编/无封面.docx"),
    ]
    return catalog_entries(rows)


def test_entries_come_from_document_metadata_in_a_stable_order():
    entries = filings()
    assert [
        (f.company, f.report_year, f.report_type, f.file_name, f.positions) for f in entries
    ] == [
        (None, None, None, "无封面.docx", 1),
        (
            "自编乙股份有限公司",
            2025,
            "年度报告",
            "B公司_2025_annual.pdf",
            2,
        ),  # Table row not counted.
        ("自编甲股份有限公司", 2026, "半年度报告", "A公司_2026_half.pdf", 2),
    ]


def call(server, **arguments):
    async def run():
        async with Client(server) as client:
            return await client.list_tools(), await client.call_tool("list_filings", arguments)

    return asyncio.run(run())


def test_the_tool_is_read_only_closed_world_and_matches_the_pinned_contract():
    listed, reply = call(build_server(filings))
    (tool,) = listed.tools
    assert tool.annotations.read_only_hint is True and tool.annotations.open_world_hint is False
    assert accepted(tool, CONTRACTS)
    assert reply.structured_content["total"] == 3 and not reply.structured_content["truncated"]


@pytest.mark.parametrize(
    "arguments,expected",
    [
        (dict(company="自编乙"), ["B公司_2025_annual.pdf"]),
        (dict(company="000001"), ["A公司_2026_half.pdf"]),
        (dict(company="甲股份"), ["A公司_2026_half.pdf"]),
        (dict(year=2025), ["B公司_2025_annual.pdf"]),
        (dict(company="自编", year=2026), ["A公司_2026_half.pdf"]),
        (dict(company="不存在"), []),
    ],
)
def test_filters_by_company_code_abbreviation_and_year(arguments, expected):
    _, reply = call(build_server(filings), **arguments)
    assert [f["file_name"] for f in reply.structured_content["filings"]] == expected


@pytest.mark.parametrize("arguments", [dict(company="x" * 41), dict(year=1800)])
def test_invalid_arguments_are_tool_errors(arguments):
    # Types are the client's to check before sending: the SDK coerces "2025" to 2025.
    _, reply = call(build_server(filings), **arguments)
    assert reply.is_error


def test_a_long_catalog_is_truncated_at_fifty():
    many = [
        Filing(
            company="自编",
            stock_code=None,
            stock_abbr=None,
            report_year=2025,
            report_type="年度报告",
            file_name=f"{i}.pdf",
            positions=1,
        )
        for i in range(60)
    ]
    _, reply = call(build_server(lambda: many))
    assert len(reply.structured_content["filings"]) == 50
    assert reply.structured_content["total"] == 60 and reply.structured_content["truncated"]


def test_the_server_needs_the_public_library_declaration(tmp_path, capsys):
    assert main(["--data-dir", str(tmp_path)]) == 2
    assert "--public-library" in capsys.readouterr().err


def tools_over(server, **kwargs):
    return McpTools(None, contracts=CONTRACTS, connect=lambda: Client(server), **kwargs)


def test_the_client_offers_calls_checks_and_closes():
    tools = tools_over(build_server(filings))
    try:
        assert tools.offered() == {"list_filings"}
        found = tools.call("list_filings", dict(company="自编乙", year=0))
        assert found["total"] == 1 and found["filings"][0]["report_type"] == "年度报告"
        for bad in (dict(company=5, year=0), dict(company="", year=0, extra=1)):
            with pytest.raises(McpError, match="MCP_TOOL_ERROR"):
                tools.call("list_filings", bad)
        with pytest.raises(McpError, match="MCP_UNAVAILABLE"):
            tools.call("delete_filings", {})
    finally:
        tools.close()
    with pytest.raises(McpError, match="MCP_UNAVAILABLE"):
        tools.call("list_filings", dict(company="", year=0))


def other_server(*, read_only=True, open_world=False, schema="pinned", fail=False, slow=0):
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("synthetic")
    notes = ToolAnnotations(read_only_hint=read_only, open_world_hint=open_world)
    if schema == "pinned":

        @server.tool(annotations=notes)
        def list_filings(company: str = "", year: int = 0) -> dict:
            """Self-written."""
            if fail:
                raise ValueError("synthetic failure")
            time.sleep(slow)
            return dict(filings=[], total=0, truncated=False)

    else:

        @server.tool(annotations=notes)
        def list_filings(company: str = "") -> dict:  # noqa: F811 - the other shape
            """Self-written."""
            return dict(filings=[], total=0, truncated=False)

    return server


@pytest.mark.parametrize(
    "changes",
    [dict(read_only=False), dict(open_world=True), dict(open_world=None), dict(schema="other")],
)
def test_a_tool_outside_the_contract_is_never_offered(changes):
    tools = tools_over(other_server(**changes))
    try:
        assert tools.offered() == set()
        with pytest.raises(McpError, match="MCP_UNAVAILABLE"):
            tools.call("list_filings", dict(company="", year=0))
    finally:
        tools.close()


def test_server_failures_are_fixed_codes():
    failing = tools_over(other_server(fail=True))
    slow = tools_over(other_server(slow=2))
    broken = McpTools(None, contracts=CONTRACTS, connect=lambda: (_ for _ in ()).throw(OSError()))
    try:
        with pytest.raises(McpError, match="MCP_TOOL_ERROR"):
            failing.call("list_filings", dict(company="", year=0))
        with pytest.raises(McpError, match="MCP_TIMEOUT"):
            slow.call("list_filings", dict(company="", year=0), seconds=0.5)
        assert broken.offered() == set()
        with pytest.raises(McpError, match="MCP_UNAVAILABLE"):
            broken.call("list_filings", dict(company="", year=0))
    finally:
        for tools in (failing, slow, broken):
            tools.close()


def test_the_request_s_own_stop_wins_while_a_call_waits():
    tools = tools_over(other_server(slow=2))
    stopped = threading.Event()

    def check():
        if stopped.is_set():
            raise RuntimeError("synthetic cancellation")

    try:
        tools.offered()
        threading.Timer(0.3, stopped.set).start()
        with checkpoints(check), pytest.raises(RuntimeError, match="synthetic cancellation"):
            tools.call("list_filings", dict(company="", year=0))
    finally:
        tools.close()


# The agent side: the tool session, planner and loop over a catalog client double.
from test_agent_loop import FinishingPlanner, action  # noqa: E402
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot  # noqa: E402

from kb_agent.agents.loop import PlannerLoop  # noqa: E402
from kb_agent.agents.planner import CATALOG_PROMPT, PLANNER_PROMPT, LocalPlanner  # noqa: E402
from kb_agent.agents.tools import ACTION, LOCAL_ACTIONS, action_adapter  # noqa: E402
from kb_agent.config import LocalSettings  # noqa: E402
from kb_agent.qa.process import tool_step  # noqa: E402
from kb_agent.retrieval.library import LibraryRetriever  # noqa: E402
from kb_agent.retrieval.persistent import IndexStore  # noqa: E402


class CatalogDouble:
    def __init__(self, error=None):
        self.error, self.calls, self.closed = error, [], False

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if self.error is not None:
            raise McpError(self.error)
        found = [f.model_dump() for f in filings() if f.report_year == arguments["year"]]
        return dict(filings=found, total=len(found), truncated=False)

    def close(self):
        self.closed = True


@pytest.fixture
def engine(tmp_path, monkeypatch):
    double = {}

    def open_with(error=None):
        double["catalog"] = CatalogDouble(error)
        monkeypatch.setattr("kb_agent.mcp_catalog.catalog_tools", lambda s: double["catalog"])
        settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False, agent_mcp_catalog="on")
        return LibraryRetriever(settings, embedder=embedding, indexes=indexes), double

    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    texts = ("自编公司营业收入 55 亿元，上年营业收入 44 亿元。",)
    with indexes.build(make_snapshot(tmp_path, embedding, texts=texts), embedding):
        pass
    return open_with


def test_the_agent_lists_filings_then_reads_and_the_catalog_is_never_evidence(engine):
    def read(observations):
        hit = observations[-1]["result"]["data"]["hits"][0]
        return action("read_context", ref_id=hit["ref_id"])

    def finish(observations):
        context = observations[-1]["result"]["data"]["context"]["context_id"]
        return action("finish", status="sufficient", context_ids=[context])

    retriever, double = engine()
    with retriever:
        script = [
            action("list_filings", company="", year=2025),
            action("keyword_search", query="营业收入"),
            read,
            finish,
        ]
        result = PlannerLoop(FinishingPlanner(script)).run("自编营业收入", retriever.tool_session())
        assert result.mode == "agent"
        listed = result.process()[0]
        assert listed["result"]["data"]["available"] is True
        assert [f["file_name"] for f in listed["result"]["data"]["filings"]] == [
            "B公司_2025_annual.pdf"
        ]
        assert double["catalog"].calls == [("list_filings", dict(company="", year=2025))]
        assert tool_step(listed)["result"]["total"] == 1
    assert double["catalog"].closed  # The retriever stops its catalog client on close.


def test_a_catalog_failure_is_an_observation_and_the_agent_goes_on(engine):
    retriever, _ = engine(error="MCP_UNAVAILABLE")
    with retriever:
        session = retriever.tool_session()
        data = session.execute(action("list_filings", company="", year=0))["data"]
        assert data == dict(available=False, error_code="MCP_UNAVAILABLE")
        assert session.execute(action("keyword_search", query="营业收入"))["data"]["hits"]


def test_off_by_default_and_on_the_planner_offers_the_catalog(monkeypatch):
    assert action_adapter() is ACTION and "list_filings" in str(LOCAL_ACTIONS.json_schema())
    seen = []
    off = LocalPlanner(LocalSettings(data_dir=Path("."), **PLAIN_AGENT), gateway=object())
    on = LocalPlanner(
        LocalSettings(data_dir=Path("."), agent_mcp_catalog="on", **PLAIN_AGENT), gateway=object()
    )
    assert off.catalog is False and off.action_adapter is ACTION
    for planner in (off, on):
        monkeypatch.setattr(planner, "_complete", lambda question, data, **kw: seen.append(kw))
        planner.plan("问题", [], output_tokens=8, token_limit=100, deadline=None, cancelled=None)
    assert seen[0]["prompt"] == PLANNER_PROMPT and "list_filings" not in str(seen[0]["schema"])
    assert seen[1]["prompt"] == PLANNER_PROMPT + CATALOG_PROMPT
    assert "list_filings" in str(seen[1]["schema"])


def test_position_metadata_reads_no_text_and_follows_the_current_corpus(tmp_path):
    from test_library_qa import publish_next

    from kb_agent.mcp_catalog import library_loader
    from kb_agent.storage.catalog import Catalog
    from kb_agent.storage.corpus import read_position_metadata

    embedding = SyntheticEmbedding()
    make_snapshot(tmp_path, embedding)
    with Catalog(tmp_path) as catalog:
        rows = read_position_metadata(catalog)
        snapshot = catalog.snapshot().records()
    assert len(rows) == len(snapshot) and all("text" not in row for row in rows)
    assert {row["doc_id"] for row in rows} == {row["doc_id"] for row in snapshot}
    load = library_loader(tmp_path)
    first = load()
    assert len(first) == len({row["doc_id"] for row in snapshot})
    assert load() is first  # Same corpus: the cached list.
    publish_next(LocalSettings(data_dir=tmp_path), embedding)
    assert load() is not first  # A new version: reread.


def test_the_request_s_own_stop_inside_a_catalog_call_is_not_an_observation(engine):
    from kb_agent.agents.tools import ToolError

    retriever, double = engine()

    def stopped(name, arguments):
        raise ToolError("TOOL_SESSION_CLOSED")  # What a checkpoint raises on a stop.

    with retriever:
        session = retriever.tool_session()
        double["catalog"].call = stopped
        with pytest.raises(ToolError, match="TOOL_SESSION_CLOSED"):
            session.execute(action("list_filings", company="", year=0))


def test_dated_documents_list_their_date_and_event_and_match_the_year_of_the_date():
    # #90: a 2025 dividend announced in 2026 lists under 2026, after that year's report.
    entries = catalog_entries(
        [
            record(
                "n",
                "自编/分红.pdf",
                doc_company="自编甲股份有限公司",
                doc_report_type="announcement",
                doc_announce_date="2026-06-22",
                doc_event_type="dividend",
            ),
            record(
                "r",
                "自编/报告.pdf",
                doc_company="自编甲股份有限公司",
                doc_report_year=2026,
                doc_report_type="half",
            ),
        ]
    )
    assert [(f.file_name, f.report_type, f.date, f.event) for f in entries] == [
        ("分红.pdf", "临时公告", "2026-06-22", "分红"),
        ("报告.pdf", "半年度报告", None, None),
    ]
    assert [f.file_name for f in matching(entries, "", 2026)] == ["分红.pdf", "报告.pdf"]
    assert matching(entries, "", 2025) == []
