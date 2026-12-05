"""#94: a frozen market-data snapshot answers "what was X on day D", and nothing else."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mcp import Client

from kb_agent.agents.mcp_client import accepted
from kb_agent.market import (
    BOUNDARY,
    KIND,
    Company,
    MarketError,
    Snapshot,
    day_text,
    write_documents,
    write_snapshot,
)
from kb_agent.mcp_market import CONTRACTS, build_server, main

COMPANIES = [Company("600519", "sh", "贵州茅台"), Company("002594", "sz", "比亚迪")]


def day(code, when, close, *, status="1", pe="19.156419", st="0"):
    return dict(
        code=code,
        date=when,
        open="1390.0000",
        high="1394.0000",
        low="1377.1700",
        close=close,
        preclose="1389.7200",
        volume="3476563",
        amount="4799456452.0800",
        turn="0.277600",
        pct_chg="-0.902300",
        pe_ttm=pe,
        pb_mrq="6.708685",
        ps_ttm="9.479717",
        trade_status=status,
        is_st=st,
    )


ROWS = [
    day("600519", "2025-12-30", "1389.7200"),
    day("600519", "2025-12-31", "1377.1800"),
    day("600519", "2026-01-05", "1426.0000"),
    day("002594", "2025-12-31", "97.7200", pe=""),
    day("002594", "2026-01-05", "97.7200", status="0", st="1"),  # suspended
]


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "snapshot-test"
    write_snapshot(
        path,
        source="自编行情",
        package="test 1.0",
        fetched_at="2026-11-02T16:00:00+08:00",
        start="2025-12-01",
        end="2026-01-31",
        companies=COMPANIES,
        rows=list(reversed(ROWS)),
    )
    return path


def test_a_trading_day_gives_its_values_with_source_and_boundary(folder):
    quote = Snapshot(folder).quote("贵州茅台酒股份有限公司", "2025-12-31")
    assert quote["kind"] == KIND and quote["boundary"] == BOUNDARY
    assert quote["trading_date"] == quote["requested_date"] == "2025-12-31"
    assert quote["values"]["收盘价（元）"] == "1,377.18"
    assert quote["values"]["成交量（股）"] == "3,476,563"
    assert quote["values"]["成交额（元）"] == "4,799,456,452.08"
    assert quote["values"]["换手率（%）"] == "0.28"
    assert quote["values"]["市盈率TTM（倍）"] == "19.16"
    assert quote["source"] == "自编行情日线（不复权）"
    assert quote["snapshot"] == "snapshot-test（2026-11-02 取数）"
    assert "note" not in quote and "st" not in quote


def test_a_closed_day_gives_the_last_trading_day_before_it_and_says_so(folder):
    quote = Snapshot(folder).quote("600519", "2026-01-01")
    assert quote["trading_date"] == "2025-12-31" and "不是" in quote["note"]


def test_a_suspended_day_is_not_a_trading_day(folder):
    quote = Snapshot(folder).quote("比亚迪", "2026-01-05")
    assert quote["trading_date"] == "2025-12-31" and "停牌" in quote["note"]


def test_an_empty_source_value_is_left_out(folder):
    assert "市盈率TTM（倍）" not in Snapshot(folder).quote("002594", "2025-12-31")["values"]


@pytest.mark.parametrize(
    "company,when,code",
    [
        ("贵州茅台", "2025-11-30", "MARKET_DATE_OUT_OF_RANGE"),  # before the snapshot
        ("贵州茅台", "2026-02-01", "MARKET_DATE_OUT_OF_RANGE"),  # after it: no live data
        ("贵州茅台", "2025-12-01", "MARKET_DATE_OUT_OF_RANGE"),  # in range, no row before
        ("贵州茅台", "2025/12/31", "MARKET_QUERY_INVALID"),
        ("贵州茅台", "2025-02-30", "MARKET_QUERY_INVALID"),
        ("", "2025-12-31", "MARKET_QUERY_INVALID"),
        ("宁德时代", "2025-12-31", "MARKET_COMPANY_UNKNOWN"),
        ("300750", "2025-12-31", "MARKET_COMPANY_UNKNOWN"),
    ],
)
def test_refusals_are_fixed_codes(folder, company, when, code):
    with pytest.raises(MarketError) as caught:
        Snapshot(folder).quote(company, when)
    assert caught.value.code == code


def test_codes_with_exchange_marks_name_the_company(folder):
    snapshot = Snapshot(folder)
    for spelling in ("sh.600519", "600519.SH", "SH600519", "茅台"):
        assert snapshot.company(spelling).code == "600519"


def test_a_name_inside_two_companies_is_ambiguous(tmp_path):
    path = tmp_path / "two"
    write_snapshot(
        path,
        source="自编行情",
        package="test 1.0",
        fetched_at="2026-11-02T16:00:00+08:00",
        start="2025-12-01",
        end="2026-01-31",
        companies=[Company("600001", "sh", "自编银行"), Company("600002", "sh", "自编银行乙")],
        rows=[],
    )
    with pytest.raises(MarketError) as caught:
        Snapshot(path).company("银行")
    assert caught.value.code == "MARKET_COMPANY_AMBIGUOUS"
    assert Snapshot(path).company("自编银行乙").code == "600002"


def test_a_changed_or_incomplete_snapshot_does_not_open(folder):
    daily = folder / "daily.csv"
    daily.write_text(daily.read_text(encoding="utf-8").replace("1377.18", "1477.18"), "utf-8")
    with pytest.raises(MarketError) as caught:
        Snapshot(folder)
    assert caught.value.code == "MARKET_SNAPSHOT_INVALID"
    (folder / "manifest.json").unlink()
    with pytest.raises(MarketError):
        Snapshot(folder)


def test_a_snapshot_is_written_once(folder):
    with pytest.raises(FileExistsError):
        write_snapshot(
            folder,
            source="x",
            package="x",
            fetched_at="2026-11-02T16:00:00+08:00",
            start="2025-12-01",
            end="2026-01-31",
            companies=COMPANIES,
            rows=[],
        )


def test_the_manifest_counts_rows_and_hashes_the_daily_file(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert [c["rows"] for c in manifest["companies"]] == [2, 3]  # sorted by code
    assert manifest["adjust"] == "不复权" and len(manifest["files"]["daily.csv"]) == 64


def call(server, **arguments):
    async def run():
        async with Client(server) as client:
            return await client.list_tools(), await client.call_tool("market_quote", arguments)

    return asyncio.run(run())


def test_the_mcp_tool_is_read_only_closed_world_and_matches_its_contract(folder):
    listed, reply = call(build_server(Snapshot(folder)), company="茅台", date="2026-01-03")
    (tool,) = listed.tools
    assert tool.annotations.read_only_hint is True and tool.annotations.open_world_hint is False
    assert accepted(tool, CONTRACTS)
    assert reply.structured_content["trading_date"] == "2025-12-31"
    assert reply.structured_content["kind"] == KIND


def test_an_mcp_refusal_is_a_tool_error_with_its_code(folder):
    _, reply = call(build_server(Snapshot(folder)), company="宁德时代", date="2025-12-31")
    assert reply.is_error and "MARKET_COMPANY_UNKNOWN" in reply.content[0].text


def test_the_server_does_not_start_on_a_broken_snapshot(tmp_path, capsys):
    assert main(["--snapshot", str(tmp_path / "missing")]) == 2
    assert "MARKET_SNAPSHOT_INVALID" in capsys.readouterr().err


def test_a_trading_day_paragraph_states_the_day_values_and_kind(folder):
    snapshot = Snapshot(folder)
    (day_, row), *_ = [d for d in snapshot.trading_days("600519", 2025) if d[0].day == 31]
    text = day_text(snapshot.companies["600519"], day_, row, snapshot.provenance())
    assert text.startswith("2025年12月31日（2025-12-31）贵州茅台（600519）日行情：收盘价1,377.18元")
    assert "成交额4,799,456,452.08元（约47.99亿元）" in text
    assert "市盈率TTM 19.16倍" in text
    assert text.endswith(f"{KIND}（自编行情日线（不复权）；快照 snapshot-test，2026-11-02 取数）。")


def test_documents_import_as_one_record_per_trading_day_with_market_metadata(folder, tmp_path):
    from kb_agent.config import LocalSettings
    from kb_agent.ingestion import document_metadata
    from kb_agent.ingestion.load_documents import load_file

    written = write_documents(Snapshot(folder), tmp_path / "docs")
    assert [p.name for p in written] == [
        "002594_2025_market.docx",  # 2026-01-05 was suspended: no 2026 document
        "600519_2025_market.docx",
        "600519_2026_market.docx",
    ]
    result = load_file(written[1], settings=LocalSettings(data_dir=tmp_path / "data"))
    records = document_metadata.annotate(result.records)
    assert [r["location"] for r in records] == [
        "正文段落 1",
        "正文段落 2",
        "正文段落 3",
        "正文段落 4",
    ]
    assert records[2]["text"].startswith("2025年12月30日")
    assert all(KIND in r["text"] for r in records[1:])
    meta = {k: records[0][k] for k in records[0] if k.startswith("doc_")}
    assert meta == dict(
        doc_meta_version="doc-meta-v4",
        doc_stock_code="600519",
        doc_stock_abbr="贵州茅台",
        doc_report_year=2025,
        doc_report_type="market",
        doc_file_type="docx",
    )


def test_regenerated_documents_are_byte_identical(folder, tmp_path):
    first = write_documents(Snapshot(folder), tmp_path / "a")
    second = write_documents(Snapshot(folder), tmp_path / "b")
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]
    with pytest.raises(FileExistsError):
        write_documents(Snapshot(folder), tmp_path / "a")
