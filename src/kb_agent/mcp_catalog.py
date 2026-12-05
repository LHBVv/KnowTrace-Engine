"""MCP server (K6, #41): the library's filing catalog as one read-only tool.

``list_filings`` lists the filings a library holds: company, stock code and abbreviation,
report year and type, file name and how many positions (pages, for a PDF) it has. The
values are the document metadata #36 read from each filing's own cover; nothing else is
read, no text is returned and no model is loaded. The engine's agent reaches it as an MCP
client (``agent_mcp_catalog``), and any MCP client can start it over stdio::

    python -m kb_agent mcp-catalog --data-dir <library data_dir> --public-library

Like ``kb_agent mcp``, it starts only for a library its operator declares public or
self-made: file names and companies go to whatever model the client uses.
"""

import argparse
import sys
from pathlib import Path, PurePath

from pydantic import BaseModel, Field

MAX_COMPANY = 40
MAX_LISTED = 50
# What the engine's MCP client expects of this server (agents.mcp_client.accepted).
CONTRACTS = {"list_filings": {"company": "string", "year": "integer"}}
REPORT_NAMES = {
    "annual": "年度报告",
    "half": "半年度报告",
    "q1": "第一季度报告",
    "q3": "第三季度报告",
    "market": "日行情（行情数据，非公告）",
    "announcement": "临时公告",
    "prospectus": "招股说明书",
    "ir_record": "投资者关系活动记录表",
}
# doc_event_type of a temporary announcement (#90).
EVENT_NAMES = {
    "dividend": "分红",
    "buyback": "回购",
    "restructuring": "重组与收购",
    "related_party": "关联交易",
    "shareholding": "股东增减持与权益变动",
    "earnings_preview": "业绩预告与快报",
    "inquiry": "问询函",
    "operating_data": "经营数据",
    "incentive": "股权激励与员工持股",
    "guarantee": "担保",
    "investment": "对外投资",
    "other": "其他",
}
INSTRUCTIONS = (
    "KnowTrace 资料目录：list_filings 列出资料库里已导入的公告（公司、报告年份或公告日期、类型、文件名）。"
    "只是目录，不含正文，不能当作证据；要引用原文请检索后阅读。"
)


class Filing(BaseModel):
    company: str | None = Field(description="公司全称，封面没写明时为空")
    stock_code: str | None = Field(description="股票代码")
    stock_abbr: str | None = Field(description="股票简称")
    report_year: int | None = Field(description="报告年份")
    report_type: str | None = Field(description="报告类型，如 年度报告、半年度报告、临时公告")
    file_name: str = Field(description="文件名")
    positions: int = Field(description="位置数（PDF 为页数）")
    date: str | None = Field(
        default=None, description="临时公告、招股说明书与投资者关系记录的日期（YYYY-MM-DD）"
    )
    event: str | None = Field(default=None, description="临时公告的事件类型，如 分红、回购")


class FilingList(BaseModel):
    filings: list[Filing]
    total: int = Field(description="符合条件的公告数")
    truncated: bool = Field(description="是否只列出了前 50 份")


def catalog_entries(records):
    """One entry per document of a corpus snapshot's records, in a stable order."""
    documents = {}
    for record in records:
        entry = documents.setdefault(record["doc_id"], dict(first=record, positions=0))
        if "pdf_table_id" not in record:  # Table rows repeat their page.
            entry["positions"] += 1
    filings = []
    for entry in documents.values():
        first = entry["first"]
        filings.append(
            Filing(
                company=first.get("doc_company"),
                stock_code=first.get("doc_stock_code"),
                stock_abbr=first.get("doc_stock_abbr"),
                report_year=first.get("doc_report_year"),
                report_type=REPORT_NAMES.get(first.get("doc_report_type")),
                file_name=PurePath(first["source"].replace("\\", "/")).name,
                positions=entry["positions"],
                date=first.get("doc_announce_date"),
                event=EVENT_NAMES.get(first.get("doc_event_type")),
            )
        )
    return sorted(
        filings,
        key=lambda f: (
            f.company or "",
            f.report_year or int((f.date or "0")[:4]),
            f.report_type or "",
            f.date or "",
            f.file_name,
        ),
    )


def matching(filings, company, year):
    wanted = company.strip().casefold()
    return [
        f
        for f in filings
        if (
            not wanted
            or any(wanted in (v or "").casefold() for v in (f.company, f.stock_abbr, f.stock_code))
        )
        and (not year or f.report_year == year or (f.date or "").startswith(f"{year}-"))
    ]


def library_loader(data_dir):
    """The library's current filings; reread only when its corpus changed (an import)."""
    from kb_agent.storage.catalog import Catalog
    from kb_agent.storage.corpus import read_position_metadata

    cache = {}

    def load():
        with Catalog(data_dir) as catalog:
            corpus_id = catalog.corpus_descriptor()["corpus_id"]
            if cache.get("corpus_id") != corpus_id:
                cache.update(
                    corpus_id=corpus_id,
                    filings=catalog_entries(read_position_metadata(catalog)),
                )
        return cache["filings"]

    return load


def build_server(load):
    """The MCP server over ``load()``, the current ``Filing`` entries (tested without one)."""
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("KnowTrace catalog", instructions=INSTRUCTIONS)

    @server.tool(
        annotations=ToolAnnotations(
            title="资料目录",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def list_filings(company: str = "", year: int = 0) -> FilingList:
        """列出资料库里已导入的公告：公司、股票代码与简称、报告年份与类型、文件名、位置数（PDF 为页数）；临时公告、招股说明书与投资者关系记录另有日期，临时公告另有事件类型。

        company：按公司全称、简称或股票代码筛选（包含即可），空字符串表示全部。
        year：按报告年份或日期所在年份筛选，0 表示全部。
        只是目录，不含正文，不能当作证据。
        """
        if len(company) > MAX_COMPANY:
            raise ValueError(f"company 不超过 {MAX_COMPANY} 个字符")
        if type(year) is not int or year != 0 and not 1990 <= year <= 2100:
            raise ValueError("year 为 0 或 1990 到 2100 的年份")
        found = matching(load(), company, year)
        return FilingList(
            filings=found[:MAX_LISTED], total=len(found), truncated=len(found) > MAX_LISTED
        )

    return server


def catalog_tools(settings):
    """The engine's MCP client for this server over the library of ``settings`` (#41).

    Started on first use as ``python -m kb_agent mcp-catalog`` with the SDK's default,
    reduced environment: no model key or other secret is passed to the server process.
    ``agent_mcp_catalog = "on"`` is the operator's declaration that the library is public.
    """
    from mcp import StdioServerParameters

    from kb_agent.agents.mcp_client import McpTools

    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-X",
            "utf8",
            "-m",
            "kb_agent",
            "mcp-catalog",
            "--data-dir",
            str(Path(settings.data_dir).resolve()),
            "--public-library",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    return McpTools(server, contracts=CONTRACTS)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="kb_agent mcp-catalog", description="KnowTrace MCP 服务端：只读的资料目录（stdio）"
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="资料库的 data_dir")
    parser.add_argument(
        "--public-library",
        action="store_true",
        help="确认这个库里只有公开或自编资料（文件名与公司会交给客户端的模型，可能在云端）",
    )
    args = parser.parse_args(argv)
    if not args.public_library:
        print(
            "未启动：MCP 客户端可能使用云端模型，资料目录会离开本机。"
            "确认资料库只含公开或自编资料后，加 --public-library 再启动。",
            file=sys.stderr,
        )
        return 2
    load = library_loader(args.data_dir)
    load()  # Fail at start, not at the first call, when the library cannot be read.
    build_server(load).run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
