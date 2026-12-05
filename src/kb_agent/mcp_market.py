"""MCP server (K6, #94): one read-only tool over a frozen market-data snapshot.

``market_quote`` gives a company's values on one day (close, turnover, valuation ratios)
from the snapshot ``kb_agent.market`` reads: the trading day itself, or the last trading
day before it when the market was closed. Every answer names its source and snapshot and
says it is market data, not a filing's text; there is no range, trend, forecast or
advice. Nothing is fetched while it runs. Any MCP client can start it over stdio::

    python -m kb_agent mcp-market --snapshot data/public/market/<snapshot>

A snapshot holds only public market data, so it needs no public-library declaration.
"""

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from kb_agent.market import BOUNDARY, KIND, MarketError, Snapshot

# What an MCP client of the engine expects of this server (agents.mcp_client.accepted).
CONTRACTS = {"market_quote": {"company": "string", "date": "string"}}
INSTRUCTIONS = (
    "KnowTrace 行情快照：market_quote 查一家公司某个交易日的收盘价、成交额、换手率与市盈率等历史数值。"
    f"{KIND}；{BOUNDARY}"
)


class MarketQuote(BaseModel):
    kind: str = Field(description="固定为“行情数据，非公告原文”")
    company: str = Field(description="公司简称")
    code: str = Field(description="六位股票代码")
    requested_date: str = Field(description="问的日期")
    trading_date: str = Field(description="数值所属的交易日")
    values: dict[str, str] = Field(description="指标（单位）到数值，按数据源原值四舍五入")
    source: str = Field(description="数据来源与复权方式")
    snapshot: str = Field(description="快照名与取数日期")
    boundary: str = Field(description="使用边界")
    note: str | None = Field(default=None, description="问的日期不是交易日时的说明")
    st: bool | None = Field(default=None, description="当日为 ST 股票时为 true")


def build_server(snapshot):
    """The MCP server over an opened ``Snapshot`` (tested without a process)."""
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    server = MCPServer("KnowTrace market", instructions=INSTRUCTIONS)

    @server.tool(
        annotations=ToolAnnotations(
            title="行情快照",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def market_quote(company: str, date: str) -> MarketQuote:
        """查一家公司某天的行情：收盘价、开盘价、最高最低价、涨跌幅、成交量、成交额、换手率、市盈率（TTM）、市净率（MRQ）、市销率（TTM）。

        company：公司简称、全称或六位股票代码。
        date：YYYY-MM-DD；不是交易日时给出此前最近一个交易日的数值并说明。
        数值来自冻结的行情快照，是行情数据、不是公告原文；只给历史数值，不做走势判断、预测或投资建议。
        """
        try:
            return MarketQuote(**snapshot.quote(company, date))
        except MarketError as exc:
            # A deliberate ToolError keeps its text, so the client sees the code; any
            # other exception reaches it only as the SDK's generic message.
            raise ToolError(exc.code) from None

    return server


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="kb_agent mcp-market", description="KnowTrace MCP 服务端：只读的行情快照（stdio）"
    )
    parser.add_argument("--snapshot", type=Path, required=True, help="行情快照目录")
    args = parser.parse_args(argv)
    try:
        snapshot = Snapshot(args.snapshot)  # Fail at start when the snapshot is not intact.
    except MarketError as exc:
        print(f"未启动：{exc.code}（快照缺文件、被改动或格式不对）", file=sys.stderr)
        return 2
    build_server(snapshot).run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
