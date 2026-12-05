"""Fetch a frozen market-data snapshot from BaoStock (#94): daily rows, unadjusted prices.

Runs once, by hand, in a throwaway environment with ``baostock==0.9.4`` (not a project
dependency: the engine only reads the snapshot it writes). It connects to BaoStock's own
server (public-api.baostock.com:10030, anonymous login) and sends only stock codes, dates
and field names. ``--output`` must not exist; the snapshot is written once and then read
as frozen by ``kb_agent.market`` and ``kb_agent mcp-market``.

    python scripts/fetch_market_snapshot.py --codes 600519 002594 --start 2023-01-01 \
        --end 2026-10-31 --output data/public/market/snapshot-20261102
"""

import argparse
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.market import Company, write_snapshot  # noqa: E402

SOURCE = "BaoStock（证券宝）"
# Our column -> BaoStock's field of query_history_k_data_plus.
FIELDS = {
    "date": "date",
    "code": "code",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "preclose": "preclose",
    "volume": "volume",
    "amount": "amount",
    "turn": "turn",
    "pct_chg": "pctChg",
    "pe_ttm": "peTTM",
    "pb_mrq": "pbMRQ",
    "ps_ttm": "psTTM",
    "trade_status": "tradestatus",
    "is_st": "isST",
}


def exchange(code):
    if code[0] == "6":
        return "sh"
    if code[0] in "03":
        return "sz"
    if code[0] in "48":
        return "bj"
    raise SystemExit(f"不认识的股票代码：{code}")


def rows_of(result):
    if result.error_code != "0":
        raise SystemExit(f"BaoStock 返回错误：{result.error_code} {result.error_msg}")
    while result.next():
        yield dict(zip(result.fields, result.get_row_data(), strict=True))


def main():
    import baostock as bs

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--codes", nargs="+", required=True, help="six-digit stock codes")
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
    parser.add_argument("--output", type=Path, required=True, help="new snapshot directory")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} 已存在；快照只写一次")
    login = bs.login()
    if login.error_code != "0":
        raise SystemExit(f"BaoStock 登录失败：{login.error_msg}")
    companies, rows = [], []
    try:
        for code in dict.fromkeys(args.codes):
            market = exchange(code)
            (basic,) = rows_of(bs.query_stock_basic(code=f"{market}.{code}"))
            companies.append(Company(code, market, basic["code_name"]))
            daily = bs.query_history_k_data_plus(
                f"{market}.{code}",
                ",".join(FIELDS.values()),
                start_date=args.start,
                end_date=args.end,
                frequency="d",
                adjustflag="3",  # unadjusted: prices as traded that day
            )
            count = 0
            for raw in rows_of(daily):
                row = {ours: raw[theirs] for ours, theirs in FIELDS.items()}
                row["code"] = code
                rows.append(row)
                count += 1
            print(f"{code} {count} rows")
    finally:
        bs.logout()
    manifest = write_snapshot(
        args.output,
        source=SOURCE,
        package=f"baostock {version('baostock')}",
        fetched_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        start=args.start,
        end=args.end,
        companies=companies,
        rows=rows,
    )
    print(f"{len(rows)} rows, {len(companies)} companies, daily.csv {manifest['files']}")


if __name__ == "__main__":
    main()
