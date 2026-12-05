"""Frozen market-data snapshots and the one question they answer: a value on a day (#94).

A snapshot is a directory written once by ``scripts/fetch_market_snapshot.py``: the daily
rows of some A-share companies as the data source gave them (``daily.csv``, unadjusted
prices) and ``manifest.json`` with the source, when it was fetched, the companies and the
file's SHA-256. Evaluations and demonstrations read a frozen snapshot, so an answer can be
reproduced; the engine never fetches market data at question time.

``quote`` answers "what was X on day D": the row of that day, or, when the market was
closed or the company suspended, the last trading day before it, said as such. Every
answer names the source and the snapshot and says it is market data, not a filing's text.
There is no range, trend, forecast or advice: the snapshot only states past values.

``write_documents`` turns a snapshot into importable documents (one DOCX per company and
year, one paragraph per trading day, each paragraph labelled as market data). Imported like
any filing, a day is cited, checked and number-checked the way filing text is (#94 step 2).
Standard library only, so the fetch script can import it from a throwaway environment.
"""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

FORMAT = "knowtrace-market-v1"
DAILY = "daily.csv"
MANIFEST = "manifest.json"
COLUMNS = (
    "code",
    "date",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "turn",
    "pct_chg",
    "pe_ttm",
    "pb_mrq",
    "ps_ttm",
    "trade_status",
    "is_st",
)
KIND = "行情数据，非公告原文"
BOUNDARY = "只是该交易日的历史数值，不构成投资建议，不做走势判断或预测。"
MAX_COMPANY = 40
CODE = re.compile(r"(?:(?:sh|sz|bj)\.?)?(\d{6})(?:\.(?:SH|SZ|BJ))?", re.I)
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
# Value columns in the order an answer lists them: (column, label, unit, decimals).
VALUES = (
    ("close", "收盘价", "元", 2),
    ("open", "开盘价", "元", 2),
    ("high", "最高价", "元", 2),
    ("low", "最低价", "元", 2),
    ("preclose", "前收盘价", "元", 2),
    ("pct_chg", "涨跌幅", "%", 2),
    ("volume", "成交量", "股", 0),
    ("amount", "成交额", "元", 2),
    ("turn", "换手率", "%", 2),
    ("pe_ttm", "市盈率TTM", "倍", 2),
    ("pb_mrq", "市净率MRQ", "倍", 2),
    ("ps_ttm", "市销率TTM", "倍", 2),
)


class MarketError(ValueError):
    CODES = {
        "MARKET_SNAPSHOT_INVALID",
        "MARKET_QUERY_INVALID",
        "MARKET_COMPANY_UNKNOWN",
        "MARKET_COMPANY_AMBIGUOUS",
        "MARKET_DATE_OUT_OF_RANGE",
    }

    def __init__(self, code):
        if code not in self.CODES:
            raise ValueError("Unknown market error")
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Company:
    code: str  # six digits
    exchange: str  # sh, sz or bj
    name: str  # the source's short name, such as 贵州茅台


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_snapshot(directory, *, source, package, fetched_at, start, end, companies, rows):
    """Write ``rows`` (dicts over COLUMNS, in any order) and the manifest; the directory
    must not exist yet, so a frozen snapshot is never rewritten in place."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    ordered = sorted(rows, key=lambda row: (row["code"], row["date"]))
    with open(directory / DAILY, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)
    counts = {}
    for row in ordered:
        counts[row["code"]] = counts.get(row["code"], 0) + 1
    manifest = dict(
        format=FORMAT,
        source=source,
        package=package,
        fetched_at=fetched_at,
        adjust="不复权",
        start=start,
        end=end,
        companies=[
            dict(code=c.code, exchange=c.exchange, name=c.name, rows=counts.get(c.code, 0))
            for c in sorted(companies, key=lambda c: c.code)
        ],
        files={DAILY: sha256(directory / DAILY)},
    )
    (directory / MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def _day(text):
    if type(text) is not str or not DAY.fullmatch(text):
        raise ValueError(text)
    return date.fromisoformat(text)


class Snapshot:
    """One frozen snapshot, checked against its manifest when opened."""

    def __init__(self, directory):
        directory = Path(directory)
        try:
            manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
            if manifest.get("format") != FORMAT or manifest["files"][DAILY] != sha256(
                directory / DAILY
            ):
                raise MarketError("MARKET_SNAPSHOT_INVALID")
            self.start, self.end = _day(manifest["start"]), _day(manifest["end"])
            datetime.fromisoformat(manifest["fetched_at"])
            self.companies = {
                entry["code"]: Company(entry["code"], entry["exchange"], entry["name"])
                for entry in manifest["companies"]
            }
            with open(directory / DAILY, encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames or ()) != COLUMNS:
                    raise MarketError("MARKET_SNAPSHOT_INVALID")
                rows = {}
                for row in reader:
                    if row["code"] not in self.companies:
                        raise MarketError("MARKET_SNAPSHOT_INVALID")
                    rows.setdefault(row["code"], {})[_day(row["date"])] = row
        except MarketError:
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise MarketError("MARKET_SNAPSHOT_INVALID") from None
        self.name = directory.name
        self.source = manifest["source"]
        self.fetched_at = manifest["fetched_at"]
        self.adjust = manifest["adjust"]
        # Trading days only: a suspended day carries the previous close and no volume.
        self._days = {
            code: dict(sorted((d, r) for d, r in days.items() if r["trade_status"] == "1"))
            for code, days in rows.items()
        }

    def company(self, text):
        """The snapshot's company a name, short name or stock code names."""
        if type(text) is not str or not text.strip() or len(text) > MAX_COMPANY:
            raise MarketError("MARKET_QUERY_INVALID")
        wanted = text.strip()
        code = CODE.fullmatch(wanted)
        exact = [c for c in self.companies.values() if c.name == wanted]
        if code:
            found = [self.companies[code.group(1)]] if code.group(1) in self.companies else []
        elif exact:
            found = exact
        else:
            # "贵州茅台酒股份有限公司" and "茅台" both name 贵州茅台.
            found = [
                c
                for c in self.companies.values()
                if c.name in wanted or len(wanted) >= 2 and wanted in c.name
            ]
        if not found:
            raise MarketError("MARKET_COMPANY_UNKNOWN")
        if len(found) > 1:
            raise MarketError("MARKET_COMPANY_AMBIGUOUS")
        return found[0]

    def quote(self, company, day):
        """The values of ``company`` on ``day`` (YYYY-MM-DD) as an answer's data."""
        try:
            wanted = _day(day)
        except ValueError:
            raise MarketError("MARKET_QUERY_INVALID") from None
        found = self.company(company)
        if not self.start <= wanted <= self.end:
            raise MarketError("MARKET_DATE_OUT_OF_RANGE")
        days = self._days.get(found.code, {})
        earlier = [d for d in days if d <= wanted]
        if not earlier:
            raise MarketError("MARKET_DATE_OUT_OF_RANGE")
        traded = earlier[-1]
        row = days[traded]
        result: dict = dict(
            kind=KIND,
            company=found.name,
            code=found.code,
            requested_date=wanted.isoformat(),
            trading_date=traded.isoformat(),
            values={
                label + "（" + unit + "）": figure
                for column, label, unit, places in VALUES
                if (figure := _figure(row[column], places)) is not None
            },
            source=f"{self.source}日线（{self.adjust}）",
            snapshot=f"{self.name}（{self.fetched_at[:10]} 取数）",
            boundary=BOUNDARY,
        )
        if traded != wanted:
            result["note"] = (
                f"{wanted.isoformat()} 不是 {found.name} 的交易日（休市或停牌），"
                f"给出此前最近一个交易日 {traded.isoformat()} 的数值。"
            )
        if row["is_st"] == "1":
            result["st"] = True
        return result

    def trading_days(self, code, year):
        """``code``'s trading days of ``year`` with their rows, in date order."""
        return [(d, row) for d, row in self._days.get(code, {}).items() if d.year == year]

    def provenance(self):
        return f"{self.source}日线（{self.adjust}）；快照 {self.name}，{self.fetched_at[:10]} 取数"


def day_text(company, day, row, provenance):
    """One trading day as a self-contained paragraph: an answer citing it cites the day, the
    values, and what kind of data this is."""
    parts = []
    for column, label, unit, places in VALUES:
        figure = _figure(row[column], places)
        if figure is None:
            continue
        separator = " " if label[-1].isascii() else ""  # 市盈率TTM 19.16倍, 收盘价1,377.18元
        part = f"{label}{separator}{figure}{unit}"
        if column == "amount":
            yi = _figure(str(Decimal(row[column]) / 100_000_000), 2)
            part += f"（约{yi}亿元）"
        parts.append(part)
    st = "，当日为ST" if row["is_st"] == "1" else ""
    return (
        f"{day.year}年{day.month}月{day.day}日（{day.isoformat()}）{company.name}"
        f"（{company.code}）日行情{st}：{'，'.join(parts)}。{KIND}（{provenance}）。"
    )


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/'
    'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
)
RELATIONSHIPS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
    'relationships/officeDocument" Target="word/document.xml"/></Relationships>'
)


def _docx(path, paragraphs):
    """A minimal DOCX of plain paragraphs, byte-identical for the same text (fixed member
    times), so regenerating an unchanged document does not make the import see a change."""
    from xml.sax.saxutils import escape
    from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

    body = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
        for text in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>'
    )
    with ZipFile(path, "w") as archive:
        for name, text in (
            ("[Content_Types].xml", CONTENT_TYPES),
            ("_rels/.rels", RELATIONSHIPS),
            ("word/document.xml", document),
        ):
            member = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            archive.writestr(member, text.encode("utf-8"))


def write_documents(snapshot, directory, *, codes=None):
    """Importable market-data documents from ``snapshot`` (#94 step 2): one DOCX per company
    and calendar year, its title stating code, short name and year (document metadata reads
    them, type "market"), then one paragraph per trading day. ``directory`` must not exist.
    Returns the written paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    written = []
    for code in sorted(codes or snapshot.companies):
        company = snapshot.companies[code]
        for year in range(snapshot.start.year, snapshot.end.year + 1):
            days = snapshot.trading_days(code, year)
            if not days:
                continue
            title = f"{company.name}（股票代码：{code}，股票简称：{company.name}）{year} 年日行情"
            notice = (
                f"{KIND}。来源：{snapshot.provenance()}。每段一个交易日，休市与停牌日没有数据。"
                f"{BOUNDARY}"
            )
            path = directory / f"{code}_{year}_market.docx"
            _docx(
                path,
                [title, notice, *(day_text(company, d, r, snapshot.provenance()) for d, r in days)],
            )
            written.append(path)
    return written


def _figure(text, places):
    """A source value rounded half-up to ``places`` with thousands separators, or None
    when the source left it empty (a new listing has no TTM ratio yet)."""
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise MarketError("MARKET_SNAPSHOT_INVALID") from None
    if not value.is_finite():
        raise MarketError("MARKET_SNAPSHOT_INVALID")
    exponent = Decimal(1).scaleb(-places)
    return f"{value.quantize(exponent, rounding=ROUND_HALF_UP):,}"
