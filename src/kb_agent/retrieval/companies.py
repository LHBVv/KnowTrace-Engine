"""Companies a question names, read from the library's own filings (K4, #38).

Every record of a filing carries its company, stock code and stock abbreviation (#36). The
company-profile page near the front also prints an English abbreviation for some filers
("公司的外文名称缩写 BYD"). A question names a company when it contains one of these
spellings: Chinese names exactly, Latin abbreviations as whole words in any letter case, and
stock codes as whole six-digit numbers. Nothing is invented: a company the library does not
describe has no spellings, and a spelling two companies share names neither of them.
"""

import re
from collections import defaultdict
from dataclasses import dataclass

# The company-profile page sits within a filing's first pages; table rows are skipped
# because their page record already holds the same text.
PROFILE_POSITIONS = 30
ENGLISH_ABBR = re.compile(
    r"外文名称缩写\s*(?:[（(]如有[）)])?\s*[:：]?\s*([A-Za-z][A-Za-z0-9&.\-]{1,19})(?![A-Za-z0-9])"
)
LATIN = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class Company:
    key: str  # the stock code, or the full name when the filing states no code
    name: str  # the stock abbreviation, or the full name
    sources: frozenset  # source_ids of the company's filings
    spellings: tuple  # every spelling that names it, longest first


@dataclass(frozen=True)
class Mention:
    key: str
    start: int
    end: int


def _pattern(spelling):
    if spelling.isdigit():
        return re.compile(rf"(?<!\d){re.escape(spelling)}(?!\d)")
    if LATIN.search(spelling):
        return re.compile(rf"(?<![A-Za-z0-9]){re.escape(spelling)}(?![A-Za-z0-9])", re.I)
    return re.compile(re.escape(spelling))


class CompanyDirectory:
    """Companies of one immutable corpus and the spellings that name them."""

    def __init__(self, records):
        by_source = defaultdict(list)
        for record in records:
            by_source[record["source_id"]].append(record)
        spellings, sources, names = defaultdict(set), defaultdict(set), {}
        # source_id -> (report year, report type); either may be None when not stated (#36).
        self.periods = {}
        # source_id -> (date, event) of a dated document (#90): an announcement, prospectus
        # or investor-relations record; absent for reports.
        self.dated = {}
        # A filing that states no stock code (a prospectus, written before the listing)
        # belongs to the coded company of the same full name (#90); keyed by its name alone
        # it would share that name with the company and neither would keep it.
        coded = {}
        for rows in by_source.values():
            if rows[0].get("doc_stock_code") and rows[0].get("doc_company"):
                coded.setdefault(rows[0]["doc_company"], rows[0]["doc_stock_code"])
        for source_id, rows in by_source.items():
            meta = rows[0]
            self.periods[source_id] = meta.get("doc_report_year"), meta.get("doc_report_type")
            if meta.get("doc_report_type") in DATED:
                self.dated[source_id] = meta.get("doc_announce_date"), meta.get("doc_event_type")
            full = meta.get("doc_company")
            key = meta.get("doc_stock_code") or coded.get(full) or full
            if not key:
                continue
            sources[key].add(source_id)
            names.setdefault(key, meta.get("doc_stock_abbr") or full)
            found = {meta.get(f) for f in ("doc_company", "doc_stock_abbr", "doc_stock_code")}
            whole = [r for r in rows if "pdf_table_id" not in r][:PROFILE_POSITIONS]
            for row in whole:
                match = ENGLISH_ABBR.search(row["text"])
                if match:
                    found.add(match.group(1))
                    break
            spellings[key].update(s for s in found if s and len(s) >= 2)
        owners = defaultdict(set)
        for key, values in spellings.items():
            for value in values:
                owners[value.casefold()].add(key)
        self.companies = {
            key: Company(
                key=key,
                name=names[key],
                sources=frozenset(sources[key]),
                spellings=tuple(
                    sorted(
                        (v for v in values if len(owners[v.casefold()]) == 1),
                        key=lambda v: (-len(v), v),
                    )
                ),
            )
            for key, values in spellings.items()
        }
        self._patterns = sorted(
            (
                (len(spelling), key, _pattern(spelling))
                for key, company in self.companies.items()
                for spelling in company.spellings
            ),
            key=lambda item: (-item[0], item[1]),
        )

    def mentions(self, question):
        """Non-overlapping mentions in question order; a longer spelling wins its span."""
        taken, found = [], []
        for _, key, pattern in self._patterns:
            for match in pattern.finditer(question):
                span = match.span()
                if any(span[0] < end and start < span[1] for start, end in taken):
                    continue
                taken.append(span)
                found.append(Mention(key, *span))
        return sorted(found, key=lambda m: m.start)

    def named(self, question):
        """Keys of the companies the question names, in order of first mention."""
        return list(dict.fromkeys(m.key for m in self.mentions(question)))

    def scope(self, question, *, by_period=False, by_type=False):
        """The filings a question asks about (#88), or None when it names no company.

        The scope is every filing of the companies the question names. With ``by_period``
        it narrows to the filings of the years the question names (half-year reports only
        when it asks about a half year), unless that leaves none: a period the library does
        not hold, such as "2025 年上半年" when only the 2026 half-year report is in, keeps the
        company's filings rather than losing all evidence. With ``by_type`` it then narrows
        to the report types the question names ("年报", "半年度报告", "三季报"), with the
        same fallback when the library holds no such report.

        Dated documents (#90) belong to the year of their date and the year before; with
        ``by_type`` an event the question names ("分红") drops the announcements of other
        events, and a month it names ("2026 年 9 月") drops the dated documents of other
        months. Reports stay in both cases, and an empty result falls back as above.
        """
        keys = self.named(question)
        if not keys:
            return None
        sources = frozenset().union(*(self.companies[k].sources for k in keys))
        period = None
        years, half = periods(question)
        if by_period and years:
            narrowed = frozenset(s for s in sources if self._in_period(s, years, half))
            period = dict(years=sorted(years), half=half, matched=bool(narrowed))
            sources = narrowed or sources
        result: dict[str, object] = dict(companies=keys, sources=sources, period=period)
        if not by_type:
            return result
        kinds = report_types(question)
        if kinds:
            typed = frozenset(s for s in sources if self.periods[s][1] in kinds)
            sources = typed or sources
            result.update(
                sources=sources, report_types=dict(kinds=sorted(kinds), matched=bool(typed))
            )
        # #90: an event the question names keeps the announcements of that event and every
        # other kind of filing, since a report may state the same facts.
        events = event_types(question)
        if events:
            kept = frozenset(
                s
                for s in sources
                if self.periods[s][1] != "announcement" or self.dated[s][1] in events
            )
            sources = kept or sources
            result.update(
                sources=sources,
                events=dict(
                    kinds=sorted(events),
                    matched=any(self.periods[s][1] == "announcement" for s in kept),
                ),
            )
        # A month the question names keeps the dated documents of that month or the next (a
        # month's data or meeting is published after it), and every report.
        named = months(question)
        if named:
            near = frozenset(
                s for s in sources if s not in self.dated or _near(self.dated[s][0], named)
            )
            result.update(
                sources=near or sources,
                months=dict(
                    months=[f"{y:04d}-{m:02d}" for y, m in sorted(named)],
                    matched=any(s in self.dated for s in near),
                ),
            )
        return result

    def in_period(self, source, years):
        """Whether a filing belongs to one of these years (#91 follow-up: search_each_filing)."""
        return self._in_period(source, years, False)

    def _in_period(self, source, years, half):
        """Whether a filing belongs to the years a question names (#88, #90)."""
        if source in self.dated:
            date = self.dated[source][0]
            if not date:
                # A date that was not read keeps the document in every year's scope rather
                # than in none.
                return True
            # An announcement or record of year Y reports on Y or the year before ("2025 年度
            # 权益分派" is announced in 2026); a prospectus on up to three years before it.
            # The half-year qualifier is about periodic reports only.
            back = 3 if self.periods[source][1] == "prospectus" else 1
            return any(int(date[:4]) - k in years for k in range(back + 1))
        year, kind = self.periods[source]
        return year in years and (not half or kind == "half")


# "2025 年", "2025年度", "2025年报"; not part of a longer number such as 12,025.
YEAR = re.compile(r"(?<![\d.,])(20\d{2})\s*年")
HALF = re.compile(r"上半年|半年度|半年报|中期报告|中报|1\s*[-—–~至到]\s*6\s*月")


def periods(question):
    """The report years a question names, and whether it asks about a half year."""
    return {int(y) for y in YEAR.findall(question)}, bool(HALF.search(question))


# Report types as doc_report_type records them (#36). "年度报告" and "年报" inside
# "半年度报告" and "半年报" are the half-year report, not the annual one.
REPORT_KINDS = (
    ("annual", re.compile(r"(?<!半)年度报告|(?<!半)年报")),
    ("half", re.compile(r"半年度报告|半年报|中期报告|中报")),
    ("q1", re.compile(r"一季度报告|一季报|第一季度")),
    ("q3", re.compile(r"三季度报告|三季报|第三季度")),
    # #90: dated documents.
    ("prospectus", re.compile(r"招股说明书|招股书|募集说明书")),
    (
        "ir_record",
        re.compile(
            r"投资者关系活动|投资者关系记录|调研记录|调研纪要|机构调研|投资者调研|业绩说明会"
        ),
    ),
    ("announcement", re.compile(r"临时公告")),
)
# Document types that carry doc_announce_date rather than a report year (#90).
DATED = frozenset({"announcement", "prospectus", "ir_record"})


def report_types(question):
    """The report types a question names by their names, such as "年报" or "三季报"."""
    return {kind for kind, pattern in REPORT_KINDS if pattern.search(question)}


# Events as doc_event_type records them (#90), by the words a question uses for them; the
# document side reads its own words from announcement titles (ingestion.document_metadata).
EVENT_WORDS = (
    ("dividend", re.compile(r"分红|派息|股息|权益分派|利润分配|每股派")),
    ("buyback", re.compile(r"回购")),
    ("restructuring", re.compile(r"重组|收购|并购|吸收合并")),
    ("related_party", re.compile(r"关联交易")),
    ("shareholding", re.compile(r"减持|增持|权益变动")),
    ("earnings_preview", re.compile(r"业绩预告|业绩快报|预增|预减|预亏|扭亏")),
    ("inquiry", re.compile(r"问询函|关注函|监管函")),
    ("operating_data", re.compile(r"经营数据|产销快报|产销数据|产销量|销量|装机量")),
    ("incentive", re.compile(r"股权激励|员工持股|限制性股票|股票期权")),
    ("guarantee", re.compile(r"担保")),
    ("investment", re.compile(r"对外投资|投资建设|投资设立")),
)


def event_types(question):
    """The announcement events a question names, such as "分红" or "回购"."""
    return {kind for kind, pattern in EVENT_WORDS if pattern.search(question)}


# "2026年9月", "2026 年 9 月 29 日"; not "2026年1-9月", and not a balance date "截至…".
MONTH = re.compile(r"(?<![\d.,，])(20\d{2})\s*年\s*(\d{1,2})\s*月")
AS_OF = re.compile(r"(?:截至|截止|至|到)\s*$")


def months(question):
    """The (year, month) pairs a question names, other than "截至" dates."""
    return {
        (int(m.group(1)), int(m.group(2)))
        for m in MONTH.finditer(question)
        if 1 <= int(m.group(2)) <= 12 and not AS_OF.search(question[: m.start()])
    }


def _near(date, named):
    """Whether an ISO date falls in a named month or the month after it."""
    if not date:
        return False
    year, month = int(date[:4]), int(date[5:7])
    before = (year, month - 1) if month > 1 else (year - 1, 12)
    return (year, month) in named or before in named


# Between two company names of one list: spaces, enumeration commas and conjunctions.
CONNECTOR = re.compile(r"(?:\s|[、，,/&]|和|与|及|跟|以及)*")
# "三家公司" right after a list that now names one company.
COUNT = re.compile(r"\s*[两二三四五六七八九十几]\s*[家个](?:公司|企业)?")
# A clause that compares the companies; it carries nothing to search for one of them.
COMPARING = re.compile(r"哪家|哪一家|哪个公司|哪个企业|两者|二者|相差|差距")
CLAUSE = re.compile(r"[^，,；;？?。！!]+[，,；;？?。！!]*")
PARTICLES = re.compile(r"[\s，,；;？?。！!呢吗啊的和与及、]*")


def _runs(question, mentions):
    """Mentions grouped into lists such as "宁德时代、比亚迪和贵州茅台"."""
    runs = []
    for mention in mentions:
        if runs and CONNECTOR.fullmatch(question[runs[-1][-1].end : mention.start]):
            runs[-1].append(mention)
        else:
            runs.append([mention])
    return runs


def _without_comparisons(text):
    clauses = CLAUSE.findall(text)
    kept = [c for c in clauses if not COMPARING.search(c) and not PARTICLES.fullmatch(c)]
    return "".join(kept) if kept else text


def company_queries(question, mentions, *, limit=4):
    """One retrieval query per named company when a question names two or more (#38).

    Each query is the question with the other companies taken out: a list of names keeps
    only this company's own mention, a count such as "三家公司" after it goes, and clauses
    that only compare the companies ("哪家更高") are dropped. The caller keeps the original
    question as well; the queries only add a way in for each company.
    """
    keys = list(dict.fromkeys(m.key for m in mentions))
    if len(keys) < 2:
        return []
    runs = _runs(question, mentions)
    queries = []
    for key in keys[:limit]:
        pieces, cursor = [], 0
        for run in runs:
            start, end = run[0].start, run[-1].end
            own = [m for m in run if m.key == key]
            pieces.append(question[cursor:start])
            if own:
                pieces.append(question[own[0].start : own[0].end])
                tail = COUNT.match(question, end)
                end = tail.end() if tail and tail.end() > end else end
            else:
                # A list without this company goes with the connector before it.
                while pieces and pieces[-1] and CONNECTOR.fullmatch(pieces[-1][-1]):
                    pieces[-1] = pieces[-1][:-1]
            cursor = end
        pieces.append(question[cursor:])
        query = re.sub(r"\s+", " ", _without_comparisons("".join(pieces))).strip()
        if query and query not in queries and query != question:
            queries.append(query)
    return queries
