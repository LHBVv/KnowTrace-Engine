"""Document-level metadata for every record of a filing (#36): company, code, period, type.

Read from the document's own first positions, never from its file name: the cover names
the company (the first "...股份有限公司") and the report ("2025 年年度报告", "2025年度报告",
"2026 年半年度报告"); the stock code and abbreviation usually sit a few pages in. A field
that cannot be read is left out (metadata values stay scalars for the vector stores), so
with the version key present a missing field reads as 未知 rather than a guess. Every
record of the document carries the same fields, so chunks inherit them unchanged.

v4 (#90): temporary announcements, prospectuses and investor-relations activity records are
told apart by the head of their first position. They carry a date (doc_announce_date, ISO)
instead of a report year: an announcement the date under its signature, a prospectus its
signing date, a record its own date row. An announcement also carries an event type
(doc_event_type) read from its title.
"""

import re
from pathlib import PurePath

VERSION = "doc-meta-v4"
FIELDS = (
    "doc_company",
    "doc_stock_code",
    "doc_stock_abbr",
    "doc_report_year",
    "doc_report_type",
    "doc_file_type",
    "doc_announce_date",
    "doc_event_type",
)
# Only the first positions are read: the cover, the important-notice pages and the
# company profile, where filings state their identity.
FIRST_POSITIONS = 12
# v4: a report about the company ("关于贵州茅台酒股份有限公司…的专项说明", "致…") names it
# after 关于 or 致, which are not part of the name.
COMPANY = re.compile(r"(?:关于|致)?([一-龥（）()]{2,40}?股份有限公司)")
# v2 (#82): banks and A+H companies title the annual report "2025年度报告", where the 年 of
# the year is the 年 of 年度; v1 wanted "2025 年年度报告" and left their year and type unknown.
REPORT = re.compile(r"(20\d{2})\s*(?:年\s*)?(半年度报告|年度报告|第一季度报告|第三季度报告)")
# v3 (#94): a market-data document (kb_agent.market.write_documents) titles itself
# "贵州茅台（股票代码：600519，股票简称：贵州茅台）2025 年日行情": its year, type "market".
MARKET = re.compile(r"(20\d{2})\s*年\s*日行情")
CODE = re.compile(r"(?:股票|证券|公司)代码\s*[：:]?\s*(\d{6})")
ABBR = re.compile(r"(?:股票|证券|公司)简称\s*[：:]?\s*([一-龥A-Za-z0-9]{2,8})")
REPORT_TYPES = {
    "年度报告": "annual",
    "半年度报告": "half",
    "第一季度报告": "q1",
    "第三季度报告": "q3",
}
# v4 (#90): what a document is, read from the head of its first position, where a filing
# prints its title.
HEAD = 300
IR_RECORD = re.compile(r"投资者关系活动记录表")
PROSPECTUS = re.compile(r"招股说明书|募集说明书")
# A periodic report's own title; "关于2025年年度报告的问询函" is an announcement about one.
TITLE_REPORT = re.compile(REPORT.pattern + r"(?!\s*(?:的|之|问询|摘要|更正|补充|披露|延期|编制))")
# An announcement prints its number at the top ("公告编号：临2026-015"; Shanghai filings
# also "编号：临 2025－054").
NOTICE = re.compile(r"公告编号|编号\s*[：:]\s*临")
# A disclosure filed without a number (a shareholder's 简式权益变动报告书, a plan 草案, a rule
# 细则, an auditor's 鉴证报告 or a lawyer's 法律意见书) by the last word of its title; it is
# an announcement too when the head names the company or its code.
DISCLOSURE = re.compile(
    r"报告书|报告|草案|细则|办法|规则|制度|说明|意见书|意见|函|公告|通知|决议|方案"
)
DIGITS = "〇零一二三四五六七八九"
VALUES = dict(zip(DIGITS, (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9), strict=True))
NUMERAL = rf"[\d十{DIGITS}]"
DATE = re.compile(
    rf"((?:19|20)\d{{2}}|[〇零一二][{DIGITS}]{{3}})\s*年\s*({NUMERAL}{{1,3}})\s*月"
    rf"\s*({NUMERAL}{{1,3}})\s*日"
)
# The signature closing an announcement: "贵州茅台酒股份有限公司董事会 2026年6月22日";
# Shenzhen filings space the board out ("董 事 会").
SIGNED = re.compile(r"(?:董\s*事\s*会|监\s*事\s*会|有限公司)\s*" + DATE.pattern)
SIGNING = re.compile(r"签署日(?:期)?\s*(?:为)?\s*[：:]?\s*" + DATE.pattern)
# A record's date row ("日期 2026年9月30日"), else the time of the activity; records also
# write "2026-09-29", and a period ("2026 年7 月26 日至8 月21 日") ends on its last day.
ISO_DATE = r"(20\d{2})-(\d{1,2})-(\d{1,2})"
RECORD_DATE = re.compile(rf"日\s*期\s*[：:]?\s*(?:{DATE.pattern}|{ISO_DATE})")
RECORD_TIME = re.compile(rf"时\s*间\s*[：:]?\s*(?:{DATE.pattern}|{ISO_DATE})")
UNTIL = re.compile(
    rf"\s*(?:至|-|—|－|~)\s*(?:((?:19|20)\d{{2}})\s*年\s*)?({NUMERAL}{{1,3}})\s*月\s*({NUMERAL}{{1,3}})\s*日"
)
# An announcement's event by the words of its title. A Chinese title ends with its subject,
# so the word that ends last wins: "实施权益分派后调整回购股份价格" is a buyback notice. A
# title joining two subjects with 暨 leads with the event: "回购股份实施结果暨股份变动".
EVENTS = (
    ("dividend", re.compile(r"权益分派|利润分配|分红|派息|现金红利")),
    ("buyback", re.compile(r"回购")),
    ("restructuring", re.compile(r"重组|收购|吸收合并|出售资产")),
    ("related_party", re.compile(r"关联交易")),
    ("shareholding", re.compile(r"减持|增持|权益变动|持股变动|股份变动")),
    ("earnings_preview", re.compile(r"业绩预告|业绩快报")),
    ("inquiry", re.compile(r"问询函|关注函|监管函")),
    ("operating_data", re.compile(r"经营数据|产销快报|产销数据|经营情况")),
    ("incentive", re.compile(r"股权激励|员工持股|限制性股票|股票期权")),
    ("guarantee", re.compile(r"担保")),
    ("investment", re.compile(r"对外投资|投资建设|投资设立|项目投资")),
)
# Where an announcement's title ends: the board's statement or the summary below it.
TITLE_END = re.compile(r"本公司|公司董事会|董事会及全体|重要内容提示|特别提示|保证")
TITLE_LENGTH = 80
FILE_TYPES = {".pdf": "pdf", ".docx": "docx", ".pptx": "pptx", ".xlsx": "xlsx"}


def _first(pattern, texts):
    for text in texts:
        match = pattern.search(text)
        if match:
            return match
    return None


def _last(pattern, texts):
    """The last match of the last text that has one."""
    for text in reversed(texts):
        found = list(pattern.finditer(text))
        if found:
            return found[-1]
    return None


def _number(text):
    """An Arabic or Chinese numeral ("2026", "二〇二六", "二十三") as an int."""
    if text.isascii():
        return int(text)
    if "十" in text:
        tens, _, ones = text.partition("十")
        return (VALUES[tens] if tens else 1) * 10 + (VALUES[ones] if ones else 0)
    return int("".join(str(VALUES[c]) for c in text))


def _date(match):
    """An ISO date from a match holding one date's three groups (year, month, day; the
    groups of an alternative not taken are None), or None when it is not a date."""
    try:
        year, month, day = (_number(g) for g in [g for g in match.groups() if g is not None][:3])
    except (KeyError, ValueError):  # "十十", "1十" and other strings that are not numerals.
        return None
    if 1990 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31:
        return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def _title(head):
    """An announcement's title: after the company's name, up to the board's statement.

    Whitespace is dropped first: text layers break names and titles with spaces and line
    ends ("宁德时代新能源科技 股份有限公司", "日常关联交\n易").
    """
    head = re.sub(r"\s+", "", head)
    company = COMPANY.search(head)
    start = company.end() if company else 0
    end = TITLE_END.search(head, start)
    return head[start : end.start() if end else start + TITLE_LENGTH]


def event_type(title):
    """The event an announcement title names (EVENTS), or "other"."""
    for part in title.split("暨"):
        best = None
        for name, pattern in EVENTS:
            for match in pattern.finditer(part):
                if best is None or match.end() > best[0]:
                    best = (match.end(), name)
        if best:
            return best[1]
    return "other"


def _kind(heads, first):
    """ir_record, prospectus or announcement by the heads of the first positions, else None.

    A disclosure filed without a number may open with a contents page or a law firm's
    letterhead, naming the company only on its second page; a report title on that page
    still makes it a report.
    """
    head = heads[0]
    if IR_RECORD.search(head):
        return "ir_record"
    if PROSPECTUS.search(head):
        return "prospectus"
    if TITLE_REPORT.search(head) or MARKET.search(head):
        return None
    if NOTICE.search(first):
        return "announcement"
    for index, page in enumerate(heads):
        # On a later page only a report title right after the company's name counts; an
        # agenda naming the annual report does not.
        if index and (TITLE_REPORT.match(_title(page)) or MARKET.search(page)):
            return None
        named = COMPANY.search(page) or CODE.search(page)
        if named and DISCLOSURE.search(_title(page)):
            return "announcement"
    return None


def _record_date(texts):
    """A record's date row, else its activity time (the last day of a period)."""
    found = _first(RECORD_DATE, texts)
    if found:
        return _date(found)
    found = _first(RECORD_TIME, texts)
    if not found:
        return None
    start = _date(found)
    until = UNTIL.match(found.string, found.end())
    if start and until:
        year = until.group(1) or start[:4]
        end = _date(re.match(r"(.+)-(.+)-(.+)", f"{year}-{until.group(2)}-{until.group(3)}"))
        return end or start
    return start


def _dated(kind, head, positions):
    """Type, date and event of a dated document (#90); a date not found is None."""
    texts = [record["text"] for record in positions]
    if kind == "announcement":
        # The date under the signature, else the signing date a report states up front.
        found = _last(SIGNED, texts[-3:]) or _first(SIGNING, texts[:FIRST_POSITIONS])
        event = event_type(_title(head))
        return dict(
            doc_report_type=kind, doc_announce_date=found and _date(found), doc_event_type=event
        )
    if kind == "prospectus":
        found = _first(SIGNING, texts[:FIRST_POSITIONS])
        return dict(doc_report_type=kind, doc_announce_date=found and _date(found))
    return dict(doc_report_type=kind, doc_announce_date=_record_date(texts))


def extract(records):
    """The document's metadata from its first positions; fields not stated are absent."""
    # Whole positions, not PDF table rows: a page record already holds its tables' text.
    positions = [record for record in records if "pdf_table_id" not in record]
    texts = [record["text"] for record in positions[:FIRST_POSITIONS]]
    company = _first(COMPANY, texts[:2])
    code = _first(CODE, texts)
    abbr = _first(ABBR, texts)
    suffix = PurePath(str(records[0].get("source_path") or records[0].get("source") or "")).suffix
    found = dict(
        doc_company=company.group(1) if company else None,
        doc_stock_code=code.group(1) if code else None,
        doc_stock_abbr=abbr.group(1) if abbr else None,
    )
    heads = [text[:HEAD] for text in texts[:2]] or [""]
    kind = _kind(heads, texts[0] if texts else "")
    if kind:
        # The title is read from the first head that names the company.
        head = next((h for h in heads if COMPANY.search(re.sub(r"\s+", "", h))), heads[0])
        found.update(_dated(kind, head, positions))
    else:
        report = _first(REPORT, texts[:3])
        market = None if report else _first(MARKET, texts[:2])
        titled = report or market
        found.update(
            doc_report_year=int(titled.group(1)) if titled else None,
            doc_report_type=REPORT_TYPES[report.group(2)]
            if report
            else "market"
            if market
            else None,
        )
    found["doc_file_type"] = FILE_TYPES.get(suffix.lower())
    return dict(doc_meta_version=VERSION, **{k: v for k, v in found.items() if v is not None})


def annotate(records):
    """Copies of one document's records, each carrying the document's metadata."""
    if not records:
        return []
    clean = [
        {k: v for k, v in record.items() if k not in FIELDS and k != "doc_meta_version"}
        for record in records
    ]
    metadata = extract(clean)
    return [dict(record, **metadata) for record in clean]
