"""Which filing replaces which (K7.5, #107), read from the library's own filings.

Companies correct what they published in four ways, and a figure's owner has to know which:

- a replacement report ("2026 年第三季度报告（更正后）") takes the place of the original;
- a correction notice or restated statements change some figures of one or more reports and
  leave the rest in force, so the reports stay, marked as partly corrected;
- a revised earnings forecast replaces the forecast before it;
- the annual report turns a forecast into an actual figure.

Everything here comes from titles, file names and the periods a notice names, once per corpus.
The relation is a fact about the filings, so no model is asked. A filing the rules cannot place
simply has no relation: it stays as it was.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace

from kb_agent.retrieval.companies import periods

# A filing's title sits in its first lines; a notice names the periods it corrects soon after.
TITLE_CHARS = 300
TARGET_CHARS = 1500

REPLACEMENT = re.compile(r"[（(]\s*(?:更正后|更正版|修订版|修订后|更新后)\s*[）)]")
NOTICE = re.compile(r"更正(?:的|及[^\n]{0,12})?公告|差错更正[^\n]{0,12}公告|损益更正")
STATEMENTS = re.compile(r"更正后的财务报表|更正[^\n]{0,16}(?:鉴证报告|审核报告|专项说明)")
FORECAST_REVISION = re.compile(r"业绩(?:预告|快报)[^\n]{0,12}修正")
FORECAST = re.compile(r"业绩预告")
FORECAST_PERIOD = re.compile(
    r"(20\d{2})\s*年\s*(第一季度|半年度|第三季度|年度|度)?[^\n]{0,8}业绩预告"
)
PERIOD = re.compile(r"(20\d{2})\s*年\s*(第一季度|一季度|半年度|第三季度|三季度|年度|度)")
# A file name that is a report's: "2025年年度报告（更正后）.pdf", not its summary or a notice.
REPORT_NAME = re.compile(
    r"(20\d{2})\s*年\s*(第一季度|一季度|半年度|第三季度|三季度|年度|度)报告"
    r"(?:[（(][^）)]*[）)])?(?:\.\w+)?$"
)
SPAN = re.compile(
    r"(20\d{2})\s*年\s*(第一季度|一季度|半年度|第三季度|三季度|年度|度)\s*至\s*"
    r"(20\d{2})\s*年\s*(第一季度|一季度|半年度|第三季度|三季度|年度|度)"
)
TYPES = {
    "第一季度": "q1",
    "一季度": "q1",
    "半年度": "half",
    "第三季度": "q3",
    "三季度": "q3",
    "年度": "annual",
    "度": "annual",
}
ORDER = ("q1", "half", "q3", "annual")
# A notice's tables: "项目 调整前金额 调整金额 调整后金额" or "调整前 影响数 调整后 影响比例",
# under a heading naming the period or a line that is only the period.
TABLE_HEAD = re.compile(r"调整前[^\n]*(?:调整(?:金额|数)|影响(?:金额|数))[^\n]*调整后")
TABLE_PERIOD = re.compile(
    r"对\s*(20\d{2})\s*年\s*(第一季度|一季度|半年度|第三季度|三季度|年度|度)[^\n]*报表[^\n]*影响"
)
PERIOD_LINE = re.compile(
    r"^(?:20\d{2}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日\s*(?:和|及|、|/)\s*)?"
    r"(20\d{2})\s*年\s*(第一季度|一季度|半年度|第三季度|三季度|年度|度)$"
)
FIGURE = r"(-?[\d,]+\.\d{2}%?)"
# A label, three figures and perhaps a change rate. A long label wraps onto lines of its own
# above the figures, and a page can break it.
TABLE_ROW = re.compile(
    rf"^([^\d\s-][^\n]*?)?\s*{FIGURE}\s+{FIGURE}\s+{FIGURE}(?:\s+(?:-?[\d.]+%|-))?$"
)
PAGE_MARK = re.compile(r"^(?:第\s*)?\d{1,3}(?:\s*页.*)?$")
LABEL_CHARS = 16
# What a question and a table row may each call the same line.
OWNER = re.compile(r"归属于(?:上市公司股东|母公司所有者|母公司股东)的?|归母")
NON_RECURRING = re.compile(r"扣除非经常性损益[前后的]?的?|扣非[前后]?的?")
AFTER_NON_RECURRING = re.compile(r"扣非(?!前)|扣除非经常性损益(?!前)")
ROW_NOTE = re.compile(r"[（(][^）)]*[）)]|[%％\s]")
TYPE_NAMES = dict(q1="第一季度报告", half="半年度报告", q3="第三季度报告", annual="年度报告")


@dataclass(frozen=True)
class Filing:
    source: str
    company: str
    kind: str  # report, replacement, notice, statements, forecast or forecast_revision
    title: str
    date: str | None = None
    period: tuple | None = None  # (year, type) of a report or forecast
    targets: frozenset = frozenset()  # (year, type) a notice corrects


@dataclass(frozen=True)
class Relation:
    newer: str  # the source that takes effect
    older: str  # the source it changes
    kind: str  # replaced, corrected, revised or actual


@dataclass(frozen=True)
class FigureChange:
    """One row of a notice's before-and-after table."""

    source: str
    location: str  # the page record that prints the row
    period: tuple  # (year, type)
    item: str
    before: str
    after: str
    parent: bool = False  # the parent company's statements, not the consolidated ones

    def scope(self):
        name = TYPE_NAMES[self.period[1]].removesuffix("报告")
        return f"{self.period[0]} 年{name}{'母公司' if self.parent else '合并'}"

    def note(self):
        return f"公告列明：{self.scope()}{self.item}调整前 {self.before}，调整后 {self.after}。"


@dataclass
class Versions:
    """What changes a corpus's filings, by source."""

    filings: dict = field(default_factory=dict)
    relations: list = field(default_factory=list)
    changes: list = field(default_factory=list)

    def changes_for(self, question, sources, limit=2):
        """Rows of these notices for the item and period the question asks, best match first."""
        asked = question_period(question)
        # "归属于母公司所有者" is the consolidated line; only "母公司" on its own means the parent.
        parent = "母公司" in OWNER.sub("", question)
        named = _plain(question)
        after = bool(AFTER_NON_RECURRING.search(question))
        wanted = [
            c
            for c in self.changes
            if c.source in sources
            and c.period in asked
            and _plain(c.item) in named
            and bool(AFTER_NON_RECURRING.search(c.item)) == after
            and c.parent == parent
        ]
        wanted.sort(key=lambda c: -len(c.item))
        return wanted[:limit]

    def page_note(self, source, location):
        """Which period each part of this page's table belongs to, or ''.

        A table running over from the page before has no heading on this page, and a reader
        takes its rows for those of the next heading down.
        """
        page = location.split("，", 1)[0]
        spans = []
        for change in self.changes:
            if change.source == source and change.location == page:
                if spans and spans[-1][0] == change.scope():
                    spans[-1][2] = change.item
                else:
                    spans.append([change.scope(), change.item, change.item])
        if not spans:
            return ""
        parts = (f"{first}至{last}属于 {scope}" for scope, first, last in spans)
        return f"本页表格（程序按表头生成）：{'；'.join(parts)}。"

    def newer(self, sources):
        """The relations whose older filing is one of ``sources``."""
        return [r for r in self.relations if r.older in sources]

    def note(self, source):
        """What a reader of this filing has to know, or ''."""
        filing = self.filings.get(source)
        if filing is None:
            return ""
        changed = [r for r in self.relations if r.older == source]
        changes = [r for r in self.relations if r.newer == source]
        parts = []
        for relation in changed:
            other = self.filings[relation.newer]
            label = f"《{other.title}》" + (f"（{other.date}）" if other.date else "")
            parts.append(
                dict(
                    replaced=f"本文件已被{label}取代，以新版本的数字为准。",
                    corrected=f"本文件的部分数字已被{label}更正，涉及的数字以更正后的为准，其余内容仍有效。",
                    revised=f"本预告已被{label}修正，以修正后的预计为准。",
                    actual=f"本预告是预计数，实际数见{label}。",
                )[relation.kind]
            )
        if not changed and changes:
            kinds = {r.kind for r in changes}
            if kinds & {"replaced", "corrected"}:
                parts.append("本文件是更正后的最新有效版本，涉及的数字优先于原报告。")
            elif "revised" in kinds:
                parts.append("本文件是修正后的最新预计。")
        return "版本提示（程序按公告关系生成）：" + "".join(parts) if parts else ""


def _type(word):
    return TYPES[word]


def _plain(text):
    """A line's name with no brackets, owner wording or non-recurring qualifier."""
    return NON_RECURRING.sub("", OWNER.sub("归母", ROW_NOTE.sub("", text)))


def _label_piece(line):
    """A line that can be part of a wrapped row label, not a row of dashes or a unit."""
    return (
        len(line) <= LABEL_CHARS
        and not re.search(r"\d|\s-(?:\s|$)", line)
        and ("：" not in line or line.startswith("其中："))
    )


def targets_of(text):
    """The (year, type) periods a notice says it corrects, spans included."""
    found = {(int(y), _type(t)) for y, t in PERIOD.findall(text)}
    for y1, t1, y2, t2 in SPAN.findall(text):
        start = (int(y1), ORDER.index(_type(t1)))
        end = (int(y2), ORDER.index(_type(t2)))
        for year in range(start[0], end[0] + 1):
            for rank, kind in enumerate(ORDER):
                if start <= (year, rank) <= end:
                    found.add((year, kind))
    return frozenset(found)


def question_period(question):
    """The (year, type) periods a question asks: the whole year unless it says otherwise."""
    years, half = periods(question)
    kind = "annual"
    if half:
        kind = "half"
    elif re.search(r"第?一季度|一季报", question):
        kind = "q1"
    elif re.search(r"第?三季度|三季报|前三季度", question):
        kind = "q3"
    return {(year, kind) for year in years}


def table_changes(source, rows, targets):
    """Every row of a notice's before-and-after tables, with the period above it.

    The pages are read in order as one text: a table running onto the next page keeps its
    period, and a label broken by the page keeps its first half.
    """
    found, label = [], []
    period = next(iter(targets)) if len(targets) == 1 else None
    inside = parent = False
    for row in rows:
        if "pdf_table_id" in row:
            continue
        for line in row["text"].splitlines():
            line = " ".join(line.split())
            heading = TABLE_PERIOD.search(line) or PERIOD_LINE.match(line)
            if heading:
                period, inside, label = (int(heading[1]), _type(heading[2])), False, []
                parent = "母公司" in line
            elif TABLE_HEAD.search(line):
                inside, label = True, []
            elif inside and period:
                match = TABLE_ROW.match(line)
                if match:
                    item = ("".join(label) + (match[1] or "")).replace(" ", "")
                    label = []
                    if item:
                        found.append(
                            FigureChange(
                                source,
                                row["location"],
                                period,
                                item.removeprefix("其中："),
                                match[2],
                                match[4],
                                parent,
                            )  # fmt: skip
                        )
                elif line and _label_piece(line):
                    tail = line.replace(" ", "")
                    # A page can fall inside a label after its figures: "（扣非" … "前）".
                    if found and found[-1].item.count("（") > found[-1].item.count("）"):
                        found[-1] = replace(found[-1], item=found[-1].item + tail)
                    else:
                        label.append(line)
                elif line and not PAGE_MARK.match(line):
                    label = []
    return found


def _title(head, pattern):
    for line in head.splitlines():
        if pattern.search(line):
            return line.strip()[:60]
    return head.strip().splitlines()[0][:60] if head.strip() else ""


def classify(source, company, rows):
    """One filing from its records; None when it is nothing this module tracks."""
    meta = rows[0]
    text = "\n".join(r["text"] for r in rows if "pdf_table_id" not in r)
    head = text[:TITLE_CHARS]
    name = str(meta.get("source") or "")
    date = meta.get("doc_announce_date")
    year, kind = meta.get("doc_report_year"), meta.get("doc_report_type")
    for pattern, tracked in (
        (FORECAST_REVISION, "forecast_revision"),
        (STATEMENTS, "statements"),
        (NOTICE, "notice"),
    ):
        if pattern.search(head) or pattern.search(name):
            found = FORECAST_PERIOD.search(head) or FORECAST_PERIOD.search(name)
            period = (
                (int(found[1]), _type(found[2] or "度"))
                if found and "forecast" in tracked
                else None
            )
            return Filing(
                source, company, tracked, _title(head, pattern), date, period,
                frozenset() if period else targets_of(text[:TARGET_CHARS]),
            )  # fmt: skip
    if FORECAST.search(head) or FORECAST.search(name):
        found = FORECAST_PERIOD.search(head) or FORECAST_PERIOD.search(name)
        if found:
            period = (int(found[1]), _type(found[2] or "度"))
            return Filing(source, company, "forecast", _title(head, FORECAST), date, period)
    if kind not in ORDER or not year:
        # A cover that sets the year apart from the title leaves the metadata without either.
        reported = REPORT_NAME.search(name)
        if reported:
            year, kind = int(reported[1]), _type(reported[2])
    if kind in ORDER and year:
        replaced = REPLACEMENT.search(head) or REPLACEMENT.search(name)
        title = f"{year} 年{TYPE_NAMES[kind]}" + ("（更正后）" if replaced else "")
        return Filing(
            source, company, "replacement" if replaced else "report", title, date, (year, kind)
        )
    return None


def build(records, directory):
    """The filings and relations of one immutable corpus."""
    by_source = defaultdict(list)
    for record in records:
        by_source[record["source_id"]].append(record)
    owner = {s: key for key, c in directory.companies.items() for s in c.sources}
    found = {}
    for source, rows in by_source.items():
        if source in owner:
            filing = classify(source, owner[source], rows)
            if filing is not None:
                found[source] = filing
    versions = Versions(filings=found)
    for source, filing in found.items():
        if filing.kind == "notice":
            versions.changes += table_changes(source, by_source[source], filing.targets)
    groups = defaultdict(list)
    for filing in found.values():
        groups[filing.company].append(filing)
    for filings in groups.values():
        _relate(filings, versions.relations)
    return versions


def _relate(filings, relations):
    reports = [f for f in filings if f.kind in ("report", "replacement")]
    notices = [f for f in filings if f.kind == "notice"]
    for filing in filings:
        # Restated statements and assurance reports state no periods of their own: they
        # belong to the company's notice of that day, or to its only notice.
        targets = filing.targets
        if filing.kind == "statements":
            same = [n for n in notices if n.date == filing.date] or notices
            targets = targets.union(*(n.targets for n in same))
        if filing.kind == "replacement":
            relations += [
                Relation(filing.source, r.source, "replaced")
                for r in reports
                if r.kind == "report" and r.period == filing.period
            ]
        elif filing.kind in ("notice", "statements"):
            relations += [
                Relation(filing.source, r.source, "corrected")
                for r in reports
                if r.kind == "report" and r.period in targets
            ]
    forecasts = sorted(
        (f for f in filings if f.kind in ("forecast", "forecast_revision")),
        key=lambda f: f.date or "",
    )
    for earlier, later in zip(forecasts, forecasts[1:], strict=False):
        if earlier.period == later.period:
            relations.append(Relation(later.source, earlier.source, "revised"))
    for forecast in forecasts:
        relations += [
            Relation(r.source, forecast.source, "actual")
            for r in reports
            if r.period == forecast.period
        ]
