"""Deterministic checks of an answer's figures against the text it cites.

Every figure in a claim is looked up in the cited segments, without a model:

- ``verbatim``: the same digits appear there (thousands separators and spaces ignored);
- ``converted``: the cited figure, moved between 元, 千元, 万元 and 亿元, rounds to the
  claim's figure at the claim's own precision (16,883,810.25 万元 for 168,838,102,514.79);
- ``sign``: only the sign differs, as when a table lists a decrease as -1.21;
- ``missing``: nothing in the cited text gives it, e.g. a difference the model computed.

Years followed by 年 supply period context. Ordinals such as 第2 and table coordinates
such as R3C4 are excluded from figure matching. At answer time, ``mark_unsupported``
annotates unsupported figures and ``mark_mismatches`` flags money units, reporting periods
and consolidated or parent-company scopes that conflict with the cited table.
"""

import re
from dataclasses import dataclass

NUMBER = re.compile(
    r"(?<![\d.])(?P<sign>[-−])?(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<unit>个百分点|%|千元|万元|亿元|元|万|亿)?"
)
YEAR = re.compile(r"^(19|20)\d{2}$")
# What follows a month or day number: 月/日 itself, or a range up to one (1－6月, 1至6月).
DATE_PART = re.compile(r"(?:[－—\-~～至到]\s*\d{1,2}\s*)?[月日]")
SCALES = {None: 1.0, "元": 1.0, "千元": 1e3, "万元": 1e4, "万": 1e4, "亿元": 1e8, "亿": 1e8}
CONVERSIONS = (1.0, 1e3, 1e4, 1e8)


@dataclass(frozen=True)
class Figure:
    text: str
    value: float
    decimals: int
    unit: str | None
    signed: bool
    start: int = 0  # Offset in the text it was read from.


def figures(text):
    """Value figures of a text; years before 年, ordinals after 第 and dates are skipped.

    A month or day (6月, 30日) and a month range (1－6月) are dates, not values: until the
    period check (step 4) found it, the 6 of "上半年（1－6月）" was checked like an amount.
    """
    found = []
    for match in NUMBER.finditer(text):
        digits = match.group("digits").replace(",", "")
        before = text[: match.start()].rstrip()
        after = text[match.end() :].lstrip()
        if YEAR.match(digits) and (after.startswith(("年", "年度")) or not match.group("unit")):
            continue
        if before.endswith("第"):
            continue
        if not match.group("unit") and DATE_PART.match(after):
            continue
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        found.append(
            Figure(
                text=match.group(0).strip(),
                value=float(digits),
                decimals=decimals,
                unit=match.group("unit"),
                signed=match.group("sign") is not None,
                start=match.start(),
            )
        )
    return found


# Cell coordinates of a table-row record ("R3C4:R3C6：", "C5：" in the header line) are not values.
CELL = re.compile(r"(?:R\d+)?C\d+(?::(?:R\d+)?C\d+)?[:：]")


def _compact(quote):
    # A wrapped PDF line may split a figure after a thousands separator ("16,883,\n810.25").
    # Only that case is joined: table columns are also separated by whitespace.
    return CELL.sub(" ", re.sub(r"(?<=\d,)[ \t]*\n\s*(?=\d)", "", quote))


def _source_figures(quote):
    return figures(_compact(quote))


def _source_values(quotes):
    return [
        figure.value * (-1 if figure.signed else 1)
        for quote in quotes
        for figure in _source_figures(quote)
    ]


MONEY = {"元", "千元", "万元", "万", "亿元", "亿"}


def classify(figure, values):
    """verbatim, converted, sign or missing for one claim figure against the cited values.

    Only money may be converted: the cited figure, taken as 元, 千元, 万元 or 亿元 (its own
    unit is not known here), must round to the claim's figure at the claim's precision.
    Percentages, counts and ratios must match digit for digit.
    """
    if figure.value in values:
        return "verbatim"
    if -figure.value in values:
        return "sign"
    if figure.unit not in MONEY:
        return "missing"
    precision = 0.5 * 10 ** (-figure.decimals)
    target = SCALES[figure.unit]
    for value in values:
        for scale in CONVERSIONS:
            if abs(abs(value) * scale / target - figure.value) <= precision:
                return "converted" if value >= 0 else "sign"
    return "missing"


def check_claim(text, quotes):
    """[(figure text, class)] for every value figure of a claim against its cited quotes."""
    values = _source_values(quotes)
    return [(figure.text, classify(figure, values)) for figure in figures(text)]


def _yuan(figure):
    return figure.value * SCALES[figure.unit] if figure.unit in MONEY else None


def derived(figure, supported):
    """Whether a figure is a difference or a percentage change of two supported figures.

    ``supported`` holds figures of the same answer that the cited text already backs
    (verbatim, converted or sign). Taking the inputs from the answer itself, not from every
    number on the cited pages, keeps coincidental matches out.
    """
    precision = 0.5 * 10 ** (-figure.decimals)
    if figure.unit in MONEY:
        target = figure.value * SCALES[figure.unit]
        tolerance = precision * SCALES[figure.unit]
        amounts = [a for a in (_yuan(f) for f in supported) if a is not None]
        return any(
            abs(abs(a - b) - target) <= tolerance
            for i, a in enumerate(amounts)
            for b in amounts[i + 1 :]
        )
    if figure.unit is None:
        # Counts (people, units) carry no unit here: a difference of two such figures.
        counts = [f.value for f in supported if f.unit is None]
        return any(
            abs(abs(a - b) - figure.value) <= precision
            for i, a in enumerate(counts)
            for b in counts[i + 1 :]
        )
    if figure.unit == "%":
        for a in supported:
            for b in supported:
                if a is b or b.value == 0 or (a.unit in MONEY) != (b.unit in MONEY):
                    continue
                left = a.value * SCALES.get(a.unit, 1.0)
                right = b.value * SCALES.get(b.unit, 1.0)
                if abs(abs(left - right) / abs(right) * 100 - figure.value) <= precision:
                    return True
    return False


def check_answer(claims):
    """Per claim, [(figure text, class)]; missing figures derived from the answer's own
    supported figures (a difference or a percentage change) become ``derived``.

    ``claims`` is a list of (claim text, cited quotes)."""
    results, supported = [], []
    for text, quotes in claims:
        values = _source_values(quotes)
        found = [(figure, classify(figure, values)) for figure in figures(text)]
        supported.extend(figure for figure, label in found if label != "missing")
        results.append(found)
    return [
        [
            (figure.text, "derived" if label == "missing" and derived(figure, supported) else label)
            for figure, label in found
        ]
        for found in results
    ]


# A table's unit line: "单位：元 币种：人民币", "单位：人民币千元", or 股, 辆, 千美元 for other tables.
# 编制单位 names the company that prepared a statement, not a unit.
DECLARED = re.compile(r"(?<!编制)单位[:：]\s*(?:人民币)?\s*([^\s，,；;）)：:]{1,8})")
DECLARED_UNITS = ("百万元", "千元", "万元", "亿元", "元")
# A table may declare 百万元, which claims do not use; the rest are the claim units.
UNIT_SCALES = {**SCALES, "百万元": 1e6}


def _cited_units(quote):
    """(figure, unit) for each value of a quote; unit None when the quote does not say.

    A unit written after a figure (300.01亿元) is its own. Otherwise the nearest 单位 line
    above it applies, as a table's unit line heads the table: in a table-row record that is
    the row's own prefix. A unit line below a figure belongs to another table, and a line
    declaring shares, counts or another currency leaves the figures under it without an RMB
    unit.
    """
    compact = _compact(quote)
    lines = [
        (m.end(), next((u for u in DECLARED_UNITS if m.group(1).startswith(u)), None))
        for m in DECLARED.finditer(compact)
    ]
    cited = []
    for figure in figures(compact):
        if figure.unit in MONEY:
            unit = figure.unit
        else:
            above = [declared for end, declared in lines if end <= figure.start]
            unit = above[-1] if above and figure.unit is None else None
        cited.append((figure, unit))
    return cited


def unit_check(figure, quotes):
    """``unit_ok``, ``unit_mismatch`` or ``unit_unknown`` for a money figure; None otherwise.

    The cited figures that the claim's digits match under any money conversion are the
    candidates (a percentage never is). One in a known unit that equals the claim's amount at
    the claim's precision makes it ``unit_ok``; candidates in known units that all disagree
    make it ``unit_mismatch``: 303,511,993 in a 千元 table written as 303,511,993元.
    """
    if figure.unit not in MONEY:
        return None
    amount = figure.value * SCALES[figure.unit]
    tolerance = 0.5 * 10 ** (-figure.decimals) * SCALES[figure.unit]
    known = False
    for quote in quotes:
        for source, unit in _cited_units(quote):
            if unit is None or classify(figure, [source.value]) == "missing":
                continue
            known = True
            if abs(source.value * UNIT_SCALES[unit] - amount) <= tolerance:
                return "unit_ok"
    return "unit_mismatch" if known else "unit_unknown"


def check_units(claims):
    """Per claim, [(figure text, unit label)] for its money figures backed by the cited text.

    Figures the cited text does not give (``missing``) are left out: they have no cited unit.
    ``claims`` is a list of (claim text, cited quotes), as for ``check_answer``.
    """
    results = []
    for text, quotes in claims:
        values = _source_values(quotes)
        results.append(
            [
                (figure.text, unit_check(figure, quotes))
                for figure in figures(text)
                if figure.unit in MONEY and classify(figure, values) != "missing"
            ]
        )
    return results


def _calculated(claim, calculated):
    """(figure texts the claim takes from calculations, the calculations it uses), #86.

    A calculation counts for a claim that cites every evidence item it was computed from;
    a figure of the claim is its result when value and unit are the same.
    """
    if not calculated:
        return set(), []
    cited = {x.get("evidence_id") for x in claim["citations"]}
    texts, used = set(), []
    for entry in calculated or []:
        if not set(entry["evidence_ids"]) <= cited:
            continue
        result = figures(entry["result"])
        if len(result) != 1:
            continue
        hits = [
            f.text
            for f in figures(claim["text"])
            if f.unit == result[0].unit and abs(f.value - result[0].value) < 1e-9
        ]
        if hits:
            texts.update(hits)
            used.append(dict(id=entry["id"], result=entry["result"], formula=entry["formula"]))
    return texts, used


def mark_unsupported(claims, calculated=None):
    """List on each answer claim the figures its cited text does not give (#29, A7).

    ``claims`` are resolved claims, each with ``citations`` holding the cited quotes. A figure
    classed ``missing`` by ``check_answer`` (not verbatim, converted, sign-flipped or derived
    from the answer's own supported figures) goes into the claim's ``unsupported_figures``;
    the claim itself stays, for the reader to check. ``calculated`` are the request's
    calculation entries (#86): a figure that is one's result, on a claim citing all of its
    evidence, is the program's, not missing, and the claim lists that calculation (id,
    result, formula) in ``calculations``. Returns how many figures were listed as missing.
    """
    found = check_answer(
        [(c["text"], [x["supporting_quote"] for x in c["citations"]]) for c in claims]
    )
    listed = 0
    for claim, labels in zip(claims, found, strict=True):
        texts, used = _calculated(claim, calculated)
        if used:
            claim["calculations"] = used
        missing = [text for text, label in labels if label == "missing" and text not in texts]
        if missing:
            claim["unsupported_figures"] = missing
            listed += len(missing)
    return listed


# Step 4 (#29, A9): which period a cited figure belongs to, read off the table header above
# its row. A change column (本年比上年增减, 增减, 变动比例) is matched before the periods, so
# its 本年 and 上年 are not taken for two periods.
_CHANGE = (
    r"(?:本(?:年|期|报告期)比上(?:年同期|年|期)|比上(?:年同期|年|期))?"
    r"(?:增减|变动)(?:比例|幅度|率)?(?:\s*[（(]\s*%\s*[)）])?"
)
_PERIOD = (
    r"(?P<year>(?:19|20)\d{2})\s*年(?:度|末|初)?(?:\s*\d{1,2}\s*月\s*\d{1,2}\s*日)?"
    r"|本报告期末?|上年同期|本期末?|上期末?|期末|期初|上年末|年初|本年末?|上年"
)
_COLUMN = re.compile(f"(?P<change>{_CHANGE})|(?P<period>{_PERIOD})")
_PERIOD_ONLY = re.compile(_PERIOD)
# Relative labels as years from the report's own year (a half-year report's 期初 is the
# previous year end, its 上年同期 the previous year's half).
_OFFSETS = {
    "本报告期": 0, "本报告期末": 0, "本期": 0, "本期末": 0, "期末": 0, "本年": 0, "本年末": 0,
    "上年同期": -1, "上期": -1, "上期末": -1, "期初": -1, "上年末": -1, "年初": -1, "上年": -1,
}  # fmt: skip
_CLAUSE = re.compile(r"[，,；;。]")
PERIODS = ("period_ok", "period_mismatch", "period_unknown")


def _year(match, report_year):
    if match.group("year"):
        return int(match.group("year"))
    return None if report_year is None else report_year + _OFFSETS[match.group(0)]


def header_columns(line):
    """The columns a header line names, in order: ("change", None) or ("period", match)."""
    return [
        ("change", None) if m.group("change") else ("period", m) for m in _COLUMN.finditer(line)
    ]


def claim_period(text, figure, report_year):
    """The year a claim gives its figure: the nearest period before it, in its clause first."""
    clause = max((m.end() for m in _CLAUSE.finditer(text, 0, figure.start)), default=0)
    found = list(_PERIOD_ONLY.finditer(text, clause, figure.start)) or list(
        _PERIOD_ONLY.finditer(text, 0, figure.start)
    )
    return _year(found[-1], report_year) if found else None


def _column_periods(figure, quote, report_year):
    """(years the cited rows put this figure under, the first reason none was found)."""
    lines, years, reason = _compact(quote).split("\n"), set(), "line_not_found"
    for n, line in enumerate(lines):
        row = figures(line)
        hits = [i for i, f in enumerate(row) if classify(figure, [f.value]) != "missing"]
        if not hits:
            continue
        reason = "no_header"
        for above in range(n - 1, max(-1, n - 40), -1):
            columns = header_columns(lines[above])
            if len(columns) < 2:
                continue
            if len(columns) != len(row):
                reason = "count_differs"
                break
            kind, match = columns[hits[0]]
            if kind == "change":
                reason = "change_column"
            elif _year(match, report_year) is None:
                reason = "no_report_year"
            else:
                years.add(_year(match, report_year))
            break
    return years, reason


def period_check(text, figure, quotes, report_year):
    """(period_ok | period_mismatch | period_unknown, reason) for one money or count figure."""
    claimed = claim_period(text, figure, report_year)
    if claimed is None:
        return "period_unknown", "no_claim_period"
    years, reasons = set(), []
    for quote in quotes:
        found, reason = _column_periods(figure, quote, report_year)
        years |= found
        reasons.append(reason)
    if len(years) > 1:
        return "period_unknown", "ambiguous"
    if not years:
        return "period_unknown", next((r for r in reasons if r != "line_not_found"), reasons[0])
    return ("period_ok" if years == {claimed} else "period_mismatch"), None


def check_periods(claims):
    """Per claim, [(figure text, label, reason)] for its money and count figures that the
    cited text gives. ``claims`` is a list of (claim text, cited quotes, report year or None);
    percentages are changes, not values of a period, and are left out."""
    results = []
    for text, quotes, report_year in claims:
        values = _source_values(quotes)
        results.append(
            [
                (figure.text, *period_check(text, figure, quotes, report_year))
                for figure in figures(text)
                if figure.unit not in ("%", "个百分点") and classify(figure, values) != "missing"
            ]
        )
    return results


# Step 5 (#29): whether a cited money figure is the group's (合并) or the parent company's
# (母公司), read off the statement title above its row.
# The 主要会计数据 (key figures) section of an annual or half-year report states the
# consolidated figures, so its title counts as 合并 (11-01: most cited figures sit there).
_STATEMENT = re.compile(
    r"(合并|母公司)(?:资产负债表|利润表|现金流量表|(?:所有者|股东)权益变动表)|(主要会计数据)"
)
# 归属于母公司股东的净利润 is a consolidated figure: that 母公司 names no scope.
_OWNERS = re.compile(r"归属于母公司(?:普通股)?(?:股东|所有者)")
_CLAIM_SCOPE = re.compile(r"合并|母公司")
_SCOPE = {"合并": "consolidated", "母公司": "parent"}
# A comma between two digits is a thousands separator (3,038,343,230.98), not a clause break.
_SCOPE_CLAUSE = re.compile(r"[，；;。]|(?<!\d),|,(?!\d)")
SCOPES = ("scope_ok", "scope_mismatch", "scope_unknown")


def claim_scope(text, figure):
    """consolidated, parent, mixed or None: what the figure's clause (else the claim) says.

    ``mixed`` when the place that decides names both, as a claim that sets the two apart
    does. 归属于母公司股东 does not count as 母公司.
    """
    # Same-length blanks keep the figure's offsets.
    cleaned = _OWNERS.sub(lambda m: "＃" * len(m.group(0)), text)
    starts = [0, *(m.end() for m in _SCOPE_CLAUSE.finditer(cleaned))]
    clause = max(s for s in starts if s <= figure.start)
    after = figure.start + len(figure.text)
    end = next((m.start() for m in _SCOPE_CLAUSE.finditer(cleaned, after)), len(cleaned))
    for span in ((clause, end), (0, len(cleaned))):
        found = {_SCOPE[m.group(0)] for m in _CLAIM_SCOPE.finditer(cleaned, *span)}
        if found:
            return found.pop() if len(found) == 1 else "mixed"
    return None


def _cited_scopes(figure, quote):
    """Scopes of the statements whose rows give this figure in one quote (nearest title above)."""
    lines, scopes = _compact(quote).split("\n"), set()
    for n, line in enumerate(lines):
        if not any(classify(figure, [f.value]) != "missing" for f in figures(line)):
            continue
        for above in range(n, -1, -1):
            titles = list(_STATEMENT.finditer(lines[above]))
            if titles:
                # The key-figures section of a periodic report gives the group's figures.
                last = titles[-1]
                scopes.add("consolidated" if last.group(2) else _SCOPE[last.group(1)])
                break
    return scopes


def scope_check(text, figure, quotes):
    """(scope_ok | scope_mismatch | scope_unknown, reason) for one cited money figure.

    A claim that does not say whose figure it is reads as the group's: under it a
    consolidated statement is ``scope_ok`` and a parent-company one ``scope_mismatch``.
    """
    cited = set()
    for quote in quotes:
        cited |= _cited_scopes(figure, quote)
    if len(cited) != 1:
        return "scope_unknown", "ambiguous" if cited else "no_statement"
    (source,) = cited
    claimed = claim_scope(text, figure)
    if claimed == "mixed":
        return "scope_unknown", "mixed_claim"
    if claimed is None:
        return ("scope_ok" if source == "consolidated" else "scope_mismatch"), "unstated"
    return ("scope_ok" if claimed == source else "scope_mismatch"), None


def check_scopes(claims):
    """Per claim, [(figure text, label, reason)] for its money figures that the cited text
    gives. ``claims`` is a list of (claim text, cited quotes), as for ``check_units``."""
    results = []
    for text, quotes in claims:
        values = _source_values(quotes)
        results.append(
            [
                (figure.text, *scope_check(text, figure, quotes))
                for figure in figures(text)
                if figure.unit in MONEY and classify(figure, values) != "missing"
            ]
        )
    return results


def cited_report_year(citations):
    """The report year of the cited filings when they all state the same one, else None.

    Read from each citation's record metadata (``doc_report_year``, #36); citations of two
    years' filings give no single year to resolve 本期 or 上年同期 against.
    """
    years = {(c.get("metadata") or {}).get("doc_report_year") for c in citations}
    (year,) = years if len(years) == 1 else (None,)
    return year if type(year) is int else None


_PER_SHARE = re.compile(r"\s*/\s*股")


def _per_share(text, figure):
    """16.14元/股 is an amount per share; a table's 单位 line does not apply to it."""
    return bool(_PER_SHARE.match(text, figure.start + len(figure.text)))


def _compared_periods(text, figure):
    """Whether the figure's clause names two or more periods: a comparison, not one period.

    "2025年…较2024年增加0.249元（1.546−1.297）": the nearest period before 1.546 is 2024,
    but the clause compares the two years, so it gives no single period for the figure.
    """
    start = max((m.end() for m in _CLAUSE.finditer(text, 0, figure.start)), default=0)
    end = next((m.start() for m in _CLAUSE.finditer(text, figure.start)), len(text))
    named = {m.group("year") or m.group(0) for m in _PERIOD_ONLY.finditer(text, start, end)}
    return len(named) > 1


def mark_mismatches(claims):
    """List on each answer claim the cited figures whose unit, period or scope does not match.

    Steps 3-5 of #29 at answer time, like A7's ``unsupported_figures``: a figure the cited
    text gives whose cited table is in another unit (``unit``), whose table column is another
    period than the claim says (``period``; the report year comes from the citations' record
    metadata), or whose statement is the other one of 合并 and 母公司 (``scope``; ``reason``
    ``unstated`` when the claim does not say and so reads as the group's) goes into the
    claim's ``figure_mismatches``. Unknowns are not listed and the claim itself stays.

    What the reader is shown must hold, so answer time is stricter than the measurement
    (whose counts stay as reported): amounts per share (元/股) are not unit- or
    scope-checked, and a figure whose clause compares periods is not period-checked.
    Returns how many were listed.
    """
    pairs = [(c["text"], [x["supporting_quote"] for x in c["citations"]]) for c in claims]
    dated = [
        (text, quotes, cited_report_year(c["citations"]))
        for (text, quotes), c in zip(pairs, claims, strict=True)
    ]
    listed = 0
    for claim, units, periods, scopes in zip(
        claims, check_units(pairs), check_periods(dated), check_scopes(pairs), strict=True
    ):
        text_of = claim["text"]
        written = figures(text_of)
        per_share = {f.text for f in written if _per_share(text_of, f)}
        compared = {f.text for f in written if _compared_periods(text_of, f)}
        found = [
            dict(figure=text, check="unit")
            for text, label in units
            if label == "unit_mismatch" and text not in per_share
        ]
        found += [
            dict(figure=text, check="period")
            for text, label, _ in periods
            if label == "period_mismatch" and text not in per_share | compared
        ]
        found += [
            dict(figure=text, check="scope", **({"reason": reason} if reason else {}))
            for text, label, reason in scopes
            if label == "scope_mismatch" and text not in per_share
        ]
        if found:
            claim["figure_mismatches"] = found[:20]
            listed += len(found[:20])
    return listed
