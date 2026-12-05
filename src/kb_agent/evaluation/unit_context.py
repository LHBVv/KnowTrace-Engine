"""Judge v4: the money unit of each evidence item, as the answer model could know it.

A table that says “单位：千元” gives its own unit, and #29's ``_cited_units`` finds it in a
quote. Some filings instead declare the unit once for the whole financial statements
section (“财务附注中报表的单位为：千元”, “除有特别说明外，均以人民币千元为单位表示”) and no
table repeats it, so a quote cut from page 130 shows no unit at all although every figure
on it is in 千元. A judge then rejects “803,964,958 千元” as unsupported, which the answer
model, having read the filing's own statement, was right to write.

This module gives each evidence item the judge sees a ``unit``: the quote's own unit line
first, else the latest section-wide declaration at or before the cited page of the same
filing. It changes what the judge is shown in evaluation only; the runtime number check
(#29) is untouched.
"""

import re
from pathlib import PurePosixPath

from kb_agent.evaluation.common import digest
from kb_agent.grounding.number_check import _cited_units

UNITS = "百万元|千元|万元|亿元|元"
DECLARATIONS = (
    # "财务报表及附注的单位为：千元" (BYD's half-year report, #91 trial 11-03) as well.
    re.compile(rf"报表(?:及其?附注)?的?单位为[:：]?(?:人民币)?({UNITS})"),
    re.compile(rf"以人民币({UNITS})为单位"),
    re.compile(rf"金额单位为?[:：]?人民币({UNITS})"),
)
PAGE = re.compile(r"第\s*(\d+)\s*页")


def declarations(snapshot):
    """Per document id, the (page, unit) of each section-wide unit declaration, in page order."""
    found = {}
    for document in snapshot["documents"]:
        rows = []
        for record in document["records"]:
            if record["location"] != f"第 {record['page']} 页":
                continue  # whole-page records only; a table row repeats its page's text
            text = re.sub(r"\s+", "", record["text"])
            for pattern in DECLARATIONS:
                rows += [(record["page"], m.group(1)) for m in pattern.finditer(text)]
        found[document["id"]] = sorted(set(rows))
    return found


def quote_unit(quote):
    """The one money unit the quote itself gives its figures, else None."""
    units = {unit for _, unit in _cited_units(quote) if unit is not None}
    return units.pop() if len(units) == 1 else None


def declared_unit(found, document_id, page):
    before = [unit for at, unit in found.get(document_id, []) if at <= page]
    return before[-1] if before else None


def unit_of(item, found):
    """(unit, where it came from) for one evidence item shown to the judge, or (None, None)."""
    own = quote_unit(item.get("text", ""))
    if own is not None:
        return own, "quote"
    source, location = item.get("source") or "", item.get("location") or ""
    page = PAGE.search(location)
    if not source or page is None:
        return None, None
    document_id = PurePosixPath(source.replace("\\", "/")).stem
    unit = declared_unit(found, document_id, int(page.group(1)))
    return (unit, "report") if unit is not None else (None, None)


def annotate(units, found):
    """Add ``unit`` (and ``unit_from``) to the evidence items of point and assertion units.

    Items with no unit are left as they are; each changed unit's material digest is
    recomputed. Returns the same list, changed in place.
    """
    for unit in units:
        material = unit["material"]
        items = material.get("cited") if unit["kind"] == "assertion" else None
        if unit["kind"] == "point":
            items = material.get("sent_evidence")
        changed = False
        for item in items or []:
            if not isinstance(item, dict):
                continue
            value, origin = unit_of(item, found)
            if value is not None:
                item.update(unit=value, unit_from=origin)
                changed = True
        if changed:
            unit["sha256"] = digest(material)
    return units
