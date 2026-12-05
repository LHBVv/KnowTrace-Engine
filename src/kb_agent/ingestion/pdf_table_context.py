"""Literal nearby context and conservative logical links for physical PDF tables.

Context selection and header detection are heuristics, never human confirmation.
Source values, page numbers and bounding boxes remain attached to every label.
Links add identity only; they never move, renumber or copy numeric source cells.
"""

import re
from copy import deepcopy

_NEARBY_HEIGHT = 100
NEARBY_HEIGHT = _NEARBY_HEIGHT  # points above a table read for its caption
_TITLE = re.compile(
    r"表|分部|财务|financial|balance\s+sheet|income\s+statement|cash\s+flow|statement",
    re.IGNORECASE,
)
_UNIT = re.compile(
    r"(?:金额单位|单位|units?)\s*[:：]\s*(.+?)"
    r"(?=\s*(?:[；;]|(?:币种|报告期|会计期间|期间|currency|reporting\s+period)\s*[:：])|$)",
    re.IGNORECASE,
)
_PERIOD = re.compile(
    r"(?:报告期|会计期间|期间|reporting\s+period|accounting\s+period)\s*[:：]\s*(.+?)"
    r"(?=\s*(?:[；;]|(?:金额单位|单位|币种|units?|currency)\s*[:：])|$)",
    re.IGNORECASE,
)
_DATE = re.compile(
    r"(?:19|20|21)\d{2}\s*年(?:\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?)?"
    r"(?:\s*[-—–至]\s*(?:(?:19|20|21)\d{2}\s*年)?\s*\d{1,2}\s*月"
    r"(?:\s*\d{1,2}\s*日)?)?(?:年度|度|末|初)?"
)
_SCOPE = re.compile(r"合并|母公司|consolidated|parent\s+company", re.IGNORECASE)
# Without an explicit "期间：" label a nearby date is only a guess at the table's period, so
# it is taken from a caption alone: a short line that is no sentence, holds no other figure
# and is either the date by itself or a table title ("2026年6月30日", "九、2025年分季度主要
# 财务数据"). Never from narrative ("在 2025 年已实现……，"), a row of another table ("2031年及
# 以后 3,285,295"), a document number or a stray cell fragment ("2023年限制性"), and never
# when the column headers already name periods (本报告期/上年同期, 期末/期初, years): one
# period for the whole table would be wrong for some of its columns (#84).
_SENTENCE = re.compile(r"[，。；]")
_HEADER_PERIOD = re.compile(
    r"本报告期|上年同期|本期|上期|本年|上年|期末|期初|年初|年末|(?:19|20|21)\d{2}\s*年"
)
MAX_PERIOD_CAPTION = 40
_CONTINUED = re.compile(
    r"[（(\[]\s*(?:续表|续页|续|continued)\s*[）)\]]"
    r"|(?:^|[\s：:])(?:续表|续页|continued)(?=$|[\s：:])|^续$",
    re.IGNORECASE,
)
_NUMERIC = re.compile(r"[+＋\-−－]?(?:\d[\d,，]*)(?:\.\d+)?[%％]?|[（(]\d[\d,，]*(?:\.\d+)?[）)]")
_YEAR = re.compile(r"(?:19|20|21)\d{2}(?:年(?:度|末|初)?)?")
_HEADER_LABEL = re.compile(r"^(?:项目|科目|分类|指标|item|description|category)$", re.IGNORECASE)
_MISSING_VALUES = {"—", "-", "–", "－", "/", "不适用", "n/a", "未披露"}


def _normalized(value):
    return re.sub(r"\s+", "", value).casefold()


def _title_key(value):
    return _normalized(_CONTINUED.sub("", value).strip(" ：:，,。.;；"))


def _unknown():
    return dict(value="", status="unknown", page=None, bbox=None)


def _observed(value, page, bbox):
    return dict(value=value.strip(), status="observed", page=page, bbox=list(bbox))


def _nearby_lines(page, table):
    """Read bounded text above this table, stopping at a preceding table rule."""
    from pdfplumber.utils import extract_words

    x0, top, x1, _ = table["bbox"]
    lower = max(0, top - _NEARBY_HEIGHT)
    for edge in page.edges:
        edge_top = edge.get("top", 0)
        if (
            edge.get("orientation") == "h"
            and lower < edge_top < top - 1
            and min(x1, edge.get("x1", 0)) - max(x0, edge.get("x0", 0)) >= (x1 - x0) * 0.6
        ):
            lower = max(lower, edge_top)
    words = extract_words(
        [
            character
            for character in page.chars
            if character["top"] >= lower
            and character["bottom"] <= top + 1
            and character["x1"] >= x0 - 12
            and character["x0"] <= x1 + 12
        ]
    )
    groups = []
    for word in sorted(words, key=lambda item: (item["top"], item["x0"])):
        if not groups or abs(word["top"] - groups[-1][0]["top"]) > 3:
            groups.append([word])
        else:
            groups[-1].append(word)
    return [
        dict(
            text=" ".join(word["text"] for word in sorted(group, key=lambda item: item["x0"])),
            bbox=[
                min(word["x0"] for word in group),
                min(word["top"] for word in group),
                max(word["x1"] for word in group),
                max(word["bottom"] for word in group),
            ],
        )
        for group in groups
    ]


def _row_cells(table, row):
    identities = list(
        dict.fromkeys(identity for identity in table["grid"][row - 1] if identity is not None)
    )
    return [table["cells"][identity] for identity in identities]


def _numeric(value):
    return _NUMERIC.fullmatch(re.sub(r"\s+", "", value)) is not None


def _headers(table):
    candidates = []
    found_data = False
    for row in range(1, min(table["rows"], 8) + 1):
        cells = [cell for cell in _row_cells(table, row) if cell["text"].strip()]
        if not cells:
            continue
        values = [cell["text"].strip() for cell in cells]
        numeric = [value for value in values if _numeric(value)]
        year_header = (
            len(numeric) >= 1
            and all(_YEAR.fullmatch(_normalized(value)) is not None for value in numeric)
            and any(_HEADER_LABEL.fullmatch(_normalized(value)) is not None for value in values)
        )
        missing_data = (
            len(values) >= 2
            and _HEADER_LABEL.fullmatch(_normalized(values[0])) is None
            and any(_normalized(value) in _MISSING_VALUES for value in values[1:])
        )
        if (numeric and not year_header) or missing_data:
            found_data = True
            break
        candidates.append(row)
    if not found_data:
        return [], {}, "unknown"
    headers = {}
    for column in range(1, table["columns"] + 1):
        entries, seen = [], set()
        for row in candidates:
            identity = table["grid"][row - 1][column - 1]
            if identity is None or identity in seen:
                continue
            seen.add(identity)
            cell = table["cells"][identity]
            if cell["text"].strip():
                entries.append(
                    dict(
                        text=cell["text"],
                        page=table["page"],
                        row=cell["row"],
                        column=cell["column"],
                        row_span=cell["row_span"],
                        column_span=cell["column_span"],
                        bbox=list(cell["bbox"]),
                    )
                )
        headers[str(column)] = entries
    return candidates, headers, "heuristic" if candidates else "unknown"


def _caption_date(text, date):
    """True when the date stands alone or in a table title, not in a sentence or a fragment."""
    rest = text[: date.start()] + text[date.end() :]
    return (
        not _SENTENCE.search(text)
        and not any(character.isdigit() for character in rest)
        and len("".join(text.split())) <= MAX_PERIOD_CAPTION
        and (not any(character.isalpha() for character in rest) or _TITLE.search(text) is not None)
    )


def annotate_table(page, table):
    """Add exact-source context candidates without modifying the geometry."""
    return annotate_with_lines(table, _nearby_lines(page, table), page.width, page.height)


def annotate_with_lines(table, lines, width, height):
    """``annotate_table`` over given lines above the table ({text, bbox} in page points,
    top to bottom): the text layer's for a digital table, OCR rows for a scanned one (#89)."""
    result = deepcopy(table)
    result.update(
        title=_unknown(),
        unit=_unknown(),
        period=_unknown(),
        scope=_unknown(),
        page_width=width,
        page_height=height,
        continuation_hint=False,
    )
    result["header_rows"], result["column_headers"], result["header_status"] = _headers(table)
    header_text = " ".join(
        item["text"] for items in result["column_headers"].values() for item in items
    )
    header_periods = _HEADER_PERIOD.search(header_text) is not None
    for line in lines:
        text, bbox = line["text"], line["bbox"]
        if _CONTINUED.search(text) and len(text) <= 120:
            result["continuation_hint"] = True
        unit, period = _UNIT.search(text), _PERIOD.search(text)
        if unit:
            result["unit"] = _observed(unit.group(1), table["page"], bbox)
        if period:
            result["period"] = _observed(period.group(1), table["page"], bbox)
        first_label = min((match.start() for match in (unit, period) if match), default=len(text))
        caption = text[:first_label].strip(" ：:，,；;")
        if len(caption) <= 120 and _TITLE.search(caption) and _title_key(caption):
            result["title"] = _observed(caption, table["page"], bbox)
        if not period and not result["period"]["value"] and not header_periods:
            date = _DATE.search(text)
            if date and _caption_date(text, date):
                result["period"] = _observed(date.group(), table["page"], bbox)
    title = result["title"]
    if title["value"]:
        scopes = list(dict.fromkeys(match.group() for match in _SCOPE.finditer(title["value"])))
        if len(scopes) == 1:
            result["scope"] = _observed(scopes[0], title["page"], title["bbox"])
    return result


def _header_signature(table):
    return tuple(
        tuple(_normalized(entry["text"]) for entry in table["column_headers"].get(str(column), []))
        for column in range(1, table["columns"] + 1)
    )


def _same_geometry(previous, current):
    if previous["columns"] != current["columns"]:
        return False
    if abs(previous["page_width"] - current["page_width"]) > 3:
        return False
    return all(
        abs(left - right) <= 3
        for left, right in zip(previous["x_edges"], current["x_edges"], strict=True)
    )


def _can_link(previous, current):
    if current["page"] != previous["page"] + 1 or not _same_geometry(previous, current):
        return False
    if (
        previous["bbox"][3] < previous["page_height"] * 0.75
        or current["bbox"][1] > current["page_height"] * 0.3
    ):
        return False
    old_title, new_title = (
        _title_key(previous["title"]["value"]),
        _title_key(current["title"]["value"]),
    )
    if old_title and new_title and old_title != new_title:
        return False
    if not current["continuation_hint"] and not (old_title and new_title == old_title):
        return False
    for key in ("unit", "period", "scope"):
        old, new = previous[key]["value"], current[key]["value"]
        if old and new and _normalized(old) != _normalized(new):
            return False
    old_header, new_header = _header_signature(previous), _header_signature(current)
    if not any(old_header):
        return False
    if current["header_rows"]:
        return old_header == new_header
    return current["continuation_hint"]


def iter_linked_tables(tables):
    """Link ordered tables lazily; table_pages initially contains this page only.

    A caller that stops at a resource budget must finalize group pages using
    only the tables it actually retained, never unconsumed continuation pages.
    """
    next_identity = 1
    previous = None
    for source in tables:
        table = deepcopy(source)
        if previous is not None and _can_link(previous, table):
            table["logical_id"] = previous["logical_id"]
            table["continued_from"] = dict(page=previous["page"], number=previous["number"])
            for key in ("title", "unit", "period", "scope"):
                if not table[key]["value"] and previous[key]["value"]:
                    table[key] = deepcopy(previous[key])
                    table[key]["status"] = "inherited"
            if not table["header_rows"]:
                table["column_headers"] = deepcopy(previous["column_headers"])
                table["header_status"] = "inherited"
        else:
            table["logical_id"] = f"table-{next_identity:04d}"
            table["continued_from"] = None
            next_identity += 1
        table["table_pages"] = [table["page"]]
        yield table
        previous = table


def link_tables(tables):
    """Assign shared logical identity only to conservative cross-page matches."""
    result = list(
        iter_linked_tables(sorted(tables, key=lambda table: (table["page"], table["number"])))
    )
    groups = {}
    for table in result:
        groups.setdefault(table["logical_id"], set()).add(table["page"])
    for table in result:
        table["table_pages"] = sorted(groups[table["logical_id"]])
    return result
