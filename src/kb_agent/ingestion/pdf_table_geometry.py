"""Bounded physical PDF cell grids; no units, headers or business values inferred.

Coordinates use pdfplumber's page space: x from the left, y from the top.
Merged cells occur once in ``cells``; every covered ``grid`` slot references
that origin, so clients can expand labels without copying numeric evidence.
"""

import math
import re
from bisect import bisect_right
from collections import Counter

from pdfplumber.table import (
    Table,
    TableFinder,
    TableSettings,
    cells_to_tables,
    edges_to_intersections,
    intersections_to_cells,
)

from kb_agent.ingestion.load_documents import DocumentLoadError

MAX_PAGE_CHARACTERS = 100_000
# Raw vector fragments may include thousands of sub-point rectangle edges
# which the upstream finder filters/joins. Bound them separately from actual
# table detection work, without discarding or rewriting the source geometry.
MAX_RAW_PAGE_EDGES = 50_000
MAX_PAGE_EDGES = 5_000
MAX_INTERSECTION_PAIRS = 100_000
MAX_PAGE_INTERSECTIONS = 5_000
MAX_PAGE_CANDIDATE_CELLS = 10_000
MAX_PAGE_WORDS = 10_000
MAX_TABLES_PER_PAGE = 32
MAX_TABLE_CELLS = 10_000
MAX_GRID_CELLS = 20_000
MAX_ROWS = 2_000
MAX_COLUMNS = 100

_NUMBER = re.compile(
    r"^[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[%％]?$"
    r"|^[（(](?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[)）]$"
)
_HEADER = re.compile(
    r"年度|半年|季度|本期|上期|期末|期初|项目|金额|营业|利润|资产|负债|现金|费用|研发|单位"
    r"|\b(?:year|period|revenue|amount|profit|assets|liabilities|cash|unit)\b",
    re.IGNORECASE,
)


def _invalid():
    return DocumentLoadError("PDF 表格几何结构无效", code="pdf_structure_error")


def _limit():
    return DocumentLoadError("PDF 表格解析超过资源上限", code="file_size_limit")


def _coordinate(value):
    if type(value) not in {int, float} or not math.isfinite(value):
        raise _invalid()
    return float(value)


def _box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise _invalid()
    x0, top, x1, bottom = map(_coordinate, value)
    if x0 >= x1 or top >= bottom:
        raise _invalid()
    return (x0, top, x1, bottom)


def _bounded_page(page):
    if len(page.chars) > MAX_PAGE_CHARACTERS or len(page.edges) > MAX_RAW_PAGE_EDGES:
        raise _limit()


def _bounded_edges(edges):
    axes = Counter(edge["orientation"] for edge in edges)
    if len(edges) > MAX_PAGE_EDGES or axes["h"] * axes["v"] > MAX_INTERSECTION_PAIRS:
        raise _limit()


class _BoundedTableFinder(TableFinder):
    """Use upstream stages, inserting budgets before their expensive successors.

    The pinned pdfplumber stages and settings are unchanged: raw edges are
    filtered, snapped and joined by get_edges before intersection work. Text
    strategy's virtual edges pass through those same budgets.
    """

    def __init__(self, page, settings):
        self.page = page
        self.settings = TableSettings.resolve(settings)
        if (
            "text" in {self.settings.vertical_strategy, self.settings.horizontal_strategy}
            and len(page.extract_words(**self.settings.text_settings)) > MAX_PAGE_WORDS
        ):
            raise _limit()
        self.edges = self.get_edges()
        _bounded_edges(self.edges)
        self.intersections = edges_to_intersections(
            self.edges,
            self.settings.intersection_x_tolerance,
            self.settings.intersection_y_tolerance,
        )
        if len(self.intersections) > MAX_PAGE_INTERSECTIONS:
            raise _limit()
        self.cells = intersections_to_cells(self.intersections)
        if len(self.cells) > MAX_PAGE_CANDIDATE_CELLS:
            raise _limit()
        self.tables = [Table(page, cells) for cells in cells_to_tables(self.cells)]


def normalize_table(table, *, strategy):
    """Return a JSON-compatible origin-cell grid for one detected table.

    Empty physical cells have ``text=""``. True holes have a null grid slot.
    Distinct overlapping cell boxes fail rather than silently assigning a
    character to the wrong row/column. No semantic merged-cell filling occurs.
    """
    from pdfplumber.utils import extract_text

    if strategy not in {"lines", "text"}:
        raise _invalid()
    page = table.page
    if type(page.page_number) is not int or page.page_number < 1:
        raise _invalid()
    if len(page.chars) > MAX_PAGE_CHARACTERS:
        raise _limit()
    raw_cells = table.cells
    if not raw_cells:
        raise _invalid()
    if len(raw_cells) > MAX_TABLE_CELLS:
        raise _limit()
    boxes = sorted((_box(cell) for cell in raw_cells), key=lambda box: (box[1], box[0]))
    if len(set(boxes)) != len(boxes):
        raise _invalid()
    page_box = _box(page.bbox)
    if any(
        box[0] < page_box[0] - 0.01
        or box[1] < page_box[1] - 0.01
        or box[2] > page_box[2] + 0.01
        or box[3] > page_box[3] + 0.01
        for box in boxes
    ):
        raise _invalid()
    xs = sorted({edge for box in boxes for edge in (box[0], box[2])})
    ys = sorted({edge for box in boxes for edge in (box[1], box[3])})
    rows, columns = len(ys) - 1, len(xs) - 1
    if rows > MAX_ROWS or columns > MAX_COLUMNS or rows * columns > MAX_GRID_CELLS:
        raise _limit()
    x_index, y_index = {x: i for i, x in enumerate(xs)}, {y: i for i, y in enumerate(ys)}
    grid = [[None] * columns for _ in range(rows)]
    cells = []
    for identity, box in enumerate(boxes):
        column, row = x_index[box[0]], y_index[box[1]]
        column_end, row_end = x_index[box[2]], y_index[box[3]]
        if strategy == "text" and (column_end - column != 1 or row_end - row != 1):
            # Text alignment supplies heuristic boundaries, not proof of a
            # physical merged region. Never advertise a guessed merged cell.
            raise _invalid()
        for current_row in range(row, row_end):
            for current_column in range(column, column_end):
                if grid[current_row][current_column] is not None:
                    raise _invalid()
                grid[current_row][current_column] = identity
        cells.append(
            dict(
                row=row + 1,
                column=column + 1,
                row_span=row_end - row,
                column_span=column_end - column,
                bbox=list(box),
                text="",
            )
        )

    characters = [[] for _ in cells]
    for char in page.chars:
        try:
            center_x = (_coordinate(char["x0"]) + _coordinate(char["x1"])) / 2
            center_y = (_coordinate(char["top"]) + _coordinate(char["bottom"])) / 2
        except (KeyError, TypeError):
            raise _invalid() from None
        column, row = bisect_right(xs, center_x) - 1, bisect_right(ys, center_y) - 1
        if 0 <= row < rows and 0 <= column < columns:
            identity = grid[row][column]
            if identity is not None:
                characters[identity].append(char)
    for cell, chars in zip(cells, characters, strict=True):
        cell["text"] = (extract_text(chars, x_tolerance=2, y_tolerance=3) or "").strip()
    return dict(
        page=page.page_number,
        number=0,
        strategy=strategy,
        bbox=[xs[0], ys[0], xs[-1], ys[-1]],
        x_edges=xs,
        y_edges=ys,
        rows=rows,
        columns=columns,
        cells=cells,
        grid=grid,
    )


def _overlap(first, second):
    return max(first[0], second[0]) < min(first[2], second[2]) and max(first[1], second[1]) < min(
        first[3], second[3]
    )


def _text_table(table):
    """Conservative numeric alignment plus header cue; not a proof of semantics."""
    if table["columns"] < 2:
        return False
    cells, grid = table["cells"], table["grid"]
    text = "\n".join(cell["text"] for cell in cells)
    if not _HEADER.search(text):
        return False
    for column in range(table["columns"]):
        values = [
            cells[row[column]]["text"]
            for row in grid
            if row[column] is not None and cells[row[column]]["text"]
        ]
        numbers = sum(bool(_NUMBER.fullmatch(value)) for value in values)
        if numbers >= 2 and numbers * 2 >= len(values):
            return True
    return False


def _text_regions(page, ruled):
    """Avoid a page-wide text candidate swallowing a separate ruled table.

    Try free vertical bands in page coordinates. Side-by-side tables that
    cannot be separated this way stay ordinary text rather than being combined
    with a different table merely because their words align.
    """
    if not ruled:
        return [page]
    x0, top, x1, bottom = page.bbox
    bands = []
    cursor = top
    for table in sorted(ruled, key=lambda candidate: candidate["bbox"][1]):
        table_top, table_bottom = table["bbox"][1], table["bbox"][3]
        if table_top - cursor >= 20:
            bands.append(page.crop((x0, cursor, x1, table_top)))
        cursor = max(cursor, table_bottom)
    if bottom - cursor >= 20:
        bands.append(page.crop((x0, cursor, x1, bottom)))
    return bands


def find_page_tables(page):
    """Find bounded ruled tables, then non-overlapping aligned-text candidates.

    Text candidates are explicitly heuristic. Their numerical columns and
    financial/period heading cues reduce prose false positives; failed
    candidates are left to the caller's ordinary page-text extraction.
    """
    _bounded_page(page)
    result = []
    for strategy in ("lines", "text"):
        regions = [page] if strategy == "lines" else _text_regions(page, result)
        detected_count = 0
        for region in regions:
            detected = _BoundedTableFinder(
                region,
                dict(
                    vertical_strategy=strategy,
                    horizontal_strategy=strategy,
                    min_words_vertical=3,
                    min_words_horizontal=1,
                    text_x_tolerance=2,
                    text_y_tolerance=3,
                ),
            ).tables
            detected_count += len(detected)
            if detected_count > MAX_TABLES_PER_PAGE:
                raise _limit()
            for candidate in detected:
                if strategy == "text" and any(
                    _overlap(candidate.bbox, previous["bbox"]) for previous in result
                ):
                    continue
                table = normalize_table(candidate, strategy=strategy)
                if strategy == "text" and not _text_table(table):
                    continue
                result.append(table)
                if len(result) > MAX_TABLES_PER_PAGE:
                    raise _limit()
    result.sort(key=lambda table: (table["bbox"][1], table["bbox"][0]))
    for number, table in enumerate(result, 1):
        table["number"] = number
    return result
