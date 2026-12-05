"""Tables on pages read by OCR (#89): where they are, their rows and columns, and a check.

RapidLayout finds table regions on a page image with the CDLA layout model its wheel
ships; RapidTable reads each region's rows and columns with SLANet-plus, a model file kept
locally and checked by hash (nothing is downloaded at run time), and places the page's own
OCR lines into the cells it predicts. Both come with the optional ``ocr`` extra and are
only imported when an engine is created.

A predicted structure can look complete and still be wrong: on a 48-row balance sheet
the lower half drifted one row, so a row name stood with the figures of the row above
(11/02 trial, 7% of label-figure pairs under a wrong label, all real figures of the page,
so the number check cannot catch them). ``misaligned`` therefore names the rows where a
figure's OCR line does not lie on the row name's own horizontal band of the image, or that
cannot be checked; the parser keeps every other row and drops those (their text stays in
the page's OCR text). On the 24 simulated scan pages this took the label-figure pairs under
a wrong label from 7.0% to 1.6%, most of the rest being names split over two rows rather
than figures under another name, and kept 82.7% of the digital tables' pairs.
"""

import hashlib
import importlib
import importlib.metadata
import re
import threading
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

# Appended to the OCR engine's part of the parser fingerprint while tables are read. Bump
# the trailing version whenever a package, a model, the region margin or the check change.
FINGERPRINTS = {"rapidtable": "tables-rapidlayout1.2.1-cdla-rapidtable3.0.2-slanetplus-v1"}
# The same engines on pages with a text layer (#89 step 2): appended to the parser
# fingerprint while borderless tables are looked for there.
LAYOUT_FINGERPRINTS = {
    "rapidtable": "layout-tables-rapidlayout1.2.1-cdla-rapidtable3.0.2-slanetplus-v1"
}
RELEASES = {"rapid-layout": "1.2.1", "rapid-table": "3.0.2"}
LAYOUT_MODEL = "layout_cdla.onnx"  # in the rapid-layout 1.2.1 wheel
LAYOUT_SHA256 = "25b1f27ec56aa932a48f30cbd6293c358a156280f4b20b0a973bab210c39f62c"
TABLE_SHA256 = "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b"
LAYOUT_SCORE = 0.5
# Pixels around a detected region, so a border line or an edge character is not cut off.
MARGIN = 10
# A figure: digits with separators, a decimal part or a percent sign, at least 3 characters.
FIGURE = re.compile(r"[-−(（]?\d[\d,]*(?:\.\d+)?[%％]?[)）]?")


class TablesUnavailable(RuntimeError):
    """Table reading cannot run in this process; ``reason`` says which part failed."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Cell:
    row: int  # 1-based, like the digital table grid
    column: int
    row_span: int
    column_span: int
    box: tuple[float, float, float, float]  # x0, top, x1, bottom in page image pixels
    text: str


@dataclass(frozen=True)
class ImageTable:
    box: tuple[float, float, float, float]  # the detected region in page image pixels
    rows: int
    columns: int
    cells: tuple[Cell, ...]


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class _Cells(HTMLParser):
    """The text of each <td> of RapidTable's HTML, in document order."""

    def __init__(self):
        super().__init__()
        self.texts, self._current = [], None

    def handle_starttag(self, tag, attrs):
        if tag == "td":
            self._current = []

    def handle_endtag(self, tag):
        if tag == "td" and self._current is not None:
            self.texts.append("".join(self._current).strip())
            self._current = None

    def handle_data(self, data):
        if self._current is not None:
            self._current.append(data)


def cells_from(html, logic_points, cell_boxes, offset=(0.0, 0.0)):
    """Cells from one RapidTable result: the HTML's cell texts, the logic points (first and
    last row, first and last column, 0-based) and cell polygons in the same order; boxes
    move by ``offset`` from the crop to the page image. None when the three disagree."""
    parser = _Cells()
    parser.feed(html)
    if not len(parser.texts) == len(logic_points) == len(cell_boxes) or not parser.texts:
        return None
    cells = []
    for text, points, polygon in zip(parser.texts, logic_points, cell_boxes, strict=True):
        first_row, last_row, first_column, last_column = (int(value) for value in points)
        if first_row < 0 or first_column < 0 or last_row < first_row or last_column < first_column:
            return None
        xs = [float(value) + offset[0] for value in polygon[0::2]]
        ys = [float(value) + offset[1] for value in polygon[1::2]]
        cells.append(
            Cell(
                row=first_row + 1,
                column=first_column + 1,
                row_span=last_row - first_row + 1,
                column_span=last_column - first_column + 1,
                box=(min(xs), min(ys), max(xs), max(ys)),
                text=text,
            )
        )
    return cells


def _plain(text):
    return "".join(text.split())


def _span(line):
    ys = [y for _, y in line.box]
    return min(ys), max(ys)


def _lines_of(text, lines):
    """The OCR lines a cell's text was built from: RapidTable places whole lines in cells."""
    wanted = _plain(text)
    return [line for line in lines if len(_plain(line.text)) >= 2 and _plain(line.text) in wanted]


def _has_figure(text):
    return any(len(token) >= 3 for token in FIGURE.findall(_plain(text)))


def _data_figure(text):
    """A figure a data table holds, with at least three digits ("1,234", "5.23%"); not a
    list number such as "(2)." or a check box line, which layout also takes for tables."""
    return any(sum(ch.isdigit() for ch in token) >= 3 for token in FIGURE.findall(_plain(text)))


def _pairs(table, figure=_has_figure):
    """(row, name cell, figure cells) of each row that pairs a name with figures."""
    for row in range(1, table.rows + 1):
        cells = sorted((c for c in table.cells if c.row == row), key=lambda c: c.column)
        name = next((c for c in cells if any(ch.isalpha() for ch in c.text)), None)
        others = [c for c in cells if c is not name and figure(c.text)]
        if name is not None and others and name.row_span == 1:
            yield row, name, others


def paired_rows(table):
    """How many rows pair a name with data figures: a data table has several, a heading
    or a numbered check-box list none (11/02: "(2). 重要合营企业……" passed as a table)."""
    return sum(1 for _ in _pairs(table, _data_figure))


def misaligned(table, lines):
    """Rows (1-based) that pair a name with figures where a figure is not on the name's band.

    The name is the row's first cell holding a letter, in one row only; its band runs from
    the top of its highest OCR line to the bottom of its lowest (a name wrapped over two
    lines spans both). Every OCR line of the row's other cells that holds a figure must have
    its vertical centre inside that band: a cell can hold two rows' figures ("465.43%" over
    "6.83%"), and each line is checked on its own. A row whose name or figures match no OCR
    line cannot be checked and is named too. Rows without a name or without figures are
    not checked: they pair nothing."""
    bad = set()
    for row, name, others in _pairs(table):
        named = _lines_of(name.text, lines)
        if not named:
            bad.add(row)
            continue
        top = min(_span(line)[0] for line in named)
        bottom = max(_span(line)[1] for line in named)
        for cell in others:
            figures = [line for line in _lines_of(cell.text, lines) if _has_figure(line.text)]
            if not figures or any(not top <= sum(_span(line)) / 2 <= bottom for line in figures):
                bad.add(row)
                break
    return bad


class RapidTables:
    """RapidLayout (CDLA, from its wheel) and RapidTable (SLANet-plus, a local file) on the
    CPU; tables are read from a page image and that page's OCR lines."""

    def __init__(self, *, model_path, threads):
        for package, release in RELEASES.items():
            try:
                installed = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                raise TablesUnavailable("missing") from None
            if installed != release:
                raise TablesUnavailable("version")
        try:
            rapid_layout = importlib.import_module("rapid_layout")
            rapid_table = importlib.import_module("rapid_table")
        except ImportError:
            raise TablesUnavailable("missing") from None
        if rapid_layout.__file__ is None or model_path is None:
            raise TablesUnavailable("models")
        layout_model = Path(rapid_layout.__file__).resolve().parent / "models" / LAYOUT_MODEL
        table_model = Path(model_path)
        if not layout_model.is_file() or not table_model.is_file():
            raise TablesUnavailable("models")
        if _sha256(layout_model) != LAYOUT_SHA256 or _sha256(table_model) != TABLE_SHA256:
            raise TablesUnavailable("models")
        engine = dict(
            intra_op_num_threads=threads,
            inter_op_num_threads=1,
            use_cuda=False,
            use_dml=False,
            use_cann=False,
        )
        try:
            self._layout = rapid_layout.RapidLayout(
                model_type="pp_layout_cdla",
                model_dir_or_path=str(layout_model),
                conf_thresh=LAYOUT_SCORE,
                engine_cfg=engine,
            )
            self._table = rapid_table.RapidTable(
                rapid_table.RapidTableInput(
                    model_type=rapid_table.ModelType.SLANETPLUS,
                    model_dir_or_path=str(table_model),
                    engine_cfg=engine,
                    use_ocr=False,  # never start its own OCR engine
                )
            )
        except MemoryError:
            raise
        except Exception:
            raise TablesUnavailable("start") from None
        # rapid-table 3.0.2 places OCR lines into cells only with use_ocr on; every call
        # passes the page's own lines, so its OCR engine (never created) is never asked.
        self._table.cfg.use_ocr = True
        self._lock = threading.Lock()

    def read(self, image, lines):
        """The tables RapidLayout finds on ``image``, top to bottom, with ``lines`` (the
        page's OCR lines in the same pixels) placed in their cells; a region holding no line
        is skipped. ``inside_lines`` gives each table's lines for ``misaligned``."""
        # numpy comes with the ocr extra; CI's type check runs without it.
        numpy = importlib.import_module("numpy")

        with self._lock:
            found = self._layout(image)
            boxes = [] if found.boxes is None else list(found.boxes)
            names = [] if found.class_names is None else list(found.class_names)
            regions = [
                tuple(float(value) for value in box)
                for box, name in zip(boxes, names, strict=True)
                if name == "table"
            ]
            tables = []
            for x0, top, x1, bottom in sorted(regions, key=lambda box: (box[1], box[0])):
                left = max(0.0, x0 - MARGIN)
                upper = max(0.0, top - MARGIN)
                right = min(float(image.width), x1 + MARGIN)
                lower = min(float(image.height), bottom + MARGIN)
                inside = [
                    line
                    for line in lines
                    if left <= sum(x for x, _ in line.box) / 4 <= right
                    and upper <= sum(y for _, y in line.box) / 4 <= lower
                ]
                if not inside:
                    continue
                boxes = numpy.array(
                    [[(x - left, y - upper) for x, y in line.box] for line in inside]
                )
                result = self._table(
                    image.crop((left, upper, right, lower)),
                    ocr_results=[
                        (
                            boxes,
                            tuple(line.text for line in inside),
                            tuple(line.confidence for line in inside),
                        )
                    ],
                )
                if not result.pred_htmls:
                    continue
                cells = cells_from(
                    result.pred_htmls[0],
                    result.logic_points[0],
                    result.cell_bboxes[0],
                    offset=(left, upper),
                )
                if not cells:
                    continue
                tables.append(
                    ImageTable(
                        box=(x0, top, x1, bottom),
                        rows=max(c.row + c.row_span - 1 for c in cells),
                        columns=max(c.column + c.column_span - 1 for c in cells),
                        cells=tuple(cells),
                    )
                )
            return tables


def inside_lines(lines, tables):
    """For each table, the OCR lines whose centre lies in its region (for ``misaligned``)."""
    result = []
    for table in tables:
        x0, top, x1, bottom = table.box
        result.append(
            [
                line
                for line in lines
                if x0 - MARGIN <= sum(x for x, _ in line.box) / 4 <= x1 + MARGIN
                and top - MARGIN <= sum(y for _, y in line.box) / 4 <= bottom + MARGIN
            ]
        )
    return result


ENGINES = {"rapidtable": RapidTables}
_started: dict[tuple[str, str, int], RapidTables] = {}
_starting = threading.Lock()


def engine(name, *, model_path, threads):
    """This process's table engine of that name, model and thread count, started once."""
    if name not in ENGINES:
        raise TablesUnavailable("unknown")
    with _starting:
        key = (name, str(model_path), threads)
        if key not in _started:
            _started[key] = ENGINES[name](model_path=model_path, threads=threads)
        return _started[key]
