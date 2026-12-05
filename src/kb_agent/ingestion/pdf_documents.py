"""PDF text plus physically located table rows, using only saved page content."""

import io
import json
import re
import threading
from collections import Counter

from kb_agent.ingestion import ocr, ocr_tables
from kb_agent.ingestion.load_documents import DocumentLoadError, LoadResult, _record
from kb_agent.ingestion.pdf_table_context import (
    NEARBY_HEIGHT,
    annotate_table,
    annotate_with_lines,
    iter_linked_tables,
)
from kb_agent.ingestion.pdf_table_geometry import find_page_tables

MAX_TABLE_ROWS = 50_000
MAX_TABLE_TEXT = 20_000_000
MAX_DOCUMENT_GRID = 500_000
MAX_DOCUMENT_CELLS = 250_000
# A detected header this long is body text (criteria paragraphs in a text table), not a
# column label; it stays in pdf_table_context but is not repeated in every row's prefix.
MAX_HEADER_TEXT = 40
# Every chunk of a row repeats its prefix, and make_chunks needs 32 of a chunk's 350 tokens
# for row text; even at one token per character this stays under that 318-token limit.
MAX_PREFIX_TEXT = 300
# The running header that heads most pages names the company and the report. Rows repeat
# it because a row read alone otherwise cannot say whose figures it holds; longer lines
# are body text, not a header.
MAX_HEADING_TEXT = 60
# pypdf turns a font's codes into text only through the font's /ToUnicode CMap. A Type0
# font with an Identity encoding and no /ToUnicode leaves it raw glyph ids, which it prints
# as unrelated characters; pdfminer (under pdfplumber) maps them through the font's
# CIDSystemInfo instead, for the orderings it ships a table for. Pages using such a font
# take pdfplumber's text; every other page keeps pypdf's.
IDENTITY_ENCODINGS = frozenset({"/Identity-H", "/Identity-V"})
MAPPED_ORDERINGS = frozenset({"GB1", "CNS1", "Japan1", "Korea1"})
# Form XObjects nest; one page's font scan stops after this many resource dictionaries.
MAX_FONT_RESOURCES = 1_000
# A row of figures only: the table finder caught the number columns and missed the label
# column (found as a table of its own, or not at all). The label is still on the page: on
# the line that holds every figure of the row, in order, it is the name just before them.
# No such line, or lines that disagree, leave the row without one rather than a guess (#83).
ROW_FIGURE = re.compile(r"[-−(（]?\d[\d,]*(?:\.\d+)?[%％]?[)）]?")
# A note mark "(2)" or a row number "1" alone could sit on any line; one figure with a
# separator, a decimal point, a percent sign or three digits ties the row to its line.
ROW_VALUE = re.compile(r"[,.%％]|\d{3}")
ROW_NOTES = re.compile(
    r"R\d+C\d+(?::R\d+C\d+)?：|〈合并来源 R\d+C\d+，不重复原格数值〉|（合并来源 R\d+C\d+）"
)
MAX_ROW_LABEL = 40
# With OCR on (#34), a page without a text layer is rendered with this long side: about
# 170 dpi on an A4 page, and RapidOCR's own size limit, so the image reaches it unscaled.
OCR_LONG_SIDE = 2000
# The first line of a page read by OCR, and the prefix repeated in each of its chunks: the
# text was recognized from the page image, not taken from the file. It holds no digit, so
# the number check never reads it as a figure.
OCR_PREFIX = "〔本页没有文字层，以下文字由 OCR 识别，未经人工核对〕\n"
# With OCR on, a page whose text layer is at most THIN_LINES lines of THIN_CHARS characters
# while its images cover THIN_IMAGE_SHARE of it (a scanned certificate under a few typed
# caption lines, a report page drawn as a picture under its running header) is read by OCR
# as well. Its record keeps the text-layer lines first, so a cover's metadata reads as
# before, then the OCR text. On 58 text-layer filings (12,147 pages) it takes 11 pages: 8
# report pages whose tables are images, 3 covers or charts (#34).
THIN_LINES = 4
THIN_CHARS = 100
THIN_IMAGE_SHARE = 0.45
THIN_PREFIX = "〔本页文字层只有少量文字：先照录文字层，其后的文字由 OCR 识别，未经人工核对〕\n"
OCR_UNAVAILABLE = {
    "missing": "已启用 OCR，但没有安装 OCR 组件（ocr 附加依赖）",
    "version": "已启用 OCR，但安装的 OCR 组件版本与锁定版本不一致",
    "models": "已启用 OCR，但 OCR 组件缺少自带的模型文件",
    "start": "已启用 OCR，但 OCR 引擎无法启动",
    "unknown": "配置的 OCR 引擎不存在",
}
OCR_TABLES_UNAVAILABLE = {
    "missing": "已启用图片表格识别，但没有安装表格组件（ocr 附加依赖）",
    "version": "已启用图片表格识别，但安装的表格组件版本与锁定版本不一致",
    "models": "已启用图片表格识别，但版面或表格模型缺失或哈希不符（ocr_table_model）",
    "start": "已启用图片表格识别，但表格引擎无法启动",
    "unknown": "配置的表格识别引擎不存在",
}
# The first line of every row of a table read from a page image (#89): not the file's own
# table, and not checked by a person. It holds no digit, so it is never read as a figure.
OCR_TABLE_SOURCE = "来源：扫描页图片，表格由 OCR 识别，未经人工核对"
OCR_TABLE_STRATEGY = "ocr-rapidtable"
# A borderless table pdfplumber did not find on a page with a text layer (#89 step 2): the
# words are the file's own, the rows and columns the layout and table models'.
LAYOUT_TABLE_SOURCE = "来源：版面模型识别的无框表格，文字取自文字层，行列未经人工核对"
LAYOUT_TABLE_STRATEGY = "layout-rapidtable"
TABLE_SOURCES = {OCR_TABLE_STRATEGY: OCR_TABLE_SOURCE, LAYOUT_TABLE_STRATEGY: LAYOUT_TABLE_SOURCE}
# A layout region keeps its rows only when at least this many pair a name with figures:
# headings and check-box lines are taken for tables too (11/02: about half of the regions
# pdfplumber had no table for on the 12 public filings).
LAYOUT_MIN_PAIRED_ROWS = 2
LAYOUT_TABLES_UNAVAILABLE = {
    "missing": "已启用版面表格识别，但没有安装表格组件（ocr 附加依赖）",
    "version": "已启用版面表格识别，但安装的表格组件版本与锁定版本不一致",
    "models": "已启用版面表格识别，但版面或表格模型缺失或哈希不符（ocr_table_model）",
    "start": "已启用版面表格识别，但表格引擎无法启动",
    "unknown": "配置的表格识别引擎不存在",
}
# PDFium is not thread-safe; one document is rendered at a time in this process.
_PDFIUM = threading.Lock()


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _label(value):
    # Carry text classifications down merged rows, never another numeric fact.
    return (
        bool(value.strip())
        and not any(character.isdigit() for character in value)
        and not all(
            character
            in "〇零一二三四五六七八九十百千万亿兆两元角分整正负百分之()（）.%％,，-−—– /\t\n"
            for character in value
        )
    )


def _running_heading(pages):
    """Source text of the line among each page's first two that heads most pages, else ""."""
    counts, display = Counter(), {}
    for record in pages:
        lines = [line for line in record["text"].splitlines() if line.strip()][:2]
        for key, line in {"".join(line.split()): line for line in lines}.items():
            # Page numbers ("12", "3 / 143") repeat too but name nothing.
            if len(key) <= MAX_HEADING_TEXT and any(character.isalpha() for character in key):
                counts[key] += 1
                display.setdefault(key, " ".join(line.split()))
    if counts:
        key, count = counts.most_common(1)[0]
        if count >= 3 and count * 2 >= len(pages):
            return display[key]
    return ""


def _prefix_lines(table, heading=""):
    lines = [TABLE_SOURCES[table["strategy"]]] if table["strategy"] in TABLE_SOURCES else []
    if heading:
        lines.append(f"文档（页眉）：{heading}")
    for key, label in (
        ("title", "表名"),
        ("unit", "单位"),
        ("period", "期间"),
        ("scope", "口径"),
    ):
        item = table[key]
        if item["value"]:
            title = table["title"]
            if key in {"scope", "period"} and (
                item["page"] == title["page"]
                and item["bbox"] == title["bbox"]
                and item["value"] in title["value"]
            ):
                continue  # This exact source text already occurs in the title.
            inherited = f"（沿用第{item['page']}页）" if item["status"] == "inherited" else ""
            lines.append(f"{label}{inherited}：{item['value']}")
    if table["column_headers"]:
        origins = {}
        for column in range(1, table["columns"] + 1):
            for item in table["column_headers"].get(str(column), []):
                identity = item["page"], item["row"], item["column"]
                origin = origins.setdefault(identity, dict(text=item["text"], columns=[]))
                if column not in origin["columns"]:
                    origin["columns"].append(column)
        headers = []
        for identity, origin in sorted(origins.items()):
            if len("".join(origin["text"].split())) > MAX_HEADER_TEXT:
                continue
            columns = origin["columns"]
            coordinate = f"C{columns[0]}"
            if len(columns) > 1 and columns == list(range(columns[0], columns[-1] + 1)):
                coordinate += f"-C{columns[-1]}"
            elif len(columns) > 1:
                coordinate = ",".join(f"C{column}" for column in columns)
            source = f"（沿用第{identity[0]}页）" if table["header_status"] == "inherited" else ""
            headers.append(f"{coordinate}{source}：{origin['text']}")
        if headers:
            lines.append("候选表头（未人工确认）：" + "；".join(headers))
    return lines


def _fit(lines):
    prefix = ""
    for line in lines:
        if len(prefix) + len(line) + 1 <= MAX_PREFIX_TEXT:
            prefix += line + "\n"
    return prefix


def _prefix(table, heading=""):
    return _fit(_prefix_lines(table, heading))


def _named(text):
    """True when the text holds a name (Han or Latin), not only figures, dates and notes."""
    return any(character.isalpha() for character in re.sub("[年月日]", "", ROW_NOTES.sub("", text)))


def _alpha(word):
    return any(character.isalpha() for character in word)


def _page_label(page_text, figures):
    """The name just before these figures on the page lines that hold them in order, or ""."""
    labels = set()
    for line in page_text.splitlines():
        start, first = 0, None
        for figure in figures:
            pattern = rf"(?<![\d,.]){re.escape(figure)}(?![\d,])(?!\.\d)"
            match = re.search(pattern, line[start:])
            if match is None:
                break
            if first is None:
                first = start + match.start()
            start += match.end()
        else:
            words = line[:first].split()
            # Skip what stands between the name and the figures: a note reference
            # ("货币资金 1") or, when the table holds a later block of a wide table, the
            # figures of the columns before it ("本年发生 1,708,047 32,619,022").
            while words and not _alpha(words[-1]):
                words.pop()
            name = []
            while words and _alpha(words[-1]):
                name.insert(0, words.pop())
            labels.add(" ".join(name))
    label = labels.pop() if len(labels) == 1 else ""
    return label if len(label) <= MAX_ROW_LABEL and _named(label) else ""


def _row_cells(table, row):
    cells, lines, emitted = [], [], set()
    for column, reference in enumerate(table["grid"][row - 1], 1):
        if reference is None:
            cells.append(
                dict(
                    row=row, column=column, text="", bbox=None, origin_row=None, origin_column=None
                )
            )
            continue
        origin = table["cells"][reference]
        is_origin = (row, column) == (origin["row"], origin["column"])
        cells.append(
            dict(
                row=row,
                column=column,
                origin_row=origin["row"],
                origin_column=origin["column"],
                row_span=origin["row_span"],
                column_span=origin["column_span"],
                bbox=origin["bbox"],
                text=origin["text"] if is_origin else "",
                is_origin=is_origin,
            )
        )
        if reference in emitted or not origin["text"].strip():
            continue
        emitted.add(reference)
        if origin["row"] == row:
            last_row = row + origin["row_span"] - 1
            last_column = origin["column"] + origin["column_span"] - 1
            coordinate = f"R{row}C{origin['column']}"
            if (last_row, last_column) != (row, origin["column"]):
                coordinate += f":R{last_row}C{last_column}"
            lines.append(f"{coordinate}：{origin['text']}")
        else:
            source = f"R{origin['row']}C{origin['column']}"
            if _label(origin["text"]):
                lines.append(f"R{row}C{column}：{origin['text']}（合并来源 {source}）")
            else:
                lines.append(f"R{row}C{column}：〈合并来源 {source}，不重复原格数值〉")
    return cells, "\n".join(lines)


def _table_context(table):
    return {
        key: table[key]
        for key in (
            "title",
            "unit",
            "period",
            "scope",
            "header_rows",
            "column_headers",
            "header_status",
            "table_pages",
            "continued_from",
        )
    }


def _table_records(path, table, heading="", page_text=""):
    context = _table_context(table)
    lines = _prefix_lines(table, heading)
    prefix = _fit(lines)
    records = []
    for row in range(1, table["rows"] + 1):
        cells, body = _row_cells(table, row)
        if not body:
            continue
        row_prefix = prefix
        if page_text and not _named(body):
            figures = [text for cell in cells if ROW_FIGURE.fullmatch(text := cell["text"].strip())]
            valued = any(ROW_VALUE.search(figure) for figure in figures)
            label = _page_label(page_text, figures) if valued else ""
            if label:
                row_prefix = _fit([*lines, f"行名（取自整页同一行，未人工确认）：{label}"])
        record = _record(
            path,
            row_prefix + body,
            f"第 {table['page']} 页，表 {table['number']}，R{row}C1:R{row}C{table['columns']}",
            table["page"],
        )
        record.update(
            context_prefix=row_prefix,
            pdf_table_id=table["logical_id"],
            pdf_table_number=table["number"],
            pdf_row=row,
            pdf_table_columns=table["columns"],
            pdf_table_strategy=table["strategy"],
            pdf_table_bbox=_json(table["bbox"]),
            pdf_table_cells=_json(cells),
            pdf_table_context=_json(context),
            pdf_page_rotation=table["original_rotation"],
            pdf_coordinate_space="unrotated_top_left",
        )
        records.append(record)
    return records


def _page_tables(page, *, physical_page, rotation):
    # CropBox restricts table evidence to the visible page, retaining original
    # absolute coordinates rather than rebasing each cropped table to (0, 0).
    view = page if tuple(page.cropbox) == tuple(page.bbox) else page.crop(page.cropbox)
    view.page_number = physical_page
    result = []
    for table in find_page_tables(view):
        table["page"] = physical_page
        table["original_rotation"] = rotation
        result.append(annotate_table(view, table))
    return result


def _unmapped_cid_font(resources):
    """True when these page resources, or a Form XObject in them, use a font pypdf cannot map."""
    # Visited objects stay referenced, so no id is reused while the scan runs.
    pending, seen = [resources], {}
    while pending and len(seen) < MAX_FONT_RESOURCES:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen[id(current)] = current
        current = current.get_object()
        fonts = current.get("/Font")
        for font in (fonts.get_object() if fonts is not None else {}).values():
            font = font.get_object()
            encoding = font.get("/Encoding")
            if (
                font.get("/Subtype") != "/Type0"
                or "/ToUnicode" in font
                or not isinstance(encoding, str)
                or encoding not in IDENTITY_ENCODINGS
            ):
                continue
            for descendant in font.get("/DescendantFonts") or ():
                info = descendant.get_object().get("/CIDSystemInfo")
                info = info.get_object() if info is not None else {}
                if (
                    str(info.get("/Registry")) == "Adobe"
                    and str(info.get("/Ordering")) in MAPPED_ORDERINGS
                ):
                    return True
        xobjects = current.get("/XObject")
        for xobject in (xobjects.get_object() if xobjects is not None else {}).values():
            xobject = xobject.get_object()
            if xobject.get("/Subtype") == "/Form":
                pending.append(xobject.get("/Resources"))
    return False


def _page_text(original, page, diagnostics):
    """pypdf's text of one page, or pdfplumber's when the page uses a font pypdf cannot map."""
    try:
        unmapped = _unmapped_cid_font(original.get("/Resources"))
    except MemoryError:
        raise
    except Exception:
        # A malformed font dictionary keeps the page on pypdf, as before this check.
        unmapped = False
    if unmapped:
        try:
            text = page.extract_text() or ""
        except MemoryError:
            raise
        except Exception:
            text = ""
        finally:
            # Table detection lays the page out again; holding every page's characters
            # until then would keep a whole long report in memory.
            page.close()
        if text.strip():
            diagnostics["pdf_text_pages_remapped"] += 1
            return text
    return original.extract_text() or ""


def read_pdf(path, *, settings=None, page_check=None):
    from pypdf import PdfReader

    with PdfReader(str(path)) as reader:
        if reader.is_encrypted:
            raise DocumentLoadError("请先提供可直接读取的未加密 PDF", code="encrypted_pdf")
        return _read_pdf(path, reader, settings, page_check)


def read_charts(path, result, settings):
    """The file's records with what a vision model read off its charts (#114)."""
    from kb_agent.ingestion import chart_reading

    result.records += chart_reading.chart_records(
        chart_reading.image_pages(path, _image_share),
        result.records,
        read=lambda image: chart_reading.ask(image, settings),
        diagnostics=result.diagnostics,
    )
    return result


def _ocr_engine(settings):
    try:
        return ocr.engine(ocr.resolve(settings.ocr), threads=settings.ocr_threads)
    except ocr.OcrUnavailable as exc:
        # On but unable to run is an error of the document, never a silent "off".
        raise DocumentLoadError(OCR_UNAVAILABLE[exc.reason], code="ocr_unavailable") from None


def _tables_engine(settings, name=None, messages=OCR_TABLES_UNAVAILABLE):
    """The table engine when OCR reads tables too (#89), or ``name``'s, else None."""
    name = settings.ocr_tables if name is None else name
    if name == "off":
        return None
    try:
        return ocr_tables.engine(
            name, model_path=settings.ocr_table_model, threads=settings.ocr_threads
        )
    except ocr_tables.TablesUnavailable as exc:
        raise DocumentLoadError(messages[exc.reason], code="ocr_unavailable") from None


def _render(document, page_number):
    """One page as an RGB image with a long side of OCR_LONG_SIDE pixels, and the page's
    size in points and rotation."""
    page = document[page_number - 1]
    try:
        width, height = page.get_size()
        rotation = page.get_rotation()
        # PDFium rounds each side up, so aim half a pixel short: never one pixel too many,
        # which RapidOCR would resample down again.
        bitmap = page.render(scale=(OCR_LONG_SIDE - 0.5) / max(width, height))
        try:
            # A copy, so the image outlives the bitmap's buffer.
            return bitmap.to_pil().convert("RGB"), (width, height), rotation
        finally:
            bitmap.close()
    finally:
        page.close()


def _thin_text(text):
    """Whether a text layer is thin enough for its page to be looked at for OCR."""
    lines = [line for line in text.splitlines() if line.strip()]
    return (
        len(lines) <= THIN_LINES and sum(len("".join(line.split())) for line in lines) <= THIN_CHARS
    )


def _image_share(document, page_number):
    """The share of the page's area its images cover, each clipped to the page; images
    side by side add up (a certificate scanned in two halves), at most 1."""
    import pypdfium2.raw as pdfium_c

    page = document[page_number - 1]
    try:
        width, height = page.get_size()
        share = 0.0
        for found in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=3):
            left, bottom, right, top = found.get_bounds()
            covered = max(0.0, min(right, width) - max(left, 0.0)) * max(
                0.0, min(top, height) - max(bottom, 0.0)
            )
            share += covered / (width * height)
        return min(share, 1.0)
    finally:
        page.close()


def _caption_rows(lines, region, scale):
    """OCR rows just above a table region, as annotate_with_lines reads them, in points."""
    x0, top, x1, _ = (value * scale for value in region)
    rows = []
    for row in ocr.reading_order(lines):
        xs = [x * scale for line in row for x, _ in line.box]
        ys = [y * scale for line in row for _, y in line.box]
        box = [min(xs), min(ys), max(xs), max(ys)]
        above = top - NEARBY_HEIGHT <= box[1] and box[3] <= top + 1
        if above and box[2] >= x0 - 12 and box[0] <= x1 + 12:
            rows.append(dict(text=" ".join(" ".join(line.text.split()) for line in row), bbox=box))
    return rows


def _image_table(found, page, number, scale, strategy=OCR_TABLE_STRATEGY):
    """A digital-shaped table dict (pdf_table_geometry.normalize_table) for one table read
    from a page image, coordinates in points; None when two cells claim one grid slot."""
    grid = [[None] * found.columns for _ in range(found.rows)]
    cells = []
    for identity, cell in enumerate(found.cells):
        for row in range(cell.row - 1, cell.row - 1 + cell.row_span):
            for column in range(cell.column - 1, cell.column - 1 + cell.column_span):
                if grid[row][column] is not None:
                    return None
                grid[row][column] = identity
        cells.append(
            dict(
                row=cell.row,
                column=cell.column,
                row_span=cell.row_span,
                column_span=cell.column_span,
                bbox=[round(value * scale, 2) for value in cell.box],
                text=cell.text,
            )
        )
    return dict(
        page=page,
        number=number,
        strategy=strategy,
        bbox=[round(value * scale, 2) for value in found.box],
        rows=found.rows,
        columns=found.columns,
        cells=cells,
        grid=grid,
        original_rotation=0,
        logical_id=f"{strategy.split('-')[0]}-table-p{page:04d}-{number}",
        continued_from=None,
        table_pages=[page],
    )


def _image_table_rows(path, page, image, lines, size, tables, diagnostics, heading):
    """Table rows read from one page image (#89), without the rows whose name and figures
    are not on one line of the image; any failure keeps the page's OCR text and only counts."""
    scale = size[0] / image.width
    try:
        found = tables.read(image, lines)
    except MemoryError:
        raise
    except Exception:
        diagnostics["pdf_ocr_table_pages_failed"] += 1
        return []
    rows, number = [], 0
    for table, inside in zip(found, ocr_tables.inside_lines(lines, found), strict=True):
        shaped = _image_table(table, page, number + 1, scale)
        if shaped is None:
            diagnostics["pdf_ocr_tables_rejected"] += 1
            continue
        bad = ocr_tables.misaligned(table, inside)
        annotated = annotate_with_lines(shaped, _caption_rows(lines, table.box, scale), *size)
        kept = [
            row for row in _table_records(path, annotated, heading) if row["pdf_row"] not in bad
        ]
        diagnostics["pdf_ocr_table_rows_dropped"] += len(bad)
        if not kept:
            diagnostics["pdf_ocr_tables_rejected"] += 1
            continue
        number += 1
        rows.extend(kept)
        diagnostics["pdf_ocr_tables"] += 1
    return rows


def _covers(a, b):
    """True when either box (PDF points) covers half of the other."""
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )

    def area(box):
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

    return overlap >= 0.5 * area(a) or overlap >= 0.5 * area(b)


def _word_lines(page, per_point, known):
    """The page's text-layer words as OCR-shaped lines in image pixels, leaving out the
    words of tables pdfplumber already found (their rows exist; read twice, they would)."""
    lines = []
    for word in page.extract_words():
        x0, top, x1, bottom = word["x0"], word["top"], word["x1"], word["bottom"]
        x, y = (x0 + x1) / 2, (top + bottom) / 2
        if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in known):
            continue
        box = tuple(
            (h * per_point, v * per_point)
            for h, v in ((x0, top), (x1, top), (x1, bottom), (x0, bottom))
        )
        lines.append(ocr.OcrLine(word["text"], 1.0, box))
    return lines


def _layout_rows(path, document, pages, known, numbers, tables, diagnostics, page_check, heading):
    """Rows of borderless tables on text-layer pages that pdfplumber did not find (#89 step
    2): RapidLayout finds the regions on the rendered page, RapidTable reads them from the
    page's own words. Regions over a found table, regions with fewer than
    LAYOUT_MIN_PAIRED_ROWS name-figure rows and misaligned rows are left out; a rotated or
    cropped page is skipped; a failure only counts. ``page_check`` runs before each page."""
    import pypdfium2

    rows = {}
    with _PDFIUM:
        try:
            rendered = pypdfium2.PdfDocument(str(path))
        except MemoryError:
            raise
        except Exception:
            diagnostics["pdf_layout_table_pages_failed"] += len(pages)
            return rows
        try:
            for page in pages:
                if page_check is not None:
                    page_check()
                plumber = document.pages[page - 1]
                boxes = known.get(page, [])
                try:
                    if plumber.rotation or tuple(plumber.cropbox) != tuple(plumber.bbox):
                        diagnostics["pdf_layout_table_pages_skipped"] += 1
                        continue
                    image, size, rotation = _render(rendered, page)
                    if rotation or tuple(plumber.bbox[:2]) != (0, 0):
                        diagnostics["pdf_layout_table_pages_skipped"] += 1
                        continue
                    per_point = image.width / size[0]
                    lines = _word_lines(plumber, per_point, boxes)
                    found = tables.read(image, lines) if lines else []
                except MemoryError:
                    raise
                except Exception:
                    # Neither exception text nor page content enters diagnostics.
                    diagnostics["pdf_layout_table_pages_failed"] += 1
                    continue
                finally:
                    plumber.close()
                for table, inside in zip(found, ocr_tables.inside_lines(lines, found), strict=True):
                    if any(_covers([v / per_point for v in table.box], b) for b in boxes):
                        diagnostics["pdf_layout_tables_covered"] += 1
                        continue
                    number = numbers.get(page, 0) + 1
                    shaped = None
                    if ocr_tables.paired_rows(table) >= LAYOUT_MIN_PAIRED_ROWS:
                        shaped = _image_table(
                            table, page, number, 1 / per_point, strategy=LAYOUT_TABLE_STRATEGY
                        )
                    if shaped is None:
                        diagnostics["pdf_layout_tables_rejected"] += 1
                        continue
                    bad = ocr_tables.misaligned(table, inside)
                    captions = _caption_rows(lines, table.box, 1 / per_point)
                    annotated = annotate_with_lines(shaped, captions, *size)
                    kept = [
                        row
                        for row in _table_records(path, annotated, heading)
                        if row["pdf_row"] not in bad
                    ]
                    diagnostics["pdf_layout_table_rows_dropped"] += len(bad)
                    if not kept:
                        diagnostics["pdf_layout_tables_rejected"] += 1
                        continue
                    numbers[page] = number
                    rows.setdefault(page, []).extend(kept)
                    diagnostics["pdf_layout_tables"] += 1
        finally:
            rendered.close()
    return rows


def _recognize(path, pages, engine, diagnostics, page_check=None, tables=None, heading="", thin=()):
    """Whole-page records read by OCR from these pages, and with ``tables`` the rows of the
    tables on them (#89); a page that fails only counts. Each of the ``thin`` pages (page ->
    its thin text layer) is read only when its images cover THIN_IMAGE_SHARE of it; its
    record holds the text layer's lines, then the OCR text.

    ``page_check`` runs before each page, outside the page's error boundary: what it raises
    (a stop request, the parse timeout) ends the parse instead of counting as a failed page.
    """
    import pypdfium2

    records, table_rows = {}, {}
    with _PDFIUM:
        try:
            document = pypdfium2.PdfDocument(str(path))
        except MemoryError:
            raise
        except Exception:
            diagnostics["pdf_ocr_pages_failed"] += len(pages)
            return records, table_rows
        try:
            for page in sorted({*pages, *thin}):
                if page_check is not None:
                    page_check()
                try:
                    if page in thin and _image_share(document, page) < THIN_IMAGE_SHARE:
                        continue
                    image, size, rotation = _render(document, page)
                    lines = engine.read(image)
                    text, uncertain = ocr.page_text(lines)
                except MemoryError:
                    raise
                except Exception:
                    # Neither exception text nor page content enters diagnostics.
                    diagnostics["pdf_ocr_pages_failed"] += 1
                    continue
                if not text:
                    continue
                prefix = THIN_PREFIX if page in thin else OCR_PREFIX
                if page in thin:
                    layer = [line.strip() for line in thin[page].splitlines() if line.strip()]
                    text = "\n".join([*layer, text])
                record = _record(path, prefix + text, f"第 {page} 页", page)
                record["context_prefix"] = prefix
                records[page] = record
                diagnostics["pdf_ocr_thin_pages" if page in thin else "pdf_ocr_pages"] += 1
                diagnostics["pdf_ocr_low_confidence_lines"] += uncertain
                if tables is None:
                    continue
                if rotation:
                    # Row coordinates are recorded unrotated; a rotated page keeps text only.
                    diagnostics["pdf_ocr_table_pages_rotated"] += 1
                    continue
                rows = _image_table_rows(
                    path, page, image, lines, size, tables, diagnostics, heading
                )
                if rows:
                    table_rows[page] = rows
        finally:
            document.close()
    return records, table_rows


def _detect_page_tables(original, page, physical_page):
    import pdfplumber
    from pypdf import PdfWriter

    try:
        rotation = original.rotation
        if rotation not in {0, 90, 180, 270}:
            raise DocumentLoadError("PDF 旋转参数无效", code="pdf_structure_error")
        if rotation:
            # Normalize Page.Rotate only in an in-memory copy of this page.
            writer = PdfWriter()
            writer.add_page(original).rotation = 0
            with io.BytesIO() as stream:
                writer.write(stream)
                stream.seek(0)
                with pdfplumber.open(stream) as normalized:
                    return _page_tables(
                        normalized.pages[0], physical_page=physical_page, rotation=rotation
                    )
        return _page_tables(page, physical_page=physical_page, rotation=rotation)
    finally:
        page.close()


def _document_tables(reader, document, diagnostics):
    for physical_page, (original, page) in enumerate(
        zip(reader.pages, document.pages, strict=True), 1
    ):
        try:
            # Finish the entire page before yielding any tables: an error must
            # not publish a partial page or leave continuation metadata behind.
            detected = _detect_page_tables(original, page, physical_page)
        except DocumentLoadError as exc:
            if exc.code not in {"pdf_structure_error", "file_size_limit"}:
                raise
            reason = "structure_error" if exc.code == "pdf_structure_error" else "resource_limit"
        except MemoryError:
            raise
        except Exception:
            # Third-party page layout errors cannot erase readable pypdf text.
            # Neither exception text nor document content enters diagnostics.
            reason = "parser_error"
        else:
            yield from detected
            continue
        diagnostics["pdf_table_pages_skipped"] += 1
        diagnostics[f"pdf_table_pages_skipped_{reason}"] += 1


def _read_pdf(path, reader, settings=None, page_check=None):
    import pdfplumber

    reading = settings is not None and ocr.resolve(settings.ocr) != "off"
    diagnostics = dict(
        pdf_text_pages_remapped=0,
        pdf_table_pages_skipped=0,
        pdf_table_pages_skipped_structure_error=0,
        pdf_table_pages_skipped_resource_limit=0,
        pdf_table_pages_skipped_parser_error=0,
        pdf_table_pages_skipped_document_limit=0,
        pdf_table_document_limit_reached=0,
        pdf_ocr_pages=0,
        pdf_ocr_pages_failed=0,
        pdf_ocr_low_confidence_lines=0,
    )
    if reading:
        # Present only while OCR is on, so an OCR-off parse keeps its diagnostics.
        diagnostics["pdf_ocr_thin_pages"] = 0
    if settings is not None and settings.ocr_tables != "off":
        # Present only while tables are read (#89), so the diagnostics of every other parse
        # stay as they were.
        diagnostics.update(
            pdf_ocr_tables=0,
            pdf_ocr_tables_rejected=0,
            pdf_ocr_table_rows_dropped=0,
            pdf_ocr_table_pages_failed=0,
            pdf_ocr_table_pages_rotated=0,
        )
    layout = settings is not None and settings.layout_tables != "off"
    if layout:
        # Present only while borderless tables are looked for (#89 step 2).
        diagnostics.update(
            pdf_layout_tables=0,
            pdf_layout_tables_covered=0,
            pdf_layout_tables_rejected=0,
            pdf_layout_table_rows_dropped=0,
            pdf_layout_table_pages_failed=0,
            pdf_layout_table_pages_skipped=0,
        )
    retained = []
    grid_size, cell_count, row_count, text_count = 0, 0, 0, 0
    with pdfplumber.open(path) as document:
        if len(document.pages) != len(reader.pages):
            raise DocumentLoadError("PDF 页序不一致", code="pdf_structure_error")
        # Ordinary text is mandatory and outside the optional-table error boundary.
        # Read every physical page even when the table budget later stops detection.
        plain = {}
        for physical_page, (original, page) in enumerate(
            zip(reader.pages, document.pages, strict=True), 1
        ):
            text = _page_text(original, page, diagnostics)
            if text.strip():
                plain[physical_page] = _record(path, text, f"第 {physical_page} 页", physical_page)
        # Only the text layer names the running heading: OCR text, with its own first line,
        # never changes the prefix of a table row on a page that has a text layer.
        heading = _running_heading(plain.values())
        for table in iter_linked_tables(_document_tables(reader, document, diagnostics)):
            next_grid = grid_size + table["rows"] * table["columns"]
            next_cells = cell_count + len(table["cells"])
            over_limit = next_grid > MAX_DOCUMENT_GRID or next_cells > MAX_DOCUMENT_CELLS
            page_text = plain[table["page"]]["text"] if table["page"] in plain else ""
            rows = [] if over_limit else _table_records(path, table, heading, page_text)
            next_rows = row_count + len(rows)
            next_text = text_count + sum(len(row["text"]) for row in rows)
            if over_limit or next_rows > MAX_TABLE_ROWS or next_text > MAX_TABLE_TEXT:
                # Keep complete tables only. Stop consuming the generator so
                # later pages incur no table-layout work; their text is intact.
                skipped = len(reader.pages) - table["page"] + 1
                diagnostics["pdf_table_pages_skipped"] += skipped
                diagnostics["pdf_table_pages_skipped_document_limit"] = skipped
                diagnostics["pdf_table_document_limit_reached"] = 1
                break
            grid_size, cell_count = next_grid, next_cells
            row_count, text_count = next_rows, next_text
            retained.append((table, rows))
        layout_rows = {}
        if layout and plain and settings is not None:
            known, numbers = {}, {}
            for table, _ in retained:
                known.setdefault(table["page"], []).append(table["bbox"])
                numbers[table["page"]] = max(numbers.get(table["page"], 0), table["number"])
            engine = _tables_engine(settings, settings.layout_tables, LAYOUT_TABLES_UNAVAILABLE)
            layout_rows = _layout_rows(
                path,
                document,
                sorted(plain),
                known,
                numbers,
                engine,
                diagnostics,
                page_check,
                heading,
            )
    groups = {}
    for table, _ in retained:
        groups.setdefault(table["logical_id"], set()).add(table["page"])
    by_page = {}
    for table, rows in retained:
        table["table_pages"] = sorted(groups[table["logical_id"]])
        context = _json(_table_context(table))
        for row in rows:
            row["pdf_table_context"] = context
        if rows:
            by_page.setdefault(table["page"], []).extend(rows)
    for page, rows in layout_rows.items():
        by_page.setdefault(page, []).extend(rows)
    # With OCR on (#34), exactly the pages that would count as without text, holding no
    # page text and no table row, are rendered and read; the engine starts only for them.
    unread = [
        page
        for page in range(1, len(reader.pages) + 1)
        if page not in plain and page not in by_page
    ]
    # And the pages whose text layer is a few lines (THIN_LINES), when images cover them.
    thin = (
        {
            p: record["text"]
            for p, record in plain.items()
            if p not in by_page and _thin_text(record["text"])
        }
        if reading
        else {}
    )
    recognized, image_rows = {}, {}
    if reading and (unread or thin):
        recognized, image_rows = _recognize(
            path,
            unread,
            _ocr_engine(settings),
            diagnostics,
            page_check,
            tables=_tables_engine(settings),
            heading=heading,
            thin=thin,
        )
    records, pages_with_text = [], 0
    for page in range(1, len(reader.pages) + 1):
        whole = recognized[page] if page in recognized else plain.get(page)
        rows = ([whole] if whole is not None else []) + by_page.get(page, [])
        rows += image_rows.get(page, [])
        pages_with_text += bool(rows)
        records.extend(rows)
    scanned = (
        "没有文字层的页由 OCR 识别，识别文字须对照原页核对。" if reading else "扫描件未做 OCR。"
    )
    note = (
        "保留 PDF 原文字层；表格按行保存原始单元格、坐标、合并来源与候选表头。"
        "表格行前缀抄录多数页共有的页眉作为文档身份，没有就不写；"
        "单位和期间只取邻近原文，未知不猜；跨页仅在几何、表头与续表条件一致时连接。"
        "自动表格/表头识别须核对，数字不换算；未检测表格仍保留原文，" + scanned
    )
    if diagnostics["pdf_ocr_pages"]:
        note += f"{diagnostics['pdf_ocr_pages']} 页没有文字层，已由 OCR 识别出文字。"
    if diagnostics.get("pdf_ocr_thin_pages"):
        note += (
            f"{diagnostics['pdf_ocr_thin_pages']} 页文字层只有几行、主体是图片，"
            "也已由 OCR 识别，识别文字接在文字层之后。"
        )
    if diagnostics["pdf_ocr_pages_failed"]:
        note += f"{diagnostics['pdf_ocr_pages_failed']} 页没有文字层，OCR 识别失败，未提取文字。"
    if diagnostics["pdf_ocr_low_confidence_lines"]:
        note += (
            f"{diagnostics['pdf_ocr_low_confidence_lines']} 行 OCR 识别置信度低或数字分组异常，"
            f"已在行前标“{ocr.LOW_CONFIDENCE_MARK}”。"
        )
    if diagnostics.get("pdf_ocr_tables"):
        note += (
            f"{diagnostics['pdf_ocr_tables']} 张表格由页面图片识别出行列，"
            "行前注明来源，须对照原页核对。"
        )
    if diagnostics.get("pdf_ocr_table_rows_dropped") or diagnostics.get("pdf_ocr_tables_rejected"):
        note += (
            f"{diagnostics['pdf_ocr_table_rows_dropped']} 行图片表格的行名与数字不在图上同一行"
            "（或无法核对），未按行保存"
            + (
                f"，{diagnostics['pdf_ocr_tables_rejected']} 张表没有可保存的行"
                if diagnostics["pdf_ocr_tables_rejected"]
                else ""
            )
            + "；这些文字保留在整页 OCR 文字里。"
        )
    if diagnostics.get("pdf_layout_tables"):
        note += (
            f"{diagnostics['pdf_layout_tables']} 张 pdfplumber 没找到的无框表格由版面模型识别出行列，"
            "文字取自文字层，行前注明来源，须对照原页核对。"
        )
    if diagnostics.get("pdf_layout_table_rows_dropped"):
        note += (
            f"{diagnostics['pdf_layout_table_rows_dropped']} 行无框表格的行名与数字不在同一行"
            "（或无法核对），未按行保存，文字仍在整页文字里。"
        )
    if diagnostics["pdf_text_pages_remapped"]:
        note += (
            f"{diagnostics['pdf_text_pages_remapped']} 页的字体缺少字符映射表，"
            "已按字体声明的字符集还原文字。"
        )
    if diagnostics["pdf_table_pages_skipped"]:
        note += f"{diagnostics['pdf_table_pages_skipped']} 页的部分或全部表格已跳过，整页文字保留。"
    if diagnostics["pdf_table_document_limit_reached"]:
        note += "表格累计结果达到资源上限，已停止追加后续表格。"
    diagnostics.update(
        pdf_tables=len(retained),
        pdf_table_rows=row_count,
        pdf_table_pages=len(by_page),
        pdf_table_continuations=sum(table["continued_from"] is not None for table, _ in retained),
    )
    return LoadResult(
        records,
        len(reader.pages),
        len(reader.pages) - pages_with_text,
        note,
        diagnostics,
    )
