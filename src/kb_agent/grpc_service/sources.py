"""Map a retrieved record's metadata and SourceReference to the contract's Source.

Only what the engine already stores is sent: content hashes, the display location inside
the document, page or slide numbers, worksheet and cell ranges, and for PDF table rows the
table index, row range and context labels. File names and paths never leave the engine;
coordinates stay absent until page geometry is normalised (#18 review B4).
"""

import json
import re
from pathlib import PurePosixPath

from knowtrace.engine.v1 import engine_pb2

KIND = engine_pb2.SourceKind
R1C1 = re.compile(r"^R(\d+)C(\d+):R(\d+)C(\d+)$")
A1 = re.compile(r"^\$?([A-Za-z]{1,3})\$?(\d+)(?::\$?([A-Za-z]{1,3})\$?(\d+))?$")
TRAILING_NUMBER = re.compile(r"(\d+)\s*$")


def column_index(letters):
    index = 0
    for character in letters.upper():
        index = index * 26 + ord(character) - 64
    return index


def _range(first_row, first_column, last_row, last_column):
    if min(first_row, first_column) < 1 or last_row < first_row or last_column < first_column:
        return None
    return engine_pb2.CellRange(
        first_row=first_row,
        first_column=first_column,
        last_row=last_row,
        last_column=last_column,
    )


def cell_range(text):
    """CellRange for R1C1 or A1 notation (1-based, inclusive); None when unknown."""
    if type(text) is not str:
        return None
    match = R1C1.match(text.strip())
    if match:
        return _range(*map(int, match.groups()))
    match = A1.match(text.strip().rsplit("!", 1)[-1])
    if match:
        first_column, first_row, last_column, last_row = match.groups()
        return _range(
            int(first_row),
            column_index(first_column),
            int(last_row or first_row),
            column_index(last_column or first_column),
        )
    return None


def source_kind(metadata):
    suffix = PurePosixPath(str(metadata.get("source") or "")).suffix.lower()
    location = str(metadata.get("location") or "")
    if suffix == ".pdf":
        if metadata.get("pdf_table_number") is not None:
            return KIND.SOURCE_KIND_PDF_TABLE_ROW
        return KIND.SOURCE_KIND_PDF_PAGE
    if suffix in (".pptx", ".ppt", ".pptm"):
        if "图表" in location:
            return KIND.SOURCE_KIND_PPT_CHART
        if "SmartArt" in location:
            return KIND.SOURCE_KIND_PPT_SMARTART
        if "演讲者备注" in location:
            return KIND.SOURCE_KIND_PPT_NOTES
        return KIND.SOURCE_KIND_PPT_SLIDE
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return KIND.SOURCE_KIND_EXCEL_RANGE
    if suffix == ".docx":
        if location.startswith("正文表格"):
            return KIND.SOURCE_KIND_DOCX_TABLE
        return KIND.SOURCE_KIND_DOCX_PARAGRAPH
    if suffix in (".txt", ".md", ".markdown"):
        return KIND.SOURCE_KIND_TEXT
    return KIND.SOURCE_KIND_UNSPECIFIED


def object_index(metadata, kind):
    """1-based chart/SmartArt index on a slide or paragraph/table index in a DOCX."""
    if kind not in (
        KIND.SOURCE_KIND_PPT_CHART,
        KIND.SOURCE_KIND_PPT_SMARTART,
        KIND.SOURCE_KIND_DOCX_PARAGRAPH,
        KIND.SOURCE_KIND_DOCX_TABLE,
    ):
        return None
    match = TRAILING_NUMBER.search(str(metadata.get("location") or ""))
    if match and int(match.group(1)) >= 1:
        return int(match.group(1))
    return None


def table_location(metadata):
    number = metadata.get("pdf_table_number")
    if type(number) is not int or isinstance(number, bool) or number < 1:
        return None
    table = engine_pb2.TableLocation(table_index=number)
    row, columns = metadata.get("pdf_row"), metadata.get("pdf_table_columns")
    if type(row) is int and type(columns) is int:
        row_range = _range(row, 1, row, columns)
        if row_range is not None:
            table.row_range.CopyFrom(row_range)
    context = metadata.get("pdf_table_context")
    if type(context) is str:
        try:
            parsed = json.loads(context)
        except ValueError:
            parsed = None
        if type(parsed) is dict:
            for key in ("unit", "period", "basis", "title"):
                value = parsed.get(key)
                if type(value) is str and value.strip():
                    setattr(table, key, value.strip())
    return table


def source_message(metadata, reference, documents=None):
    """Source for one retrieved record; ``reference`` carries the hash and position.

    ``documents`` maps engine document IDs to the IDs a caller imported them under (#22).
    """
    kind = source_kind(metadata)
    source = engine_pb2.Source(
        document_id=(documents or {}).get(reference.source_id, reference.source_id),
        text_sha256=reference.record_text_sha256,
        location_text=reference.location,
        kind=kind,
    )
    if reference.page is not None:
        source.page = reference.page
    if reference.worksheet:
        source.worksheet = reference.worksheet
    cells = cell_range(reference.cell_range)
    if cells is not None:
        source.cell_range.CopyFrom(cells)
    index = object_index(metadata, kind)
    if index is not None:
        source.object_index = index
    if kind == KIND.SOURCE_KIND_PDF_TABLE_ROW:
        table = table_location(metadata)
        if table is not None:
            source.table.CopyFrom(table)
    return source
