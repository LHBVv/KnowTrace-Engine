"""XLSX 只读提取；不执行公式、不刷新外链、不推断业务表头。"""

import posixpath
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile

from kb_agent.ingestion.load_documents import DocumentLoadError, LoadResult, _record

MAX_ROWS = 100_000
MAX_COLUMNS = 512
MAX_CELLS = 2_000_000
MAX_TEXT_CHARACTERS = 20_000_000
NS = {
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def _sheet_structure(path):
    """只读模式不暴露合并范围；从标准 OOXML 关系定位工作表，不解压文件。"""
    result = {}
    with ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {
            item.get("Id"): item.get("Target")
            for item in relationships
            if item.get("TargetMode") != "External" and item.get("Type", "").endswith("/worksheet")
        }
        for sheet in workbook.findall("s:sheets/s:sheet", NS):
            target = targets.get(sheet.get(f"{{{NS['r']}}}id"))
            if not target:
                continue
            member = (
                posixpath.normpath(posixpath.join("xl", target))
                if not target.startswith("/")
                else target.lstrip("/")
            )
            if not member.startswith("xl/"):
                raise DocumentLoadError("工作表关系路径无效")
            ranges, empty_caches = [], set()
            with archive.open(member) as stream:
                for _, element in ET.iterparse(stream, events=("end",)):
                    if element.tag == f"{{{NS['s']}}}mergeCell":
                        ranges.append(element.attrib["ref"])
                        element.clear()
                    elif element.tag == f"{{{NS['s']}}}c":
                        # openpyxl 把有效空字符串缓存和无缓存都转成 None。
                        cached = element.find("s:v", NS)
                        if (
                            element.get("t") == "str"
                            and element.find("s:f", NS) is not None
                            and cached is not None
                            and cached.text in (None, "")
                        ):
                            empty_caches.add(element.get("r"))
                        element.clear()
                    elif element.tag == f"{{{NS['s']}}}row":
                        element.clear()
            result[sheet.get("name")] = (ranges, empty_caches)
    return result


def _value_text(cell):
    value = cell.value
    if value is None:
        return ""
    if cell.data_type == "e":
        return f"[Excel 错误：{value}]"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return f"{value.total_seconds()} 秒（时长）"
    if isinstance(value, (int, float)):
        fmt = cell.number_format
        if re.fullmatch(r"0(?:\.0+)?%", fmt):
            places = len(fmt.split(".")[1][:-1]) if "." in fmt else 0
            shown = f"{Decimal(str(value)) * 100:.{places}f}%"
            return f"{shown}（原始值 {value}；格式 {fmt}）"
        # 不假装完整复现 Excel 自定义格式；保留格式中的单位/编码信息。
        return str(value) if fmt == "General" else f"{value}（数字格式 {fmt}）"
    return str(value).strip()


def read_xlsx(path: Path, *, header_rows=None, settings=None) -> LoadResult:
    from kb_agent.ingestion.paths import checked_source

    try:
        path = checked_source(path)
    except (ValueError, OSError):
        raise DocumentLoadError("Invalid source path", code="source_path_invalid") from None
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter, quote_sheetname, range_boundaries

    if header_rows is None:
        header_rows = {}
    if not isinstance(header_rows, dict) or any(
        not isinstance(name, str)
        or not isinstance(rows, list)
        or not rows
        or any(type(row) is not int or row < 1 or row > MAX_ROWS for row in rows)
        or len(set(rows)) != len(rows)
        for name, rows in header_rows.items()
    ):
        raise DocumentLoadError("表头配置须为工作表名到不重复正整数行号列表的映射")

    structure = _sheet_structure(path)
    diagnostics = dict(
        sheets=0,
        empty_sheets=0,
        hidden_sheets=0,
        merged_ranges=0,
        unconfirmed_header_sheets=0,
        formula_cells=0,
        missing_formula_cache=0,
        cached_formula_cells=0,
        empty_string_formula_cache=0,
        error_cells=0,
    )
    records, total, skipped, visited_cells, characters, record_characters = [], 0, 0, 0, 0, 0
    formulas = values = None
    try:
        formulas = load_workbook(path, read_only=True, data_only=False, keep_links=False)
        values = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        if set(header_rows) - set(formulas.sheetnames):
            raise DocumentLoadError("表头配置包含不存在的工作表")
        for sheet in formulas.worksheets:
            cached_sheet = values[sheet.title]
            diagnostics["sheets"] += 1
            diagnostics["hidden_sheets"] += int(sheet.sheet_state != "visible")
            ranges, empty_caches = structure.get(sheet.title, ([], set()))
            diagnostics["merged_ranges"] += len(ranges)
            anchors, vertical_ranges = {}, {}
            for cell_range in ranges:
                left, top, _, bottom = range_boundaries(cell_range)
                coordinate = f"{get_column_letter(left)}{top}"
                anchors[coordinate] = cell_range
                if top < bottom:
                    vertical_ranges[coordinate] = (top, bottom, left, cell_range)
            # 忽略可能错误/夸大的 dimension，按实际行流读取，并显式限制资源。
            sheet.reset_dimensions()
            cached_sheet.reset_dimensions()
            rows, merged_text = [], []
            for row_number, pair in enumerate(
                zip_longest(sheet.iter_rows(), cached_sheet.iter_rows()), 1
            ):
                if row_number > MAX_ROWS:
                    raise DocumentLoadError("XLSX 工作表超过 100000 行的首版解析上限")
                formula_row, value_row = pair
                if formula_row is None or value_row is None or len(formula_row) != len(value_row):
                    raise DocumentLoadError("XLSX 公式与缓存视图不一致")
                visited_cells += len(formula_row)
                if len(formula_row) > MAX_COLUMNS or visited_cells > MAX_CELLS:
                    raise DocumentLoadError("XLSX 超过首版列数或单元格解析上限")
                total += 1
                cells = []
                for column, (cell, cached) in enumerate(
                    zip(formula_row, value_row, strict=True), 1
                ):
                    if cell.value is None:
                        continue
                    coordinate = f"{get_column_letter(column)}{row_number}"
                    if cell.data_type == "f":
                        diagnostics["formula_cells"] += 1
                        if cached.value is None and coordinate in empty_caches:
                            diagnostics["cached_formula_cells"] += 1
                            diagnostics["empty_string_formula_cache"] += 1
                            text = "[公式缓存为空字符串；未重算]"
                        elif cached.value is None:
                            diagnostics["missing_formula_cache"] += 1
                            text = "[公式缓存缺失；未计算]"
                        else:
                            diagnostics["cached_formula_cells"] += 1
                            text = _value_text(cached) + " [公式缓存；未重算]"
                        diagnostics["error_cells"] += int(cached.data_type == "e")
                    else:
                        text = _value_text(cell)
                        diagnostics["error_cells"] += int(cell.data_type == "e")
                    if text:
                        reference = anchors.get(coordinate, coordinate)
                        cells.append((column, f"{reference}={text}"))
                        # 只携带文件中明确共享的文本，不把空白格猜作上一行的值。
                        # 数字、日期、布尔值、公式和错误不能被复制成各行的数值。
                        if (
                            coordinate in vertical_ranges
                            and isinstance(cell.value, str)
                            and cell.data_type not in {"f", "e"}
                        ):
                            merged_text.append((*vertical_ranges[coordinate], text))
                        characters += len(text)
                        if characters > MAX_TEXT_CHARACTERS:
                            raise DocumentLoadError("XLSX 提取文字超过首版解析上限")
                if cells:
                    cell_range = f"{get_column_letter(cells[0][0])}{row_number}:{get_column_letter(cells[-1][0])}{row_number}"
                    rows.append((row_number, cell_range, "\n".join(text for _, text in cells)))
                else:
                    skipped += 1

            configured = sorted(header_rows.get(sheet.title, []))
            by_number = {number: text for number, _, text in rows}
            if any(number not in by_number for number in configured):
                raise DocumentLoadError("指定的表头行不存在或没有可提取内容")
            diagnostics["empty_sheets"] += int(not rows)
            diagnostics["unconfirmed_header_sheets"] += int(bool(rows) and not configured)
            prefix = f"工作表：{sheet.title}\n"
            header_text = "\n".join(by_number[number] for number in configured)
            merged_text.sort()
            active, next_merge = [], 0
            for number, cell_range, text in rows:
                context = prefix
                if configured and number > max(configured):
                    context += f"指定表头（原始坐标及合并范围）：\n{header_text}\n"
                while next_merge < len(merged_text) and merged_text[next_merge][0] <= number:
                    active.append(merged_text[next_merge])
                    next_merge += 1
                active = [item for item in active if item[1] >= number]
                shared = [
                    item
                    for item in sorted(active, key=lambda item: (item[2], item[0], item[3]))
                    if not (configured and number > max(configured) and item[0] in configured)
                ]
                if shared:
                    context += "纵向合并单元格上下文（原始坐标及范围）：\n"
                    context += "\n".join(f"{item[3]}={item[4]}" for item in shared) + "\n"
                record_characters += len(context) + len(text)
                if record_characters > MAX_TEXT_CHARACTERS:
                    raise DocumentLoadError("XLSX 含重复表头的输出文字超过首版解析上限")
                record = _record(
                    path, context + text, f"{quote_sheetname(sheet.title)}!{cell_range}"
                )
                record.update(
                    worksheet=sheet.title,
                    cell_range=cell_range,
                    row=number,
                    header_rows=",".join(map(str, configured)),
                    header_status="explicit" if configured else "unconfirmed",
                    context_prefix=context,
                    sheet_state=sheet.sheet_state,
                )
                records.append(record)
    finally:
        if values is not None:
            values.close()
        if formulas is not None:
            formulas.close()
    note = (
        "按工作表及原始行/单元格定位；隐藏表/行也会读取。默认不猜表头，需核对或显式配置。"
        "合并格保留锚点及范围；纵向合并文本随范围内已有正文行作为上下文，不填普通空白格或复制数值。"
        "公式只取已有缓存，不执行或刷新，缓存可能过期。"
        "不提取图片、图表、批注；自定义数字格式不保证等同 Excel 显示。"
    )
    return LoadResult(records, total, skipped, note, diagnostics)
