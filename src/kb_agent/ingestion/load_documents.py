"""本地读取显式指定的 PDF、PPTX、DOCX、XLSX、UTF-8 TXT/MD；默认只打印统计。

不扫描目录、不联网、不执行文档中的宏或脚本。图片文字不做 OCR；PDF 中没有文字层的页
只在配置 ocr = "rapidocr" 时由本机 OCR 识别（#34）。
PDF/PPTX 保留物理页序；DOCX 使用正文段落/表格位置，不虚构页码。
"""

import hashlib
import io
import logging
import re
import sys
import warnings
import xml.etree.ElementTree as ET
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from kb_agent.config import ConfigError, LocalSettings, load_settings
from kb_agent.ingestion.paths import checked_source
from kb_agent.observability.anonymous_log import (
    LogArgumentParser,
    LogFailure,
    RunLog,
    run_isolated_cli,
)


class DocumentLoadError(ValueError):
    """只携带由本模块编写的安全错误信息。"""

    def __init__(self, message: str, *, code: str = "parse_error"):
        super().__init__(message)
        self.code = code


@contextmanager
def _quiet_parser():
    # 部分解析器会把损坏文件的字节写进 warning。单线程 CLI 内不输出原始诊断。
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with (
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(previous)


class _PageCheckStop(Exception):
    """What a caller's page_check raised, carried past this module's error mapping."""

    def __init__(self, error):
        super().__init__()
        self.error = error


def _carried(page_check):
    """page_check, raising what it raises inside a _PageCheckStop."""

    def checked():
        try:
            page_check()
        except Exception as exc:
            raise _PageCheckStop(exc) from None

    return checked


@dataclass
class LoadResult:
    records: list[dict]
    total_units: int
    skipped_units: int
    note: str
    diagnostics: dict[str, int] = field(default_factory=dict)


def _validate(path: Path, settings: LocalSettings) -> dict[str, int]:
    if not path.is_file():
        raise DocumentLoadError(f"文件不存在：{path.name}")
    if path.stat().st_size > settings.max_file_bytes:
        raise DocumentLoadError("文件超过配置的解析大小上限", code="file_size_limit")
    if path.suffix.lower() in {".pptx", ".docx", ".xlsx"}:
        try:
            with ZipFile(path) as archive:
                members = archive.infolist()
                if sum(item.file_size for item in members) > settings.max_office_uncompressed_bytes:
                    raise DocumentLoadError(
                        "Office 文件解压后超过配置的大小上限", code="office_size_limit"
                    )
                return {
                    "embedded_media": sum(
                        bool(re.match(r"^(word|ppt|xl)/media/[^/]+$", item.filename))
                        for item in members
                    ),
                    "embedded_charts": sum(
                        bool(re.match(r"^(word|ppt|xl)/charts/chart\d+\.xml$", item.filename))
                        for item in members
                    ),
                }
        except BadZipFile:
            raise DocumentLoadError(
                "文件不是可直接解析的 Office ZIP 容器；请在本机检查格式或加密状态",
                code="invalid_office_container",
            ) from None
    return {}


def _record(path: Path, text: str, location: str, page: int | None = None) -> dict:
    resolved = str(path.resolve())
    record = {
        "text": text.strip(),
        "source": path.name,
        "source_path": resolved,
        "source_id": hashlib.sha256(resolved.encode()).hexdigest(),
        "location": location,
    }
    if page is not None:
        record["page"] = page
    return record


def _shape_texts(shapes):
    for shape in shapes:
        if hasattr(shape, "shapes"):
            yield from _shape_texts(shape.shapes)
        elif shape.has_table:
            for row in shape.table.rows:
                yield "\t".join(cell.text.strip() for cell in row.cells)
        elif shape.has_text_frame:
            yield shape.text.strip()


def _read_pptx(path: Path) -> LoadResult:
    from pptx import Presentation

    from kb_agent.ingestion.pptx_charts import chart_text, notes_text
    from kb_agent.ingestion.pptx_smartart import smartart_text

    def walk(shapes):
        for shape in shapes:
            if hasattr(shape, "shapes"):
                yield from walk(shape.shapes)
            else:
                yield shape

    presentation = Presentation(str(path))
    records, pages_with_text = [], 0
    diagnostics = dict(
        pptx_charts=0,
        pptx_smartart=0,
        pptx_notes=0,
        pptx_unhandled_graphics=0,
        pptx_invalid_graphics=0,
    )
    for page, slide in enumerate(presentation.slides, start=1):
        before = len(records)
        text = "\n".join(part for part in _shape_texts(slide.shapes) if part.strip())
        if text.strip():
            records.append(_record(path, text, f"第 {page} 页", page))
        charts, diagrams = 0, 0
        for shape in walk(slide.shapes):
            if shape.has_chart:
                charts += 1
                try:
                    text = chart_text(shape)
                except DocumentLoadError as exc:
                    if exc.code != "pptx_structure_error":
                        raise
                    diagnostics["pptx_invalid_graphics"] += 1
                    continue
                if text.strip():
                    records.append(_record(path, text, f"第 {page} 页，图表 {charts}", page))
                    diagnostics["pptx_charts"] += 1
            else:
                try:
                    text = smartart_text(shape)
                except DocumentLoadError as exc:
                    if exc.code != "pptx_structure_error":
                        raise
                    # Invalid diagrams still occupy their physical ordinal so
                    # a repaired predecessor cannot renumber later evidence.
                    diagrams += 1
                    diagnostics["pptx_invalid_graphics"] += 1
                    continue
                if text is None:
                    if (
                        shape.element.find(
                            "{http://schemas.openxmlformats.org/drawingml/2006/main}graphic/"
                            "{http://schemas.openxmlformats.org/drawingml/2006/main}graphicData"
                        )
                        is not None
                        and not shape.has_table
                    ):
                        diagnostics["pptx_unhandled_graphics"] += 1
                    continue
                diagrams += 1
                if text.strip():
                    records.append(_record(path, text, f"第 {page} 页，SmartArt {diagrams}", page))
                    diagnostics["pptx_smartart"] += 1
        text = notes_text(slide)
        if text.strip():
            records.append(_record(path, text, f"第 {page} 页，演讲者备注", page))
            diagnostics["pptx_notes"] += 1
        pages_with_text += len(records) > before
    total = len(presentation.slides)
    note = (
        "读取文本框、组合形状、表格、常规图表已保存缓存、SmartArt 数据节点和演讲者备注；"
        "新增内容单独标明出处，图表缓存可能不是最新数据，不复现数字显示格式；"
        "不刷新外链、不执行公式、不推断图形关系、不支持新式 chartEx 图表、不做图片 OCR。"
    )
    if diagnostics["pptx_invalid_graphics"]:
        note += f"{diagnostics['pptx_invalid_graphics']} 个图表或 SmartArt 结构无效，已跳过。"
    return LoadResult(
        records,
        total,
        total - pages_with_text,
        note,
        diagnostics,
    )


def load_pptx(path: Path, *, settings=None) -> list[dict]:
    """保留旧调用方式；跳过无可提取文字页时不重新编号。"""
    path = Path(path)
    if path.suffix.lower() != ".pptx":
        raise ValueError("load_pptx 只支持 .pptx")
    return load_file(path, settings=settings).records


def _read_pdf(path: Path, settings: LocalSettings, page_check=None) -> LoadResult:
    from kb_agent.ingestion.pdf_documents import read_charts, read_pdf

    result = read_pdf(path, settings=settings, page_check=page_check)
    return read_charts(path, result, settings) if settings.chart_reading != "off" else result


def _read_docx(path: Path) -> LoadResult:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

    def paragraph_text(element):
        parts = []
        for node in element.iter():
            if node.tag == f"{{{ns['w']}}}t":
                parts.append(node.text or "")
            elif node.tag == f"{{{ns['w']}}}tab":
                parts.append("\t")
            elif node.tag in {f"{{{ns['w']}}}br", f"{{{ns['w']}}}cr"}:
                parts.append("\n")
        return "".join(parts)

    with ZipFile(path) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
    body = document.find("w:body", ns)
    if body is None:
        raise DocumentLoadError("DOCX 缺少正文")
    records, total, paragraph, table = [], 0, 0, 0
    for child in body:
        if child.tag == f"{{{ns['w']}}}p":
            paragraph += 1
            location = f"正文段落 {paragraph}"
            text = paragraph_text(child)
        elif child.tag == f"{{{ns['w']}}}tbl":
            table += 1
            location = f"正文表格 {table}"
            rows = []
            for row in child.findall("w:tr", ns):
                rows.append(
                    "\t".join(
                        "\n".join(paragraph_text(p) for p in cell.findall("w:p", ns))
                        for cell in row.findall("w:tc", ns)
                    )
                )
            text = "\n".join(rows)
        else:
            continue
        total += 1
        if text.strip():
            records.append(_record(path, text, location))
    return LoadResult(
        records,
        total,
        total - len(records),
        "按正文段落/表格定位，无固定页码；不读取页眉页脚、批注、图片或文本框。",
    )


def load_file(
    path: Path,
    *,
    xlsx_header_rows: dict[str, list[int]] | None = None,
    settings: LocalSettings | None = None,
    page_check=None,
) -> LoadResult:
    """One file's records. ``page_check``, when given, is called before OCR reads each page
    (#34); whatever it raises ends the parse and reaches the caller unchanged."""
    settings = settings or load_settings()
    try:
        path = checked_source(path)
    except (ValueError, OSError):
        raise DocumentLoadError("Invalid source path", code="source_path_invalid") from None
    suffix = path.suffix.lower()
    if suffix not in {".pdf", ".pptx", ".docx", ".xlsx", ".txt", ".md"}:
        raise DocumentLoadError(
            "支持 PDF/PPTX/DOCX/XLSX/TXT/MD；旧版 PPT/DOC/XLS 请先转换为对应新格式"
        )
    checked = None if page_check is None else _carried(page_check)
    try:
        with _quiet_parser():
            package_diagnostics = _validate(path, settings)
            if suffix == ".pptx":
                result = _read_pptx(path)
            elif suffix == ".pdf":
                result = _read_pdf(path, settings, checked)
            elif suffix == ".docx":
                result = _read_docx(path)
            elif suffix == ".xlsx":
                from kb_agent.ingestion.xlsx_documents import read_xlsx

                result = read_xlsx(path, header_rows=xlsx_header_rows, settings=settings)
            else:
                text = path.read_text(encoding="utf-8").strip()
                result = LoadResult(
                    [_record(path, text, "全文")] if text else [],
                    1,
                    0 if text else 1,
                    "读取 UTF-8 文本；按全文内片段定位。",
                )
            result.diagnostics.update(package_diagnostics)
            return result
    except _PageCheckStop as stop:
        raise stop.error from None
    except DocumentLoadError:
        raise
    except Exception as exc:
        kind = type(exc).__name__
        if kind in {"DependencyError", "ImportError", "ModuleNotFoundError"}:
            code = "parser_dependency_missing"
        elif suffix == ".pdf" and kind in {"PdfReadError", "PdfStreamError", "EmptyFileError"}:
            code = "pdf_structure_error"
        else:
            code = "parse_error"
        raise DocumentLoadError(
            f"{path.name} 解析失败（{type(exc).__name__}），请检查格式、编码和文件完整性", code=code
        ) from None


def read_header_config(path: Path, *, settings=None):
    import json

    try:
        path = checked_source(path)
        if path.suffix.casefold() != ".json":
            raise ValueError
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("expected an object")
        return config
    except Exception:
        raise DocumentLoadError("无法读取表头 JSON 配置") from None


def main(*, diagnostic_stream=None, protocol_stream=None) -> int:
    log = RunLog("parser", stream=diagnostic_stream)
    parser = LogArgumentParser(log=log, description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, help="显式本机 TOML；可收紧解析大小上限")
    parser.add_argument(
        "--xlsx-headers",
        type=Path,
        help='本机 JSON 表头配置，如 {"Sheet1": [2, 3]}；仅适用单个 XLSX',
    )
    with redirect_stdout(protocol_stream if protocol_stream is not None else sys.stdout):
        args = parser.parse_args()
    if args.xlsx_headers and (len(args.paths) != 1 or args.paths[0].suffix.lower() != ".xlsx"):
        parser.error("--xlsx-headers requires one XLSX file")
    try:
        with log.step("run"):
            with log.step("config"):
                settings = load_settings(args.config)
            headers = None
            if args.xlsx_headers:
                with log.step("headers"):
                    headers = read_header_config(args.xlsx_headers, settings=settings)
            failed = False
            for path in args.paths:
                try:
                    with log.step("parse") as metrics:
                        result = load_file(path, xlsx_header_rows=headers, settings=settings)
                        metrics.count = len(result.records)
                        print(
                            f"{path.name}：提取 {len(result.records)} 条文本记录，"
                            f"{result.total_units - result.skipped_units}/{result.total_units} "
                            "个位置有文本，"
                            f"{result.skipped_units} 个位置无可提取文字，"
                            f"共 {sum(len(r['text']) for r in result.records)} 字符",
                            file=protocol_stream,
                        )
                        print(result.note, file=protocol_stream)
                        if not result.records:
                            print("未提取到正文，不能作为已完成入库。", file=protocol_stream)
                            raise LogFailure("NO_TEXT")
                except LogFailure:
                    failed = True
                except DocumentLoadError as exc:
                    print(f"{path.name}：{exc}", file=protocol_stream)
                    failed = True
                except Exception:
                    print(
                        f"{path.name}：解析失败，请检查格式、大小和文件完整性。",
                        file=protocol_stream,
                    )
                    failed = True
            if failed:
                raise LogFailure("FILES_FAILED")
        return 0
    except (ConfigError, DocumentLoadError):
        raise SystemExit(2) from None
    except KeyboardInterrupt:
        return 130
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(run_isolated_cli(main, "parser"))
