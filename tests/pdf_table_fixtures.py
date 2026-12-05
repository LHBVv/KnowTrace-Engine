"""Self-authored PDF table fixtures drawn with pypdf, without external fonts.

The small CID font and ToUnicode map exist solely to make exact strings and
coordinates extractable. These are parser fixtures, not rendering baselines.
Every generated PDF belongs in a caller-provided temporary/output directory.
With ``unmapped=True`` the font instead declares the Adobe-GB1 character collection
and has no ToUnicode map, the way some typesetting software writes Chinese reports.
"""

from dataclasses import dataclass, replace
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NumberObject,
    TextStringObject,
)


@dataclass(frozen=True)
class Text:
    value: str
    x: float
    top: float
    size: float = 10


@dataclass(frozen=True)
class Cell:
    row: int
    column: int
    text: str
    rowspan: int = 1
    colspan: int = 1


@dataclass(frozen=True)
class Table:
    cells: tuple[Cell, ...]
    widths: tuple[float, ...] = (165, 120, 120)
    heights: tuple[float, ...] = (26, 26, 28, 28)
    x: float = 50
    top: float = 160
    ruled: bool = True


@dataclass(frozen=True)
class Page:
    text: tuple[Text, ...] = ()
    tables: tuple[Table, ...] = ()
    width: float = 612
    height: float = 792
    rotation: int = 0
    crop: tuple[float, float, float, float] | None = None


def _numbers(values):
    return ArrayObject([FloatObject(value) for value in values])


def _gb1_identities(characters):
    """Adobe-GB1 CIDs of the characters, from the table pdfminer itself maps them back with."""
    from pdfminer.cmapdb import CMapDB

    collection = {}
    for cid, character in CMapDB.get_unicode_map("Adobe-GB1", False).cid2unichr.items():
        collection.setdefault(character, cid)
    return {character: collection[character] for character in characters}


def _font(writer, texts, *, unmapped=False):
    characters = sorted(set("".join(texts)) - {"\n", "\r"})
    identities = {character: index for index, character in enumerate(characters, 1)}
    if unmapped:
        identities = _gb1_identities(characters)
    mapping = [
        "/CIDInit /ProcSet findresource begin",
        "12 dict begin begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> def",
        "/CMapName /SyntheticFixtureUnicode def /CMapType 2 def",
        "1 begincodespacerange <0000> <FFFF> endcodespacerange",
    ]
    for start in range(0, len(characters), 100):
        batch = characters[start : start + 100]
        mapping.append(f"{len(batch)} beginbfchar")
        mapping.extend(
            f"<{identities[character]:04X}> <{character.encode('utf-16-be').hex().upper()}>"
            for character in batch
        )
        mapping.append("endbfchar")
    mapping.append("endcmap CMapName currentdict /CMap defineresource pop end end")
    unicode_stream = DecodedStreamObject()
    unicode_stream.set_data("\n".join(mapping).encode("ascii"))
    descriptor = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/FontDescriptor"),
            NameObject("/FontName"): NameObject("/SyntheticFixtureSans"),
            NameObject("/Flags"): NumberObject(4),
            NameObject("/FontBBox"): _numbers((0, -200, 1000, 800)),
            NameObject("/ItalicAngle"): NumberObject(0),
            NameObject("/Ascent"): NumberObject(800),
            NameObject("/Descent"): NumberObject(-200),
            NameObject("/CapHeight"): NumberObject(700),
            NameObject("/StemV"): NumberObject(80),
        }
    )
    descendant = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/CIDFontType2"),
            NameObject("/BaseFont"): NameObject("/SyntheticFixtureSans"),
            NameObject("/CIDSystemInfo"): DictionaryObject(
                {
                    NameObject("/Registry"): TextStringObject("Adobe"),
                    NameObject("/Ordering"): TextStringObject("GB1" if unmapped else "Identity"),
                    NameObject("/Supplement"): NumberObject(0),
                }
            ),
            NameObject("/FontDescriptor"): writer._add_object(descriptor),
            NameObject("/DW"): NumberObject(600),
            NameObject("/CIDToGIDMap"): NameObject("/Identity"),
        }
    )
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type0"),
            NameObject("/BaseFont"): NameObject("/SyntheticFixtureSans"),
            NameObject("/Encoding"): NameObject("/Identity-H"),
            NameObject("/DescendantFonts"): ArrayObject([writer._add_object(descendant)]),
        }
    )
    if not unmapped:
        font[NameObject("/ToUnicode")] = writer._add_object(unicode_stream)
    return writer._add_object(font), identities


def _positions(origin, lengths):
    result = [origin]
    for length in lengths:
        result.append(result[-1] + length)
    return result


def _table_elements(table):
    xs, ys = _positions(table.x, table.widths), _positions(table.top, table.heights)
    occupancy = {}
    texts = []
    for identity, cell in enumerate(table.cells):
        if (
            cell.row < 1
            or cell.column < 1
            or cell.rowspan < 1
            or cell.colspan < 1
            or cell.row + cell.rowspan - 1 > len(table.heights)
            or cell.column + cell.colspan - 1 > len(table.widths)
        ):
            raise ValueError("invalid self-authored fixture cell")
        for row in range(cell.row - 1, cell.row + cell.rowspan - 1):
            for column in range(cell.column - 1, cell.column + cell.colspan - 1):
                if (row, column) in occupancy:
                    raise ValueError("overlapping self-authored fixture cells")
                occupancy[row, column] = identity
        texts.append(Text(cell.text, xs[cell.column - 1] + 5, ys[cell.row - 1] + 5))
    lines = []
    if table.ruled:
        for row, y in enumerate(ys):
            for column in range(len(table.widths)):
                if row in {0, len(table.heights)} or occupancy.get(
                    (row - 1, column), (row - 1, column)
                ) != occupancy.get((row, column), (row, column)):
                    lines.append((xs[column], y, xs[column + 1], y))
        for column, x in enumerate(xs):
            for row in range(len(table.heights)):
                if column in {0, len(table.widths)} or occupancy.get(
                    (row, column - 1), (row, column - 1)
                ) != occupancy.get((row, column), (row, column)):
                    lines.append((x, ys[row], x, ys[row + 1]))
    return texts, lines


def write_pdf(path: Path, pages: tuple[Page, ...] | list[Page], *, unmapped=False) -> Path:
    """Draw deterministic physical text and table rules without office software."""
    path = Path(path)
    expanded = []
    for page in pages:
        text, lines = list(page.text), []
        for table in page.tables:
            table_text, table_lines = _table_elements(table)
            text.extend(table_text)
            lines.extend(table_lines)
        expanded.append((page, text, lines))
    writer = PdfWriter()
    font, identities = _font(
        writer, [item.value for _, texts, _ in expanded for item in texts], unmapped=unmapped
    )
    for specification, texts, lines in expanded:
        page = writer.add_blank_page(width=specification.width, height=specification.height)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        commands = ["0.5 w"]
        for x0, top0, x1, top1 in lines:
            commands.append(
                f"{x0:g} {specification.height - top0:g} m "
                f"{x1:g} {specification.height - top1:g} l S"
            )
        for item in texts:
            for line, value in enumerate(item.value.split("\n")):
                encoded = "".join(f"{identities[character]:04X}" for character in value)
                baseline = specification.height - item.top - item.size - line * item.size * 1.2
                commands.append(
                    f"BT /F1 {item.size:g} Tf 1 0 0 1 {item.x:g} {baseline:g} Tm <{encoded}> Tj ET"
                )
        stream = DecodedStreamObject()
        stream.set_data("\n".join(commands).encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        if specification.rotation:
            page.rotate(specification.rotation)
        if specification.crop is not None:
            page[NameObject("/CropBox")] = _numbers(specification.crop)
    writer.add_metadata({"/Title": "Self-authored parser fixture"})
    path.parent.mkdir(parents=True, exist_ok=True)
    writer.write(path)
    return path


def financial_table(*, second_page=False, title="合并利润表", ruled=True):
    """Two real header rows, one horizontal and one vertical merged cell."""
    cells = [
        Cell(1, 1, "项目", rowspan=2),
        Cell(1, 2, "本期与上期金额", colspan=2),
        Cell(2, 2, "2025年度"),
        Cell(2, 3, "2024年度"),
        Cell(3, 1, "营业收入" if not second_page else "营业成本"),
        Cell(3, 2, "1,234.00" if not second_page else "-987.6500"),
        Cell(3, 3, "1,100.00" if not second_page else "876.50"),
        Cell(4, 1, "归母净利润" if not second_page else "研发费用"),
        Cell(4, 2, "12.3400" if not second_page else "42.00"),
        Cell(4, 3, "10.20" if not second_page else "—"),
    ]
    return Page(
        text=(Text(title, 50, 90, 12), Text("报告期：2025年度；单位：万元", 50, 120)),
        tables=(Table(tuple(cells), ruled=ruled),),
    )


def continuation_pages():
    """Repeated merged headers on adjacent pages of one explicitly continued table."""
    previous = financial_table()
    previous = replace(
        previous,
        text=(
            Text("合并利润表", 50, 530, 12),
            Text("报告期：2025年度；单位：万元", 50, 560),
        ),
        tables=(replace(previous.tables[0], top=600),),
    )
    return (
        previous,
        financial_table(second_page=True, title="合并利润表（续表）"),
    )


def continuation_away_from_page_edges():
    """A continuation word alone must not merge unrelated physical regions."""
    return (
        financial_table(),
        financial_table(second_page=True, title="合并利润表（续表）"),
    )


def unrelated_pages():
    return (
        financial_table(title="合并利润表"),
        financial_table(second_page=True, title="母公司现金流量表"),
    )


def merged_label_page():
    """One textual row label spans data rows, while all numeric values stay distinct."""
    return Page(
        text=(Text("自编分部资料", 50, 90), Text("单位：万元", 50, 120)),
        tables=(
            Table(
                (
                    Cell(1, 1, "分类"),
                    Cell(1, 2, "2025年度"),
                    Cell(1, 3, "2024年度"),
                    Cell(2, 1, "主营业务", rowspan=2),
                    Cell(2, 2, "10.00"),
                    Cell(2, 3, "8.00"),
                    Cell(3, 2, "20.00"),
                    Cell(3, 3, "18.00"),
                ),
                heights=(26, 28, 28),
            ),
        ),
    )


def merged_numeric_page():
    """A numeric physical cell may span rows but must not become two facts."""
    return Page(
        text=(Text("自编合并数据", 50, 90), Text("单位：万元", 50, 120)),
        tables=(
            Table(
                (
                    Cell(1, 1, "项目"),
                    Cell(1, 2, "2025年度"),
                    Cell(1, 3, "2024年度"),
                    Cell(2, 1, "项目甲"),
                    Cell(2, 2, "12.3400", rowspan=2),
                    Cell(2, 3, "8.00"),
                    Cell(3, 1, "项目乙"),
                    Cell(3, 3, "18.00"),
                ),
                heights=(26, 28, 28),
            ),
        ),
    )


def plain_page():
    return Page(
        text=(
            Text("自编叙述：公司对未来投入保持谨慎。", 50, 80),
            Text("本页没有表格，仅有两段普通叙述。", 50, 105),
        )
    )


def aligned_prose_page():
    """Aligned words can resemble table columns, but carry no financial data."""
    return Page(
        text=tuple(
            Text(value, x, 80 + row * 26)
            for row, values in enumerate(
                (
                    ("主题甲", "公司介绍", "尚无数据"),
                    ("主题乙", "发展策略", "仍在讨论"),
                    ("主题丙", "文化说明", "定性描述"),
                    ("主题丁", "结束说明", "普通段落"),
                )
            )
            for x, value in zip((50, 225, 345), values, strict=True)
        )
    )


def rotated_table_page(rotation=90):
    base = financial_table()
    return Page(text=base.text, tables=base.tables, rotation=rotation)


def cropped_table_page():
    base = financial_table()
    return Page(text=base.text, tables=base.tables, crop=(20, 20, 592, 772))
