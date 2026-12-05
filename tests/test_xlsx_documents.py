"""仅程序生成的 OOXML 测试文件；不访问客户目录、不加载任何模型。"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from xml.sax.saxutils import escape
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.config import LocalSettings
from kb_agent.ingestion.load_documents import DocumentLoadError, load_file
from kb_agent.retrieval.local_demo import DemoError, make_chunks


def write_xlsx(path, sheets):
    """直接构造小型格式夹具，包含公式缓存；不经 Excel 计算或修改客户文件。"""
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    types = '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/></Types>'
    styles = f'''<styleSheet xmlns="{ns}"><numFmts count="3">
      <numFmt numFmtId="164" formatCode="0.0%"/><numFmt numFmtId="165" formatCode="yyyy-mm-dd"/>
      <numFmt numFmtId="166" formatCode="00000"/></numFmts>
      <fonts count="1"><font/></fonts><fills count="1"><fill><patternFill patternType="none"/></fill></fills>
      <borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs>
      <cellXfs count="4"><xf numFmtId="0"/><xf numFmtId="164"/><xf numFmtId="165"/><xf numFmtId="166"/></cellXfs></styleSheet>'''
    with ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        entries, relationships = [], []
        for index, (name, data) in enumerate(sheets, 1):
            entries.append(f'<sheet name="{escape(name)}" sheetId="{index}" r:id="rId{index}"/>')
            relationships.append(
                f'<Relationship Id="rId{index}" Type="{rel}/worksheet" Target="worksheets/sheet{index}.xml"/>'
            )
            archive.writestr(
                f"xl/worksheets/sheet{index}.xml", f'<worksheet xmlns="{ns}">{data}</worksheet>'
            )
        relationships.append(f'<Relationship Id="styles" Type="{rel}/styles" Target="styles.xml"/>')
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>{"".join(entries)}</sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(relationships)
            + "</Relationships>",
        )
        archive.writestr("xl/styles.xml", styles)


def inline(coordinate, text):
    return f'<c r="{coordinate}" t="inlineStr"><is><t>{escape(text)}</t></is></c>'


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=True, **kwargs):
        return list(text) + ([0, 0] if add_special_tokens else [])


class XlsxLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kb-xlsx-test-")
        self.path = Path(self.temp.name) / "synthetic.xlsx"

    def tearDown(self):
        self.temp.cleanup()

    def test_original_rows_multiple_sheets_and_wrong_dimension(self):
        write_xlsx(
            self.path,
            [
                (
                    "自编表",
                    '<dimension ref="A1:A1"/><sheetData><row r="1">'
                    + inline("A1", "表头待确认")
                    + '</row><row r="5">'
                    + inline("C5", "尾部证据")
                    + "</row></sheetData>",
                ),
                (
                    "第二表",
                    '<sheetData><row r="2">' + inline("B2", "独立证据") + "</row></sheetData>",
                ),
            ],
        )
        result = load_file(self.path)
        self.assertEqual(
            [r["location"] for r in result.records],
            ["'自编表'!A1:A1", "'自编表'!C5:C5", "'第二表'!B2:B2"],
        )
        self.assertEqual(result.total_units, 7)
        self.assertEqual(result.skipped_units, 4)
        self.assertEqual(result.diagnostics["unconfirmed_header_sheets"], 2)
        self.assertTrue(all("page" not in r for r in result.records))

    def test_formula_zero_false_missing_error_and_formatting(self):
        data = """<sheetData><row r="1"><c r="A1"><f>1-1</f><v>0</v></c>
          <c r="B1" t="b"><f>FALSE()</f><v>0</v></c><c r="C1"><f>1+1</f><v/></c>
          <c r="D1" t="e"><f>1/0</f><v>#DIV/0!</v></c>
          <c r="E1" s="1"><v>0.125</v></c><c r="F1" s="2"><v>45292</v></c>
          <c r="G1" s="3"><v>12</v></c><c r="H1"><v>0</v></c>
          <c r="I1" t="str"><f>IF(1=1,"","value")</f><v/></c></row></sheetData>"""
        write_xlsx(self.path, [("公式", data)])
        result = load_file(self.path)
        text = result.records[0]["text"]
        for expected in (
            "A1=0 [公式缓存",
            "B1=FALSE",
            "C1=[公式缓存缺失",
            "#DIV/0!",
            "12.5%",
            "2024-01-01",
            "数字格式 00000",
            "H1=0",
        ):
            self.assertIn(expected, text)
        self.assertEqual(result.diagnostics["formula_cells"], 5)
        self.assertEqual(result.diagnostics["cached_formula_cells"], 4)
        self.assertEqual(result.diagnostics["missing_formula_cache"], 1)
        self.assertEqual(result.diagnostics["empty_string_formula_cache"], 1)
        self.assertIn("I1=[公式缓存为空字符串", text)
        self.assertEqual(result.diagnostics["error_cells"], 1)

    def test_explicit_multilevel_headers_survive_every_chunk(self):
        data = (
            '<sheetData><row r="2">'
            + inline("A2", "月份与交付")
            + '</row><row r="3">'
            + inline("A3", "月份")
            + inline("B3", "交付率(%)")
            + '</row><row r="5">'
            + inline("A5", "自编长说明。" * 150 + "末尾线索")
            + '<c r="B5" s="1"><v>0.95</v></c></row></sheetData><mergeCells count="1"><mergeCell ref="A2:B2"/></mergeCells>'
        )
        write_xlsx(self.path, [("交付", data)])
        result = load_file(self.path, xlsx_header_rows={"交付": [2, 3]})
        row = result.records[-1]
        self.assertIn("A2:B2=月份与交付", row["context_prefix"])
        self.assertEqual(row["cell_range"], "A5:B5")
        chunks = make_chunks([row], CharacterTokenizer(), 512)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(any("末尾线索" in item["text"] for item in chunks))
        for item in chunks:
            self.assertTrue(item["text"].startswith(row["context_prefix"]))
            self.assertIn("交付率(%)", item["text"])
            self.assertLessEqual(len(CharacterTokenizer().encode(item["text"])), 512)
            self.assertTrue(
                all(type(v) in (str, int, float, bool) for v in item["metadata"].values())
            )
        self.assertEqual(result.diagnostics["merged_ranges"], 1)

    def test_invalid_or_blank_header_configuration_is_rejected(self):
        write_xlsx(
            self.path,
            [("表", '<sheetData><row r="3">' + inline("A3", "虚构") + "</row></sheetData>")],
        )
        for config in (
            [],
            {"表": [0]},
            {"表": [True]},
            {"表": [3, 3]},
            {"表": [1]},
            {"不存在": [3]},
        ):
            with self.subTest(config=config), self.assertRaises(DocumentLoadError):
                load_file(self.path, xlsx_header_rows=config)

    def test_vertical_text_context_respects_range_and_keeps_original_coordinates(self):
        data = '<sheetData><row r="1">' + inline("A1", "普通标题") + "</row>"
        data += '<row r="2">' + inline("A2", "分类甲") + inline("B2", "首行") + "</row>"
        data += '<row r="3">' + inline("B3", "甲清单") + "</row>"
        data += '<row r="5">' + inline("A5", "分类乙") + inline("B5", "乙首行") + "</row>"
        data += '<row r="6">' + inline("B6", "乙清单") + "</row>"
        data += '<row r="7">' + inline("B7", "范围外") + "</row></sheetData>"
        data += '<mergeCells count="3"><mergeCell ref="A2:A4"/><mergeCell ref="A5:A6"/><mergeCell ref="A1:B1"/></mergeCells>'
        write_xlsx(
            self.path,
            [
                ("甲表", data),
                ("乙表", '<sheetData><row r="3">' + inline("B3", "独立") + "</row></sheetData>"),
            ],
        )
        result = load_file(self.path)
        rows = {(r["worksheet"], r["row"]): r for r in result.records}
        self.assertNotIn(("甲表", 4), rows)  # 不制造全空行。
        row = rows["甲表", 3]
        self.assertEqual(row["location"], "'甲表'!B3:B3")
        self.assertIn("A2:A4=分类甲", row["context_prefix"])
        self.assertEqual(row["text"][len(row["context_prefix"]) :], "B3=甲清单")
        self.assertNotIn("普通标题", row["context_prefix"])
        self.assertIn("A5:A6=分类乙", rows["甲表", 6]["context_prefix"])
        self.assertNotIn("分类甲", rows["甲表", 6]["context_prefix"])
        self.assertNotIn("分类", rows["甲表", 7]["context_prefix"])
        self.assertNotIn("分类", rows["乙表", 3]["context_prefix"])

    def test_merged_numeric_date_boolean_formula_values_are_not_repeated(self):
        data = '<sheetData><row r="1"><c r="A1"><v>7</v></c><c r="B1" t="b"><v>1</v></c>'
        data += '<c r="C1" s="2"><v>45292</v></c><c r="D1"><f>2+3</f><v>5</v></c></row>'
        data += '<row r="2">' + inline("E2", "明细") + "</row></sheetData>"
        data += (
            '<mergeCells count="4">'
            + "".join(f'<mergeCell ref="{c}1:{c}2"/>' for c in "ABCD")
            + "</mergeCells>"
        )
        write_xlsx(self.path, [("表", data)])
        rows = load_file(self.path).records
        self.assertIn("A1:A2=7", rows[0]["text"])
        self.assertIn("2024-01-01", rows[0]["text"])
        self.assertEqual(rows[1]["context_prefix"], "工作表：表\n")

    def test_merged_context_survives_chunks_and_counts_towards_limits(self):
        data = '<sheetData><row r="1">' + inline("A1", "分类甲") + "</row>"
        data += (
            '<row r="2">' + inline("B2", "自编长说明。" * 150 + "尾部线索") + "</row></sheetData>"
        )
        data += '<mergeCells count="1"><mergeCell ref="A1:A2"/></mergeCells>'
        write_xlsx(self.path, [("表", data)])
        record = load_file(self.path).records[-1]
        chunks = make_chunks([record], CharacterTokenizer(), 512)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all("A1:A2=分类甲" in c["text"] for c in chunks))
        self.assertTrue(any("尾部线索" in c["text"] for c in chunks))
        with (
            patch("kb_agent.ingestion.xlsx_documents.MAX_TEXT_CHARACTERS", 950),
            self.assertRaisesRegex(DocumentLoadError, "输出文字"),
        ):
            load_file(self.path)

    def test_overlong_merged_context_fails_without_silent_truncation(self):
        data = '<sheetData><row r="1">' + inline("A1", "长分类" * 170) + "</row>"
        data += (
            '<row r="2">'
            + inline("B2", "明细")
            + '</row></sheetData><mergeCells count="1"><mergeCell ref="A1:A2"/></mergeCells>'
        )
        write_xlsx(self.path, [("表", data)])
        records = load_file(self.path).records
        with self.assertRaises(DemoError):
            make_chunks(records, CharacterTokenizer(), 512)

    def test_empty_sheet_and_limits_are_explicit(self):
        write_xlsx(self.path, [("空表", "<sheetData/>")])
        self.assertEqual(load_file(self.path).diagnostics["empty_sheets"], 1)
        self.assertEqual(load_file(self.path).records, [])
        write_xlsx(
            self.path,
            [("表", '<sheetData><row r="3">' + inline("A3", "虚构") + "</row></sheetData>")],
        )
        with (
            patch("kb_agent.ingestion.xlsx_documents.MAX_ROWS", 2),
            self.assertRaises(DocumentLoadError),
        ):
            load_file(self.path)
        with (
            patch("kb_agent.ingestion.xlsx_documents.MAX_CELLS", 0),
            self.assertRaises(DocumentLoadError),
        ):
            load_file(self.path)

    def test_corruption_does_not_emit_content(self):
        self.path.write_bytes(b"SECRET-CLIENT-MARKER")
        out, err = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            self.assertRaises(DocumentLoadError) as caught,
        ):
            load_file(self.path)
        self.assertEqual(out.getvalue() + err.getvalue(), "")
        self.assertNotIn("SECRET", str(caught.exception))

    def test_overlong_context_fails_instead_of_truncating(self):
        record = dict(
            text="X" * 500 + "data", context_prefix="X" * 500, source_id="synthetic", location="A1"
        )
        with self.assertRaises(DemoError):
            make_chunks([record], CharacterTokenizer(), 512)

    def test_repeated_headers_count_towards_output_limit(self):
        rows = '<row r="1">' + inline("A1", "虚构表头" * 10) + "</row>"
        rows += "".join(f'<row r="{n}">' + inline(f"A{n}", "值") + "</row>" for n in range(2, 9))
        write_xlsx(self.path, [("表", "<sheetData>" + rows + "</sheetData>")])
        with (
            patch("kb_agent.ingestion.xlsx_documents.MAX_TEXT_CHARACTERS", 250),
            self.assertRaisesRegex(DocumentLoadError, "重复表头"),
        ):
            load_file(self.path, xlsx_header_rows={"表": [1]})

    def test_cli_passes_header_configuration_without_running_model(self):
        from kb_agent.retrieval import local_demo

        data = (
            '<sheetData><row r="1">'
            + inline("A1", "单位（天）")
            + '</row><row r="2"><c r="A2"><v>12</v></c></row></sheetData>'
        )
        write_xlsx(self.path, [("表", data)])
        config = self.path.with_suffix(".json")
        config.write_text(json.dumps({"表": [1]}), encoding="utf-8-sig")
        with (
            patch.object(local_demo, "LocalIndex") as index,
            patch.object(local_demo, "configure_offline"),
            patch.object(local_demo, "load_settings", return_value=LocalSettings()),
            patch.object(
                sys,
                "argv",
                [
                    "local_demo.py",
                    "--files",
                    str(self.path),
                    "--xlsx-headers",
                    str(config),
                    "--summary-only",
                ],
            ),
            redirect_stdout(io.StringIO()),
        ):
            index.return_value.chunks = []
            self.assertEqual(local_demo.main(), 0)
            self.assertIn("单位（天）", index.call_args.args[0][-1]["context_prefix"])
            index.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
