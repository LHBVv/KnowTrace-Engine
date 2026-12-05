"""Explicit parsing configuration and CLI diagnostics, using only synthetic files."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import ConfigError, LocalSettings, load_settings
from kb_agent.ingestion import load_documents as loader


class ParsingCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic-parsing-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "local.toml"
        self.marker = "SYNTHETIC-PRIVATE"

    def invoke(self, module, args):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["synthetic", *map(str, args)]),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            try:
                code = module.main()
            except SystemExit as exc:
                code = exc.code
        events = [json.loads(line) for line in err.getvalue().splitlines()]
        self.assertNotIn(self.marker, err.getvalue())
        self.assertNotIn(str(self.root), err.getvalue())
        return code, out.getvalue(), events

    def test_invalid_resource_values_and_output_paths_fail_closed(self):
        for text in (
            "max_file_bytes = 0",
            "max_file_bytes = true",
            "max_file_bytes = 209715201",
            "max_office_uncompressed_bytes = 536870913",
            "max_office_uncompressed_bytes = -1",
            "parse_timeout_seconds = 0",
            "parse_timeout_seconds = 601",
            'parse_timeout_seconds = "20"',
            'data_dir = "NUL"',
            "data_dir = '\\\\synthetic.invalid\\share'",
        ):
            with self.subTest(text=text):
                self.config.write_text(text, encoding="utf-8")
                with self.assertRaises(ConfigError):
                    load_settings(self.config)

    def test_file_limit_stops_before_body_read_and_office_limit_before_extraction(self):
        text = self.root / "synthetic.txt"
        text.write_text("synthetic oversized text", encoding="utf-8")
        with (
            patch.object(Path, "read_text") as read,
            self.assertRaises(loader.DocumentLoadError) as caught,
        ):
            loader.load_file(text, settings=LocalSettings(max_file_bytes=1))
        read.assert_not_called()
        self.assertEqual(caught.exception.code, "file_size_limit")
        office = self.root / "synthetic.docx"
        with ZipFile(office, "w") as archive:
            archive.writestr("word/document.xml", "synthetic content")
        with (
            patch.object(loader, "_read_docx") as parse,
            self.assertRaises(loader.DocumentLoadError) as caught,
        ):
            loader.load_file(
                office,
                settings=LocalSettings(max_office_uncompressed_bytes=1),
            )
        parse.assert_not_called()
        self.assertEqual(caught.exception.code, "office_size_limit")

    def test_parser_continues_mixed_files_and_keeps_diagnostics_anonymous(self):
        good, empty, bad = [
            self.root / (self.marker + name) for name in ("good.txt", "empty.txt", "bad.docx")
        ]
        good.write_text(self.marker, encoding="utf-8")
        empty.write_text("", encoding="utf-8")
        bad.write_bytes(self.marker.encode())
        code, out, events = self.invoke(loader, [empty, bad, good])
        self.assertEqual(code, 1)
        self.assertIn(good.name, out)
        failures = [e["error_code"] for e in events if e["outcome"] == "failed"]
        self.assertEqual(failures, ["NO_TEXT", "PARSE_FAILED", "FILES_FAILED"])
        self.assertEqual(
            sum(e["stage"] == "parse" and e["outcome"] == "completed" for e in events), 1
        )
        self.config.write_text("max_file_bytes = 1", encoding="utf-8")
        code, _, events = self.invoke(loader, [good, "--config", self.config])
        self.assertEqual(code, 1)
        self.assertEqual(events[-2]["error_code"], "PARSE_FAILED")

    def test_pptx_counts_text_pages_separately_from_multiple_records(self):
        from pptx import Presentation
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE
        from pptx.util import Inches

        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        slide.shapes.add_textbox(0, 0, Inches(4), Inches(1)).text = self.marker
        values = CategoryChartData()
        values.categories = ["自编期间"]
        values.add_series("自编数值", [12])
        slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(4), Inches(3), values)
        slide.notes_slide.notes_text_frame.text = self.marker + " notes"
        presentation.slides.add_slide(presentation.slide_layouts[6])
        path = self.root / "synthetic-counts.pptx"
        presentation.save(path)
        code, out, events = self.invoke(loader, [path])
        self.assertEqual(code, 0)
        self.assertIn("提取 3 条文本记录，1/2 个位置有文本", out)
        self.assertNotIn(self.marker, out)

    def test_pdf_counts_rows_separately_from_physical_pages(self):
        from pdf_table_fixtures import financial_table, write_pdf

        path = write_pdf(self.root / "synthetic-table-counts.pdf", [financial_table()])
        code, out, events = self.invoke(loader, [path])
        self.assertEqual(code, 0)
        self.assertIn("提取 5 条文本记录，1/1 个位置有文本", out)
        self.assertNotIn("1,234.00", out)
        self.assertEqual(events[-1]["outcome"], "completed")

    def test_pdf_table_skip_note_is_visible_without_raw_error_content(self):
        from pdf_table_fixtures import financial_table, write_pdf

        from kb_agent.ingestion import pdf_documents

        path = write_pdf(self.root / "synthetic-table-error.pdf", [financial_table()])
        with patch.object(pdf_documents, "find_page_tables", side_effect=ValueError(self.marker)):
            code, out, events = self.invoke(loader, [path])
        self.assertEqual(code, 0)
        self.assertIn("1 页的部分或全部表格已跳过，整页文字保留", out)
        self.assertNotIn(self.marker, out)
        self.assertNotIn("1,234.00", out)
        self.assertEqual(events[-1]["outcome"], "completed")

    def test_pptx_invalid_graphic_note_is_visible_without_raw_error_content(self):
        from pptx import Presentation
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE
        from pptx.util import Inches

        from kb_agent.ingestion import pptx_charts
        from kb_agent.ingestion.load_documents import DocumentLoadError

        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        slide.shapes.add_textbox(0, 0, Inches(4), Inches(1)).text = self.marker
        data = CategoryChartData()
        data.categories = ["自编"]
        data.add_series("数值", [12])
        slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(4), Inches(3), data)
        path = self.root / "synthetic-graphic-error.pptx"
        presentation.save(path)
        with patch.object(
            pptx_charts,
            "chart_text",
            side_effect=DocumentLoadError(self.marker, code="pptx_structure_error"),
        ):
            code, out, events = self.invoke(loader, [path])
        self.assertEqual(code, 0)
        self.assertIn("1 个图表或 SmartArt 结构无效，已跳过", out)
        self.assertNotIn(self.marker, out)
        self.assertEqual(events[-1]["outcome"], "completed")


if __name__ == "__main__":
    unittest.main()
