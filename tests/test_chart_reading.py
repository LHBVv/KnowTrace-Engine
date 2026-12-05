"""K7.5 #114: charts read into unchecked text records at import."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import LocalSettings
from kb_agent.ingestion import chart_reading
from kb_agent.ingestion.chart_reading import DENSE, MARK, chart_records, figures, record_text
from kb_agent.ingestion.import_pipeline import parser_version

PAGE = dict(source="a.pdf", location="第 3 页", page=3, text="正文", doc_company="甲公司")


def run(pages, read, records=(PAGE,)):
    diagnostics = {}
    added = chart_records(
        pages, list(records), read=read, diagnostics=diagnostics, sleep=lambda _: None
    )
    return added, diagnostics


def test_figures_ignore_separators_and_single_digits():
    assert figures("2012：58,108 亿元，增长 34.6%，第 1 张") == {"2012", "58108", "34.6%"}


def test_a_record_says_it_is_unchecked():
    text = record_text("2012：58.108")
    assert text.startswith(MARK) and "未经核对" in text and "请对照原页" in text
    assert "58.108" in text


def test_a_dense_chart_keeps_its_title_and_no_figures():
    points = "、".join(str(100 + i) for i in range(DENSE + 1))
    text = record_text(f"费用与净利润\n{points}")
    assert "费用与净利润" in text and "请查看原页" in text
    assert "130" not in text


def test_a_chart_page_gains_a_record_with_the_pages_identity():
    added, diagnostics = run([(3, "image")], lambda image: "销售额 17.136")
    assert len(added) == 1
    assert added[0]["location"] == "第 3 页，图表转写" and added[0]["page"] == 3
    assert added[0]["doc_company"] == "甲公司" and added[0]["chart_transcript"] is True
    assert diagnostics == {"chart_pages_read": 1}


def test_a_page_without_a_chart_adds_nothing():
    assert run([(3, "image")], lambda image: "无数据图。")[0] == []


def test_a_failed_call_is_retried_then_only_loses_that_page():
    calls = []

    def read(image):
        calls.append(image)
        if image == "bad" or calls.count("flaky") == 1:
            raise OSError("down")
        return "销售额 17.136"

    pages = [(3, "bad"), (3, "flaky")]
    added, diagnostics = run(pages, read)
    assert len(added) == 1 and calls.count("bad") == 3
    assert diagnostics == {"chart_pages_read": 2, "chart_pages_failed": 1}


def test_a_table_row_does_not_lend_its_table_fields():
    row = dict(PAGE, pdf_table_id="t1")
    added, _ = run([(3, "image")], lambda image: "销售额 17.136", records=(row,))
    assert "pdf_table_id" not in added[0]


def test_the_parser_fingerprint_changes_only_when_on():
    off = LocalSettings(ocr="off")
    on = LocalSettings(ocr="off", chart_reading="on")
    assert chart_reading.VERSION not in parser_version(off)
    assert parser_version(on) == parser_version(off) + ":chart-reading-v1-zai-org/GLM-4.5V"


def test_box_tags_are_taken_out(monkeypatch):
    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return '{"choices":[{"message":{"content":"<|begin_of_box|>销售额<|end_of_box|>"}}]}'.encode()

    class Image:
        def save(self, buffer, _):
            buffer.write(b"png")

    monkeypatch.setenv("K", "x")
    monkeypatch.setattr(chart_reading.urllib.request, "urlopen", lambda *a, **k: Reply())
    settings = SimpleNamespace(
        chart_model="m", chart_base_url="https://x/v1", chart_api_key_env="K"
    )
    assert chart_reading.ask(Image(), settings) == "销售额"
