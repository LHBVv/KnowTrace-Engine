"""Self-authored PDFs: OCR reads only pages without a text layer, and only when on (#34).

A stand-in engine replaces RapidOCR, so no OCR package, model or network is needed; the
pages are still rendered by the real PDFium (pypdfium2, a pdfplumber dependency).
"""

import hashlib
import socket
import sys
from pathlib import Path

import pytest
from pdf_table_fixtures import Page, Text, financial_table, write_pdf
from test_import_pipeline import ImportEmbedding
from test_persistent_index import FakeFactory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import kb_agent.ingestion.parse_source as parsing
from kb_agent.config import LocalSettings
from kb_agent.evaluation import material_preparation as prep
from kb_agent.ingestion import import_pipeline, ocr, pdf_documents
from kb_agent.ingestion.import_pipeline import (
    ImportCancelled,
    ImportRunner,
    parser_version,
    pipeline_spec,
)
from kb_agent.ingestion.import_source import ImportFailure, classify_parse
from kb_agent.ingestion.load_documents import DocumentLoadError, load_file
from kb_agent.ingestion.parse_source import parse_source, skipped_content
from kb_agent.retrieval.local_demo import make_chunks
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage.catalog import Catalog

# The note of a PDF parse before OCR existed; with OCR off it must not change.
NOTE_BEFORE_OCR = (
    "保留 PDF 原文字层；表格按行保存原始单元格、坐标、合并来源与候选表头。"
    "表格行前缀抄录多数页共有的页眉作为文档身份，没有就不写；"
    "单位和期间只取邻近原文，未知不猜；跨页仅在几何、表头与续表条件一致时连接。"
    "自动表格/表头识别须核对，数字不换算；未检测表格仍保留原文，扫描件未做 OCR。"
)
VERSION_BEFORE_OCR = (
    "load-documents-v4:pdf-tables-v5:pptx-structured-text-v1:xlsx-default-headers-v1"
)
LIMITATIONS_BEFORE_OCR = "Text extraction only; no OCR; location is the parser's recorded location."
OCR_ON = dict(ocr="rapidocr", ocr_threads=3)


def box(left, top, width=200, height=30):
    return ((left, top), (left + width, top), (left + width, top + height), (left, top + height))


LINES = [
    ocr.OcrLine("营业收入 1,234.00", 0.97, box(100, 300)),
    ocr.OcrLine("自编扫描页标题", 0.99, box(100, 100)),
    ocr.OcrLine("模糊的一行", 0.31, box(100, 500)),
]
OCR_TEXT = f"自编扫描页标题\n营业收入 1,234.00\n{ocr.LOW_CONFIDENCE_MARK}模糊的一行"


class StandInEngine:
    """Returns fixed lines; ``fail`` lists the calls (1-based) that raise instead."""

    def __init__(self, lines=LINES, fail=()):
        self.lines, self.fail, self.sizes = lines, set(fail), []

    def read(self, image):
        self.sizes.append(image.size)
        if len(self.sizes) in self.fail:
            raise RuntimeError("synthetic unsafe marker")
        return list(self.lines)


@pytest.fixture
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def engine(monkeypatch):
    stand_in, started = StandInEngine(), []

    def start(name, *, threads):
        started.append((name, threads))
        return stand_in

    monkeypatch.setattr(ocr, "engine", start)
    stand_in.started = started
    return stand_in


def scanned_middle_page(path):
    """Two table pages around one page without a text layer (an image-only page)."""
    pages = [
        financial_table(title="自编第 1 页利润表"),
        Page(),
        financial_table(title="自编第 3 页"),
    ]
    return write_pdf(path, pages)


def whole_pages(result):
    return [record for record in result.records if "pdf_table_id" not in record]


def test_ocr_off_never_starts_an_engine_and_parses_as_before(tmp_path, monkeypatch):
    path = scanned_middle_page(tmp_path / "synthetic-scan.pdf")
    monkeypatch.setattr(ocr, "engine", lambda *a, **k: pytest.fail("OCR started while off"))
    for result in (load_file(path), load_file(path, settings=LocalSettings())):
        assert [record["page"] for record in whole_pages(result)] == [1, 3]
        assert (result.total_units, result.skipped_units) == (3, 1)
        assert result.note == NOTE_BEFORE_OCR
        assert all("context_prefix" not in record for record in whole_pages(result))
        assert {key: result.diagnostics[key] for key in result.diagnostics if "ocr" in key} == {
            "pdf_ocr_pages": 0,
            "pdf_ocr_pages_failed": 0,
            "pdf_ocr_low_confidence_lines": 0,
        }


def test_ocr_reads_only_the_page_without_a_text_layer(tmp_path, engine, no_network):
    path = scanned_middle_page(tmp_path / "synthetic-scan.pdf")
    off = load_file(path, settings=LocalSettings())
    on = load_file(path, settings=LocalSettings(**OCR_ON))
    assert engine.started == [("rapidocr", 3)]
    # Rendered once, the long side at OCR_LONG_SIDE (a 612 x 792 point page).
    assert engine.sizes == [(1546, 2000)]
    recognized = [
        row for row in on.records if row.get("context_prefix") == pdf_documents.OCR_PREFIX
    ]
    assert len(recognized) == 1
    record = recognized[0]
    assert record["text"] == pdf_documents.OCR_PREFIX + OCR_TEXT
    assert (record["location"], record["page"]) == ("第 2 页", 2)
    reference = whole_pages(off)[0]
    assert {key: record[key] for key in ("source", "source_path", "source_id")} == {
        key: reference[key] for key in ("source", "source_path", "source_id")
    }
    page_fields = {"text", "source", "source_path", "source_id", "location", "page"}
    assert set(record) == page_fields | {"context_prefix"}
    # Every record of a page with a text layer is unchanged, in the same order.
    assert [row for row in on.records if row is not record] == off.records
    assert [row["page"] for row in on.records].index(2) == [
        row["page"] for row in off.records
    ].index(3)
    assert (on.total_units, on.skipped_units) == (3, 0)
    assert {key: on.diagnostics[key] for key in on.diagnostics if "ocr" in key} == {
        "pdf_ocr_pages": 1,
        "pdf_ocr_pages_failed": 0,
        "pdf_ocr_low_confidence_lines": 1,
        "pdf_ocr_thin_pages": 0,
    }
    assert "没有文字层的页由 OCR 识别" in on.note and "扫描件未做 OCR" not in on.note
    assert "1 页没有文字层，已由 OCR 识别出文字" in on.note
    assert f"1 行 OCR 识别置信度低或数字分组异常，已在行前标“{ocr.LOW_CONFIDENCE_MARK}”" in on.note

    class Characters:
        def encode(self, text, **_):
            return list(text)

    chunks = make_chunks([record], Characters(), 8192)
    assert chunks and all(chunk["text"].startswith(pdf_documents.OCR_PREFIX) for chunk in chunks)


def test_a_page_with_table_rows_but_no_page_text_is_not_read_by_ocr(tmp_path, engine, monkeypatch):
    # Only pages that would count as without text are read: here pypdf yields no text for
    # page 2, yet its table still gives rows, so OCR reads page 3 alone.
    pages = [
        financial_table(title="自编第 1 页利润表"),
        financial_table(title="自编第 2 页"),
        Page(),
    ]
    path = write_pdf(tmp_path / "synthetic-rows.pdf", pages)
    page_text = pdf_documents._page_text

    def no_text_on_page_two(original, page, diagnostics):
        return "" if page.page_number == 2 else page_text(original, page, diagnostics)

    monkeypatch.setattr(pdf_documents, "_page_text", no_text_on_page_two)
    off = load_file(path, settings=LocalSettings())
    on = load_file(path, settings=LocalSettings(**OCR_ON))
    assert (off.skipped_units, on.skipped_units) == (1, 0)
    assert len(engine.sizes) == 1 and on.diagnostics["pdf_ocr_pages"] == 1
    assert [row for row in on.records if row["page"] == 2] == [
        row for row in off.records if row["page"] == 2
    ]
    assert all("pdf_table_id" in row for row in on.records if row["page"] == 2)
    assert [
        row["page"] for row in on.records if "context_prefix" in row and "pdf_table_id" not in row
    ] == [3]


def test_ocr_text_never_changes_the_running_heading_of_table_rows(tmp_path, engine):
    # Three table pages share a heading; four image-only pages would outvote it if their
    # text were counted, and the rows' "文档（页眉）" prefix would change.
    title = "自编股份有限公司2025年年度报告"
    pages = [financial_table(title=title)] * 3 + [Page()] * 4
    path = write_pdf(tmp_path / "synthetic-mixed.pdf", pages)
    off = load_file(path, settings=LocalSettings())
    on = load_file(path, settings=LocalSettings(**OCR_ON))
    rows = [record for record in on.records if "pdf_table_id" in record]
    assert rows and rows == [record for record in off.records if "pdf_table_id" in record]
    assert all(f"文档（页眉）：{title}" in row["context_prefix"] for row in rows)
    assert on.diagnostics["pdf_ocr_pages"] == 4 and len(engine.sizes) == 4


def test_a_page_whose_ocr_fails_is_counted_as_skipped_and_others_still_read(tmp_path, monkeypatch):
    stand_in = StandInEngine(fail={1})
    monkeypatch.setattr(ocr, "engine", lambda name, *, threads: stand_in)
    pages = [financial_table(title="自编第 1 页利润表"), Page(), Page()]
    path = write_pdf(tmp_path / "synthetic-failure.pdf", pages)
    result = load_file(path, settings=LocalSettings(**OCR_ON))
    assert [record["page"] for record in whole_pages(result)] == [1, 3]
    assert (result.diagnostics["pdf_ocr_pages"], result.diagnostics["pdf_ocr_pages_failed"]) == (
        1,
        1,
    )
    assert result.skipped_units == 1
    assert "1 页没有文字层，OCR 识别失败，未提取文字" in result.note
    assert "synthetic unsafe marker" not in repr(result)
    assert skipped_content(result.diagnostics)["pdf_ocr_pages_failed"] == 1
    settings = LocalSettings(data_dir=tmp_path / "home", **OCR_ON)
    stand_in.sizes.clear()
    parsed = parse_source(path, settings=settings, reuse_digest=None)
    assert parsed["skipped"]["pdf_ocr_pages_failed"] == 1


def test_a_page_ocr_finds_no_text_on_stays_a_page_without_text(tmp_path, monkeypatch):
    stand_in = StandInEngine(lines=[ocr.OcrLine("  ", 0.99, box(0, 0))])
    monkeypatch.setattr(ocr, "engine", lambda name, *, threads: stand_in)
    path = scanned_middle_page(tmp_path / "synthetic-blank.pdf")
    result = load_file(path, settings=LocalSettings(**OCR_ON))
    assert [record["page"] for record in whole_pages(result)] == [1, 3]
    assert result.skipped_units == 1
    assert (result.diagnostics["pdf_ocr_pages"], result.diagnostics["pdf_ocr_pages_failed"]) == (
        0,
        0,
    )


def scanned_pages(path, count):
    """One table page, then ``count`` pages without a text layer."""
    return write_pdf(path, [financial_table(title="自编第 1 页利润表"), *[Page()] * count])


def test_the_page_check_runs_before_each_page_ocr_reads_and_never_while_off(
    tmp_path, engine, monkeypatch
):
    path = scanned_pages(tmp_path / "synthetic-scan.pdf", 2)
    events = []
    read = engine.read
    monkeypatch.setattr(engine, "read", lambda image: events.append("read") or read(image))

    def check():
        events.append("check")

    off = load_file(path, settings=LocalSettings(), page_check=check)
    assert events == [] and off.records == load_file(path, settings=LocalSettings()).records
    on = load_file(path, settings=LocalSettings(**OCR_ON), page_check=check)
    assert events == ["check", "read", "check", "read"]
    assert on.records == load_file(path, settings=LocalSettings(**OCR_ON)).records
    # Pages with a text layer, and other formats, need no OCR and no check.
    events.clear()
    text_only = write_pdf(tmp_path / "synthetic-text.pdf", [financial_table()])
    plain = tmp_path / "synthetic.txt"
    plain.write_text("自编正文。", encoding="utf-8")
    for source in (text_only, plain):
        load_file(source, settings=LocalSettings(**OCR_ON), page_check=check)
    assert events == []


def test_what_the_page_check_raises_ends_the_parse_unchanged_before_the_next_page(tmp_path, engine):
    path = scanned_pages(tmp_path / "synthetic-scan.pdf", 3)

    class SyntheticStop(Exception):
        pass

    def stop_second():
        if engine.sizes:
            raise SyntheticStop

    def cancel_second():
        if engine.sizes:
            raise ImportCancelled()

    with pytest.raises(SyntheticStop):
        load_file(path, settings=LocalSettings(**OCR_ON), page_check=stop_second)
    # Page 3 was never rendered or read, and the stop is not a failed page.
    assert len(engine.sizes) == 1
    engine.sizes.clear()
    # An ImportFailure is a ValueError too, yet it is not mapped to a parse error.
    with pytest.raises(ImportCancelled):
        load_file(path, settings=LocalSettings(**OCR_ON), page_check=cancel_second)
    assert len(engine.sizes) == 1


@pytest.fixture
def slow_engine(monkeypatch):
    """A stand-in engine whose every read takes 25 s of a fake clock."""
    stand_in, now = StandInEngine(), [0.0]
    read = stand_in.read

    def slow(image):
        now[0] += 25
        return read(image)

    stand_in.read, stand_in.now = slow, now
    monkeypatch.setattr(ocr, "engine", lambda name, *, threads: stand_in)
    return stand_in


def test_each_page_ocr_reads_brings_its_own_time_to_the_parse_deadline(tmp_path, slow_engine):
    path = scanned_pages(tmp_path / "synthetic-scan.pdf", 3)
    home = tmp_path / "home"
    now = slow_engine.now
    # Three pages take 75 s, far past the file's 10 s, but each brings 30 s of its own.
    settings = LocalSettings(data_dir=home, parse_timeout_seconds=10, **OCR_ON)
    parsed = parse_source(path, settings=settings, reuse_digest=None, clock=lambda: now[0])
    recognized = [
        r for r in parsed["records"] if r.get("context_prefix") == pdf_documents.OCR_PREFIX
    ]
    assert (len(recognized), len(slow_engine.sizes), now[0]) == (3, 3, 75)
    # At 5 s a page, the check before page 3 finds 25 s spent of 10 + 5 + 5.
    now[0] = 0.0
    slow_engine.sizes.clear()
    tight = LocalSettings(
        data_dir=home, parse_timeout_seconds=10, ocr_page_timeout_seconds=5, **OCR_ON
    )
    with pytest.raises(ImportFailure) as caught:
        parse_source(path, settings=tight, reuse_digest=None, clock=lambda: now[0])
    assert (caught.value.code, caught.value.state) == ("IMPORT_PARSE_TIMEOUT", "retryable_failed")
    assert len(slow_engine.sizes) == 1
    assert not list((home / "storage" / "import-staging").iterdir())


def test_a_stop_request_takes_effect_between_the_pages_ocr_reads(tmp_path, slow_engine):
    path = scanned_pages(tmp_path / "synthetic-scan.pdf", 3)
    home = tmp_path / "home"
    settings = LocalSettings(data_dir=home, **OCR_ON)

    def check():
        if slow_engine.sizes:
            raise ImportCancelled()

    with pytest.raises(ImportFailure) as caught:
        parse_source(path, settings=settings, reuse_digest=None, check=check)
    assert (caught.value.code, len(slow_engine.sizes)) == ("IMPORT_CANCELLED", 1)
    assert not list((home / "storage" / "import-staging").iterdir())


def test_ocr_on_without_its_package_fails_the_document_with_a_clear_code(tmp_path, monkeypatch):
    import importlib.metadata

    original = importlib.metadata.version

    def version(name):
        if name == "rapidocr":
            raise importlib.metadata.PackageNotFoundError(name)
        return original(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(ocr, "_started", {})
    path = scanned_middle_page(tmp_path / "synthetic-scan.pdf")
    with pytest.raises(DocumentLoadError) as caught:
        load_file(path, settings=LocalSettings(**OCR_ON))
    assert caught.value.code == "ocr_unavailable"
    assert "没有安装 OCR 组件" in str(caught.value)
    failure = classify_parse(caught.value)
    assert (failure.code, failure.state) == ("IMPORT_OCR_UNAVAILABLE", "retryable_failed")
    settings = LocalSettings(data_dir=tmp_path / "home", **OCR_ON)
    with pytest.raises(ImportFailure, match="IMPORT_OCR_UNAVAILABLE"):
        parse_source(path, settings=settings, reuse_digest=None)
    # A PDF whose every page has a text layer needs no engine and parses as with OCR off.
    text_only = write_pdf(tmp_path / "synthetic-text.pdf", [financial_table()])
    assert load_file(text_only, settings=LocalSettings(**OCR_ON)).records == (
        load_file(text_only, settings=LocalSettings()).records
    )


def test_the_parser_fingerprint_is_unchanged_off_and_names_the_engine_on(tmp_path, monkeypatch):
    assert import_pipeline.PARSER_VERSION == VERSION_BEFORE_OCR
    assert parser_version(LocalSettings()) == VERSION_BEFORE_OCR
    on = f"{VERSION_BEFORE_OCR}:ocr-rapidocr3.10.0-ppocrv6-small-onnx-cpu-v3"
    assert parser_version(LocalSettings(**OCR_ON)) == on
    # The thread count and the per-page time change no result: not in the fingerprint.
    assert parser_version(LocalSettings(ocr="rapidocr", ocr_threads=1)) == on
    assert parser_version(LocalSettings(ocr_page_timeout_seconds=600)) == VERSION_BEFORE_OCR
    assert parser_version(LocalSettings(**OCR_ON, ocr_page_timeout_seconds=5)) == on
    embedder = ImportEmbedding()
    assert pipeline_spec(embedder, LocalSettings())["parser_version"] == VERSION_BEFORE_OCR
    assert pipeline_spec(embedder, LocalSettings(**OCR_ON))["parser_version"] == on

    # Evaluation snapshots record the same fingerprint as imports.
    monkeypatch.setattr(prep, "ROOT", tmp_path)
    monkeypatch.setattr(prep, "main_checkout", lambda: tmp_path)
    source = tmp_path / "synthetic.txt"
    source.write_text("自编正文。", encoding="utf-8")
    request = dict(
        protocol="quality-sources-v1",
        source_category="synthetic",
        authorization_reference="self-authored test fixture",
        documents=[dict(id="doc1", family_id="synthetic", path=str(source))],
    )
    for name, settings, expected, limitations in (
        ("off", LocalSettings(), VERSION_BEFORE_OCR, LIMITATIONS_BEFORE_OCR),
        (
            "on",
            LocalSettings(**OCR_ON),
            on,
            "Text extraction; PDF pages without a text layer read by OCR (rapidocr 3.10.0, "
            "CPU); location is the parser's recorded location.",
        ),
    ):
        snapshot = prep.snapshot_sources(
            request,
            settings=settings,
            manifest_sha256="1" * 64,
            directory=tmp_path / "output" / name,
        )
        assert snapshot["parser_version"] == expected
        # Frozen snapshots hash this text: with OCR off it never changes.
        assert snapshot["limitations"] == limitations


@pytest.fixture
def library(tmp_path):
    source = tmp_path / "self-authored"
    source.mkdir()
    home = tmp_path / "home"
    with Catalog(home, initialize=True) as catalog:
        yield catalog, source, home


def runner(catalog, home, **settings):
    return ImportRunner(
        catalog,
        LocalSettings(data_dir=home, **settings),
        ImportEmbedding(),
        indexes=IndexStore(home, client_factory=FakeFactory()),
    )


def test_turning_ocr_on_parses_imported_files_again_through_a_new_job(library, engine, monkeypatch):
    catalog, source, home = library
    pages = [Page(text=(Text("自编正文页", 50, 90),)), Page()]
    path = write_pdf(source / "synthetic-scan.pdf", pages)
    off = runner(catalog, home)
    job = off.jobs.create(source, [path.name], off.spec)
    assert off.run(job)["state"] == "succeeded"
    identity = off.jobs.items(job)[0]["doc_id"]
    assert [row["page"] for row in catalog.snapshot().records()] == [1]
    assert engine.sizes == []

    reuse = []
    original = parsing.parse_source

    def watched(*args, **kwargs):
        if not kwargs.get("verify_only"):
            reuse.append(kwargs["reuse_digest"])
        return original(*args, **kwargs)

    on = runner(catalog, home, **OCR_ON)
    on.parser = watched
    status = on.run(on.jobs.create(source, [path.name], on.spec))
    assert status["state"] == "succeeded"
    assert status["items"][0]["skipped"]["pdf_ocr_pages_failed"] == 0
    # The fingerprint changed, so the unchanged file was parsed again, not reused.
    assert reuse == [None]
    assert catalog.document(identity).current_revision == 2
    records = catalog.snapshot().records()
    assert [row["page"] for row in records] == [1, 2]
    assert records[1]["text"] == pdf_documents.OCR_PREFIX + OCR_TEXT
    assert {row["parser_version"] for row in records} == {parser_version(on.settings)}
    assert [version.parser_version for version in catalog.versions(identity)] == [
        VERSION_BEFORE_OCR,
        parser_version(on.settings),
    ]
    # With OCR still on, the next job reuses that version without parsing.
    monkeypatch.setattr(parsing, "load_file", lambda *a, **k: pytest.fail("parsed again"))
    assert on.run(on.jobs.create(source, [path.name], on.spec))["state"] == "succeeded"
    assert reuse[-1] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert catalog.document(identity).current_revision == 2
    assert len(engine.sizes) == 1


def with_image(path, page_number, bounds):
    """The PDF at ``path`` with a blank image drawn over ``bounds`` (left, bottom, right, top)
    of one page, written by PDFium the way a scanner's PDF lays an image on a page."""
    import pypdfium2
    from PIL import Image

    document = pypdfium2.PdfDocument(str(path))
    page = document[page_number - 1]
    image = pypdfium2.PdfImage.new(document)
    image.set_bitmap(pypdfium2.PdfBitmap.from_pil(Image.new("RGB", (60, 80), "white")))
    left, bottom, right, top = bounds
    image.set_matrix(
        pypdfium2.PdfMatrix().scale(right - left, top - bottom).translate(left, bottom)
    )
    page.insert_obj(image)
    page.gen_content()
    target = path.with_name(f"image-{path.name}")
    document.save(str(target))
    page.close()
    document.close()
    return target


def thin_pages(tmp_path):
    """Page 1 an ordinary text page; pages 2 and 3 a single caption line, page 2 over images
    covering most of it (a scanned certificate), page 3 over a small logo."""
    path = write_pdf(
        tmp_path / "synthetic-thin.pdf",
        [
            financial_table(title="自编第 1 页利润表"),
            Page(text=(Text("自编证照复印件", 50, 740),)),
            Page(text=(Text("自编页脚说明", 50, 740),)),
        ],
    )
    # Page 2: a certificate scanned in two halves, together most of the page.
    halves = with_image(with_image(path, 2, (40, 420, 570, 720)), 2, (40, 100, 570, 400))
    return with_image(halves, 3, (40, 600, 140, 700))


def test_a_thin_text_layer_over_a_large_image_is_read_by_ocr(tmp_path, engine, no_network):
    path = thin_pages(tmp_path)
    off = load_file(path, settings=LocalSettings())
    on = load_file(path, settings=LocalSettings(**OCR_ON))
    assert engine.sizes == [(1546, 2000)]  # Page 2 only; page 3's image is small.
    by_page = {row["page"]: row for row in whole_pages(on)}
    # The caption line stays first, so a cover's metadata reads as before; OCR text follows.
    assert by_page[2]["text"] == pdf_documents.THIN_PREFIX + "自编证照复印件\n" + OCR_TEXT
    assert by_page[2]["context_prefix"] == pdf_documents.THIN_PREFIX
    # The other pages read as with OCR off.
    assert [row for row in on.records if row["page"] != 2] == [
        row for row in off.records if row["page"] != 2
    ]
    assert by_page[3]["text"] == "自编页脚说明"
    assert (on.total_units, on.skipped_units) == (off.total_units, off.skipped_units) == (3, 0)
    assert on.diagnostics["pdf_ocr_thin_pages"] == 1 and on.diagnostics["pdf_ocr_pages"] == 0
    assert "1 页文字层只有几行、主体是图片，也已由 OCR 识别" in on.note
    # Off, no engine starts and the diagnostics hold no thin-page count.
    assert "pdf_ocr_thin_pages" not in off.diagnostics
    assert "文字层只有几行" not in off.note


def test_a_thin_page_whose_recognition_fails_keeps_its_text_layer(tmp_path, engine, no_network):
    engine.fail = {1}
    on = load_file(thin_pages(tmp_path), settings=LocalSettings(**OCR_ON))
    by_page = {row["page"]: row for row in whole_pages(on)}
    assert by_page[2]["text"] == "自编证照复印件" and "context_prefix" not in by_page[2]
    assert on.diagnostics["pdf_ocr_pages_failed"] == 1
    assert on.diagnostics["pdf_ocr_thin_pages"] == 0
