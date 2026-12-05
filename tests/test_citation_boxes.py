"""#97 (engine side): a cited quote's place on its PDF page, found on demand."""

import hashlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fastapi.testclient import TestClient
from pdf_table_fixtures import Page, Text, financial_table, write_pdf
from test_agent_runtime import pipe  # noqa: F401  (fixture)
from test_import_pipeline import context as import_context  # noqa: F401  (fixture)
from test_library import until
from test_qa_api import FakeGateway

from kb_agent.api.app import create_app
from kb_agent.qa.citation_boxes import citation_boxes, line_boxes, locate, source_file

LINES = ("自编公司营业收入", "同比增长百分之十", "毛利率保持稳定")


def pdf(tmp_path):
    texts = tuple(Text(line, 72, 100 + 20 * n) for n, line in enumerate(LINES))
    return write_pdf(tmp_path / "自编.pdf", [Page(text=texts), Page()])


def test_a_quote_over_two_lines_gets_one_box_per_line(tmp_path):
    path = pdf(tmp_path)
    result = locate(path, 1, "营业收入\n同比 增长")
    assert result["found"] and result["page"] == 1
    assert (result["width"], result["height"]) == (612, 792)
    first, second = result["boxes"]
    assert first[1] < second[1] and first[0] > 72  # starts after 自编公司, the next line below
    assert all(box[0] < box[2] and box[1] < box[3] for box in result["boxes"])


def test_no_match_or_a_missing_page_is_not_a_guess(tmp_path):
    path = pdf(tmp_path)
    assert locate(path, 1, "净利润")["found"] is False
    assert locate(path, 2, "营业收入") == dict(page=2, width=612, height=792, found=False, boxes=[])
    assert locate(path, 9, "营业收入") == dict(page=9, found=False, boxes=[])
    assert locate(path, 1, "  \n ")["found"] is False


def test_line_boxes_merge_characters_of_one_line():
    chars = [
        dict(x0=10, top=100, x1=20, bottom=110),
        dict(x0=20, top=100.5, x1=30, bottom=110),
        dict(x0=10, top=130, x1=20, bottom=140),
    ]
    assert line_boxes(chars) == [[10, 100, 30, 110], [10, 130, 20, 140]]


class Catalog:
    def __init__(self, documents):
        self.documents = documents

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    @contextmanager
    def read_transaction(self):
        yield

    def corpus_descriptor(self):
        return dict(documents=self.documents)


def catalog_for(path):
    document = dict(root_path=str(path.parent), relative_path=path.name, doc_id="d" * 32)
    return lambda settings: Catalog([document])


def citation(path, quote="营业收入同比增长", page=1, **source):
    identifier = hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()
    return dict(
        supporting_quote=quote,
        source=dict(source_id=identifier, source=path.name, location=f"第 {page} 页", page=page)
        | source,
    )


def test_a_citation_is_located_in_the_library_document_it_came_from(tmp_path):
    path = pdf(tmp_path)
    settings = SimpleNamespace(data_dir=tmp_path)
    factory = catalog_for(path)
    assert source_file(settings, citation(path)["source"]["source_id"], catalog_factory=factory)
    found = citation_boxes(settings, citation(path), catalog_factory=factory)
    assert found["found"] and len(found["boxes"]) == 2
    # Unknown sources, non-PDF documents and web citations never open a file.
    other = dict(citation(path), source=dict(citation(path)["source"], source_id="0" * 64))
    assert citation_boxes(settings, other, catalog_factory=factory)["found"] is False
    assert source_file(settings, None, catalog_factory=factory) is None
    text = tmp_path / "自编.txt"
    text.write_text("营业收入同比增长", encoding="utf-8")
    assert citation_boxes(settings, citation(text), catalog_factory=catalog_for(text)) == dict(
        page=1, found=False, boxes=[]
    )
    web = citation(path, source_type="web")
    assert citation_boxes(settings, web, catalog_factory=factory)["found"] is False
    assert citation_boxes(settings, citation(path, page=None), catalog_factory=factory) == dict(
        page=None, found=False, boxes=[]
    )


def test_imported_pdf_uses_its_published_source_id_for_boxes(import_context):  # noqa: F811
    from kb_agent.storage.maintenance import delete_document

    catalog, runner, source = import_context
    path = pdf(source)
    job = runner.jobs.create(source, [path.name], runner.spec)
    assert runner.run(job)["state"] == "succeeded"
    record = next(row for row in catalog.snapshot().records() if row["page"] == 1)
    evidence = citation(path, source_id=record["source_id"], page=record["page"])

    expected = locate(path, 1, evidence["supporting_quote"])
    assert expected["found"] and len(expected["boxes"]) == 2
    assert citation_boxes(runner.settings, evidence) == expected
    delete_document(catalog, record["doc_id"], runner.settings.data_dir)
    assert path.is_file()
    assert citation_boxes(runner.settings, evidence)["found"] is False


def test_the_endpoint_checks_the_citation_first_then_locates_it(pipe):  # noqa: F811
    from kb_agent.storage.catalog import Catalog

    settings, start = pipe
    with TestClient(
        create_app(settings, worker=start(), gateway=FakeGateway(), corpus="library"),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        answer = client.post("/qa", json={"question": "库存 AX-17 规则"}).json()
        evidence_id = answer["claims"][0]["evidence_ids"][0]
        url = f"/runs/{answer['request_id']}/citations/{evidence_id}/boxes"
        # The synthetic library's record is not a PDF page: an answer, not an error.
        assert client.get(url).json() == dict(
            page=None, width=None, height=None, found=False, boxes=[]
        )
        assert client.get(f"/runs/{answer['request_id']}/citations/E9.S9/boxes").status_code == 404
        with Catalog(settings.data_dir) as catalog:
            doc_id = catalog.snapshot().records()[0]["doc_id"]
            catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (doc_id,))
            catalog._connection.commit()
        blocked = client.get(url)
        assert blocked.status_code == 503
        assert blocked.json()["error_code"] == "LIBRARY_ACCESS_BLOCKED"


def test_a_changed_or_unreadable_document_gives_no_place(tmp_path):
    path = pdf(tmp_path)
    settings = SimpleNamespace(data_dir=tmp_path)
    changed = dict(citation(path), review_required=True)
    assert citation_boxes(settings, changed, catalog_factory=catalog_for(path))["found"] is False
    broken = tmp_path / "坏.pdf"
    broken.write_bytes(b"%PDF-1.7 not really a pdf")
    assert citation_boxes(settings, citation(broken), catalog_factory=catalog_for(broken)) == dict(
        page=1, found=False, boxes=[]
    )


def test_a_table_row_citation_is_found_cell_by_cell(tmp_path):
    path = write_pdf(tmp_path / "表格.pdf", [financial_table()])
    row = "\n".join(
        [
            "文档（页眉）：自编公司 2025 年年度报告",
            "R4C1：归母净利润",
            "R4C2：12.3400",
            "R4C3：10.20",
        ]
    )
    result = locate(path, 1, row)
    assert result["found"] and len(result["boxes"]) == 1  # one table row, one line
    other = locate(path, 1, "\n".join(["R3C1：营业收入", "R3C2：1,234.00", "R3C3：1,100.00"]))
    assert other["found"] and other["boxes"][0][1] < result["boxes"][0][1]  # the row above
    missing = "\n".join(["R4C1：归母净利润", "R4C2：99.99"])
    assert locate(path, 1, missing)["found"] is False  # every cell or nothing


def test_prose_naming_the_row_never_takes_its_boxes(tmp_path):
    from dataclasses import replace

    row = "\n".join(["R3C1：营业收入", "R3C2：1,234.00", "R3C3：1,100.00"])
    base = financial_table()
    plain = locate(write_pdf(tmp_path / "a.pdf", [base]), 1, row)["boxes"]
    above = replace(base, text=(*base.text, Text("本期营业收入增长较快", 62, 62)))
    below = replace(base, text=(*base.text, Text("注：营业收入 1,234.00 万元", 62, 702)))
    for page, name in ((above, "b.pdf"), (below, "c.pdf")):
        result = locate(write_pdf(tmp_path / name, [page]), 1, row)
        assert result["found"] and result["boxes"] == plain  # the table row, one box


def test_a_wrapped_cell_joins_its_continuation_line():
    from kb_agent.qa.citation_boxes import _cells

    quote = "文档（页眉）：自编公司\nR2C1：自编新能源科技发展\n有限公司\nR2C2：51.00%"
    assert _cells(quote) == ["自编新能源科技发展有限公司", "51.00%"]
