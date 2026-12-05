"""A PDF table-row hit hands over its page, in fixed retrieval and in agent tools (#62).

Self-authored records only; no models, index builds or real documents.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.agents.tools import ReadOnlyToolSession
from kb_agent.retrieval.interfaces import SearchHit
from kb_agent.retrieval.retrieval_queries import (
    WHOLE_RECORD_CHARACTERS,
    expand_evidence,
    page_parents,
)
from kb_agent.storage.memory import MemoryRepository

HEADER = "自编示例股份有限公司 2025 年年度报告"
PREFIX = f"文档（页眉）：{HEADER}\n单位：万元\n"
PAGE = f"{HEADER}\n合并利润表\n单位：万元\n项目 2025年度 2024年度\n营业收入 100.00 90.00\n净利润 10.00 8.00\n"
LONG_PAGE = f"{HEADER}\n" + "附注叙述，本段没有表格数字。" * 150


def record(location, text, page, **extra):
    return dict(
        source="self-authored.pdf",
        source_id="s1",
        doc_id="d1",
        document_revision=1,
        position_id=f"p{len(location)}-{page}-{location[-6:]}",
        location=location,
        page=page,
        text=text,
        **extra,
    )


def row(page, number, cells):
    location = f"第 {page} 页，表 1，R{number}C1:R{number}C{len(cells)}"
    body = "\n".join(f"R{number}C{i}：{cell}" for i, cell in enumerate(cells, 1))
    return record(location, PREFIX + body, page, pdf_table_id=f"t{page}", context_prefix=PREFIX)


RECORDS = [
    record("第 3 页", PAGE, 3),
    row(3, 5, ("营业收入", "100.00", "90.00")),
    row(3, 6, ("净利润", "10.00", "8.00")),
    record("第 4 页", LONG_PAGE, 4),
    row(4, 2, ("研发费用", "5.00")),
]


def chunk(position, text, ordinal=1):
    meta = {k: v for k, v in position.items() if k not in {"text", "context_prefix"}}
    return dict(
        id=f"c-{position['position_id']}-{ordinal}", text=text, metadata=meta | {"chunk": ordinal}
    )


CHUNKS = [chunk(r, r["text"]) for r in RECORDS if r is not RECORDS[3]]
CHUNKS += [chunk(RECORDS[3], LONG_PAGE[:300]), chunk(RECORDS[3], LONG_PAGE[300:], 2)]
ROWS = {
    r["location"]: next(c for c in CHUNKS if c["metadata"]["location"] == r["location"])
    for r in RECORDS
    if "pdf_table_id" in r
}


def hit(location, distance):
    found = ROWS[location]
    return dict(text=found["text"], metadata=dict(found["metadata"]), distance=distance)


def test_fixed_retrieval_hands_short_pages_over_once_and_keeps_rows_of_long_pages():
    assert len(PAGE) <= WHOLE_RECORD_CHARACTERS < len(LONG_PAGE)
    rows = [r["location"] for r in RECORDS if "pdf_table_id" in r]
    hits = [hit(location, 0.1 * n) for n, location in enumerate(rows, 1)]
    mapped = page_parents(hits, RECORDS, CHUNKS)
    assert [h["metadata"]["location"] for h in mapped] == ["第 3 页", "第 3 页", rows[2]]
    assert [h.get("matched_location") for h in mapped] == [rows[0], rows[1], None]
    assert [h["distance"] for h in mapped] == [h["distance"] for h in hits]
    assert hits[0]["metadata"]["location"] == rows[0]  # The ranked hits are not rewritten.
    expanded = expand_evidence(mapped, RECORDS)
    assert [e["metadata"]["location"] for e in expanded] == ["第 3 页", rows[2]]
    assert expanded[0]["text"] == PAGE and expanded[0]["evidence_scope"] == "source_record"
    assert expanded[1]["text"].startswith(PREFIX)


class Repository(MemoryRepository):
    corpus_id = "corpus-synthetic"


class Index:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, top_k):
        return tuple(self.hits[:top_k])


def test_agent_search_locates_the_page_of_a_row_and_reads_it_whole():
    rows = [r["location"] for r in RECORDS if "pdf_table_id" in r]
    index = Index([SearchHit(ROWS[location]["id"], 0.1 * n) for n, location in enumerate(rows, 1)])
    session = ReadOnlyToolSession(
        Repository(RECORDS, CHUNKS), index, validate_current=lambda expected: None
    )
    found = session.execute(dict(tool="vector_search", arguments=dict(query="营业收入", top_k=5)))
    hits = found["data"]["hits"]
    assert [h["location"] for h in hits] == ["第 3 页", rows[2]]
    assert found["data"]["returned"] == 2
    assert hits[0]["preview"].startswith(PREFIX) and "营业收入" in hits[0]["preview"]
    read = session.execute(dict(tool="read_context", arguments=dict(ref_id=hits[0]["ref_id"])))
    context = read["data"]["context"]
    assert context["text"] == PAGE and context["source"]["location"] == "第 3 页"
    assert not context["truncated"]
