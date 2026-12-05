"""Parent-child chunking (#35): exact parent blocks, encoded ordinals, parent hand-off."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.retrieval import parent_child
from kb_agent.retrieval.interfaces import SearchHit
from kb_agent.retrieval.local_demo import DemoError, make_chunks
from kb_agent.retrieval.models import model_fingerprint, query_prompt
from kb_agent.retrieval.retrieval_queries import expand_evidence, page_parents
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage.memory import MemoryRepository

WHOLE = 1600


class CharTokenizer:
    """One token per character keeps the arithmetic of the budgets visible."""

    def encode(self, text, **_):
        return list(text)


def long_page(paragraphs=12):
    # Distinct numbered sentences, so every block and child text is unique in the page.
    lines = [
        f"第{i}段：自编年报叙述，营业收入同比变化{i}.{i}%，详见附注{i}。" * 6
        for i in range(paragraphs)
    ]
    return "\n".join(lines)


def page(text, location="第 3 页", **extra):
    return dict(
        source_id="doc", source="自编年报.pdf", location=location, page=3, text=text, **extra
    )


def test_parent_blocks_tile_the_body_and_end_on_separators():
    body = long_page()
    spans = parent_child.parent_spans(body, 700)
    assert "".join(body[a:b] for a, b in spans) == body
    assert all(b - a <= 700 for a, b in spans)
    assert all(body[b - 1] in "\n。；" for a, b in spans[:-1])
    assert [a for a, _ in spans[1:]] == [b for _, b in spans[:-1]]
    with pytest.raises(ValueError):
        parent_child.parent_spans(body, 0)


def test_children_sit_inside_one_parent_and_encode_it_in_the_ordinal():
    record = page(long_page())
    assert len(record["text"]) > WHOLE
    chunks = make_chunks([record], CharTokenizer(), 8192, profile=parent_child.PROFILE)
    spans = parent_child.record_parents(record, WHOLE)
    assert len(spans) >= 2
    for chunk in chunks:
        parent, child = divmod(chunk["metadata"]["chunk"], parent_child.ORDINAL_STRIDE)
        assert 1 <= parent <= len(spans) and child >= 1
        start, end = spans[parent - 1]
        assert chunk["text"] in record["text"][start:end]
        assert len(chunk["text"]) <= parent_child.CHILD_TOKENS
    assert {c["metadata"]["chunk"] // 1000 for c in chunks} == set(range(1, len(spans) + 1))
    # The stored-chunk contract still holds: metadata is the record's plus the ordinal.
    MemoryRepository([record], chunks)


def test_a_short_record_is_its_own_single_parent():
    record = page("自编短页：本期营业收入 12.3 亿元。" * 20)
    assert len(record["text"]) <= WHOLE
    chunks = make_chunks([record], CharTokenizer(), 8192, profile=parent_child.PROFILE)
    assert len(chunks) > 1 and {c["metadata"]["chunk"] // 1000 for c in chunks} == {1}
    assert parent_child.parent_window(record, chunks[-1]["metadata"]["chunk"], WHOLE) == (
        1,
        record["text"],
    )


def test_a_long_table_prefix_still_leaves_each_child_part_of_its_row():
    prefix = "表：自编合并利润表；单位：元；期间：2025 年；表头：" + "项目 本期 上期 " * 12 + "\n"
    record = page(prefix + "营业收入 1,234.00 1,100.00\n营业成本 800.00 700.00", "第 3 页表格行 1")
    record["context_prefix"] = prefix
    chunks = make_chunks([record], CharTokenizer(), 8192, profile=parent_child.PROFILE)
    assert all(c["text"].startswith(prefix) for c in chunks)
    assert all(len(c["text"]) - len(prefix) <= parent_child.MIN_BODY_TOKENS for c in chunks)
    with pytest.raises(DemoError):
        make_chunks([record], CharTokenizer(), len(prefix), profile=parent_child.PROFILE)
    with pytest.raises(DemoError):
        make_chunks([record], CharTokenizer(), 8192, profile="unknown-v9")


def test_parent_window_ignores_legacy_ordinals():
    record = page(long_page())
    assert parent_child.parent_window(record, 3, WHOLE) is None
    assert parent_child.parent_window(record, 1000, WHOLE) is None
    assert parent_child.parent_window(record, 99_001, WHOLE) is None
    index, text = parent_child.parent_window(record, 2003, WHOLE)
    start, end = parent_child.record_parents(record, WHOLE)[1]
    assert index == 2 and text == record["text"][start:end]


def test_hand_off_gives_the_parent_block_and_folds_siblings():
    record = page(long_page())
    chunks = make_chunks([record], CharTokenizer(), 8192, profile=parent_child.PROFILE)
    second = [c for c in chunks if c["metadata"]["chunk"] // 1000 == 2]
    hits = [dict(text=c["text"], metadata=c["metadata"]) for c in second[:2]]
    expanded = expand_evidence(hits, [record], parents=True)
    _, block = parent_child.parent_window(record, second[0]["metadata"]["chunk"], WHOLE)
    assert [e["text"] for e in expanded] == [block]
    assert expanded[0]["evidence_scope"] == "chunk"
    assert expanded[0]["anchor_chunk"] == second[0]["metadata"]["chunk"]
    # Without the parent-child profile the child itself is handed over, as before.
    legacy = expand_evidence(hits, [record])
    assert [e["text"] for e in legacy] == [h["text"] for h in hits]


def test_a_table_row_still_finds_its_page_through_the_lowest_ordinal():
    text = "第 3 页自编正文：营业收入 1,234.00 元。"
    row = page("表：利润表\n营业收入 1,234.00", "第 3 页表格行 1", pdf_table_id="t1")
    row["context_prefix"] = "表：利润表\n"
    records = [page(text), row]
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.PROFILE)
    row_hit = next(c for c in chunks if c["metadata"]["location"] == "第 3 页表格行 1")
    (result,) = page_parents(
        [dict(text=row_hit["text"], metadata=row_hit["metadata"])], records, chunks
    )
    assert result["metadata"]["location"] == "第 3 页" and result["metadata"]["chunk"] == 1001


def test_fingerprint_names_the_profile_and_keeps_the_legacy_string():
    base = dict(embedding_model="bge-m3")
    legacy = model_fingerprint(SimpleNamespace(**base), query_prompt("bge-m3"))
    assert legacy["chunking"] == "recursive-v1:model-tokenizer:350:overlap50"
    new = model_fingerprint(
        SimpleNamespace(**base, chunking_profile=parent_child.PROFILE), query_prompt("bge-m3")
    )
    assert new["chunking"].startswith("parent-child-v1:") and new["sha256"] != legacy["sha256"]
    assert parent_child.uses_parents(new) and not parent_child.uses_parents(legacy)


class ListIndex:
    def __init__(self, chunks):
        self.chunks, self.calls = chunks, []

    def search(self, query, top_k):
        self.calls.append(top_k)
        return tuple(SearchHit(c["id"], i / 100) for i, c in enumerate(self.chunks[:top_k]))

    def close(self):
        pass


def test_service_widens_the_child_pool_and_hands_parents_to_the_catalog():
    record = page(long_page(30))
    chunks = make_chunks([record], CharTokenizer(), 8192, profile=parent_child.PROFILE)
    repository = MemoryRepository([record], chunks)
    index = ListIndex(repository.chunks())
    fingerprint = dict(chunking=parent_child.CHUNKING[parent_child.PROFILE])
    service = RetrievalService(repository, index, candidate_k=5, fingerprint=fingerprint)
    result = service.retrieve("营业收入同比变化", 5, strategy="dense")
    # The nearest children all come from the first blocks of one page, so they fold to
    # fewer than 5 parents and the pool doubles up to the index's limit (#16).
    assert index.calls == [15, 30, 60, parent_child.POOL_MAX]
    spans = parent_child.record_parents(record, WHOLE)
    blocks = {record["text"][a:b] for a, b in spans}
    parents = {item.parent_evidence_id: item for item in result.evidence}
    texts = [
        "".join(e["text"] for e in result.catalog() if e["parent_evidence_id"] == p)
        for p in parents
    ]
    assert texts and all(text in blocks for text in texts)
    assert len(texts) == len(set(texts))  # One evidence per parent block.
    assert all(item.scope == "chunk" for item in result.evidence)


def test_the_child_pool_widens_only_while_parents_are_missing():
    records = [
        dict(
            source_id="doc",
            source="自编年报.pdf",
            location=f"第 {i} 页",
            page=i,
            text=f"第{i}页自编叙述，营业收入同比变化{i}.{i}%。",
        )
        for i in range(1, 9)
    ]
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.PROFILE)
    repository = MemoryRepository(records, chunks)
    index = ListIndex(repository.chunks())
    fingerprint = dict(chunking=parent_child.CHUNKING[parent_child.PROFILE])
    service = RetrievalService(repository, index, candidate_k=5, fingerprint=fingerprint)
    result = service.retrieve("营业收入同比变化", 5, strategy="dense")
    assert index.calls == [15]  # Eight short pages are eight parents: no second search.
    assert len({e.parent_evidence_id for e in result.evidence}) == 5
