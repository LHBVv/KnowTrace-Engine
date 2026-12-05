"""有限子问检索：保留每个问法的首位依据，再用倒数排名融合补足。"""

import re
from copy import deepcopy

from kb_agent.retrieval.parent_child import parent_window

# A source record up to this long is handed over whole instead of the matched chunk.
WHOLE_RECORD_CHARACTERS = 1600


class RetrievalQueryError(ValueError):
    """检索输入或证据身份不符合约定。"""


def question_queries(question: str) -> list[str]:
    question = question.strip()
    if not question:
        raise RetrievalQueryError("请输入问题")
    parts = [part.strip() for part in re.split(r"[？?；;\n]+", question) if part.strip()]
    if len(parts) < 2:
        return [question]
    # 只使用用户原有文字；不生成答案线索，也不按文件类型强制取证。
    queries = [question]
    for part in parts:
        if part not in queries:
            queries.append(part)
        if len(queries) == 4:
            break
    return queries


def _key(hit):
    meta = hit["metadata"]
    return meta["source_id"], meta["location"], meta["chunk"], hit["text"]


def retrieve_multi(index, question: str, top_k: int = 5) -> dict:
    if type(top_k) is not int or top_k < 1:
        raise RetrievalQueryError("top-k 必须大于 0")
    queries = question_queries(question)
    ranked = [{"query": query, "results": index.search(query, top_k)} for query in queries]
    scores, items, order = {}, {}, {}
    for view in ranked:
        seen = set()
        for rank, hit in enumerate(view["results"], 1):
            key = _key(hit)
            if key in seen:
                continue
            seen.add(key)
            order.setdefault(key, len(order))
            items.setdefault(key, hit)
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
    selected = []
    for view in ranked:
        if view["results"]:
            key = _key(view["results"][0])
            if key not in selected:
                selected.append(key)
    remainder = sorted(scores, key=lambda key: (-scores[key], order[key]))
    selected.extend(key for key in remainder if key not in selected)
    selected = selected[:top_k]
    return {
        "queries": queries,
        "query_results": ranked,
        "results": [items[key] for key in selected],
        "fusion_scores": [scores[key] for key in selected],
    }


def expand_evidence(
    hits: list[dict],
    records: list[dict],
    max_characters: int = WHOLE_RECORD_CHARACTERS,
    *,
    parents: bool = False,
) -> list[dict]:
    """短页/表格恢复完整位置上下文；长位置保留原块，最终仍受LLM token预算约束。

    ``parents``（父子切块库，#35）时，长位置的子块换成它所属的父块（前缀加至多 1600 字），
    同一父块的多个子块折叠为一条证据。
    """
    if type(max_characters) is not int or max_characters < 1:
        raise RetrievalQueryError("上下文字符上限必须大于 0")
    by_position = {(r["source_id"], r["location"]): r for r in records}
    if len(by_position) != len(records):
        raise RetrievalQueryError("原始位置重复，不能确定上下文")
    expanded, seen = [], set()
    for hit in hits:
        meta = hit["metadata"]
        key = meta["source_id"], meta["location"]
        record = by_position.get(key)
        if record is None:
            raise RetrievalQueryError("检索片段没有对应原始位置")
        context = record.get("context_prefix", "")
        body = hit["text"][len(context) :]
        if (
            not hit["text"].startswith(context)
            or not body.strip()
            or body not in record["text"][len(context) :]
        ):
            raise RetrievalQueryError("检索片段与原始位置正文不一致")
        whole = len(record["text"]) <= max_characters
        window = (
            None if whole or not parents else parent_window(record, meta["chunk"], max_characters)
        )
        if whole:
            identity, text = (key, "record"), record["text"]
        elif window is not None:
            identity, text = (key, "parent", window[0]), window[1]
        else:
            identity, text = (key, meta["chunk"], hit["text"]), hit["text"]
        if identity in seen:
            continue
        seen.add(identity)
        expanded.append(
            dict(
                hit,
                text=text,
                evidence_scope="source_record" if whole else "chunk",
                anchor_chunk=meta["chunk"],
            )
        )
    return expanded


def page_parents(
    hits: list[dict],
    records: list[dict],
    chunks: list[dict],
    max_characters: int = WHOLE_RECORD_CHARACTERS,
) -> list[dict]:
    """PDF 表格行命中时，整页放得下就改由该页第一块代表，expand_evidence 再展开为整页。

    行仍决定排名；整页补上行里缺的页眉、单位与列头，同页多行折叠为一条证据。
    页太长时保留行本身，它的前缀已写明文档与表格。
    """
    pages = {
        (r["source_id"], r["page"]): r
        for r in records
        if "pdf_table_id" not in r and r["location"] == f"第 {r.get('page')} 页"
    }
    rows = {(r["source_id"], r["location"]): r for r in records if "pdf_table_id" in r}
    # The first chunk of each position: ordinal 1, or 1001 in a parent-child library.
    firsts = {}
    for c in chunks:
        position = c["metadata"]["source_id"], c["metadata"]["location"]
        if position not in firsts or c["metadata"]["chunk"] < firsts[position]["metadata"]["chunk"]:
            firsts[position] = c
    result = []
    for hit in hits:
        meta = hit["metadata"]
        row = rows.get((meta["source_id"], meta["location"]))
        page = pages.get((row["source_id"], row["page"])) if row is not None else None
        first = firsts.get((page["source_id"], page["location"])) if page is not None else None
        if first is not None and len(page["text"]) <= max_characters:
            hit = dict(
                hit,
                text=first["text"],
                metadata=deepcopy(first["metadata"]),
                matched_location=row["location"],
            )
        result.append(hit)
    return result
