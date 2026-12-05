"""基于已获准解析记录的文档筛选与混合检索；不扫描文件、不调用生成模型。"""

import hashlib
import math
import re
from collections import defaultdict
from copy import deepcopy

from kb_agent.retrieval.retrieval_queries import expand_evidence, question_queries


def normalized(text):
    return re.sub(r"\s+", "", text).casefold()


def terms(text):
    """保留英文词与中文二元词，免额外分词模型或业务词典。"""
    result = re.findall(r"[a-z][a-z0-9_-]+", text.casefold())
    for part in re.findall(r"[\u4e00-\u9fff]+", text):
        result.extend(part[i : i + 2] for i in range(len(part) - 1))
    stop = {
        "什么",
        "哪些",
        "如何",
        "分别",
        "是否",
        "我们",
        "问题",
        "一个",
        "怎么",
        "么情",
        "些解",
        "是什",
    }
    return [term for term in dict.fromkeys(result) if term not in stop]


def subject_terms(question):
    latin = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{1,14}", question)
    first = re.split(r"的|问题|有哪|如何|是什么|分别|[，,？?；;]", question, maxsplit=1)[0].strip()
    subjects = latin + ([first] if 2 <= len(first) <= 24 else [])
    return list(dict.fromkeys(subjects))


def _body(record):
    text = record["text"]
    prefix = record.get("context_prefix", "")
    if prefix:
        if not text.startswith(prefix):
            raise ValueError("context prefix does not match record")
        text = text[len(prefix) :]
    return text


class CorpusSearch:
    """查询时仅计算查询词的BM25统计；适合本地试验，未建立持久化全文索引。"""

    def __init__(self, records):
        self.records = list(records)
        keys = [(r["source_id"], r["location"]) for r in self.records]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate source positions")
        self.bodies = [_body(r).casefold() for r in self.records]
        self.titles = [r.get("source", "").casefold() for r in self.records]
        self.lengths = [max(1, len(t)) for t in self.bodies]
        self.average = sum(self.lengths) / max(1, len(self.lengths))
        self.by_source = defaultdict(list)
        self.definitions = defaultdict(list)
        for i, r in enumerate(self.records):
            self.by_source[r["source_id"]].append(i)
            # Only explicit three-column glossary rows; never invent acronym meanings.
            for line in r["text"].splitlines():
                fields = [x.strip() for x in line.split("\t")]
                if (
                    len(fields) == 3
                    and re.fullmatch(r"[A-Z][A-Z0-9_-]{1,14}", fields[0])
                    and re.search(r"[A-Za-z]", fields[1])
                    and re.search(r"[\u4e00-\u9fff]", fields[2])
                    and len(fields[2]) <= 60
                ):
                    self.definitions[fields[0].casefold()].append(
                        dict(
                            acronym=fields[0],
                            english=fields[1],
                            alias=fields[2],
                            source_id=r["source_id"],
                            location=r["location"],
                        )
                    )

    def aliases(self, question):
        found = []
        for acronym in re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,14}", question):
            found.extend(self.definitions.get(acronym.casefold(), []))
        return found

    def rank(self, query, top_k=40):
        if not query.strip() or top_k < 1:
            raise ValueError("nonempty query and positive top_k required")
        query_terms = terms(query)
        scores = [0.0] * len(self.records)
        for term in query_terms:
            frequencies = [
                body.count(term) + 0.5 * title.count(term)
                for body, title in zip(self.bodies, self.titles, strict=True)
            ]
            df = sum(tf > 0 for tf in frequencies)
            if not df:
                continue
            idf = math.log(1 + (len(self.records) - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(frequencies):
                if tf:
                    norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.average)
                    scores[i] += idf * tf * 2.2 / (tf + norm)
        order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))
        return [(self.records[i], scores[i]) for i in order[:top_k]]

    def candidates(self, question, max_documents=8, long_document_hits=24):
        """选中文档后保留完整短文档；长文档按匹配位置的工作表/邻接范围收敛。"""
        if max_documents < 1 or long_document_hits < 1:
            raise ValueError("positive candidate limits required")
        aliases = self.aliases(question)
        query = question + " " + " ".join(dict.fromkeys(a["alias"] for a in aliases))
        ranked = self.rank(query, max(100, max_documents * 20))
        by_source = defaultdict(list)
        for r, score in ranked:
            by_source[r["source_id"]].append((r, score))
        subjects = subject_terms(question)
        scores = {}
        for source, positions in self.by_source.items():
            title = self.records[positions[0]].get("source", "")
            lexical = sum(s / (i + 1) for i, (_, s) in enumerate(by_source[source][:3]))
            title_match = sum(normalized(s) in normalized(title) for s in subjects)
            if lexical or title_match:
                scores[source] = lexical + 30 * title_match
        ordered = sorted(scores, key=lambda s: (-scores[s], s))
        # Reserve a document for each explicit glossary meaning, including ambiguous meanings.
        selected = []
        seen_meanings = set()
        for definition in aliases:
            meaning = normalized(definition["alias"])
            if meaning not in seen_meanings:
                selected.append(definition["source_id"])
                seen_meanings.add(meaning)
        selected = list(dict.fromkeys(selected + ordered))[:max_documents]
        accepted = set()
        scopes = []
        for source in selected:
            indices = self.by_source[source]
            characters = sum(len(self.records[i]["text"]) for i in indices)
            if len(indices) <= 300 and characters <= 250_000:
                accepted.update(indices)
                scopes.append(
                    dict(source_id=source, mode="complete_document", positions=len(indices))
                )
            else:
                positions = {
                    (r["source_id"], r["location"])
                    for r, _ in by_source[source][:long_document_hits]
                }
                for j, i in enumerate(indices):
                    r = self.records[i]
                    if (source, r["location"]) not in positions:
                        continue
                    for neighbor in indices[max(0, j - 2) : j + 3]:
                        if self.records[neighbor].get("worksheet") == r.get("worksheet"):
                            accepted.add(neighbor)
                scopes.append(
                    dict(
                        source_id=source,
                        mode="ranked_positions_with_neighbors",
                        positions=sum(i in accepted for i in indices),
                    )
                )
        return dict(
            records=[r for i, r in enumerate(self.records) if i in accepted],
            question=question,
            expanded_query=query,
            aliases=aliases,
            ambiguous_alias=len(seen_meanings) > 1,
            documents=scopes,
        )


def deduplicate_evidence(hits, top_k=8):
    """仅折叠空白/大小写等价正文；不同数字或否定词保留，所有出处保留在别名中。"""
    selected, by_text = [], {}
    for hit in hits:
        key = normalized(hit["text"])
        provenance = dict(hit["metadata"])
        if key in by_text:
            by_text[key]["equivalent_sources"].append(provenance)
            continue
        item = dict(hit, equivalent_sources=[provenance])
        by_text[key] = item
        selected.append(item)
    return selected[:top_k]


def glossary_evidence(records, question):
    """把用于检索的明确定义也送入生成；保留原行及其源位置，不凭名称补含义。"""
    corpus = CorpusSearch(records)
    positions = {(r["source_id"], r["location"]): r for r in corpus.records}
    hits, seen = [], set()
    for definition in corpus.aliases(question):
        meaning = (definition["acronym"], definition["english"], definition["alias"])
        if meaning in seen:
            continue
        record = positions[(definition["source_id"], definition["location"])]
        start = 0
        for line in record["text"].splitlines(keepends=True):
            if tuple(part.strip() for part in line.split("\t")) == meaning:
                metadata = {
                    k: deepcopy(v) for k, v in record.items() if k not in {"text", "context_prefix"}
                }
                metadata.update(
                    evidence_role="terminology",
                    position_start=start,
                    position_end=start + len(line),
                    position_text_sha256=hashlib.sha256(record["text"].encode("utf-8")).hexdigest(),
                )
                hits.append(dict(text=line, metadata=metadata))
                seen.add(meaning)
                break
            start += len(line)
        else:
            raise ValueError("glossary definition is not an original source line")
    return hits


def retrieve_hybrid(index, records, question, top_k=8, aliases=None):
    """原问/有出处的术语展开，BM25与向量融合；先扩大召回，再做正文去重。"""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("positive top_k required")
    corpus = CorpusSearch(records)
    definitions = corpus.aliases(question) if aliases is None else aliases
    queries = question_queries(question)
    for alias in dict.fromkeys(a["alias"] for a in definitions):
        expanded = question
        for a in definitions:
            if a["alias"] == alias:
                expanded = re.sub(re.escape(a["acronym"]), alias, expanded, flags=re.I)
        if expanded not in queries:
            queries.append(expanded)
    subjects = subject_terms(question)
    focuses = list(dict.fromkeys([a["alias"] for a in definitions] + subjects))
    for focus in focuses[:2]:
        if any(word in question for word in ("价值", "意义", "目的")):
            queries.append(f"{focus} 目标 改善 效果")
        if any(word in question for word in ("方案", "方法", "措施")):
            queries.append(f"{focus} 方案 适用条件 比较")
    queries = list(dict.fromkeys(queries))[:5]
    chunks_by_position = defaultdict(list)
    trusted = {}
    for chunk in index.chunks:
        meta = chunk["metadata"]
        key = (meta["source_id"], meta["location"], meta["chunk"], chunk["text"])
        trusted[key] = chunk
        chunks_by_position[(meta["source_id"], meta["location"])].append(chunk)
    scores, candidates, order, views = {}, {}, {}, []
    for query in queries:
        dense = index.search(query, max(24, top_k * 3))
        lexical = []
        for record, score in corpus.rank(query, max(24, top_k * 3)):
            chunks = chunks_by_position[(record["source_id"], record["location"])]
            chunks = sorted(
                chunks, key=lambda c: -sum(c["text"].casefold().count(t) for t in terms(query))
            )
            if chunks:
                c = chunks[0]
                lexical.append(dict(text=c["text"], metadata=c["metadata"], lexical_score=score))
        views.append(dict(query=query, dense=dense, lexical=lexical))
        for ranked in (dense, lexical):
            for rank, hit in enumerate(ranked, 1):
                meta = hit["metadata"]
                key = (meta["source_id"], meta["location"], meta["chunk"], hit["text"])
                if key not in trusted:
                    raise ValueError("retrieval returned an untrusted chunk")
                order.setdefault(key, len(order))
                candidates.setdefault(key, hit)
                scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    for key, hit in candidates.items():
        text = hit["text"]
        # Short covers and agenda questions are useful navigation, weak final evidence.
        substantive = len(re.findall(r"[\u4e00-\u9fffA-Za-z]", text))
        quality = min(1.0, max(0.12, substantive / 90))
        title = hit["metadata"].get("source", "")
        title_boost = 1.8 if any(normalized(s) in normalized(title) for s in subjects) else 1.0
        scores[key] *= quality * title_boost
    keys = sorted(scores, key=lambda k: (-scores[k], order[k]))
    ranked = [dict(candidates[k], fusion_score=scores[k]) for k in keys]
    expanded = expand_evidence(ranked, records)
    selected = deduplicate_evidence(expanded, top_k)
    return dict(
        queries=queries,
        aliases=definitions,
        query_results=views,
        ranked_candidates=ranked,
        results=selected,
        method="document candidates; dense + BM25 RRF; source-position expansion; text deduplication",
    )
