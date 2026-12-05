"""M1 retrieval boundary: canonical source snapshots plus the existing hybrid ranker."""

import json
import time
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

from kb_agent.config import LocalSettings
from kb_agent.domain.evidence import Citation, Evidence, SourceReference
from kb_agent.grounding.grounded_answer import make_catalog
from kb_agent.retrieval.companies import CompanyDirectory, company_queries
from kb_agent.retrieval.hybrid_retrieval import deduplicate_evidence, normalized, retrieve_hybrid
from kb_agent.retrieval.interfaces import (
    Index,
    Repository,
    RetrievalError,
    SearchHit,
    validate_query,
)
from kb_agent.retrieval.keyword import KeywordHit
from kb_agent.retrieval.local_demo import QueryTooLongError
from kb_agent.retrieval.models import ranked_indices
from kb_agent.retrieval.parent_child import POOL_FACTOR, POOL_MAX, uses_parents
from kb_agent.retrieval.query_case import canonical, spellings
from kb_agent.retrieval.retrieval_queries import expand_evidence, page_parents
from kb_agent.retrieval.rewrite import check as check_rewrite
from kb_agent.retrieval.versions import build as build_versions
from kb_agent.retrieval.versions import question_period
from kb_agent.storage.memory import MemoryRepository, snapshot_records


def _identity(chunk: dict) -> tuple:
    meta = chunk["metadata"]
    return meta["source_id"], meta["location"], meta["chunk"], chunk["text"]


class LocalIndexAdapter:
    """Bridge the existing in-memory BGE index to ID-only search hits.

    Construction does not load a model. The supplied backend is owned by this
    adapter; close it explicitly or transfer ownership to RetrievalService.
    """

    def __init__(self, backend, repository: Repository):
        self._backend = backend
        self._ids = {_identity(c): c["id"] for c in repository.chunks()}
        self._closed = False
        self._released = False

    def search(self, query: str, top_k: int) -> tuple[SearchHit, ...]:
        if self._closed:
            raise RetrievalError("RETRIEVAL_CLOSED")
        validate_query(query, top_k)
        if self._backend is None:
            return ()
        try:
            rows = self._backend.search(query, top_k)
            if type(rows) is not list or len(rows) > top_k:
                raise ValueError
            matches = tuple(SearchHit(self._ids[_identity(row)], row["distance"]) for row in rows)
            if len({hit.chunk_id for hit in matches}) != len(matches):
                raise ValueError
            return matches
        except RetrievalError:
            raise
        except QueryTooLongError:
            raise RetrievalError("QUESTION_TOO_LONG") from None
        except (KeyError, TypeError, ValueError):
            raise RetrievalError("INDEX_RESULT_INVALID") from None
        except Exception:
            raise RetrievalError("RETRIEVAL_FAILED") from None

    def close(self) -> None:
        self._closed = True
        if not self._released:
            try:
                if self._backend is not None:
                    self._backend.close()
            except Exception:
                raise RetrievalError("RETRIEVAL_FAILED") from None
            self._released = True


class _HybridBridge:
    def __init__(self, repository: Repository, index: Index):
        self._repository, self._index = repository, index
        self._chunks = None

    @property
    def chunks(self) -> list[dict]:
        # Only the legacy hybrid path reads every chunk; copying them for each dense
        # question cost about a second on a 48k-chunk library (#75).
        if self._chunks is None:
            self._chunks = self._repository.chunks()
        return self._chunks

    def search(self, query: str, top_k: int, within=None) -> list[dict]:
        # ``within`` (#88) is passed only when set, so indexes without it keep working.
        extra = {} if within is None else {"within": within}
        hits = self._index.search(query, top_k, **extra)
        if not isinstance(hits, (tuple, list)) or len(hits) > top_k:
            raise RetrievalError("INDEX_RESULT_INVALID")
        result, seen = [], set()
        for hit in hits:
            if (
                not isinstance(hit, SearchHit)
                or hit.chunk_id in seen
                or (within is not None and hit.chunk_id not in within)
            ):
                raise RetrievalError("INDEX_RESULT_INVALID")
            chunk = self._repository.get_chunk(hit.chunk_id)
            result.append(dict(text=chunk["text"], metadata=chunk["metadata"], distance=hit.score))
            seen.add(hit.chunk_id)
        return result

    def keyword(self, query: str, top_k: int, within=None) -> list[dict]:
        """BM25 hits from the index's own keyword index, as chunk dicts (#37)."""
        search = getattr(self._index, "keyword_search", None)
        if search is None:
            raise RetrievalError("RETRIEVAL_INVALID")
        hits = search(query, top_k, **({} if within is None else {"within": within}))
        if not isinstance(hits, (tuple, list)) or len(hits) > top_k:
            raise RetrievalError("INDEX_RESULT_INVALID")
        result, seen = [], set()
        for hit in hits:
            if (
                not isinstance(hit, KeywordHit)
                or hit.chunk_id in seen
                or (within is not None and hit.chunk_id not in within)
            ):
                raise RetrievalError("INDEX_RESULT_INVALID")
            chunk = self._repository.get_chunk(hit.chunk_id)
            result.append(dict(text=chunk["text"], metadata=chunk["metadata"], bm25=hit.score))
            seen.add(hit.chunk_id)
        return result


RRF_K = 60


def fuse(dense, lexical, k=RRF_K):
    """Reciprocal rank fusion of two ranked chunk lists (#37): each list adds 1/(k + rank).

    Ranks, not scores, are summed because cosine distances and BM25 scores are not on one
    scale. Ties keep the first appearance, dense before keyword.
    """
    scores, first, hits = {}, {}, {}
    for ranked in (dense, lexical):
        for rank, hit in enumerate(ranked, 1):
            meta = hit["metadata"]
            key = (meta["source_id"], meta["location"], meta["chunk"])
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
            first.setdefault(key, len(first))
            hits.setdefault(key, hit)
    return [hits[key] for key in sorted(scores, key=lambda key: (-scores[key], first[key]))]


# Candidates each per-company query adds for reranking (#38); the question itself keeps the
# full candidate pool. Reranking costs about 0.13 s per candidate on the development GPU.
SPLIT_CANDIDATES = 10
# Companies a split question is searched for at most.
SPLIT_COMPANIES = 4
# Hand-off slots kept for what corrected the asked filings (#107).
VERSION_SLOTS = 2


def candidate_limit(candidate_k, query_split):
    """The most candidates one retrieval can hold: a split question adds each company's."""
    return candidate_k + (SPLIT_CANDIDATES * SPLIT_COMPANIES if query_split else 0)


def _sources_of(item):
    return {item["metadata"]["source_id"]} | {s["source_id"] for s in item["equivalent_sources"]}


def _noted(item, versions, extra):
    """The item with its filing's version note in the context the answer request carries."""
    metadata = item["metadata"]
    note = versions.note(metadata["source_id"])
    note += versions.page_note(metadata["source_id"], metadata["location"])
    note = f"{note}{extra.get(normalized(item['text']), '')}"
    if not note:
        return item
    context = metadata.get("document_context", "")
    return dict(item, metadata=dict(metadata, document_context=f"{context} {note}".strip()))


def recorded_pool(selected, added, candidates):
    """The candidates on record once versions changed the hand-off (#107).

    What joined comes first, each selected item stands as it was handed off (with its note),
    and the pool keeps its usual size by dropping only what was not selected. This is a record
    of the retrieval: the hand-off itself is already final.
    """
    held = {normalized(item["text"]): item for item in selected}
    pool = {}
    for item in [*added, *candidates]:
        key = normalized(item["text"])
        pool.setdefault(key, held.get(key, item))
    pool.update({key: item for key, item in held.items() if key not in pool})
    extra = len(pool) - max(len(candidates), len(selected))
    for key in reversed(list(pool)):
        if extra > 0 and key not in held:
            del pool[key]
            extra -= 1
    return list(pool.values())


def covering(views, owners, limit):
    """The question's own best items, with each named company's best put in when missing (#38).

    ``views[0]`` is the question's reranked candidates, the rest one per company query;
    ``owners`` holds, per named company in mention order, the source IDs of its filings and
    its own view. The question's top ``limit`` items are kept, so a hand-off that already
    covers every company is the question's own. A company with none of them gets its view's
    best new item in place of the lowest-ranked kept item that can give way: one of no named
    company, or of a company that keeps another item. With no such item it stays uncovered.

    Until 11-01 the views were interleaved instead: three companies and the question shared
    five slots, and one company got only a segment table, not its income statement (q58).
    """
    picked = interleave(views[:1], limit)
    if len(picked) < limit:
        picked += [
            item
            for item in interleave(views[1:])
            if normalized(item["text"]) not in {normalized(p["text"]) for p in picked}
        ][: limit - len(picked)]

    def companies(item):
        found = _sources_of(item)
        return {c for c, (sources, _) in enumerate(owners) if found & sources}

    protected = set()
    for c, (_, view) in enumerate(owners):
        if any(c in companies(item) for item in picked):
            continue
        held = {normalized(item["text"]) for item in picked}
        best = next((item for item in view if normalized(item["text"]) not in held), None)
        if best is None:
            continue
        for i in range(len(picked) - 1, -1, -1):
            if i in protected:
                continue
            others = [item for j, item in enumerate(picked) if j != i]
            if all(any(k in companies(o) for o in others) for k in companies(picked[i])):
                picked[i] = dict(best, equivalent_sources=list(best["equivalent_sources"]))
                protected.add(i)
                break
    return picked


def interleave(views, limit=None):
    """Take each view's next item in turn, folding text the earlier picks already hold.

    The same text from two views is one piece of evidence: its provenance joins the kept
    item's equivalent sources, as text deduplication within one view does.
    """
    picked, by_text = [], {}
    cursors = [0] * len(views)
    while limit is None or len(picked) < limit:
        moved = False
        for i, view in enumerate(views):
            while cursors[i] < len(view):
                item = view[cursors[i]]
                cursors[i] += 1
                key = normalized(item["text"])
                kept = by_text.get(key)
                if kept is None:
                    kept = dict(item, equivalent_sources=list(item["equivalent_sources"]))
                    by_text[key] = kept
                    picked.append(kept)
                    moved = True
                    break
                for source in item["equivalent_sources"]:
                    if source not in kept["equivalent_sources"]:
                        kept["equivalent_sources"].append(source)
            if limit is not None and len(picked) >= limit:
                break
        if not moved:
            break
    return picked


@dataclass(frozen=True)
class RetrievalResult:
    snapshot_id: str
    queries: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    _catalog_json: str = field(repr=False)
    _legacy_json: str = field(repr=False)
    metrics: dict = field(default_factory=dict)

    def catalog(self) -> list[dict]:
        """Fresh copy in the unchanged ID-citation protocol; not diagnostic data."""
        return json.loads(self._catalog_json)

    def legacy_result(self) -> dict:
        return json.loads(self._legacy_json)

    def citation(self, evidence_id: str, *, snapshot_id: str) -> Citation:
        """Read a retrieved source; does not certify selection or model use."""
        if snapshot_id == self.snapshot_id:
            for item in self.evidence:
                if item.evidence_id == evidence_id:
                    return Citation(self.snapshot_id, item)
        raise RetrievalError("CITATION_NOT_FOUND")


class RetrievalService:
    def __init__(
        self,
        repository: Repository,
        index: Index,
        *,
        owns_index: bool = False,
        reranker=None,
        candidate_k=None,
        fingerprint=None,
        observer=None,
        keyword_fusion=False,
        query_case=False,
        query_split=False,
        retrieval_filter=None,
        filing_versions=False,
        versions_asked_only=False,
    ):
        if retrieval_filter not in {None, "company", "company_period", "company_period_type"}:
            raise RetrievalError("RETRIEVAL_INVALID")
        self._repository, self._index = repository, index
        self._owns_index, self._closed = owns_index, False
        self._released = False
        self._reranker = reranker
        self._reranker_released = reranker is None
        self._candidate_k = candidate_k
        self.fingerprint = fingerprint
        self._observer = observer
        # Dense path only (#37): BM25 hits from the index's keyword index join by RRF.
        self._keyword_fusion = keyword_fusion
        # Latin words of the question in the library's own spelling, for retrieval only (#3).
        self._query_case, self._spellings = query_case, None
        # Dense path only (#38): a question naming two or more of the library's companies is
        # also searched once per company, and the hand-off takes each company's best in turn.
        self._query_split, self._directory = query_split, None
        # Dense path only (#88): a query that names companies searches only their filings,
        # with company_period also only the years it names. Needs an index that filters.
        self._filter = retrieval_filter if getattr(index, "supports_within", False) else None
        self._chunk_ids = None
        # K7.5 (#107): corrections of the asked filings join the hand-off, with a note.
        self._filing_versions, self._version_map = filing_versions, None
        # #124: slots only for a question asking a figure a notice changed; the rest keep
        # their hand-off and get the notes.
        self._versions_asked_only = versions_asked_only
        self._corpus_copy = None

    def _corpus(self):
        """Records and chunks of this service's repository, copied once and only read.

        The repository returns deep copies on every call, and a service keeps one immutable
        repository for its whole life (a library builds a new service when its corpus
        changes). Copying the whole corpus for each question took about a second per copy on
        a 48k-chunk library (#75); nothing built from these lists is handed out without a
        copy of its own.
        """
        if self._corpus_copy is None:
            self._corpus_copy = self._repository.records(), self._repository.chunks()
        return self._corpus_copy

    def _retrieval_query(self, question):
        if not self._query_case:
            return question
        if self._spellings is None:
            self._spellings = spellings(chunk["text"] for chunk in self._corpus()[1])
        return canonical(question, self._spellings)

    def company_names(self):
        """The names of the library's companies, for a rewrite request (K4)."""
        return sorted(company.name for company in self._companies().companies.values())

    def _companies(self):
        if self._directory is None:
            self._directory = CompanyDirectory(self._corpus()[0])
        return self._directory

    def _company_queries(self, query):
        if not self._query_split:
            return []
        directory = self._companies()
        return company_queries(query, directory.mentions(query), limit=SPLIT_COMPANIES)

    def _scope(self, query):
        """(chunk IDs, scope record) a query is limited to, or (None, None) unfiltered (#88)."""
        if self._filter is None:
            return None, None
        scope = self._companies().scope(
            query,
            by_period=self._filter in {"company_period", "company_period_type"},
            by_type=self._filter == "company_period_type",
        )
        if scope is None:
            return None, None
        if self._chunk_ids is None:
            by_source = {}
            for chunk in self._corpus()[1]:
                by_source.setdefault(chunk["metadata"]["source_id"], set()).add(chunk["id"])
            self._chunk_ids = {s: frozenset(ids) for s, ids in by_source.items()}
        within = frozenset().union(*(self._chunk_ids.get(s, ()) for s in scope["sources"]))
        record = dict(
            companies=scope["companies"],
            documents=len(scope["sources"]),
            period=scope["period"],
        )
        for key in ("report_types", "events", "months"):
            if key in scope:
                record[key] = scope[key]
        return within, record

    def _dense_candidates(self, query, candidate_k, records, chunks, keep=None, within=None):
        """One query's dense (and fused BM25) candidates, folded and expanded; (list, fused).

        The search pools follow ``candidate_k``; ``keep`` (default ``candidate_k``) caps the
        candidates kept for reranking, so a per-company query searches as widely as the
        question but adds fewer candidates (#38).
        """
        keep = candidate_k if keep is None else keep
        parents = uses_parents(self.fingerprint)
        bridge = _HybridBridge(self._repository, self._index)
        # Children fold into parents; the wider pool covers about the old 20 chunks' text.
        pool = min(POOL_MAX, POOL_FACTOR * candidate_k) if parents else candidate_k
        fused = self._keyword_fusion
        while True:
            ranked = bridge.search(query, pool, within)
            if fused:
                try:
                    lexical = bridge.keyword(query, pool, within)
                except RetrievalError as exc:
                    # The keyword index takes at most 256 distinct terms. A longer
                    # question, such as a follow-up with its context, keeps its dense
                    # results instead of failing as a whole.
                    if exc.code != "QUESTION_TOO_LONG":
                        raise
                    fused = False
                else:
                    ranked = fuse(ranked, lexical)
            hits = page_parents(ranked, records, chunks)
            results = deduplicate_evidence(expand_evidence(hits, records, parents=parents), keep)
            # Hits packed into a few pages fold to fewer candidates: widen once more (#16).
            if not parents or len(results) >= keep or pool >= POOL_MAX:
                return results, fused
            pool = min(POOL_MAX, 2 * pool)

    def _versions(self):
        if self._version_map is None:
            self._version_map = build_versions(self._corpus()[0], self._companies())
        return self._version_map

    def version_note(self, question, source, location):
        """What an answer must know about this text of a filing (#107); '' with the option off."""
        if not self._filing_versions:
            return ""
        versions = self._versions()
        # Any page of the notice: the agent may hold the page before the one printing the row.
        rows = versions.changes_for(question, {source})
        page = versions.page_note(source, location)
        return versions.note(source) + page + "".join(c.note() for c in rows)

    def _replaced(self, query, relations):
        """Whether the question asks the period of a report a replacement took over."""
        filings, asked = self._versions().filings, question_period(query)
        return any(r.kind == "replaced" and filings[r.older].period in asked for r in relations)

    def _with_versions(self, raw, query, top_k, candidate_k, records, chunks):
        """Bring what changed the asked filings into the hand-off, and say so (#107).

        A correction notice is short and a report repeats its figures on many pages, so the
        notice rarely wins a slot on its own: up to VERSION_SLOTS of the newer filings' best
        items go first. Every item of a filing with a relation carries a note for the model.
        A question whose filings have no relation is left exactly as it was. With
        versions_asked_only (#124), only a question asking a figure a notice's table changed
        gets slots, or one asking the period of a report a replacement took the place of
        (no table says which of its figures changed); any other keeps its hand-off, each
        text of a related filing noted.
        """
        versions = self._versions()
        scope = self._companies().scope(query, by_period=True)
        asked = set(scope["sources"]) if scope else set()
        asked.update(s for item in raw["results"] for s in _sources_of(item))
        relations = versions.newer(asked)
        if not relations:
            return []
        newer = {r.newer for r in relations}
        held = {normalized(item["text"]) for item in raw["results"]}
        raw["versions"] = sorted({f"{r.kind}:{r.newer}:{r.older}" for r in relations})
        # The page printing the asked figure's change comes first: a notice covering six
        # periods has six tables that all read alike to the reranker.
        pinned, extra = [], {}
        for change in versions.changes_for(query, newer):
            page = frozenset(
                c["id"]
                for c in self._corpus()[1]
                if c["metadata"]["source_id"] == change.source
                and c["metadata"]["location"] == change.location
            )
            hits, _ = self._dense_candidates(query, 1, records, chunks, 1, page)
            for item in hits[:1]:
                key = normalized(item["text"])
                extra[key] = f"{extra.get(key, '')}{change.note()}"
                if key not in {normalized(p["text"]) for p in pinned}:
                    pinned.append(item)
        if self._versions_asked_only and not pinned and not self._replaced(query, relations):
            raw["results"] = [_noted(item, versions, {}) for item in raw["results"]]
            raw["method"] += "; filing versions (notes)"
            return []
        within = frozenset(
            c["id"] for c in self._corpus()[1] if c["metadata"]["source_id"] in newer
        )
        found, _ = self._dense_candidates(query, candidate_k, records, chunks, candidate_k, within)
        taken = held | {normalized(item["text"]) for item in pinned}
        fresh = [item for item in found if normalized(item["text"]) not in taken]
        if self._reranker is not None and fresh:
            scores = self._reranker.score(query, [row["text"] for row in fresh])
            fresh = [fresh[i] for i in ranked_indices(scores, len(fresh))]
        added = pinned + fresh[: max(0, VERSION_SLOTS - len(pinned))]
        results = added + [item for item in raw["results"] if normalized(item["text"]) not in extra]
        for i in range(len(results) - 1, -1, -1):
            if len(results) > top_k and not _sources_of(results[i]) & newer:
                del results[i]
        raw["results"] = [_noted(item, versions, extra) for item in results[:top_k]]
        raw["method"] += "; filing versions"
        return added

    def retrieve(
        self,
        question: str,
        top_k: int = 8,
        *,
        strategy: str = "hybrid",
        rewrite: str | None = None,
    ) -> RetrievalResult:
        """``rewrite`` (K4, checked by retrieval.rewrite) leads retrieval, filtering, splitting
        and reranking; the question's own candidates join the pool, and the answer still sees
        the question."""
        if self._closed:
            raise RetrievalError("RETRIEVAL_CLOSED")
        validate_query(question, top_k, maximum=20)
        if strategy not in {"dense", "hybrid"}:
            raise RetrievalError("RETRIEVAL_INVALID")
        try:
            started = time.perf_counter()
            candidate_k = self._candidate_k or top_k
            validate_query(question, candidate_k, maximum=20)
            if candidate_k < top_k:
                raise RetrievalError("RETRIEVAL_INVALID")
            records, chunks = self._corpus()
            query = self._retrieval_query(question)
            discarded = None
            if rewrite is not None:
                if strategy != "dense":
                    raise RetrievalError("RETRIEVAL_INVALID")
                # Whoever wrote it, a rewrite must keep the question's companies and years.
                rewrite, discarded = check_rewrite(question, rewrite, self._companies())
                if rewrite is not None:
                    validate_query(rewrite, candidate_k, maximum=20)
            lead = query if rewrite is None else self._retrieval_query(rewrite)
            # One ranked candidate list per query; only a split question has more than one.
            queries, views = [lead], None
            if not records:
                raw = dict(queries=[question.strip()], results=[], method="empty corpus")
            elif strategy == "dense":
                queries += self._company_queries(lead)
                views, fused, scopes = [], False, []
                for i, text in enumerate(queries):
                    keep = candidate_k if i == 0 else min(SPLIT_CANDIDATES, candidate_k)
                    within, scope = self._scope(text)
                    results, used = self._dense_candidates(
                        text, candidate_k, records, chunks, keep, within
                    )
                    views.append(results)
                    scopes.append(scope)
                    fused = used if i == 0 else fused
                if rewrite is not None:
                    # The question's own candidates share the pool with the rewrite's, taken
                    # in turn up to the usual candidate_k: the reranker scores at most 20.
                    within, _ = self._scope(query)
                    own, _ = self._dense_candidates(
                        query, candidate_k, records, chunks, candidate_k, within
                    )
                    views[0] = interleave([views[0], own], candidate_k)
                raw = dict(
                    queries=queries,
                    results=interleave(views[1:] + views[:1]),
                    method="dense; "
                    + (
                        f"split by company into {len(queries) - 1} queries, question kept, "
                        "each named company covered; "
                        if len(queries) > 1
                        else ""
                    )
                    + (
                        "searched the named companies' filings"
                        + (
                            " of the named periods"
                            if self._filter in {"company_period", "company_period_type"}
                            else ""
                        )
                        + (" and report types" if self._filter == "company_period_type" else "")
                        + "; "
                        if any(scopes)
                        else ""
                    )
                    + ("BM25 fused by reciprocal rank (k=60); " if fused else "")
                    + (
                        "BM25 skipped, too many terms; "
                        if self._keyword_fusion and not fused
                        else ""
                    )
                    + "table rows stand for their page; source-position expansion; "
                    + (
                        "children stand for their parent block; "
                        if uses_parents(self.fingerprint)
                        else ""
                    )
                    + "text deduplication",
                )
                if any(scopes):
                    raw["scopes"] = scopes
            else:
                # The legacy hybrid path keeps its own fresh copies, as before.
                raw = retrieve_hybrid(
                    _HybridBridge(self._repository, self._index),
                    self._repository.records(),
                    query,
                    candidate_k,
                )
            if query != question:
                raw["method"] = "query in the library's letter case; " + raw["method"]
            if discarded is not None:
                raw["rewrite_discarded"] = discarded
            if rewrite is not None and views is not None:
                raw["rewrite"] = lead
                raw["method"] = (
                    "rewritten for retrieval, the question's own candidates kept; " + raw["method"]
                )
            retrieved_ms = round((time.perf_counter() - started) * 1000, 3)
            candidates = raw["results"]
            rerank_started = time.perf_counter()
            if views is not None and len(views) > 1:
                # Each query's candidates are reranked against that query; the hand-off is
                # the question's own best, with each named company's best put in if missing.
                if self._reranker is not None:
                    ranked = []
                    for text, view in zip(queries, views, strict=True):
                        if not view:
                            ranked.append(view)
                            continue
                        scores = self._reranker.score(text, [row["text"] for row in view])
                        ranked.append([view[i] for i in ranked_indices(scores, len(view))])
                    views = ranked
                    raw["method"] += "; Qwen3-Reranker-0.6B"
                # The hand-off is taken from the candidates themselves, so each item carries
                # every view's sources and is one of the recorded candidates.
                pool = {normalized(item["text"]): item for item in candidates}
                directory = self._companies()
                owners = [
                    (
                        directory.companies[key].sources,
                        next(
                            (
                                v
                                for t, v in zip(queries[1:], views[1:], strict=True)
                                if directory.named(t) == [key]
                            ),
                            [],
                        ),
                    )
                    for key in directory.named(lead)[:SPLIT_COMPANIES]
                ]
                picked = covering(views, owners, top_k)
                raw["results"] = [pool[normalized(item["text"])] for item in picked]
            elif self._reranker is not None and candidates:
                scores = self._reranker.score(lead, [row["text"] for row in candidates])
                order = ranked_indices(scores, len(candidates))
                raw["results"] = [candidates[i] for i in order[:top_k]]
                raw["method"] += "; Qwen3-Reranker-0.6B"
            else:
                raw["results"] = candidates[:top_k]
            if self._filing_versions and views is not None:
                added = self._with_versions(raw, lead, top_k, candidate_k, records, chunks)
                candidates = recorded_pool(raw["results"], added, candidates)
            metrics = dict(
                candidate_count=len(candidates),
                selected_count=len(raw["results"]),
                retrieval_ms=retrieved_ms,
                rerank_ms=round((time.perf_counter() - rerank_started) * 1000, 3),
                rerank_enabled=self._reranker is not None,
            )
            catalog = make_catalog(raw["results"])
            by_anchor = {
                (c["metadata"]["source_id"], c["metadata"]["location"], c["metadata"]["chunk"]): c
                for c in chunks
            }
            parents = {f"E{i}": hit for i, hit in enumerate(raw["results"], 1)}

            def source(meta):
                return SourceReference.from_record(
                    self._repository.get_record(meta["source_id"], meta["location"])
                )

            evidence = []
            for entry in catalog:
                parent = parents[entry["parent_evidence_id"]]
                meta = parent["metadata"]
                anchor = by_anchor[(meta["source_id"], meta["location"], meta["chunk"])]
                evidence.append(
                    Evidence(
                        evidence_id=entry["id"],
                        parent_evidence_id=entry["parent_evidence_id"],
                        chunk_id=anchor["id"],
                        text=entry["text"],
                        source=source(meta),
                        scope=parent["evidence_scope"],
                        parent_text_sha256=entry["parent_text_sha256"],
                        start=entry["start"],
                        end=entry["end"],
                        equivalent_sources=tuple(source(m) for m in entry["equivalent_sources"]),
                    )
                )
            result = RetrievalResult(
                snapshot_id=uuid4().hex,
                queries=tuple(raw["queries"]),
                evidence=tuple(evidence),
                _catalog_json=json.dumps(catalog, ensure_ascii=False, allow_nan=False),
                _legacy_json=json.dumps(raw, ensure_ascii=False, allow_nan=False),
                metrics=metrics,
            )
            if self._observer is not None:
                self._observer(
                    dict(
                        snapshot_id=result.snapshot_id,
                        candidates=deepcopy(candidates),
                        selected=deepcopy(raw["results"]),
                        # What each query was limited to (#88), only when one was.
                        **({"scopes": deepcopy(raw["scopes"])} if "scopes" in raw else {}),
                    )
                )
            return result
        except QueryTooLongError:
            raise RetrievalError("QUESTION_TOO_LONG") from None
        except RetrievalError:
            raise
        except Exception:
            raise RetrievalError("RETRIEVAL_FAILED") from None

    def close(self) -> None:
        self._closed = True
        self._corpus_copy = None
        failure = False
        if not self._released:
            try:
                if self._owns_index:
                    self._index.close()
            except Exception:
                failure = True
            else:
                self._released = True
        if not self._reranker_released:
            try:
                self._reranker.close()
            except Exception:
                failure = True
            else:
                self._reranker_released = True
        if failure:
            raise RetrievalError("RETRIEVAL_FAILED") from None

    def tool_session(self, **kwargs):
        if self._closed:
            raise RetrievalError("RETRIEVAL_CLOSED")
        from kb_agent.agents.tools import ReadOnlyToolSession, ToolError

        validate_current = kwargs.pop("validate_current")

        def validate_open(corpus_id):
            if self._closed:
                raise ToolError("TOOL_SESSION_CLOSED")
            validate_current(corpus_id)

        return ReadOnlyToolSession(
            self._repository, self._index, validate_current=validate_open, **kwargs
        )

    def __enter__(self) -> "RetrievalService":
        if self._closed:
            raise RetrievalError("RETRIEVAL_CLOSED")
        return self

    def __exit__(self, *args) -> None:
        self.close()


def build_memory_retriever(
    records: list[dict], *, settings: LocalSettings | None = None, desktop=False
) -> RetrievalService:
    """Build from caller-provided records without reading original source paths."""
    rows = snapshot_records(records)
    backend = None
    reranker = None
    try:
        if rows:
            from kb_agent.retrieval.local_demo import LocalIndex

            if desktop:
                from kb_agent.retrieval.api_rerank import create_reranker
                from kb_agent.retrieval.models import DesktopIndex

                backend = DesktopIndex(rows, settings=settings)
                if settings.rerank_enabled:
                    reranker = create_reranker(settings)
            else:
                backend = LocalIndex(rows, settings=settings)
        repository = MemoryRepository(rows, backend.chunks if backend is not None else [])
        return RetrievalService(
            repository,
            LocalIndexAdapter(backend, repository),
            owns_index=True,
            reranker=reranker,
            candidate_k=20 if desktop else None,
            fingerprint=getattr(backend, "fingerprint", None),
        )
    except BaseException:
        for resource in (backend, reranker):
            if resource is not None:
                try:
                    resource.close()
                except BaseException:
                    pass  # Attempt both; preserve the original construction failure.
        raise
