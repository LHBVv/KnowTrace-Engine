"""Local navigation and evidence reads; no generation, network or file-path tools."""

import functools
import json
import operator
import threading
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Annotated, Literal, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, create_model, model_validator

from kb_agent.agents.registry import BY_NAME, PROVIDED, load
from kb_agent.domain.evidence import SourceReference
from kb_agent.retrieval.interfaces import RetrievalError, SearchHit
from kb_agent.retrieval.keyword import KeywordHit
from kb_agent.retrieval.library import LIBRARY_ERRORS
from kb_agent.retrieval.retrieval_queries import WHOLE_RECORD_CHARACTERS

# search_each_filing (#91 follow-up): filings searched per call, and pages kept per filing.
MAX_FILINGS, FILING_HITS = 6, 2
PERIODIC = {"annual": 0, "half": 1, "q3": 2, "q1": 3}
DocID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
LocatorID = Annotated[str, Field(pattern=r"^L[0-9a-f]{32}_[1-9][0-9]{0,3}$")]
ContextID = Annotated[str, Field(pattern=r"^C[0-9a-f]{32}_[1-9][0-9]{0,3}$")]


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArguments(Arguments):
    query: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    top_k: int = Field(default=5, ge=1, le=5)


class ContextArguments(Arguments):
    ref_id: LocatorID
    start: int | None = Field(default=None, ge=0, le=1_000_000)
    max_chars: int = Field(default=2000, ge=1, le=4000)


class OutlineArguments(Arguments):
    doc_id: DocID
    offset: int = Field(default=0, ge=0, le=1_000_000)
    limit: int = Field(default=20, ge=1, le=20)


class FinishArguments(Arguments):
    status: Literal["sufficient", "insufficient"]
    context_ids: list[ContextID] = Field(max_length=5)
    decision: Literal["answer_ready", "source_gap", "lookup_incomplete"] | None = None

    @model_validator(mode="after")
    def check_decision(self):
        # Optional only for older injected planners. This is a model assessment,
        # not proof that the selected text covers every part of the question.
        if self.decision is not None:
            ready = self.decision != "lookup_incomplete"
            if (self.status == "sufficient") != ready or bool(self.context_ids) != ready:
                raise ValueError("Inconsistent finish decision")
        return self


class CalculationInput(Arguments):
    context_id: ContextID
    # The figure as the read text writes it, e.g. "16,883,810.25万元".
    figure: str = Field(min_length=1, max_length=64, pattern=r"\d")


class CalculateArguments(Arguments):
    op: Literal["yoy", "share", "diff", "sum"]
    inputs: list[CalculationInput] = Field(min_length=2, max_length=8)


class SkillArguments(Arguments):
    name: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+){0,7}$")


# #91 follow-up (11-04): the report types a filing search may keep to, as doc_report_type has them.
FilingKind = Literal[
    "annual", "half", "q1", "q3", "announcement", "prospectus", "ir_record", "market"
]
FilingYear = Annotated[int, Field(ge=1990, le=2100)]


class FilingSearchArguments(Arguments):
    query: str = Field(min_length=1, max_length=200, pattern=r"\S")
    company: str = Field(min_length=2, max_length=40, pattern=r"\S")
    years: list[FilingYear] = Field(default_factory=list, max_length=4)
    kinds: list[FilingKind] = Field(default_factory=list, max_length=8)


class CatalogArguments(Arguments):
    # The catalog MCP server's list_filings (#41): empty company / year 0 mean all.
    company: str = Field(default="", max_length=40)
    year: int = Field(default=0, ge=0, le=2100)

    @model_validator(mode="after")
    def check_year(self):
        if self.year and self.year < 1990:
            raise ValueError("A report year, or 0")
        return self


class KeywordAction(Arguments):
    tool: Literal["keyword_search"]
    arguments: SearchArguments


class VectorAction(Arguments):
    tool: Literal["vector_search"]
    arguments: SearchArguments


class ContextAction(Arguments):
    tool: Literal["read_context"]
    arguments: ContextArguments


class OutlineAction(Arguments):
    tool: Literal["document_outline"]
    arguments: OutlineArguments


class FinishAction(Arguments):
    tool: Literal["finish"]
    arguments: FinishArguments


class CalculateAction(Arguments):
    tool: Literal["calculate"]
    arguments: CalculateArguments


class SkillAction(Arguments):
    tool: Literal["load_skill"]
    arguments: SkillArguments


class FilingSearchAction(Arguments):
    tool: Literal["search_each_filing"]
    arguments: FilingSearchArguments


class CatalogAction(Arguments):
    tool: Literal["list_filings"]
    arguments: CatalogArguments


ACTION = TypeAdapter(
    Annotated[
        KeywordAction | VectorAction | ContextAction | OutlineAction | FinishAction,
        Field(discriminator="tool"),
    ]
)
# With the calculator (#86, agent_calculator = "on"); the default schema stays as it was.
CALCULATOR_ACTION = TypeAdapter(
    Annotated[
        KeywordAction
        | VectorAction
        | ContextAction
        | OutlineAction
        | CalculateAction
        | FinishAction,
        Field(discriminator="tool"),
    ]
)
TOOL_ERRORS = {
    "TOOL_INVALID",
    "TOOL_SOURCE_LIMIT",
    "TOOL_TARGET_NOT_FOUND",
    "TOOL_RESULT_INVALID",
    "TOOL_RESULT_TOO_LARGE",
    "TOOL_BUDGET_EXCEEDED",
    "TOOL_SESSION_CLOSED",
    "TOOL_SESSION_BUSY",
    "TOOL_FAILED",
}


class ToolError(ValueError):
    def __init__(self, code):
        if code not in TOOL_ERRORS | LIBRARY_ERRORS:
            raise ValueError("Unknown tool error")
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class ToolLimits:
    max_calls: int = 16
    max_result_bytes: int = 16 * 1024
    max_total_bytes: int = 64 * 1024

    def __post_init__(self):
        if (
            type(self.max_calls) is not int
            or not 1 <= self.max_calls <= 32
            or any(
                type(n) is not int or not 1 <= n <= 256 * 1024
                for n in (self.max_result_bytes, self.max_total_bytes)
            )
        ):
            raise ToolError("TOOL_INVALID")


def action_adapter(calculator=False, skills=False, catalog=False, provided=(), filings=False):
    """The action validator with the optional calculator (#86), skills (#43), catalog (#41),
    provided tools (#92, e.g. relation_lookup) and the filing search (#91 follow-up).

    Optional actions join the default five in registry order, finish last; the same
    choice always gives the same adapter object, however it is passed.
    """
    chosen = set(provided)
    if not chosen <= set(PROVIDED):
        raise ValueError("Unknown provided tool")
    return _adapter(
        bool(calculator),
        bool(skills),
        bool(catalog),
        tuple(n for n in PROVIDED if n in chosen),
        bool(filings),
    )


@functools.cache
def provided_action(name):
    """The action model of a provided tool, from its registry declaration (#92)."""
    return create_model(
        f"ProvidedAction_{name}",
        __base__=Arguments,
        tool=(Literal[name], ...),  # pyright: ignore[reportInvalidTypeForm]
        arguments=(load(BY_NAME[name].arguments), ...),
    )


@functools.cache
def _adapter(calculator, skills, catalog, provided=(), filings=False):
    if not (skills or catalog or provided or filings):
        return CALCULATOR_ACTION if calculator else ACTION
    members = [KeywordAction, VectorAction, ContextAction, OutlineAction]
    members += [FilingSearchAction] if filings else []
    members += [
        action
        for on, action in (
            (calculator, CalculateAction),
            (skills, SkillAction),
            (catalog, CatalogAction),
        )
        if on
    ]
    members += [provided_action(name) for name in provided]
    union = functools.reduce(operator.or_, [*members, FinishAction])
    return TypeAdapter(Annotated[union, Field(discriminator="tool")])  # pyright: ignore


SKILL_ACTION = action_adapter(skills=True)
CALCULATOR_SKILL_ACTION = action_adapter(calculator=True, skills=True)
# Every local action, for reading saved runs whatever options they ran with.
LOCAL_ACTIONS = action_adapter(
    calculator=True, skills=True, catalog=True, provided=PROVIDED, filings=True
)


def action_schema(calculator=False, skills=False, catalog=False, provided=(), filings=False):
    """A fresh JSON Schema for the planner's one constrained tool action."""
    return action_adapter(calculator, skills, catalog, provided, filings).json_schema()


class ReadOnlyToolSession:
    """One immutable corpus, live corpus checks, request-scoped handles.

    Navigation previews are not selected evidence. Only read_context results
    may be chosen at finish. Callers must recheck source validity before later
    generation/history reads.
    """

    def __init__(
        self,
        repository,
        index,
        *,
        validate_current,
        read_lock=nullcontext,
        permitted_document=None,
        limits=None,
        calculator=False,
        skills=(),
        catalog=None,
        finish_check=False,
        profile=None,
        providers=None,
        search_filter=None,
        filing_search=False,
        documents=None,
    ):
        self.repository, self.index = repository, index
        if search_filter not in {None, "company", "company_period", "company_period_type"}:
            raise ToolError("TOOL_INVALID")
        # #91 follow-up: searches naming companies keep to their filings (_search_scope).
        self._search_filter = search_filter
        # #110: the document types a specialist may search; None is every type.
        self._documents = documents
        if profile is not None:
            # #92: the request's own tool profile, for the planner of this request.
            self.tool_profile = profile
        # #92 step 2: provided tools (name -> callable(arguments) -> data), navigation only.
        self._providers = dict(providers or {})
        if calculator or skills or catalog is not None or self._providers or filing_search:
            # #86: the fixed calculator over read text; #43: instruction skills; #41: the
            # catalog MCP server's list_filings; #91 follow-up: search_each_filing. The loop
            # reads the adapter from here.
            self.action_adapter = action_adapter(
                calculator,
                bool(skills),
                catalog is not None,
                tuple(self._providers),
                filing_search,
            )
        self._skills = {skill.name: skill for skill in skills}
        self._catalog = catalog
        # #64: finish_gaps checks a finish's contexts against what the question names.
        self._finish_check, self._directory = finish_check, None
        # #10: a follow-up's conversation subject (set_subject); None leaves searches as is.
        self._subject, self._source_chunks = None, None
        self._record_positions = None  # (doc_id, location) -> position_id, for _located
        self._calculations = {}
        self.corpus_id, self.session_id = repository.corpus_id, uuid4().hex
        self.validate_current, self.read_lock = validate_current, read_lock
        # Trusted caller hook; model arguments cannot change document visibility.
        self.permitted_document = permitted_document or (lambda doc_id: True)
        self._restricted_documents = permitted_document is not None
        self.limits = limits or ToolLimits()
        self._locators, self._contexts, self._seen_docs = {}, {}, set()
        self._calls = self._bytes = 0
        self._closed = False
        self._finished = False
        self._selected = None
        self._lock = threading.Lock()
        self._positions = {}
        for chunk in repository.chunks():
            meta = chunk["metadata"]
            self._positions.setdefault(meta["position_id"], chunk["id"])

    def _record(self, chunk_id):
        chunk = self.repository.get_chunk(chunk_id)
        meta = chunk["metadata"]
        if not self.permitted_document(meta["doc_id"]):
            raise ToolError("TOOL_TARGET_NOT_FOUND")
        record = self.repository.get_record(meta["source_id"], meta["location"])
        if any(
            record[k] != meta[k]
            for k in ("doc_id", "position_id", "document_revision", "source_id")
        ):
            raise ToolError("TOOL_RESULT_INVALID")
        return chunk, record

    def _locator(self, chunk_id):
        ref_id = f"L{self.session_id}_{len(self._locators) + 1}"
        self._locators[ref_id] = chunk_id
        chunk, record = self._record(chunk_id)
        match_start, match_end = self._match_span(chunk, record)
        self._seen_docs.add(record["doc_id"])
        return dict(
            ref_id=ref_id,
            doc_id=record["doc_id"],
            document_revision=record["document_revision"],
            position_id=record["position_id"],
            location=record["location"],
            source=record["source"],
            match_start=match_start,
            match_end=match_end,
        )

    @staticmethod
    def _match_span(chunk, record):
        prefix_length = len(record.get("context_prefix", ""))
        body = chunk["text"][prefix_length:]
        start = record["text"].find(body, prefix_length)
        if start < 0:
            raise ToolError("TOOL_RESULT_INVALID")
        return start, start + len(body)

    def set_subject(self, text):
        """Set the conversation subject of a follow-up, as its completed
        question (the question plus the earlier question that named a company).

        A search whose own query names none of the library's companies then searches only
        the filings of the companies the subject names, in the years the subject or the
        query names, as the fixed flow's company_period filter would; the result says so in
        ``scope``. A query that names a company is searched as before. The planner writes
        its own queries and dropped the company ("前五名供应商 合计采购金额" after a CATL
        question found BYD's filing); the question it plans from already carried it.
        """
        if text is not None and (type(text) is not str or not text.strip()):
            raise ToolError("TOOL_INVALID")
        self._subject = text

    def _search_scope(self, query):
        """(chunk IDs, scope record) a search is limited to, else (None, None).

        With a search filter (#91 follow-up, 11-04), a query that names library companies
        searches only their filings, narrowed as the fixed flow's retrieval_filter of the same
        name narrows them (years, report types). In the v1.5 run a third of the agent's hits
        came from companies its query did not name. A query naming none searches under the
        conversation subject (#10) when there is one, else the whole library.
        """
        if not getattr(self.index, "supports_within", False) or (
            self._search_filter is None and self._subject is None and self._documents is None
        ):
            return None, None
        directory = self._company_directory()
        if directory.named(query):
            if self._search_filter is None and self._documents is None:
                return None, None
            scope = directory.scope(
                query,
                by_period=self._search_filter in {"company_period", "company_period_type"},
                by_type=self._search_filter == "company_period_type",
            )
            origin = "query"
        elif self._subject is not None:
            scope = directory.scope(self._subject + "\n" + query, by_period=True)
            origin = "conversation"
        else:
            return None, None
        if scope is None:
            return None, None
        chunks = self._chunks_by_source()
        sources = self._allowed(directory, cast(frozenset[str], scope["sources"]))
        within = frozenset().union(*(chunks.get(s, ()) for s in sources))
        record = dict(
            source=origin,
            companies=list(cast(list[str], scope["companies"])),
            documents=len(sources),
        )
        return within, record

    def _allowed(self, directory, sources):
        """These sources within the session's document types; all of them when none fits."""
        if self._documents is None:
            return sources
        kept = [s for s in sources if directory.periods[s][1] in self._documents]
        return frozenset(kept) or sources

    def _search(self, action):
        args = action.arguments
        keyword = action.tool == "keyword_search"
        method = self.index.keyword_search if keyword else self.index.search
        within, scope = self._search_scope(args.query)
        if within is None:
            hits = method(args.query, args.top_k)
        else:
            hits = method(args.query, args.top_k, within=within)
        expected = KeywordHit if keyword else SearchHit
        if (
            not isinstance(hits, (tuple, list))
            or len(hits) > args.top_k
            or any(not isinstance(hit, expected) for hit in hits)
            or len({hit.chunk_id for hit in hits}) != len(hits)
        ):
            raise ToolError("TOOL_RESULT_INVALID")
        result = self._hit_rows(hits, set())
        if scope is not None:
            return dict(hits=result, returned=len(result), scope=scope)
        return dict(hits=result, returned=len(result))

    def _hit_rows(self, hits, targets):
        """Locators of permitted hits; rows of one page are one page to read (``targets``)."""
        result = []
        for hit in hits:
            chunk = self.repository.get_chunk(hit.chunk_id)
            if not self.permitted_document(chunk["metadata"]["doc_id"]):
                continue
            target = self._page_chunk(chunk)
            if target in targets:
                continue
            targets.add(target)
            result.append(
                dict(
                    **self._locator(target),
                    score=hit.score,
                    score_type=hit.score_type,
                    preview=chunk["text"][:256],
                    preview_truncated=len(chunk["text"]) > 256,
                )
            )
        return result

    def _search_each(self, args):
        """The best pages of each of one company's filings (#91 follow-up, 11-04).

        A question over several periods ("2024 年末、2025 年末和 2026 年 6 月末") needs a
        passage from each filing, while one search's top hits often all come from one of
        them. The company's filings of the years given (all years when none; dated
        documents dated as #88 does) and of the kinds given (any when none) are searched
        one by one, keyword and vector, keeping at most FILING_HITS pages each. Periodic
        reports come first, newest first, at most MAX_FILINGS filings.
        """
        if not getattr(self.index, "supports_within", False):
            return dict(hits=[], returned=0, filings=[], refused="FILING_SEARCH_UNAVAILABLE")
        directory = self._company_directory()
        named = directory.named(args.company)
        if len(named) != 1:
            return dict(hits=[], returned=0, filings=[], refused="COMPANY_NOT_IN_LIBRARY")
        company = directory.companies[named[0]]
        years = set(args.years)
        sources = [
            s
            for s in self._allowed(directory, company.sources)
            if (not years or directory.in_period(s, years))
            and (not args.kinds or directory.periods[s][1] in args.kinds)
        ]

        def order(source):
            year, kind = directory.periods[source]
            date = directory.dated.get(source, (None, None))[0] or ""
            newest = year or (int(date[:4]) if date[:4].isdigit() else 0)
            return (kind not in PERIODIC, -newest, PERIODIC.get(kind, 9), source)

        sources.sort(key=order)
        chunks = self._chunks_by_source()
        result, filings, targets = [], [], set()
        for source in sources[:MAX_FILINGS]:
            within = chunks.get(source, frozenset())
            hits = [
                *self.index.keyword_search(args.query, FILING_HITS, within=within),
                *self.index.search(args.query, FILING_HITS, within=within),
            ]
            if any(not isinstance(hit, (KeywordHit, SearchHit)) for hit in hits):
                raise ToolError("TOOL_RESULT_INVALID")
            rows = self._hit_rows(hits, targets)[:FILING_HITS]
            year, kind = directory.periods[source]
            date = directory.dated.get(source, (None, None))[0]
            filings.append(
                dict(year=year, kind=kind, **({"date": date} if date else {}), hits=len(rows))
            )
            result.extend(rows)
        return dict(
            hits=result,
            returned=len(result),
            company=company.name,
            filings=filings,
            filings_total=len(sources),
        )

    def _located(self, value):
        """A provided tool's sources as locators (#91 follow-up, 11-04).

        A source naming a document and a location of this corpus gets a ``ref_id`` the
        planner reads with read_context, one step from a relation to its original text;
        the document identifier itself never reaches the planner. In the v1.5 run the
        agent used relation_lookup 7 to 9 times in 175 turns: each lead still had to be
        searched for again before it could be read.
        """
        if isinstance(value, list):
            return [self._located(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {k: self._located(v) for k, v in value.items() if k != "doc_id"}
        if "doc_id" in value and type(value.get("location")) is str:
            if self._record_positions is None:
                self._record_positions = {
                    (r["doc_id"], r["location"]): r["position_id"]
                    for r in self.repository.records()
                }
            position = self._record_positions.get((value["doc_id"], value["location"]))
            chunk = self._positions.get(position)
            if chunk is not None and self.permitted_document(value["doc_id"]):
                result["ref_id"] = self._locator(chunk)["ref_id"]
        return result

    def _company_directory(self):
        from kb_agent.retrieval.companies import CompanyDirectory

        if self._directory is None:
            self._directory = CompanyDirectory(self.repository.records())
        return self._directory

    def _chunks_by_source(self):
        if self._source_chunks is None:
            by_source = {}
            for chunk in self.repository.chunks():
                by_source.setdefault(chunk["metadata"]["source_id"], set()).add(chunk["id"])
            self._source_chunks = {s: frozenset(ids) for s, ids in by_source.items()}
        return self._source_chunks

    def _page_chunk(self, chunk):
        """A PDF table-row hit locates its page when the whole page fits, as page_parents does.

        The preview stays the matched row; reading the locator returns the page from its start.
        """
        meta = chunk["metadata"]
        record = self.repository.get_record(meta["source_id"], meta["location"])
        if "pdf_table_id" not in record:
            return chunk["id"]
        try:
            page = self.repository.get_record(meta["source_id"], f"第 {record['page']} 页")
        except RetrievalError:
            return chunk["id"]
        if "pdf_table_id" in page or len(page["text"]) > WHOLE_RECORD_CHARACTERS:
            return chunk["id"]
        return self._positions.get(page["position_id"], chunk["id"])

    def _outline(self, args):
        if args.doc_id not in self._seen_docs or not self.permitted_document(args.doc_id):
            raise ToolError("TOOL_TARGET_NOT_FOUND")
        rows = [r for r in self.repository.records() if r["doc_id"] == args.doc_id]
        selected = rows[args.offset : args.offset + args.limit]
        positions = [self._locator(self._positions[r["position_id"]]) for r in selected]
        next_offset = args.offset + len(selected)
        return dict(
            positions=positions,
            total=len(rows),
            next_offset=next_offset if next_offset < len(rows) else None,
        )

    def _context(self, args):
        if args.ref_id not in self._locators:
            raise ToolError("TOOL_TARGET_NOT_FOUND")
        chunk_id = self._locators[args.ref_id]
        chunk, record = self._record(chunk_id)
        start, continued = args.start, None
        if start is None:
            start = max(0, self._match_span(chunk, record)[0] - 256)
        if start >= len(record["text"]):
            # #91 follow-up (11-04): every past-the-end read of the v1.5 run came right after
            # the planner had read a whole position and wanted the page after it, which no
            # tool offered; the read continues there, under a new locator, instead of failing.
            following = self._following(record)
            if args.start is None or following is None:
                raise ToolError("TOOL_INVALID")
            continued = self._locator(following)
            chunk_id, start = following, 0
            chunk, record = self._record(chunk_id)
        end = min(len(record["text"]), start + args.max_chars)
        context_id = f"C{self.session_id}_{len(self._contexts) + 1}"
        source = SourceReference.from_record(record)
        value = dict(
            context_id=context_id,
            doc_id=record["doc_id"],
            document_revision=record["document_revision"],
            position_id=record["position_id"],
            chunk_id=chunk_id,
            source=asdict(source),
            text=record["text"][start:end],
            start=start,
            end=end,
            truncated=start > 0 or end < len(record["text"]),
            next_start=end if end < len(record["text"]) else None,
        )
        self._contexts[context_id] = value
        prefix = record.get("context_prefix", "")
        result = dict(
            context=value, context_prefix=prefix[:512], prefix_truncated=len(prefix) > 512
        )
        if continued is not None:
            result["continued"] = dict(ref_id=continued["ref_id"], location=continued["location"])
        return result

    def _following(self, record):
        """The position after a record in its document: the next PDF page, else the next record."""
        rows = [r for r in self.repository.records() if r["doc_id"] == record["doc_id"]]
        page = record.get("page")
        if type(page) is int:
            after = f"第 {page + 1} 页"
            found = next((r for r in rows if r["location"] == after), None)
        else:
            ids = [r["position_id"] for r in rows]
            index = ids.index(record["position_id"]) if record["position_id"] in ids else -1
            found = rows[index + 1] if 0 <= index < len(rows) - 1 else None
        return None if found is None else self._positions.get(found["position_id"])

    def _calculate(self, args):
        """A fixed calculation over figures of texts read in this session (#86).

        Every input names a context this session returned and a figure as that text writes
        it; the calculator checks the figure against the text. A refused calculation is an
        ordinary result with its reason, so the planner can correct it.
        """
        from kb_agent.grounding.calculator import CalculationError, calculate

        if any(item.context_id not in self._contexts for item in args.inputs):
            raise ToolError("TOOL_TARGET_NOT_FOUND")
        try:
            done = calculate(
                args.op,
                [(item.figure, self._contexts[item.context_id]["text"]) for item in args.inputs],
            )
        except CalculationError as exc:
            return dict(calculation=None, refused=exc.code)
        identifier = f"K{len(self._calculations) + 1}"
        value = dict(
            calculation_id=identifier,
            op=args.op,
            inputs=[
                dict(context_id=item.context_id, figure=figure)
                for item, figure in zip(args.inputs, done.inputs, strict=True)
            ],
            result=done.result,
            formula=done.formula,
        )
        self._calculations[identifier] = value
        return dict(calculation=value)

    def _load_skill(self, args):
        """An instruction text (#43): guidance for the planner, never selectable evidence."""
        skill = self._skills.get(args.name)
        if skill is None:
            raise ToolError("TOOL_TARGET_NOT_FOUND")
        return dict(skill=skill.name, instructions=skill.instructions)

    def finish_gaps(self, question, context_ids):
        """Years and companies the question names that these read contexts miss (#64).

        None without the check (agent_finish_check off); an unknown context leaves the
        rejection to finish itself.
        """
        if not self._finish_check:
            return None
        from kb_agent.agents.coverage import coverage_gaps
        from kb_agent.retrieval.companies import CompanyDirectory

        with self._lock:
            if any(i not in self._contexts for i in context_ids):
                return {}
            if self._directory is None:
                self._directory = CompanyDirectory(self.repository.records())
            return coverage_gaps(
                question, [self._contexts[i] for i in context_ids], self._directory
            )

    def _list_filings(self, args):
        """The catalog MCP server's answer (#41): navigation, never evidence.

        A server that is down, slow, refuses or answers out of contract is an observation
        (available false, a fixed code), so the planner goes on without the catalog.
        """
        from pydantic import ValidationError

        from kb_agent.agents.mcp_client import McpError
        from kb_agent.mcp_catalog import FilingList

        if self._catalog is None:
            return dict(available=False, error_code="MCP_UNAVAILABLE")
        # The request's own cancellation or deadline (a checkpoint inside the call) still
        # propagates: only MCP failures and an out-of-contract answer become observations.
        try:
            reply = self._catalog.call("list_filings", args.model_dump())
        except McpError as exc:
            return dict(available=False, error_code=exc.code)
        try:
            found = FilingList.model_validate(reply, strict=True)
        except ValidationError:
            return dict(available=False, error_code="MCP_RESULT_INVALID")
        return dict(available=True, **found.model_dump())

    def calculations(self, context_ids):
        """Calculations whose inputs all come from ``context_ids`` (copies, in order)."""
        with self._lock:
            chosen = set(context_ids)
            return [
                json.loads(json.dumps(value, ensure_ascii=False))
                for value in self._calculations.values()
                if {item["context_id"] for item in value["inputs"]} <= chosen
            ]

    def _finish(self, args):
        ids = args.context_ids
        if (
            len(set(ids)) != len(ids)
            or any(i not in self._contexts for i in ids)
            or args.status == "sufficient"
            and (not ids or any(not self._contexts[i]["text"].strip() for i in ids))
        ):
            raise ToolError("TOOL_INVALID")
        for identifier in ids:
            self._record(self._contexts[identifier]["chunk_id"])
        self._closed = True
        self._finished = True
        self._selected = (args.status, tuple(ids))
        return dict(status=args.status, contexts=[self._contexts[i] for i in ids])

    def top_up(self, chunk_ids, limit=5):
        """Read more of the best positions into a ready selection (#91 follow-up, 11-04).

        After a finish that selected texts, the positions of ``chunk_ids`` (the fixed
        retrieval's best, in order) are read here as read_context reads a hit, and those
        on positions not yet selected join the selection, up to ``limit`` texts. In the
        11-04 trial most wrong agent answers had finished on one or two texts while the
        fixed retrieval, which the fallback uses, often held the missing one. Added texts
        are real reads of this session, so every check of a selection applies to them.
        Returns how many joined; nothing joins an insufficient or restricted selection.
        """
        with self._lock, self.read_lock():
            if not self._finished or self._selected is None or self._restricted_documents:
                return 0
            status, chosen = self._selected[0], list(self._selected[1])
            if status != "sufficient":
                return 0
            self._check_current()
            positions = {self._contexts[i]["position_id"] for i in chosen}
            added = 0
            for chunk_id in chunk_ids:
                if len(chosen) >= limit:
                    break
                chunk = self.repository.get_chunk(chunk_id)
                if not self.permitted_document(chunk["metadata"]["doc_id"]):
                    continue
                target = self._page_chunk(chunk)
                _, record = self._record(target)
                if record["position_id"] in positions or not record["text"].strip():
                    continue
                locator = self._locator(target)
                read = self._context(ContextArguments(ref_id=locator["ref_id"]))
                chosen.append(cast(dict, read["context"])["context_id"])
                positions.add(record["position_id"])
                added += 1
            self._selected = (status, tuple(chosen))
            self._check_current()
            return added

    def _check_current(self):
        self.validate_current(self.corpus_id)
        if any(not self.permitted_document(doc_id) for doc_id in self._seen_docs):
            raise ToolError("LIBRARY_ACCESS_BLOCKED")

    def check_current(self):
        """Planner/fallback guard, including after finish; never return content."""
        with self._lock, self.read_lock():
            if self._closed and not self._finished:
                raise ToolError("TOOL_SESSION_CLOSED")
            self._check_current()

    def close(self):
        """Release this request's handles; the shared index remains caller-owned."""
        with self._lock:
            self._closed = True
            self._finished = False
            self._locators.clear()
            self._contexts.clear()
            self._calculations.clear()
            self._selected = None

    def check_fallback(self):
        """Fixed retrieval has no document-filter contract yet; fail closed."""
        self.check_current()
        if self._restricted_documents:
            raise ToolError("LIBRARY_ACCESS_BLOCKED")

    def selection(self):
        """Private export; paths stay out of planner observations."""
        from kb_agent.agents.selection import materialize

        with self._lock, self.read_lock():
            if not self._finished or self._selected is None:
                raise ToolError("TOOL_SESSION_CLOSED")
            self._check_current()
            try:
                result = materialize(self, *self._selected)
            except ToolError:
                raise
            except Exception:
                raise ToolError("TOOL_RESULT_INVALID") from None
            self._check_current()
            return result

    def execute(self, raw):
        """Validate before reads; publish neither handles nor evidence on failure."""
        with self._lock:
            if self._closed:
                raise ToolError("TOOL_SESSION_CLOSED")
            if self._calls >= self.limits.max_calls:
                raise ToolError("TOOL_BUDGET_EXCEEDED")
            self._calls += 1  # Invalid actions also consume the bounded call budget.
            try:
                if type(raw) is not dict:
                    raise ValueError
                encoded = json.dumps(raw, ensure_ascii=False, allow_nan=False)
                if len(encoded.encode("utf-8")) > 8192:
                    raise ValueError
                adapter = getattr(self, "action_adapter", ACTION)
                action = adapter.validate_json(encoded, strict=True)
            except Exception:
                raise ToolError("TOOL_INVALID") from None
            before = (
                dict(self._locators),
                dict(self._contexts),
                set(self._seen_docs),
                dict(self._calculations),
            )
            try:
                with self.read_lock():
                    self._check_current()
                    if action.tool in {"keyword_search", "vector_search"}:
                        data = self._search(action)
                    elif action.tool == "document_outline":
                        data = self._outline(action.arguments)
                    elif action.tool == "read_context":
                        data = self._context(action.arguments)
                    elif action.tool == "calculate":
                        data = self._calculate(action.arguments)
                    elif action.tool == "load_skill":
                        data = self._load_skill(action.arguments)
                    elif action.tool == "search_each_filing":
                        data = self._search_each(action.arguments)
                    elif action.tool == "list_filings":
                        data = self._list_filings(action.arguments)
                    elif action.tool in self._providers:
                        data = self._located(
                            self._providers[action.tool](action.arguments.model_dump())
                        )
                    else:
                        data = self._finish(action.arguments)
                    result = dict(
                        session_id=self.session_id,
                        corpus_id=self.corpus_id,
                        tool=action.tool,
                        data=data,
                    )
                    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
                    size = len(serialized.encode("utf-8"))
                    if size > self.limits.max_result_bytes:
                        raise ToolError("TOOL_RESULT_TOO_LARGE")
                    if self._bytes + size > self.limits.max_total_bytes:
                        raise ToolError("TOOL_BUDGET_EXCEEDED")
                    self._check_current()
                    self._bytes += size
                    return json.loads(serialized)  # No aliases to mutable session state.
            except Exception as exc:
                self._locators, self._contexts, self._seen_docs, self._calculations = before
                code = getattr(exc, "code", None)
                self._closed = code in LIBRARY_ERRORS or code == "TOOL_SESSION_CLOSED"
                self._finished = False
                raise ToolError(
                    code if code in TOOL_ERRORS | LIBRARY_ERRORS else "TOOL_FAILED"
                ) from None
