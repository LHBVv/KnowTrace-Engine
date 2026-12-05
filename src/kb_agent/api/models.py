"""Public answer/citation contract; no arbitrary legacy metadata or source paths."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kb_agent.domain.evidence import SourceReference


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WebSourceResponse(ResponseModel):
    source_id: str
    source: str
    location: str
    record_text_sha256: str
    source_type: Literal["web"]
    url: str
    original_url: str
    fetched_at: str
    published_at: None
    extractor_version: str
    page_truncated: bool


class SourceNote(ResponseModel):
    code: Literal["NETWORK_INCOMPLETE", "LOCAL_FALLBACK"]
    failures: list[dict[str, str]]


class CitationResponse(ResponseModel):
    request_id: str
    snapshot_id: str
    evidence_id: str
    supporting_quote: str
    source: SourceReference | WebSourceResponse
    scope: Literal["source_record", "chunk", "web_snapshot"]
    parent_text_sha256: str
    start: int
    end: int
    equivalent_sources: list[SourceReference]
    quote_origin: Literal["program_resolved_from_sent_evidence"]
    semantic_review: Literal["pending"]
    review_required: bool = False

    @model_validator(mode="after")
    def source_scope(self):
        if self.scope == "web_snapshot":
            if not isinstance(self.source, WebSourceResponse) or self.equivalent_sources:
                raise ValueError("Invalid web citation")
        elif self.source.source_type != "local":
            raise ValueError("Invalid local citation")
        return self


class CitationBoxesResponse(ResponseModel):
    """Where a cited quote stands on its PDF page (#97): one box per text line, in PDF
    points (x0, top, x1, bottom; origin top-left), with the page size to scale them."""

    page: int | None
    width: float | None = None
    height: float | None = None
    found: bool
    boxes: list[list[float]] = Field(max_length=500)


class CitationContextResponse(ResponseModel):
    text: str = Field(max_length=1400)
    quote_start: int = Field(ge=0)
    quote_end: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    origin: Literal["saved_sent_catalog"]


class CitationLookupResponse(CitationResponse):
    context: CitationContextResponse | None = None


class FigureMismatch(ResponseModel):
    """A cited figure whose unit, period or 合并/母公司 scope does not match its source (#29)."""

    figure: str = Field(max_length=64)
    check: Literal["unit", "period", "scope"]
    # unstated: the claim does not say whose figure it is and so reads as the group's.
    reason: Literal["unstated"] | None = None


class CalculationNote(ResponseModel):
    """A figure the agent's calculator computed from the cited evidence (#86), with its formula."""

    id: str = Field(pattern=r"^K[1-9][0-9]{0,2}$")
    result: str = Field(max_length=64)
    formula: str = Field(max_length=600)


class ClaimResponse(ResponseModel):
    text: str
    kind: Literal["fact", "inference"]
    evidence_ids: list[str]
    citations: list[CitationResponse]
    # Figures of the claim that its cited text does not give (#29), for the reader to check.
    unsupported_figures: list[str] = Field(default_factory=list, max_length=20)
    # Cited figures whose unit, period or scope does not match (#29 steps 3-5).
    figure_mismatches: list[FigureMismatch] = Field(default_factory=list, max_length=20)
    # Calculated figures of the claim (#86): the program's, from the cited evidence.
    calculations: list[CalculationNote] = Field(default_factory=list, max_length=8)


class SearchSource(ResponseModel):
    title: str = Field(max_length=1024)
    url: str = Field(max_length=4096)


class BlockedSearchSource(SearchSource):
    host: str = Field(max_length=253)


class NetworkSummary(ResponseModel):
    clue_id: str
    text: str = Field(max_length=2048)
    sources: list[SearchSource] = Field(max_length=10)
    reason: Literal["WEB_REVIEW_INCOMPLETE", "WEB_REVIEW_UNSUPPORTED"]


class NetworkQuery(ResponseModel):
    query_id: Literal["Q1", "Q2"]
    query: str = Field(min_length=1, max_length=256)


class AnswerResponse(ResponseModel):
    source_notes: list[SourceNote] = Field(default_factory=list)
    network_summary: list[NetworkSummary] = Field(default_factory=list, max_length=32)
    blocked_sources: list[BlockedSearchSource] = Field(default_factory=list, max_length=10)
    network_queries: list[NetworkQuery] = Field(default_factory=list, max_length=2)
    request_id: str
    snapshot_id: str
    status: Literal["supported", "insufficient"]
    claims: list[ClaimResponse]
    missing_info: list[str]
    reference_check: Literal["passed", "not_applicable"]
    semantic_review: Literal["pending"]
    # Lowest-ranked evidence items left out so the request fits the model context.
    omitted_evidence: int = Field(default=0, ge=0, le=5)
    # Conclusions the model wrote under status=insufficient, dropped by the protocol (#49).
    dropped_claims: int = Field(default=0, ge=0, le=6)
    # Supported, yet the answer lists what it could not find (#64): only part was answered.
    partial: bool = False
    # History only: unverified leads hidden because the process receipt is not intact.
    network_findings_hidden: bool = False


class ErrorResponse(ResponseModel):
    error_code: str
    request_id: str | None = None


class EvidencePreview(ResponseModel):
    """#96: one evidence item found for the answer being written; checked only later."""

    evidence_id: str = Field(max_length=16)
    source: str = Field(max_length=512)
    location: str = Field(max_length=512)
    page: int | None = None


class QuestionTaskResponse(ResponseModel):
    task_id: str
    request_id: str
    strategy: Literal["fixed", "agent"]
    state: Literal["queued", "running", "cancelling", "completed", "cancelled", "failed"]
    stage: str
    step: int
    tool: str | None
    elapsed_ms: int
    cancel_requested: bool
    error_code: str | None
    requires_restart: bool = False
    # #96: once retrieval has frozen its evidence, before the answer is generated and checked.
    evidence: list[EvidencePreview] = Field(default_factory=list, max_length=32)
    result: AnswerResponse | None = None


class TaskDiscoveryResponse(ResponseModel):
    task: QuestionTaskResponse | None = None


class TaskQuestionResponse(ResponseModel):
    task_id: str
    ready: bool
    question: str | None
    conversation_id: str | None
