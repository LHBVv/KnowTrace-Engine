import datetime

from google.protobuf import duration_pb2 as _duration_pb2
from google.protobuf import timestamp_pb2 as _timestamp_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Strategy(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    STRATEGY_UNSPECIFIED: _ClassVar[Strategy]
    STRATEGY_FAST: _ClassVar[Strategy]
    STRATEGY_AGENT: _ClassVar[Strategy]

class Role(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ROLE_UNSPECIFIED: _ClassVar[Role]
    ROLE_USER: _ClassVar[Role]
    ROLE_ASSISTANT: _ClassVar[Role]

class EvidenceScope(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EVIDENCE_SCOPE_UNSPECIFIED: _ClassVar[EvidenceScope]
    EVIDENCE_SCOPE_RECORD: _ClassVar[EvidenceScope]
    EVIDENCE_SCOPE_CHUNK: _ClassVar[EvidenceScope]
    EVIDENCE_SCOPE_WEB_SNAPSHOT: _ClassVar[EvidenceScope]

class FinishReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FINISH_REASON_UNSPECIFIED: _ClassVar[FinishReason]
    FINISH_REASON_STOP: _ClassVar[FinishReason]
    FINISH_REASON_LENGTH: _ClassVar[FinishReason]

class AnswerStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ANSWER_STATUS_UNSPECIFIED: _ClassVar[AnswerStatus]
    ANSWER_STATUS_SUPPORTED: _ClassVar[AnswerStatus]
    ANSWER_STATUS_INSUFFICIENT: _ClassVar[AnswerStatus]

class ClaimKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CLAIM_KIND_UNSPECIFIED: _ClassVar[ClaimKind]
    CLAIM_KIND_FACT: _ClassVar[ClaimKind]
    CLAIM_KIND_INFERENCE: _ClassVar[ClaimKind]

class SourceKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SOURCE_KIND_UNSPECIFIED: _ClassVar[SourceKind]
    SOURCE_KIND_TEXT: _ClassVar[SourceKind]
    SOURCE_KIND_PDF_PAGE: _ClassVar[SourceKind]
    SOURCE_KIND_PDF_TABLE_ROW: _ClassVar[SourceKind]
    SOURCE_KIND_PPT_SLIDE: _ClassVar[SourceKind]
    SOURCE_KIND_PPT_CHART: _ClassVar[SourceKind]
    SOURCE_KIND_PPT_SMARTART: _ClassVar[SourceKind]
    SOURCE_KIND_PPT_NOTES: _ClassVar[SourceKind]
    SOURCE_KIND_EXCEL_RANGE: _ClassVar[SourceKind]
    SOURCE_KIND_WEB: _ClassVar[SourceKind]
    SOURCE_KIND_DOCX_PARAGRAPH: _ClassVar[SourceKind]
    SOURCE_KIND_DOCX_TABLE: _ClassVar[SourceKind]

class UsageSource(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    USAGE_SOURCE_UNSPECIFIED: _ClassVar[UsageSource]
    USAGE_SOURCE_PROVIDER_REPORTED: _ClassVar[UsageSource]
    USAGE_SOURCE_SYNTHETIC: _ClassVar[UsageSource]

class DocumentVersionState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DOCUMENT_VERSION_STATE_UNSPECIFIED: _ClassVar[DocumentVersionState]
    DOCUMENT_VERSION_STATE_ABSENT: _ClassVar[DocumentVersionState]

class ImportState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    IMPORT_STATE_UNSPECIFIED: _ClassVar[ImportState]
    IMPORT_STATE_QUEUED: _ClassVar[ImportState]
    IMPORT_STATE_RUNNING: _ClassVar[ImportState]
    IMPORT_STATE_INDEXING: _ClassVar[ImportState]
    IMPORT_STATE_SUCCEEDED: _ClassVar[ImportState]
    IMPORT_STATE_COMPLETED_WITH_ERRORS: _ClassVar[ImportState]
    IMPORT_STATE_RETRYABLE_FAILED: _ClassVar[ImportState]

class ImportFileState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    IMPORT_FILE_STATE_UNSPECIFIED: _ClassVar[ImportFileState]
    IMPORT_FILE_STATE_PENDING: _ClassVar[ImportFileState]
    IMPORT_FILE_STATE_RUNNING: _ClassVar[ImportFileState]
    IMPORT_FILE_STATE_SUCCEEDED: _ClassVar[ImportFileState]
    IMPORT_FILE_STATE_SKIPPED: _ClassVar[ImportFileState]
    IMPORT_FILE_STATE_RETRYABLE_FAILED: _ClassVar[ImportFileState]
    IMPORT_FILE_STATE_PERMANENT_FAILED: _ClassVar[ImportFileState]

class RunState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RUN_STATE_UNSPECIFIED: _ClassVar[RunState]
    RUN_STATE_RUNNING: _ClassVar[RunState]
    RUN_STATE_SUCCEEDED: _ClassVar[RunState]
    RUN_STATE_FAILED: _ClassVar[RunState]
    RUN_STATE_CANCELED: _ClassVar[RunState]
    RUN_STATE_TIMED_OUT: _ClassVar[RunState]
STRATEGY_UNSPECIFIED: Strategy
STRATEGY_FAST: Strategy
STRATEGY_AGENT: Strategy
ROLE_UNSPECIFIED: Role
ROLE_USER: Role
ROLE_ASSISTANT: Role
EVIDENCE_SCOPE_UNSPECIFIED: EvidenceScope
EVIDENCE_SCOPE_RECORD: EvidenceScope
EVIDENCE_SCOPE_CHUNK: EvidenceScope
EVIDENCE_SCOPE_WEB_SNAPSHOT: EvidenceScope
FINISH_REASON_UNSPECIFIED: FinishReason
FINISH_REASON_STOP: FinishReason
FINISH_REASON_LENGTH: FinishReason
ANSWER_STATUS_UNSPECIFIED: AnswerStatus
ANSWER_STATUS_SUPPORTED: AnswerStatus
ANSWER_STATUS_INSUFFICIENT: AnswerStatus
CLAIM_KIND_UNSPECIFIED: ClaimKind
CLAIM_KIND_FACT: ClaimKind
CLAIM_KIND_INFERENCE: ClaimKind
SOURCE_KIND_UNSPECIFIED: SourceKind
SOURCE_KIND_TEXT: SourceKind
SOURCE_KIND_PDF_PAGE: SourceKind
SOURCE_KIND_PDF_TABLE_ROW: SourceKind
SOURCE_KIND_PPT_SLIDE: SourceKind
SOURCE_KIND_PPT_CHART: SourceKind
SOURCE_KIND_PPT_SMARTART: SourceKind
SOURCE_KIND_PPT_NOTES: SourceKind
SOURCE_KIND_EXCEL_RANGE: SourceKind
SOURCE_KIND_WEB: SourceKind
SOURCE_KIND_DOCX_PARAGRAPH: SourceKind
SOURCE_KIND_DOCX_TABLE: SourceKind
USAGE_SOURCE_UNSPECIFIED: UsageSource
USAGE_SOURCE_PROVIDER_REPORTED: UsageSource
USAGE_SOURCE_SYNTHETIC: UsageSource
DOCUMENT_VERSION_STATE_UNSPECIFIED: DocumentVersionState
DOCUMENT_VERSION_STATE_ABSENT: DocumentVersionState
IMPORT_STATE_UNSPECIFIED: ImportState
IMPORT_STATE_QUEUED: ImportState
IMPORT_STATE_RUNNING: ImportState
IMPORT_STATE_INDEXING: ImportState
IMPORT_STATE_SUCCEEDED: ImportState
IMPORT_STATE_COMPLETED_WITH_ERRORS: ImportState
IMPORT_STATE_RETRYABLE_FAILED: ImportState
IMPORT_FILE_STATE_UNSPECIFIED: ImportFileState
IMPORT_FILE_STATE_PENDING: ImportFileState
IMPORT_FILE_STATE_RUNNING: ImportFileState
IMPORT_FILE_STATE_SUCCEEDED: ImportFileState
IMPORT_FILE_STATE_SKIPPED: ImportFileState
IMPORT_FILE_STATE_RETRYABLE_FAILED: ImportFileState
IMPORT_FILE_STATE_PERMANENT_FAILED: ImportFileState
RUN_STATE_UNSPECIFIED: RunState
RUN_STATE_RUNNING: RunState
RUN_STATE_SUCCEEDED: RunState
RUN_STATE_FAILED: RunState
RUN_STATE_CANCELED: RunState
RUN_STATE_TIMED_OUT: RunState

class AnswerRequest(_message.Message):
    __slots__ = ("request_id", "workspace_id", "knowledge_base_ids", "question", "history", "strategy", "support_check", "agent_limits")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    KNOWLEDGE_BASE_IDS_FIELD_NUMBER: _ClassVar[int]
    QUESTION_FIELD_NUMBER: _ClassVar[int]
    HISTORY_FIELD_NUMBER: _ClassVar[int]
    STRATEGY_FIELD_NUMBER: _ClassVar[int]
    SUPPORT_CHECK_FIELD_NUMBER: _ClassVar[int]
    AGENT_LIMITS_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    knowledge_base_ids: _containers.RepeatedScalarFieldContainer[str]
    question: str
    history: _containers.RepeatedCompositeFieldContainer[Turn]
    strategy: Strategy
    support_check: bool
    agent_limits: AgentLimits
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., knowledge_base_ids: _Optional[_Iterable[str]] = ..., question: _Optional[str] = ..., history: _Optional[_Iterable[_Union[Turn, _Mapping]]] = ..., strategy: _Optional[_Union[Strategy, str]] = ..., support_check: _Optional[bool] = ..., agent_limits: _Optional[_Union[AgentLimits, _Mapping]] = ...) -> None: ...

class Turn(_message.Message):
    __slots__ = ("role", "content", "request_id")
    ROLE_FIELD_NUMBER: _ClassVar[int]
    CONTENT_FIELD_NUMBER: _ClassVar[int]
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    role: Role
    content: str
    request_id: str
    def __init__(self, role: _Optional[_Union[Role, str]] = ..., content: _Optional[str] = ..., request_id: _Optional[str] = ...) -> None: ...

class AnswerResponse(_message.Message):
    __slots__ = ("stage", "delta", "citation", "done", "evidence_found", "claim_checked")
    STAGE_FIELD_NUMBER: _ClassVar[int]
    DELTA_FIELD_NUMBER: _ClassVar[int]
    CITATION_FIELD_NUMBER: _ClassVar[int]
    DONE_FIELD_NUMBER: _ClassVar[int]
    EVIDENCE_FOUND_FIELD_NUMBER: _ClassVar[int]
    CLAIM_CHECKED_FIELD_NUMBER: _ClassVar[int]
    stage: Stage
    delta: Delta
    citation: Citation
    done: Done
    evidence_found: EvidenceFound
    claim_checked: ClaimChecked
    def __init__(self, stage: _Optional[_Union[Stage, _Mapping]] = ..., delta: _Optional[_Union[Delta, _Mapping]] = ..., citation: _Optional[_Union[Citation, _Mapping]] = ..., done: _Optional[_Union[Done, _Mapping]] = ..., evidence_found: _Optional[_Union[EvidenceFound, _Mapping]] = ..., claim_checked: _Optional[_Union[ClaimChecked, _Mapping]] = ...) -> None: ...

class EvidenceFound(_message.Message):
    __slots__ = ("items",)
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[EvidencePlace]
    def __init__(self, items: _Optional[_Iterable[_Union[EvidencePlace, _Mapping]]] = ...) -> None: ...

class EvidencePlace(_message.Message):
    __slots__ = ("evidence_id", "source", "location", "page")
    EVIDENCE_ID_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    LOCATION_FIELD_NUMBER: _ClassVar[int]
    PAGE_FIELD_NUMBER: _ClassVar[int]
    evidence_id: str
    source: str
    location: str
    page: int
    def __init__(self, evidence_id: _Optional[str] = ..., source: _Optional[str] = ..., location: _Optional[str] = ..., page: _Optional[int] = ...) -> None: ...

class ClaimChecked(_message.Message):
    __slots__ = ("index", "text", "evidence_ids")
    INDEX_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    EVIDENCE_IDS_FIELD_NUMBER: _ClassVar[int]
    index: int
    text: str
    evidence_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, index: _Optional[int] = ..., text: _Optional[str] = ..., evidence_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class Stage(_message.Message):
    __slots__ = ("name", "step", "reason_code")
    NAME_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    REASON_CODE_FIELD_NUMBER: _ClassVar[int]
    name: str
    step: int
    reason_code: str
    def __init__(self, name: _Optional[str] = ..., step: _Optional[int] = ..., reason_code: _Optional[str] = ...) -> None: ...

class Delta(_message.Message):
    __slots__ = ("text",)
    TEXT_FIELD_NUMBER: _ClassVar[int]
    text: str
    def __init__(self, text: _Optional[str] = ...) -> None: ...

class Citation(_message.Message):
    __slots__ = ("document_id", "chunk_id", "title", "snippet", "evidence_id", "quote", "source", "model_call_id", "sent_evidence_id", "anchor", "review_required")
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    TITLE_FIELD_NUMBER: _ClassVar[int]
    SNIPPET_FIELD_NUMBER: _ClassVar[int]
    EVIDENCE_ID_FIELD_NUMBER: _ClassVar[int]
    QUOTE_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    MODEL_CALL_ID_FIELD_NUMBER: _ClassVar[int]
    SENT_EVIDENCE_ID_FIELD_NUMBER: _ClassVar[int]
    ANCHOR_FIELD_NUMBER: _ClassVar[int]
    REVIEW_REQUIRED_FIELD_NUMBER: _ClassVar[int]
    document_id: str
    chunk_id: str
    title: str
    snippet: str
    evidence_id: str
    quote: str
    source: Source
    model_call_id: str
    sent_evidence_id: str
    anchor: EvidenceAnchor
    review_required: bool
    def __init__(self, document_id: _Optional[str] = ..., chunk_id: _Optional[str] = ..., title: _Optional[str] = ..., snippet: _Optional[str] = ..., evidence_id: _Optional[str] = ..., quote: _Optional[str] = ..., source: _Optional[_Union[Source, _Mapping]] = ..., model_call_id: _Optional[str] = ..., sent_evidence_id: _Optional[str] = ..., anchor: _Optional[_Union[EvidenceAnchor, _Mapping]] = ..., review_required: _Optional[bool] = ...) -> None: ...

class EvidenceAnchor(_message.Message):
    __slots__ = ("scope", "parent_text_sha256", "start", "end", "parent_evidence_id")
    SCOPE_FIELD_NUMBER: _ClassVar[int]
    PARENT_TEXT_SHA256_FIELD_NUMBER: _ClassVar[int]
    START_FIELD_NUMBER: _ClassVar[int]
    END_FIELD_NUMBER: _ClassVar[int]
    PARENT_EVIDENCE_ID_FIELD_NUMBER: _ClassVar[int]
    scope: EvidenceScope
    parent_text_sha256: str
    start: int
    end: int
    parent_evidence_id: str
    def __init__(self, scope: _Optional[_Union[EvidenceScope, str]] = ..., parent_text_sha256: _Optional[str] = ..., start: _Optional[int] = ..., end: _Optional[int] = ..., parent_evidence_id: _Optional[str] = ...) -> None: ...

class Done(_message.Message):
    __slots__ = ("finish_reason", "usage", "result", "request_id", "model_usage")
    FINISH_REASON_FIELD_NUMBER: _ClassVar[int]
    USAGE_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_USAGE_FIELD_NUMBER: _ClassVar[int]
    finish_reason: FinishReason
    usage: Usage
    result: AnswerResult
    request_id: str
    model_usage: _containers.RepeatedCompositeFieldContainer[ModelUsage]
    def __init__(self, finish_reason: _Optional[_Union[FinishReason, str]] = ..., usage: _Optional[_Union[Usage, _Mapping]] = ..., result: _Optional[_Union[AnswerResult, _Mapping]] = ..., request_id: _Optional[str] = ..., model_usage: _Optional[_Iterable[_Union[ModelUsage, _Mapping]]] = ...) -> None: ...

class Usage(_message.Message):
    __slots__ = ("input_tokens", "output_tokens")
    INPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    input_tokens: int
    output_tokens: int
    def __init__(self, input_tokens: _Optional[int] = ..., output_tokens: _Optional[int] = ...) -> None: ...

class AgentLimits(_message.Message):
    __slots__ = ("max_steps", "max_tokens", "max_duration")
    MAX_STEPS_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MAX_DURATION_FIELD_NUMBER: _ClassVar[int]
    max_steps: int
    max_tokens: int
    max_duration: _duration_pb2.Duration
    def __init__(self, max_steps: _Optional[int] = ..., max_tokens: _Optional[int] = ..., max_duration: _Optional[_Union[datetime.timedelta, _duration_pb2.Duration, _Mapping]] = ...) -> None: ...

class AnswerResult(_message.Message):
    __slots__ = ("status", "claims", "missing_info", "citations", "actual_strategy", "fallback_reason_code")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    CLAIMS_FIELD_NUMBER: _ClassVar[int]
    MISSING_INFO_FIELD_NUMBER: _ClassVar[int]
    CITATIONS_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_STRATEGY_FIELD_NUMBER: _ClassVar[int]
    FALLBACK_REASON_CODE_FIELD_NUMBER: _ClassVar[int]
    status: AnswerStatus
    claims: _containers.RepeatedCompositeFieldContainer[Claim]
    missing_info: _containers.RepeatedScalarFieldContainer[str]
    citations: _containers.RepeatedCompositeFieldContainer[Citation]
    actual_strategy: Strategy
    fallback_reason_code: str
    def __init__(self, status: _Optional[_Union[AnswerStatus, str]] = ..., claims: _Optional[_Iterable[_Union[Claim, _Mapping]]] = ..., missing_info: _Optional[_Iterable[str]] = ..., citations: _Optional[_Iterable[_Union[Citation, _Mapping]]] = ..., actual_strategy: _Optional[_Union[Strategy, str]] = ..., fallback_reason_code: _Optional[str] = ...) -> None: ...

class Claim(_message.Message):
    __slots__ = ("text", "kind", "evidence_ids")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    EVIDENCE_IDS_FIELD_NUMBER: _ClassVar[int]
    text: str
    kind: ClaimKind
    evidence_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, text: _Optional[str] = ..., kind: _Optional[_Union[ClaimKind, str]] = ..., evidence_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class Source(_message.Message):
    __slots__ = ("document_id", "text_sha256", "location_text", "kind", "page", "table", "worksheet", "cell_range", "object_index", "url", "fetched_at", "page_width_points", "page_height_points")
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_SHA256_FIELD_NUMBER: _ClassVar[int]
    LOCATION_TEXT_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    PAGE_FIELD_NUMBER: _ClassVar[int]
    TABLE_FIELD_NUMBER: _ClassVar[int]
    WORKSHEET_FIELD_NUMBER: _ClassVar[int]
    CELL_RANGE_FIELD_NUMBER: _ClassVar[int]
    OBJECT_INDEX_FIELD_NUMBER: _ClassVar[int]
    URL_FIELD_NUMBER: _ClassVar[int]
    FETCHED_AT_FIELD_NUMBER: _ClassVar[int]
    PAGE_WIDTH_POINTS_FIELD_NUMBER: _ClassVar[int]
    PAGE_HEIGHT_POINTS_FIELD_NUMBER: _ClassVar[int]
    document_id: str
    text_sha256: str
    location_text: str
    kind: SourceKind
    page: int
    table: TableLocation
    worksheet: str
    cell_range: CellRange
    object_index: int
    url: str
    fetched_at: _timestamp_pb2.Timestamp
    page_width_points: float
    page_height_points: float
    def __init__(self, document_id: _Optional[str] = ..., text_sha256: _Optional[str] = ..., location_text: _Optional[str] = ..., kind: _Optional[_Union[SourceKind, str]] = ..., page: _Optional[int] = ..., table: _Optional[_Union[TableLocation, _Mapping]] = ..., worksheet: _Optional[str] = ..., cell_range: _Optional[_Union[CellRange, _Mapping]] = ..., object_index: _Optional[int] = ..., url: _Optional[str] = ..., fetched_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., page_width_points: _Optional[float] = ..., page_height_points: _Optional[float] = ...) -> None: ...

class CellRange(_message.Message):
    __slots__ = ("first_row", "first_column", "last_row", "last_column")
    FIRST_ROW_FIELD_NUMBER: _ClassVar[int]
    FIRST_COLUMN_FIELD_NUMBER: _ClassVar[int]
    LAST_ROW_FIELD_NUMBER: _ClassVar[int]
    LAST_COLUMN_FIELD_NUMBER: _ClassVar[int]
    first_row: int
    first_column: int
    last_row: int
    last_column: int
    def __init__(self, first_row: _Optional[int] = ..., first_column: _Optional[int] = ..., last_row: _Optional[int] = ..., last_column: _Optional[int] = ...) -> None: ...

class TableLocation(_message.Message):
    __slots__ = ("table_index", "row_range", "original_cells", "candidate_headers", "unit", "period", "basis", "title")
    TABLE_INDEX_FIELD_NUMBER: _ClassVar[int]
    ROW_RANGE_FIELD_NUMBER: _ClassVar[int]
    ORIGINAL_CELLS_FIELD_NUMBER: _ClassVar[int]
    CANDIDATE_HEADERS_FIELD_NUMBER: _ClassVar[int]
    UNIT_FIELD_NUMBER: _ClassVar[int]
    PERIOD_FIELD_NUMBER: _ClassVar[int]
    BASIS_FIELD_NUMBER: _ClassVar[int]
    TITLE_FIELD_NUMBER: _ClassVar[int]
    table_index: int
    row_range: CellRange
    original_cells: _containers.RepeatedCompositeFieldContainer[TableCell]
    candidate_headers: _containers.RepeatedCompositeFieldContainer[ColumnHeader]
    unit: str
    period: str
    basis: str
    title: str
    def __init__(self, table_index: _Optional[int] = ..., row_range: _Optional[_Union[CellRange, _Mapping]] = ..., original_cells: _Optional[_Iterable[_Union[TableCell, _Mapping]]] = ..., candidate_headers: _Optional[_Iterable[_Union[ColumnHeader, _Mapping]]] = ..., unit: _Optional[str] = ..., period: _Optional[str] = ..., basis: _Optional[str] = ..., title: _Optional[str] = ...) -> None: ...

class ColumnHeader(_message.Message):
    __slots__ = ("columns", "text")
    COLUMNS_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    columns: CellRange
    text: str
    def __init__(self, columns: _Optional[_Union[CellRange, _Mapping]] = ..., text: _Optional[str] = ...) -> None: ...

class TableCell(_message.Message):
    __slots__ = ("range", "text", "merged_from", "bounds")
    RANGE_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    MERGED_FROM_FIELD_NUMBER: _ClassVar[int]
    BOUNDS_FIELD_NUMBER: _ClassVar[int]
    range: CellRange
    text: str
    merged_from: CellRange
    bounds: BoundingBox
    def __init__(self, range: _Optional[_Union[CellRange, _Mapping]] = ..., text: _Optional[str] = ..., merged_from: _Optional[_Union[CellRange, _Mapping]] = ..., bounds: _Optional[_Union[BoundingBox, _Mapping]] = ...) -> None: ...

class BoundingBox(_message.Message):
    __slots__ = ("left", "top", "right", "bottom")
    LEFT_FIELD_NUMBER: _ClassVar[int]
    TOP_FIELD_NUMBER: _ClassVar[int]
    RIGHT_FIELD_NUMBER: _ClassVar[int]
    BOTTOM_FIELD_NUMBER: _ClassVar[int]
    left: float
    top: float
    right: float
    bottom: float
    def __init__(self, left: _Optional[float] = ..., top: _Optional[float] = ..., right: _Optional[float] = ..., bottom: _Optional[float] = ...) -> None: ...

class ModelUsage(_message.Message):
    __slots__ = ("call_id", "provider", "model", "stage", "input_tokens", "output_tokens", "source")
    CALL_ID_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    INPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    call_id: str
    provider: str
    model: str
    stage: str
    input_tokens: int
    output_tokens: int
    source: UsageSource
    def __init__(self, call_id: _Optional[str] = ..., provider: _Optional[str] = ..., model: _Optional[str] = ..., stage: _Optional[str] = ..., input_tokens: _Optional[int] = ..., output_tokens: _Optional[int] = ..., source: _Optional[_Union[UsageSource, str]] = ...) -> None: ...

class EngineError(_message.Message):
    __slots__ = ("code", "request_id")
    CODE_FIELD_NUMBER: _ClassVar[int]
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    code: str
    request_id: str
    def __init__(self, code: _Optional[str] = ..., request_id: _Optional[str] = ...) -> None: ...

class RetrieveRequest(_message.Message):
    __slots__ = ("request_id", "workspace_id", "knowledge_base_ids", "query", "top_k")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    KNOWLEDGE_BASE_IDS_FIELD_NUMBER: _ClassVar[int]
    QUERY_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    knowledge_base_ids: _containers.RepeatedScalarFieldContainer[str]
    query: str
    top_k: int
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., knowledge_base_ids: _Optional[_Iterable[str]] = ..., query: _Optional[str] = ..., top_k: _Optional[int] = ...) -> None: ...

class RetrieveResponse(_message.Message):
    __slots__ = ("request_id", "chunks")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    CHUNKS_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    chunks: _containers.RepeatedCompositeFieldContainer[RetrievedChunk]
    def __init__(self, request_id: _Optional[str] = ..., chunks: _Optional[_Iterable[_Union[RetrievedChunk, _Mapping]]] = ...) -> None: ...

class RetrievedChunk(_message.Message):
    __slots__ = ("chunk_id", "text", "source", "score")
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    chunk_id: str
    text: str
    source: Source
    score: float
    def __init__(self, chunk_id: _Optional[str] = ..., text: _Optional[str] = ..., source: _Optional[_Union[Source, _Mapping]] = ..., score: _Optional[float] = ...) -> None: ...

class SubmitImportStreamRequest(_message.Message):
    __slots__ = ("header", "chunk")
    HEADER_FIELD_NUMBER: _ClassVar[int]
    CHUNK_FIELD_NUMBER: _ClassVar[int]
    header: ImportStreamHeader
    chunk: ImportStreamChunk
    def __init__(self, header: _Optional[_Union[ImportStreamHeader, _Mapping]] = ..., chunk: _Optional[_Union[ImportStreamChunk, _Mapping]] = ...) -> None: ...

class SubmitImportStreamResponse(_message.Message):
    __slots__ = ("job",)
    JOB_FIELD_NUMBER: _ClassVar[int]
    job: ImportJob
    def __init__(self, job: _Optional[_Union[ImportJob, _Mapping]] = ...) -> None: ...

class ImportStreamHeader(_message.Message):
    __slots__ = ("request_id", "workspace_id", "knowledge_base_id", "document_id", "version", "filename", "media_type", "size_bytes", "content_sha256")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    KNOWLEDGE_BASE_ID_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    MEDIA_TYPE_FIELD_NUMBER: _ClassVar[int]
    SIZE_BYTES_FIELD_NUMBER: _ClassVar[int]
    CONTENT_SHA256_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    knowledge_base_id: str
    document_id: str
    version: str
    filename: str
    media_type: str
    size_bytes: int
    content_sha256: str
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., knowledge_base_id: _Optional[str] = ..., document_id: _Optional[str] = ..., version: _Optional[str] = ..., filename: _Optional[str] = ..., media_type: _Optional[str] = ..., size_bytes: _Optional[int] = ..., content_sha256: _Optional[str] = ...) -> None: ...

class ImportStreamChunk(_message.Message):
    __slots__ = ("offset", "data")
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    offset: int
    data: bytes
    def __init__(self, offset: _Optional[int] = ..., data: _Optional[bytes] = ...) -> None: ...

class DeleteDocumentVersionRequest(_message.Message):
    __slots__ = ("request_id", "workspace_id", "knowledge_base_id", "document_id", "version", "content_sha256")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    KNOWLEDGE_BASE_ID_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    CONTENT_SHA256_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    knowledge_base_id: str
    document_id: str
    version: str
    content_sha256: str
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., knowledge_base_id: _Optional[str] = ..., document_id: _Optional[str] = ..., version: _Optional[str] = ..., content_sha256: _Optional[str] = ...) -> None: ...

class DeleteDocumentVersionResponse(_message.Message):
    __slots__ = ("request_id", "workspace_id", "knowledge_base_id", "document_id", "version", "content_sha256", "state")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    KNOWLEDGE_BASE_ID_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    CONTENT_SHA256_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    knowledge_base_id: str
    document_id: str
    version: str
    content_sha256: str
    state: DocumentVersionState
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., knowledge_base_id: _Optional[str] = ..., document_id: _Optional[str] = ..., version: _Optional[str] = ..., content_sha256: _Optional[str] = ..., state: _Optional[_Union[DocumentVersionState, str]] = ...) -> None: ...

class SubmitImportRequest(_message.Message):
    __slots__ = ("request_id", "workspace_id", "knowledge_base_id", "documents")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    KNOWLEDGE_BASE_ID_FIELD_NUMBER: _ClassVar[int]
    DOCUMENTS_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    knowledge_base_id: str
    documents: _containers.RepeatedCompositeFieldContainer[ImportDocument]
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., knowledge_base_id: _Optional[str] = ..., documents: _Optional[_Iterable[_Union[ImportDocument, _Mapping]]] = ...) -> None: ...

class ImportDocument(_message.Message):
    __slots__ = ("document_id", "version", "filename", "media_type", "content_sha256", "content", "source_ref")
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    MEDIA_TYPE_FIELD_NUMBER: _ClassVar[int]
    CONTENT_SHA256_FIELD_NUMBER: _ClassVar[int]
    CONTENT_FIELD_NUMBER: _ClassVar[int]
    SOURCE_REF_FIELD_NUMBER: _ClassVar[int]
    document_id: str
    version: str
    filename: str
    media_type: str
    content_sha256: str
    content: bytes
    source_ref: str
    def __init__(self, document_id: _Optional[str] = ..., version: _Optional[str] = ..., filename: _Optional[str] = ..., media_type: _Optional[str] = ..., content_sha256: _Optional[str] = ..., content: _Optional[bytes] = ..., source_ref: _Optional[str] = ...) -> None: ...

class SubmitImportResponse(_message.Message):
    __slots__ = ("job",)
    JOB_FIELD_NUMBER: _ClassVar[int]
    job: ImportJob
    def __init__(self, job: _Optional[_Union[ImportJob, _Mapping]] = ...) -> None: ...

class GetImportRequest(_message.Message):
    __slots__ = ("request_id", "workspace_id", "job_id")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    job_id: str
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., job_id: _Optional[str] = ...) -> None: ...

class GetImportResponse(_message.Message):
    __slots__ = ("job",)
    JOB_FIELD_NUMBER: _ClassVar[int]
    job: ImportJob
    def __init__(self, job: _Optional[_Union[ImportJob, _Mapping]] = ...) -> None: ...

class StopImportRequest(_message.Message):
    __slots__ = ("request_id", "workspace_id", "job_id")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    job_id: str
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., job_id: _Optional[str] = ...) -> None: ...

class StopImportResponse(_message.Message):
    __slots__ = ("job",)
    JOB_FIELD_NUMBER: _ClassVar[int]
    job: ImportJob
    def __init__(self, job: _Optional[_Union[ImportJob, _Mapping]] = ...) -> None: ...

class ResumeImportRequest(_message.Message):
    __slots__ = ("request_id", "workspace_id", "job_id")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    job_id: str
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., job_id: _Optional[str] = ...) -> None: ...

class ResumeImportResponse(_message.Message):
    __slots__ = ("job",)
    JOB_FIELD_NUMBER: _ClassVar[int]
    job: ImportJob
    def __init__(self, job: _Optional[_Union[ImportJob, _Mapping]] = ...) -> None: ...

class ImportJob(_message.Message):
    __slots__ = ("job_id", "submit_request_id", "workspace_id", "knowledge_base_id", "state", "attempt", "stop_requested", "can_resume", "files", "diagnostics", "error", "created_at", "updated_at", "progress")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    SUBMIT_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    KNOWLEDGE_BASE_ID_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    ATTEMPT_FIELD_NUMBER: _ClassVar[int]
    STOP_REQUESTED_FIELD_NUMBER: _ClassVar[int]
    CAN_RESUME_FIELD_NUMBER: _ClassVar[int]
    FILES_FIELD_NUMBER: _ClassVar[int]
    DIAGNOSTICS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    submit_request_id: str
    workspace_id: str
    knowledge_base_id: str
    state: ImportState
    attempt: int
    stop_requested: bool
    can_resume: bool
    files: _containers.RepeatedCompositeFieldContainer[ImportFile]
    diagnostics: Diagnostics
    error: EngineError
    created_at: _timestamp_pb2.Timestamp
    updated_at: _timestamp_pb2.Timestamp
    progress: ImportProgress
    def __init__(self, job_id: _Optional[str] = ..., submit_request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., knowledge_base_id: _Optional[str] = ..., state: _Optional[_Union[ImportState, str]] = ..., attempt: _Optional[int] = ..., stop_requested: _Optional[bool] = ..., can_resume: _Optional[bool] = ..., files: _Optional[_Iterable[_Union[ImportFile, _Mapping]]] = ..., diagnostics: _Optional[_Union[Diagnostics, _Mapping]] = ..., error: _Optional[_Union[EngineError, _Mapping]] = ..., created_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., updated_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., progress: _Optional[_Union[ImportProgress, _Mapping]] = ...) -> None: ...

class ImportProgress(_message.Message):
    __slots__ = ("phase", "completed", "total", "reused")
    PHASE_FIELD_NUMBER: _ClassVar[int]
    COMPLETED_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    REUSED_FIELD_NUMBER: _ClassVar[int]
    phase: str
    completed: int
    total: int
    reused: int
    def __init__(self, phase: _Optional[str] = ..., completed: _Optional[int] = ..., total: _Optional[int] = ..., reused: _Optional[int] = ...) -> None: ...

class ImportFile(_message.Message):
    __slots__ = ("document_id", "version", "stage", "completed", "error", "retryable", "indexed_chunks", "diagnostics", "state")
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    COMPLETED_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    RETRYABLE_FIELD_NUMBER: _ClassVar[int]
    INDEXED_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    DIAGNOSTICS_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    document_id: str
    version: str
    stage: str
    completed: bool
    error: EngineError
    retryable: bool
    indexed_chunks: int
    diagnostics: Diagnostics
    state: ImportFileState
    def __init__(self, document_id: _Optional[str] = ..., version: _Optional[str] = ..., stage: _Optional[str] = ..., completed: _Optional[bool] = ..., error: _Optional[_Union[EngineError, _Mapping]] = ..., retryable: _Optional[bool] = ..., indexed_chunks: _Optional[int] = ..., diagnostics: _Optional[_Union[Diagnostics, _Mapping]] = ..., state: _Optional[_Union[ImportFileState, str]] = ...) -> None: ...

class Diagnostics(_message.Message):
    __slots__ = ("counters",)
    class CountersEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: int
        def __init__(self, key: _Optional[str] = ..., value: _Optional[int] = ...) -> None: ...
    COUNTERS_FIELD_NUMBER: _ClassVar[int]
    counters: _containers.ScalarMap[str, int]
    def __init__(self, counters: _Optional[_Mapping[str, int]] = ...) -> None: ...

class GetRunRequest(_message.Message):
    __slots__ = ("request_id", "workspace_id", "target_request_id")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    TARGET_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    target_request_id: str
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., target_request_id: _Optional[str] = ...) -> None: ...

class GetRunResponse(_message.Message):
    __slots__ = ("run",)
    RUN_FIELD_NUMBER: _ClassVar[int]
    run: RunRecord
    def __init__(self, run: _Optional[_Union[RunRecord, _Mapping]] = ...) -> None: ...

class RunRecord(_message.Message):
    __slots__ = ("request_id", "workspace_id", "state", "request", "result", "model_calls", "trace", "error", "started_at", "finished_at")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    REQUEST_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    MODEL_CALLS_FIELD_NUMBER: _ClassVar[int]
    TRACE_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    STARTED_AT_FIELD_NUMBER: _ClassVar[int]
    FINISHED_AT_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    workspace_id: str
    state: RunState
    request: AnswerRequest
    result: AnswerResult
    model_calls: _containers.RepeatedCompositeFieldContainer[ModelCall]
    trace: _containers.RepeatedCompositeFieldContainer[TraceStage]
    error: EngineError
    started_at: _timestamp_pb2.Timestamp
    finished_at: _timestamp_pb2.Timestamp
    def __init__(self, request_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., state: _Optional[_Union[RunState, str]] = ..., request: _Optional[_Union[AnswerRequest, _Mapping]] = ..., result: _Optional[_Union[AnswerResult, _Mapping]] = ..., model_calls: _Optional[_Iterable[_Union[ModelCall, _Mapping]]] = ..., trace: _Optional[_Iterable[_Union[TraceStage, _Mapping]]] = ..., error: _Optional[_Union[EngineError, _Mapping]] = ..., started_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., finished_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...

class ModelCall(_message.Message):
    __slots__ = ("call_id", "stage", "evidence_captured", "sent_evidence", "raw_response", "usage")
    CALL_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    EVIDENCE_CAPTURED_FIELD_NUMBER: _ClassVar[int]
    SENT_EVIDENCE_FIELD_NUMBER: _ClassVar[int]
    RAW_RESPONSE_FIELD_NUMBER: _ClassVar[int]
    USAGE_FIELD_NUMBER: _ClassVar[int]
    call_id: str
    stage: str
    evidence_captured: bool
    sent_evidence: _containers.RepeatedCompositeFieldContainer[Evidence]
    raw_response: str
    usage: ModelUsage
    def __init__(self, call_id: _Optional[str] = ..., stage: _Optional[str] = ..., evidence_captured: _Optional[bool] = ..., sent_evidence: _Optional[_Iterable[_Union[Evidence, _Mapping]]] = ..., raw_response: _Optional[str] = ..., usage: _Optional[_Union[ModelUsage, _Mapping]] = ...) -> None: ...

class Evidence(_message.Message):
    __slots__ = ("evidence_id", "text", "chunk_id", "source", "anchor")
    EVIDENCE_ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    ANCHOR_FIELD_NUMBER: _ClassVar[int]
    evidence_id: str
    text: str
    chunk_id: str
    source: Source
    anchor: EvidenceAnchor
    def __init__(self, evidence_id: _Optional[str] = ..., text: _Optional[str] = ..., chunk_id: _Optional[str] = ..., source: _Optional[_Union[Source, _Mapping]] = ..., anchor: _Optional[_Union[EvidenceAnchor, _Mapping]] = ...) -> None: ...

class TraceStage(_message.Message):
    __slots__ = ("name", "elapsed", "step", "call_id", "error")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    CALL_ID_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    name: str
    elapsed: _duration_pb2.Duration
    step: int
    call_id: str
    error: EngineError
    def __init__(self, name: _Optional[str] = ..., elapsed: _Optional[_Union[datetime.timedelta, _duration_pb2.Duration, _Mapping]] = ..., step: _Optional[int] = ..., call_id: _Optional[str] = ..., error: _Optional[_Union[EngineError, _Mapping]] = ...) -> None: ...
