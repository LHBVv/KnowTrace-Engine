"""Fixed-code failures on the wire: one gRPC status per engine code, EngineError in details.

The status message repeats the code so a caller never has to parse text; ``request_id``
in the detail correlates the failed operation and stays empty when the submitted ID
itself was invalid, so untrusted input is never reflected. Inside, the engine keeps its
own detailed codes (logs, run files, HTTP); a caller sees them under the names Server
DESIGN 6.1 allows (#76), with the gRPC status class unchanged.
"""

import grpc
from google.protobuf import any_pb2
from google.rpc import status_pb2
from grpc_status import rpc_status

from knowtrace.engine.v1 import engine_pb2

CODES = {
    "AUTH_TOKEN_MISSING": grpc.StatusCode.UNAUTHENTICATED,
    "AUTH_TOKEN_INVALID": grpc.StatusCode.UNAUTHENTICATED,
    "WORKSPACE_NOT_FOUND": grpc.StatusCode.NOT_FOUND,
    "KNOWLEDGE_BASE_NOT_FOUND": grpc.StatusCode.NOT_FOUND,
    "REQUEST_ID_INVALID": grpc.StatusCode.INVALID_ARGUMENT,
    "QUERY_INVALID": grpc.StatusCode.INVALID_ARGUMENT,
    "TOP_K_INVALID": grpc.StatusCode.INVALID_ARGUMENT,
    "QUESTION_INVALID": grpc.StatusCode.INVALID_ARGUMENT,
    # A refusal the caller fixes by asking something else, not a broken service (#76).
    "QUESTION_OUT_OF_SCOPE": grpc.StatusCode.INVALID_ARGUMENT,
    "STRATEGY_INVALID": grpc.StatusCode.INVALID_ARGUMENT,
    "HISTORY_INVALID": grpc.StatusCode.INVALID_ARGUMENT,
    "AGENT_LIMITS_INVALID": grpc.StatusCode.INVALID_ARGUMENT,
    "REQUEST_ID_CONFLICT": grpc.StatusCode.ALREADY_EXISTS,
    "ENGINE_BUSY": grpc.StatusCode.RESOURCE_EXHAUSTED,
    "ENGINE_NOT_READY": grpc.StatusCode.UNAVAILABLE,
    "MODEL_UNAVAILABLE": grpc.StatusCode.UNAVAILABLE,
    "MODEL_RATE_LIMITED": grpc.StatusCode.RESOURCE_EXHAUSTED,
    "RETRIEVAL_TIMEOUT": grpc.StatusCode.DEADLINE_EXCEEDED,
    "RETRIEVAL_CANCELLED": grpc.StatusCode.CANCELLED,
    "RETRIEVAL_FAILED": grpc.StatusCode.INTERNAL,
    "ANSWER_TIMEOUT": grpc.StatusCode.DEADLINE_EXCEEDED,
    "ANSWER_CANCELLED": grpc.StatusCode.CANCELLED,
    "ANSWER_INVALID_RESULT": grpc.StatusCode.INTERNAL,
    "ANSWER_FAILED": grpc.StatusCode.INTERNAL,
    "RUN_NOT_FOUND": grpc.StatusCode.NOT_FOUND,
    "RUN_SOURCE_REMOVED": grpc.StatusCode.FAILED_PRECONDITION,
    "RUN_ACCESS_BLOCKED": grpc.StatusCode.FAILED_PRECONDITION,
    "STRATEGY_NOT_SUPPORTED": grpc.StatusCode.UNIMPLEMENTED,
    "NOT_IMPLEMENTED": grpc.StatusCode.UNIMPLEMENTED,
    "IMPORT_REQUEST_INVALID": grpc.StatusCode.INVALID_ARGUMENT,
    "IMPORT_CANCELLED": grpc.StatusCode.CANCELLED,
    "IMPORT_REQUEST_TOO_LARGE": grpc.StatusCode.RESOURCE_EXHAUSTED,
    "IMPORT_ROOT_NOT_CONFIGURED": grpc.StatusCode.FAILED_PRECONDITION,
    "IMPORT_VERSION_CONFLICT": grpc.StatusCode.ALREADY_EXISTS,
    "DOCUMENT_VERSION_DELETED": grpc.StatusCode.FAILED_PRECONDITION,
    "IMPORT_NOT_FOUND": grpc.StatusCode.NOT_FOUND,
    "IMPORT_NOT_RESUMABLE": grpc.StatusCode.FAILED_PRECONDITION,
}
# Server DESIGN 6.1 (#76, decided 11-08): the name a caller sees for each engine code that
# DESIGN does not list itself. Codes absent here go on the wire as they are.
WIRE = {
    **dict.fromkeys(("AUTH_TOKEN_MISSING", "AUTH_TOKEN_INVALID"), "AUTH_REQUIRED"),
    **dict.fromkeys(
        ("WORKSPACE_NOT_FOUND", "KNOWLEDGE_BASE_NOT_FOUND", "RUN_NOT_FOUND", "IMPORT_NOT_FOUND"),
        "NOT_FOUND",
    ),
    **dict.fromkeys(
        (
            "REQUEST_ID_INVALID",
            "QUERY_INVALID",
            "TOP_K_INVALID",
            "QUESTION_INVALID",
            "STRATEGY_INVALID",
            "HISTORY_INVALID",
            "AGENT_LIMITS_INVALID",
            "IMPORT_REQUEST_INVALID",
        ),
        "INVALID_ARGUMENT",
    ),
    **dict.fromkeys(("ENGINE_NOT_READY", "MODEL_UNAVAILABLE"), "ENGINE_UNAVAILABLE"),
    **dict.fromkeys(
        ("MODEL_RATE_LIMITED", "IMPORT_REQUEST_TOO_LARGE"), "ENGINE_RESOURCE_EXHAUSTED"
    ),
    **dict.fromkeys(("RETRIEVAL_TIMEOUT", "ANSWER_TIMEOUT"), "DEADLINE_EXCEEDED"),
    **dict.fromkeys(
        ("RETRIEVAL_CANCELLED", "ANSWER_CANCELLED", "IMPORT_CANCELLED"), "REQUEST_CANCELED"
    ),
    **dict.fromkeys(("RETRIEVAL_FAILED", "ANSWER_FAILED"), "INTERNAL_ERROR"),
    **dict.fromkeys(("IMPORT_VERSION_CONFLICT",), "DOCUMENT_VERSION_CONFLICT"),
    **dict.fromkeys(("STRATEGY_NOT_SUPPORTED",), "NOT_IMPLEMENTED"),
}
# Results of an import job or file (ImportJob.error, ImportFile.error), not RPC failures:
# a caller reads them in an OK snapshot. The library's finer codes reach the wire only as
# one of these (#76); a code nobody listed reads as IMPORT_FAILED, never passed through.
IMPORT_RESULTS = frozenset(
    {
        "IMPORT_CANCELLED",
        "IMPORT_CONFIG_MISMATCH",
        "IMPORT_CONTENT_MISMATCH",
        "IMPORT_FAILED",
        "IMPORT_FILE_TOO_LARGE",
        "IMPORT_FORMAT_UNSUPPORTED",
        "IMPORT_INTERRUPTED",
        "IMPORT_PARSE_FAILED",
        "IMPORT_PARSE_INVALID",
        "IMPORT_PARSER_UNAVAILABLE",
        "IMPORT_SOURCE_UNAVAILABLE",
    }
)
IMPORT_DETAILS = {
    "IMPORT_ENCRYPTED": "IMPORT_PARSE_INVALID",
    "IMPORT_PDF_INVALID": "IMPORT_PARSE_INVALID",
    "IMPORT_OFFICE_CONTAINER_INVALID": "IMPORT_PARSE_INVALID",
    "IMPORT_FILE_SIZE_LIMIT": "IMPORT_FILE_TOO_LARGE",
    "IMPORT_OFFICE_SIZE_LIMIT": "IMPORT_FILE_TOO_LARGE",
    "IMPORT_PDF_PREFLIGHT_LIMIT": "IMPORT_FILE_TOO_LARGE",
    "IMPORT_PARSER_FAILED": "IMPORT_PARSE_FAILED",
    "IMPORT_OCR_UNAVAILABLE": "IMPORT_PARSER_UNAVAILABLE",
    "IMPORT_SOURCE_PATH_INVALID": "IMPORT_SOURCE_UNAVAILABLE",
    "IMPORT_INPUT_CHANGED": "IMPORT_SOURCE_UNAVAILABLE",
    "IMPORT_ARCHIVE_CHANGED": "IMPORT_SOURCE_UNAVAILABLE",
}
# Pipeline and gateway codes reach the wire only through this coarse table, so a caller
# handles a small fixed set; anything unlisted is an engine-side ANSWER_FAILED.
ANSWER_CODES = {
    "QA_BUSY": "ENGINE_BUSY",
    "TOOL_SESSION_BUSY": "ENGINE_BUSY",
    "QA_NOT_READY": "ENGINE_NOT_READY",
    "RETRIEVAL_NOT_READY": "ENGINE_NOT_READY",
    "QA_TIMEOUT": "ANSWER_TIMEOUT",
    "RETRIEVAL_TIMEOUT": "ANSWER_TIMEOUT",
    "LLM_TIMEOUT": "ANSWER_TIMEOUT",
    "QA_CANCELLED": "ANSWER_CANCELLED",
    "RETRIEVAL_CANCELLED": "ANSWER_CANCELLED",
    "LLM_CANCELLED": "ANSWER_CANCELLED",
    "QUESTION_INVALID": "QUESTION_INVALID",
    "QUESTION_OUT_OF_SCOPE": "QUESTION_OUT_OF_SCOPE",
    "QUESTION_TOO_LONG": "QUESTION_INVALID",
    "ANSWER_INVALID": "ANSWER_INVALID_RESULT",
    "LLM_RESPONSE_INVALID": "ANSWER_INVALID_RESULT",
    "LLM_RESPONSE_TOO_LARGE": "ANSWER_INVALID_RESULT",
    "LLM_CONNECTION_FAILED": "MODEL_UNAVAILABLE",
    "LLM_NOT_READY": "MODEL_UNAVAILABLE",
    "LLM_HTTP_ERROR": "MODEL_UNAVAILABLE",
    "LLM_AUTH_FAILED": "MODEL_UNAVAILABLE",
    "LLM_CONFIGURATION_REQUIRED": "MODEL_UNAVAILABLE",
    "LLM_RATE_LIMITED": "MODEL_RATE_LIMITED",
}
# Agent fallback reasons on the wire (#22 step 3): AnswerResult.fallback_reason_code and the
# reason_code of the stop and fallback stages. They are the engine's own names for a planning
# stop that one fixed retrieval recovers from (kb_agent.agents.loop.RECOVERABLE), copied here
# so the codes a caller can see change only on purpose; a test keeps the two lists equal.
FALLBACK_REASONS = frozenset(
    {
        "AGENT_ACTION_INVALID",
        "AGENT_STEP_LIMIT",
        "AGENT_TOKEN_LIMIT",
        "AGENT_TIME_LIMIT",
        "AGENT_HISTORY_LIMIT",
        "AGENT_NO_PROGRESS",
        "AGENT_FINISH_INSUFFICIENT",
        "AGENT_LOOKUP_INCOMPLETE",
        "LLM_CONTEXT_EXCEEDED",
        "LLM_TOKEN_BUDGET_EXCEEDED",
        "LLM_REQUEST_TOO_LARGE",
        "TOOL_INVALID",
        "TOOL_TARGET_NOT_FOUND",
        "TOOL_SOURCE_LIMIT",
        "TOOL_RESULT_TOO_LARGE",
        "TOOL_BUDGET_EXCEEDED",
    }
)


def answer_code(code):
    """Engine code for a pipeline outcome; library state changes read as not ready."""
    if type(code) is str and code.startswith("LIBRARY_"):
        return "ENGINE_NOT_READY"
    return ANSWER_CODES.get(code, "ANSWER_FAILED")


def wire_code(code):
    """The name a caller sees for an engine code (Server DESIGN 6.1, #76)."""
    return WIRE.get(code, code)


def import_code(code: str) -> str:
    """The result code a caller sees for an import job or file."""
    if code in IMPORT_RESULTS:
        return code
    return IMPORT_DETAILS.get(code, "IMPORT_FAILED")


class EngineFailure(Exception):
    """An RPC outcome with a fixed engine code; raised inside servicer methods."""

    def __init__(self, code, request_id=""):
        if code not in CODES:
            raise ValueError("Unknown engine error code")
        self.code, self.request_id = code, request_id
        super().__init__(code)


def rpc_failure(failure):
    """The grpc.Status to abort with: status code, fixed message, EngineError detail."""
    detail = any_pb2.Any()
    code = wire_code(failure.code)
    detail.Pack(engine_pb2.EngineError(code=code, request_id=failure.request_id))
    status = status_pb2.Status(code=CODES[failure.code].value[0], message=code, details=[detail])
    return rpc_status.to_status(status)


def abort(context, failure):
    context.abort_with_status(rpc_failure(failure))
