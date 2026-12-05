"""Storage-independent contracts used by the M1 retrieval service."""

import math
from dataclasses import dataclass
from typing import Literal, Protocol


class RetrievalError(ValueError):
    def __init__(self, code: str):
        if code not in {
            "REPOSITORY_INVALID",
            "RECORD_NOT_FOUND",
            "CHUNK_NOT_FOUND",
            "INDEX_RESULT_INVALID",
            "RETRIEVAL_INVALID",
            "RETRIEVAL_FAILED",
            "RETRIEVAL_CLOSED",
            "QUESTION_TOO_LONG",
            "CITATION_NOT_FOUND",
        }:
            raise ValueError("Invalid retrieval error code")
        self.code = code
        super().__init__(f"检索接口操作失败（{code}）")


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float
    score_type: Literal["cosine_distance"] = "cosine_distance"

    def __post_init__(self):
        if (
            type(self.chunk_id) is not str
            or not self.chunk_id
            or type(self.score) not in (int, float)
            or not -2 <= self.score <= 2
            or not math.isfinite(self.score)
            or self.score_type != "cosine_distance"
        ):
            raise RetrievalError("INDEX_RESULT_INVALID")


class Repository(Protocol):
    """One immutable corpus version, with detached legacy-format return values.

    All reads on a handle must see the same version. A future persistent backend
    must provide a read snapshot/transaction rather than independent live reads.
    """

    def records(self) -> list[dict]: ...

    def chunks(self) -> list[dict]: ...

    def get_record(self, source_id: str, location: str) -> dict: ...

    def get_chunk(self, chunk_id: str) -> dict: ...


class Index(Protocol):
    """Ranking only: text and provenance must be obtained from Repository."""

    def search(self, query: str, top_k: int) -> tuple[SearchHit, ...]: ...

    def close(self) -> None: ...


def validate_query(query: str, top_k: int, *, maximum: int = 100) -> None:
    if (
        type(query) is not str
        or not query.strip()
        or type(top_k) is not int
        or not 1 <= top_k <= maximum
    ):
        raise RetrievalError("RETRIEVAL_INVALID")
