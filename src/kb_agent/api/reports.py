"""K7 (#44) briefing endpoints: start, read, review and resume; one report runs at a time."""

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from kb_agent.workflows.report import ReportError

router = APIRouter(prefix="/reports")
STATUS = dict(
    REPORT_NOT_FOUND=404,
    REPORT_BUSY=409,
    REPORT_EXISTS=409,
    REPORT_NOT_AWAITING_REVIEW=409,
    REPORT_NOT_AWAITING_OUTLINE=409,
    REPORT_NOT_COMPLETED=409,
    REPORT_UNAVAILABLE=503,
)


class ReportCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    company: str = Field(min_length=1, max_length=40)
    year: int | None = Field(default=None, ge=1990, le=2100)
    # With a topic the model proposes the outline (checked, else the fixed one).
    topic: str | None = Field(default=None, min_length=2, max_length=30)
    # Pause after the plan for POST /reports/{id}/outline.
    review_outline: bool = False
    # One to three more companies: a comparison, each section written once per company.
    peers: list[str] = Field(default_factory=list, max_length=3)


class OutlineSection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1, max_length=20)
    title: str = Field(min_length=1, max_length=12)
    ask: str = Field(min_length=4, max_length=60)


class OutlineReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    approved: bool
    note: str = Field(default="", max_length=500)
    # An edited outline (3 to 6 sections) replaces the planned one when approved.
    sections: list[OutlineSection] | None = Field(default=None, min_length=3, max_length=6)


class ReportReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    approved: bool
    note: str = Field(default="", max_length=500)


class EmptyBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReportStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report_id: str
    state: str
    error_code: str | None = None
    next: list[str] | None = None
    review: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    # A completed report's cost: runs, model calls, provider-reported tokens, time.
    usage: dict[str, int] | None = None


def service(request: Request):
    reports = getattr(request.app.state, "reports", None)
    if reports is None:
        raise ReportError("REPORT_UNAVAILABLE")
    return reports


@router.post("", status_code=202, response_model=ReportStatus)
def create(request: Request, body: ReportCreate):
    return service(request).create(
        body.company, body.year, body.topic, body.review_outline, body.peers
    )


@router.get("/{report_id}", response_model=ReportStatus)
def read(request: Request, report_id: str):
    return service(request).read(report_id)


@router.get("/{report_id}/markdown", response_class=PlainTextResponse)
def markdown(request: Request, report_id: str):
    return PlainTextResponse(
        service(request).markdown(report_id), media_type="text/markdown; charset=utf-8"
    )


@router.post("/{report_id}/outline", status_code=202, response_model=ReportStatus)
def outline(request: Request, report_id: str, body: OutlineReview):
    sections = None if body.sections is None else [s.model_dump() for s in body.sections]
    return service(request).outline(report_id, body.approved, body.note, sections)


@router.post("/{report_id}/review", response_model=ReportStatus)
def review(request: Request, report_id: str, body: ReportReview):
    return service(request).review(report_id, body.approved, body.note)


@router.post("/{report_id}/resume", status_code=202, response_model=ReportStatus)
def resume(request: Request, report_id: str, body: EmptyBody):
    return service(request).resume(report_id)
