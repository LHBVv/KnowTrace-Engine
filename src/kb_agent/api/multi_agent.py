"""K7 (#45) supervisor endpoints: start, read and resume; one run at a time."""

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from kb_agent.workflows.multi_agent import SupervisorError

router = APIRouter(prefix="/multi-agent")
STATUS = dict(
    RUN_NOT_FOUND=404,
    RUN_EXISTS=409,
    SUPERVISOR_BUSY=409,
    SUPERVISOR_UNAVAILABLE=503,
)


class SupervisorCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=1000)
    # False: no plan, the whole question to one agent (the comparison arm).
    split: bool = True


class EmptyBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SupervisorStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    state: str
    error_code: str | None = None
    next: list[str] | None = None
    answer: dict[str, Any] | None = None
    # A completed run's cost and the parts' own splits (searches, distinct targets).
    usage: dict[str, int] | None = None


def service(request: Request):
    runs = getattr(request.app.state, "supervisor", None)
    if runs is None:
        raise SupervisorError("SUPERVISOR_UNAVAILABLE")
    return runs


@router.post("", status_code=202, response_model=SupervisorStatus)
def create(request: Request, body: SupervisorCreate):
    return service(request).create(body.question, body.split)


@router.get("/{run_id}", response_model=SupervisorStatus)
def read(request: Request, run_id: str):
    return service(request).read(run_id)


@router.post("/{run_id}/resume", status_code=202, response_model=SupervisorStatus)
def resume(request: Request, run_id: str, body: EmptyBody):
    return service(request).resume(run_id)
