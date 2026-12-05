"""Library state and existing import task routes."""

from typing import Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from kb_agent.management.library import LibraryError
from kb_agent.storage.database import StorageError

router = APIRouter(prefix="/library")


class EmptyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PreviewRequest(EmptyRequest):
    confirmed: Literal[True]


def service(request):
    library = request.app.state.library
    if library is None:
        raise LibraryError("LIBRARY_DESKTOP_REQUIRED")
    return library


def controlled(action):
    try:
        return action()
    except (LibraryError, StorageError) as exc:
        status = (
            409
            if exc.code in {"IMPORT_BUSY", "IMPORT_TERMINAL", "IMPORT_RESTORING"}
            else 404
            if exc.code == "IMPORT_NOT_FOUND"
            else 503
            if exc.code in {"LIBRARY_CLOSED", "LIBRARY_NOT_READY", "LIBRARY_DESKTOP_REQUIRED"}
            else 422
        )
        return JSONResponse({"error_code": exc.code}, status_code=status)
    except Exception:
        return JSONResponse({"error_code": "LIBRARY_FAILED"}, status_code=500)


@router.get("/state")
def state(
    request: Request,
    offset: int = Query(0, ge=0, le=1_000_000),
    query: str = Query("", max_length=200),
    status: Literal["all", "usable", "attention"] = "all",
    removed: bool = False,
):
    if request.app.state.library is None:
        return {"enabled": False}
    return controlled(
        lambda: (
            service(request).state(offset, query=query, status=status, removed=removed)
            if query or status != "all" or removed
            else service(request).state(offset)
        )
    )


@router.get("/imports/{job_id}")
def detail(request: Request, job_id: str):
    return controlled(lambda: service(request).detail(job_id))


@router.post("/imports/{job_id}/retry")
def retry(request: Request, job_id: str, body: EmptyRequest):
    return controlled(lambda: service(request).retry(job_id))


@router.post("/imports/{job_id}/cancel")
def cancel(request: Request, job_id: str, body: EmptyRequest):
    return controlled(lambda: service(request).cancel(job_id))
