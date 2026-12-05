"""Local conversation endpoints; never accept paths or arbitrary run assignments."""

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from kb_agent.api.models import AnswerResponse

router = APIRouter(prefix="/conversations")
# #42: a project's saved constraints, the start of its new conversations.
memory_router = APIRouter(prefix="/project-memory")


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(min_length=1, max_length=120)
    project_scope: str = Field(default="", max_length=120)
    topic: str = Field(default="", max_length=200)
    # Absent: the project's saved memory (#42); "" keeps the conversation without any.
    constraints: str | None = Field(default=None, max_length=1000)


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    revision: int = Field(ge=0)


class ConversationUpdate(Revision):
    title: str = Field(min_length=1, max_length=120)
    topic: str = Field(default="", max_length=200)
    constraints: str = Field(default="", max_length=1000)


class SavedConversation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: str
    title: str
    project_scope: str
    topic: str
    constraints: str
    generation: int
    revision: int
    created_at: float
    updated_at: float


class SavedTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sequence: int
    run_id: str
    created_at: float


class AvailableTurn(SavedTurn):
    question: str
    result: AnswerResponse
    source_review_required: bool


class UnavailableTurn(SavedTurn):
    error_code: str


class ConversationDetail(SavedConversation):
    turns: list[AvailableTurn | UnavailableTurn]


@router.get("")
def listing(
    request: Request,
    project_scope: str | None = Query(None, max_length=120),
    offset: int = Query(0, ge=0, le=1_000_000),
):
    return request.app.state.conversations.list(project_scope=project_scope, offset=offset)


@router.post("", status_code=201, response_model=SavedConversation)
def create(request: Request, body: ConversationCreate):
    return request.app.state.conversations.create(**body.model_dump())


@router.get("/{conversation_id}", response_model=ConversationDetail)
def detail(request: Request, conversation_id: str, before: int | None = Query(None, ge=1)):
    return request.app.state.conversations.detail(conversation_id, before=before)


@router.patch("/{conversation_id}", response_model=SavedConversation)
def update(request: Request, conversation_id: str, body: ConversationUpdate):
    return request.app.state.conversations.update(conversation_id, **body.model_dump())


@router.post("/{conversation_id}/clear", response_model=SavedConversation)
def clear(request: Request, conversation_id: str, body: Revision):
    return request.app.state.conversations.clear(conversation_id, body.revision)


@router.delete("/{conversation_id}")
def delete(request: Request, conversation_id: str, body: Revision):
    return request.app.state.conversations.delete(conversation_id, body.revision)


class ProjectMemoryValue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_scope: str
    constraints: str
    revision: int
    updated_at: float | None


class ProjectMemorySave(Revision):
    project_scope: str = Field(default="", max_length=120)
    constraints: str = Field(min_length=1, max_length=1000)


class ProjectMemoryDelete(Revision):
    project_scope: str = Field(default="", max_length=120)


@memory_router.get("", response_model=ProjectMemoryValue)
def project_memory(request: Request, project_scope: str = Query("", max_length=120)):
    return request.app.state.conversations.project_memory(project_scope)


@memory_router.post("", response_model=ProjectMemoryValue)  # POST: the JSON and size guard
def save_project_memory(request: Request, body: ProjectMemorySave):
    return request.app.state.conversations.save_project_memory(
        body.project_scope, body.revision, constraints=body.constraints
    )


@memory_router.delete("")
def delete_project_memory(request: Request, body: ProjectMemoryDelete):
    return request.app.state.conversations.delete_project_memory(body.project_scope, body.revision)
