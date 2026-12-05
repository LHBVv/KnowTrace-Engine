"""Same-origin network settings and bounded query request models."""

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from kb_agent.network.control import WebError
from kb_agent.network.policy import NetworkPolicy
from kb_agent.network.service import capabilities

router = APIRouter(prefix="/network")
ERRORS = frozenset(
    {
        "WEB_SETTINGS_UNAVAILABLE",
        "WEB_SETTINGS_INVALID",
        "WEB_SETTINGS_STALE",
        "WEB_SETTINGS_TOO_LARGE",
        "WEB_POLICY_INVALID",
        "WEB_CREDENTIAL_INVALID",
        "WEB_CREDENTIAL_MISSING",
        "WEB_CREDENTIAL_UNAVAILABLE",
        "WEB_STORAGE_FAILED",
        "WEB_DISABLED",
        "WEB_MODE_INVALID",
        "WEB_DOMAIN_DENIED",
        "WEB_QUERY_INVALID",
        "WEB_QUERY_BLOCKED",
        "WEB_POLICY_CHANGED",
        "WEB_SCOPE_INVALID",
        "WEB_QA_UNAVAILABLE",
        "WEB_CLEANUP_FAILED",
    }
)


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Revision(StrictBody):
    revision: str = Field(pattern=r"^[0-9a-f]{32}$")


class PolicyBody(StrictBody):
    enabled: bool
    provider: Literal["deepseek"] = "deepseek"
    allowed_domains: list[str] = Field(min_length=1, max_length=32)
    denied_domains: list[str] = Field(default_factory=list, max_length=32)
    sensitive_terms: list[str] = Field(default_factory=list, max_length=256, repr=False)
    include_subdomains: bool = False


class SettingsBody(Revision):
    policy: PolicyBody


class QueryBody(StrictBody):
    queries: list[str] = Field(min_length=1, max_length=2, repr=False)
    source_mode: Literal["local_first", "balanced"] = "local_first"
    selected_domains: list[str] = Field(min_length=1, max_length=32)
    temporary_domains: list[str] = Field(default_factory=list, max_length=32)


def service(request):
    owner = request.app.state.network
    if owner is None:
        raise WebError("WEB_SETTINGS_UNAVAILABLE")
    return owner


def with_capabilities(value, request):
    return dict(
        value,
        capabilities=capabilities(True, network_qa=request.app.state.pipeline.network_supported),
    )


@router.get("/state")
def state(request: Request):
    return with_capabilities(service(request).state(), request)


@router.post("/settings")
def settings(body: SettingsBody, request: Request):
    return with_capabilities(
        service(request).configure(body.revision, NetworkPolicy(**body.policy.model_dump())),
        request,
    )
