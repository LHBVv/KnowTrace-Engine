"""DeepSeek links and separately typed unverified leads; neither is evidence."""

import json
from dataclasses import dataclass
from typing import Protocol

from kb_agent.network.control import WebError
from kb_agent.network.deepseek import (
    ENDPOINT,
    MAX_BLOCKED_SOURCE_BYTES,
    DeepSeekTransport,
    parse_search,
    public_source_url,
    request_body,
    validate_usage,
)
from kb_agent.network.http import MAX_SEARCH_BYTES
from kb_agent.network.leads import validate_clue_diagnostics, validate_clues
from kb_agent.network.policy import SEARCH_PROVIDERS


@dataclass(frozen=True, repr=False)
class SearchHit:
    title: str
    url: str


@dataclass(frozen=True, repr=False)
class SearchResult:
    hits: tuple[SearchHit, ...]
    clues: tuple[str, ...]
    usage: dict | None = None
    clue_diagnostics: dict | None = None
    blocked_hits: tuple[SearchHit, ...] = ()

    def __post_init__(self):
        validate_clues(self.clues)
        object.__setattr__(self, "usage", validate_usage(self.usage))
        object.__setattr__(
            self, "clue_diagnostics", validate_clue_diagnostics(self.clue_diagnostics)
        )
        if (
            type(self.blocked_hits) is not tuple
            or len(self.blocked_hits) > 5
            or any(
                type(hit) is not SearchHit
                or type(hit.title) is not str
                or len(hit.title) > 1024
                or public_source_url(hit.url) != hit.url
                for hit in self.blocked_hits
            )
            or sum(
                len(json.dumps(dict(title=hit.title, url=hit.url), ensure_ascii=False).encode())
                for hit in self.blocked_hits
            )
            > MAX_BLOCKED_SOURCE_BYTES
        ):
            raise WebError("WEB_SEARCH_INVALID")


class SearchProvider(Protocol):
    """A search source: gives links and unverified leads, never evidence.

    What it returns only names pages to look at. A page becomes evidence after the fetcher has
    saved a snapshot of it and the claim was checked there, whichever source pointed to it.
    """

    def search(self, query, allowed_domains, credential, control) -> SearchResult: ...


class DeepSeekSearch:
    def __init__(self, transport):
        self._transport = transport

    def search(self, query, allowed_domains, credential, control):
        body = json.dumps(request_body(query), ensure_ascii=False, allow_nan=False).encode("utf-8")
        response = self._transport.request(
            "POST",
            ENDPOINT,
            allowed_hosts=("api.deepseek.com",),
            control=control,
            body=body,
            credential=credential,
            max_bytes=MAX_SEARCH_BYTES,
        )
        parsed = parse_search(response, allowed_domains, retain_clues=True)
        retained = [*parsed["clues"]]
        retained.extend(value for row in parsed["sources"] for value in row.values())
        retained.extend(value for row in parsed["blocked_sources"] for value in row.values())
        if credential and any(credential in value for value in retained):
            raise WebError("WEB_SEARCH_INVALID")
        control.check()
        return SearchResult(
            tuple(SearchHit(**row) for row in parsed["sources"]),
            parsed["clues"],
            parsed["usage"],
            parsed["clue_diagnostics"],
            tuple(SearchHit(**row) for row in parsed["blocked_sources"]),
        )


def _deepseek():
    return DeepSeekSearch(DeepSeekTransport())


# One entry per name in policy.SEARCH_PROVIDERS.
FACTORIES = {"deepseek": _deepseek}


def create_provider(name):
    """The search source a policy names; adding one is a factory here and a name in the policy."""
    if name not in SEARCH_PROVIDERS:
        raise WebError("WEB_POLICY_INVALID")
    return FACTORIES[name]()
