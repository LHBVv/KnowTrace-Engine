"""API-side mixed tools under a QA-owned planning and generation lifetime."""

import hashlib
import json
import threading
from copy import deepcopy
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter

from kb_agent.agents.tools import (
    Arguments,
    ContextAction,
    ContextID,
    FinishAction,
    KeywordAction,
    OutlineAction,
    ToolError,
    ToolLimits,
    VectorAction,
)
from kb_agent.grounding.mixed_evidence import seal_mixed, web_source
from kb_agent.network.control import NETWORK_ERRORS as NETWORK_OPERATION_ERRORS
from kb_agent.network.control import WebError
from kb_agent.network.policy import NetworkPolicyError


class WebSearchArguments(Arguments):
    query_id: Literal["Q1", "Q2"]


class FetchPageArguments(Arguments):
    result_id: str = Field(pattern=r"^W[0-9a-f]{32}$")
    start: int = Field(default=0, ge=0, le=1_000_000)
    max_chars: int = Field(default=2000, ge=1, le=4000)


class WebSearchAction(Arguments):
    tool: Literal["web_search"]
    arguments: WebSearchArguments


class FetchPageAction(Arguments):
    tool: Literal["fetch_page"]
    arguments: FetchPageArguments


class ReviewWebArguments(Arguments):
    clue_id: str = Field(pattern=r"^H[0-9a-f]{32}_Q[12]_[1-9][0-9]?$")
    context_id: ContextID
    verdict: Literal["supported", "unsupported"]
    quote: str = Field(max_length=2000)


class ReviewWebAction(Arguments):
    tool: Literal["review_web"]
    arguments: ReviewWebArguments


NETWORK_ACTION = TypeAdapter(
    Annotated[
        KeywordAction
        | VectorAction
        | ContextAction
        | OutlineAction
        | FinishAction
        | WebSearchAction
        | FetchPageAction
        | ReviewWebAction,
        Field(discriminator="tool"),
    ]
)
NETWORK_ERRORS = NETWORK_OPERATION_ERRORS | {
    "WEB_ACCESS_BLOCKED",
    "WEB_PROCESS_UNAVAILABLE",
    "WEB_SCOPE_INVALID",
    "WEB_POLICY_CHANGED",
    "WEB_DISABLED",
    "WEB_DOMAIN_DENIED",
    "WEB_QUERY_BLOCKED",
    "WEB_QUERY_INVALID",
    "WEB_POLICY_INVALID",
    "WEB_MODE_INVALID",
    "WEB_QUERY_HANDLE_INVALID",
    "WEB_RESULT_HANDLE_INVALID",
    "WEB_SEARCH_LIMIT",
    "WEB_FETCH_LIMIT",
    "WEB_BUSY",
    "WEB_CLEANUP_FAILED",
    "WEB_REVIEW_INCOMPLETE",
    "WEB_SEARCH_NOT_ATTEMPTED",
    "WEB_SOURCES_BLOCKED",
    "WEB_ALL_SOURCES_BLOCKED",
    "WEB_CLUES_LIMITED",
}
# Only known operational failures may become an observation. Integrity,
# cancellation, permission and integrity failures must stop the whole run.
UNAVAILABLE = {
    "WEB_TIMEOUT",
    "WEB_CREDENTIAL_UNAVAILABLE",
    "WEB_CREDENTIAL_REJECTED",
    "WEB_SERVICE_LIMIT",
    "WEB_LOCAL_LIMIT",
    "WEB_SEARCH_LIMIT",
    "WEB_FETCH_LIMIT",
    "WEB_SEARCH_FAILED",
    "WEB_SEARCH_INVALID",
    "WEB_SEARCH_NO_SOURCES",
    "WEB_SEARCH_TOOL_FAILED",
    "WEB_PAGE_UNAVAILABLE",
    "WEB_PAGE_EMPTY",
    "WEB_CONTENT_UNSUPPORTED",
    "WEB_TRANSPORT_FAILED",
    "WEB_TLS_UNAVAILABLE",
    "WEB_RESPONSE_TOO_LARGE",
    "WEB_ENCODING_UNSUPPORTED",
    "WEB_PAGE_INVALID",
    "WEB_REVIEW_INCOMPLETE",
    "WEB_SEARCH_NOT_ATTEMPTED",
    "WEB_SOURCES_BLOCKED",
    "WEB_ALL_SOURCES_BLOCKED",
    "WEB_CLUES_LIMITED",
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class CombinedToolSession:
    """One outer call/byte ledger over local read-only tools and a scoped network owner.

    The local session keeps its own limits and never receives web actions,
    queries, URLs or credentials. NetworkSession keeps its 2-search / 4-fetch
    budgets too. close_network is the QA owner's lifetime callback;
    constructing this adapter sends no I/O.

    selection() retains the candidate manifest. sealed_selection() provides a
    separately validated live mixed seal. Public QA stays gated for deletion/backup integration.
    """

    action_adapter = NETWORK_ACTION

    def __init__(self, local, network, *, close_network, limits=None):
        if not callable(close_network):
            raise ToolError("TOOL_INVALID")
        self._local, self._network = local, network
        self._close_network = close_network
        self.session_id, self.corpus_id = uuid4().hex, local.corpus_id
        self.limits = limits or ToolLimits()
        self._calls = self._bytes = 0
        self._contexts, self._results, self._pages = {}, {}, {}
        self._clues, self._result_queries, self._raw_web = {}, {}, {}
        self._reviewed, self._supported_clues, self._review_pairs = set(), set(), set()
        self._empty_clues = False
        self._blocked_sources = self._limited_clues = False
        self._closed = self._finished = self._cleanup_failed = self._generation = False
        self._selection_json = None
        self._sealed = None
        self._unavailable = []
        self._search_attempts = set()
        self._fetch_attempt_queries = set()
        self._audit = []
        self._lock = threading.RLock()
        self.check_current()

    def planning_scope(self):
        self.check_current()
        scope = self._network.planning_scope()
        scope["pending_query_ids"] = [
            row["query_id"]
            for row in scope["queries"]
            if row["query_id"] not in self._search_attempts
        ]
        return scope

    def network_failures(self):
        self.check_current()
        # Summarize each known failure once. Full invocation counts stay in the
        # audited process; repeated rejected calls must not overflow the seal.
        result = [
            dict(tool=tool, error_code=code)
            for tool, code in dict.fromkeys(
                (row["tool"], row["error_code"]) for row in self._unavailable
            )
        ]
        if self.planning_scope()["pending_query_ids"]:
            result.append(dict(tool="web_search", error_code="WEB_SEARCH_NOT_ATTEMPTED"))
        if self._empty_clues or self._clues.keys() - self._supported_clues:
            result.append(dict(tool="review_web", error_code="WEB_REVIEW_INCOMPLETE"))
        if self._blocked_sources:
            result.append(
                dict(
                    tool="web_search",
                    error_code="WEB_SOURCES_BLOCKED"
                    if self._results
                    else "WEB_ALL_SOURCES_BLOCKED",
                )
            )
        if self._limited_clues:
            result.append(dict(tool="web_search", error_code="WEB_CLUES_LIMITED"))
        return result

    def check_current(self):
        if self._closed:
            raise ToolError("TOOL_SESSION_CLOSED")
        self._network.check_current()
        self._local.check_current()
        self._network.check_current()

    def set_control(self, deadline, cancelled, *, overall_deadline=None):
        self._network.constrain(deadline, cancelled)
        if hasattr(self._local, "set_control"):
            self._local.set_control(deadline, cancelled, overall_deadline=overall_deadline)

    def prepare_generation(self, deadline, cancelled):
        # Planning is over. Only local checks get the remaining QA deadline;
        # the network I/O deadline remains unchanged and navigation stays closed.
        self._generation = True
        if hasattr(self._local, "set_control"):
            self._local.set_control(deadline, cancelled, overall_deadline=deadline)
        self.check_current()

    def prepare_fallback(self):
        # Fixed retrieval never renews the network deadline or sends web actions.
        if hasattr(self._local, "prepare_fallback"):
            self._local.prepare_fallback()

    def check_fallback(self):
        self.check_current()
        self._local.check_fallback()
        self._network.check_current()

    def fixed_retrieve(self, question):
        self.check_fallback()
        result = self._local.fixed_retrieve(question)
        self.check_fallback()
        return result

    def _result(self, tool, data):
        result = dict(session_id=self.session_id, corpus_id=self.corpus_id, tool=tool, data=data)
        raw = _json(result)
        size = len(raw.encode("utf-8"))
        if size > self.limits.max_result_bytes:
            raise ToolError("TOOL_RESULT_TOO_LARGE")
        if self._bytes + size > self.limits.max_total_bytes:
            raise ToolError("TOOL_BUDGET_EXCEEDED")
        return json.loads(raw), size

    def _read_page(self, args):
        identifier = args.result_id
        if identifier not in self._results:
            raise WebError("WEB_RESULT_HANDLE_INVALID")
        self._fetch_attempt_queries.add(self._result_queries[identifier])
        ref = self._pages.get(identifier)
        if ref is None:
            ref = self._network.fetch(identifier)
            # Cache only the immutable identity. Every read revalidates bytes,
            # extraction and policy; range navigation never fetches a page again.
            self._pages[identifier] = ref
        page = self._network.read_snapshot(ref)
        if args.start >= len(page.text):
            raise ToolError("TOOL_INVALID")
        end = min(len(page.text), args.start + args.max_chars)
        source = web_source(page, ref)
        context = dict(
            context_id=f"C{self.session_id}_{len(self._contexts) + 1}",
            source=source,
            text=page.text[args.start : end],
            start=args.start,
            end=end,
            truncated=page.truncated or args.start > 0 or end < len(page.text),
            next_start=end if end < len(page.text) else None,
        )
        return dict(context=context, context_prefix="", prefix_truncated=False)

    def _review_key(self, clue_id, context_id):
        candidate = self._contexts[context_id]
        source = candidate["source"]
        return (
            clue_id,
            source["snapshot_id"],
            source["snapshot_sha256"],
            candidate["start"],
            candidate["end"],
        )

    def pending_web_review(self):
        """Route one existing same-query window to the local reviewer, without a verdict."""
        self.check_current()
        for context_id, result_id in self._raw_web.items():
            for clue_id, clue in self._clues.items():
                if (
                    clue_id not in self._supported_clues
                    and clue["query_id"] == self._result_queries[result_id]
                    and self._review_key(clue_id, context_id) not in self._review_pairs
                ):
                    return dict(clue_id=clue_id, context_id=context_id)
        return None

    def pending_web_fetch(self):
        """Offer one initial source choice per query with unverified clues.

        This routes a normal budgeted action, not a background fetch. A failed
        attempt consumes the initial routing opportunity for that query too.
        """
        self.check_current()
        for clue in self._clues.values():
            query_id = clue["query_id"]
            if query_id not in self._fetch_attempt_queries:
                candidates = [
                    result_id
                    for result_id, query in self._result_queries.items()
                    if query == query_id
                ]
                if candidates:
                    return candidates
        return []

    def _review_web(self, args):
        # Model verdicts are opinions. Only a live, exact snapshot quote can
        # become selectable; neither the remote lead nor generated prose can.
        clue = self._clues.get(args.clue_id)
        result_id = self._raw_web.get(args.context_id)
        if (
            clue is None
            or result_id is None
            or clue["query_id"] != self._result_queries[result_id]
            or (args.verdict == "supported") != bool(args.quote.strip())
            or (args.verdict == "unsupported" and args.quote != "")
        ):
            raise ToolError("TOOL_INVALID")
        if self._review_key(args.clue_id, args.context_id) in self._review_pairs:
            raise ToolError("TOOL_INVALID")
        candidate = self._contexts[args.context_id]
        page = self._network.read_snapshot(self._pages[result_id])
        if (
            candidate["source"] != web_source(page, self._pages[result_id])
            or candidate["text"] != page.text[candidate["start"] : candidate["end"]]
        ):
            raise WebError("WEB_SNAPSHOT_INVALID")
        data = dict(clue_id=args.clue_id, verdict=args.verdict)
        if args.verdict == "unsupported":
            return data
        offset = candidate["text"].find(args.quote)
        if offset < 0 or candidate["text"].find(args.quote, offset + 1) >= 0:
            raise ToolError("TOOL_INVALID")
        start = candidate["start"] + offset
        end = start + len(args.quote)
        data["context"] = dict(
            candidate,
            context_id=f"C{self.session_id}_{len(self._contexts) + 1}",
            text=page.text[start:end],
            start=start,
            end=end,
            truncated=page.truncated or start > 0 or end < len(page.text),
            next_start=end if end < len(page.text) else None,
        )
        return data

    def _finish(self, args):
        ids = args.context_ids
        if (
            len(set(ids)) != len(ids)
            or any(i not in self._contexts for i in ids)
            or (args.status == "sufficient") != bool(ids)
            or any(not self._contexts[i]["text"].strip() for i in ids)
        ):
            raise ToolError("TOOL_INVALID")
        selected = [self._contexts[i] for i in ids]
        web = [c for c in selected if c["source"]["source_type"] == "web"]
        if any(c["context_id"] not in self._reviewed for c in web):
            raise ToolError("TOOL_INVALID")
        if len(web) > self.planning_scope()["max_web_parents"]:
            raise ToolError("TOOL_SOURCE_LIMIT")
        for context in web:
            ref = next(
                r for r in self._pages.values() if r.snapshot_id == context["source"]["snapshot_id"]
            )
            page = self._network.read_snapshot(ref)
            if (
                page.text[context["start"] : context["end"]] != context["text"]
                or hashlib.sha256(page.text.encode("utf-8")).hexdigest()
                != context["source"]["record_text_sha256"]
            ):
                raise WebError("WEB_SNAPSHOT_INVALID")
        data = dict(status=args.status, contexts=deepcopy(selected))
        # Reject oversized selection before finishing the offline session.
        self._result("finish", data)
        local = [c for c in selected if c["source"]["source_type"] == "local"]
        result = self._local.execute(
            dict(
                tool="finish",
                arguments=dict(
                    status="sufficient" if local else "insufficient",
                    context_ids=[c["context_id"] for c in local],
                ),
            )
        )
        if result["data"] != dict(status="sufficient" if local else "insufficient", contexts=local):
            raise ToolError("TOOL_RESULT_INVALID")
        local_value = self._local.selection()
        self._sealed = seal_mixed(
            local_value,
            selected,
            self.planning_scope()["source_mode"],
            self.network_failures(),
            read_snapshot=self._network.read_snapshot,
            check_current=self.check_current,
        )
        # Keep local canonical materialization intact and web identity separate.
        # This manifest intentionally cannot pass the production retrieval parser.
        self._selection_json = _json(
            dict(
                version="mixed-candidates-v1",
                corpus_id=self.corpus_id,
                source_mode=self.planning_scope()["source_mode"],
                local=local_value,
                web_contexts=web,
                selected_context_ids=ids,
                network_failures=self.network_failures(),
            )
        )
        return data

    def selection(self):
        if not self._finished or self._selection_json is None or self._cleanup_failed:
            raise ToolError("TOOL_SESSION_CLOSED")
        return json.loads(self._selection_json)

    def sealed_selection(self):
        self.check_current()
        if not self._finished or self._sealed is None or self._cleanup_failed:
            raise ToolError("TOOL_SESSION_CLOSED")
        return self._sealed

    def audit_process(self, steps):
        # Metadata may come from the controller; content must match observations
        # actually accepted here. Valid URLs alone cannot prove titles/text.
        if len(steps) != len(self._audit):
            raise ToolError("TOOL_RESULT_INVALID")
        for step, expected in zip(steps, self._audit, strict=True):
            actual = {k: step[k] for k in ("action", "result", "error_code") if k in step}
            if _json(actual) != _json(expected):
                raise ToolError("TOOL_RESULT_INVALID")

    def execute(self, raw):
        from kb_agent.agents.loop import KNOWN_ERRORS

        with self._lock:
            entry = dict(action=deepcopy(raw))
            try:
                result = self._execute(raw)
                entry["result"] = deepcopy(result)
                return result
            except Exception as exc:
                code = getattr(exc, "code", "AGENT_FAILED")
                entry["error_code"] = code if code in KNOWN_ERRORS else "AGENT_FAILED"
                raise
            finally:
                if len(self._audit) < 16:
                    self._audit.append(entry)

    def _execute(self, raw):
        with self._lock:
            if self._closed or self._finished or self._generation:
                raise ToolError("TOOL_SESSION_CLOSED")
            if self._calls >= self.limits.max_calls:
                raise ToolError("TOOL_BUDGET_EXCEEDED")
            self._calls += 1  # Invalid and failed calls consume the shared ledger.
            try:
                if type(raw) is not dict or len(_json(raw).encode("utf-8")) > 8192:
                    raise ValueError
                action = NETWORK_ACTION.validate_json(_json(raw), strict=True)
            except Exception:
                raise ToolError("TOOL_INVALID") from None
            self.check_current()
            tool = action.tool
            attempted_query = None
            try:
                if tool == "web_search":
                    query_id = action.arguments.query_id
                    allowed = {q["query_id"]: q["query"] for q in self.planning_scope()["queries"]}
                    if query_id not in allowed:
                        raise WebError("WEB_QUERY_HANDLE_INVALID")
                    if query_id in self._search_attempts:
                        raise WebError("WEB_SEARCH_LIMIT")
                    # A first valid invocation consumes the routing opportunity,
                    # even if the network deadline expires before any POST.
                    self._search_attempts.add(query_id)
                    attempted_query = allowed[query_id]
                    data = dict(hits=self._network.search(action.arguments.query_id))
                    data["returned"] = len(data["hits"])
                    data["unverified_clues"] = self._network.search_clues(action.arguments.query_id)
                    data["blocked_sources"] = self._network.blocked_sources(query_id)
                    diagnostics = self._network.search_diagnostics(query_id)
                    if diagnostics is not None:
                        data["search_diagnostics"] = diagnostics
                elif tool == "fetch_page":
                    data = self._read_page(action.arguments)
                elif tool == "review_web":
                    data = self._review_web(action.arguments)
                elif tool == "finish":
                    data = self._finish(action.arguments)
                else:
                    data = self._local.execute(action.model_dump())["data"]
            except (WebError, NetworkPolicyError) as exc:
                self.check_current()
                if tool not in {"web_search", "fetch_page"} or exc.code not in UNAVAILABLE:
                    raise
                data = dict(error_code=exc.code, available=False)
                if diagnostics := getattr(exc, "diagnostics", None):
                    from kb_agent.network.deepseek import validate_diagnostics

                    data["failure_stage"] = validate_diagnostics(diagnostics)["failure_stage"]
            if attempted_query is not None:
                # The frozen public scope owns the text. A failed attempt may
                # stop before transport, so this is not a delivery receipt.
                data["query"] = attempted_query
            self.check_current()
            result, size = self._result(tool, data)
            # No new handles or contexts become selectable before complete
            # serialization, size checks and both source guards have succeeded.
            if tool in {"web_search", "fetch_page"} and "error_code" in data:
                self._unavailable.append(dict(tool=tool, error_code=data["error_code"]))
            if tool == "web_search" and "hits" in data:
                self._results.update({hit["result_id"]: deepcopy(hit) for hit in data["hits"]})
                query_id = action.arguments.query_id
                self._empty_clues |= not bool(data["unverified_clues"])
                self._blocked_sources |= bool(data["blocked_sources"])
                self._limited_clues |= "search_diagnostics" in data
                self._result_queries.update({hit["result_id"]: query_id for hit in data["hits"]})
                self._clues.update(
                    {c["clue_id"]: dict(c, query_id=query_id) for c in data["unverified_clues"]}
                )
            elif tool in {"read_context", "fetch_page", "review_web"} and "context" in data:
                value = deepcopy(data["context"])
                self._contexts[value["context_id"]] = value
                if tool == "fetch_page":
                    self._raw_web[value["context_id"]] = action.arguments.result_id
                elif tool == "review_web":
                    self._reviewed.add(value["context_id"])
                    self._supported_clues.add(action.arguments.clue_id)
            elif tool == "finish":
                self._finished = True
            if tool == "review_web":
                self._review_pairs.add(
                    self._review_key(action.arguments.clue_id, action.arguments.context_id)
                )
            self._bytes += size
            return result

    def close(self):
        with self._lock:
            if self._cleanup_failed:
                raise WebError("WEB_CLEANUP_FAILED")
            if self._closed:
                return
            self._closed = True
            failure = None
            try:
                self._close_network()
            except Exception:
                self._cleanup_failed = True
                failure = WebError("WEB_CLEANUP_FAILED")
            try:
                self._local.close()
            except Exception as exc:
                self._cleanup_failed = True
                failure = failure or exc
            finally:
                self._audit.clear()
                self._contexts.clear()
                self._results.clear()
                self._pages.clear()
                self._clues.clear()
                self._result_queries.clear()
                self._raw_web.clear()
                self._reviewed.clear()
                self._supported_clues.clear()
                self._review_pairs.clear()
                self._sealed = None
                if failure is not None:
                    self._selection_json = None
                    raise failure from None
