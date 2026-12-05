"""Fixed or bounded retrieval, final generation, ID and claim support checks."""

import json
import math
import re
import threading
import time
from copy import deepcopy
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from kb_agent.agents.loop import KNOWN_ERRORS, AgentError
from kb_agent.agents.registry import ToolProfile
from kb_agent.domain.evidence import Evidence
from kb_agent.grounding.grounded_answer import (
    build_payload,
    calculation_entries,
    catalog_digest,
    resolve_answer,
)
from kb_agent.grounding.qa_common import QAError
from kb_agent.llm import calls as model_calls
from kb_agent.llm.gateway import ERROR_CODES, GatewayError
from kb_agent.network.control import WebError
from kb_agent.observability import tracing
from kb_agent.observability.anonymous_log import RunLog
from kb_agent.qa.conversations import ERROR_CODES as CONVERSATION_ERRORS
from kb_agent.qa.conversations import ConversationError
from kb_agent.qa.mixed_access import requires_mixed_access, validate_history
from kb_agent.qa.routing import route
from kb_agent.retrieval import rewrite as rewrite_protocol
from kb_agent.retrieval.library import LIBRARY_ERRORS, LibraryQueryError
from kb_agent.retrieval.models import model_fingerprint, query_prompt
from kb_agent.retrieval.runtime import RetrievalFailure
from kb_agent.retrieval.service import candidate_limit
from kb_agent.storage.database import StorageError, checked_local_path
from kb_agent.storage.qa_runs import RunStore, RunStoreError


class PipelineError(ValueError):
    def __init__(self, code, request_id=None):
        if code not in {
            *ERROR_CODES,
            "QA_BUSY",
            "QA_NOT_READY",
            "QA_FAILED",
            "QA_CANCELLED",
            "QA_TIMEOUT",
            "QA_STRATEGY_INVALID",
            "QA_CLEANUP_FAILED",
            "ANSWER_INVALID",
            "RUN_STORAGE_FAILED",
            "RETRIEVAL_FAILED",
            "RETRIEVAL_TIMEOUT",
            "RETRIEVAL_NOT_READY",
            "QUESTION_INVALID",
            "QUESTION_OUT_OF_SCOPE",
            "QUESTION_TOO_LONG",
            *LIBRARY_ERRORS,
            *KNOWN_ERRORS,
            *CONVERSATION_ERRORS,
        }:
            raise ValueError("Unknown pipeline error")
        self.code, self.request_id = code, request_id
        super().__init__(code)


def evidence_preview(catalog):
    """One entry per evidence item (E1, E2, ...): its source name, location and page only."""
    seen, items = set(), []
    for row in catalog:
        parent = row.get("parent_evidence_id") or row.get("id")
        if parent in seen:
            continue
        seen.add(parent)
        meta = row.get("metadata") or {}
        page = meta.get("page")
        items.append(
            dict(
                evidence_id=str(parent)[:16],
                source=str(meta.get("source") or meta.get("url") or "")[:512],
                location=str(meta.get("location") or "")[:512],
                page=page if type(page) is int else None,
            )
        )
    return items


def freeze_retrieval(value):
    """Reject malformed/misaligned worker evidence before using it as model input."""
    try:
        value = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        if (
            (set(value) - {"corpus_id"})
            not in (
                {"snapshot_id", "catalog", "evidence"},
                {"snapshot_id", "catalog", "evidence", "retrieval"},
                {"snapshot_id", "catalog", "evidence", "agent_retrieval"},
            )
            or not re.fullmatch(r"[0-9a-f]{32}", value["snapshot_id"])
            or type(value["catalog"]) is not list
            or len(value["catalog"]) > 32
        ):
            raise ValueError
        if "corpus_id" in value and (
            type(value["corpus_id"]) is not str
            or not re.fullmatch(r"corpus_[0-9a-f]{64}", value["corpus_id"])
        ):
            raise ValueError
        evidence = TypeAdapter(list[Evidence]).validate_json(
            json.dumps(value["evidence"]), strict=True
        )
        if len(evidence) != len(value["catalog"]):
            raise ValueError
        if value["catalog"]:
            build_payload("协议检查", value["catalog"], "synthetic-model")

        def same_source(meta, source):
            defaults = {"source": "", "source_type": "local"}
            return all(
                meta.get(key, defaults.get(key)) == getattr(source, key)
                for key in (
                    "source_id",
                    "source",
                    "location",
                    "source_type",
                    "url",
                    "fetched_at",
                    "page",
                    "worksheet",
                    "cell_range",
                )
            )

        for entry, item in zip(value["catalog"], evidence, strict=True):
            if (
                entry["id"] != item.evidence_id
                or entry["text"] != item.text
                or entry["start"] != item.start
                or entry["end"] != item.end
                or entry["parent_text_sha256"] != item.parent_text_sha256
                or entry["parent_evidence_id"] != item.parent_evidence_id
                or entry["metadata"]["source_id"] != item.source.source_id
                or entry["metadata"]["location"] != item.source.location
                or not same_source(entry["metadata"], item.source)
                or len(entry["equivalent_sources"]) != len(item.equivalent_sources)
                or not all(
                    same_source(meta, source)
                    for meta, source in zip(
                        entry["equivalent_sources"], item.equivalent_sources, strict=True
                    )
                )
                or item.end - item.start != len(item.text)
                or item.start < 0
            ):
                raise ValueError
            if "agent_retrieval" in value:
                meta = entry["metadata"]
                if (
                    "corpus_id" not in value
                    or item.scope != "source_record"
                    or item.source.source_type != "local"
                    or not re.fullmatch(r"E[1-5]\.S[1-9][0-9]*", item.evidence_id)
                    or item.parent_evidence_id != item.evidence_id.split(".")[0]
                    or not re.fullmatch(r"c_[0-9a-f]{64}", item.chunk_id)
                    or not re.fullmatch(r"[0-9a-f]{64}", item.parent_text_sha256)
                    or item.parent_text_sha256 != item.source.record_text_sha256
                    or type(meta.get("doc_id")) is not str
                    or not re.fullmatch(r"[0-9a-f]{32}", meta["doc_id"])
                    or meta["doc_id"] != item.source.source_id
                    or type(meta.get("position_id")) is not str
                    or not re.fullmatch(r"p_[0-9a-f]{64}", meta["position_id"])
                    or type(meta.get("document_revision")) is not int
                    or meta["document_revision"] < 1
                    or type(meta.get("source_path")) is not str
                    or not meta["source_path"].strip()
                    or not Path(meta["source_path"]).is_absolute()
                    or entry["equivalent_sources"]
                ):
                    raise ValueError
        return value, {item.evidence_id: item for item in evidence}
    except Exception:
        raise RetrievalFailure() from None


class QAPipeline:
    def __init__(
        self,
        worker,
        gateway,
        store,
        settings,
        *,
        activity_lock=None,
        corpus="builtin-synthetic-v1",
        library_access=None,
        agent=None,
        network=None,
        network_agent_factory=None,
        network_admission=False,
    ):
        if agent is not None and (
            corpus != "library" or settings.retrieval_profile == "legacy-small"
        ):
            raise ValueError("Agent development mode requires the persistent library")
        self.worker, self.gateway, self.store, self.settings = worker, gateway, store, settings
        self.corpus, self.library_access = corpus, library_access
        self.agent = agent
        self.network, self.network_agent_factory = network, network_agent_factory
        self._network_admission = network_admission is True
        self._busy = activity_lock if activity_lock is not None else threading.Lock()
        self.model_uncertain = False
        self.cleanup_uncertain = False
        self.conversations = None

    @property
    def network_supported(self):
        # Capability describes installed plumbing, not policy enablement or readiness.
        # Public admission requires the desktop owner and the lifecycle-owned paths.
        try:
            return self._network_paths_supported()
        except (StorageError, OSError):
            return False

    def _network_paths_supported(self):
        from kb_agent.network.service import NetworkService

        return (
            self._network_admission
            and self.corpus == "library"
            and self.settings.retrieval_profile != "legacy-small"
            and self.agent is not None
            and isinstance(self.store, RunStore)
            and checked_local_path(self.store.directory)
            == checked_local_path(self.settings.data_dir / "app-runs")
            and isinstance(self.network, NetworkService)
            and checked_local_path(self.network._directory)
            == checked_local_path(self.settings.data_dir / "network")
        )

    @property
    def recovery_required(self):
        return self.model_uncertain or self.cleanup_uncertain

    def resolve_strategy(self, question, strategy):
        """``auto`` (K7.5, #108) becomes fixed or agent by the kind of question.

        Settled before a task starts, so a run still records one of the two. Whatever cannot
        be decided goes to the fixed flow: no agent here, or the company names not to hand.
        """
        if strategy != "auto":
            return strategy
        if self.agent is None:
            return "fixed"
        try:
            names = self.worker.company_names()
        except Exception:
            return "fixed"
        kind = route(question, [name for name in names if name in question])
        return "fixed" if kind == "lookup" else "agent"

    def validate_strategy(self, strategy):
        if strategy not in {"fixed", "agent"} or strategy == "agent" and self.agent is None:
            raise PipelineError("QA_STRATEGY_INVALID")

    def ready(self):
        return not self.recovery_required and self.worker.ready and self.gateway.ready()

    @property
    def busy(self):
        return self._busy.locked()

    def _rewrite(self, question, run, names, control):
        """A retrieval query for the fixed flow (K4), or None; never fails the question.

        One model call inside the retrieval stage, recorded as stage ``query_rewrite``. The
        reply is only parsed here; the retrieval layer checks it against the library's
        companies and years before using it.
        """
        if getattr(self.settings, "query_rewrite", "off") != "llm":
            return None
        record = dict(version=rewrite_protocol.VERSION, query=None, reason=None)
        run["rewrite"] = record
        try:
            payload = rewrite_protocol.build_payload(
                question, names(), date.today().isoformat(), self.settings.model_alias
            )
            with model_calls.model_call("query_rewrite", self.settings, evidence_ids=[]) as call:
                if control is None:
                    response, metadata = self.gateway.complete_with_metadata(payload)
                else:
                    response, metadata = self.gateway.complete_bounded(
                        payload,
                        token_limit=self.settings.context_tokens,
                        deadline=control.deadline,
                        cancelled=control.cancelled,
                        observer=control.observe_model,
                    )
                model_calls.finish(call, response, metadata)
        except Exception as exc:
            if control is not None:
                control.check()
            record["reason"] = f"call_failed:{type(exc).__name__}"
            return None
        record["query"], record["reason"] = rewrite_protocol.parse(response)
        return record["query"]

    def _retrieve(self, question, run, strategy, control, tools=None):
        if strategy == "fixed" and control is None:
            rewrite = self._rewrite(question, run, lambda: self.worker.company_names(), control)
            return self.worker.retrieve(question, **({"rewrite": rewrite} if rewrite else {}))
        session = self.worker.tool_session(
            **(
                {"deadline": control.deadline, "cancelled": control.cancelled}
                if control is not None
                else {}
            ),
            **({"tools": tools} if tools is not None else {}),
        )
        run["corpus_id"] = session.corpus_id
        if strategy == "fixed":
            session.set_control(control.deadline, control.cancelled)
            try:
                control.check()
                asked = self._retrieval_question(question, control, session.company_names)
                rewrite = self._rewrite(asked, run, lambda: session.company_names(), control)
                control.check()
                result = session.fixed_retrieve(asked, **({"rewrite": rewrite} if rewrite else {}))
                control.check()
                return result
            finally:
                session.close()
        try:
            # #10: the agent plans from the question as retrieval reads it, so a follow-up
            # that names no company carries the question that did; its planner writes its
            # own queries and dropped the company otherwise. The answer is still written for
            # the question as asked (run["question"]).
            asked = self._retrieval_question(question, control, session.company_names)
            if asked != question and hasattr(session, "set_subject"):
                # The planner's own queries may drop the company again, so
                # its searches keep the completed question as the conversation subject.
                session.set_subject(asked)
            # #91 follow-up: with top-up the loop hands a planned session back, so the
            # fixed retrieval's best positions can still be read into the selection.
            top_up = getattr(self.settings, "agent_top_up", "off") == "on" and hasattr(
                session, "top_up"
            )
            outcome = self.agent.run(
                asked,
                session,
                fallback=lambda _: session.fixed_retrieve(asked),
                **({"retain_session": True} if top_up else {}),
                **(
                    {"cancelled": control.cancelled, "control": control}
                    if control is not None
                    else {}
                ),
            )
        except AgentError as exc:
            run["trace"].extend(exc.trace())
            run["agent_process"] = exc.process()
            raise
        run["trace"].extend(outcome.trace())
        run["agent_process"] = outcome.process()
        # #92: which optional tools this request ran with, when it brought its own profile
        # or a provided tool could not serve this corpus and was left out.
        profile = getattr(session, "tool_profile", None)
        unavailable = list(getattr(session, "tools_unavailable", ()))
        run["agent"] = dict(
            protocol="readonly-agent-v1",
            mode=outcome.mode,
            **(
                {
                    "tools": {
                        **profile.record(),
                        **({"unavailable": unavailable} if unavailable else {}),
                    }
                }
                if profile is not None
                else {}
            ),
        )
        if top_up:
            try:
                if outcome.mode == "agent":
                    # Up to five texts in all; run["agent"] records how many joined.
                    run["agent"]["top_up"] = session.top_up(asked)
            finally:
                session.close()
        if outcome.mode == "fallback":
            return outcome.value()
        run["strategy"] = "readonly-agent-v1"
        selected = getattr(session, "selected_calculations", None)
        calculations = selected() if callable(selected) else []
        if calculations:
            # #86: the agent's calculations over the selected evidence, for the answer.
            run["calculations"] = calculations
        return session.selection()

    @staticmethod
    def _retrieval_question(question, control, company_names=None):
        """The retrieval query of a question in a conversation: a follow-up carries the
        question it follows (grounding.followup_context). With the library's company names,
        a question naming none of them after one that did ("前五名供应商呢？") carries the
        latest question that named one (#10)."""
        memory = getattr(control, "memory", None)
        if memory is None:
            return question
        if company_names is None:
            return memory.retrieval_query(question)
        known = [name for name in company_names() if name]

        def names(text):
            return any(name in text for name in known)

        return memory.retrieval_query(question, names=names)

    def answer(
        self,
        question,
        *,
        strategy=None,
        control=None,
        _reserved=False,
        support_check=None,
        tools=None,
    ):
        """``support_check`` overrides the configured claim check for this request only.

        ``tools`` (#92) is this request's own ``ToolProfile`` of optional agent tools; it
        applies to the local agent only, and without it the settings decide as before.
        """
        if type(question) is not str or not 1 <= len(question.strip()) <= 1000:
            raise PipelineError("QUESTION_INVALID")
        if getattr(getattr(self, "settings", None), "scope_guard", "on") == "on":
            from kb_agent.qa.scope import out_of_scope

            # No investment advice or forecasts: refused before retrieval or any model call.
            if out_of_scope(question) is not None:
                raise PipelineError("QUESTION_OUT_OF_SCOPE")
        if tools is not None and not isinstance(tools, ToolProfile):
            raise PipelineError("QA_FAILED")
        if support_check not in (None, True, False):
            raise PipelineError("QA_FAILED")
        check_claims = self.settings.support_check if support_check is None else support_check
        strategy = (
            strategy if strategy is not None else "agent" if self.agent is not None else "fixed"
        )
        self.validate_strategy(strategy)
        if tools is not None and strategy != "agent":
            raise PipelineError("QA_STRATEGY_INVALID")
        if not _reserved and not self._busy.acquire(blocking=False):
            raise PipelineError("QA_BUSY")
        identifier = control.identifier if control is not None else uuid4().hex
        started = time.monotonic()
        run = self._new_run(identifier, question, strategy)
        log = RunLog("qa", run_id=identifier)
        # #23: one trace per question when tracing is on; its steps and model calls nest in it.
        trace_scope = tracing.span(
            "qa.answer", run_id=identifier, strategy=strategy, corpus=self.corpus
        )
        run_span = trace_scope.__enter__()
        if control is not None and getattr(control, "conversation", None) is not None:
            run["conversation"] = deepcopy(control.conversation)
        if control is not None and getattr(control, "engine_request", None) is not None:
            # The caller's own request identity and options, for its later reads (#22).
            run["engine_request"] = deepcopy(control.engine_request)
        stage = "readiness"
        mixed = None

        def boundary(name):
            nonlocal stage
            stage = name
            if control is not None:
                control.check()
                control.update(name)

        def checkpoint(name, since, **values):
            run["trace"].append(
                dict(stage=name, elapsed_ms=round((time.monotonic() - since) * 1000), **values)
            )

        recording = model_calls.install(run["model_calls"])
        try:
            boundary("readiness")
            if not self.ready():
                raise PipelineError("QA_NOT_READY")
            self.store.save(run)  # If evidence cannot be recorded, do not generate.
            if "conversation" in run:
                from kb_agent.qa.conversation_context import ConversationContext

                control.memory = ConversationContext.capture(
                    self, run["conversation"], run["question"], guard=control.check
                )
                run["memory"] = control.memory.value()
                run["memory_context"] = dict(control.memory.report)
                if strategy == "agent" and control.memory.data["earlier_run_ids"]:
                    from kb_agent.qa.summary_generation import prepare_summary

                    boundary("memory_summary")
                    prepare_summary(self, control, run)
                    self.store.save(run)  # No further model work without a durable receipt.
            boundary("retrieval")
            tick = time.monotonic()
            with log.step("retrieval"):
                if control is not None and getattr(control._network, "session", None) is not None:
                    from kb_agent.qa.mixed_run import MixedRun

                    if (
                        strategy != "agent"
                        or self.corpus != "library"
                        or self.network is None
                        or tools is not None  # #92: profiles cover the local agent only
                    ):
                        raise PipelineError("QA_STRATEGY_INVALID")
                    mixed = MixedRun(self, control)
                    value = mixed.retrieve(run["question"], run)
                    if mixed.seal is not None:
                        snapshot = value
                        evidence = {e["evidence_id"]: e for e in value["evidence"]}
                    else:
                        snapshot, evidence = freeze_retrieval(value)
                else:
                    snapshot, evidence = freeze_retrieval(
                        self._retrieve(run["question"], run, strategy, control, tools)
                    )
            if control is not None:
                control.check()
                ready = getattr(control, "evidence_ready", None)
                if callable(ready):
                    # #96: the frozen evidence's places, shown while the answer is written.
                    ready(evidence_preview(snapshot["catalog"]))
            run["snapshot_id"] = snapshot["snapshot_id"]
            if all(isinstance(item, Evidence) for item in evidence.values()):
                # The sent catalog lacks chunk IDs and whole-record hashes; keep them per
                # segment so every sent S line can be described later, cited or not.
                run["evidence_refs"] = {
                    evidence_id: dict(
                        chunk_id=item.chunk_id,
                        scope=item.scope,
                        record_text_sha256=item.source.record_text_sha256,
                    )
                    for evidence_id, item in evidence.items()
                }
            self._bind_retrieval(run, snapshot, mixed)
            if mixed is not None:
                if mixed.seal is None:
                    snapshot = mixed.fallback(snapshot)
                run["mixed_evidence"] = mixed.seal.value()
            catalog = snapshot["catalog"]
            checkpoint(
                stage, tick, evidence_ids=list(evidence), catalog_sha256=catalog_digest(catalog)
            )
            # Final evidence IDs are assigned after optional reranking, never before.
            run["sent_catalog"] = deepcopy(catalog)
            if not catalog:
                answer = dict(
                    status="insufficient",
                    claims=[],
                    missing_info=["没有可用证据。"],
                    reference_check="not_applicable",
                    semantic_review="pending",
                )
                run["sent_catalog"] = []
            else:
                boundary("payload")
                with log.step("payload"):
                    memory = getattr(control, "memory", None)
                    selected_memory = None
                    max_tokens = self.settings.max_output_tokens
                    if control is not None and hasattr(self.gateway, "measure_bounded"):
                        # #15: a mixed request with web evidence is fitted the same way.
                        catalog, max_tokens = self._fit_evidence(
                            run, catalog, control, memory, checkpoint, mixed=mixed
                        )
                    omitted = run.get("evidence_fit", {}).get("omitted", [])
                    if memory is not None:

                        def candidate(context):
                            return (
                                self._mixed_request(mixed, run, max_tokens, omitted, context)
                                if mixed is not None
                                else self._local_request(run, catalog, max_tokens, context)
                            )

                        selected_memory, payload = memory.fit(
                            candidate,
                            token_limit=self.settings.context_tokens,
                            deadline=control.deadline,
                            cancelled=control.cancelled,
                            final=True,
                        )
                        run["memory"] = memory.value()
                        run["memory_context"] = dict(memory.report)
                        if mixed is not None:
                            frozen = self._mixed_request(
                                mixed, run, max_tokens, omitted, selected_memory, bind=True
                            )
                            if frozen != payload:
                                raise QAError("会话请求与冻结内容不一致")
                    else:
                        payload = (
                            self._mixed_request(mixed, run, max_tokens, omitted, bind=True)
                            if mixed is not None
                            else self._local_request(run, catalog, max_tokens)
                        )
                run["sent_payload"] = deepcopy(payload)
                self.store.save(run)
                boundary("generation")
                tick = time.monotonic()
                if self.library_access is not None:
                    self.library_access.current(run["corpus_id"])
                sent_ids = [entry["id"] for entry in catalog] if mixed is None else None
                with (
                    log.step("generation"),
                    model_calls.model_call(
                        "generation", self.settings, evidence_ids=sent_ids
                    ) as call,
                ):
                    if control is None:
                        response, metadata = self.gateway.complete_with_metadata(deepcopy(payload))
                    else:
                        response, metadata = self.gateway.complete_bounded(
                            deepcopy(payload),
                            token_limit=self.settings.context_tokens,
                            deadline=control.deadline,
                            cancelled=control.cancelled,
                            observer=control.observe_model,
                        )
                    model_calls.finish(call, response, metadata)
                if control is not None:
                    control.check()
                run["raw_response"] = response
                # Provider measurements and conservative estimates must not be
                # mixed. Only exact local-tokenizer counts can be compared.
                if (
                    metadata.get("input_tokens_source", "server_tokenizer") == "server_tokenizer"
                    and metadata.get("usage_source") == "provider"
                ):
                    metadata["token_count_matches"] = (
                        metadata["input_tokens"] == metadata["usage_prompt_tokens"]
                    )
                run["model_call"] = metadata
                checkpoint(stage, tick, **metadata)
                self.store.save(run)  # Preserve truncation/invalid answers before validation.
                if memory is not None:
                    memory.check()
                boundary("citation")
                with log.step("citation"):
                    answer = (
                        mixed.seal.resolve_answer(response, run["sent_payload"])
                        if mixed is not None
                        else resolve_answer(
                            response,
                            run["sent_catalog"],
                            run["sent_payload"],
                            **(
                                {"_payload_builder": lambda *args: payload}
                                if selected_memory is not None
                                else {}
                            ),
                        )
                    )
                if (
                    self.corpus == "library"
                    and self.settings.retrieval_profile != "legacy-small"
                    and check_claims
                ):
                    from kb_agent.qa.support_generation import check_support

                    def support_guard():
                        if control is not None:
                            control.check()
                        self.library_access.current(run["corpus_id"])
                        if memory is not None:
                            memory.check()
                        if mixed is not None:
                            mixed.seal._check()

                    answer = check_support(self, control, run, answer, guard=support_guard)
                omitted = run.get("evidence_fit", {}).get("omitted", [])
                if omitted:
                    answer["omitted_evidence"] = len(omitted)
                if mixed is None:
                    self._mark_and_cite(identifier, run, answer, evidence)
            if mixed is not None:
                from kb_agent.qa.mixed_access import _project_answer

                answer, run["citations"] = _project_answer(
                    identifier, mixed.seal.value(), answer, process=run.get("agent_process", [])
                )
            if self.library_access is not None:
                self.library_access.current(run["corpus_id"])
            if mixed is not None:
                mixed.finish(run)
            if getattr(control, "memory", None) is not None:
                control.memory.check()
            self._capture_network_usage(run, control)
            if control is not None:
                control.close_network()
                control.begin_commit()
            # A supported answer that names what it lacks answered only
            # part of the question. The status stays (the claims are cited and checked); the
            # answer says so, for the page and the evaluation. Recorded on new runs only, so
            # an old run reads back, and scores, as it did.
            if answer.get("status") == "supported" and answer.get("missing_info"):
                answer["partial"] = True
            run.update(
                state="completed",
                answer=answer,
                elapsed_ms=round((time.monotonic() - started) * 1000),
            )
            self.store.save(run)
            if "conversation" in run:
                self.conversations.record_locked(run["conversation"], identifier)
            return dict(request_id=identifier, snapshot_id=run["snapshot_id"], **answer)
        except Exception as exc:
            if mixed is not None:
                try:
                    mixed.close()
                except Exception:
                    self.cleanup_uncertain = True
            if control is not None:
                try:
                    control.close_network()
                except PipelineError:
                    self.cleanup_uncertain = True
            if control is not None and getattr(self.worker, "cleanup_uncertain", False):
                self.cleanup_uncertain = True
            # #22 step 0f: an interrupted model request no longer holds the activity lease.
            # The lease protected a local model the app itself ran; the model service is now
            # external (a cloud API or a user-run llama-server), so a request it may still be
            # computing cannot corrupt anything here. model_uncertain stays False and only a
            # local cleanup failure still asks for a restart.
            code = self._error_code(exc, stage)
            if control is not None:
                run["interruption_code"] = code
                if control.cancelled():
                    code = "QA_CANCELLED"
                elif time.monotonic() >= control.deadline:
                    code = "QA_TIMEOUT"
                if self.cleanup_uncertain:
                    code = "QA_CLEANUP_FAILED"
            tracing.fail(run_span, code)  # the code the caller sees, after the remaps
            run.update(
                state="cancelled" if code == "QA_CANCELLED" else "failed",
                failed_stage=stage,
                error_code=code,
                elapsed_ms=round((time.monotonic() - started) * 1000),
            )
            self._capture_network_usage(run, control)
            try:
                self.store.save(run)
            except RunStoreError:
                code = "RUN_STORAGE_FAILED"
            raise PipelineError(code, identifier) from None
        finally:
            trace_scope.__exit__(None, None, None)
            model_calls.reset(recording)
            if control is not None:
                control.release_network()
            if not self.recovery_required:
                self._busy.release()

    def _new_run(self, identifier, question, strategy):
        """The run record a request starts from: question, strategy and retrieval options."""
        return dict(
            request_id=identifier,
            created_at=datetime.now(UTC).isoformat(),
            corpus=self.corpus,
            question=question.strip(),
            strategy="dense+qwen-rerank"
            if self.settings.retrieval_profile != "legacy-small" and self.settings.rerank_enabled
            else "dense",
            top_k=5,
            candidate_k=20 if self.settings.retrieval_profile != "legacy-small" else 5,
            # The embedding device is in the index fingerprint; the reranker's is here (#75).
            rerank_device=getattr(self.settings, "reranker_device", "cpu")
            if self.settings.retrieval_profile != "legacy-small" and self.settings.rerank_enabled
            else None,
            dense_search=getattr(self.settings, "dense_search", "approximate")
            if self.settings.retrieval_profile != "legacy-small"
            else None,
            keyword_fusion=getattr(self.settings, "keyword_fusion", "off")
            if self.settings.retrieval_profile != "legacy-small"
            else None,
            query_case=getattr(self.settings, "query_case", "as_typed")
            if self.settings.retrieval_profile != "legacy-small"
            else None,
            query_split=getattr(self.settings, "query_split", "off")
            if self.settings.retrieval_profile != "legacy-small"
            else None,
            retrieval_filter=getattr(self.settings, "retrieval_filter", "off")
            if self.settings.retrieval_profile != "legacy-small"
            else None,
            query_rewrite=getattr(self.settings, "query_rewrite", "off")
            if self.settings.retrieval_profile != "legacy-small"
            else None,
            embedding_model=self.settings.embedding_model
            if self.settings.retrieval_profile != "legacy-small"
            else "bge-small-zh-v1.5",
            state="started",
            qa_mode=strategy,
            trace=[],
            citations={},
            model_calls=[],
        )

    def _bind_retrieval(self, run, snapshot, mixed):
        """Check the retrieval receipt against the settings and strategy, then record it."""
        if ("corpus_id" in snapshot) != (self.corpus == "library"):
            raise RetrievalFailure()
        if self.corpus == "library":
            run["corpus_id"] = snapshot["corpus_id"]
            self.library_access.current(run["corpus_id"])
        selected_by_agent = run["strategy"] == "readonly-agent-v1"
        if ("agent_retrieval" in snapshot) != selected_by_agent:
            raise RetrievalFailure()
        if ("retrieval" in snapshot) != (
            self.settings.retrieval_profile != "legacy-small"
            and not selected_by_agent
            and not (mixed is not None and mixed.seal is not None)
        ):
            raise RetrievalFailure()
        if selected_by_agent:
            info = snapshot["agent_retrieval"]
            if (
                type(info) is not dict
                or set(info) != {"index", "status", "selected_count"}
                or info["index"]
                != model_fingerprint(self.settings, query_prompt(self.settings.embedding_model))
                or info["status"] not in {"sufficient", "insufficient"}
                or type(info["selected_count"]) is not int
                or not 0 <= info["selected_count"] <= 5
                or info["selected_count"]
                != len({r["parent_evidence_id"] for r in snapshot["catalog"]})
                or (info["status"] == "sufficient") != bool(info["selected_count"])
            ):
                raise RetrievalFailure()
            run["agent_retrieval"] = info
        if "retrieval" in snapshot:
            info = snapshot["retrieval"]
            if (
                type(info) is not dict
                or set(info)
                != {
                    "index",
                    "candidate_count",
                    "selected_count",
                    "retrieval_ms",
                    "rerank_ms",
                    "rerank_enabled",
                }
                or info["index"]
                != model_fingerprint(self.settings, query_prompt(self.settings.embedding_model))
                or type(info["rerank_enabled"]) is not bool
                or info["rerank_enabled"] != self.settings.rerank_enabled
                or any(type(info[k]) is not int for k in ("candidate_count", "selected_count"))
                or not 0 <= info["selected_count"] <= min(5, info["candidate_count"])
                # A question split by company (#38) also holds each company's candidates.
                or not 0
                <= info["candidate_count"]
                <= candidate_limit(
                    20,
                    getattr(self.settings, "query_split", "off") == "companies",
                )
                or info["selected_count"]
                != len({row["parent_evidence_id"] for row in snapshot["catalog"]})
                or any(
                    type(info[k]) not in (int, float) or not math.isfinite(info[k]) or info[k] < 0
                    for k in ("retrieval_ms", "rerank_ms")
                )
            ):
                raise RetrievalFailure()
            run["retrieval"] = info

    @staticmethod
    def _mark_and_cite(identifier, run, answer, evidence):
        """Mark figures on a resolved local answer's claims (#29, #86) and attach citations."""
        from kb_agent.grounding.number_check import mark_mismatches, mark_unsupported

        # #29 (A7): a figure the cited text does not give is listed on its claim for the
        # reader to check; the claim is kept and nothing is resent. #86: a figure the
        # program calculated from cited evidence is not "unsupported"; the claim shows the
        # calculation's formula instead.
        sent_calculations = json.loads(run["sent_payload"]["messages"][1]["content"]).get(
            "calculations"
        )
        mark_unsupported(answer["claims"], calculated=sent_calculations)
        # #29 steps 3-5: a cited figure in another unit, of another period or of the other
        # statement (合并/母公司) is listed the same way.
        mark_mismatches(answer["claims"])
        for claim in answer["claims"]:
            projected = []
            for evidence_id in claim["evidence_ids"]:
                item = evidence[evidence_id]
                citation = dict(
                    request_id=identifier,
                    snapshot_id=run["snapshot_id"],
                    evidence_id=evidence_id,
                    supporting_quote=item.text,
                    source=asdict(item.source),
                    scope=item.scope,
                    parent_text_sha256=item.parent_text_sha256,
                    start=item.start,
                    end=item.end,
                    equivalent_sources=[asdict(s) for s in item.equivalent_sources],
                    quote_origin="program_resolved_from_sent_evidence",
                    semantic_review="pending",
                )
                run["citations"][evidence_id] = citation
                projected.append(citation)
            claim["citations"] = projected

    @staticmethod
    def _error_code(exc, stage):
        """The public error code of a failed request, before cancellation and timeout."""
        if isinstance(
            exc,
            (
                PipelineError,
                GatewayError,
                RetrievalFailure,
                LibraryQueryError,
                AgentError,
                ConversationError,
            ),
        ):
            code = exc.code
        elif getattr(exc, "code", None) in KNOWN_ERRORS:
            code = exc.code
        elif isinstance(exc, RunStoreError):
            code = "RUN_STORAGE_FAILED"
        elif isinstance(exc, QAError):
            code = "ANSWER_INVALID" if stage == "citation" else "QA_FAILED"
        else:
            code = "QA_FAILED"
        return code

    @staticmethod
    def _capture_network_usage(run, control):
        session = getattr(control, "network_session", None)
        if session is not None:
            run["network_usage"] = session.usage_receipt()

    def network_usage(self, identifier):
        from kb_agent.network.usage import usage_receipt

        run = self.store.load(identifier)  # Includes durable deletion tombstones.
        if "network_usage" not in run:
            return dict(recorded=False, receipt=None)
        try:
            return dict(recorded=True, receipt=usage_receipt(run["network_usage"]))
        except (ValueError, TypeError, KeyError):
            raise RunStoreError("RUN_NOT_FOUND") from None

    @property
    def _instruction_marks(self):
        """#9: whether answer requests mark evidence written as orders to the model."""
        return getattr(self.settings, "instruction_marks", "off") == "on"

    def _local_request(self, run, catalog, max_tokens, memory=None):
        """The local answer request, with the configured citation limit, the agent's
        calculations (#86) and the injection marks (#9); every build site sends this one."""
        return build_payload(
            run["question"],
            catalog,
            self.settings.model_alias,
            max_tokens,
            memory=memory,
            evidence_limit=getattr(self.settings, "answer_evidence_limit", 5),
            calculations=calculation_entries(run.get("calculations"), catalog),
            instruction_marks=self._instruction_marks,
        )

    def _mixed_request(self, mixed, run, max_tokens, omitted, memory=None, *, bind=False):
        """The mixed request through its seal: a preview to measure, or ``bind`` to freeze
        the seal's one request receipt (#15 omissions, #9 marks)."""
        build = mixed.seal.build_payload if bind else mixed.seal.preview_payload
        return build(
            run["question"],
            self.settings.model_alias,
            max_tokens,
            memory=memory,
            omitted=omitted,
            instruction_marks=self._instruction_marks,
        )

    def _fit_evidence(self, run, catalog, control, memory, checkpoint, mixed=None):
        """Shrink the output reservation, then drop lowest-ranked evidence, before sending.

        A mixed request (#15) is measured through its seal, which rebuilds the sealed web
        and local items without the dropped tail; the web quota is a maximum, so it holds.
        """
        from kb_agent.qa.evidence_fit import fit_final, parents

        tick = time.monotonic()
        configured = self.settings.max_output_tokens

        def measure(trial, max_tokens):
            def build(context=None):
                if mixed is not None:
                    kept = set(parents(trial))
                    omitted = [p for p in parents(catalog) if p not in kept]
                    return self._mixed_request(mixed, run, max_tokens, omitted, context)
                return self._local_request(run, trial, max_tokens, context)

            if memory is not None:
                # Optional history is dropped first, inside the conversation's own fit.
                _, payload = memory.fit(
                    build,
                    token_limit=self.settings.context_tokens,
                    deadline=control.deadline,
                    cancelled=control.cancelled,
                )
            else:
                payload = build()
            return self.gateway.measure_bounded(
                payload,
                token_limit=self.settings.context_tokens,
                deadline=control.deadline,
                cancelled=control.cancelled,
            )

        fitted, max_tokens, omitted = fit_final(catalog, configured, measure)
        if omitted or max_tokens != configured:
            run["evidence_fit"] = dict(
                version=1,
                configured_output_tokens=configured,
                output_tokens=max_tokens,
                omitted=omitted,
            )
            run["sent_catalog"] = deepcopy(fitted)
            checkpoint(
                "evidence_fit", tick, omitted_evidence=len(omitted), output_budget=max_tokens
            )
        return fitted, max_tokens

    def result(self, identifier):
        run = self.store.load(identifier)
        view = self._historical_access(run)
        if run.get("state") != "completed":
            raise RunStoreError("RUN_NOT_FOUND")
        answer = deepcopy(view.answer if view is not None else run["answer"])
        if view is not None:
            self._recheck_history(view)
        self._memory_access(run)
        return dict(request_id=identifier, snapshot_id=run["snapshot_id"], **answer)

    def citation(self, identifier, evidence_id):
        run = self.store.load(identifier)
        view = self._historical_access(run)
        if run.get("state") != "completed" or evidence_id not in run.get("citations", {}):
            raise RunStoreError("RUN_NOT_FOUND")
        result = deepcopy((view.citations if view is not None else run["citations"])[evidence_id])
        if run.get("corpus") == "library":
            from kb_agent.qa.library_access import LibraryAccess

            try:
                result["review_required"] = (
                    self.library_access or LibraryAccess(self.settings)
                ).needs_review(view.local_run if view is not None else run)
            except Exception:
                raise PipelineError("LIBRARY_ACCESS_BLOCKED") from None
        if view is not None:
            self._recheck_history(view)
        self._memory_access(run)
        from kb_agent.qa.citation_context import saved_citation_context

        result["context"] = saved_citation_context(run, result)
        return result

    def trace(self, identifier):
        run = self.store.load(identifier)
        view = self._historical_access(run)
        result = {
            k: run[k]
            for k in (
                "request_id",
                "snapshot_id",
                "corpus",
                "corpus_id",
                "strategy",
                "top_k",
                "candidate_k",
                "embedding_model",
                "retrieval",
                "agent_retrieval",
                "agent",
                "qa_mode",
                "created_at",
                "state",
                "trace",
                "elapsed_ms",
                "error_code",
                "interruption_code",
                "failed_stage",
                "model_call",
                "memory_context",
                "evidence_fit",
            )
            if k in run
        }
        if view is not None:
            self._recheck_history(view)
        self._memory_access(run)
        return result

    def process(self, identifier):
        from kb_agent.qa.process import process_view

        run = self.store.load(identifier)
        if run.get("state") not in {"completed", "failed", "cancelled"}:
            raise RunStoreError("RUN_NOT_FOUND")
        if requires_mixed_access(run):
            history = self._historical_access(run)
            if "network_process" not in run:
                raise PipelineError("WEB_PROCESS_UNAVAILABLE")
            try:
                # Revalidate all observed URLs/pages and the entire original library.
                history.library_access.current(run.get("corpus_id"))
                self.network.read_process(run, history.reader)
                view = process_view(run, mixed=True)
                self.network.read_process(run, history.reader)
                history.library_access.current(run.get("corpus_id"))
                history.check()
                self._memory_access(run)
                return view
            except (LibraryQueryError, WebError) as exc:
                raise PipelineError(exc.code) from None
            except Exception:
                raise PipelineError("WEB_ACCESS_BLOCKED") from None
        # Search previews and discarded reads can mention unselected sources.
        # The historical citation check alone cannot authorize that content.
        # Conservatively require the ENTIRE original published corpus to remain
        # current, including live path/archive policy checks, before projection.
        access = None
        if run.get("corpus") == "library":
            from kb_agent.qa.library_access import LibraryAccess

            try:
                access = self.library_access or LibraryAccess(self.settings)
                access.current(run.get("corpus_id"))
            except LibraryQueryError as exc:
                raise PipelineError(exc.code) from None
        view = process_view(run)
        if access is not None:
            try:
                access.current(run.get("corpus_id"))
            except LibraryQueryError as exc:
                raise PipelineError(exc.code) from None
        self._memory_access(run)
        return view

    @staticmethod
    def _recheck_history(view):
        try:
            view.check()
        except (LibraryQueryError, WebError) as exc:
            raise PipelineError(exc.code) from None

    def _memory_access(self, run):
        if "memory" not in run:
            return None
        from kb_agent.qa.conversation_context import ContextReader

        try:
            return ContextReader(self).context(run)
        except ConversationError as exc:
            raise PipelineError(exc.code) from None

    def _historical_access(self, run):
        memory = self._memory_access(run)
        view = self._raw_historical_access(run, memory=memory)
        if (
            ("memory" in run or "support_check" in run)
            and run.get("state") == "completed"
            and view is None
        ):
            from kb_agent.qa.conversation_context import ContextReader

            try:
                ContextReader._local_answer(run, memory)
            except Exception:
                raise PipelineError(
                    "CONVERSATION_CONTEXT_UNAVAILABLE" if "memory" in run else "ANSWER_INVALID"
                ) from None
        self._memory_access(run)
        return view

    def _raw_historical_access(self, run, *, memory=None):
        from kb_agent.qa.library_access import LibraryAccess

        try:
            access = self.library_access or LibraryAccess(self.settings)
            if requires_mixed_access(run):
                access.historical(
                    dict(corpus="library", request_id=run.get("request_id"), sent_catalog=[])
                )
                return validate_history(run, self.network, access, memory=memory)
            if run.get("corpus") == "library":
                access.historical(run)
        except (LibraryQueryError, WebError) as exc:
            raise PipelineError(exc.code) from None
        return None
