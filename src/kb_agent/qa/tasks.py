"""One owned question task, bounded metadata history and server-side cancellation."""

import hashlib
import threading
import time
from collections import OrderedDict
from uuid import uuid4

from kb_agent.agents.loop import RECOVERABLE
from kb_agent.agents.registry import ACTIONS
from kb_agent.network.control import WebError
from kb_agent.qa.conversations import ConversationError
from kb_agent.qa.pipeline import PipelineError
from kb_agent.storage.qa_runs import RunStoreError

TERMINAL = {"completed", "cancelled", "failed"}
STAGES = {
    "queued",
    "readiness",
    "retrieval",
    "agent_plan",
    "memory_summary",
    "agent_tool",
    "agent_fallback",
    "payload",
    "generation",
    "citation",
    "saving",
    "finished",
}
TOOLS = set(ACTIONS)  # #92: every model action, local and network, from the registry


class RequestControl:
    def __init__(self, strategy, *, seconds=600):
        self.identifier, self.strategy = uuid4().hex, strategy
        self.started = time.monotonic()
        self.deadline = self.started + seconds
        self._stop, self._lock = threading.Event(), threading.Lock()
        self.state, self.stage = "queued", "queued"
        self.step, self.tool, self.error_code = 0, None, None
        self._committing, self._model_in_flight = False, False
        self._elapsed_ms = None
        self._network = None
        self._network_lock = threading.Lock()
        self.network_uncertain = False
        self.conversation = None
        self.memory = None
        self.planning_budget = None
        self.summary_attempted = False
        self.evidence = None

    def evidence_ready(self, items):
        """#96: where the answer will look, shown while it is written (not yet evidence)."""
        with self._lock:
            self.evidence = [dict(item) for item in items][:32]

    def attach_network(self, lease):
        with self._network_lock:
            if self._network is not None:
                raise PipelineError("QA_FAILED", self.identifier)
            self._network = lease

    @property
    def network_session(self):
        return self._network.session if self._network is not None else None

    def close_network(self):
        with self._network_lock:
            if self.network_uncertain:
                raise PipelineError("QA_CLEANUP_FAILED", self.identifier)
            if self._network is not None:
                try:
                    self._network.close()
                except Exception:
                    self.network_uncertain = True
                    raise PipelineError("QA_CLEANUP_FAILED", self.identifier) from None

    def release_network(self):
        if self._network is not None:
            self._network.release()

    def cancelled(self):
        return self._stop.is_set()

    def check(self):
        if self.cancelled():
            raise PipelineError("QA_CANCELLED", self.identifier)
        if time.monotonic() >= self.deadline:
            raise PipelineError("QA_TIMEOUT", self.identifier)

    def update(self, stage, *, step=0, tool=None, reason=None):
        # ``reason`` comes only with agent_fallback: the recoverable planning stop behind it.
        if (
            stage not in STAGES
            or type(step) is not int
            or not 0 <= step <= 16
            or tool not in (None, *TOOLS)
            or reason is not None
            and (stage != "agent_fallback" or type(reason) is not str or reason not in RECOVERABLE)
        ):
            raise PipelineError("QA_FAILED", self.identifier)
        with self._lock:
            self.stage, self.step, self.tool = stage, step, tool
            if self.state == "queued":
                self.state = "running"

    def observe_model(self, in_flight):
        with self._lock:
            self._model_in_flight = in_flight

    @property
    def model_uncertain(self):
        with self._lock:
            return self._model_in_flight

    def cancel(self):
        with self._lock:
            if self.state not in TERMINAL and not self._committing:
                self._stop.set()
                self.state = "cancelling"

    def begin_commit(self):
        claim = getattr(self._network, "begin_commit", None)
        if callable(claim):
            claim()
        else:
            self._claim_commit()

    def _claim_commit(self):
        # Claim the terminal decision under a short lock; disk I/O happens
        # outside it. A cancel after this point cannot revoke a saved answer.
        with self._lock:
            self.check()
            self._committing = True
            self.stage = "saving"

    def finish(self, code=None):
        with self._lock:
            self.error_code = code
            self.state = (
                "completed" if code is None else "cancelled" if code == "QA_CANCELLED" else "failed"
            )
            self.stage, self.tool = "finished", None
            self._elapsed_ms = round((time.monotonic() - self.started) * 1000)

    def view(self):
        with self._lock:
            return dict(
                task_id=self.identifier,
                request_id=self.identifier,
                strategy=self.strategy,
                state=self.state,
                stage=self.stage,
                step=self.step,
                tool=self.tool,
                elapsed_ms=(
                    self._elapsed_ms
                    if self._elapsed_ms is not None
                    else round((time.monotonic() - self.started) * 1000)
                ),
                cancel_requested=self.cancelled(),
                error_code=self.error_code,
                evidence=list(self.evidence or []),
            )


class QuestionTasks:
    def __init__(self, pipeline, *, network=None):
        self.pipeline = pipeline
        self.network = network
        self._lock, self._records = threading.Lock(), OrderedDict()
        self._active, self._closed = None, False

    def submit(self, question, strategy, *, network=None, conversation_id=None):
        if conversation_id is not None and (
            self.pipeline.conversations is None or not self.pipeline.conversations.supported
        ):
            raise ConversationError("CONVERSATION_UNAVAILABLE")
        if conversation_id is not None:
            self.pipeline.conversations.check(conversation_id)
        if network is not None and (
            self.network is None
            or not self.pipeline.network_supported
            or self.network is not self.pipeline.network
        ):
            # Reject before QA clock, gate, credentials or child creation.
            raise WebError("WEB_QA_UNAVAILABLE")
        if type(question) is not str or not 1 <= len(question.strip()) <= 1000:
            raise PipelineError("QUESTION_INVALID")
        if getattr(getattr(self.pipeline, "settings", None), "scope_guard", "on") == "on":
            from kb_agent.qa.scope import out_of_scope

            # Refused at submission, so the page answers at once (the pipeline checks too).
            if out_of_scope(question) is not None:
                raise PipelineError("QUESTION_OUT_OF_SCOPE")
        self.pipeline.validate_strategy(strategy)
        if network is not None:
            if strategy != "agent":
                raise PipelineError("QA_STRATEGY_INVALID")
            return self.network.submit(
                **network,
                submit=lambda batch: self._submit(
                    question, strategy, batch=batch, conversation_id=conversation_id
                ),
            )
        return self._submit(question, strategy, conversation_id=conversation_id)

    def _submit(self, question, strategy, *, batch=None, conversation_id=None):
        with self._lock:
            if (
                self._closed
                or self._active is not None
                or not self.pipeline._busy.acquire(blocking=False)
            ):
                raise PipelineError("QA_BUSY")
            control = RequestControl(strategy)
            # Bind recovery to the saved request without keeping its text in task metadata.
            control._question_sha256 = hashlib.sha256(question.strip().encode("utf-8")).hexdigest()
            status = getattr(getattr(self.pipeline, "worker", None), "library_status", None)
            control._question_corpus_id = status.get("corpus_id") if type(status) is dict else None
            try:
                if conversation_id is not None:
                    control.conversation = self.pipeline.conversations.capture_locked(
                        conversation_id
                    )
                if batch is not None:
                    self.network.attach(batch, control)
                thread = threading.Thread(target=self._run, args=(question, control), daemon=True)
                self._records[control.identifier] = control
                self._active = (control, thread)
                while len(self._records) > 32:
                    self._records.popitem(last=False)
                thread.start()
            except Exception as exc:
                self._records.pop(control.identifier, None)
                self._active = None
                try:
                    control.close_network()
                except PipelineError:
                    self.pipeline.cleanup_uncertain = True
                control.release_network()
                if not self.pipeline.recovery_required:
                    self.pipeline._busy.release()
                if isinstance(exc, ConversationError):
                    raise
                raise PipelineError("QA_FAILED") from None
            return control.view()

    def _run(self, question, control):
        code = None
        try:
            self.pipeline.answer(
                question, strategy=control.strategy, control=control, _reserved=True
            )
        except PipelineError as exc:
            code = exc.code
        except Exception:
            code = "QA_FAILED"
        finally:
            control.finish(code)
            with self._lock:
                self._active = None

    def _get(self, identifier):
        with self._lock:
            control = self._records.get(identifier)
            if control is None:
                raise RunStoreError("RUN_NOT_FOUND")
            return control

    def read(self, identifier, *, result=True):
        view = self._get(identifier).view()
        view["requires_restart"] = self.pipeline.recovery_required
        if result and view["state"] == "completed":
            if not self.pipeline._busy.acquire(blocking=False):
                raise PipelineError("QA_BUSY")
            try:
                view["result"] = self.pipeline.result(identifier)
            finally:
                self.pipeline._busy.release()
        return view

    def latest(self):
        """Discover only this process's registered task; never scan/revive historical runs."""
        with self._lock:
            control = (
                self._active[0] if self._active else next(reversed(self._records.values()), None)
            )
        return self.read(control.identifier, result=False) if control is not None else None

    def question(self, identifier):
        """Content-bearing recovery read, separate from the question-free task contract."""
        from kb_agent.storage.database import StorageError
        from kb_agent.storage.import_jobs import import_lock

        # Share the mutation lock, not the activity gate held by the running question.
        # A cleared conversation may retain its independent run without a tombstone.
        try:
            with import_lock(self.pipeline.settings.data_dir):
                return self._question_locked(identifier)
        except StorageError as exc:
            if exc.code == "IMPORT_BUSY":
                raise PipelineError("QA_BUSY", identifier) from None
            raise RunStoreError("RUN_NOT_FOUND") from None

    def _question_locked(self, identifier):
        from kb_agent.storage.conversations import ConversationStore
        from kb_agent.storage.database import StorageError

        control = self._get(identifier)
        try:
            run = self.pipeline.store.load(identifier)
        except RunStoreError as exc:
            if str(exc) != "RUN_NOT_FOUND":
                raise
            return dict(task_id=identifier, ready=False, question=None, conversation_id=None)
        question = run.get("question")
        if (
            run.get("request_id") != identifier
            or run.get("corpus") != self.pipeline.corpus
            or run.get("qa_mode") != control.strategy
            or type(question) is not str
            or not 1 <= len(question.strip()) <= 1000
            or hashlib.sha256(question.encode("utf-8")).hexdigest() != control._question_sha256
            or run.get("conversation") != control.conversation
        ):
            raise RunStoreError("RUN_NOT_FOUND")
        binding = control.conversation
        if binding is not None:
            try:
                with ConversationStore(self.pipeline.settings.data_dir) as store:
                    current = store.get(binding["conversation_id"])
                if current["generation"] != binding["generation"]:
                    raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE")
            except StorageError:
                raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE") from None
        if self.pipeline.corpus == "library":
            from kb_agent.retrieval.library import LibraryQueryError

            corpus_id = run.get("corpus_id") or control._question_corpus_id
            try:
                if not corpus_id or corpus_id != control._question_corpus_id:
                    raise LibraryQueryError("LIBRARY_ACCESS_BLOCKED")
                self.pipeline.library_access.current(corpus_id)
                self.pipeline.library_access.historical(run)
            except LibraryQueryError as exc:
                raise PipelineError(exc.code, identifier) from None
        if self.pipeline.store.is_deleted(identifier):
            raise RunStoreError("RUN_DELETED")
        return dict(
            task_id=identifier,
            ready=True,
            question=question,
            conversation_id=binding["conversation_id"] if binding else None,
        )

    def cancel(self, identifier):
        self._get(identifier).cancel()
        return self.read(identifier, result=False)

    def stop(self):
        with self._lock:
            self._closed = True
            active = self._active
        if active is not None:
            active[0].cancel()

    def close(self):
        self.stop()
        with self._lock:
            active = self._active
        if active is not None:
            active[1].join(timeout=10)
            if active[1].is_alive():
                self.pipeline.cleanup_uncertain = True
                raise PipelineError("QA_CLEANUP_FAILED")
