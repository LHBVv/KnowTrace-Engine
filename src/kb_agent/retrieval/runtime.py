"""Own a shared retriever and request-scoped tools in the serving process."""

import json
import math
import threading
import time
from dataclasses import asdict

from kb_agent.agents.tools import ACTION, TOOL_ERRORS, ToolError
from kb_agent.retrieval.checkpoints import checkpoints
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.library import LIBRARY_ERRORS, LibraryQueryError


class RetrievalFailure(ValueError):
    """Public, content-free failures at the serving retrieval boundary."""

    def __init__(self, code="RETRIEVAL_FAILED"):
        if code not in {
            "RETRIEVAL_FAILED",
            "RETRIEVAL_TIMEOUT",
            "RETRIEVAL_NOT_READY",
            "RETRIEVAL_CANCELLED",
            "QUESTION_TOO_LONG",
            *LIBRARY_ERRORS,
            *TOOL_ERRORS,
        }:
            raise ValueError("Invalid retrieval code")
        self.code = code
        super().__init__(code)


def _failure(exc):
    if isinstance(exc, (RetrievalFailure, LibraryQueryError, ToolError)):
        return RetrievalFailure(exc.code)
    if isinstance(exc, RetrievalError) and exc.code == "QUESTION_TOO_LONG":
        return RetrievalFailure(exc.code)
    return RetrievalFailure()


def fixed_snapshot(retriever, result, *, modern, library):
    return dict(
        snapshot_id=result.snapshot_id,
        catalog=result.catalog(),
        evidence=[
            {**asdict(item), "equivalent_sources": [asdict(s) for s in item.equivalent_sources]}
            for item in result.evidence
        ],
        **({"corpus_id": retriever.status["corpus_id"]} if library else {}),
        **({"retrieval": {"index": retriever.fingerprint, **result.metrics}} if modern else {}),
    )


def _backend(settings, corpus):
    # Model and vector-store imports remain lazy; constructing the API is cheap.
    if corpus == "library":
        from kb_agent.retrieval.library import LibraryRetriever

        return LibraryRetriever(settings)
    from kb_agent.retrieval.local_demo import sample_records
    from kb_agent.retrieval.service import build_memory_retriever

    return build_memory_retriever(
        sample_records(), settings=settings, desktop=settings.retrieval_profile != "legacy-small"
    )


class RetrievalRuntime:
    """Serialize index ownership without interrupting third-party model calls.

    Cancellation and deadlines are checked around calls. A running call keeps
    its index and activity reservation until it returns; pause/close fail while
    initialization, retrieval or a tool session still owns that index.
    """

    def __init__(
        self,
        settings,
        *,
        factory=None,
        corpus="builtin-synthetic-v1",
        timeout_seconds=180,
        clock=None,
    ):
        if corpus not in {"library", "builtin-synthetic-v1"}:
            raise ValueError("Unknown corpus")
        if (
            type(timeout_seconds) not in (int, float)
            or not 0 < timeout_seconds <= 600
            or not math.isfinite(timeout_seconds)
        ):
            raise ValueError("Invalid retrieval timeout")
        self.settings, self.corpus, self.timeout = settings, corpus, timeout_seconds
        self.clock = clock if clock is not None else time.monotonic
        self.factory = factory if factory is not None else lambda s: _backend(s, corpus)
        self._lock = threading.Lock()
        self._backend = None
        self._starting = self._retiring = self._closed = False
        self._cleanup_failed = False
        self._active = 0

    @property
    def library_status(self):
        with self._lock:
            value = getattr(self._backend, "status", None)
            return dict(value) if value is not None else None

    @property
    def ready(self):
        with self._lock:
            return (
                not self._closed
                and not self._cleanup_failed
                and not self._retiring
                and not self._starting
                and self._backend is not None
                and (self.corpus != "library" or self._backend.status["state"] == "ready")
            )

    @property
    def active(self):
        with self._lock:
            return self._starting or self._active > 0

    @property
    def cleanup_uncertain(self):
        with self._lock:
            return self._cleanup_failed

    def start(self):
        with self._lock:
            if self._closed or self._starting or self._backend is not None or self._retiring:
                raise RetrievalFailure("RETRIEVAL_NOT_READY")
            self._starting = True
        backend = None
        try:
            backend = self.factory(self.settings)
            with self._lock:
                self._backend = backend
            self._check(None, None)
            if self.corpus == "library":
                backend.initialize()
            with self._lock:
                if self._closed or self._retiring:
                    raise RetrievalFailure("RETRIEVAL_NOT_READY")
        except Exception as exc:
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    with self._lock:
                        self._retiring = True
                        self._cleanup_failed = True
                else:
                    with self._lock:
                        self._backend = None
            raise _failure(exc) from None
        finally:
            with self._lock:
                self._starting = False

    def _enter(self):
        with self._lock:
            if self._closed or self._retiring or self._starting or self._backend is None:
                raise RetrievalFailure("RETRIEVAL_NOT_READY")
            if self._active:
                raise RetrievalFailure("TOOL_SESSION_BUSY")
            self._active += 1
            return self._backend

    def _leave(self):
        with self._lock:
            self._active -= 1

    def _check(self, deadline, cancelled):
        if cancelled is not None:
            try:
                stopped = cancelled()
                if type(stopped) is not bool or stopped:
                    raise ValueError
            except Exception:
                raise RetrievalFailure("RETRIEVAL_CANCELLED") from None
        if deadline is not None and self.clock() >= deadline:
            raise RetrievalFailure("RETRIEVAL_TIMEOUT")
        with self._lock:
            if self._closed or self._retiring:
                raise RetrievalFailure("RETRIEVAL_NOT_READY")

    def refresh(self):
        if self.corpus != "library":
            return
        try:
            backend = self._enter()
        except RetrievalFailure:
            return
        try:
            backend.initialize()
        finally:
            self._leave()

    def _snapshot(self, backend, question, rewrite=None):
        # A rewrite (K4) is passed only when there is one, so other backends are unchanged.
        extra = {"rewrite": rewrite} if rewrite else {}
        return fixed_snapshot(
            backend,
            backend.retrieve(question, 5, strategy="dense", **extra),
            modern=self.settings.retrieval_profile != "legacy-small",
            library=self.corpus == "library",
        )

    def retrieve(self, question, *, deadline=None, cancelled=None, rewrite=None):
        return self._guarded(
            question,
            deadline,
            cancelled,
            lambda backend: self._snapshot(backend, question, rewrite),
        )

    def company_names(self, *, deadline=None, cancelled=None):
        """The library's company names (K4 query rewrite); empty for other backends."""
        return self._guarded(
            "company names",
            deadline,
            cancelled,
            lambda backend: backend.company_names() if hasattr(backend, "company_names") else [],
        )

    def search(self, question, *, top_k=5, deadline=None, cancelled=None):
        """Ranked hits for a caller that wants chunks, not a frozen answer snapshot.

        ``top_k`` may exceed the fixed pipeline's five; the backend rejects values
        above its candidate pool. The result is the backend's RetrievalResult.
        """
        if type(top_k) is not int or isinstance(top_k, bool) or top_k < 1:
            raise RetrievalFailure()
        return self._guarded(
            question,
            deadline,
            cancelled,
            lambda backend: backend.retrieve(question, top_k, strategy="dense"),
        )

    def _guarded(self, question, deadline, cancelled, work):
        if type(question) is not str or not 1 <= len(question.strip()) <= 1000:
            raise RetrievalFailure()
        deadline = (
            min(deadline, self.clock() + self.timeout)
            if deadline is not None
            else self.clock() + self.timeout
        )
        self._check(deadline, cancelled)
        backend = self._enter()
        try:
            self._check(deadline, cancelled)
            # The reranker checks this between batches, so a cancel or deadline
            # stops the CPU work within one batch instead of after all of them.
            with checkpoints(lambda: self._check(deadline, cancelled)):
                result = work(backend)
            self._check(deadline, cancelled)
            return result
        except Exception as exc:
            raise _failure(exc) from None
        finally:
            self._leave()

    def tool_session(self, *, deadline=None, cancelled=None, tools=None):
        """``tools`` (#92): a request's own ``ToolProfile``; None keeps the settings."""
        if self.corpus != "library":
            raise RetrievalFailure("RETRIEVAL_NOT_READY")
        self._check(deadline, cancelled)
        backend = self._enter()
        session = None
        try:
            session = backend.tool_session(**({"tools": tools} if tools is not None else {}))
            self._check(deadline, cancelled)
            return RetrievalSession(self, backend, session, deadline, cancelled)
        except Exception as exc:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    with self._lock:
                        self._cleanup_failed = True
                    raise _failure(exc) from None
            self._leave()
            raise _failure(exc) from None

    def pause(self):
        with self._lock:
            self._retiring = True
            if self._starting or self._active:
                raise RetrievalFailure("TOOL_SESSION_BUSY")
            backend = self._backend
        if backend is not None:
            try:
                backend.close()
            except Exception:
                with self._lock:
                    self._cleanup_failed = True
                raise
        with self._lock:
            self._backend = None
            self._retiring = False

    def close(self):
        with self._lock:
            self._closed = True
        self.pause()


class RetrievalSession:
    """Add request control and fixed fallback to the existing read-only tools."""

    def __init__(self, runtime, backend, session, deadline, cancelled):
        self.runtime, self.backend, self.session = runtime, backend, session
        self.session_id, self.corpus_id = session.session_id, session.corpus_id
        self.deadline, self.cancelled = deadline, cancelled
        self.overall_deadline = None
        self._closed, self._snapshot_json = False, None
        self._calculations_json = "[]"
        self._calls = threading.Lock()

    @property
    def action_adapter(self):
        """The tool session's own action schema: wider with the calculator (#86)."""
        return getattr(self.session, "action_adapter", ACTION)

    @property
    def tool_profile(self):
        """The request's own tool profile (#92), or None when the settings decide."""
        return getattr(self.session, "tool_profile", None)

    @property
    def tools_unavailable(self):
        """Provided tools left out because they cannot serve this corpus (#92 step 2)."""
        return getattr(self.session, "tools_unavailable", ())

    def set_control(self, deadline, cancelled, *, overall_deadline=None):
        self.deadline, self.cancelled = deadline, cancelled
        self.overall_deadline = overall_deadline

    def prepare_fallback(self):
        self.deadline = self.runtime.clock() + self.runtime.timeout
        if self.overall_deadline is not None:
            self.deadline = min(self.deadline, self.overall_deadline)

    def _check(self):
        if self._closed:
            raise ToolError("TOOL_SESSION_CLOSED")
        self.runtime._check(self.deadline, self.cancelled)

    def _call(self, function, *args):
        with self._calls:
            self._check()
            try:
                with checkpoints(self._check):
                    result = function(*args)
                self._check()
                return result
            except (ToolError, LibraryQueryError):
                raise
            except Exception as exc:
                raise _failure(exc) from None

    def check_current(self):
        self._call(self.session.check_current)

    def check_fallback(self):
        self._call(self.session.check_fallback)

    def company_names(self):
        return self._call(
            lambda backend: backend.company_names() if hasattr(backend, "company_names") else [],
            self.backend,
        )

    def set_subject(self, text):
        """#10: the tool session's conversation subject (ReadOnlyToolSession.set_subject)."""
        if hasattr(self.session, "set_subject"):
            self._call(self.session.set_subject, text)

    def fixed_retrieve(self, question, rewrite=None):
        self.check_fallback()
        result = self._call(self.runtime._snapshot, self.backend, question, rewrite)
        self.check_fallback()
        return result

    def execute(self, action):
        result = self._call(self.session.execute, action)
        if result["tool"] == "finish":
            self._seal(result["data"]["status"])
            # #86: calculations whose inputs were all selected go on with the evidence; each
            # input then names its evidence item by selection order (E1, E2, ...).
            chosen = [c["context_id"] for c in result["data"]["contexts"]]
            picked = (
                self._call(self.session.calculations, chosen)
                if chosen and hasattr(self.session, "calculations")
                else []
            )
            self._calculations_json = json.dumps(
                [
                    dict(
                        calculation_id=c["calculation_id"],
                        op=c["op"],
                        result=c["result"],
                        formula=c["formula"],
                        inputs=[
                            dict(
                                evidence=f"E{chosen.index(i['context_id']) + 1}",
                                figure=i["figure"],
                            )
                            for i in c["inputs"]
                        ],
                    )
                    for c in picked
                ],
                ensure_ascii=False,
            )
        return result

    def _seal(self, status):
        snapshot = self._call(self.session.selection)
        snapshot["agent_retrieval"] = dict(
            index=self.backend.fingerprint,
            status=status,
            selected_count=len({r["parent_evidence_id"] for r in snapshot["catalog"]}),
        )
        self._snapshot_json = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)

    def top_up(self, question, limit=5):
        """After a ready finish, read the fixed retrieval's best positions too (#91 follow-up).

        The fixed retrieval of ``question`` (the one the fallback would use) names its best
        chunks; the tool session reads their positions into the selection up to ``limit``
        texts (``ReadOnlyToolSession.top_up``) and the selection is sealed again. The
        agent's own texts keep their places (E1, E2, ...), so its calculations still hold.
        Returns how many texts joined.
        """
        if self._snapshot_json is None or not hasattr(self.session, "top_up"):
            return 0
        self.prepare_fallback()
        found = self._call(
            lambda backend: backend.retrieve(question, 5, strategy="dense"), self.backend
        )
        chunks = list(dict.fromkeys(item.chunk_id for item in found.evidence))
        added = self._call(self.session.top_up, chunks, limit)
        if added:
            self._seal(json.loads(self._snapshot_json)["agent_retrieval"]["status"])
        self._note_versions(question)
        return added

    def _note_versions(self, question):
        """Give the agent's selected texts the version notes fixed retrieval gives (#107)."""
        note = getattr(self.backend, "version_note", None)
        if note is None:
            return
        snapshot = json.loads(self._snapshot_json)
        for row in snapshot["catalog"]:
            meta = row["metadata"]
            text = self._call(note, question, meta["source_id"], meta["location"])
            if text:
                meta["document_context"] = f"{meta.get('document_context', '')} {text}".strip()
        self._snapshot_json = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)

    def finish_gaps(self, question, context_ids):
        """The tool session's finish coverage check (#64); None when it has none."""
        check = getattr(self.session, "finish_gaps", None)
        return self._call(check, question, context_ids) if callable(check) else None

    def selected_calculations(self):
        """The finished selection's calculations (#86), copies; empty without any."""
        return json.loads(self._calculations_json)

    def selection(self):
        if self._snapshot_json is None:
            raise ToolError("TOOL_TARGET_NOT_FOUND")
        return json.loads(self._snapshot_json)

    def close(self):
        with self._calls:
            if not self._closed:
                try:
                    self.session.close()
                except Exception:
                    with self.runtime._lock:
                        self.runtime._cleanup_failed = True
                    raise
                self._closed = True
                self.runtime._leave()
