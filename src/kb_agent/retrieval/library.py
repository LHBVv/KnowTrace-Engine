"""Read published library indexes; never build during QA."""

from pathlib import Path

from kb_agent.agents.registry import BY_NAME, PROVIDED, ToolProfile, load
from kb_agent.agents.skills import load_skills
from kb_agent.ingestion.paths import checked_source
from kb_agent.retrieval.api_rerank import create_reranker
from kb_agent.retrieval.checkpoints import checkpoint
from kb_agent.retrieval.embedding import create_embedding
from kb_agent.retrieval.index_store import IndexStore, create_index_store
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage.database import StorageError
from kb_agent.storage.import_jobs import import_lock
from kb_agent.storage.interfaces import create_corpus_catalog

LIBRARY_ERRORS = frozenset(
    {
        "LIBRARY_EMPTY",
        "LIBRARY_INDEX_NOT_READY",
        "LIBRARY_ACCESS_BLOCKED",
        "LIBRARY_MODEL_MISMATCH",
        "LIBRARY_CORPUS_CHANGED",
        "LIBRARY_UNAVAILABLE",
    }
)


class LibraryQueryError(ValueError):
    def __init__(self, code):
        if code not in LIBRARY_ERRORS:
            raise ValueError("Unknown library error")
        self.code = code
        super().__init__(code)


def _check_source_paths(documents):
    try:
        for document in documents:
            checked_source(Path(document["root_path"]) / document["relative_path"])
    except ValueError:
        raise LibraryQueryError("LIBRARY_ACCESS_BLOCKED") from None


def require_current_corpus(settings, corpus_id, *, catalog_factory=None):
    """Shared metadata/path check; never read stored or original document text."""
    try:
        factory = create_corpus_catalog if catalog_factory is None else catalog_factory
        with factory(settings) as catalog, catalog.read_transaction():
            descriptor = catalog.corpus_descriptor()
            if descriptor["corpus_id"] != corpus_id:
                raise LibraryQueryError("LIBRARY_CORPUS_CHANGED")
            _check_source_paths(descriptor["documents"])
    except LibraryQueryError:
        raise
    except Exception:
        raise LibraryQueryError("LIBRARY_ACCESS_BLOCKED") from None


def _caller_stop():
    """The caller's cancel or deadline when that is what ended a retrieval, else None (#22).

    The reranker raises the caller's stop at a checkpoint between batches, and the
    retrieval service reports what it did not raise itself as RETRIEVAL_FAILED. Asking
    the active checkpoint again tells a stopped caller from a broken library, so a cancel
    or a deadline never marks the library unavailable or drops its service.
    """
    from kb_agent.retrieval.runtime import RetrievalFailure  # runtime imports this module

    try:
        checkpoint()
    except RetrievalFailure as stop:
        return stop if stop.code in {"RETRIEVAL_CANCELLED", "RETRIEVAL_TIMEOUT"} else None
    except Exception:
        return None
    return None


class LazyReranker:
    def __init__(self, settings, factory):
        self.settings, self.factory, self.backend = settings, factory, None

    def score(self, question, texts):
        if self.backend is None:
            self.backend = self.factory(self.settings)
        return self.backend.score(question, texts)

    def close(self):
        if self.backend is not None:
            self.backend.close()
            self.backend = None


class LibraryRetriever:
    """Refresh each query; a changed/blocked corpus cannot use a cached handle.

    OS import lock covers retrieval, not generation. The returned evidence is a
    frozen historical snapshot; later updates do not rewrite saved citations.
    """

    def __init__(
        self,
        settings,
        *,
        embedder=None,
        indexes: IndexStore | None = None,
        reranker_factory=create_reranker,
        catalog_factory=None,
    ):
        self.settings = settings
        self.embedder = embedder if embedder is not None else create_embedding(settings)
        self.indexes = indexes if indexes is not None else create_index_store(settings)
        self.catalog_factory = create_corpus_catalog if catalog_factory is None else catalog_factory
        self.reranker_factory = reranker_factory
        self.fingerprint = self.embedder.fingerprint
        self._service = None
        self._catalog_tools = None
        self.status = self._status("unavailable", "LIBRARY_UNAVAILABLE")

    @staticmethod
    def _status(state, code=None, repository=None):
        return dict(
            state=state,
            error_code=code,
            documents=len({r["doc_id"] for r in repository.records()}) if repository else 0,
            corpus_id=repository.corpus_id if repository else None,
        )

    def _snapshot(self):
        with (
            self.catalog_factory(self.settings) as catalog,
            catalog.read_transaction(),
        ):
            # Check paths before reading stored text, then read the same SQL snapshot.
            _check_source_paths(catalog.corpus_descriptor()["documents"])
            return catalog.snapshot()

    def _current(self):
        """Corpus identity from version metadata only, with the same source path check."""
        with (
            self.catalog_factory(self.settings) as catalog,
            catalog.read_transaction(),
        ):
            descriptor = catalog.corpus_descriptor()
            _check_source_paths(descriptor["documents"])
        return descriptor["corpus_id"]

    def _discard(self):
        if self._service is not None:
            self._service.close()
            self._service = None

    def _refresh(self):
        # Stored text is reread only when the corpus changed: a full snapshot of a large
        # library takes seconds, and every question used to build two (#63).
        if (
            self._service is not None
            and self.status["state"] == "ready"
            and self._current() == self.status["corpus_id"]
        ):
            return self.status["corpus_id"]
        repository = self._snapshot()
        if self.status["corpus_id"] != repository.corpus_id:
            self._discard()
        if not repository.records():
            self.status = self._status("empty", "LIBRARY_EMPTY", repository)
            raise LibraryQueryError("LIBRARY_EMPTY")
        if self._service is None:
            index = self.indexes.open(repository, self.embedder)
            scope = getattr(self.settings, "retrieval_filter", "off")
            versions = getattr(self.settings, "filing_versions", "off")
            self._service = RetrievalService(
                repository,
                index,
                owns_index=True,
                candidate_k=20,
                fingerprint=self.fingerprint,
                keyword_fusion=getattr(self.settings, "keyword_fusion", "off") == "rrf",
                query_case=getattr(self.settings, "query_case", "as_typed") == "library",
                query_split=getattr(self.settings, "query_split", "off") == "companies",
                retrieval_filter=None if scope == "off" else scope,
                filing_versions=versions != "off",
                versions_asked_only=versions == "asked",
                reranker=LazyReranker(self.settings, self.reranker_factory)
                if self.settings.rerank_enabled
                else None,
            )
        self.status = self._status("ready", repository=repository)
        return repository.corpus_id

    def _failed(self, exc):
        if isinstance(exc, LibraryQueryError):
            code = exc.code
        elif isinstance(exc, StorageError) and exc.code == "INDEX_FINGERPRINT_MISMATCH":
            code = "LIBRARY_MODEL_MISMATCH"
        elif isinstance(exc, StorageError) and exc.code.startswith("INDEX_"):
            code = "LIBRARY_INDEX_NOT_READY"
        else:
            code = "LIBRARY_UNAVAILABLE"
        if code != "LIBRARY_EMPTY":
            self.status = self._status("unavailable", code)
        try:
            self._discard()
        except Exception:
            self.status = self._status("unavailable", "LIBRARY_UNAVAILABLE")
            code = "LIBRARY_UNAVAILABLE"
        return LibraryQueryError(code)

    def initialize(self):
        try:
            with import_lock(self.settings.data_dir):
                # Readiness polling reads only metadata unless the corpus changed.
                with (
                    self.catalog_factory(self.settings) as catalog,
                    catalog.read_transaction(),
                ):
                    descriptor = catalog.corpus_descriptor()
                    _check_source_paths(descriptor["documents"])
                if (
                    descriptor["corpus_id"] != self.status["corpus_id"]
                    or self.status["state"] == "unavailable"
                ):
                    self._refresh()
        except Exception as exc:
            self._failed(exc)
        return dict(self.status)

    def company_names(self):
        try:
            with import_lock(self.settings.data_dir):
                self._refresh()
                return self._service.company_names()
        except RetrievalError as exc:
            raise self._failed(exc) from None

    def retrieve(self, question, top_k=5, *, strategy="dense", rewrite=None):
        try:
            with import_lock(self.settings.data_dir):
                corpus_id = self._refresh()
                result = self._service.retrieve(
                    question, top_k, strategy=strategy, **({"rewrite": rewrite} if rewrite else {})
                )
                if self._current() != corpus_id:
                    raise LibraryQueryError("LIBRARY_CORPUS_CHANGED")
                return result
        except RetrievalError as exc:
            if exc.code == "QUESTION_TOO_LONG":
                raise
            if (stop := _caller_stop()) is not None:
                raise stop from None
            raise self._failed(exc) from None
        except Exception as exc:
            if (stop := _caller_stop()) is not None:
                raise stop from None
            raise self._failed(exc) from None

    def version_note(self, question, source, location):
        """The service's note for this text (#107), for a selection the agent made itself."""
        with import_lock(self.settings.data_dir):
            self._refresh()
            return self._service.version_note(question, source, location)

    def close(self):
        self._discard()
        if self._catalog_tools is not None:
            self._catalog_tools.close()
            self._catalog_tools = None

    def tool_session(self, *, permitted_document=None, limits=None, tools=None):
        """Explicit read-only Agent entry; fixed QA is unchanged.

        ``tools`` (#92) is a request's own ``ToolProfile``; without one the settings decide.
        """
        profile = ToolProfile.from_settings(self.settings) if tools is None else tools
        try:
            with import_lock(self.settings.data_dir):
                corpus_id = self._refresh()
                require_current_corpus(
                    self.settings, corpus_id, catalog_factory=self.catalog_factory
                )
                # #92 step 2: a provided tool that cannot serve this corpus (no store built
                # for it) is not offered; the session's profile then says what is.
                providers, missing = {}, []
                for name in PROVIDED:
                    if name in profile:
                        made = load(BY_NAME[name].provider)(self.settings, corpus_id)
                        if made is None:
                            missing.append(name)
                        else:
                            providers[name] = made
                if missing:
                    profile = ToolProfile(profile.enabled - set(missing), parent=profile.parent)
                    tools = profile
                session = self._service.tool_session(
                    validate_current=lambda expected: require_current_corpus(
                        self.settings, expected, catalog_factory=self.catalog_factory
                    ),
                    read_lock=lambda: import_lock(self.settings.data_dir),
                    permitted_document=permitted_document,
                    limits=limits,
                    **({"calculator": True} if "calculate" in profile else {}),
                    **({"skills": load_skills()} if "load_skill" in profile else {}),
                    **({"catalog": self._catalog()} if "list_filings" in profile else {}),
                    **({"finish_check": True} if "finish_check" in profile else {}),
                    **({"filing_search": True} if "search_each_filing" in profile else {}),
                    **({"profile": tools} if tools is not None else {}),
                    **({"documents": tools.documents} if tools and tools.documents else {}),
                    **({"providers": providers} if providers else {}),
                    **(
                        {"search_filter": self.settings.agent_search_filter}
                        if getattr(self.settings, "agent_search_filter", "off") != "off"
                        else {}
                    ),
                )
                if missing:
                    session.tools_unavailable = tuple(missing)
                return session
        except Exception as exc:
            raise self._failed(exc) from None

    def _catalog(self):
        """The catalog MCP client (#41), shared by this retriever's sessions; it starts its
        server process on the first call and stops it when the retriever closes."""
        if self._catalog_tools is None:
            from kb_agent.mcp_catalog import catalog_tools

            self._catalog_tools = catalog_tools(self.settings)
        return self._catalog_tools

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, *args):
        self.close()
