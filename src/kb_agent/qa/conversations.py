"""Desktop-owned conversation lifecycle and authorized history projection."""

from contextlib import contextmanager

from kb_agent.storage.catalog import Catalog
from kb_agent.storage.conversations import ConversationStore
from kb_agent.storage.database import StorageError, checked_local_path
from kb_agent.storage.import_jobs import import_lock
from kb_agent.storage.project_memory import ProjectMemory
from kb_agent.storage.qa_runs import RunStore, RunStoreError
from kb_agent.storage.run_artifacts import delete_runs

ERROR_CODES = {
    "CONVERSATION_INVALID",
    "CONVERSATION_CONTEXT_UNAVAILABLE",
    "CONVERSATION_NOT_FOUND",
    "CONVERSATION_CHANGED",
    "CONVERSATION_CONFLICT",
    "CONVERSATION_UNAVAILABLE",
    "CONVERSATION_STORAGE_FAILED",
}


class ConversationError(ValueError):
    def __init__(self, code):
        self.code = code if code in ERROR_CODES else "CONVERSATION_STORAGE_FAILED"
        super().__init__(self.code)


class ConversationService:
    def __init__(self, pipeline, library):
        self.pipeline, self.library = pipeline, library

    @property
    def supported(self):
        from kb_agent.management.library import LibraryService

        p = self.pipeline
        return (
            p.corpus == "library"
            and isinstance(self.library, LibraryService)
            and self.library.settings.data_dir == p.settings.data_dir
            and isinstance(p.store, RunStore)
            and checked_local_path(p.store.directory)
            == checked_local_path(p.settings.data_dir / "app-runs")
        )

    def _available(self):
        from kb_agent.management.library import LibraryError

        try:
            if not self.supported:
                raise ConversationError("CONVERSATION_UNAVAILABLE")
            self.library._available()
        except (StorageError, LibraryError):
            raise ConversationError("CONVERSATION_UNAVAILABLE") from None

    @contextmanager
    def _access(self):
        from kb_agent.qa.pipeline import PipelineError

        self._available()
        if not self.pipeline._busy.acquire(blocking=False):
            raise PipelineError("QA_BUSY")
        try:
            self._available()
            with import_lock(self.pipeline.settings.data_dir):
                yield
        except StorageError as exc:
            raise ConversationError(exc.code) from None
        finally:
            self.pipeline._busy.release()

    def create(self, **values):
        data = self.pipeline.settings.data_dir
        with self._access(), ConversationStore(data) as store:
            if values.get("constraints") is None:
                # #42: no constraints given, so the project's saved memory, copied; an
                # explicit empty text keeps the conversation without any.
                memory = ProjectMemory(data).get(values.get("project_scope", ""))
                values["constraints"] = memory["constraints"]
            return store.create(**values)

    def project_memory(self, project_scope):
        with self._access():
            return ProjectMemory(self.pipeline.settings.data_dir).get(project_scope)

    def save_project_memory(self, project_scope, revision, *, constraints):
        with self._access():
            return ProjectMemory(self.pipeline.settings.data_dir).save(
                project_scope, revision, constraints=constraints
            )

    def delete_project_memory(self, project_scope, revision):
        with self._access():
            return ProjectMemory(self.pipeline.settings.data_dir).delete(project_scope, revision)

    def list(self, **values):
        with self._access(), ConversationStore(self.pipeline.settings.data_dir) as store:
            return dict(conversations=store.list(**values))

    def update(self, conversation_id, revision, **values):
        with self._access(), ConversationStore(self.pipeline.settings.data_dir) as store:
            return store.update(conversation_id, revision, **values)

    def clear(self, conversation_id, revision):
        with self._access(), ConversationStore(self.pipeline.settings.data_dir) as store:
            return store.clear(conversation_id, revision)

    def delete(self, conversation_id, revision):
        data = self.pipeline.settings.data_dir
        with self._access(), ConversationStore(data) as store:
            run_ids = store.delete(conversation_id, revision)
            with Catalog(data) as catalog:
                delete_runs(catalog, data, run_ids)
            return dict(deleted=True, conversation_id=conversation_id)

    def detail(self, conversation_id, *, before=None):
        from kb_agent.qa.pipeline import PipelineError

        p = self.pipeline
        with self._access(), ConversationStore(p.settings.data_dir) as store:
            result = store.get(conversation_id)
            turns = []
            for turn in store.turns(conversation_id, limit=50, before=before):
                item = dict(turn)
                try:
                    run = p.store.load(turn["run_id"])
                    binding = run.get("conversation", {})
                    if (
                        type(binding) is not dict
                        or binding.get("conversation_id") != conversation_id
                        or type(binding.get("generation")) is not int
                        or binding.get("generation") != result["generation"]
                        or run.get("request_id") != turn["run_id"]
                        or type(run.get("question")) is not str
                        or not 1 <= len(run["question"]) <= 1000
                    ):
                        raise RunStoreError("RUN_NOT_FOUND")
                    view = p._historical_access(run)
                    answer = p.result(turn["run_id"])
                    local = view.local_run if view is not None else run
                    review = p.library_access.needs_review(local)
                    if view is not None:
                        p._recheck_history(view)
                    item.update(
                        question=run["question"], result=answer, source_review_required=review
                    )
                except (
                    PipelineError,
                    RunStoreError,
                    StorageError,
                    KeyError,
                    TypeError,
                    ValueError,
                ):
                    item.update(error_code="CONVERSATION_HISTORY_UNAVAILABLE")
                turns.append(item)
            return dict(**result, turns=turns)

    def capture_locked(self, conversation_id):
        """The question owner holds the activity gate before external admission."""
        self._available()
        try:
            with ConversationStore(self.pipeline.settings.data_dir) as store:
                row = store.get(conversation_id)
                return {k: row[k] for k in ("conversation_id", "generation", "revision")}
        except StorageError as exc:
            raise ConversationError(exc.code) from None

    def check(self, conversation_id):
        # Validate before request admission; capture again under the
        # question's gate because the conversation can change between the two.
        with self._access():
            self.capture_locked(conversation_id)

    def record_locked(self, binding, run_id):
        """Bind only a successfully persisted answer; no speculative/failed turns."""
        try:
            with (
                import_lock(self.pipeline.settings.data_dir),
                ConversationStore(self.pipeline.settings.data_dir) as store,
            ):
                if not store.append(**binding, run_id=run_id):
                    raise ConversationError("CONVERSATION_CHANGED")
        except StorageError as exc:
            raise ConversationError(exc.code) from None
