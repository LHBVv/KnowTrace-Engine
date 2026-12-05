"""Strict maintenance API and anonymous support summary."""

from typing import Annotated, Literal

from fastapi import APIRouter, Request
from pydantic import Field, model_validator

from kb_agent.api.library import EmptyRequest, PreviewRequest, controlled, service
from kb_agent.observability.support import diagnostics
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.import_jobs import import_lock
from kb_agent.storage.qa_runs import RunStore

router = APIRouter()
DocumentId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class MaintenanceRequest(PreviewRequest):
    action: Literal[
        "delete",
        "delete_run",
        "rebuild",
        "migrate",
        "duplicates",
    ]
    run_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    doc_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    doc_ids: list[DocumentId] | None = Field(default=None, min_length=1, max_length=1000)
    client_action_id: DocumentId | None = None

    @model_validator(mode="after")
    def parameters(self):
        required = {
            "delete": {"doc_id"},
            "delete_run": {"run_id"},
        }.get(self.action, set())
        if self.action == "delete" and self.doc_ids is not None:
            required = {"doc_ids"}
        if self.doc_ids is not None and len(set(self.doc_ids)) != len(self.doc_ids):
            raise ValueError("Duplicate document IDs")
        if self.client_action_id is not None and self.action != "delete":
            raise ValueError("Action ID only applies to removal")
        supplied = {k for k in ("run_id", "doc_id", "doc_ids") if getattr(self, k) is not None}
        if supplied != required:
            raise ValueError("Invalid action parameters")
        return self


class MetadataRequest(EmptyRequest):
    report_type: str = Field(max_length=120)
    project_stage: str = Field(max_length=120)
    document_date: str = Field(max_length=10)
    business_version: str = Field(max_length=120)
    project_name: str | None = Field(default=None, max_length=120)


class MetadataPatch(EmptyRequest):
    project_name: str | None = Field(default=None, max_length=120)
    report_type: str | None = Field(default=None, max_length=120)
    project_stage: str | None = Field(default=None, max_length=120)
    document_date: str | None = Field(default=None, max_length=10)
    business_version: str | None = Field(default=None, max_length=120)

    @model_validator(mode="after")
    def chosen_fields(self):
        if not self.model_fields_set or any(
            getattr(self, key) is None for key in self.model_fields_set
        ):
            raise ValueError("Choose fields to update")
        return self


class BatchMetadataRequest(EmptyRequest):
    doc_ids: list[DocumentId] = Field(min_length=1, max_length=1000)
    patch: MetadataPatch

    @model_validator(mode="after")
    def unique_ids(self):
        if len(set(self.doc_ids)) != len(self.doc_ids):
            raise ValueError("Duplicate document IDs")
        return self


@router.post("/library/maintenance")
def maintenance(request: Request, body: MaintenanceRequest):
    params = body.model_dump(exclude_none=True, exclude={"action", "confirmed"})

    def submit():
        library = service(request)
        if body.action == "delete_run":
            store = request.app.state.pipeline.store
            if (
                not isinstance(store, RunStore)
                or store.directory.absolute() != (library.settings.data_dir / "app-runs").absolute()
            ):
                raise StorageError("MAINTENANCE_REQUEST_INVALID")
        return library.maintenance(body.action, params)

    return controlled(submit)


@router.get("/library/maintenance")
def maintenance_state(request: Request):
    return controlled(lambda: service(request).maintenance_state())


@router.post("/library/maintenance/{identifier}/retry")
def retry(request: Request, identifier: str, body: PreviewRequest):
    def retry_owned():
        library = service(request)
        library._run_store = request.app.state.pipeline.store
        return library.retry_maintenance(identifier)

    return controlled(retry_owned)


@router.post("/library/maintenance/{identifier}/cancel")
def cancel(request: Request, identifier: str, body: EmptyRequest):
    return controlled(lambda: service(request).cancel_maintenance(identifier))


@router.post("/library/documents/{doc_id}/metadata")
def update_metadata(request: Request, doc_id: str, body: MetadataRequest):
    return controlled(
        lambda: service(request).update_metadata(doc_id, body.model_dump(exclude_none=True))
    )


@router.post("/library/documents/metadata")
def update_metadata_batch(request: Request, body: BatchMetadataRequest):
    return controlled(
        lambda: service(request).update_metadata_batch(
            body.doc_ids, body.patch.model_dump(exclude_unset=True)
        )
    )


@router.get("/library/documents/{doc_id}")
def document(request: Request, doc_id: str):
    from kb_agent.storage.maintenance import metadata

    def read(catalog, settings):
        doc = catalog.document(doc_id)
        return {
            "doc_id": doc_id,
            "name": doc.relative_path,
            "deleted": bool(doc.deleted),
            "metadata": metadata(catalog, doc_id) if not doc.deleted else {},
            "archive": bool(
                catalog._connection.execute(
                    "SELECT 1 FROM archive_sources WHERE source_id=?", (doc.source_id,)
                ).fetchone()
            ),
        }

    return controlled(lambda: support_read(request, read))


def support_read(request, function):
    library = service(request)
    library._available()
    if not library._activity.acquire(blocking=False):
        raise StorageError("IMPORT_BUSY")
    try:
        with import_lock(library.settings.data_dir), Catalog(library.settings.data_dir) as catalog:
            return function(catalog, library.settings)
    finally:
        library._activity.release()


@router.get("/support/summary")
def summary(request: Request):
    return controlled(lambda: support_read(request, diagnostics))
