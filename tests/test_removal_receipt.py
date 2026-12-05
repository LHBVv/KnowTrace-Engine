"""Local receipt recovery exposes no selected paths and never repeats a write."""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.api.support import MaintenanceRequest
from kb_agent.management.library import LibraryService
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.maintenance import create_job, delete_ids, job_state


def test_removal_receipt_strict_projection_legacy_and_manual_retry(tmp_path):
    doc, correlation = "a" * 32, "b" * 32
    body = dict(action="delete", doc_ids=[doc], client_action_id=correlation, confirmed=True)
    assert MaintenanceRequest(**body).client_action_id == correlation
    for invalid in ({**body, "client_action_id": "bad"}, {**body, "action": "rebuild"}):
        with pytest.raises(ValidationError):
            MaintenanceRequest(**invalid)
    assert delete_ids(dict(doc_ids=[doc], client_action_id=correlation)) == [doc]
    with Catalog(tmp_path, initialize=True) as catalog:
        identifier = create_job(
            catalog, "delete", dict(doc_ids=[doc], client_action_id=correlation)
        )
        current = job_state(catalog, identifier, state="failed", code="STORAGE_FAILED")
        assert current["client_action_id"] == correlation and current["doc_ids"] == [doc]
        old = create_job(catalog, "delete", dict(doc_id=doc))
        assert job_state(catalog, old)["doc_ids"] == [doc]
        legacy_params = dict(doc_id=doc, path="private sentinel")
        with pytest.raises(StorageError, match="MAINTENANCE_REQUEST_INVALID"):
            create_job(catalog, "relocate", legacy_params)
        # A retired record can still exist in an upgraded database; creating a
        # new desktop relocation operation is no longer a supported fixture.
        relink = "c" * 32
        catalog._connection.execute(
            "INSERT INTO maintenance_jobs(job_id,action,params_json,state,created_at) "
            "SELECT ?,'relocate',?,'failed',created_at FROM maintenance_jobs WHERE job_id=?",
            (relink, json.dumps(legacy_params), old),
        )
        assert "private sentinel" not in str(job_state(catalog, relink))
        catalog._connection.execute(
            "UPDATE maintenance_jobs SET params_json='{}' WHERE job_id=?", (old,)
        )
        assert "doc_ids" not in job_state(catalog, old)
    # Explicit retry gets no association with the original browser submission.
    library = object.__new__(LibraryService)
    library.settings = type("Settings", (), {"data_dir": tmp_path})()
    library._available = lambda: None
    library._active = None
    library._lock = __import__("threading").RLock()
    library._view_lock = __import__("threading").RLock()
    submitted = []
    library.maintenance = lambda action, params: submitted.append((action, params))
    library.retry_maintenance(identifier)
    assert submitted == [("delete", {"doc_ids": [doc]})]
