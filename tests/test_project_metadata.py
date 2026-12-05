"""Project metadata upgrades preserve existing values and migration backups."""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_corpus import publish, register
from test_maintenance_api import app_context as maintenance_context

from kb_agent.storage import database
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.maintenance import metadata, update_metadata_batch


@pytest.fixture
def app_context(tmp_path, monkeypatch):
    yield from maintenance_context.__wrapped__(tmp_path, monkeypatch)


def test_project_upgrade_preserves_metadata_and_backs_up_old_schema(tmp_path, monkeypatch):
    home = tmp_path / "self-authored-home"
    previous = database.MIGRATIONS[:7]
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", previous)
        with Catalog(home, initialize=True) as catalog:
            docs = [
                register(catalog, tmp_path, path=f"authored-{number}.md") for number in range(2)
            ]
            for doc in docs:
                publish(catalog, doc)
                catalog._connection.execute(
                    "INSERT INTO document_metadata(doc_id,report_type,project_stage,document_date,business_version) VALUES (?,'report','before','','')",
                    (doc.doc_id,),
                )
    with Catalog(home, initialize=True) as catalog:
        assert catalog.summary()["schema_version"] == database.MIGRATIONS[-1][0]
        assert metadata(catalog, docs[0].doc_id)["project_name"] == ""
        assert metadata(catalog, docs[0].doc_id)["project_stage"] == "before"
        update_metadata_batch(
            catalog, [doc.doc_id for doc in docs], {"project_name": "Self-authored Project"}
        )
        baseline = catalog.snapshot().corpus_id
    backups = list((home / "storage" / "backups").glob("metadata-v7-*.sqlite3"))
    assert len(backups) == 1
    with closing(sqlite3.connect(backups[0])) as connection:
        assert connection.execute("SELECT max(version) FROM schema_version").fetchone()[0] == 7
        assert connection.execute("SELECT project_stage FROM document_metadata").fetchone()[0] == (
            "before"
        )
    with Catalog(home) as catalog:
        assert metadata(catalog, docs[0].doc_id)["project_name"] == "Self-authored Project"
        update_metadata_batch(catalog, [docs[0].doc_id], {"project_name": "Temporary"})
        assert catalog.snapshot().corpus_id == baseline
    with Catalog(home) as catalog:
        assert metadata(catalog, docs[0].doc_id)["project_name"] == "Temporary"
        assert metadata(catalog, docs[1].doc_id)["project_name"] == "Self-authored Project"


def test_project_batch_and_legacy_http_preserve_the_project(app_context):
    client, _, _, doc = app_context
    reply = client.post(
        "/library/documents/metadata",
        json={"doc_ids": [doc], "patch": {"project_name": "Demo Project"}},
    )
    assert reply.status_code == 200
    legacy = dict(
        report_type="report",
        project_stage="stage",
        document_date="2026-10-15",
        business_version="v1",
    )
    assert client.post(f"/library/documents/{doc}/metadata", json=legacy).status_code == 200
    assert client.get(f"/library/documents/{doc}").json()["metadata"] == dict(
        legacy, project_name="Demo Project"
    )
    assert (
        client.post(
            "/library/documents/metadata",
            json={"doc_ids": [doc], "patch": {"project_name": "x" * 121}},
        ).status_code
        == 422
    )
