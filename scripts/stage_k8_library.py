"""Create a new K8 job from the frozen public v1.5 SQLite/Chroma library, without inference.

Only the persistent storage is copied. Previous answers, conversations and model
credentials are outside that directory. Use a new destination after an interrupted copy.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from prepare_k8_pairs import DEFAULT_PACKAGE, prepare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.config import LocalSettings, load_settings, settings_text  # noqa: E402
from kb_agent.evaluation.business import BusinessSources, RecordMap  # noqa: E402
from kb_agent.storage.catalog import Catalog  # noqa: E402


def inventory(storage):
    files = {}
    for path in storage.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError("Linked paths in public storage")
        relative = path.relative_to(storage)
        if "import-staging" in relative.parts or path.name.endswith(".lock"):
            continue
        if path.is_file():
            if path.name.endswith(("-wal", "-shm", "-journal")):
                raise ValueError("Close the source database before staging")
            with path.open("rb") as source:
                files[relative.as_posix()] = hashlib.file_digest(source, "sha256").hexdigest()
    return files


def stage(args):
    plans = {
        suite: prepare(DEFAULT_PACKAGE, args.snapshot, suite=suite)
        for suite in ("main", "variants")
    }
    base = load_settings(args.base_config)
    source = base.data_dir / "storage"
    job = args.job.resolve()
    if (
        source.parent.resolve() != (ROOT / "storage/public-filings-v15/data").resolve()
        or (source / "backend.json").exists()
        or not (source / "metadata.sqlite3").is_file()
        or job.is_relative_to(source.parent.resolve())
    ):
        raise ValueError("An isolated job and the public v1.5 SQLite library are required")
    storage = job / "library/storage"
    config = LocalSettings(
        **(
            base.model_dump()
            | dict(
                data_dir=storage.parent,
                eval_output_dir=job / "eval",
                grpc_host="127.0.0.1",
                grpc_port=args.port,
                grpc_workspace_id=args.workspace,
                grpc_knowledge_base_id=args.kb,
                grpc_checked_events=True,
                grpc_tls_cert_file=args.tls_cert.resolve(),
                grpc_tls_key_file=args.tls_key.resolve(),
                tracing="file",
            )
        )
    )
    job.mkdir(parents=True, exist_ok=False)
    before = inventory(source)
    for name in before:
        target = storage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
    if inventory(source) != before or inventory(storage) != before:
        raise ValueError("Public library changed during copy")
    snapshot = json.loads(args.snapshot.read_bytes())
    evidence = json.loads((DEFAULT_PACKAGE / "candidates.json").read_bytes())["evidence"]
    with Catalog(storage.parent) as catalog:
        repo = catalog.snapshot()
        records = repo.records()
        mapping = RecordMap(snapshot, records)
        BusinessSources(mapping, evidence)
        with (job / "source-records.json").open("x", encoding="utf-8") as out:
            json.dump(mapping.manifest(), out, ensure_ascii=False)
        summary = dict(
            corpus_id=repo.corpus_id,
            documents_in_snapshot=len(snapshot["documents"]),
            records=len(records),
            chunks=len(repo.chunks()),
            files=len(before),
            copied_bytes=sum((storage / name).stat().st_size for name in before),
            copy_verified=True,
            frozen_input_file_digests=before,
        )
    for suite, plan in plans.items():
        (job / (suite + ".json")).write_text(
            json.dumps(plan, indent=2) + "\n", encoding="utf8", newline="\n"
        )
    (job / "engine.toml").write_text(settings_text(config), encoding="utf8")
    (job / "library-preflight.json").write_text(json.dumps(summary), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "snapshot", "base-config", "tls-cert", "tls-key"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port", type=int, default=15052)
    parser.add_argument("--workspace", default="k8-paired-v15")
    parser.add_argument("--kb", default="public-v15")
    stage(parser.parse_args())
