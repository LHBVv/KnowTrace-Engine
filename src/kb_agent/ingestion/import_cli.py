"""Developer command for explicit-file import jobs."""

import json
import sys
from pathlib import Path

from kb_agent.config import ConfigError, LocalSettings, load_settings
from kb_agent.ingestion.import_pipeline import ImportRunner, pipeline_spec
from kb_agent.observability.anonymous_log import LogArgumentParser, RunLog, run_isolated_cli
from kb_agent.retrieval.embedding import create_embedding
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError, checked_local_path
from kb_agent.storage.import_jobs import ImportJobs, import_lock


def main(argv=None, *, diagnostic_stream=None, protocol_stream=None):
    output = protocol_stream or sys.stdout
    log = RunLog("importer", stream=diagnostic_stream)
    parser = LogArgumentParser(log=log, description="M2显式文件导入")
    parser.add_argument("operation", choices=("create", "run", "status"))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--file", action="append", dest="files")
    parser.add_argument("--job-id")
    original_help = parser.print_help
    parser.print_help = lambda file=None: original_help(file=output)
    args = parser.parse_args(argv)
    try:
        data_dir = checked_local_path(args.data_dir)
        with Catalog(data_dir) as catalog:
            jobs = ImportJobs(catalog)
            if args.operation == "status":
                result = jobs.status(args.job_id)
            else:
                loaded = load_settings(args.config)
                settings = LocalSettings(**{**loaded.model_dump(), "data_dir": data_dir})
                embedder = create_embedding(settings)
                if args.operation == "create":
                    if args.source_root is None or not args.files:
                        raise StorageError("IMPORT_REQUEST_INVALID")
                    with import_lock(data_dir):
                        job_id = jobs.create(
                            args.source_root,
                            args.files,
                            pipeline_spec(embedder, settings),
                        )
                    result = jobs.status(job_id)
                else:
                    result = ImportRunner(catalog, settings, embedder).run(args.job_id)
        print(json.dumps(result), file=output)
        return 0 if result["state"] in {"queued", "succeeded"} or args.operation == "status" else 1
    except (StorageError, ConfigError) as exc:
        code = exc.code if isinstance(exc, StorageError) else "IMPORT_CONFIG_INVALID"
        print(json.dumps({"error": code}), file=output)
        return 1
    except Exception:
        log.emit("run", "failed", error_code="IMPORT_FAILED")
        print(json.dumps({"error": "IMPORT_FAILED"}), file=output)
        return 1


if __name__ == "__main__":
    raise SystemExit(run_isolated_cli(main, "importer"))
