"""Run the engine gRPC service for the configured workspace's persistent library (#22).

The service token is read from the environment variable named in the configuration;
its presence is checked at startup, its value is never printed. Health reports
NOT_SERVING until the retrieval runtime has loaded; a failed load stops the process
with a non-zero exit so an orchestrator restarts it instead of routing to a dead instance.
"""

import os
import threading
from pathlib import Path

from kb_agent.config import ConfigError, load_settings
from kb_agent.grpc_service.agent import engine_agent
from kb_agent.grpc_service.auth import valid_token
from kb_agent.grpc_service.imports import ImportQueue
from kb_agent.grpc_service.server import EngineServer, ServerConfigError, tls_credentials
from kb_agent.llm.factory import create_gateway
from kb_agent.management.library import LibraryService
from kb_agent.observability.anonymous_log import LogArgumentParser, RunLog
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.pipeline import QAPipeline
from kb_agent.retrieval.runtime import RetrievalRuntime
from kb_agent.storage.qa_runs import RunStore


def main():
    log = RunLog("grpc")
    parser = LogArgumentParser(log=log, description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="显式本机 TOML 配置，须含 grpc_workspace_id 与 grpc_knowledge_base_id",
    )
    args = parser.parse_args()
    server = worker = imports = library = None
    try:
        with log.step("config"):
            settings = load_settings(args.config)
            from kb_agent.observability import tracing

            tracing.configure(settings)  # #23: no-op unless tracing = "file"
            if not valid_token(os.environ.get(settings.grpc_token_env)):
                raise ServerConfigError("GRPC_TOKEN_REQUIRED")
            credentials = tls_credentials(settings)
            worker = RetrievalRuntime(settings, corpus="library")
            store = RunStore(settings.data_dir / "app-runs")
            gateway = create_gateway(settings)
            # One lock for questions and imports, as in the local API.
            activity = threading.Lock()
            library = LibraryService(settings)
            library.bind(activity, worker)
            imports = ImportQueue(settings, library)
            pipeline = QAPipeline(
                worker,
                gateway,
                store,
                settings,
                corpus="library",
                library_access=LibraryAccess(settings),
                activity_lock=activity,
                # The planner shares the generation gateway, as in the local API.
                agent=engine_agent(settings, gateway),
            )
            server = EngineServer(
                settings, worker, pipeline=pipeline, credentials=credentials, imports=imports
            )
            server.start()
        load_failed = threading.Event()

        def warm():
            try:
                # A started record can only belong to a live process; at startup it is lost.
                store.settle_interrupted()
                library.initialize()
                imports.start()
                worker.start()
                server.set_ready(True)
            except Exception:
                load_failed.set()
                server.server.stop(0)

        threading.Thread(target=warm, name="engine-grpc-warm", daemon=True).start()
        server.wait()
        if load_failed.is_set():
            log.emit("run", "failed", error_code="RUN_FAILED")
            return 1
        return 0
    except (ConfigError, ServerConfigError):
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception:
        log.emit("run", "failed", error_code="RUN_FAILED")
        return 1
    finally:
        if server is not None and server.bound_port is not None:
            server.stop(grace=5)
        if imports is not None:
            imports.close()
        if library is not None:
            library.close(close_retrieval=False)
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
