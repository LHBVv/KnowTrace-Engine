"""Run the API with an explicit synthetic or persistent-library corpus."""

from pathlib import Path

from kb_agent.config import ConfigError, load_settings
from kb_agent.observability.anonymous_log import LogArgumentParser, RunLog


def main():
    log = RunLog("qa")
    parser = LogArgumentParser(log=log, description=__doc__)
    parser.add_argument("--config", type=Path, help="显式本机 TOML 配置")
    parser.add_argument(
        "--corpus",
        choices=("builtin-synthetic-v1", "library"),
        default="builtin-synthetic-v1",
        help="内置自编资料，或显式配置目录中的资料库",
    )
    args = parser.parse_args()
    try:
        with log.step("config"):
            settings = load_settings(args.config)
        import uvicorn

        from kb_agent.api.app import create_app

        options = {"corpus": args.corpus}
        if args.corpus == "library":
            from kb_agent.management.library import LibraryService
            from kb_agent.network.service import NetworkService

            options.update(
                library=LibraryService(settings),
                enable_agent=True,
                network=NetworkService(
                    settings.data_dir / "network", key_env=settings.network_api_key_env
                ),
            )
        uvicorn.run(
            create_app(settings, **options),
            host="127.0.0.1",
            port=settings.api_port,
            access_log=False,
            log_config=None,
            log_level="critical",
            proxy_headers=False,
            limit_concurrency=8,
            timeout_graceful_shutdown=10,
        )
        return 0
    except ConfigError:
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception:
        log.emit("run", "failed", error_code="RUN_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
