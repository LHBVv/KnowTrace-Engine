"""Unified entry; command help never imports a model or starts a service."""

import argparse
import runpy
import sys

COMMANDS = {
    "api": "kb_agent.api.serve",
    "grpc": "kb_agent.grpc_service.serve",
    "evaluate": "kb_agent.evaluation.runner",
    "catalog": "kb_agent.storage.cli",
    "import": "kb_agent.ingestion.import_cli",
    "mcp": "kb_agent.mcp_server",
    "mcp-catalog": "kb_agent.mcp_catalog",
    "mcp-market": "kb_agent.mcp_market",
}


def main():
    parser = argparse.ArgumentParser(description="KnowTrace：问答服务、资料导入与评测")
    parser.add_argument("command", choices=COMMANDS)
    # Parse just the command. Its parser owns the remaining arguments and help.
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv = ["kb_agent " + command, *sys.argv[2:]]
    runpy.run_module(COMMANDS[command], run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
