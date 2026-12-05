"""The ordinary API command selects its corpus without launching a desktop."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.api import app, serve
from kb_agent.config import LocalSettings
from kb_agent.management import library
from kb_agent.network import service

TEST_SEARCH_ENV = "KNOWTRACE_TEST_SEARCH_KEY"


@pytest.mark.parametrize("corpus", [None, "builtin-synthetic-v1", "library"])
def test_api_command_selects_explicit_library_services(tmp_path, monkeypatch, corpus):
    import uvicorn

    settings = LocalSettings(
        data_dir=tmp_path / "data", api_port=8810, network_api_key_env=TEST_SEARCH_ENV
    )
    configuration = tmp_path / "settings.toml"
    arguments = ["kb_agent api", "--config", str(configuration)]
    if corpus is not None:
        arguments += ["--corpus", corpus]
    monkeypatch.setattr(sys, "argv", arguments)
    load = Mock(return_value=settings)
    create = Mock(return_value=object())
    run = Mock()
    create_library, create_network = Mock(), Mock()
    monkeypatch.setattr(serve, "load_settings", load)
    monkeypatch.setattr(app, "create_app", create)
    monkeypatch.setattr(library, "LibraryService", create_library)
    monkeypatch.setattr(service, "NetworkService", create_network)
    monkeypatch.setattr(uvicorn, "run", run)

    assert serve.main() == 0
    load.assert_called_once_with(configuration)
    if corpus == "library":
        create_library.assert_called_once_with(settings)
        create_network.assert_called_once_with(
            settings.data_dir / "network", key_env="KNOWTRACE_TEST_SEARCH_KEY"
        )
        create.assert_called_once_with(
            settings,
            corpus="library",
            library=create_library.return_value,
            enable_agent=True,
            network=create_network.return_value,
        )
    else:
        create_library.assert_not_called()
        create_network.assert_not_called()
        create.assert_called_once_with(settings, corpus="builtin-synthetic-v1")
    assert run.call_args.args == (create.return_value,)
    assert run.call_args.kwargs["host"] == "127.0.0.1"
    assert run.call_args.kwargs["port"] == 8810
