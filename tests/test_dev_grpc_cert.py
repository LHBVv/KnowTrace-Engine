"""Development certificate and the engine's Compose settings (#23)."""

import importlib.util
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives.serialization import load_pem_private_key

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dev_grpc_cert", ROOT / "scripts/dev_grpc_cert.py")
cert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cert)


def test_the_certificate_names_the_engine_and_its_key_matches():
    now = datetime.now(UTC)
    certificate_pem, key_pem = cert.certificate(now)
    certificate = x509.load_pem_x509_certificate(certificate_pem)
    names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert {"engine", "localhost"} <= set(names.get_values_for_type(x509.DNSName))
    key = load_pem_private_key(key_pem, password=None)
    assert key.public_key().public_numbers() == certificate.public_key().public_numbers()
    assert certificate.not_valid_after_utc <= now + timedelta(days=366)


def test_existing_files_are_left_alone(tmp_path, monkeypatch):
    target = tmp_path / "tls"
    target.mkdir()
    (target / "server.crt").write_text("kept", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["dev_grpc_cert", "--output", str(target)])
    assert cert.main() == 0
    assert (target / "server.crt").read_text(encoding="utf-8") == "kept"
    assert not (target / "server.key").exists()


def test_the_engine_settings_use_hosted_models_and_keep_keys_out():
    settings = tomllib.loads((ROOT / "docker" / "engine.toml").read_text(encoding="utf-8"))
    assert settings["embedding_backend"] == settings["reranker_backend"] == "api"
    assert settings["embedding_api_model"] == "BAAI/bge-m3"
    assert settings["reranker_api_model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert settings["dense_search"] == "exact"
    assert settings["grpc_tls_cert_file"] and settings["grpc_tls_key_file"]
    assert not any(key.endswith("_api_key") or "password" in key for key in settings)
