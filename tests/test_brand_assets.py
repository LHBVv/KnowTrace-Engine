"""Public UI assets stay inside named routes and explicit packaging boundaries."""

import hashlib
import runpy
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.web.routes import router


def test_named_brand_assets_and_private_paths():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        for url, kind in [
            ("/favicon.ico", "image/x-icon"),
            ("/assets/design-tokens.css", "text/css"),
            ("/assets/theme.js", "text/javascript"),
            ("/assets/knowtrace-icon.svg", "image/svg+xml"),
            ("/assets/knowtrace-mark-light.svg", "image/svg+xml"),
            ("/assets/knowtrace-mark-dark.svg", "image/svg+xml"),
        ]:
            response = client.get(url)
            assert response.status_code == 200
            assert response.headers["content-type"].startswith(kind)
            assert "default-src 'none'" in response.headers["content-security-policy"]
        assert client.get("/assets/CLAUDE.md").status_code == 404


def test_reviewed_icon_sizes_and_binary_guard():
    icon = ROOT / "src/kb_agent/web/knowtrace.ico"
    with Image.open(icon) as image:
        assert image.ico.sizes() == {(n, n) for n in (16, 24, 32, 48, 64, 256)}
    guard = runpy.run_path(str(ROOT / "scripts/check_repository.py"))
    raw = icon.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == guard["PUBLIC_BRAND_ICON_SHA256"]
    assert guard["content_rule"](raw, guard["PUBLIC_BRAND_ICON"]) is None
    assert guard["content_rule"](raw, "other.ico")
    assert guard["content_rule"](raw + b"unreviewed", guard["PUBLIC_BRAND_ICON"])


def test_readme_screenshots_only_allow_reviewed_bytes_at_exact_paths():
    guard = runpy.run_path(str(ROOT / "scripts/check_repository.py"))
    for path in guard["PUBLIC_README_SCREENSHOTS"]:
        raw = (ROOT / path).read_bytes()
        assert len(raw) <= guard["MAX_BYTES"]
        with Image.open(ROOT / path) as screenshot:
            assert screenshot.format == "JPEG"
        assert guard["content_rule"](raw, path) is None
        assert guard["content_rule"](raw + b"changed", path) == "unreviewed-readme-screenshot"
        assert guard["content_rule"](raw, path.upper())
        assert guard["content_rule"](raw, "assets/unreviewed.jpg")
