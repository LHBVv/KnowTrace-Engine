"""Bundled page and route boundaries, using synthetic in-memory dependencies."""

import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_qa_api import FakeGateway, FakeWorker

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []
        self.inline_scripts = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            if "src" in attrs:
                self.assets.append(attrs["src"])
            else:
                self.inline_scripts = True
        if tag == "link" and attrs.get("rel") == "stylesheet":
            self.assets.append(attrs["href"])


class WebPageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic-web-")
        self.addCleanup(self.temp.cleanup)
        self.gateway = FakeGateway()
        self.client = self.enterContext(
            TestClient(
                create_app(
                    LocalSettings(data_dir=Path(self.temp.name)),
                    worker=FakeWorker(),
                    gateway=self.gateway,
                ),
                base_url="http://127.0.0.1:8765",
            )
        )

    def test_page_and_referenced_assets_are_local_and_complete(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("text/html", page.headers["content-type"])
        parser = PageParser()
        parser.feed(page.text)
        self.assertFalse(parser.inline_scripts)
        self.assertEqual(
            parser.assets,
            [
                "/assets/design-tokens.css",
                "/assets/app.css",
                "/assets/theme.js",
                "/assets/app.js",
            ],
        )
        for asset in parser.assets:
            with self.subTest(asset=asset):
                self.assertTrue(asset.startswith("/assets/"))
                response = self.client.get(asset)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.content)
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertIn("script-src 'self'", page.headers["content-security-policy"])
        self.assertIn("frame-ancestors 'none'", page.headers["content-security-policy"])
        self.assertNotIn("unsafe-inline", page.headers["content-security-policy"])
        self.assertEqual(page.headers["referrer-policy"], "no-referrer")

    def test_only_named_assets_can_be_read(self):
        for path in (
            "/assets/routes.py",
            "/assets/..%2F..%2Fconfig.py",
            "/assets/%2e%2e/%2e%2e/README.md",
            "/assets/data/app-runs/anything.json",
            "/assets/.env",
        ):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.json(), {"error_code": "NOT_FOUND"})

    def test_document_page_reuses_local_assets_and_old_link_redirects(self):
        response = self.client.get("/library/document?doc=" + "a" * 32)
        parser = PageParser()
        parser.feed(response.text)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            parser.assets,
            [
                "/assets/design-tokens.css",
                "/assets/app.css",
                "/assets/theme.js",
                "/assets/library-view.js",
                "/assets/library.js",
            ],
        )
        self.assertFalse(parser.inline_scripts)
        self.assertIn("script-src 'self'", response.headers["content-security-policy"])
        self.assertIn("项目名称", response.text)
        self.assertEqual(self.client.get("/assets/library-view.js").status_code, 200)
        redirect = self.client.get("/library/document?doc=../../anything", follow_redirects=False)
        self.assertEqual(redirect.headers["location"], "/library")
        old = self.client.get("/maintenance?doc=" + "a" * 32, follow_redirects=False)
        self.assertEqual(old.status_code, 307)
        self.assertEqual(old.headers["location"], "/library?doc=" + "a" * 32)
        self.assertEqual(self.client.get("/maintenance?doc=../../anything").status_code, 200)

    def test_model_unavailability_does_not_hide_page_or_expose_test_mode(self):
        self.gateway.available = False
        self.assertEqual(self.client.get("/ready").status_code, 503)
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/assets/app.js").status_code, 200)
        schema = self.client.get("/openapi.json").json()
        self.assertNotIn("/", schema["paths"])
        self.assertNotIn("/assets/app.js", schema["paths"])
        self.assertEqual(self.client.post("/__test/control", json={}).status_code, 404)
        self.assertFalse(self.gateway.calls)

    def test_page_and_assets_keep_same_origin_boundary(self):
        for path in ("/", "/assets/app.js", "/assets/app.css"):
            with self.subTest(path=path):
                self.assertEqual(
                    self.client.get(
                        path, headers={"Origin": "https://example.invalid"}
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.get(path, headers={"Host": "localhost:8765"}).status_code, 403
                )
        valid = self.client.get("/", headers={"Origin": "http://127.0.0.1:8765"})
        self.assertEqual(valid.status_code, 200)
