"""仅用程序生成的虚构资料；不扫描或读取 data/、.env、客户文件。"""

import builtins
import io
import os
import socket
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.ingestion.load_documents import DocumentLoadError, load_file
from kb_agent.retrieval import local_demo, persistent
from kb_agent.retrieval.local_demo import LocalIndex, configure_offline, make_chunks, sample_records


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kb-demo-test-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_pptx_keeps_page_numbers_and_reads_groups_and_tables(self):
        from pptx import Presentation
        from pptx.util import Inches

        p = Presentation()
        first = p.slides.add_slide(p.slide_layouts[6])
        first.shapes.add_textbox(0, 0, Inches(4), Inches(1)).text = "虚构交付报告"
        p.slides.add_slide(p.slide_layouts[6])
        third = p.slides.add_slide(p.slide_layouts[6])
        third.shapes.add_group_shape().shapes.add_textbox(
            0, 0, Inches(2), Inches(1)
        ).text = "组合形状证据"
        table = third.shapes.add_table(1, 2, 0, Inches(2), Inches(4), Inches(1)).table
        table.cell(0, 0).text, table.cell(0, 1).text = "库存天数", "12"
        path = self.root / "synthetic.pptx"
        p.save(path)
        result = load_file(path)
        self.assertEqual([r["page"] for r in result.records], [1, 3])
        self.assertEqual(result.skipped_units, 1)
        self.assertIn("组合形状证据", result.records[1]["text"])
        self.assertIn("库存天数\t12", result.records[1]["text"])

    def test_pdf_keeps_blank_page_gap(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        for text in ("Delivery evidence", "", "Inventory evidence"):
            page = writer.add_blank_page(width=612, height=792)
            if text:
                font = DictionaryObject(
                    {
                        NameObject("/Type"): NameObject("/Font"),
                        NameObject("/Subtype"): NameObject("/Type1"),
                        NameObject("/BaseFont"): NameObject("/Helvetica"),
                    }
                )
                page[NameObject("/Resources")] = DictionaryObject(
                    {
                        NameObject("/Font"): DictionaryObject(
                            {NameObject("/F1"): writer._add_object(font)}
                        )
                    }
                )
                stream = DecodedStreamObject()
                stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
                page[NameObject("/Contents")] = writer._add_object(stream)
        path = self.root / "synthetic.pdf"
        writer.write(path)
        result = load_file(path)
        self.assertEqual([r["page"] for r in result.records], [1, 3])
        self.assertIn("Inventory evidence", result.records[1]["text"])

    def test_docx_uses_paragraph_and_table_locations_not_pages(self):
        xml = """<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body><w:p><w:r><w:t>自编访谈</w:t></w:r></w:p><w:p/>
          <w:tbl><w:tr><w:tc><w:p><w:r><w:t>待补资料</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
          <w:p><w:r><w:t>结束</w:t></w:r></w:p></w:body></w:document>"""
        path = self.root / "synthetic.docx"
        with ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", xml)
        result = load_file(path)
        self.assertEqual(
            [r["location"] for r in result.records], ["正文段落 1", "正文表格 1", "正文段落 3"]
        )
        self.assertTrue(all("page" not in r for r in result.records))

    def test_missing_legacy_corrupt_and_empty_files(self):
        with self.assertRaises(DocumentLoadError):
            load_file(self.root / "missing.pdf")
        with self.assertRaises(ValueError):
            load_file(self.root / "legacy.doc")
        corrupt = self.root / "broken.pptx"
        corrupt.write_bytes(b"not a zip")
        with self.assertRaises(DocumentLoadError):
            load_file(corrupt)
        empty = self.root / "empty.txt"
        empty.write_text("\n ", encoding="utf-8")
        self.assertEqual(load_file(empty).records, [])

    def test_corrupt_pdf_does_not_leak_parser_bytes(self):
        path = self.root / "damaged.pdf"
        path.write_bytes(b"SECRET-DEMO-TEXT\n")
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            with self.assertRaises(DocumentLoadError) as caught:
                load_file(path)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")
        self.assertNotIn("SECRET", str(caught.exception))

    def test_same_filename_does_not_merge_sources(self):
        ids = []
        for folder in ("a", "b"):
            parent = self.root / folder
            parent.mkdir()
            file = parent / "report.txt"
            file.write_text("完全虚构", encoding="utf-8")
            ids.append(load_file(file).records[0]["source_id"])
        self.assertNotEqual(*ids)


class SharedProcessTests(unittest.TestCase):
    def test_first_chroma_import_refuses_implicit_dotenv_without_reading_it(self):
        with tempfile.TemporaryDirectory(prefix="synthetic-chroma-env-") as folder:
            directory = Path(folder)
            (directory / ".env").write_text("SYNTHETIC_UNUSED=value", encoding="utf-8")
            # Remove only these import entries temporarily; all other modules stay
            # intact and the synthetic file never becomes our actual cwd.
            missing = object()
            previous = sys.modules.pop("chromadb", missing)
            try:
                with (
                    patch.object(Path, "cwd", return_value=directory),
                    patch.object(local_demo.importlib, "import_module") as import_sdk,
                    patch.object(builtins, "open", side_effect=AssertionError("dotenv read")),
                    patch.object(Path, "open", side_effect=AssertionError("dotenv read")),
                ):
                    for client in (
                        local_demo.local_chroma_module,
                        lambda: persistent.local_chroma_client(directory / "index"),
                    ):
                        with self.assertRaisesRegex(
                            local_demo.DemoError, "^CHROMA_CONFIGURATION_INVALID$"
                        ):
                            client()
                    import_sdk.assert_not_called()
            finally:
                if previous is not missing:
                    sys.modules["chromadb"] = previous

    def test_first_chroma_import_requires_a_successful_dotenv_presence_check(self):
        missing = object()
        previous = sys.modules.pop("chromadb", missing)
        try:
            with (
                patch.object(os, "lstat", side_effect=PermissionError("synthetic path")),
                patch.object(local_demo.importlib, "import_module") as import_sdk,
            ):
                with self.assertRaisesRegex(local_demo.DemoError, "^CHROMA_CONFIGURATION_INVALID$"):
                    local_demo.local_chroma_module()
                import_sdk.assert_not_called()
        finally:
            if previous is not missing:
                sys.modules["chromadb"] = previous

    def test_retrieval_preserves_process_state_and_allows_http_afterwards(self):
        sentinel = "KNOWTRACE_SYNTHETIC_RETRIEVAL_STATE"
        self.assertNotIn(sentinel, os.environ)
        os.environ[sentinel] = "self-authored"
        before_names, before_cwd = frozenset(os.environ), Path.cwd()
        chunk = {"id": "synthetic", "text": "self-authored", "metadata": {"source": "test"}}
        vectors = SimpleNamespace(tolist=lambda: [[1.0]])
        model = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text, **kwargs: list(text)),
            max_seq_length=512,
            encode=MagicMock(return_value=vectors),
        )
        collection = MagicMock(name="synthetic-collection")
        collection.query.return_value = {
            "documents": [[chunk["text"]]],
            "metadatas": [[chunk["metadata"]]],
            "distances": [[0.0]],
        }
        client = MagicMock()
        client.create_collection.return_value = collection
        chroma = SimpleNamespace(EphemeralClient=MagicMock(return_value=client))
        settings = MagicMock()
        try:
            with (
                patch.dict(
                    sys.modules,
                    {"chromadb": chroma, "chromadb.config": SimpleNamespace(Settings=settings)},
                ),
                patch.object(local_demo, "make_chunks", return_value=[chunk]),
                patch.object(sys, "addaudithook", side_effect=AssertionError("global hook")),
            ):
                cache = before_cwd / "synthetic-unused-cache"
                self.assertEqual(configure_offline(cache), cache)
                index = LocalIndex([{"text": "self-authored"}], model=model)
                try:
                    self.assertEqual(index.search("self-authored")[0]["text"], chunk["text"])
                finally:
                    index.close()
                # An injected HTTP model response needs no external service or credentials.
                transport = httpx.MockTransport(
                    lambda request: httpx.Response(200, json={"answer": "self-authored"})
                )
                with httpx.Client(transport=transport, trust_env=False) as gateway:
                    response = gateway.post(
                        "https://synthetic.invalid/chat", json={"question": "test"}
                    )
                self.assertEqual(response.json(), {"answer": "self-authored"})
                # Windows implements this through local sockets; an installed offline
                # audit hook would still block networking after retrieval returned.
                sender, receiver = socket.socketpair()
                try:
                    sender.sendall(b"synthetic")
                    self.assertEqual(receiver.recv(16), b"synthetic")
                finally:
                    sender.close()
                    receiver.close()
            self.assertEqual(frozenset(os.environ), before_names)
            self.assertEqual(os.environ[sentinel], "self-authored")
            self.assertEqual(Path.cwd(), before_cwd)
        finally:
            del os.environ[sentinel]
        settings.assert_called_once_with(
            _env_file=None,
            anonymized_telemetry=False,
            allow_reset=False,
            chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
        )

    def test_persistent_client_uses_explicit_settings_without_changing_process_state(self):
        before_names, before_cwd = frozenset(os.environ), Path.cwd()
        settings = MagicMock()
        factory = MagicMock()
        path = before_cwd / "synthetic-unused-index"
        with (
            patch.dict(
                sys.modules,
                {
                    "chromadb": SimpleNamespace(PersistentClient=factory),
                    "chromadb.config": SimpleNamespace(Settings=settings),
                },
            ),
            patch.object(os, "chdir", side_effect=AssertionError("global cwd")),
            patch.object(sys, "addaudithook", side_effect=AssertionError("global hook")),
        ):
            self.assertIs(persistent.local_chroma_client(path), factory.return_value)
        self.assertEqual(frozenset(os.environ), before_names)
        self.assertEqual(Path.cwd(), before_cwd)
        settings.assert_called_once_with(
            _env_file=None,
            anonymized_telemetry=False,
            allow_reset=False,
            chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
        )
        factory.assert_called_once_with(path=str(path), settings=settings.return_value)


@pytest.mark.integration
class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_offline()
        cls.index = LocalIndex(sample_records())

    @classmethod
    def tearDownClass(cls):
        cls.index.close()

    def test_synthetic_retrieval_and_source(self):
        cases = [
            ("分析交付延期应收集什么数据？", "sample-0"),
            ("哪些物料可以列为呆滞库存候选？", "sample-1"),
            ("计算准时交付率时，分子分母是什么？", "sample-3"),
            ("设备坏了以后，维修工单要填什么？", "sample-5"),
        ]
        for query, source_id in cases:
            with self.subTest(query=query):
                results = self.index.search(query, 3)
                self.assertEqual(results[0]["metadata"]["source_id"], source_id)
                self.assertTrue(results[0]["text"])
                self.assertIn("location", results[0]["metadata"])
                self.assertEqual(
                    [r["distance"] for r in results], sorted(r["distance"] for r in results)
                )
        self.assertEqual(len(self.index.search("交付", 100)), 7)

    def test_long_page_tail_is_preserved_and_tokens_bounded(self):
        record = sample_records()[0]
        record["text"] = "这是完全虚构的库存分析说明。" * 160 + "末尾唯一线索：冷链应急编号 Z927。"
        chunks = make_chunks([record], self.index.model.tokenizer, self.index.model.max_seq_length)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(any("Z927" in c["text"] for c in chunks))
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
        for chunk in chunks:
            self.assertLessEqual(len(self.index.model.tokenizer.encode(chunk["text"])), 512)

    def test_query_and_empty_corpus_fail_explicitly(self):
        for query in ("", "很长的问题" * 200):
            with self.assertRaises(ValueError):
                self.index.search(query)
        with self.assertRaises(ValueError):
            make_chunks([], self.index.model.tokenizer, 512)

    def test_python_network_remains_available(self):
        addresses = socket.getaddrinfo("127.0.0.1", 443, type=socket.SOCK_STREAM)
        self.assertTrue(addresses)


if __name__ == "__main__":
    unittest.main()
