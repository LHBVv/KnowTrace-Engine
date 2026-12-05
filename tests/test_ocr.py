"""The OCR engine interface (#34) with a stand-in RapidOCR package: no real OCR, no models."""

import importlib.metadata
import socket
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import ConfigError, LocalSettings, load_settings
from kb_agent.ingestion import ocr


def line(text, left, top, *, width=40, height=10, confidence=0.99):
    return ocr.OcrLine(
        text,
        confidence,
        ((left, top), (left + width, top), (left + width, top + height), (left, top + height)),
    )


@pytest.fixture
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def package(tmp_path, monkeypatch, no_network):
    """A stand-in rapidocr package with the wheel's model file names and pinned releases."""
    root = tmp_path / "site" / "rapidocr"
    (root / "models").mkdir(parents=True)
    for name in ocr.RAPIDOCR_MODELS.values():
        (root / "models" / name).write_bytes(b"self-authored placeholder")
    calls = dict(loaded=[], images=[])
    state = SimpleNamespace(dictionary=True, fail=None, result=None, calls=calls)

    class Reader:
        def __init__(self, params):
            if state.fail == "construct":
                raise RuntimeError("synthetic start failure")
            calls["params"] = params
            self.text_rec = SimpleNamespace(
                session=SimpleNamespace(have_key=lambda: state.dictionary)
            )

        def _load_det_model(self):
            calls["loaded"].append("det")

        def _load_cls_model(self):
            calls["loaded"].append("cls")

        def _load_rec_model(self):
            calls["loaded"].append("rec")

        def __call__(self, image):
            calls["images"].append(image)
            return state.result

    module = types.ModuleType("rapidocr")
    module.__file__ = str(root / "__init__.py")
    module.RapidOCR = Reader
    cv2 = types.ModuleType("cv2")
    cv2.setNumThreads = lambda count: calls.__setitem__("cv2_threads", count)
    monkeypatch.setitem(sys.modules, "rapidocr", module)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    releases = dict(ocr.RAPIDOCR_RELEASES)
    original = importlib.metadata.version

    def version(name):
        if name in ocr.RAPIDOCR_RELEASES:
            if releases[name] is None:
                raise importlib.metadata.PackageNotFoundError(name)
            return releases[name]
        return original(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(ocr, "_started", {})
    state.root, state.releases = root, releases
    return state


def test_lines_are_read_in_rows_top_to_bottom_and_left_to_right():
    lines = [
        line("右列", 300, 101),
        line("第二行", 10, 130),
        line("左列", 10, 100),
        line("中列", 150, 98),
        line("标题", 10, 50, height=20),
    ]
    rows = ocr.reading_order(lines)
    assert [[item.text for item in row] for row in rows] == [
        ["标题"],
        ["左列", "中列", "右列"],
        ["第二行"],
    ]
    assert ocr.page_text(lines) == ("标题\n左列 中列 右列\n第二行", 0)


def test_page_text_marks_uncertain_lines_keeps_them_and_joins_split_figures():
    lines = [
        line("营业收入  127,187, 293, 298.17", 10, 10, confidence=0.99),
        line("合计 1, 553, 536, 744. 78", 10, 40, confidence=0.42),
        line("   ", 10, 70, confidence=0.1),
        line("第 1、2 项", 10, 100, confidence=0.9),
    ]
    text, uncertain = ocr.page_text(lines)
    assert text == (
        f"营业收入 127,187,293,298.17\n{ocr.LOW_CONFIDENCE_MARK}合计 1,553,536,744.78\n第 1、2 项"
    )
    assert uncertain == 1
    assert ocr.page_text([]) == ("", 0)


@pytest.mark.parametrize(
    "figure",
    ["12,5", "1,23", "1,2345", "1,234,56", "0,75%", "1,234.5,6", "1, 23", "7.073,628", "1.234.567"],
)
def test_a_line_with_a_misgrouped_thousands_separator_is_marked_not_rewritten(figure):
    # A decimal point read as a comma scores as high as any other line (#34 step 2).
    text, uncertain = ocr.page_text([line(f"营业收入 {figure} 元", 10, 10, confidence=0.99)])
    figure = figure.replace(", ", ",")
    assert (text, uncertain) == (f"{ocr.LOW_CONFIDENCE_MARK}营业收入 {figure} 元", 1)


@pytest.mark.parametrize(
    "figure",
    [
        "1,234",
        "1,234.56",
        "127,187,293,298.17",
        "-1,234",
        "(1,234,567)",
        "12，5",  # a full-width comma is punctuation
        "共 3,其中",  # a comma before a non-digit is no separator
        "3,",
        "12.5",
        "2025.12.31",  # a date
        "1,234.56,",  # a comma after a figure is punctuation
    ],
)
def test_well_grouped_figures_and_commas_outside_figures_are_not_marked(figure):
    assert ocr.page_text([line(f"项目 {figure}", 10, 10, confidence=0.99)]) == (
        f"项目 {figure}",
        0,
    )


def test_a_line_low_in_confidence_and_misgrouped_is_marked_and_counted_once():
    lines = [line("合计 12,5", 10, 10, confidence=0.4), line("小计 1,23", 10, 40)]
    assert ocr.page_text(lines) == (
        f"{ocr.LOW_CONFIDENCE_MARK}合计 12,5\n{ocr.LOW_CONFIDENCE_MARK}小计 1,23",
        2,
    )


def test_the_engine_fingerprint_is_v2_and_its_label_names_the_pinned_release():
    assert ocr.FINGERPRINTS == {"rapidocr": "ocr-rapidocr3.10.0-ppocrv6-small-onnx-cpu-v3"}
    assert ocr.LABELS == {"rapidocr": "rapidocr 3.10.0, CPU"}
    assert ocr.LABELS.keys() == ocr.FINGERPRINTS.keys() == ocr.ENGINES.keys()


def test_rapidocr_runs_the_wheel_models_by_path_on_bounded_cpu_threads(package, monkeypatch):
    monkeypatch.setattr(ocr.os, "cpu_count", lambda: 4)
    engine = ocr.RapidOcr(threads=8)
    params = package.calls["params"]
    models = package.root.resolve() / "models"
    assert {key: params[f"{key}.model_path"] for key in ocr.RAPIDOCR_MODELS} == {
        key: str(models / name) for key, name in ocr.RAPIDOCR_MODELS.items()
    }
    assert engine.threads == 4 and package.calls["cv2_threads"] == 4
    assert params["EngineConfig.onnxruntime.intra_op_num_threads"] == 4
    assert params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1
    for provider in ("cuda", "dml", "cann", "coreml"):
        assert params[f"EngineConfig.onnxruntime.use_{provider}"] is False
    assert params["Global.text_score"] == 0.0
    assert package.calls["loaded"] == ["det", "cls", "rec"]

    package.result = SimpleNamespace(
        boxes=[[[1, 2], [30, 2], [30, 12], [1, 12]]], txts=("自编",), scores=(0.875,)
    )
    image = object()
    assert engine.read(image) == [
        ocr.OcrLine("自编", 0.875, ((1.0, 2.0), (30.0, 2.0), (30.0, 12.0), (1.0, 12.0)))
    ]
    assert package.calls["images"] == [image]
    package.result = SimpleNamespace(boxes=None, txts=None, scores=None)
    assert engine.read(image) == []
    # Regions without recognized text are a failure of the page, not an empty page.
    package.result = SimpleNamespace(boxes=[[[0, 0], [1, 0], [1, 1], [0, 1]]])
    with pytest.raises(RuntimeError):
        engine.read(image)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("missing_package", "missing"),
        ("other_release", "version"),
        ("missing_runtime", "missing"),
        ("missing_model", "models"),
        ("no_dictionary", "models"),
        ("start_failure", "start"),
    ],
)
def test_an_engine_that_cannot_start_is_refused_with_its_reason(package, change, reason):
    if change == "missing_package":
        package.releases["rapidocr"] = None
    elif change == "other_release":
        package.releases["rapidocr"] = "3.11.0"
    elif change == "missing_runtime":
        package.releases["onnxruntime"] = None
    elif change == "missing_model":
        (package.root / "models" / ocr.RAPIDOCR_MODELS["Rec"]).unlink()
    elif change == "no_dictionary":
        package.dictionary = False
    else:
        package.fail = "construct"
    with pytest.raises(ocr.OcrUnavailable) as caught:
        ocr.engine("rapidocr", threads=2)
    assert caught.value.reason == reason
    assert not ocr._started


def test_engines_start_once_per_setting_and_unknown_names_are_refused(package):
    first = ocr.engine("rapidocr", threads=2)
    assert ocr.engine("rapidocr", threads=2) is first
    assert ocr.engine("rapidocr", threads=1) is not first
    assert package.calls["loaded"] == ["det", "cls", "rec"] * 2
    with pytest.raises(ocr.OcrUnavailable) as caught:
        ocr.engine("cloud", threads=2)
    assert caught.value.reason == "unknown"


def test_a_missing_package_is_refused_not_imported_from_elsewhere(monkeypatch):
    original = importlib.metadata.version

    def version(name):
        if name == "rapidocr":
            raise importlib.metadata.PackageNotFoundError(name)
        return original(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(ocr, "_started", {})
    with pytest.raises(ocr.OcrUnavailable) as caught:
        ocr.engine("rapidocr", threads=2)
    assert caught.value.reason == "missing"


def test_ocr_is_auto_by_default_and_its_settings_are_bounded(tmp_path):
    settings = LocalSettings()
    assert (settings.ocr, settings.ocr_threads, settings.ocr_page_timeout_seconds) == (
        "auto",
        2,
        30,
    )
    assert LocalSettings(ocr="rapidocr", ocr_threads=4).ocr == "rapidocr"
    assert LocalSettings(ocr_page_timeout_seconds=5).ocr_page_timeout_seconds == 5
    assert LocalSettings(ocr_page_timeout_seconds=600).ocr_page_timeout_seconds == 600
    for values in (
        dict(ocr="tesseract"),
        dict(ocr=True),
        dict(ocr_threads=0),
        dict(ocr_threads=65),
        dict(ocr_threads=True),
        dict(ocr_page_timeout_seconds=4),
        dict(ocr_page_timeout_seconds=601),
        dict(ocr_page_timeout_seconds=True),
        dict(ocr_page_timeout_seconds="30"),
    ):
        with pytest.raises(ValidationError):
            LocalSettings(**values)
    path = tmp_path / "synthetic.toml"
    path.write_text(
        'ocr = "rapidocr"\nocr_threads = 3\nocr_page_timeout_seconds = 45\n', encoding="utf-8"
    )
    loaded = load_settings(path)
    assert (loaded.ocr, loaded.ocr_threads, loaded.ocr_page_timeout_seconds) == (
        "rapidocr",
        3,
        45,
    )
    path.write_text('ocr = "on"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(path)


def test_auto_runs_the_engine_where_it_is_installed_and_nothing_elsewhere(
    monkeypatch, real_auto_ocr
):
    from kb_agent.config import LocalSettings
    from kb_agent.ingestion.import_pipeline import PARSER_VERSION, parser_version

    for present, engine in ((True, "rapidocr"), (False, "off")):
        ocr._auto.cache_clear()
        monkeypatch.setattr(ocr, "installed", lambda name, present=present: present)
        assert ocr.resolve("auto") == engine
        assert (ocr.resolve("off"), ocr.resolve("rapidocr")) == ("off", "rapidocr")
        expected = PARSER_VERSION + (f":{ocr.FINGERPRINTS['rapidocr']}" if present else "")
        assert parser_version(LocalSettings(ocr="auto")) == expected
    ocr._auto.cache_clear()


def test_installed_reads_metadata_only(monkeypatch):
    def missing(package):
        raise ocr.importlib.metadata.PackageNotFoundError(package)

    monkeypatch.setattr(ocr.importlib.metadata, "version", missing)
    monkeypatch.setattr(ocr.importlib, "import_module", lambda *a: pytest.fail("imported"))
    assert ocr.installed("rapidocr") is False
    assert ocr.installed("other") is False
