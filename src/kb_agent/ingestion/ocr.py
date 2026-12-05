"""Text read from page images (#34): one engine interface, and RapidOCR on the CPU.

An engine reads one PIL image and returns its text lines: the recognized text, the
recognizer's confidence (0 to 1) and the line's box in the image's pixels. ``engine`` hands
out the engine a setting names, created once per process; the local one is RapidOCR on
ONNX Runtime, and a cloud engine can implement the same ``read`` later. ``page_text`` lays
the lines of one page out in reading order.

RapidOCR, OpenCV and ONNX Runtime come with the optional ``ocr`` extra, which CI does not
install, so they are only imported when an engine is created. Nothing is downloaded at run
time: the detection, orientation and recognition models are given by path from the
installed wheel (RapidOCR downloads a model only when it is given none), and the
recognition model carries its own character dictionary. An engine that cannot start
raises OcrUnavailable; it never reads nothing in silence.
"""

import functools
import importlib
import importlib.metadata
import importlib.util
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# Each engine's part of the parser fingerprint, appended to PARSER_VERSION while OCR is on.
# Bump the trailing version whenever the package, its models or runtime, the page rendering
# or the layout and marks of the text below change what a page reads as. v2: a line holding
# a misgrouped thousands separator ("12,5", "1,2345") is marked too, not only a line under
# LOW_CONFIDENCE. v3: so is a figure with a decimal point before a separator ("7.073,628"),
# and a page whose text layer is a few lines over large images is read too (pdf_documents).
FINGERPRINTS = {"rapidocr": "ocr-rapidocr3.10.0-ppocrv6-small-onnx-cpu-v3"}
# The releases that fingerprint stands for; any other installed release is refused.
RAPIDOCR_RELEASES = {"rapidocr": "3.10.0", "onnxruntime": "1.29.0"}
# How a source snapshot's limitations name each engine.
LABELS = {"rapidocr": f"rapidocr {RAPIDOCR_RELEASES['rapidocr']}, CPU"}
# The models in the rapidocr 3.10.0 wheel, by the configuration section that loads them.
RAPIDOCR_MODELS = {
    "Det": "PP-OCRv6_det_small.onnx",
    "Cls": "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    "Rec": "PP-OCRv6_rec_small.onnx",
}
# Below this mean character confidence a line is marked, never dropped (RapidOCR's own
# default drops lines under 0.5). Every line of a clean rendered filing page scores above it.
LOW_CONFIDENCE = 0.9
LOW_CONFIDENCE_MARK = "〔低置信〕"
# The recognizer reads some long figures with a space after a thousands separator or the
# decimal point ("127,187, 293, 298.17"); a printed figure never holds such a space.
SPLIT_FIGURE = re.compile(r"(?<=\d[,.])\s+(?=\d)")
# An ASCII comma between digits whose digits after it are not exactly three: no thousands
# separator, and on a scanned page often a misread decimal point ("12,5" for "12.5"), read
# with a confidence as high as any. A comma before a non-digit is punctuation, not a figure.
# Also a decimal point followed by a comma or by a second point after three digits: a
# thousands separator read as a point ("7.073,628" for "7,073,628" on a real scan, #34),
# which no printed figure holds. Two-digit groups ("2025.12.31") are dates, not figures.
MISGROUPED = re.compile(r"\d,(?=\d)(?!\d{3}(?!\d))|\d\.\d+,(?=\d)|\d\.\d{3}\.(?=\d)")


class OcrUnavailable(RuntimeError):
    """The configured engine cannot run in this process; ``reason`` says which part failed."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class OcrLine:
    text: str
    confidence: float
    # The corners of the line's box in the image's pixels, clockwise from its top left.
    box: tuple[tuple[float, float], ...]


class OcrEngine(Protocol):
    def read(self, image) -> list[OcrLine]: ...


class RapidOcr:
    """RapidOCR on ONNX Runtime's CPU provider, with the models of its own wheel."""

    def __init__(self, *, threads):
        for package, release in RAPIDOCR_RELEASES.items():
            try:
                installed = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                raise OcrUnavailable("missing") from None
            if installed != release:
                raise OcrUnavailable("version")
        try:
            rapidocr = importlib.import_module("rapidocr")
            cv2 = importlib.import_module("cv2")
        except ImportError:
            raise OcrUnavailable("missing") from None
        if rapidocr.__file__ is None:
            raise OcrUnavailable("models")
        models = Path(rapidocr.__file__).resolve().parent / "models"
        paths = {section: models / name for section, name in RAPIDOCR_MODELS.items()}
        if not all(path.is_file() for path in paths.values()):
            raise OcrUnavailable("models")
        # RapidOCR ignores a count above the CPU count and then runs ONNX Runtime's default,
        # a thread per core, which would take the CPU from embedding and the API.
        self.threads = max(1, min(threads, os.cpu_count() or 1))
        # OpenCV resizes and crops for RapidOCR; nothing else in the engine uses it.
        cv2.setNumThreads(self.threads)
        params = {
            # Keep every recognized line: page_text marks low confidence instead.
            "Global.text_score": 0.0,
            "Global.log_level": "error",
            **{f"{section}.model_path": str(path) for section, path in paths.items()},
            "EngineConfig.onnxruntime.intra_op_num_threads": self.threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            # CPU only, even where a GPU, DirectML, CANN or CoreML provider is installed.
            "EngineConfig.onnxruntime.use_cuda": False,
            "EngineConfig.onnxruntime.use_dml": False,
            "EngineConfig.onnxruntime.use_cann": False,
            "EngineConfig.onnxruntime.use_coreml": False,
        }
        try:
            reader = rapidocr.RapidOCR(params=params)
            # Start all three sessions now (methods of the pinned release), so a model that
            # cannot load stops the engine here instead of failing every page.
            reader._load_det_model()
            reader._load_cls_model()
            reader._load_rec_model()
            dictionary = reader.text_rec.session.have_key()
        except MemoryError:
            raise
        except Exception:
            raise OcrUnavailable("start") from None
        if not dictionary:
            raise OcrUnavailable("models")
        self._reader = reader
        self._lock = threading.Lock()

    def read(self, image) -> list[OcrLine]:
        # One image at a time, so OCR never runs on more than ``threads`` cores.
        with self._lock:
            result = self._reader(image)
        texts = getattr(result, "txts", None)
        boxes = getattr(result, "boxes", None)
        if texts is None:
            if boxes is not None and len(boxes):
                raise RuntimeError("OCR found text regions but recognized none")
            return []
        if boxes is None:
            raise RuntimeError("OCR recognized text without its regions")
        return [
            OcrLine(
                text=str(text),
                confidence=float(score),
                box=tuple((float(x), float(y)) for x, y in box),
            )
            for box, text, score in zip(boxes, texts, result.scores, strict=True)
        ]


ENGINES = {"rapidocr": RapidOcr}
# What ocr = "auto" stands for where the engine is installed (#34); "off" elsewhere.
AUTO = "rapidocr"


def installed(name):
    """Whether the engine's pinned releases and bundled models are installed. Reads package
    metadata and file names only: nothing is imported or loaded."""
    if name != "rapidocr":
        return False
    for package, release in RAPIDOCR_RELEASES.items():
        try:
            if importlib.metadata.version(package) != release:
                return False
        except importlib.metadata.PackageNotFoundError:
            return False
    spec = importlib.util.find_spec("rapidocr")
    if spec is None or spec.origin is None:
        return False
    models = Path(spec.origin).resolve().parent / "models"
    return all((models / name).is_file() for name in RAPIDOCR_MODELS.values())


@functools.cache
def _auto():
    return AUTO if installed(AUTO) else "off"


def resolve(setting):
    """The engine a setting runs: "auto" is AUTO where it is installed, else "off" (#34).

    Settled once per process, so every file of an import has one fingerprint. An installed
    engine that then fails to start is still an error of the document, as for "rapidocr".
    """
    return _auto() if setting == "auto" else setting


_started: dict[tuple[str, int], OcrEngine] = {}
_starting = threading.Lock()


def engine(name, *, threads) -> OcrEngine:
    """This process's engine of that name and thread count, started on first use."""
    if name not in ENGINES:
        raise OcrUnavailable("unknown")
    with _starting:
        key = (name, threads)
        if key not in _started:
            _started[key] = ENGINES[name](threads=threads)
        return _started[key]


def reading_order(lines):
    """The lines in rows from top to bottom, each row from left to right.

    A line joins the row above when its vertical centre lies less than half a line height
    from the row's (the mean centre and height of the row's lines so far).
    """
    placed = []
    for index, line in enumerate(lines):
        xs, ys = [x for x, _ in line.box], [y for _, y in line.box]
        top, bottom = min(ys), max(ys)
        placed.append(((top + bottom) / 2, min(xs), index, bottom - top, line))
    placed.sort(key=lambda item: item[:3])
    rows = []
    for centre, left, index, height, line in placed:
        if rows:
            row = rows[-1]
            count = len(row["lines"])
            if abs(centre - row["centre"] / count) < min(height, row["height"] / count) / 2:
                row["lines"].append((left, index, line))
                row["centre"] += centre
                row["height"] += height
                continue
        rows.append(dict(lines=[(left, index, line)], centre=centre, height=height))
    return [[line for *_, line in sorted(row["lines"], key=lambda item: item[:2])] for row in rows]


def page_text(lines):
    """The lines as one page's text in reading order, and how many were marked uncertain.

    A row's lines are joined by a space; whitespace runs become one space, and a space
    inside a figure is removed. A line under LOW_CONFIDENCE, or holding a MISGROUPED comma,
    starts with LOW_CONFIDENCE_MARK once; its figures are never rewritten.
    """
    rows, uncertain = [], 0
    for row in reading_order(lines):
        parts = []
        for line in row:
            text = SPLIT_FIGURE.sub("", " ".join(line.text.split()))
            if not text:
                continue
            if line.confidence < LOW_CONFIDENCE or MISGROUPED.search(text):
                text = LOW_CONFIDENCE_MARK + text
                uncertain += 1
            parts.append(text)
        if parts:
            rows.append(" ".join(parts))
    return "\n".join(rows), uncertain
