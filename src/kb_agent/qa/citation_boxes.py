"""#97 (engine side): where on its PDF page a citation's quote stands, for highlighting.

Found on demand from the original file, never at import: the parser and its fingerprint
stay as they are, and libraries built before work the same. A PDF page's record text comes
out in content-stream order, so the quote's characters are searched in the page's
characters in that same order (pdfplumber's ``page.chars``), whitespace ignored on both
sides. pdfplumber's own text search reorders by layout: on 36 saved citations of real
filings it found 6, this order 34. The match gives one box per text line in PDF points
(x0, top, x1, bottom; origin top-left, unrotated page space) with the page size, for a
front end to scale. No match, a page beyond the file or a source that is not a PDF is an
ordinary answer (``found`` false), never a guess.

A PDF table row (#28) is cited as program-written text (``R3C2：label``, ``R3C4:R3C6：value``
lines under the document's header line), which no page contains as such; its cells are
found one by one in the same character order, each after the one before when possible,
and the row is found only when every cell is. On 186 saved real citations of the public
baselines, the 168 page-text quotes were all found and the 15 table rows none before this.

Persistent libraries identify the cited file by catalog document ID. Older records
use the SHA-256 of its resolved path. Both lookups are limited to current published
documents and use the same source-path check as every library read.
"""

import hashlib
import re
from pathlib import Path

MAX_QUOTE = 4000
MAX_BOXES = 500  # the response's limit; a quote this long would cover pages anyway
LINE_TOLERANCE = 2.0
MAX_PLACES = 50  # places of one cell value tried on a page
CELL = re.compile(r"^R\d+C\d+(?::R\d+C\d+)?：(.+)$")


def _characters(text):
    return "".join(c for c in text if not c.isspace())


def line_boxes(chars, tolerance=LINE_TOLERANCE):
    """One box per text line over the matched characters, top to bottom."""
    lines = []
    for char in sorted(chars, key=lambda c: (c["top"], c["x0"])):
        for line in lines:
            if abs(line["top"] - char["top"]) <= tolerance:
                line.update(
                    x0=min(line["x0"], char["x0"]),
                    x1=max(line["x1"], char["x1"]),
                    bottom=max(line["bottom"], char["bottom"]),
                )
                break
        else:
            lines.append({k: float(char[k]) for k in ("x0", "top", "x1", "bottom")})
    return [[round(line[k], 2) for k in ("x0", "top", "x1", "bottom")] for line in lines]


def _cells(quote):
    """A table row's cell values in order; a cell's continuation lines join it."""
    cells = []
    for line in quote.splitlines():
        line = line.strip()
        if match := CELL.match(line):
            cells.append(match.group(1))
        elif cells and line:
            cells[-1] += line
    return cells


def _row(cells, places, chars_at, stream):
    """The row's boxes: every cell, in order, on one line where possible.

    Each place of the first cell is tried in turn; the other cells are taken in order
    after it. A candidate whose cells all sit on one line wins at once; otherwise, cells
    on the first cell's line in any order; failing both, the first in-order candidate
    (a row whose cells wrap). Prose on the same page that names the row label or one of
    its values before the table no longer takes the boxes (11/02 review).
    """
    wrapped = None
    for first in places(cells[0]):
        head = chars_at(first, cells[0])
        matched, after = list(head), first + len(cells[0])
        for cell in cells[1:]:
            start = stream.find(cell, after)
            if start < 0:
                break
            matched.extend(chars_at(start, cell))
            after = start + len(cell)
        else:
            boxes = line_boxes(matched)
            if len(boxes) == 1:
                return boxes
            wrapped = wrapped or boxes
        top, same = head[0]["top"], list(head)
        for cell in cells[1:]:
            pick = next(
                (
                    chars_at(start, cell)
                    for start in places(cell)
                    if abs(chars_at(start, cell)[0]["top"] - top) <= LINE_TOLERANCE
                ),
                None,
            )
            if pick is None:
                break
            same.extend(pick)
        else:
            return line_boxes(same)
    return wrapped


def locate(path, page_number, quote):
    """{page, width, height, found, boxes} for the quote on that page of the PDF."""
    import pdfplumber

    wanted = _characters(quote)
    with pdfplumber.open(str(path)) as pdf:
        if not 1 <= page_number <= len(pdf.pages):
            return dict(page=page_number, found=False, boxes=[])
        page = pdf.pages[page_number - 1]
        result = dict(
            page=page_number,
            width=round(float(page.width), 2),
            height=round(float(page.height), 2),
            found=False,
            boxes=[],
        )
        if not wanted or len(wanted) > MAX_QUOTE:
            return result
        chars = [c for c in page.chars if _characters(c.get("text") or "")]
        owners, text = [], []
        for index, char in enumerate(chars):
            piece = _characters(char["text"])
            text.append(piece)
            owners.extend([index] * len(piece))
        stream = "".join(text)

        def chars_at(start, piece):
            return chars[owners[start] : owners[start + len(piece) - 1] + 1]

        def places(piece):
            found, start = [], stream.find(piece)
            while start >= 0 and len(found) < MAX_PLACES:
                found.append(start)
                start = stream.find(piece, start + 1)
            return found

        cells = [_characters(cell) for cell in _cells(quote)]
        if cells:
            if not all(cells):
                return result
            matched = _row(cells, places, chars_at, stream)
            if matched is None:
                return result
            result.update(found=True, boxes=matched[:MAX_BOXES])
            return result
        start = stream.find(wanted)
        if start < 0:
            return result
        matched = chars_at(start, wanted)
        result.update(found=True, boxes=line_boxes(matched)[:MAX_BOXES])
        return result


def source_file(settings, source_id, *, catalog_factory=None):
    """Current published document for a catalog ID or legacy path digest."""
    from kb_agent.ingestion.paths import checked_source
    from kb_agent.storage.interfaces import create_corpus_catalog

    if not isinstance(source_id, str):
        return None
    factory = create_corpus_catalog if catalog_factory is None else catalog_factory
    with factory(settings) as catalog, catalog.read_transaction():
        documents = catalog.corpus_descriptor()["documents"]
    for document in documents:
        path = Path(document["root_path"]) / document["relative_path"]
        if document["doc_id"] != source_id:
            if len(source_id) != 64:
                continue
            try:
                resolved = str(path.resolve())
            except OSError:
                continue
            if hashlib.sha256(resolved.encode()).hexdigest() != source_id:
                continue
        try:
            return checked_source(path)
        except ValueError:
            return None
    return None


def citation_boxes(settings, citation, *, catalog_factory=None):
    """Boxes for a citation the pipeline already returned (and so already checked)."""
    source = citation["source"]
    page = source.get("page")
    unavailable = dict(page=page, found=False, boxes=[])
    if source.get("source_type", "local") != "local" or type(page) is not int:
        return unavailable
    if citation.get("review_required"):
        # The document changed since this answer: today's file may not hold the cited page.
        return unavailable
    path = source_file(settings, source["source_id"], catalog_factory=catalog_factory)
    if path is None or Path(path).suffix.casefold() != ".pdf":
        return unavailable
    try:
        return locate(path, page, citation["supporting_quote"])
    except Exception:  # A missing, unreadable or encrypted file: no place, not an error.
        return unavailable
