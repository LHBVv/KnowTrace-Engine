"""Charts printed as images, read into text at import (K7.5, #114).

With ``chart_reading = "on"`` a PDF page holding a large image goes to a vision model, and a
page with a data chart gains one record of what the model read. The record is a lead, not a
fact, and says so. On real filings plain charts came back right (60 of 61 figures checked by
eye), but three models all put the figures of a dense stacked chart under the wrong series or
year, with no sign of doubt, and OCR cannot check them: it misses most chart labels even at
twice the resolution. So a chart with more than DENSE figures keeps only its title and sends
the reader to the page: better no answer than a wrong figure with a citation.

A page the model calls chartless adds nothing, and a call that still fails after its retries
only loses that page's record, counted in the diagnostics: the rest of the file is unaffected.
"""

import base64
import io
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

VERSION = "chart-reading-v1"
IMAGE_SHARE = 0.15  # a logo or a seal is smaller than this
RENDER_SCALE = 2  # enough for the small print of a chart's labels
TIMEOUT_SECONDS = 200
NO_CHART = "无数据图"
DENSE = 30  # above this many figures, series and years get mixed up
CALLS = 4  # pages read at once
ATTEMPTS = 3
PROMPT = (
    "这是上市公司公告的一页。如果页面里有带数据的统计图（柱状图、折线图、饼图），逐张写出图的标题、"
    f"单位、横轴和每个数据点的数值，只写图上印着的数字，看不清就写看不清，不要估算。没有这类图就只回答：{NO_CHART}。"
)
MARK = "【图表转写，由模型从图片读出，未经核对；数字对应的系列或年份可能有误，请对照原页】"
DENSE_NOTE = "这张图的数据点很多，模型读数不可靠，这里不列数字，请查看原页。"
FIGURE = re.compile(r"\d[\d,]*\.?\d*%?")
# GLM-style answers wrap their text in box tags.
BOX = re.compile(r"<\|/?(?:begin|end)_of_box\|>")


def fingerprint(settings):
    """The parser fingerprint's part for this model: another model reads other text."""
    return f"{VERSION}-{settings.chart_model}"


def figures(text):
    """The figures of a text, without thousands separators or a trailing point."""
    found = {match.replace(",", "").rstrip(".") for match in FIGURE.findall(text)}
    return {figure for figure in found if len(figure.rstrip("%")) > 1}


def record_text(transcript):
    """The record of one reading: the transcript, or only its title when the chart is dense."""
    text = transcript.strip()
    if len(figures(text)) > DENSE:
        return f"{MARK}\n{text.splitlines()[0][:120]}\n{DENSE_NOTE}"
    return f"{MARK}\n{text}"


def ask(image, settings):
    """What the model reads on one page image; raises on any failure of the call."""
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    body = dict(
        model=settings.chart_model,
        max_tokens=1500,
        temperature=0,
        messages=[
            dict(
                role="user",
                content=[
                    dict(
                        type="image_url",
                        image_url=dict(url=f"data:image/png;base64,{encoded}"),
                    ),
                    dict(type="text", text=PROMPT),
                ],
            )
        ],
    )
    request = urllib.request.Request(
        settings.chart_base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + os.environ[settings.chart_api_key_env],
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
        answer = json.loads(response.read().decode("utf-8"))
    return BOX.sub("", answer["choices"][0]["message"]["content"]).strip()


def _with_retries(read, image, sleep):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return read(image)
        except Exception:
            if attempt == ATTEMPTS:
                return None
            sleep(5 * attempt)
    return None


def chart_records(pages, records, *, read, diagnostics, sleep=time.sleep):
    """One record per page with a chart. ``pages`` yields (page number, image) and ``read``
    takes an image. A record copies the page's first record, for its identity."""
    first = {}
    for record in records:
        first.setdefault(record.get("page"), record)
    found = list(pages)
    with ThreadPoolExecutor(CALLS) as pool:
        readings = list(pool.map(lambda item: _with_retries(read, item[1], sleep), found))
    added = []
    for (number, _), transcript in zip(found, readings, strict=True):
        diagnostics["chart_pages_read"] = diagnostics.get("chart_pages_read", 0) + 1
        if transcript is None:
            diagnostics["chart_pages_failed"] = diagnostics.get("chart_pages_failed", 0) + 1
            continue
        if not transcript or NO_CHART in transcript[:40] or number not in first:
            continue
        base = {k: v for k, v in first[number].items() if not k.startswith("pdf_table")}
        added.append(
            dict(
                base,
                text=record_text(transcript),
                location=f"第 {number} 页，图表转写",
                chart_transcript=True,
            )
        )
    return added


def image_pages(path, share):
    """(page number, image) of the file's pages holding a large image; ``share`` measures."""
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(path))
    try:
        for number in range(1, len(document) + 1):
            if share(document, number) >= IMAGE_SHARE:
                page = document[number - 1]
                try:
                    bitmap = page.render(scale=RENDER_SCALE)
                    try:
                        yield number, bitmap.to_pil().convert("RGB")
                    finally:
                        bitmap.close()
                finally:
                    page.close()
    finally:
        document.close()
