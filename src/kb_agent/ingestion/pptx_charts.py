"""Read saved PPTX chart caches and speaker notes, without refreshing linked data."""

import re
from bisect import bisect_right

from kb_agent.ingestion.load_documents import DocumentLoadError

_NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
_CHART_RELATIONSHIP = _NS["r"] + "/chart"
_MISSING = "[缓存缺失]"


def _invalid_chart():
    return DocumentLoadError("PPTX 图表关系或缓存索引无效", code="pptx_structure_error")


def _index(raw_index):
    if re.fullmatch(r"[0-9]{1,10}", raw_index) is None:
        raise _invalid_chart()
    index = int(raw_index)
    if index > 2**32 - 1:
        raise _invalid_chart()
    return index


def _point_map(cache):
    """Preserve sparse point identities and raw text; never use float conversion."""
    points = {}
    if cache is None:
        return points
    for point in cache.findall("c:pt", _NS):
        index = _index(point.get("idx", ""))
        if index in points:
            raise _invalid_chart()
        value = point.find("c:v", _NS)
        points[index] = (value.text or "").strip() if value is not None else ""
        point_format = point.get("formatCode")
        if points[index] and point_format:
            points[index] += f"（数字格式 {point_format}）"
    return points


def _cache(source):
    if source is None:
        return None
    for expression in (
        "c:strRef/c:strCache",
        "c:numRef/c:numCache",
        "c:strLit",
        "c:numLit",
    ):
        cache = source.find(expression, _NS)
        if cache is not None:
            return cache
    return None


def _format(cache):
    if cache is None:
        return ""
    element = cache.find("c:formatCode", _NS)
    return (element.text or "").strip() if element is not None else ""


def _rich_text(element):
    """Read DrawingML runs, fields and line breaks without merging paragraphs."""
    paragraphs = []
    for paragraph in element.findall(".//a:p", _NS):
        parts = []
        for node in paragraph.iter():
            if node.tag == f"{{{_NS['a']}}}t":
                parts.append(node.text or "")
            elif node.tag == f"{{{_NS['a']}}}br":
                parts.append("\n")
            elif node.tag == f"{{{_NS['a']}}}tab":
                parts.append("\t")
        text = "".join(parts).strip()
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs)


def _text(element):
    """Chart text can be rich text, a saved string cache, or a literal value."""
    if element is None:
        return ""
    rich = _rich_text(element)
    if rich:
        return rich
    tx = element.find("c:tx", _NS)
    source = tx if tx is not None else element
    cache = _cache(source)
    if cache is not None:
        points = _point_map(cache)
        return "\n".join(points[index] for index in sorted(points) if points[index])
    literal = source.find("c:v", _NS)
    return (literal.text or "").strip() if literal is not None else ""


def _categories(source):
    if source is None:
        return {}, ""
    multi = source.find("c:multiLvlStrRef/c:multiLvlStrCache", _NS)
    if multi is None:
        cache = _cache(source)
        return _point_map(cache), _format(cache)

    # OOXML stores the leaf level first. Parent entries span from their idx
    # until the next entry in that level, rather than repeating on every leaf.
    levels = [_point_map(level) for level in multi.findall("c:lvl", _NS)]
    if not levels:
        return {}, ""
    orders = [sorted(level) for level in levels]
    result = {}
    for index in sorted(set().union(*(level.keys() for level in levels))):
        labels, ancestor_start = [], 0
        for level, order in reversed(list(zip(levels[1:], orders[1:], strict=True))):
            position = bisect_right(order, index) - 1
            start = order[position] if position >= 0 else None
            # Do not carry a subordinate parent across a later ancestor break.
            if start is None or start < ancestor_start:
                labels.append(_MISSING)
            else:
                labels.append(level[start] or _MISSING)
                ancestor_start = start
        labels.append(levels[0].get(index) or _MISSING)
        result[index] = " / ".join(labels)
    return result, ""


def _data_labels(element, prefix="数据标签"):
    lines = []
    for label in element.findall("c:dLbls/c:dLbl", _NS):
        text = _text(label)
        if text:
            point = label.find("c:idx", _NS)
            index = _index(point.get("val", "") if point is not None else "")
            lines.append(f"{prefix} {index + 1}：{text}")
    return lines


def _series_lines(series, ordinal):
    name = _text(series.find("c:tx", _NS))
    lines = [f"系列 {ordinal}：{name}"] if name else [f"系列 {ordinal}"]
    fields = []
    category = series.find("c:cat", _NS)
    if category is not None:
        values, number_format = _categories(category)
        fields.append(("类别", values))
        if number_format:
            lines.append(f"类别数字格式：{number_format}")
    for tag, label in (
        ("val", "数值"),
        ("xVal", "X"),
        ("yVal", "Y"),
        ("bubbleSize", "气泡大小"),
    ):
        source = series.find(f"c:{tag}", _NS)
        if source is None:
            continue
        cache = _cache(source)
        fields.append((label, _point_map(cache)))
        number_format = _format(cache)
        if number_format:
            lines.append(f"{label}数字格式：{number_format}")

    indices = sorted(set().union(*(values.keys() for _, values in fields)))
    for label, values in fields:
        if not values:
            lines.append(f"{label}：{_MISSING}")
    for index in indices:
        values = "；".join(f"{label}={points.get(index) or _MISSING}" for label, points in fields)
        lines.append(f"数据点 {index + 1}：{values}")
    data_labels = _data_labels(series)
    lines.extend(data_labels)
    if not indices and not name and not data_labels:
        return []
    return lines


def chart_text(shape):
    """Extract only this chart's saved XML; never open embedded/linked workbooks."""
    chart_reference = shape.element.find("a:graphic/a:graphicData/c:chart", _NS)
    if chart_reference is None:
        raise _invalid_chart()
    relationship_id = chart_reference.get(f"{{{_NS['r']}}}id")
    try:
        relationship = shape.part.rels[relationship_id]
        if relationship.is_external or relationship.reltype != _CHART_RELATIONSHIP:
            raise _invalid_chart()
        chart_space = relationship.target_part._element
    except (KeyError, AttributeError, TypeError):
        raise _invalid_chart() from None
    if chart_space.tag != f"{{{_NS['c']}}}chartSpace":
        raise _invalid_chart()
    chart = chart_space.find("c:chart", _NS)
    if chart is None:
        raise _invalid_chart()

    lines = []
    title = _text(chart.find("c:title", _NS))
    if title:
        lines.append(f"标题：{title}")
    plot_area = chart.find("c:plotArea", _NS)
    if plot_area is None:
        return "\n".join(lines)
    for axis, node in enumerate(
        [
            child
            for child in plot_area
            if child.tag.rsplit("}", 1)[-1] in {"catAx", "dateAx", "serAx", "valAx"}
        ],
        start=1,
    ):
        title = _text(node.find("c:title", _NS))
        if title:
            lines.append(f"坐标轴 {axis} 标题：{title}")
        number_format = node.find("c:numFmt", _NS)
        if number_format is not None and number_format.get("formatCode"):
            lines.append(f"坐标轴 {axis} 数字格式：{number_format.get('formatCode')}")
    for ordinal, series in enumerate(plot_area.findall("*/c:ser", _NS), start=1):
        lines.extend(_series_lines(series, ordinal))
    for plot in plot_area:
        lines.extend(_data_labels(plot, prefix="图表数据标签"))
    return "\n".join(lines)


def notes_text(slide):
    """Read the body placeholder only, without creating a missing notes part."""
    if not slide.has_notes_slide:
        return ""
    frame = slide.notes_slide.notes_text_frame
    return frame.text.strip() if frame is not None else ""
