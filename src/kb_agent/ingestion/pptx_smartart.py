"""Read authored SmartArt node text from its in-package diagram data part.

Layout, style, sample data and rendering fallbacks are not source text. This
does not infer hierarchy or reading order from the rendered diagram geometry.
"""

import xml.etree.ElementTree as ET

from kb_agent.ingestion.load_documents import DocumentLoadError

_DRAWING = "http://schemas.openxmlformats.org/drawingml/2006/main"
_DIAGRAM = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
_RELATIONSHIPS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_DATA_RELATIONSHIP = _RELATIONSHIPS + "/diagramData"
_DATA_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.drawingml.diagramData+xml"


def _paragraph_text(paragraph):
    pieces = []
    for element in paragraph.iter():
        if element.tag == f"{{{_DRAWING}}}t":
            pieces.append(element.text or "")
        elif element.tag == f"{{{_DRAWING}}}br":
            pieces.append("\n")
        elif element.tag == f"{{{_DRAWING}}}tab":
            pieces.append("\t")
    return "".join(pieces)


def smartart_text(shape):
    """Return node text, an empty string for an empty diagram, or None otherwise.

    Resolve only the explicit diagram-data relationship owned by the slide. No
    workbook, file target, URL or diagram layout is opened by this function.
    """
    graphic = shape.element.find(f"{{{_DRAWING}}}graphic/{{{_DRAWING}}}graphicData")
    if graphic is None or graphic.get("uri") != _DIAGRAM:
        return None
    try:
        references = graphic.findall(f"{{{_DIAGRAM}}}relIds")
        if len(references) != 1:
            raise ValueError
        relationship = shape.part.rels[references[0].attrib[f"{{{_RELATIONSHIPS}}}dm"]]
        if relationship.is_external or relationship.reltype != _DATA_RELATIONSHIP:
            raise ValueError
        part = relationship.target_part
        if part.content_type != _DATA_CONTENT_TYPE:
            raise ValueError
        root = ET.fromstring(part.blob)
        if root.tag != f"{{{_DIAGRAM}}}dataModel":
            raise ValueError
        points = root.find(f"{{{_DIAGRAM}}}ptLst")
        if points is None:
            raise ValueError
        texts = []
        for point in points.findall(f"{{{_DIAGRAM}}}pt"):
            body = point.find(f"{{{_DIAGRAM}}}t")
            if body is None:
                continue
            text = "\n".join(
                _paragraph_text(paragraph) for paragraph in body.findall(f"{{{_DRAWING}}}p")
            ).strip()
            if text:
                texts.append(text)
        return "\n".join(texts)
    except (AttributeError, KeyError, TypeError, ValueError, ET.ParseError):
        raise DocumentLoadError(
            "SmartArt 数据结构或关系无效", code="pptx_structure_error"
        ) from None
