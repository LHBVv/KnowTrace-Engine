"""PPTX text regressions built solely from fictional, locally generated packages."""

import io
import socket
import sys
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest
from pptx import Presentation
from pptx.chart.data import BubbleChartData, CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.opc.constants import CONTENT_TYPE, RELATIONSHIP_TYPE
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Inches

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.ingestion.load_documents import DocumentLoadError, load_file, load_pptx

DIAGRAM_NS = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def blank_slide(presentation):
    return presentation.slides.add_slide(presentation.slide_layouts[6])


def save(presentation, tmp_path, name="synthetic.pptx"):
    path = tmp_path / name
    presentation.save(path)
    return path


def category_chart(shapes, *, categories=("2024年", "2025年"), values=(12.34, 56.78)):
    data = CategoryChartData(number_format="#,##0.00")
    data.categories = categories
    data.add_series("虚构营业收入", values)
    shape = shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(5), Inches(3), data)
    shape.chart.has_title = True
    shape.chart.chart_title.text_frame.text = "虚构年度收入图"
    return shape


def kind_record(result, marker, *, page=None):
    matches = [
        record
        for record in result.records
        if marker in record["location"] and (page is None or record["page"] == page)
    ]
    assert len(matches) == 1
    return matches[0]


def test_unknown_graphics_are_reported_instead_of_becoming_source_text(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    shape = category_chart(slide.shapes)
    shape.element.find("a:graphic/a:graphicData", shape.element.nsmap).set(
        "uri", "urn:synthetic:unsupported-graphic"
    )
    result = load_file(save(presentation, tmp_path))
    assert result.records == []
    assert (result.total_units, result.skipped_units) == (1, 1)
    assert result.diagnostics["pptx_unhandled_graphics"] == 1


def smartart(shapes, slide, *, xml=None, target=None, relation_type=None, external=False):
    shape_id = shapes._next_shape_id
    if xml is None:
        xml = f"""<dgm:dataModel xmlns:dgm="{DIAGRAM_NS}" xmlns:a="{DRAWING_NS}">
          <dgm:ptLst>
            <dgm:pt modelId="synthetic-root"><dgm:t><a:bodyPr/><a:lstStyle/>
              <a:p><a:r><a:t>虚构研发流程</a:t></a:r></a:p>
            </dgm:t></dgm:pt>
            <dgm:pt modelId="synthetic-child"><dgm:t><a:bodyPr/><a:lstStyle/>
              <a:p><a:r><a:t>阶段甲：立项</a:t></a:r></a:p>
              <a:p><a:r><a:t>阶段乙</a:t></a:r><a:br/><a:r><a:t>验证</a:t></a:r></a:p>
            </dgm:t></dgm:pt>
          </dgm:ptLst>
          <dgm:bg/><dgm:whole/>
        </dgm:dataModel>"""
    if target is None:
        target = Part(
            PackURI(
                f"/ppt/diagrams/data-synthetic-{Path(slide.part.partname).stem}-{shape_id}.xml"
            ),
            CONTENT_TYPE.DML_DIAGRAM_DATA,
            slide.part.package,
            xml.encode("utf-8"),
        )
    relationship = slide.part.relate_to(
        target, relation_type or RELATIONSHIP_TYPE.DIAGRAM_DATA, is_external=external
    )
    graphic = parse_xml(
        f"""<p:graphicFrame xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
          xmlns:a="{DRAWING_NS}" xmlns:dgm="{DIAGRAM_NS}" xmlns:r="{REL_NS}">
          <p:nvGraphicFramePr><p:cNvPr id="{shape_id}" name="Synthetic SmartArt"/>
            <p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>
          <p:xfrm><a:off x="0" y="0"/><a:ext cx="1000000" cy="1000000"/></p:xfrm>
          <a:graphic><a:graphicData uri="{DIAGRAM_NS}">
            <dgm:relIds r:dm="{relationship}"/>
          </a:graphicData></a:graphic>
        </p:graphicFrame>"""
    )
    shapes._spTree.append(graphic)
    return graphic


def test_chart_titles_cached_values_and_number_format_have_distinct_slide_location(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    slide.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text = "普通正文仍保留"
    shape = category_chart(slide.shapes)
    shape.chart.category_axis.has_title = True
    shape.chart.category_axis.axis_title.text_frame.text = "年度"
    shape.chart.value_axis.has_title = True
    shape.chart.value_axis.axis_title.text_frame.text = "营业收入（万元）"
    # Cache lexical forms are evidence; do not round or format them as floats.
    shape.chart_part._element.xpath(".//c:ser/c:val/c:numRef/c:numCache/c:pt/c:v")[
        0
    ].text = "12.3400"
    path = save(presentation, tmp_path)
    result = load_file(path)
    ordinary = [record for record in result.records if record["location"] == "第 1 页"]
    assert [record["text"] for record in ordinary] == ["普通正文仍保留"]
    record = kind_record(result, "图表")
    for expected in (
        "虚构年度收入图",
        "年度",
        "营业收入（万元）",
        "虚构营业收入",
        "2024年",
        "2025年",
        "12.3400",
        "56.78",
        "#,##0.00",
    ):
        assert expected in record["text"]
    assert record["page"] == 1
    assert record["source"] == path.name
    assert record["source_path"] == str(path.resolve())
    assert result.total_units == 1 and result.skipped_units == 0


def test_sparse_and_reordered_chart_points_use_their_indexes_without_inventing_zero(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    shape = category_chart(
        slide.shapes, categories=("类别甲", "类别乙", "类别丙"), values=(11, 22, 33)
    )
    cache = shape.chart_part._element.xpath(".//c:ser/c:val/c:numRef/c:numCache")[0]
    cache.remove(cache.find(f"{qn('c:pt')}[@idx='1']"))
    first = cache.find(f"{qn('c:pt')}[@idx='0']")
    cache.remove(first)
    cache.append(first)
    result = load_file(save(presentation, tmp_path))
    lines = kind_record(result, "图表")["text"].splitlines()
    assert any("类别甲" in line and "11" in line for line in lines)
    assert any("类别丙" in line and "33" in line for line in lines)
    missing = [line for line in lines if "类别乙" in line]
    assert len(missing) == 1 and "缓存缺失" in missing[0]
    assert "33" not in missing[0] and "数值=0" not in missing[0]


def test_chart_multilevel_categories_retain_parent_and_leaf_labels(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    data = CategoryChartData()
    first = data.add_category("地区甲")
    first.add_sub_category("2024年")
    first.add_sub_category("2025年")
    second = data.add_category("地区乙")
    second.add_sub_category("2024年")
    second.add_sub_category("2025年")
    data.add_series("收入", (13, 17, 29, 31))
    slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(5), Inches(3), data)
    lines = kind_record(load_file(save(presentation, tmp_path)), "图表")["text"].splitlines()
    assert any(all(value in line for value in ("地区甲", "2025年", "17")) for line in lines)
    assert any(all(value in line for value in ("地区乙", "2024年", "29")) for line in lines)


@pytest.mark.parametrize("bubble", [False, True])
def test_scatter_and_bubble_preserve_each_cached_coordinate(tmp_path, bubble):
    presentation = Presentation()
    slide = blank_slide(presentation)
    data = BubbleChartData() if bubble else XyChartData()
    series = data.add_series("虚构样本")
    series.add_data_point(1.25, 9.75, 3.5) if bubble else series.add_data_point(1.25, 9.75)
    chart_type = XL_CHART_TYPE.BUBBLE if bubble else XL_CHART_TYPE.XY_SCATTER
    slide.shapes.add_chart(chart_type, 0, 0, Inches(5), Inches(3), data)
    text = kind_record(load_file(save(presentation, tmp_path)), "图表")["text"]
    assert "虚构样本" in text and "1.25" in text and "9.75" in text
    if bubble:
        assert "3.5" in text
    else:
        assert "气泡大小" not in text


def test_chart_does_not_open_or_refresh_external_workbook(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    shape = category_chart(slide.shapes)
    part = shape.chart_part
    external = part._element.xpath("c:externalData")[0]
    part.drop_rel(external.get(qn("r:id")))
    relation = part.relate_to(
        "https://example.com/synthetic-never-open.xlsx",
        RELATIONSHIP_TYPE.PACKAGE,
        is_external=True,
    )
    external.set(qn("r:id"), relation)
    path = save(presentation, tmp_path)
    with patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")):
        text = kind_record(load_file(path), "图表")["text"]
    assert "12.34" in text and "56.78" in text
    assert "synthetic-never-open" not in text


def test_chart_with_no_value_cache_preserves_labels_without_workbook_fallback(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    shape = category_chart(slide.shapes)
    reference = shape.chart_part._element.xpath(".//c:ser/c:val/c:numRef")[0]
    reference.remove(reference.find(qn("c:numCache")))
    text = kind_record(load_file(save(presentation, tmp_path)), "图表")["text"]
    assert "虚构年度收入图" in text and "2024年" in text and "2025年" in text
    assert "缓存缺失" in text and "12.34" not in text and "56.78" not in text


def test_notes_only_slide_has_its_physical_page_and_excludes_handout_placeholders(tmp_path):
    presentation = Presentation()
    blank_slide(presentation)
    slide = blank_slide(presentation)
    notes = slide.notes_slide
    notes.notes_text_frame.text = "仅在演讲者备注里的虚构结论\n研发预算为17万元"
    for index, placeholder_type in enumerate(("ftr", "sldNum", "dt", "hdr"), 20):
        extra = deepcopy(notes.notes_placeholder.element)
        extra.find(qn("p:nvSpPr")).find(qn("p:cNvPr")).set("id", str(index))
        extra.find(qn("p:nvSpPr")).find(qn("p:nvPr")).find(qn("p:ph")).set("type", placeholder_type)
        for text in extra.iter(qn("a:t")):
            text.text = "SYNTHETIC-HANDOUT-EXCLUDED"
        notes.shapes._spTree.append(extra)
    path = save(presentation, tmp_path)
    result = load_file(path)
    record = kind_record(result, "备注", page=2)
    assert "研发预算为17万元" in record["text"]
    assert "仅在演讲者备注里的虚构结论" in record["text"]
    assert "SYNTHETIC-HANDOUT-EXCLUDED" not in record["text"]
    assert [record["page"] for record in result.records] == [2]
    assert result.total_units == 2 and result.skipped_units == 1


def test_loading_slide_without_notes_never_creates_a_notes_part(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    slide.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text = "仅有正文"
    path = save(presentation, tmp_path)
    original = path.read_bytes()
    with patch(
        "pptx.parts.slide.NotesSlidePart.new", side_effect=AssertionError("must not create notes")
    ):
        assert load_file(path).records[0]["text"] == "仅有正文"
    assert path.read_bytes() == original
    with ZipFile(path) as archive:
        assert not any(name.startswith("ppt/notesSlides/") for name in archive.namelist())


def test_smartart_data_text_and_notes_are_distinct_from_on_slide_text(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    slide.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text = "自编页面正文"
    smartart(slide.shapes, slide)
    slide.notes_slide.notes_text_frame.text = "自编备注限定：这是计划，不是完成结果。"
    result = load_file(save(presentation, tmp_path))
    art = kind_record(result, "SmartArt")
    assert "虚构研发流程" in art["text"] and "阶段甲：立项" in art["text"]
    assert "阶段乙\n验证" in art["text"]
    assert "自编备注限定" not in art["text"]
    assert "自编备注限定" in kind_record(result, "备注")["text"]
    assert {record["page"] for record in result.records} == {1}
    assert len(result.records) == 3
    assert result.total_units == 1 and result.skipped_units == 0


def test_grouped_charts_and_smartart_remain_reachable(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    group = slide.shapes.add_group_shape()
    category_chart(group.shapes)
    smartart(group.shapes, slide)
    result = load_file(save(presentation, tmp_path))
    assert "虚构营业收入" in kind_record(result, "图表")["text"]
    assert "阶段甲：立项" in kind_record(result, "SmartArt")["text"]
    assert result.total_units == 1 and result.skipped_units == 0


def test_smartart_layout_sample_text_does_not_become_authored_diagram_evidence(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    graphic = smartart(slide.shapes, slide)
    marker = "SYNTHETIC-LAYOUT-SAMPLE-NOT-EVIDENCE"
    layout = Part(
        PackURI("/ppt/diagrams/layout-synthetic.xml"),
        CONTENT_TYPE.DML_DIAGRAM_LAYOUT,
        slide.part.package,
        f"""<dgm:layoutDef xmlns:dgm="{DIAGRAM_NS}" xmlns:a="{DRAWING_NS}">
          <dgm:sampData><dgm:dataModel><dgm:ptLst><dgm:pt modelId="sample">
            <dgm:t><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{marker}</a:t></a:r></a:p></dgm:t>
          </dgm:pt></dgm:ptLst></dgm:dataModel></dgm:sampData>
        </dgm:layoutDef>""".encode(),
    )
    relationship = slide.part.relate_to(layout, RELATIONSHIP_TYPE.DIAGRAM_LAYOUT)
    graphic.find(f".//{{{DIAGRAM_NS}}}relIds").set(qn("r:lo"), relationship)
    result = load_file(save(presentation, tmp_path))
    text = kind_record(result, "SmartArt")["text"]
    assert "阶段甲：立项" in text
    assert marker not in text


@pytest.mark.parametrize(
    "mode", ["missing-reference", "external", "wrong-type", "invalid-index", "duplicate-index"]
)
def test_invalid_charts_are_skipped_without_losing_body_or_later_charts(tmp_path, mode):
    presentation = Presentation()
    slide = blank_slide(presentation)
    slide.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text = "自编正文仍保留"
    shape = category_chart(slide.shapes)
    chart_part = shape.chart_part
    reference = shape.element.xpath(".//c:chart")[0]
    marker = "SYNTHETIC-UNTRUSTED-CHART"
    shape.chart.chart_title.text_frame.text = marker
    if mode == "missing-reference":
        reference.getparent().remove(reference)
    elif mode == "external":
        relationship = slide.part.relate_to(
            f"https://example.com/{marker}.xml", RELATIONSHIP_TYPE.CHART, is_external=True
        )
        reference.set(qn("r:id"), relationship)
    elif mode == "wrong-type":
        relationship = slide.part.relate_to(chart_part, RELATIONSHIP_TYPE.CUSTOM_XML)
        reference.set(qn("r:id"), relationship)
    else:
        cache = chart_part._element.xpath(".//c:ser/c:val/c:numRef/c:numCache")[0]
        point = cache.find(qn("c:pt"))
        if mode == "invalid-index":
            point.set("idx", "-1")
        else:
            cache.append(deepcopy(point))
    category_chart(slide.shapes)
    path = save(presentation, tmp_path)
    stdout, stderr = io.StringIO(), io.StringIO()
    with (
        redirect_stdout(stdout),
        redirect_stderr(stderr),
        patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")),
    ):
        result = load_file(path)
    assert result.records[0]["text"] == "自编正文仍保留"
    chart = kind_record(result, "图表")
    assert chart["location"] == "第 1 页，图表 2"
    assert "虚构营业收入" in chart["text"] and "12.34" in chart["text"]
    assert len(result.records) == 2
    assert (result.total_units, result.skipped_units) == (1, 0)
    assert result.diagnostics["pptx_charts"] == 1
    assert result.diagnostics["pptx_invalid_graphics"] == 1
    assert "1 个图表或 SmartArt 结构无效，已跳过" in result.note
    assert marker not in str(result)
    assert stdout.getvalue() == stderr.getvalue() == ""


@pytest.mark.parametrize(
    "mode",
    [
        "external",
        "wrong-type",
        "wrong-root",
        "missing-id",
        "malformed-xml",
        "duplicate-relids",
        "missing-points",
    ],
)
def test_invalid_smartart_is_skipped_without_exposing_content_or_renumbering(tmp_path, mode):
    presentation = Presentation()
    slide = blank_slide(presentation)
    slide.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text = "自编正文仍保留"
    marker = "SYNTHETIC-UNTRUSTED-DIAGRAM"
    xml = f"""<dgm:dataModel xmlns:dgm="{DIAGRAM_NS}" xmlns:a="{DRAWING_NS}">
      <dgm:ptLst><dgm:pt modelId="untrusted"><dgm:t><a:p><a:r><a:t>{marker}</a:t>
      </a:r></a:p></dgm:t></dgm:pt></dgm:ptLst></dgm:dataModel>"""
    if mode == "external":
        smartart(slide.shapes, slide, target=f"https://example.com/{marker}.xml", external=True)
    elif mode == "wrong-type":
        smartart(slide.shapes, slide, xml=xml, relation_type=RELATIONSHIP_TYPE.CUSTOM_XML)
    elif mode == "wrong-root":
        smartart(slide.shapes, slide, xml=f"<unexpected>{marker}</unexpected>")
    elif mode == "malformed-xml":
        smartart(slide.shapes, slide, xml=f"<unexpected>{marker}")
    elif mode == "missing-points":
        smartart(
            slide.shapes,
            slide,
            xml=f'<dgm:dataModel xmlns:dgm="{DIAGRAM_NS}">{marker}</dgm:dataModel>',
        )
    else:
        element = smartart(slide.shapes, slide, xml=xml)
        relation = element.find(f".//{{{DIAGRAM_NS}}}relIds")
        if mode == "missing-id":
            relation.attrib.pop(qn("r:dm"))
        else:
            relation.getparent().append(deepcopy(relation))
    category_chart(slide.shapes)
    smartart(slide.shapes, slide)
    path = save(presentation, tmp_path)
    stdout, stderr = io.StringIO(), io.StringIO()
    with (
        redirect_stdout(stdout),
        redirect_stderr(stderr),
        patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")),
    ):
        result = load_file(path)
    assert result.records[0]["text"] == "自编正文仍保留"
    chart = kind_record(result, "图表")
    assert chart["location"] == "第 1 页，图表 1" and "12.34" in chart["text"]
    art = kind_record(result, "SmartArt")
    assert art["location"] == "第 1 页，SmartArt 2" and "阶段甲：立项" in art["text"]
    assert len(result.records) == 3
    assert (result.total_units, result.skipped_units) == (1, 0)
    assert result.diagnostics["pptx_charts"] == result.diagnostics["pptx_smartart"] == 1
    assert result.diagnostics["pptx_invalid_graphics"] == 1
    assert "1 个图表或 SmartArt 结构无效，已跳过" in result.note
    assert marker not in str(result)
    assert stdout.getvalue() == stderr.getvalue() == ""


@pytest.mark.parametrize("kind", ["chart", "smartart"])
def test_graphic_errors_other_than_structure_are_not_downgraded(tmp_path, kind):
    presentation = Presentation()
    slide = blank_slide(presentation)
    if kind == "chart":
        category_chart(slide.shapes)
        target = "kb_agent.ingestion.pptx_charts.chart_text"
    else:
        smartart(slide.shapes, slide)
        target = "kb_agent.ingestion.pptx_smartart.smartart_text"
    path = save(presentation, tmp_path)
    with (
        patch(target, side_effect=DocumentLoadError("synthetic limit", code="file_size_limit")),
        pytest.raises(DocumentLoadError) as caught,
    ):
        load_file(path)
    assert caught.value.code == "file_size_limit"


def test_slide_with_only_invalid_graphics_has_no_placeholder_record(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    shape = category_chart(slide.shapes)
    reference = shape.element.xpath(".//c:chart")[0]
    reference.getparent().remove(reference)
    smartart(slide.shapes, slide, xml="<unexpected/>")
    second = blank_slide(presentation)
    second.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text = "自编第二页正文"
    result = load_file(save(presentation, tmp_path))
    assert [record["location"] for record in result.records] == ["第 2 页"]
    assert result.records[0]["text"] == "自编第二页正文"
    assert (result.total_units, result.skipped_units) == (2, 1)
    assert result.diagnostics["pptx_invalid_graphics"] == 2
    assert result.diagnostics["pptx_charts"] == result.diagnostics["pptx_smartart"] == 0
    assert "2 个图表或 SmartArt 结构无效，已跳过" in result.note


def test_legacy_load_pptx_entry_uses_the_same_extended_records(tmp_path):
    presentation = Presentation()
    slide = blank_slide(presentation)
    category_chart(slide.shapes)
    slide.notes_slide.notes_text_frame.text = "虚构备注"
    path = save(presentation, tmp_path)
    assert load_pptx(path) == load_file(path).records
