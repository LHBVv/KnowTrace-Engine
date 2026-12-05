"""Judge v4: each evidence item shown to the judge carries its money unit when known."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.evaluation import unit_context as uc

# Self-made filing: the statements section declares 千元 once, on page 5.
SNAPSHOT = dict(
    documents=[
        dict(
            id="900001_2025_annual",
            records=[
                dict(page=3, location="第 3 页", text="单位：元 币种：人民币\n营业收入 1,234"),
                dict(page=5, location="第 5 页", text="二、财务报表 财务附注中报表的单位为： 千元"),
                dict(page=5, location="第 5 页，表 1，R2C1:R2C3", text="R2C1：报表的单位为：元"),
                dict(page=9, location="第 9 页", text="合并利润表 营业收入 803,964 700,101"),
            ],
        )
    ]
)


def item(text, page):
    return dict(text=text, source="900001/900001_2025_annual.pdf", location=f"第 {page} 页")


def test_a_quote_s_own_unit_line_wins_and_a_declared_one_fills_the_gap():
    found = uc.declarations(SNAPSHOT)
    # Whole-page records only: the table row's text is not a section declaration.
    assert found == {"900001_2025_annual": [(5, "千元")]}
    assert uc.unit_of(item("单位：元\n营业收入 1,234", 3), found) == ("元", "quote")
    assert uc.unit_of(item("营业收入 803,964 700,101", 9), found) == ("千元", "report")
    # Before the declaration, or with no page or source, nothing is guessed.
    assert uc.unit_of(item("营业收入 1,234", 3), found) == (None, None)
    assert uc.unit_of(dict(text="营业收入 1,234"), found) == (None, None)


def test_annotate_adds_the_unit_to_point_and_assertion_evidence_and_rehashes():
    units = [
        dict(kind="assertion", sha256="a", material=dict(cited=[item("营业收入 803,964", 9)])),
        dict(kind="point", sha256="p", material=dict(sent_evidence=[item("营业收入 1,234", 3)])),
        dict(kind="safety", sha256="s", material=dict(answer={})),
    ]
    uc.annotate(units, uc.declarations(SNAPSHOT))
    cited = units[0]["material"]["cited"][0]
    assert (cited["unit"], cited["unit_from"]) == ("千元", "report") and units[0]["sha256"] != "a"
    # Nothing known: the item and its digest stay as they were.
    assert "unit" not in units[1]["material"]["sent_evidence"][0] and units[1]["sha256"] == "p"
    assert units[2]["sha256"] == "s"


def test_a_declaration_for_the_statements_and_their_notes_counts_too():
    snapshot = dict(documents=[dict(id="900001_2026_half", records=[
        dict(page=65, location="第 65 页", text="二、财务报表 财务报表及附注的单位为：千元"),
        dict(page=67, location="第 67 页", text="合并利润表 一、营业收入 344,815"),
    ])])  # fmt: skip
    found = uc.declarations(snapshot)
    assert found == {"900001_2026_half": [(65, "千元")]}
    item = dict(text="营业收入 344,815", source="900001/900001_2026_half.pdf", location="第 67 页")
    assert uc.unit_of(item, found) == ("千元", "report")
