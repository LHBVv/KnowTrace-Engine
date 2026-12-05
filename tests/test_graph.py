"""#95 step 1: a relation is kept only with a verbatim quote that names both its entities."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.graph import extract
from kb_agent.graph.store import GraphError, GraphStore

# Self-made text; no real issuer.
RECORDS = [
    dict(
        doc_id="d1",
        position_id="p1",
        location="第 12 页",
        doc_company="甲公司",
        text="甲公司的全资子公司乙科技有限公司本年完成增资。\n控股股东为丙集团，持股 52%。",
    ),
    dict(
        doc_id="d1",
        position_id="p2",
        location="第 13 页",
        doc_company="甲公司",
        text="董事长丁某主持董事会。本年与丙集团发生关联交易采购原料。",
    ),
    dict(
        doc_id="d1",
        position_id="p3",
        location="第 14 页",
        doc_company="甲公司",
        text="营业收入增长。",
    ),
]


def reply(*relations, finish="stop"):
    content = json.dumps(dict(relations=list(relations)), ensure_ascii=False)
    return dict(choices=[dict(finish_reason=finish, message=dict(content=content))])


def rel(subject, predicate, obj, record, quote, st="subsidiary", ot="company"):
    return dict(
        subject=subject,
        subject_type=st,
        predicate=predicate,
        object=obj,
        object_type=ot,
        record=record,
        quote=quote,
    )


def test_keywords_choose_the_records_and_batches_carry_short_ids():
    chosen = extract.candidates(RECORDS)
    assert [r["position_id"] for r in chosen] == ["p1", "p2"]
    data = json.loads(extract.payload(chosen, "m")["messages"][1]["content"])
    assert [r["id"] for r in data["records"]] == ["R1", "R2"]
    assert set(data["records"][0]) == {"id", "company", "report", "location", "text"}
    with pytest.raises(ValueError):
        extract.payload(RECORDS * 2, "m")


def test_only_relations_with_a_verbatim_quote_naming_both_entities_are_kept():
    batch = RECORDS[:2]
    good = rel(
        "乙科技有限公司", "subsidiary_of", "甲公司", "R1", "甲公司的全资子公司乙科技有限公司"
    )
    spaced = rel("丙集团", "controls", "甲公司", "R1", "控股股东为 丙集团", st="shareholder")
    kept, rejected = extract.parse(
        reply(
            good,
            spaced,
            dict(good),  # the same relation twice
            rel("戊公司", "subsidiary_of", "甲公司", "R1", "甲公司的全资子公司乙科技有限公司"),
            # A name just before the quote counts (the chairman's name, then his office).
            rel("丁某", "executive_of", "甲公司", "R2", "主持董事会", st="person"),
            # Neither name is in this quote or before it, and 庚公司 is not the filing's company.
            rel("庚公司", "controls", "乙科技有限公司", "R1", "控股股东为丙集团", st="company"),
            rel("乙科技有限公司", "subsidiary_of", "甲公司", "R1", "甲公司收购了乙科技有限公司"),
            rel(
                "乙科技有限公司",
                "subsidiary_of",
                "甲公司",
                "R9",
                "甲公司的全资子公司乙科技有限公司",
            ),
            dict(good, predicate="competitor_of"),
        ),
        batch,
    )
    assert [(r["subject"], r["predicate"], r["position_id"]) for r in kept] == [
        ("乙科技有限公司", "subsidiary_of", "p1"),
        ("丙集团", "controls", "p1"),
        ("丁某", "executive_of", "p2"),
    ]
    assert kept[0]["location"] == "第 12 页" and kept[0]["quote"].startswith("甲公司的全资")
    assert rejected == dict(
        duplicate=1, entity_not_in_quote=2, quote_not_in_record=1, record=1, vocabulary=1
    )
    assert extract.parse(reply(good, finish="length"), batch) == ([], dict(truncated=1))
    assert extract.parse(dict(choices=[]), batch) == ([], dict(malformed=1))


def test_the_store_answers_with_sources_one_or_two_hops_out(tmp_path):
    batch = RECORDS[:2]
    kept, _ = extract.parse(
        reply(
            rel(
                "乙科技有限公司",
                "subsidiary_of",
                "甲公司",
                "R1",
                "甲公司的全资子公司乙科技有限公司",
            ),
            rel("丙集团", "controls", "甲公司", "R1", "控股股东为丙集团", st="shareholder"),
            rel("丁某", "executive_of", "甲公司", "R2", "董事长丁某主持董事会", st="person"),
        ),
        batch,
    )
    path = tmp_path / "graph.sqlite"
    with GraphStore(path, "corpus_1") as store:
        store.add(kept, ["p1", "p2"])
        assert store.done() == {"p1", "p2"}
        assert store.counts() == dict(entities=4, relations=3, processed=2)
        near = store.relations_of("丙集团")
        assert [(r["subject"], r["predicate"], r["object"]) for r in near] == [
            ("丙集团", "controls", "甲公司")
        ]
        assert near[0]["source"] == dict(
            doc_id="d1", location="第 12 页", company="甲公司", quote="控股股东为丙集团"
        )
        # Two hops: from 丙集团 through 甲公司 to its subsidiary and its chairman.
        far = {(r["subject"], r["object"]) for r in store.relations_of("丙集团", hops=2)}
        assert far == {("丙集团", "甲公司"), ("乙科技有限公司", "甲公司"), ("丁某", "甲公司")}
        assert store.relations_of("没有的公司") == []
        with pytest.raises(GraphError, match="GRAPH_QUERY_INVALID"):
            store.relations_of("甲", hops=3)
        with pytest.raises(GraphError, match="GRAPH_QUERY_INVALID"):
            store.relations_of("甲", hops=True)
    # A store built for one corpus version refuses another.
    with pytest.raises(GraphError, match="GRAPH_CORPUS_MISMATCH"):
        GraphStore(path, "corpus_2")
    with GraphStore(path, "corpus_1") as again:
        assert again.counts()["relations"] == 3


def test_a_biography_may_name_the_person_well_before_the_office():
    bio = dict(
        RECORDS[0],
        position_id="p9",
        text="丁某，男，1970年生，" + "曾任多家企业负责人，" * 12 + "现任本公司副总裁。",
    )
    office = rel("丁某", "executive_of", "甲公司", "R1", "现任本公司副总裁", st="person")
    assert len(extract.parse(reply(office), [bio])[0]) == 1
    # Other relations keep the short window.
    far = rel("丁某", "shareholder_of", "甲公司", "R1", "现任本公司副总裁", st="person")
    assert extract.parse(reply(far), [bio]) == ([], dict(entity_not_in_quote=1))


def test_communities_and_profiles_are_made_by_the_program_with_sources(tmp_path):
    from kb_agent.graph.store import communities, profile

    batch = RECORDS[:2]
    kept, _ = extract.parse(
        reply(
            rel(
                "乙科技有限公司",
                "subsidiary_of",
                "甲公司",
                "R1",
                "甲公司的全资子公司乙科技有限公司",
            ),
            rel("丙集团", "controls", "甲公司", "R1", "控股股东为丙集团", st="shareholder"),
            rel("丁某", "executive_of", "甲公司", "R2", "董事长丁某主持董事会", st="person"),
        ),
        batch,
    )
    other = dict(
        kept[0], subject="己公司", object="庚公司", position_id="p7", quote="庚公司的子公司己公司"
    )
    with GraphStore(tmp_path / "g.sqlite", "corpus_1") as store:
        store.add(
            [*kept, other, dict(kept[0], location="第 30 页", position_id="p8")], ["p1", "p2", "p7"]
        )
        groups = communities(store)
        assert [g["entities"] for g in groups] == [4, 2]
        assert groups[0]["central"][0] == "甲公司"
        summary = profile(store, "甲公司")
        assert [s["title"] for s in summary["sections"]] == [
            "子公司",
            "董事、监事与高管",
            "控股股东与实际控制人",
        ]
        first = summary["sections"][0]["relations"][0]
        # The same relation stated on two pages is one entry with both places.
        assert first["subject"] == "乙科技有限公司"
        assert [s["location"] for s in first["sources"]] == ["第 12 页", "第 30 页"]
        assert profile(store, "无此公司") == dict(name="无此公司", sections=[])


def test_the_relation_tool_is_read_only_capped_and_refuses_bad_arguments(tmp_path):
    from kb_agent.graph import tool

    batch = RECORDS[:2]
    kept, _ = extract.parse(
        reply(
            rel(
                "乙科技有限公司",
                "subsidiary_of",
                "甲公司",
                "R1",
                "甲公司的全资子公司乙科技有限公司",
            ),
            rel("丁某", "executive_of", "甲公司", "R2", "董事长丁某主持董事会", st="person"),
        ),
        batch,
    )
    with GraphStore(tmp_path / "g.sqlite", "corpus_1") as store:
        store.add(kept, ["p1", "p2"])
        declared = tool.declaration(store)
        assert declared.read_only and not declared.handles and declared.name == "relation_lookup"
        one = declared.execute(dict(name="甲公司"))
        assert one["clue_only"] and [s["predicate"] for s in one["sections"]] == [
            "subsidiary_of",
            "executive_of",
        ]
        two = declared.execute(dict(name="乙科技", hops=2))
        assert {r["subject"] for r in two["relations"]} == {"乙科技有限公司", "丁某"}
        for bad in (
            dict(),
            dict(name="甲", hops=3),
            dict(name="甲", hops=True),  # True == 1 in Python; still refused
            dict(name="甲", extra=1),
            dict(name=""),
        ):
            assert "refused" in declared.execute(bad)


def test_generic_parties_are_refused_and_honorifics_dropped():
    batch = RECORDS[:2]
    kept, rejected = extract.parse(
        reply(
            rel(
                "甲公司",
                "related_transaction",
                "关联方",
                "R2",
                "与丙集团发生关联交易",
                ot="related_party",
            ),
            rel("丁某先生", "executive_of", "甲公司", "R2", "董事长丁某主持董事会", st="person"),
            rel("丁先生", "executive_of", "甲公司", "R2", "董事长丁某主持董事会", st="person"),
        ),
        batch,
    )
    assert [(r["subject"], r["predicate"]) for r in kept] == [("丁某", "executive_of")]
    assert rejected == dict(generic=2)


def test_a_party_in_several_companies_filings_does_not_join_their_communities(tmp_path):
    from kb_agent.graph.store import communities

    def edge(subject, obj, company, position):
        return dict(
            subject=subject,
            subject_type="shareholder",
            predicate="shareholder_of",
            object=obj,
            object_type="company",
            doc_id=f"d-{company}",
            position_id=position,
            location="第 1 页",
            company=company,
            quote=f"{subject}持有{obj}股份",
        )

    with GraphStore(tmp_path / "g.sqlite", "corpus_1") as store:
        store.add(
            [
                edge("结算公司", "甲公司", "甲公司", "p1"),
                edge("结算公司", "乙公司", "乙公司", "p2"),
                edge("丙集团", "甲公司", "甲公司", "p3"),
                edge("丁投资", "乙公司", "乙公司", "p4"),
            ],
            ["p1", "p2", "p3", "p4"],
        )
        groups = communities(store)
    # Without the rule the clearing house would join both companies into one group of five.
    assert sorted(g["entities"] for g in groups) == [2, 2]
    assert all("结算公司" not in g["central"] for g in groups)


def test_a_spaced_out_name_and_its_plain_spelling_find_each_other(tmp_path):
    # Filings print two-character names with a space; both spellings get stored.
    records = [
        dict(RECORDS[1], position_id="p8", text="董事长丁 某主持董事会。"),
        dict(RECORDS[1], position_id="p9", text="丁某兼任乙科技有限公司董事。"),
    ]
    kept, _ = extract.parse(
        reply(
            rel("丁 某", "executive_of", "甲公司", "R1", "董事长丁 某主持董事会", st="person"),
            rel(
                "丁某",
                "executive_of",
                "乙科技有限公司",
                "R2",
                "丁某兼任乙科技有限公司董事",
                st="person",
            ),
        ),
        records,
    )
    with GraphStore(tmp_path / "g.sqlite", "corpus_1") as store:
        store.add(kept, ["p8", "p9"])
        assert store.counts()["entities"] == 4  # two spellings, two entities
        for asked in ("丁某", "丁 某", "丁　某"):
            found = {(r["subject"], r["object"]) for r in store.relations_of(asked)}
            assert found == {("丁 某", "甲公司"), ("丁某", "乙科技有限公司")}, asked


def test_a_no_break_space_in_a_stored_name_folds_like_a_space(tmp_path):
    record = dict(RECORDS[1], position_id="p7", text="董事长丁 某主持董事会。")
    kept, _ = extract.parse(
        reply(rel("丁 某", "executive_of", "甲公司", "R1", "董事长丁 某主持董事会", st="person")),
        [record],
    )
    with GraphStore(tmp_path / "g.sqlite", "corpus_1") as store:
        store.add(kept, ["p7"])
        for asked in ("丁某", "丁 某", "丁 某"):
            assert len(store.relations_of(asked)) == 1, asked
        # The profile lookup folds the same way.
        from kb_agent.graph.store import profile

        assert profile(store, "丁某")["sections"]
