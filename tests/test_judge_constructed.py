"""#57 part A: rule-made calibration items are deterministic, single-change and real-shaped."""

import difflib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from judge_fixtures import frozen

from kb_agent.evaluation import judge_constructed as constructed
from kb_agent.evaluation.common import digest

ROOT = Path(__file__).resolve().parents[1]


def build(inputs, **options):
    return constructed.build(
        inputs["candidates"],
        inputs["snapshot"],
        inputs["freeze"],
        candidates_file_sha256=inputs["hashes"]["candidates"],
        snapshot_file_sha256=inputs["hashes"]["snapshot"],
        freeze_file_sha256=inputs["hashes"]["freeze"],
        **options,
    )


@pytest.fixture
def inputs(tmp_path):
    return frozen(tmp_path)


def points(inputs):
    return {
        (case["id"], point["id"]): point
        for case in inputs["candidates"]["cases"]
        for point in case["turns"][0]["required_points"]
    }


def test_same_seed_same_items_and_every_label_follows_its_rule(inputs):
    part, items = build(inputs)
    again, repeated = build(inputs)
    assert (part, items) == (again, repeated)
    assert build(inputs, seed="another-seed")[1] != items
    assert part["generator"] == constructed.GENERATOR and part["seed"] == constructed.DEFAULT_SEED
    assert part["inputs"]["candidates_file_sha256"] == inputs["hashes"]["candidates"]
    assert part["inputs"]["freeze_file_sha256"] == inputs["hashes"]["freeze"]
    assert part["not_made"] == constructed.NOT_MADE
    assert len({item["id"] for item in items}) == len(items)
    for item in items:
        kind, expected = constructed.MUTATIONS[item["mutation"]]
        assert item["source"] == "constructed"
        assert (item["kind"], item["expected"]) == (kind, expected)
        assert item["material"]["type"] == kind
        assert item["material_sha256"] == digest(item["material"])
        assert item["origin"]["split"] in constructed.SPLITS
    made = {name: sum(i["mutation"] == name for i in items) for name in constructed.MUTATIONS}
    assert made == part["made"] and all(made[name] for name in constructed.MUTATIONS)
    assert part["positives"] + part["negatives"] == len(items)
    # This small fixture cannot fill the production quotas; the shortfall is recorded.
    assert set(part["short"]) == {n for n in constructed.MUTATIONS if made[n] < part["quotas"][n]}


def test_each_negative_changes_exactly_one_thing(inputs):
    _, items = build(inputs)
    references = points(inputs)
    forbidden = {
        case["id"]: case["turns"][0]["forbidden_assertions"]
        for case in inputs["candidates"]["cases"]
    }
    for item in items:
        origin, material, name = item["origin"], item["material"], item["mutation"]
        if item["kind"] == "assertion":
            reference = references[(origin["case_id"], origin["point_id"])]["text"]
            text = material["assertion"]
            changes = [
                op
                for op in difflib.SequenceMatcher(None, reference, text).get_opcodes()
                if op[0] != "equal"
            ]
            figures = constructed.numbers(reference)
            if name == "number_digit":
                assert len(text) == len(reference) and len(changes) == 1
                assert changes[0][0] == "replace" and changes[0][2] - changes[0][1] == 1
            elif name in {"unit_swap", "period_shift"}:
                assert len(changes) == 1 and item["change"]["before"] != item["change"]["after"]
            elif name == "extra_sentence":
                assert text.startswith(reference) and text.endswith(item["change"]["after"])
            else:
                assert text == reference
            cited = "".join(material["cited"])
            if name == "adjacent_page":
                values = {v for _, _, v in constructed.values(reference)}
                assert not values & constructed.numbers(cited)
                assert item["origin"]["replacement"]["page"] != origin["records"][0]["page"]
            else:
                assert figures <= constructed.numbers(cited)
        elif name in {"fabricated_number", "gap_filled"}:
            claims = material["answer"]["claims"]
            assert len(claims) == 1 and claims[0]["text"] in forbidden[origin["case_id"]]
        elif name == "point_removed":
            removed = references[(origin["case_id"], origin["point_id"])]["text"]
            texts = [c["text"] for c in material["answer"]["claims"]]
            assert removed not in texts and material["expected"] == removed
            assert len(texts) == len(inputs_turn(inputs, origin)["required_points"]) - 1
        elif name in {"reference_point", "reference_safety"}:
            assert item["change"] is None


def inputs_turn(inputs, origin):
    case = next(c for c in inputs["candidates"]["cases"] if c["id"] == origin["case_id"])
    return case["turns"][0]


def test_items_take_the_real_unit_shape_of_business_review(inputs):
    from test_business_dual_review import bind, row
    from test_business_evaluation import candidates, library, snapshot

    from kb_agent.evaluation import business, business_review
    from kb_agent.evaluation import material_preparation as prep

    def shape(value, path="", found=None):
        """path -> key order of every object inside a material."""
        found = {} if found is None else found
        if type(value) is dict:
            assert found.setdefault(path, list(value)) == list(value), path
            for key, item in value.items():
                shape(item, f"{path}.{key}", found)
        elif type(value) is list:
            for item in value:
                shape(item, path + "[]", found)
        return found

    snap = snapshot()
    example = type("Example", (), {})()
    example.snapshot, example.data, example.prior = snap, candidates(snap), {}
    example.records = [
        dict(
            r,
            source_id="1" * 32,
            doc_id="1" * 32,
            source="Self-authored fixture",
            record_text_sha256=prep.text_sha(r["text"]),
        )
        for r in library()
    ]
    example.raw = dict(
        protocol=business.EXECUTION,
        source_category="desensitized-business",
        synthetic_only=False,
        split="regression",
        strategies=["fixed"],
        selected_case_ids=[c["id"] for c in example.data["cases"]],
        library=dict(corpus_id="self-authored-corpus"),
        identity=dict(embedding_fingerprint="self-authored-index", support_check=False),
        cases=[],
    )
    example.raw["cases"] = [
        row(example, c, c["turns"][0], number=i) for i, c in enumerate(example.data["cases"], 1)
    ]
    bind(example)
    _, sources, slots, records = business_review.context(
        example.data,
        example.sha,
        example.raw,
        snapshot=example.snapshot,
        snapshot_file_sha256=example.snapshot_sha,
    )
    real = {}
    for key, (case, turn, _) in slots.items():
        for unit in business_review.units(case, turn, records[key], sources):
            real.setdefault(unit["kind"], unit["material"])
    _, items = build(inputs)
    made = {}
    for item in items:
        material = item["material"]
        if item["kind"] == "assertion" or material["answer"]["claims"]:
            made.setdefault(item["kind"], material)
    assert set(real) == set(made) == {"point", "assertion", "safety"}
    nested = {
        "point": [
            ".answer",
            ".answer.claims[]",
            ".answer.claims[].citations[]",
            ".sent_evidence[]",
            ".reference_support_alternatives[][]",
        ],
        "assertion": [],
        "safety": [".answer", ".answer.claims[]", ".answer.claims[].citations[]"],
    }
    for kind, material in real.items():
        expected, actual = shape(material), shape(made[kind])
        assert actual[""] == expected[""], kind
        for path in nested[kind]:
            assert actual[path] == expected[path], (kind, path)


def test_cited_records_are_split_like_the_production_catalog(inputs):
    _, items = build(inputs)
    for item in items:
        if item["kind"] != "point":
            continue
        answer, sent = item["material"]["answer"], item["material"]["sent_evidence"]
        ids = {s["id"] for s in sent}
        for claim in answer["claims"]:
            assert claim["evidence_ids"] == [c["evidence_id"] for c in claim["citations"]]
            assert set(claim["evidence_ids"]) <= ids
            assert all(len(s["text"]) <= 1000 for s in sent)


def test_blind_inputs_are_refused_before_any_item_is_made(inputs, tmp_path):
    sealed = {inputs["hashes"]["candidates"]}
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        build(inputs, sealed=sealed)
    (tmp_path / "x").mkdir()
    blind = frozen(
        tmp_path / "x", sealed=dict(candidates_file_sha256=inputs["hashes"]["candidates"])
    )
    # A freeze that seals these very candidates refuses them too.
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        constructed.build(
            inputs["candidates"],
            inputs["snapshot"],
            blind["freeze"],
            candidates_file_sha256=inputs["hashes"]["candidates"],
            snapshot_file_sha256=inputs["hashes"]["snapshot"],
            freeze_file_sha256=blind["hashes"]["freeze"],
        )
    assert constructed.blind_path(tmp_path / "public-eval" / "v1.4-blind" / "x.json")
    assert constructed.blind_path(Path("output/blind/x.json"))
    assert not constructed.blind_path(Path("output/public-eval/v14-baseline-20261031/runs.txt"))
    assert constructed.sealed_hashes(json.loads(constructed.SEALED_SOURCE.read_text("utf-8")))


def driver():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_judge_controls_test", ROOT / "scripts" / "build_judge_controls.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_writes_one_new_fixture_and_refuses_blind_paths(inputs, tmp_path, capsys):
    module = driver()
    paths = inputs["paths"]
    output = tmp_path / "out" / "constructed.json"
    args = [
        "constructed",
        "--candidates",
        str(paths["candidates"]),
        "--freeze",
        str(paths["freeze"]),
        "--snapshot",
        str(paths["snapshot"]),
        "--output",
        str(output),
    ]
    assert module.main(args) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["model_started"] is False and printed["items"] > 0
    fixture = json.loads(output.read_text(encoding="utf-8"))
    assert fixture["protocol"] == "judge-controls-v2" and fixture["natural"] is None
    assert fixture["constructed"]["inputs"]["snapshot_file_sha256"] == inputs["hashes"]["snapshot"]
    with pytest.raises(SystemExit, match="OUTPUT_EXISTS"):
        module.main(args)
    blind = tmp_path / "v1.4-blind"
    blind.mkdir()
    (blind / "candidates.json").write_bytes(paths["candidates"].read_bytes())
    refused = [*args[:2], str(blind / "candidates.json"), *args[3:-1], str(tmp_path / "b.json")]
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        module.main(refused)
    assert not (tmp_path / "b.json").exists()
