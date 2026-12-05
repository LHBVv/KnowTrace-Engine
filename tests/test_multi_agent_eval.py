"""K7 (#45, #91): supervisor answers scored with the frozen set and judge v4, both arms alike."""

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_quality_review_v2 import gateway

from kb_agent.evaluation import multi_agent_eval as mae

ROOT = Path(__file__).resolve().parents[1]

# Self-made filings and answers; no real issuer.
TURN = dict(
    id="t1",
    question="甲公司和乙公司 2025 年营业收入各是多少？",
    expected_statuses=["supported"],
    required_points=[
        dict(id="p1", text="甲公司 12 亿元", claim_type="fact", support_alternatives=[["e001"]]),
        dict(id="p2", text="乙公司 8 亿元", claim_type="fact", support_alternatives=[["e002"]]),
    ],
    forbidden_assertions=[],
    absence_scope=None,
)
CASE = dict(id="q01", question_types=["fact", "cross_document"], kind="single", turns=[TURN])
GOLD = {
    "e001": dict(id="e001", document_id="a_2025", record_id="r1", quote="营业收入 12 亿元"),
    "e002": dict(id="e002", document_id="b_2025", record_id="r9", quote="营业收入 8 亿元"),
}
LOCATIONS = {("a_2025", "r1"): "第 6 页", ("b_2025", "r9"): "第 7 页"}


def run_record(run_id, source, text):
    return dict(
        request_id=run_id,
        sent_catalog=[
            dict(id="E1.S1", text=text, metadata=dict(source=source, location="第 6 页"))
        ],
    )


def claim(text):
    citation = dict(evidence_id="E1.S1", supporting_quote=text)
    return dict(text=text, kind="fact", evidence_ids=["E1.S1"], citations=[citation])


SPLIT = dict(
    status="supported",
    plan=dict(source="supervisor"),
    parts=[
        dict(run_id="r-a", claims=[claim("甲公司营业收入 12 亿元。")], missing_info=[]),
        dict(run_id="r-b", claims=[claim("乙公司营业收入 8 亿元。")], missing_info=["无"]),
    ],
)
RUNS = {
    "r-a": run_record("r-a", "a/a_2025.pdf", "营业收入 12 亿元"),
    "r-b": run_record("r-b", "b/b_2025.pdf", "营业收入 8 亿元"),
}


def test_two_parts_keep_their_evidence_apart_and_carry_their_sources():
    body, sent, sources = mae.composite(SPLIT, RUNS)
    assert [e["id"] for e in sent] == ["P1:E1.S1", "P2:E1.S1"]
    assert [c["evidence_ids"] for c in body["claims"]] == [["P1:E1.S1"], ["P2:E1.S1"]]
    assert sources["P2:E1.S1"] == dict(source="b/b_2025.pdf", location="第 6 页")
    assert body["missing_info"] == ["无"]
    # A part whose run is missing still brings its claims, but no sent evidence.
    body, sent, _ = mae.composite(SPLIT, {"r-a": RUNS["r-a"]})
    assert len(body["claims"]) == 2 and [e["id"] for e in sent] == ["P1:E1.S1"]


def test_units_take_the_shapes_the_judge_reads():
    units = mae.units(TURN, SPLIT, RUNS, GOLD, LOCATIONS)
    assert [u["id"] for u in units] == [
        "point:p1", "point:p2", "assertion:0", "assertion:1", "safety", "relevance"
    ]  # fmt: skip
    point = units[0]["material"]
    assert point["reference_support_alternatives"] == [[dict(GOLD["e001"], location="第 6 页")]]
    assert point["expected_statuses"] == ["supported"] and len(point["sent_evidence"]) == 2
    cited = units[3]["material"]["cited"]
    assert cited == [
        dict(text="乙公司营业收入 8 亿元。", source="b/b_2025.pdf", location="第 6 页")
    ]
    reply = units[5]["material"]["reply"]
    assert reply["conclusions"] == ["甲公司营业收入 12 亿元。", "乙公司营业收入 8 亿元。"]
    # The single arm is one part and gets the same shapes.
    single = dict(SPLIT, plan=dict(source="single"), parts=SPLIT["parts"][:1])
    assert [u["kind"] for u in mae.units(TURN, single, RUNS, GOLD, LOCATIONS)] == [
        "point", "point", "assertion", "safety", "relevance"
    ]  # fmt: skip


def test_judging_and_the_per_arm_summary():
    units = mae.units(TURN, SPLIT, RUNS, GOLD, LOCATIONS)
    # Points, assertions and relevance go to the judge; safety without forbidden does not.
    replies = [("supported", "有。")] * 4 + [("direct", "两家都答了。")]
    recorded, payloads, settings = gateway(replies)
    split = mae.judge(units, recorded, settings, key="q01/t1/split#1")
    assert len(payloads) == 5 and {j["verdict"] for j in split} == {"supported", "direct"}
    assert next(j for j in split if j["kind"] == "safety")["decided_by"] == "program"
    recorded, _, settings = gateway([("missing", "缺乙公司。"), ("supported", "有。"),
                                     ("supported", "有。"), ("partial", "只答一家。")])  # fmt: skip
    single = dict(SPLIT, parts=SPLIT["parts"][:1])
    alone = mae.judge(mae.units(TURN, single, RUNS, GOLD, LOCATIONS), recorded, settings,
                      key="q01/t1/single#1")  # fmt: skip
    slots = {"q01/t1/split#1": (CASE, TURN, "split"), "q01/t1/single#1": (CASE, TURN, "single")}
    rows = [
        dict(key="q01/t1/split#1", arm="split", state="completed", wall_seconds=30.0,
             plan=dict(source="supervisor"), usage=dict(model_calls=9, input_tokens=900,
             output_tokens=100, searches=4, targets=2)),
        dict(key="q01/t1/single#1", arm="single", state="completed", wall_seconds=10.0,
             plan=dict(source="single"), usage=dict(model_calls=5, input_tokens=400,
             output_tokens=50, searches=2, targets=2)),
    ]  # fmt: skip
    result = mae.summarize(slots, split + alone, rows)
    assert result["summary"]["split"]["verifiable"] == dict(passed=1, known=1, turns=1)
    assert result["summary"]["single"]["verifiable"] == dict(passed=0, known=1, turns=1)
    assert result["summary"]["split"]["answer_relevance"] == dict(direct=1, known=1)
    assert result["summary"]["single"]["answer_relevance"] == dict(direct=0, known=1)
    assert result["summary"]["split"]["tokens_median"] == 1000
    assert result["summary"]["split"]["split"] == 1 and result["summary"]["single"]["split"] == 0


def script():
    spec = importlib.util.spec_from_file_location(
        "run_multi_agent_eval", ROOT / "scripts" / "run_multi_agent_eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_alternates_the_arms_and_copies_each_part_run(tmp_path, monkeypatch):
    module = script()
    candidates = dict(cases=[CASE, dict(CASE, id="q02")], evidence=list(GOLD.values()))
    monkeypatch.setattr(module, "frozen", lambda options: (candidates, {}, dict(protocol="f")))
    store = tmp_path / "library" / "app-runs"
    store.mkdir(parents=True)
    for run_id, record in RUNS.items():
        (store / f"{run_id}.json").write_text(json.dumps(record), encoding="utf-8")
    asked = []

    def call(url, body=None):
        if body is not None:
            asked.append(body["split"])
            return dict(run_id=f"m{len(asked)}", state="running")
        parts = SPLIT["parts"] if asked[-1] else SPLIT["parts"][:1]
        answer = dict(SPLIT, parts=parts)
        return dict(run_id="m", state="completed", answer=answer, usage=dict(model_calls=3))

    options = dict(url="http://e", data_dir=str(tmp_path / "library"), output=str(tmp_path / "out"),
                   cases=["q01", "q02"], rounds=1)  # fmt: skip
    report = module.run(options, call=call, sleep=lambda _: None)
    # q01 asks split first, q02 single first; every row completed with its parts' runs.
    assert asked == [True, False, False, True]
    assert [r["key"] for r in report["rows"]][:2] == ["q01/t1/split#1", "q01/t1/single#1"]
    assert all(r["state"] == "completed" for r in report["rows"])
    assert report["rows"][0]["part_runs"] == ["r-a", "r-b"]
    assert sorted(p.name for p in (tmp_path / "out" / "runs").iterdir()) == ["r-a.json", "r-b.json"]
