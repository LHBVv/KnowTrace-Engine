"""Business packet adapters over self-authored fixtures, with no original-file access.

The business protocol label tests routing; every question, quote and snapshot
here is authored for this test. No actual business execution or score is read.
"""

import hashlib
import io
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_business_evaluation import candidates, library, snapshot
from test_review_presentation import context as tool_context

from kb_agent.config import LocalSettings
from kb_agent.evaluation import business
from kb_agent.evaluation import dual_review as dual
from kb_agent.evaluation import material_preparation as prep
from kb_agent.evaluation.common import digest
from kb_agent.grounding.grounded_answer import build_payload, make_catalog, resolve_answer
from kb_agent.qa.conversation_context import capsule
from kb_agent.storage.conversations import context_run_digest


def file_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def file_sha(value):
    return hashlib.sha256(file_bytes(value)).hexdigest()


def bind(example):
    example.data["snapshot_sha256"] = digest(example.snapshot)
    example.sha = file_sha(example.data)
    example.snapshot_sha = file_sha(example.snapshot)
    example.raw["inputs"] = dict(
        candidates_file_sha256=example.sha,
        snapshot_sha256=digest(example.snapshot),
        snapshot_file_sha256=example.snapshot_sha,
        freeze_sha256="f" * 64,
    )
    example.raw["source_records"] = business.RecordMap(example.snapshot, example.records).manifest()


def row(example, case, turn, strategy="fixed", number=1, *, memory=None, owner=None):
    identifier = f"{number:032x}"
    key = f"{case['id']}/{turn['id']}/{strategy}"
    supported = turn["expected_statuses"] == ["supported"]
    selected = [example.records[-1]] if supported else []
    catalog = make_catalog(
        [
            dict(text=r["text"], metadata={k: v for k, v in r.items() if k != "text"})
            for r in selected
        ]
    )
    run = dict(
        request_id=identifier,
        question=turn["question"],
        state="completed",
        corpus="library",
        corpus_id="self-authored-corpus",
        snapshot_id=f"{number + 100:032x}",
        qa_mode=strategy,
        sent_catalog=catalog,
        retrieval=dict(
            index="self-authored-index", candidate_count=len(selected), selected_count=len(selected)
        ),
        agent_process=[],
    )
    if memory is not None:
        run.update(memory=memory, conversation=owner)
    calls = []
    if supported:
        payload = build_payload(
            turn["question"],
            catalog,
            "self-authored-local",
            memory=memory and capsule(memory, example.prior),
        )
        response = dict(
            choices=[
                dict(
                    finish_reason="stop",
                    message=dict(
                        content=json.dumps(
                            dict(
                                status="supported",
                                claims=[
                                    dict(
                                        text=turn["required_points"][0]["text"],
                                        kind="fact",
                                        evidence_ids=[catalog[0]["id"]],
                                    )
                                ],
                                missing_info=[],
                            ),
                            ensure_ascii=False,
                        )
                    ),
                )
            ]
        )
        answer = resolve_answer(response, catalog, payload, _payload_builder=lambda *args: payload)
        run.update(sent_payload=payload, raw_response=response, answer=answer)
        calls = [
            dict(
                key=key,
                phase="grounded_answer",
                attempted=True,
                returned=True,
                schema_valid=None,
                usage=dict(status="reported", input_tokens=42, output_tokens=12),
            )
        ]
    else:
        answer = dict(
            status="insufficient",
            claims=[],
            missing_info=[turn["required_points"][0]["text"]],
            reference_check="not_applicable",
            semantic_review="pending",
        )
        run["answer"] = answer
    return dict(
        case_id=case["id"],
        turn_id=turn["id"],
        strategy=strategy,
        key=key,
        state="completed",
        request_id=identifier,
        run=run,
        run_sha256=digest(run),
        result=deepcopy(answer),
        wall_ms=10,
        requires_restart=False,
        calls=calls,
        calls_complete=True,
        retrieval_observation=dict(
            snapshot_id=run["snapshot_id"],
            candidates=[
                dict(text=r["text"], metadata={k: v for k, v in r.items() if k != "text"})
                for r in selected
            ],
            selected=[
                dict(text=r["text"], metadata={k: v for k, v in r.items() if k != "text"})
                for r in selected
            ],
        ),
    )


@pytest.fixture
def example():
    snap = snapshot()
    records = [
        dict(
            r,
            source_id="1" * 32,
            doc_id="1" * 32,
            source="Self-authored fixture",
            record_text_sha256=prep.text_sha(r["text"]),
        )
        for r in library()
    ]
    result = SimpleNamespace(snapshot=snap, data=candidates(snap), records=records, prior={})
    result.raw = dict(
        protocol=business.EXECUTION,
        source_category="desensitized-business",
        synthetic_only=False,
        split="regression",
        strategies=["fixed"],
        selected_case_ids=[c["id"] for c in result.data["cases"]],
        library=dict(corpus_id="self-authored-corpus"),
        identity=dict(embedding_fingerprint="self-authored-index", support_check=False),
        evaluation_mode=dict(memory="isolated-case-conversation", network="disabled"),
        cases=[],
        execution="completed",
        frozen_identity_check="passed",
        owner_cleanup="stopped",
        cleanup=dict(model="stopped", worker="stopped", tasks="stopped", library="stopped"),
    )
    result.raw["cases"] = [
        row(result, c, c["turns"][0], number=i) for i, c in enumerate(result.data["cases"], 1)
    ]
    bind(result)
    return result


def export(example):
    return dual.packets(
        example.data,
        example.sha,
        example.raw,
        snapshot=example.snapshot,
        snapshot_file_sha256=example.snapshot_sha,
    )


def receipts(packets):
    result = {name: dual.receipt_template(packet) for name, packet in packets.items()}
    for value in result.values():
        value["submitted"] = True
        for item in value["judgments"]:
            item.update(
                verdict="supported", reason="Self-authored test receipt, not an actual review"
            )
    return result


def merge(example, values):
    return dual.merge(
        example.data,
        example.sha,
        example.raw,
        values,
        snapshot=example.snapshot,
        snapshot_file_sha256=example.snapshot_sha,
    )


def test_business_packets_are_blind_business_labelled_and_merge_only_ai_reference(example):
    example.raw["local_review"] = dict(reason="PRIVATE-LOCAL-JUDGE")
    example.raw["other_ai_review"] = "PRIVATE-OTHER-JUDGE"
    before = deepcopy(example)
    packets = export(example)
    text = json.dumps(packets)
    assert "PRIVATE-LOCAL-JUDGE" not in text and "PRIVATE-OTHER-JUDGE" not in text
    assert "E:/library-sources" not in text and "fixtures/self-authored.md" not in text
    for name, packet in packets.items():
        assert packet["source_protocol"] == business.EXECUTION
        assert packet["source_category"] == "desensitized-business"
        assert packet["rubric"] != dual.RUBRIC
        assert packet["reviewer"] == name
        point = next(
            u for u in packet["units"] if u["key"] == "c1/t1/fixed" and u["kind"] == "point"
        )
        reference = point["material"]["reference_support_alternatives"][0][0]
        assert reference["document_id"] == "doc1" and reference["record_id"] == "r00003"
        assert (
            reference["location"] == "第 3 页" and reference["quote"] == example.records[-1]["text"]
        )
        assertion = next(
            u for u in packet["units"] if u["key"] == "c1/t1/fixed" and u["kind"] == "assertion"
        )
        assert "reference_support_alternatives" not in assertion["material"]
    left, right = (deepcopy(packets[name]) for name in dual.REVIEWERS)
    assert left.pop("reviewer") != right.pop("reviewer")
    assert left.pop("sha256") != right.pop("sha256")
    assert left == right and example.__dict__ == before.__dict__
    # Screening is intentionally absent when these synthetic receipts are merged.
    del example.raw["local_review"]
    packets = export(example)
    result = merge(example, receipts(packets))
    assert result["acceptance"] == result["human_confirmation"] == "pending"
    assert result["label"] == "AI 参考基线"
    assert result["coverage"]["expected_turns"] == 3
    assert result["counts"]["agreed"] == len(result["units"])


def test_scoped_gap_without_gold_quotes_still_exports_a_point_and_scope(example):
    packet = export(example)["codex"]
    point = next(u for u in packet["units"] if u["key"] == "c2/t1/fixed" and u["kind"] == "point")
    assert point["material"]["claim_type"] == "gap"
    assert point["material"]["sent_evidence"] == []
    assert point["material"]["reference_support_alternatives"] == []
    assert point["display"]["claims"] == []
    assert "资料未写费用" in point["display"]["missing_info"]
    reference = json.dumps(point["display"]["business_reference"], ensure_ascii=False)
    assert "doc1" in reference and "自编资料只写借用条件。" in reference


def test_citation_metadata_and_input_extensions_do_not_leak_into_packets(example):
    item = example.raw["cases"][0]
    run = item["run"]
    catalog = run["sent_catalog"]
    original_source_path = catalog[0]["metadata"]["source_path"]
    catalog[0]["metadata"].update(
        peer_score="PRIVATE-CITATION-PEER-SCORE", private_marker="PRIVATE-CITATION-MARKER"
    )
    run["sent_payload"] = build_payload(run["question"], catalog, "self-authored-local")
    run["answer"] = resolve_answer(run["raw_response"], catalog, run["sent_payload"])
    citation = run["answer"]["claims"][0]["citations"][0]
    assert citation["metadata"]["source_path"] == original_source_path
    assert citation["metadata"]["private_marker"] == "PRIVATE-CITATION-MARKER"
    citation.update(
        source_path="PRIVATE-CACHED-CITATION-PATH",
        peer_score="PRIVATE-CACHED-PEER-SCORE",
        private_marker="PRIVATE-CACHED-MARKER",
    )
    item.update(result=deepcopy(run["answer"]), run_sha256=digest(run))
    example.raw["inputs"].update(
        peer_score="PRIVATE-INPUT-PEER-SCORE",
        unexpected=dict(source_path="PRIVATE-INPUT-PATH", private_marker="PRIVATE-INPUT-MARKER"),
    )
    packets = export(example)
    text = json.dumps(packets)
    for private in (
        "PRIVATE-CITATION-",
        "PRIVATE-CACHED-",
        "PRIVATE-INPUT-",
        original_source_path,
        "source_path",
        "peer_score",
        "private_marker",
    ):
        assert private not in text
    assert any(u["kind"] == "point" for u in packets["codex"]["units"])


def test_business_output_uses_main_checkout_even_when_preparation_root_is_worktree(
    tmp_path, monkeypatch
):
    main, worktree = tmp_path / "main", tmp_path / "worktree"
    main.mkdir()
    worktree.mkdir()
    monkeypatch.setattr(prep, "ROOT", worktree)
    monkeypatch.setattr(business, "main_checkout", lambda root=None: main)
    destination = main / "output" / "fresh-review"
    assert dual.output_path(destination, is_business=True) == destination
    assert not destination.exists()
    for forbidden in (worktree / "output" / "review", main / "output", worktree / "output"):
        with pytest.raises(ValueError):
            dual.output_path(forbidden, is_business=True)


def test_current_tool_unit_hides_future_actions_and_final_answer(example):
    item = example.raw["cases"][0]
    run = item["run"]
    first = tool_context(example.records[-1])
    run["agent_process"] = [
        dict(
            action=dict(tool="read_context", arguments=dict(ref_id="R1", start=0, max_chars=200)),
            result=dict(data=dict(context=first)),
        ),
        dict(
            action=dict(tool="read_context", arguments=dict(ref_id="R1", start=0, max_chars=200)),
            result=dict(data=dict(context=tool_context(example.records[-1], "C2"))),
        ),
        dict(
            action=dict(
                tool="vector_search", arguments=dict(query="FUTURE-QUERY-PRIVATE", top_k=5)
            ),
            result=dict(data=dict(hits=[])),
        ),
    ]
    raw = json.loads(run["raw_response"]["choices"][0]["message"]["content"])
    raw["claims"][0]["text"] = "FINAL-ANSWER-PRIVATE"
    run["raw_response"]["choices"][0]["message"]["content"] = json.dumps(raw)
    run["answer"] = resolve_answer(run["raw_response"], run["sent_catalog"], run["sent_payload"])
    item.update(result=deepcopy(run["answer"]), run_sha256=digest(run))
    unit = next(
        u
        for u in export(example)["claude"]["units"]
        if u["key"] == item["key"] and u["id"] == "tool:1"
    )
    text = json.dumps(unit)
    assert "FUTURE-QUERY-PRIVATE" not in text and "FINAL-ANSWER-PRIVATE" not in text
    assert len(unit["display"]["timeline"]) == 2
    assert unit["display"]["earlier_reads"][0]["source"]["text"] == first["text"]
    assert unit["display"]["claims"] == []


def test_multiturn_two_strategies_keep_only_earlier_questions_and_bound_memory(example):
    case = deepcopy(example.data["cases"][0])
    case["kind"] = "multi"
    case["turns"].append(
        dict(
            deepcopy(case["turns"][0]),
            id="t2",
            question="FUTURE-TURN-PRIVATE：它还要满足什么条件？",
        )
    )
    example.data["cases"] = [case]
    example.raw.update(strategies=["fixed", "agent"], selected_case_ids=[case["id"]], cases=[])
    for strategy, digit in (("fixed", "a"), ("agent", "b")):
        prior_rows, example.prior = [], {}
        owner = dict(conversation_id=digit * 32, generation=0, revision=0)
        for turn in case["turns"]:
            memory = dict(
                version=1,
                project_scope="",
                topic="",
                constraints="",
                consulted_run_ids=list(example.prior),
                consulted_sha256={rid: context_run_digest(r) for rid, r in example.prior.items()},
                recent_run_ids=list(example.prior),
                earlier_run_ids=[],
            )
            item = row(
                example,
                case,
                turn,
                strategy,
                len(example.raw["cases"]) + 1,
                memory=memory,
                owner=owner,
            )
            item["conversation_readback"] = dict(
                conversation_id=owner["conversation_id"],
                generation_calls=0,
                turns=[
                    dict(run_id=r["request_id"], error_code=None, result_sha256=digest(r["result"]))
                    for r in [*prior_rows, item]
                ],
            )
            example.raw["cases"].append(item)
            prior_rows.append(item)
            example.prior[item["request_id"]] = item["run"]
    bind(example)
    packet = export(example)["codex"]
    assert packet["coverage"]["expected_turns"] == 4
    for unit in packet["units"]:
        expected = [] if "/t1/" in unit["key"] else [case["turns"][0]["question"]]
        assert unit["display"]["previous_questions"] == expected
        assert unit["material"]["previous_questions"] == expected
        if "/t1/" in unit["key"]:
            assert "FUTURE-TURN-PRIVATE" not in json.dumps(unit)
    damaged = deepcopy(example)
    damaged.raw["cases"][1]["run"]["memory"]["consulted_sha256"][
        damaged.raw["cases"][0]["request_id"]
    ] = "0" * 64
    damaged.raw["cases"][1]["run_sha256"] = digest(damaged.raw["cases"][1]["run"])
    with pytest.raises(ValueError):
        export(damaged)


def test_highlights_bind_record_and_source_id_when_same_quote_exists_on_other_page(example):
    from kb_agent.evaluation import business_review

    body = example.records[-1]["text"]
    first = example.snapshot["documents"][0]["records"][0]
    first.update(text=body, text_sha256=prep.text_sha(body))
    example.records[0].update(text=body, record_text_sha256=prep.text_sha(body))
    for record in example.records:
        record["source_id"] = "2" * 32
    example.raw["cases"] = [
        row(example, c, c["turns"][0], number=i) for i, c in enumerate(example.data["cases"], 1)
    ]
    bind(example)
    data, sources, slots, _ = business_review.context(
        example.data,
        example.sha,
        example.raw,
        snapshot=example.snapshot,
        snapshot_file_sha256=example.snapshot_sha,
    )
    case, turn, _ = slots["c1/t1/fixed"]
    view = business_review.presentation(data, sources, case, turn)
    wrong = view.source(body, example.records[0], label="wrong page", usage="Self-authored fixture")
    target = view.source(
        body, example.records[-1], label="gold page", usage="Self-authored fixture"
    )
    assert wrong["mapped"] and target["mapped"]
    assert wrong["category"] != "target" and target["category"] == "target"
    assert not any(s["category"] == "target" for s in wrong["sentences"])
    assert sources.coverage([dict(text=body, metadata=example.records[0])]) == set()
    assert sources.coverage([dict(text=body, metadata=example.records[-1])]) == {"e1"}


@pytest.mark.parametrize(
    "damage",
    [
        "candidate_bytes",
        "snapshot_bytes",
        "snapshot_content",
        "manifest_digest",
        "candidate_content",
    ],
)
def test_frozen_candidate_snapshot_and_manifest_mismatches_reject_export(example, damage):
    if damage == "candidate_bytes":
        example.sha = "0" * 64
    elif damage == "snapshot_bytes":
        example.snapshot_sha = "0" * 64
    elif damage == "snapshot_content":
        example.snapshot["documents"][0]["records"][0]["text"] += "changed"
    elif damage == "manifest_digest":
        example.raw["source_records"][0]["text_sha256"] = "0" * 64
    else:
        example.data["cases"][0]["turns"][0]["question"] += "changed"
    with pytest.raises(ValueError):
        export(example)


@pytest.mark.parametrize("damage", ["reordered", "duplicate"])
def test_business_observation_order_and_duplicate_rows_are_rejected(example, damage):
    if damage == "reordered":
        example.raw["cases"].reverse()
    else:
        example.raw["cases"].append(deepcopy(example.raw["cases"][0]))
    with pytest.raises(ValueError):
        export(example)


def test_mismatched_receipt_cannot_merge_business_packets(example):
    values = receipts(export(example))
    for field in ("packet_sha256", "rubric", "execution_sha256"):
        changed = deepcopy(values)
        changed["claude"][field] = "0" * 64
        with pytest.raises(ValueError):
            merge(example, changed)
    changed = deepcopy(values)
    changed["codex"]["judgments"][0]["unit_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        merge(example, changed)


def test_missing_failed_and_not_run_turns_remain_visible_in_coverage(example):
    for state in ("missing", "failed", "not_run"):
        changed = deepcopy(example)
        item = changed.raw["cases"].pop()
        if state != "missing":
            item.update(
                state=state,
                run=None,
                run_sha256=digest(None),
                calls=[],
                wall_ms=None if state == "not_run" else 10,
            )
            item.pop("result")
            changed.raw["cases"].append(item)
        packet = export(changed)["claude"]
        assert packet["coverage"]["expected_turns"] == 3
        assert packet["coverage"]["turns_with_units"] == 2
        assert packet["coverage"]["turns_without_units"] == ["c3/t1/fixed"]
        assert packet["coverage"]["recorded_turns"] == (2 if state == "missing" else 3)
        result = merge(changed, receipts(export(changed)))
        assert result["human_confirmation"] == "pending"


def test_packet_and_merge_never_open_original_source_files(example):
    assert all("text" not in item for item in example.raw["source_records"])
    before = deepcopy(example.raw)
    with (
        patch("builtins.open", side_effect=AssertionError("NO_ORIGINAL_ACCESS")),
        patch.object(Path, "open", side_effect=AssertionError("NO_ORIGINAL_ACCESS")),
    ):
        result = merge(example, receipts(export(example)))
    assert result["units"] and example.raw == before


def test_cli_business_roundtrip_is_count_only_private_and_never_overwrites(
    example, tmp_path, monkeypatch
):
    monkeypatch.setattr(prep, "ROOT", tmp_path)
    monkeypatch.setattr(business, "main_checkout", lambda root=None: tmp_path)
    settings = LocalSettings()
    dataset, source, snap = (
        tmp_path / name for name in ("candidates.json", "execution.json", "snapshot.json")
    )
    dataset.write_bytes(file_bytes(example.data))
    snap.write_bytes(file_bytes(example.snapshot))
    source.write_bytes(file_bytes(example.raw))
    base = [
        "--config",
        "synthetic.toml",
        "--dataset",
        str(dataset),
        "--responses",
        str(source),
        "--snapshot",
        str(snap),
    ]

    def run(operation, output, extra=(), *, include_snapshot=True):
        out, err = io.StringIO(), io.StringIO()
        arguments = base if include_snapshot else base[:-2]
        with (
            patch.object(dual, "load_settings", return_value=settings),
            patch.object(
                sys, "argv", ["dual", operation, *arguments, "--output", str(output), *extra]
            ),
        ):
            status = dual.main(protocol_stream=out, diagnostic_stream=err)
        for private in (
            str(dataset),
            str(source),
            str(snap),
            example.data["cases"][0]["turns"][0]["question"],
            example.records[-1]["text"],
        ):
            assert private not in out.getvalue() + err.getvalue()
        return status, json.loads(out.getvalue())

    output = tmp_path / "output" / "blind"
    assert run("export", output)[0] == 0
    index_path = output / "claude" / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert index["inputs"] and not (output / "claude" / "packet.json").exists()
    first = json.loads((output / "claude" / index["inputs"][0]["file"]).read_text(encoding="utf-8"))
    assert "units" not in first and first["unit"]["key"] == index["inputs"][0]["key"]
    extra = []
    for name in dual.REVIEWERS:
        path = output / name / "receipt-template.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["submitted"] = True
        path.write_bytes(file_bytes(value))
        extra.extend(["--" + name + "-receipt", str(path)])
    merged = tmp_path / "output" / "merged"
    status, counts = run("merge", merged, extra)
    assert status == 0 and counts["uncertain"] == counts["units"]
    assert (merged / "ai-reference.json").exists()
    before = index_path.read_bytes()
    assert run("export", output)[0] == 1 and index_path.read_bytes() == before
    assert run("export", tmp_path / "outside-output")[0] == 1
    status, failure = run("export", tmp_path / "output" / "no-snapshot", include_snapshot=False)
    assert status == 1 and failure == dict(execution="failed", error_code="DUAL_REVIEW_FAILED")
