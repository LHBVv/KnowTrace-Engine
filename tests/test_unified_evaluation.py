"""Synthetic evaluation contracts, baseline compatibility and replay provenance."""

import io
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_grounded_answer import response

from kb_agent.config import LocalSettings
from kb_agent.evaluation import grounding, retrieval, runner
from kb_agent.evaluation.common import compare, extend_report, read_json, retrieval_questions
from kb_agent.grounding.grounded_answer import build_payload, make_catalog
from kb_agent.model_assets import ROOT
from kb_agent.retrieval.local_demo import sample_records


class UnifiedEvaluationTests(unittest.TestCase):
    def material_and_responses(self):
        materials, sha = read_json(ROOT / "eval/grounding_synthetic.json", LocalSettings())
        cases = []
        for case in materials["cases"]:
            catalog = make_catalog(case["evidence"])
            cases.append(
                {
                    "id": case["id"],
                    "sent_catalog": catalog,
                    "sent_payload": build_payload(case["question"], catalog, "synthetic"),
                    "response": response([catalog[0]["id"]]),
                    "semantic_review": "pending",
                }
            )
        return (
            materials,
            sha,
            {"dataset_sha256": sha, "protocol": "evidence_ids_v1", "cases": cases},
        )

    def test_registration_is_not_generation_and_does_not_pass(self):
        materials, sha, _ = self.material_and_responses()
        report, _ = grounding.replay(materials, sha)
        self.assertEqual(report["execution"], "registered")
        self.assertEqual(report["mechanical"], {"passed": 0, "failed": 0, "not_run": 4})
        self.assertEqual(report["semantic"]["status"], "not_reassessed")

    def test_replay_binds_catalog_payload_question_and_retains_failed_raw_response(self):
        materials, sha, responses = self.material_and_responses()
        pristine = deepcopy(responses)
        report, _ = grounding.replay(materials, sha, responses)
        self.assertEqual(report["mechanical"]["passed"], 4)
        self.assertEqual(responses, pristine)
        for mutation in (
            "catalog",
            "payload",
            "question",
            "sent_hash",
            "sent_evidence",
            "response",
        ):
            bad = deepcopy(pristine)
            item = bad["cases"][0]
            if mutation == "catalog":
                item["sent_catalog"][0]["text"] = "altered"
            elif mutation == "payload":
                item["sent_payload"]["messages"][1]["content"] = "{}"
            elif mutation == "question":
                sent = json.loads(item["sent_payload"]["messages"][1]["content"])
                sent["question"] = "different"
                item["sent_payload"]["messages"][1]["content"] = json.dumps(sent)
            elif mutation in {"sent_hash", "sent_evidence"}:
                sent = json.loads(item["sent_payload"]["messages"][1]["content"])
                if mutation == "sent_hash":
                    sent["catalog_sha256"] = "altered"
                else:
                    sent["evidence"] = []
                item["sent_payload"]["messages"][1]["content"] = json.dumps(sent)
            else:
                item["response"] = response(["E999"])
            report, private = grounding.replay(materials, sha, bad)
            self.assertEqual(report["mechanical"]["failed"], 1)
            self.assertEqual(
                report["cases"][0]["failure_code"],
                "STRUCTURE_OR_CITATION_INVALID"
                if mutation == "response"
                else "REPLAY_BINDING_INVALID",
            )
            self.assertEqual(private[0]["replay"], bad["cases"][0])

    def test_supplied_semantic_failure_remains_separate_from_mechanical_pass(self):
        materials, sha, responses = self.material_and_responses()
        responses["cases"][0]["semantic_review"] = "failed"
        report, _ = grounding.replay(materials, sha, responses)
        self.assertEqual(report["cases"][0]["mechanical"], "passed")
        self.assertEqual(report["cases"][0]["semantic"], "failed")
        self.assertEqual(
            report["cases"][0]["semantic_provenance"], "supplied_review_not_reassessed"
        )
        for record in responses["cases"]:
            self.assertNotIn(
                "review_expectations", record["sent_payload"]["messages"][1]["content"]
            )

    def test_replay_wrong_dataset_duplicate_or_missing_cases_are_rejected(self):
        materials, sha, responses = self.material_and_responses()
        for mutation in ("sha", "duplicate", "missing"):
            bad = deepcopy(responses)
            if mutation == "sha":
                bad["dataset_sha256"] = "wrong"
            elif mutation == "duplicate":
                bad["cases"].append(bad["cases"][0])
            else:
                bad["cases"].pop()
            with self.assertRaises(ValueError):
                grounding.replay(materials, sha, bad)

    def test_retrieval_baseline_delta_and_regression_require_same_frozen_inputs(self):
        report = {
            "chunk_audit": {"structural_checks_passed": True},
            "metrics": {
                "questions": 1,
                "scored_questions": 1,
                "unanswerable_observations": 0,
                "hit_at_1": 0.0,
                "hit_at_3": 1.0,
                "hit_at_5": 1.0,
                "mrr_at_5": 0.5,
            },
            "questions": [
                {"id": "q0001", "kind": "scenario", "labelled": True, "first_relevant_rank": 2}
            ],
        }
        extend_report(report, dataset_sha256="abc", records=sample_records(), run_id="a" * 32)
        baseline = deepcopy(report)
        baseline["metrics"].update(hit_at_1=1.0, mrr_at_5=1.0)
        baseline["questions"][0]["first_relevant_rank"] = 1
        result = compare(report, baseline, "sha")
        self.assertEqual(result["metrics"]["hit_at_1"]["delta"], -1.0)
        self.assertEqual(result["regressed_cases"], ["q0001"])
        for field in ("dataset_sha256", "corpus_sha256", "scoring_protocol", "top_k"):
            changed = deepcopy(baseline)
            changed["identity"][field] = "different"
            self.assertEqual(compare(report, changed)["status"], "incompatible")
        self.assertEqual(
            compare(report, {"metrics": baseline["metrics"]})["status"], "incompatible"
        )
        inconsistent = deepcopy(baseline)
        inconsistent["metrics"]["hit_at_1"] = 0.0
        self.assertEqual(compare(report, inconsistent)["status"], "incompatible")
        inconsistent = deepcopy(baseline)
        inconsistent["questions"][0]["labelled"] = False
        self.assertEqual(compare(report, inconsistent)["status"], "incompatible")

    def test_miss_attribution_does_not_invent_candidate_or_ranking_evidence(self):
        report = {
            "chunk_audit": {"structural_checks_passed": True},
            "questions": [{"id": "q0001", "labelled": True, "first_relevant_rank": None}],
        }
        extend_report(report, dataset_sha256="abc", records=[], run_id="a" * 32)
        self.assertEqual(report["failure_attribution"][0]["stage"], "undetermined")
        self.assertEqual(report["mechanical"]["citations"], "not_run")

    def test_bad_dataset_is_rejected_before_index_from_explicit_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "cases.json"
            dataset.write_text('[{"id":"bad"}]')
            self.assertEqual(read_json(dataset, LocalSettings())[0], [{"id": "bad"}])
            settings = LocalSettings()
            with patch.object(retrieval, "LocalIndex") as index, self.assertRaises(ValueError):
                retrieval.evaluate(
                    SimpleNamespace(synthetic=True, dataset=dataset, baseline=None),
                    settings=settings,
                    output_root=root,
                    stream=io.StringIO(),
                )
            index.assert_not_called()
            data, _ = read_json(ROOT / "eval/retrieval_synthetic.json", LocalSettings())
            for mutation in ("duplicate", "source", "kind"):
                bad = deepcopy(data)
                if mutation == "duplicate":
                    bad.append(bad[0])
                elif mutation == "source":
                    bad[0]["expected_source_ids"] = ["unknown"]
                else:
                    bad[0]["kind"] = "private-kind"
                with self.assertRaises(ValueError):
                    retrieval_questions(bad, sample_records())

    def test_cli_registration_and_replay_write_separate_anonymous_and_private_reports(self):
        materials, sha, responses = self.material_and_responses()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = LocalSettings(eval_output_dir=root / "results")
            path = root / "responses.json"
            path.write_text(json.dumps(responses), encoding="utf-8")
            for arguments in (["--register-only"], ["--responses", str(path)]):
                out, err = io.StringIO(), io.StringIO()
                with (
                    patch.object(sys, "argv", ["evaluate", "--suite", "grounding", *arguments]),
                    patch.object(runner, "load_settings", return_value=settings),
                ):
                    self.assertEqual(runner.main(protocol_stream=out, diagnostic_stream=err), 0)
                result = json.loads(out.getvalue())
                report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
                self.assertNotIn(
                    materials["cases"][0]["question"], json.dumps(report, ensure_ascii=False)
                )
                self.assertNotIn(str(root), err.getvalue())
                self.assertEqual(
                    report["run_id"], json.loads(err.getvalue().splitlines()[0])["run_id"]
                )

    def test_grounding_comparison_flags_mechanical_regression(self):
        materials, sha, responses = self.material_and_responses()
        baseline, _ = grounding.replay(materials, sha, responses)
        responses["cases"][0]["response"] = response(["unknown"])
        current, _ = grounding.replay(materials, sha, responses)
        self.assertEqual(
            grounding.comparison(current, baseline, "sha")["regressed_cases"], ["g0001"]
        )
