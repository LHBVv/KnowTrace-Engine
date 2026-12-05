"""Retrieval-only comparison on the frozen public set: recall, evidence and tokens (K3, #35/#36).

``--run`` copies an evaluation library into a fresh output directory and, for every frozen
question, runs the fixed pipeline's retrieval exactly as an answer would (dense candidates,
hand-off to records or parent blocks, rerank, top 5) with no generation call. Per question
it records point-level recall @5 on the evidence handed to the model and @20 on the rerank
candidates, whether the sent evidence covers a sufficient set, the input tokens the
generation request would carry (the gateway's local counter; nothing is sent) and the
retrieval and rerank times. ``--compare`` pairs two finished runs question by question.
Numbers and question ids only: no question, answer or quote text is written.
"""

import argparse
import hashlib
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation import business, public_filings  # noqa: E402
from kb_agent.evaluation.quality_metrics import enough, point_alternatives, point_rank  # noqa: E402

PROTOCOL = "public-retrieval-compare-v1"


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def frozen(options):
    candidate_bytes = Path(options.candidates).read_bytes()
    snapshot_bytes = Path(options.snapshot).read_bytes()
    candidates, snapshot = json.loads(candidate_bytes), json.loads(snapshot_bytes)
    freeze = json.loads(Path(options.freeze).read_text(encoding="utf-8"))
    inputs = public_filings.frozen_inputs(
        candidates, snapshot, freeze, sha256_bytes(candidate_bytes), sha256_bytes(snapshot_bytes)
    )
    return candidates, snapshot, inputs


def frozen_variants(options, candidates, snapshot):
    """The writing variants (#3), only as the freeze recorded them; (variants, file sha256)."""
    if options.variants is None:
        return None, None
    raw = Path(options.variants).read_bytes()
    freeze = json.loads(Path(options.freeze).read_text(encoding="utf-8"))
    digest = sha256_bytes(raw)
    if (freeze.get("variants") or {}).get("file_sha256") != digest:
        raise ValueError("INPUT_CHANGED")
    variants = json.loads(raw)
    public_filings.validate_variants(variants, candidates, snapshot)
    return variants, digest


def evidence_ids(sources, selected):
    """Snapshot document/record IDs of the evidence handed over, in hand-off order."""
    found = []
    for item in selected:
        meta = item["metadata"]
        key = meta["source_id"], meta["location"]
        if key in sources.distractors:
            # A distractor file (#85) has no snapshot ID; its file name and location stand in.
            identity = f"distractor:{sources.distractors[key]}/{meta['location']}"
        else:
            record = sources.records[key]
            identity = f"{record['document_id']}/{record['record_id']}"
        if identity not in found:
            found.append(identity)
    return found


def turns(candidates):
    """Every frozen turn in split order (regression, then holdout), frozen order within."""
    for split in ("regression", "holdout"):
        for index, _ in business.selected(candidates, split):
            case = candidates["cases"][index]
            for turn in case["turns"]:
                yield split, case, turn


def run(options):
    from kb_agent.config import LocalSettings, load_settings
    from kb_agent.evaluation.public_recording import observed_retrieval
    from kb_agent.grounding.grounded_answer import build_payload
    from kb_agent.llm.openai_compatible import OpenAICompatibleGateway
    from kb_agent.qa.pipeline import freeze_retrieval
    from kb_agent.retrieval.runtime import RetrievalRuntime
    from kb_agent.storage.catalog import Catalog

    candidates, snapshot, inputs = frozen(options)
    variants, variants_sha256 = frozen_variants(options, candidates, snapshot)
    directory = Path(options.output).absolute()
    directory.mkdir(parents=True, exist_ok=False)
    base = load_settings(Path(options.config))
    settings = LocalSettings(
        **(
            base.model_dump()
            | dict(data_dir=directory / "library", llm_input_counter=options.counter)
        )
    )
    shutil.copytree(
        base.data_dir,
        settings.data_dir,
        # Retrieval never reads the vector cache; leaving it out keeps a large copy small.
        ignore=shutil.ignore_patterns(
            "import-staging", "library-staging", "*.lock", "vector-cache.sqlite3"
        ),
    )
    with Catalog(settings.data_dir) as catalog:
        repository = catalog.snapshot()
        records = repository.records()
        mapping = business.RecordMap(snapshot, records, distractors=options.distractors)
        library = dict(
            corpus_id=repository.corpus_id,
            records=len(records),
            chunks=len(repository.chunks()),
            chunking=sorted({r["chunker_version"] for r in records}),
            documents=len({r["source_id"] for r in records}),
            # Files outside the frozen snapshot (#85): searched, never gold evidence.
            distractor_documents=len(set(mapping.distractors.values())),
            distractor_records=len(mapping.distractors),
        )
    sources = business.BusinessSources(mapping, candidates["evidence"])
    gateway = OpenAICompatibleGateway(settings)
    rows, variant_rows, worker = [], [], None
    started = time.monotonic()

    def measure(case, turn, question, observations):
        """One retrieval of ``question``, scored against ``turn``'s points and evidence."""
        tick = time.monotonic()
        rewrite = options.rewrites.get(question) if options.rewrites else None
        value, _ = freeze_retrieval(worker.retrieve(question, rewrite=rewrite))
        wall_ms = round((time.monotonic() - tick) * 1000)
        observed = json.loads(
            (observations / f"{value['snapshot_id']}.json").read_text(encoding="utf-8")
        )
        catalog = value["catalog"]
        view = business.turn_view(turn)
        points = point_alternatives(view)
        row = dict(
            case=case["id"],
            turn=turn["id"],
            question_types=case["question_types"],
            evidence_complete=enough(
                sorted(sources.coverage(catalog)), view["sufficient_evidence_sets"]
            )
            if view["sufficient_evidence_sets"]
            else None,
            evidence_items=len({e["parent_evidence_id"] for e in catalog}),
            evidence_characters=sum(len(e["text"]) for e in catalog),
            # Snapshot record IDs of the evidence handed over, for overlap between phrasings.
            evidence=evidence_ids(sources, observed["selected"]),
            candidates=len(observed["candidates"]),
            retrieval_ms=value["retrieval"]["retrieval_ms"],
            rerank_ms=value["retrieval"]["rerank_ms"],
            wall_ms=wall_ms,
        )
        for k, name in ((5, "selected"), (20, "candidates")):
            # A question split by company (#38) pools more than 20 candidates.
            rows_k = observed[name][:k]
            ranked = point_rank(sources, rows_k, points, k) if points else None
            row[f"point_recall{k}"] = ranked["recall"] if ranked else None
            row[f"point_mrr{k}"] = ranked["mrr"] if ranked else None
        if catalog:
            payload = build_payload(
                question, catalog, settings.model_alias, settings.max_output_tokens
            )
            measured = gateway.measure_bounded(
                payload, token_limit=settings.context_tokens, deadline=time.monotonic() + 60
            )
            row.update(
                input_tokens=measured["input_tokens"],
                input_tokens_source=measured["input_tokens_source"],
            )
        else:
            row.update(input_tokens=0, input_tokens_source=None)
        return row

    with observed_retrieval(directory / "retrieval-observations") as observations:
        try:
            worker = RetrievalRuntime(settings, corpus="library", timeout_seconds=300)
            worker.start()
            warm = round(time.monotonic() - started, 1)
            for split, case, turn in turns(candidates):
                rows.append(dict(measure(case, turn, turn["question"], observations), split=split))
            cases = {case["id"]: case for case in candidates["cases"]}
            for variant in (variants or {}).get("variants", []):
                # A variant keeps its regression case's single turn, points and evidence (#3).
                case = cases[variant["of"]]
                row = measure(case, case["turns"][0], variant["question"], observations)
                variant_rows.append(
                    dict(
                        row,
                        split="regression",
                        variant=variant["id"],
                        kind=variant["kind"],
                        **({"case_of": variant["case_of"]} if "case_of" in variant else {}),
                    )
                )
        finally:
            if worker is not None:
                worker.close()
    report = dict(
        protocol=PROTOCOL,
        label=options.label,
        inputs=inputs,
        library=library,
        settings=dict(
            chunking_profile=getattr(settings, "chunking_profile", "recursive-v1"),
            embedding_model=settings.embedding_model,
            embedding_device=settings.embedding_device,
            rerank_enabled=settings.rerank_enabled,
            reranker_device=settings.reranker_device,
            dense_search=settings.dense_search,
            keyword_fusion=settings.keyword_fusion,
            query_case=settings.query_case,
            query_split=settings.query_split,
            retrieval_filter=settings.retrieval_filter,
            model_alias=settings.model_alias,
            input_counter=options.counter,
            # K4: rewritten queries from scripts/rewrite_queries.py, by file digest.
            rewrites=options.rewrites_sha256,
        ),
        warm_seconds=warm,
        total_seconds=round(time.monotonic() - started, 1),
        summary=summarize(rows),
        rows=rows,
    )
    if variants is not None:
        report["inputs"] = dict(inputs, variants_file_sha256=variants_sha256)
        report.update(
            variant_summary=summarize_variants(rows, variant_rows), variant_rows=variant_rows
        )
    (directory / "retrieval-compare.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # The copy only isolated the frozen library; a handle Windows still holds leaves it behind.
    shutil.rmtree(settings.data_dir, ignore_errors=True)
    return report


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def summarize(rows):
    complete = [r["evidence_complete"] for r in rows if r["evidence_complete"] is not None]
    return dict(
        questions=len(rows),
        evidence_complete=dict(passed=sum(complete), observed=len(complete)),
        point_recall5=mean(r["point_recall5"] for r in rows),
        point_recall20=mean(r["point_recall20"] for r in rows),
        point_mrr5=mean(r["point_mrr5"] for r in rows),
        point_mrr20=mean(r["point_mrr20"] for r in rows),
        recall_observed=sum(r["point_recall5"] is not None for r in rows),
        input_tokens_mean=mean(r["input_tokens"] for r in rows),
        input_tokens_total=sum(r["input_tokens"] for r in rows),
        evidence_characters_mean=mean(r["evidence_characters"] for r in rows),
        rerank_ms_p50=statistics.median(r["rerank_ms"] for r in rows) if rows else None,
        wall_ms_p50=statistics.median(r["wall_ms"] for r in rows) if rows else None,
        wall_ms_p95=percentile([r["wall_ms"] for r in rows], 0.95),
    )


def overlap(a, b):
    """Jaccard overlap of two evidence ID lists; two empty lists overlap fully."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def summarize_variants(rows, variant_rows):
    """Each phrasing kind against its base question, and each letter-case pair (#3)."""
    base = {r["case"]: r for r in rows}
    by_id = {r["variant"]: r for r in variant_rows}
    kinds = {}
    for kind in sorted({r["kind"] for r in variant_rows}):
        group = [r for r in variant_rows if r["kind"] == kind]
        complete = [r["evidence_complete"] for r in group if r["evidence_complete"] is not None]
        kinds[kind] = dict(
            variants=len(group),
            point_recall5=mean(r["point_recall5"] for r in group),
            base_point_recall5=mean(base[r["case"]]["point_recall5"] for r in group),
            evidence_complete=dict(passed=sum(complete), observed=len(complete)),
            same_evidence_as_base=sum(
                set(r["evidence"]) == set(base[r["case"]]["evidence"]) for r in group
            ),
            overlap_with_base=mean(
                overlap(r["evidence"], base[r["case"]]["evidence"]) for r in group
            ),
        )
    pairs = [
        dict(
            pair=[r["case_of"], r["variant"]],
            same_evidence=set(r["evidence"]) == set(by_id[r["case_of"]]["evidence"]),
            overlap=overlap(r["evidence"], by_id[r["case_of"]]["evidence"]),
            point_recall5=[by_id[r["case_of"]]["point_recall5"], r["point_recall5"]],
        )
        for r in variant_rows
        if r["kind"] == "case"
    ]
    return dict(
        kinds=kinds,
        case_pairs=dict(
            pairs=len(pairs),
            same_evidence=sum(p["same_evidence"] for p in pairs),
            overlap_mean=mean(p["overlap"] for p in pairs),
            rows=pairs,
        ),
    )


def sign_test(better, worse):
    n = better + worse
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2**n)


def question(row):
    """Case and turn: turn IDs restart in every case (each single-turn case is t1)."""
    return f"{row['case']}/{row['turn']}"


def compare(before, after):
    """Question-by-question changes of the mechanical metrics, before -> after."""
    left = {question(r): r for r in before["rows"]}
    right = {question(r): r for r in after["rows"]}
    if len(left) != len(before["rows"]) or len(right) != len(after["rows"]):
        raise ValueError("duplicate case/turn in a run")
    common = [t for t in left if t in right]
    # Runs of two freezes may still be compared on purpose (the same questions, evidence re-bound
    # after a re-parse), so a different question set is reported, not refused.
    sets = [(run.get("inputs") or {}).get("candidates_file_sha256") for run in (before, after)]
    result = dict(
        questions=len(common),
        same_question_set=sets[0] == sets[1],
        question_sets=[(digest or "?")[:8] for digest in sets],
    )
    for name in ("evidence_complete", "point_recall5", "point_recall20", "point_mrr5"):
        better, worse = [], []
        for turn in common:
            a, b = left[turn][name], right[turn][name]
            if a is None or b is None:
                continue
            if b > a:
                better.append(turn)
            elif b < a:
                worse.append(turn)
        result[name] = dict(better=better, worse=worse, p=sign_test(len(better), len(worse)))
    if before.get("variant_rows") and after.get("variant_rows"):
        # Writing variants (#3) pair by variant ID; they are not among the set's questions.
        lv = {r["variant"]: r for r in before["variant_rows"]}
        rv = {r["variant"]: r for r in after["variant_rows"]}
        shared = [v for v in lv if v in rv]
        variants = dict(questions=len(shared))
        for name in ("evidence_complete", "point_recall5"):
            better = [
                v
                for v in shared
                if None not in (lv[v][name], rv[v][name]) and rv[v][name] > lv[v][name]
            ]
            worse = [
                v
                for v in shared
                if None not in (lv[v][name], rv[v][name]) and rv[v][name] < lv[v][name]
            ]
            variants[name] = dict(better=better, worse=worse, p=sign_test(len(better), len(worse)))
        variants["summaries"] = [before.get("variant_summary"), after.get("variant_summary")]
        result["variants"] = variants
    tokens = [right[t]["input_tokens"] - left[t]["input_tokens"] for t in common]
    result["input_tokens_delta_mean"] = mean(tokens)
    result["input_tokens_ratio"] = (
        sum(right[t]["input_tokens"] for t in common) / sum(left[t]["input_tokens"] for t in common)
        if any(left[t]["input_tokens"] for t in common)
        else None
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--candidates", type=Path, default=ROOT / "eval" / "public_filings" / "candidates.json"
    )
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument(
        "--freeze", type=Path, default=ROOT / "eval" / "public_filings" / "freeze.json"
    )
    parser.add_argument(
        "--distractors",
        action="store_true",
        help="the library may hold files outside the frozen snapshot (#85, a larger corpus)",
    )
    parser.add_argument(
        "--variants",
        type=Path,
        help="also run the frozen writing variants (eval/public_filings/variants.json, #3)",
    )
    parser.add_argument(
        "--counter", choices=("utf8_upper_bound", "deepseek_v41_1017"), default="deepseek_v41_1017"
    )
    parser.add_argument(
        "--rewrites",
        type=Path,
        help="rewritten queries (K4) written by scripts/rewrite_queries.py; a question without "
        "an accepted rewrite is searched as typed",
    )
    args = parser.parse_args()
    args.rewrites_sha256 = None
    if args.rewrites is not None:
        data = args.rewrites.read_bytes()
        args.rewrites_sha256 = hashlib.sha256(data).hexdigest()
        rows = json.loads(data)["rows"]
        args.rewrites = {row["question"]: row["rewrite"] for row in rows if row["rewrite"]}
    if args.compare:
        before, after = (json.loads(p.read_text(encoding="utf-8")) for p in args.compare)
        print(json.dumps(compare(before, after), ensure_ascii=False, indent=2))
        return 0
    if not (args.run and args.config and args.output and args.snapshot and args.label):
        parser.error("--run needs --config, --snapshot, --output and --label")
    report = run(args)
    print(json.dumps(dict(label=report["label"], summary=report["summary"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
