"""离线验证切块和 BGE 检索；匿名报告可共享，review.html 含原文仅留本机。"""

import html
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path

from kb_agent.config import ROOT, ConfigError, load_settings
from kb_agent.evaluation.common import (
    evaluation_output_root,
    extend_report,
    read_json,
    retrieval_questions,
)
from kb_agent.ingestion.load_documents import _quiet_parser
from kb_agent.observability.anonymous_log import (
    LogArgumentParser,
    LogFailure,
    RunLog,
    run_isolated_cli,
)
from kb_agent.retrieval.local_demo import LocalIndex, sample_records


def record_key(item):
    return item["source_id"], item["location"]


def coverage(body, parts):
    """顺序映射原文子串，边界空白单列；不靠片段总长度声称无丢失。"""
    covered = bytearray(len(body))
    latest, next_start = [0] * len(parts), len(body) + 1
    for ordinal in range(len(parts) - 1, -1, -1):
        part = parts[ordinal]
        position = body.rfind(part, 0, min(len(body), next_start + len(part) - 1)) if part else -1
        if position < 0:
            latest = None  # 无完整顺序匹配时，回退最早匹配并报告缺口。
            break
        latest[ordinal], next_start = position, position
    previous_start, end, unmapped = -1, 0, 0
    for ordinal, part in enumerate(parts):
        start = body.find(part, previous_start + 1) if part else -1
        if start < 0:
            unmapped += 1
            continue
        # 先用逆序匹配为后续重复片段预留位置，再尽量延伸连续覆盖区。
        if latest is not None:
            candidate = body.rfind(
                part, previous_start + 1, min(len(body), min(end, latest[ordinal]) + len(part))
            )
            if candidate >= 0:
                start = candidate
        covered[start : start + len(part)] = b"\1" * len(part)
        end = max(end, start + len(part))
        previous_start = start
    missing = sum(
        not flag and not character.isspace() for character, flag in zip(body, covered, strict=True)
    )
    whitespace = sum(
        not flag and character.isspace() for character, flag in zip(body, covered, strict=True)
    )
    return missing, whitespace, unmapped


def audit_chunks(records, chunks, tokenizer, max_tokens):
    by_key = {record_key(record): record for record in records}
    grouped = defaultdict(list)
    stats = dict(
        records=len(records),
        chunks=len(chunks),
        max_tokens=0,
        oversized_chunks=0,
        missing_record_chunks=0,
        duplicate_chunk_ids=len(chunks) - len({c["id"] for c in chunks}),
        duplicate_record_keys=len(records) - len(by_key),
        source_mismatches=0,
        context_mismatches=0,
        unmapped_chunks=0,
        uncovered_non_whitespace_characters=0,
        uncovered_whitespace_characters=0,
        xlsx_records_with_unconfirmed_headers=0,
    )
    for chunk in chunks:
        count = len(tokenizer.encode(chunk["text"], add_special_tokens=True, verbose=False))
        stats["max_tokens"] = max(stats["max_tokens"], count)
        stats["oversized_chunks"] += int(count > min(max_tokens, 512))
        meta = chunk["metadata"]
        key = record_key(meta)
        grouped[key].append(chunk)
        expected = by_key.get(key)
        if expected is None or any(
            meta.get(field) != value
            for field, value in expected.items()
            if field not in {"text", "context_prefix"}
        ):
            stats["source_mismatches"] += 1
    for key, record in by_key.items():
        pieces = sorted(grouped[key], key=lambda chunk: chunk["metadata"]["chunk"])
        if not pieces:
            stats["missing_record_chunks"] += 1
        stats["xlsx_records_with_unconfirmed_headers"] += int(
            record.get("header_status") == "unconfirmed"
        )
        context = record.get("context_prefix", "")
        parts = []
        for piece in pieces:
            if not piece["text"].startswith(context):
                stats["context_mismatches"] += 1
            else:
                parts.append(piece["text"][len(context) :])
        missing, whitespace, unmapped = coverage(record["text"][len(context) :], parts)
        stats["uncovered_non_whitespace_characters"] += missing
        stats["uncovered_whitespace_characters"] += whitespace
        stats["unmapped_chunks"] += unmapped
    checks = (
        "oversized_chunks",
        "missing_record_chunks",
        "duplicate_chunk_ids",
        "duplicate_record_keys",
        "source_mismatches",
        "context_mismatches",
        "unmapped_chunks",
        "uncovered_non_whitespace_characters",
    )
    stats["structural_checks_passed"] = not any(stats[key] for key in checks)
    return stats


def probe_text(record, text):
    context = record.get("context_prefix", "")
    if context and text.startswith(context):
        text = text[len(context) :]
    if "worksheet" in record:
        text = re.sub(r"(?m)^[A-Z]{1,3}\d+(?::[A-Z]{1,3}\d+)?=", "", text)
        text = re.sub(r"\[(?:公式缓存[^\]]*|Excel 错误[^\]]*)\]", "", text)
        text = re.sub(r"（(?:原始值|数字格式)[^）]*）", "", text)
    return re.sub(r"\s+", " ", text).strip()


def make_probes(records, chunks, aliases, per_file=3):
    by_key = {record_key(record): record for record in records}
    grouped = defaultdict(list)
    for chunk in chunks:
        key = record_key(chunk["metadata"])
        body = probe_text(by_key[key], chunk["text"])
        if len(re.findall(r"[A-Za-z\u4e00-\u9fff]", body)) >= 8:
            grouped[key[0]].append((key, body, chunk["text"]))
    queries, skipped = [], 0
    for source_id, alias in aliases.items():
        candidates = grouped[source_id]
        if not candidates:
            skipped += 1
            continue
        chosen = sorted(
            {round(i * (len(candidates) - 1) / (per_file - 1)) for i in range(per_file)}
        )
        seen = set()
        for number, index in enumerate(chosen, 1):
            key, body, target_excerpt = candidates[index]
            start = round((number - 1) / max(1, len(chosen) - 1) * max(0, len(body) - 64))
            query = body[start : start + 64].strip()
            if query in seen or len(re.findall(r"[A-Za-z\u4e00-\u9fff]", query)) < 8:
                skipped += 1
                continue
            seen.add(query)
            queries.append(
                dict(
                    id=f"{alias}-probe-{number:02d}",
                    query=query,
                    kind="verbatim_probe",
                    expected=[key],
                    sample_id=alias,
                    target_excerpt=target_excerpt,
                )
            )
    return queries, skipped


def score_queries(index, questions, aliases):
    public, private = [], []
    for question in questions:
        started = time.perf_counter()
        with _quiet_parser():
            results = index.search(question["query"], 5)
        seconds = time.perf_counter() - started
        expected = set(map(tuple, question["expected"]))
        matched = [
            rank for rank, item in enumerate(results, 1) if record_key(item["metadata"]) in expected
        ]
        row = dict(
            id=question["id"],
            kind=question["kind"],
            sample_id=question.get("sample_id", "synthetic"),
            labelled=bool(expected),
            first_relevant_rank=min(matched) if matched else None,
            elapsed_seconds=round(seconds, 4),
            returned_chunks=len(results),
            retrieved_samples=[aliases[item["metadata"]["source_id"]] for item in results],
        )
        public.append(row)
        private.append(dict(question=question, results=results, score=row))
    return public, private


def metrics(rows):
    labelled = [row for row in rows if row["labelled"]]
    output = dict(
        questions=len(rows),
        scored_questions=len(labelled),
        unanswerable_observations=sum(not row["labelled"] for row in rows),
    )
    for k in (1, 3, 5):
        hits = sum(
            row["first_relevant_rank"] is not None and row["first_relevant_rank"] <= k
            for row in labelled
        )
        output[f"hit_at_{k}"] = round(hits / len(labelled), 4) if labelled else None
    output["mrr_at_5"] = (
        round(
            sum(1 / row["first_relevant_rank"] for row in labelled if row["first_relevant_rank"])
            / len(labelled),
            4,
        )
        if labelled
        else None
    )
    output["median_query_seconds"] = (
        round(statistics.median(row["elapsed_seconds"] for row in rows), 4) if rows else None
    )
    return output


def review_html(private, records, title):
    """所有原文按文本转义，禁用脚本/网络；此文件只供用户本机查看。"""
    escape = html.escape
    by_key = {record_key(record): record for record in records}
    parts = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">",
        "<title>本机检索审阅</title><style>body{font:16px/1.6 system-ui;max-width:1050px;margin:32px auto;padding:0 20px;color:#17202a;background:#f5f7fa}section{background:white;padding:22px;margin:20px 0;border:1px solid #dce2e8;border-radius:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:12px}summary{cursor:pointer}code{overflow-wrap:anywhere}.note{color:#526273}</style>",
        f"<h1>{escape(title)}</h1><p>仅本机审阅，含客户原文和路径，请勿上传或提交。自动原文探针验证通路，不代表业务问法质量。</p>",
        "<p>人工核对：问题是否自然、证据是否充分、表头/时间/单位是否完整、出处是否正确。所有人工结论均待确认；无答案问题只观察返回内容，本轮没有生成或拒答判断。</p>",
    ]
    for item in private:
        question, score = item["question"], item["score"]
        parts.append(
            f'<section><h2>{escape(question["id"])}</h2><pre>{escape(question["query"])}</pre><p class="note">目标位置首次排名：{score["first_relevant_rank"] or "前5未命中/未标注"}；人工审核：待完成</p>'
        )
        for key in question["expected"]:
            record = by_key[tuple(key)]
            excerpt = question.get("target_excerpt", record["text"])
            parts.append(
                f"<details><summary>目标原文片段（完整）</summary><p>{escape(record['source_path'])} · {escape(record['location'])}</p><pre>{escape(excerpt)}</pre></details>"
            )
        for rank, result in enumerate(item["results"], 1):
            meta = result["metadata"]
            parts.append(
                f"<details><summary>候选 {rank} · {escape(meta['source'])} · {escape(meta['location'])}</summary><p><code>{escape(meta['source_path'])}</code></p><p>cosine distance={result['distance']:.4f}（不是置信度）</p><pre>{escape(result['text'])}</pre></details>"
            )
        parts.append("</section>")
    parts.append("</html>")
    return "\n".join(parts)


def main(*, diagnostic_stream=None, protocol_stream=None):
    log = RunLog("evaluation", stream=diagnostic_stream)
    parser = LogArgumentParser(log=log, description=__doc__)
    parser.add_argument("--config", type=Path, help="显式本机 TOML")
    parser.add_argument("--dataset", type=Path, help="自编检索题集；显式自定义文件")
    parser.add_argument("--baseline", type=Path, help="显式先前报告")
    parser.add_argument("--synthetic", action="store_true", required=True)
    with redirect_stdout(protocol_stream if protocol_stream is not None else sys.stdout):
        args = parser.parse_args()
    try:
        with log.step("run"):
            with log.step("config"):
                settings = load_settings(args.config)
                output_root = evaluation_output_root(settings.eval_output_dir)
            with log.step("evaluate"):
                code = evaluate(
                    args,
                    settings=settings,
                    output_root=output_root,
                    stream=protocol_stream,
                    run_id=log.run_id,
                )
                if code:
                    raise LogFailure("EVALUATION_FAILED")
        return 0
    except ConfigError:
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception:
        return 1


def evaluate(args, *, settings, output_root, stream=None, run_id=None):
    index = None
    try:
        records = sample_records()
        data, dataset_sha = read_json(
            getattr(args, "dataset", None) or ROOT / "eval/retrieval_synthetic.json", settings
        )
        questions = retrieval_questions(data, records)
        aliases = {record["source_id"]: record["source_id"] for record in records}
        inputs, skipped = [], []
        baseline, baseline_sha = (
            read_json(args.baseline, settings) if getattr(args, "baseline", None) else (None, None)
        )
        if baseline is not None and not isinstance(baseline, dict):
            raise ValueError("Invalid baseline report")
        print(
            f"准备验证 {len(aliases)} 份资料、{len(records)} 个原文位置；跳过先前失败文件 {len(skipped)} 份。",
            flush=True,
            file=stream,
        )
        started = time.perf_counter()
        with _quiet_parser():
            index = LocalIndex(records, settings=settings)
            chunk_stats = audit_chunks(
                records, index.chunks, index.model.tokenizer, index.model.max_seq_length
            )
        index_seconds = round(time.perf_counter() - started, 3)
        print(
            f"已建立临时索引：{len(index.chunks)} 个片段；正在验证检索。", flush=True, file=stream
        )
        skipped_probes = 0
        public, private = score_queries(index, questions, aliases)
        model_manifest = json.loads(
            (settings.bge_model_dir / "download-manifest.json").read_text(encoding="utf-8")
        )
        report = dict(
            created_at=datetime.now(UTC).isoformat(),
            mode="synthetic_semantic",
            model_id=model_manifest["model_id"],
            model_revision=model_manifest["revision"],
            target_chunk_tokens=350,
            nominal_overlap_tokens=50,
            top_k=5,
            retrieval_unit="source_id + original location; chunk ranks without location deduplication",
            chunk_audit=chunk_stats,
            inputs=inputs,
            skipped_inputs=skipped,
            skipped_probes=skipped_probes,
            index_seconds=index_seconds,
            metrics=metrics(public),
            questions=public,
            metrics_by_sample={
                alias: metrics([row for row in public if row["sample_id"] == alias])
                for alias in sorted({row["sample_id"] for row in public})
            },
            semantic_review="synthetic_labels_only",
            limitations=[
                "Non-whitespace coverage applies only to extracted text, not original media",
                "Real verbatim probes are not semantic business accuracy",
                "Probes exclude numeric-only text and parser-generated labels",
                "XLSX headers remain unconfirmed unless explicitly supplied in parsing",
                "No Qwen, generation, abstention judgement, OCR or persistent index",
            ],
        )
        extend_report(
            report,
            dataset_sha256=dataset_sha,
            records=records,
            run_id=run_id,
            baseline=baseline,
            baseline_sha256=baseline_sha,
        )
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder = output_root / stamp
        folder.mkdir(parents=True)
        (folder / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (folder / "review.html").write_text(
            review_html(private, records, "自编问题回归"),
            encoding="utf-8",
        )
        print(
            json.dumps(
                dict(
                    report=str(folder / "report.json"),
                    chunk_audit=chunk_stats,
                    metrics=report["metrics"],
                ),
                ensure_ascii=False,
            ),
            file=stream,
        )
        return int(
            not chunk_stats["structural_checks_passed"]
            or report["comparison"]["status"] == "incompatible"
            or bool(report["comparison"].get("regressed_cases"))
        )
    finally:
        if index is not None:
            with _quiet_parser():
                index.close()


if __name__ == "__main__":
    raise SystemExit(run_isolated_cli(main, "evaluation"))
