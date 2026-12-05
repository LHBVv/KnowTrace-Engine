"""Rewrite the frozen public questions for retrieval (K4) and record every call.

One structured model call per question (retrieval.rewrite): the library's company names and
today's date go with it, nothing else from the library. Each accepted rewrite, or the reason
it was discarded, is written to ``rewrites.json``; ``calls.json`` keeps every request and
response. ``scripts/public_retrieval_compare.py --rewrites rewrites.json`` then searches the
rewrites with the question's own candidates kept. Spends only the rewrite calls; no GPU.
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.config import load_settings  # noqa: E402
from kb_agent.evaluation.recording import write_json  # noqa: E402
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway  # noqa: E402
from kb_agent.retrieval import rewrite  # noqa: E402
from kb_agent.retrieval.companies import CompanyDirectory  # noqa: E402
from kb_agent.storage.catalog import Catalog  # noqa: E402


def questions(candidates, variants):
    """(key, question) for every frozen turn, then every writing variant."""
    for case in candidates["cases"]:
        for turn in case["turns"]:
            yield f"{case['id']}/{turn['id']}", turn["question"]
    for item in (variants or {}).get("variants", []):
        yield f"variant:{item['id']}", item["question"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Settings of the library")
    parser.add_argument(
        "--candidates", type=Path, default=ROOT / "eval" / "public_filings" / "candidates.json"
    )
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--today", default=date.today().isoformat())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    candidate_bytes = args.candidates.read_bytes()
    candidates = json.loads(candidate_bytes)
    variants = json.loads(args.variants.read_text(encoding="utf-8")) if args.variants else None
    with Catalog(settings.data_dir) as catalog:
        repository = catalog.snapshot()
        directory = CompanyDirectory(repository.records())
        corpus_id = repository.corpus_id
    companies = sorted(c.name for c in directory.companies.values())
    gateway = OpenAICompatibleGateway(settings)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, calls = [], []
    for key, question in questions(candidates, variants):
        payload = rewrite.build_payload(question, companies, args.today, settings.model_alias)
        try:
            response, metadata = gateway.complete_bounded(
                payload,
                token_limit=settings.context_tokens,
                deadline=time.monotonic() + 60,
                cancelled=lambda: False,
            )
        except Exception as exc:  # A failed call means no rewrite, never a guessed one.
            rows.append(dict(key=key, question=question, rewrite=None, reason=type(exc).__name__))
            calls.append(dict(key=key, payload=payload, error=type(exc).__name__))
            continue
        value, reason = rewrite.resolve(response, question, directory)
        usage = response.get("usage") or {}
        rows.append(
            dict(
                key=key,
                question=question,
                rewrite=value,
                reason=reason,
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                generation_ms=metadata.get("generation_ms"),
            )
        )
        calls.append(dict(key=key, payload=payload, response=response))
        print(json.dumps(dict(key=key, accepted=value is not None, reason=reason)), flush=True)
    result = dict(
        protocol=rewrite.VERSION,
        prompt_sha256=hashlib.sha256(rewrite.PROMPT.encode()).hexdigest(),
        model_alias=settings.model_alias,
        today=args.today,
        corpus_id=corpus_id,
        companies=companies,
        candidates_file_sha256=hashlib.sha256(candidate_bytes).hexdigest(),
        rows=rows,
    )
    write_json(args.output / "rewrites.json", result)
    write_json(args.output / "calls.json", dict(calls=calls))
    accepted = sum(r["rewrite"] is not None for r in rows)
    reasons = {}
    for row in rows:
        if row["reason"]:
            reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    print(json.dumps(dict(questions=len(rows), accepted=accepted, discarded=reasons)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
