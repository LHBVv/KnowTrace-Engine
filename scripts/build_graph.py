"""Build the relation store of one library (#95 step 1): keyword-chosen records, checked relations.

Reads the library's current corpus (no write to it), keeps the records whose text names a
relation keyword (graph.extract.KEYWORDS), sends them in batches of five to the configured
OpenAI-compatible model and stores each relation that passes the checks, with its source,
in ``--output`` (a SQLite file). Resumable: records already done are skipped, so a stopped
build continues. ``--dry-run`` only counts records and estimates tokens and cost, with no
model call. ``--companies`` limits it to some stock codes; ``--max-cny`` stops before the
estimated spend passes the cap. Numbers only on stdout; calls are kept in ``<output>.calls.json``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.config import load_settings  # noqa: E402
from kb_agent.graph import extract  # noqa: E402
from kb_agent.graph.store import GraphStore  # noqa: E402
from kb_agent.storage.interfaces import create_corpus_catalog  # noqa: E402

PRICES = dict(input=1.0, output=2.0)  # CNY per million tokens, the DeepSeek flash list price
CHARS_PER_TOKEN = 1.4  # Chinese filings, measured on the K1 token check (#30)


def cost(input_tokens, output_tokens):
    return (input_tokens * PRICES["input"] + output_tokens * PRICES["output"]) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="the library's settings.toml")
    parser.add_argument("--output", type=Path, required=True, help="relation store (.sqlite)")
    parser.add_argument("--companies", nargs="*", default=None, help="stock codes to include")
    parser.add_argument("--limit", type=int, default=None, help="at most this many batches")
    parser.add_argument("--max-cny", type=float, default=2.0, help="stop before passing this")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    settings = load_settings(args.config)
    with create_corpus_catalog(settings) as catalog:
        with catalog.read_transaction():
            corpus_id = catalog.corpus_descriptor()["corpus_id"]
            records = catalog.snapshot().records()
    if args.companies:
        records = [r for r in records if r.get("doc_stock_code") in set(args.companies)]
    chosen = extract.candidates(records)
    characters = sum(len(r["text"]) for r in chosen)
    estimate_in = int(characters / CHARS_PER_TOKEN) + 700 * len(extract.batches(chosen))
    estimate_out = 150 * len(extract.batches(chosen))
    summary = dict(
        records=len(records),
        chosen=len(chosen),
        batches=len(extract.batches(chosen)),
        estimated_input_tokens=estimate_in,
        estimated_output_tokens=estimate_out,
        estimated_cny=round(cost(estimate_in, estimate_out), 2),
    )
    if args.dry_run:
        print(json.dumps(summary))
        return
    from kb_agent.llm.openai_compatible import OpenAICompatibleGateway

    gateway = OpenAICompatibleGateway(settings)
    calls, spent_in, spent_out, rejected, examples = [], 0, 0, {}, []
    with GraphStore(args.output, corpus_id) as store:
        done = store.done()
        todo = [b for b in extract.batches([r for r in chosen if r["position_id"] not in done])]
        if args.limit is not None:
            todo = todo[: args.limit]
        for batch in todo:
            if cost(spent_in, spent_out) >= args.max_cny:
                summary["stopped"] = "max_cny"
                break
            request = extract.payload(batch, settings.model_alias)
            started = time.monotonic()
            response, metadata = gateway.complete_bounded(
                request,
                token_limit=settings.context_tokens,
                deadline=time.monotonic() + settings.llm_timeout_seconds,
            )
            usage = response.get("usage") or {}
            spent_in += usage.get("prompt_tokens") or 0
            spent_out += usage.get("completion_tokens") or 0
            relations, why = extract.parse(response, batch, examples)
            for reason, count in why.items():
                rejected[reason] = rejected.get(reason, 0) + count
            store.add(relations, [r["position_id"] for r in batch])
            calls.append(
                dict(
                    positions=[r["position_id"] for r in batch],
                    kept=len(relations),
                    rejected=why,
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    ms=round((time.monotonic() - started) * 1000),
                )
            )
        summary.update(
            store.counts(),
            calls=len(calls),
            input_tokens=spent_in,
            output_tokens=spent_out,
            cny=round(cost(spent_in, spent_out), 4),
            rejected=rejected,
        )
    calls_path = args.output.with_name(args.output.name + ".calls.json")
    existing = json.loads(calls_path.read_text(encoding="utf-8")) if calls_path.exists() else []
    calls_path.write_text(
        json.dumps(existing + calls, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    if examples:
        # Rejected items for review: names, quote and reason; local output only.
        args.output.with_name(args.output.name + ".rejected.json").write_text(
            json.dumps(examples, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
        )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
