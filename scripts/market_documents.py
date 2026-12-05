"""Write importable market-data documents from a frozen snapshot (#94 step 2).

One DOCX per company and calendar year (``<code>_<year>_market.docx``): a title the document
metadata reads (code, short name, year, type "market"), a notice, then one paragraph per
trading day, each saying it is market data and not a filing's text. Import them like any
filing; an answer then cites a day the way it cites a filing page. ``--output`` must not
exist. Reads only the snapshot; no network.

    python scripts/market_documents.py --snapshot data/public/market/snapshot-20261102 \
        --output data/public/market/snapshot-20261102-docs --codes 600519 002594
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.market import Snapshot, write_documents  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", type=Path, required=True, help="frozen snapshot directory")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the DOCX")
    parser.add_argument("--codes", nargs="*", default=None, help="stock codes (default: all)")
    args = parser.parse_args()
    snapshot = Snapshot(args.snapshot)
    unknown = set(args.codes or ()) - set(snapshot.companies)
    if unknown:
        raise SystemExit(f"快照里没有这些代码：{sorted(unknown)}")
    for path in write_documents(snapshot, args.output, codes=args.codes):
        print(path.name)


if __name__ == "__main__":
    main()
