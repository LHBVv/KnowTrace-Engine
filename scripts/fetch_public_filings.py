"""Download the public filings of the public evaluation corpus and verify them.

The corpus of the public evaluation set (#26) stays out of Git. This script reads
``eval/public_filings/manifest.json``, downloads each filing from the statutory
disclosure platform into a local directory, checks the SHA-256 recorded in the
manifest and reports page counts. ``--record`` fills in sha256/bytes/pages for
entries that have none yet; it is only used when the manifest is first frozen.
"""

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) KnowTrace-public-eval/1.0",
    "Referer": "https://www.cninfo.com.cn/",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pages(path):
    from pypdf import PdfReader

    return len(PdfReader(str(path)).pages)


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers=HEADERS)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as part:
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    part.write(chunk)
        except BaseException:
            part.close()
            Path(part.name).unlink(missing_ok=True)
            raise
    Path(part.name).replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "eval" / "public_filings" / "manifest.json"
    )
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "public" / "filings")
    parser.add_argument("--record", action="store_true", help="fill in missing sha256/bytes/pages")
    parser.add_argument(
        "--no-download", action="store_true", help="only verify files already present"
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("protocol") != "public-filings-v1":
        print("MANIFEST_INVALID")
        return 2
    failures = 0
    for filing in manifest["filings"]:
        target = args.dest / filing["file"]
        if not target.exists():
            if args.no_download:
                print(f"{filing['id']}: missing")
                failures += 1
                continue
            download(filing["url"], target)
        digest, size = sha256(target), target.stat().st_size
        count = pages(target)
        if filing.get("sha256") is None:
            if args.record:
                filing.update(sha256=digest, bytes=size, pages=count)
                state = "recorded"
            else:
                state = "unverified (manifest has no sha256)"
        elif filing["sha256"] != digest or filing["bytes"] != size or filing["pages"] != count:
            state = "MISMATCH"
            failures += 1
        else:
            state = "ok"
        print(f"{filing['id']}: {state} bytes={size} pages={count}")
    if args.record:
        args.manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"filings={len(manifest['filings'])} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
