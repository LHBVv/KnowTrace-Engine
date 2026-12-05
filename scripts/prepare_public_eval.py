"""Build the inputs of the public evaluation set (#26) from the public filings corpus.

Subcommands:

``sources``  writes a ``quality-sources-v1`` manifest for
``scripts/prepare_quality_materials.py snapshot`` from ``eval/public_filings/manifest.json``
after verifying that every downloaded filing still matches its recorded SHA-256.

``compile``  turns the human-readable ``authoring.json`` (questions, answer points and
quotes given as document id + page + verbatim line) into a ``quality-candidates-v1``
file bound to one snapshot, located by character offsets and run through the shared
validator.

``freeze``   records the SHA-256 of the candidate file, the snapshot and the corpus
manifest in ``freeze.json`` so later baseline runs can refuse changed inputs; with
``--variants`` also the writing-variant file checked against the set (#3), and with
``--sealed`` the hashes and counts of a set frozen off the repository (the blind set).

No model is started and nothing is downloaded here; the corpus comes from
``scripts/fetch_public_filings.py``, the logic lives in kb_agent.evaluation.public_filings.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation import public_filings  # noqa: E402

MANIFEST = ROOT / "eval" / "public_filings" / "manifest.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # LF on every platform: freeze.json records the SHA-256 of these exact bytes.
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def manifest_with_sha(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def sources(args):
    manifest, manifest_sha = manifest_with_sha(args.manifest)
    # The reference names the manifest actually read: the v1.4 blind set (#72) has its own.
    name = args.manifest.resolve().relative_to(ROOT).as_posix()
    request = public_filings.sources_request(manifest, manifest_sha, args.dest, name)
    write(args.output, request)
    print(f"sources={len(request['documents'])} manifest_sha256={manifest_sha} -> {args.output}")
    return 0


def compile_candidates(args):
    candidates, counts = public_filings.compile_candidates(
        read(args.authoring), read(args.snapshot)
    )
    write(args.output, candidates)
    print(json.dumps(counts, ensure_ascii=False), "->", args.output)
    return 0


def freeze(args):
    manifest, manifest_sha = manifest_with_sha(args.manifest)
    record = public_filings.freeze_record(
        read(args.candidates),
        args.candidates,
        read(args.snapshot),
        args.snapshot,
        manifest,
        manifest_sha,
        variants=read(args.variants) if args.variants else None,
        variants_path=args.variants,
        sealed=read(args.sealed) if args.sealed else None,
        sealed_path=args.sealed,
        sidecars=args.sidecar or (),
    )
    write(args.output, record)
    print(json.dumps(record, ensure_ascii=False), "->", args.output)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("sources", help="write the quality-sources-v1 manifest")
    source.add_argument("--manifest", type=Path, default=MANIFEST)
    source.add_argument("--dest", type=Path, default=ROOT / "data" / "public" / "filings")
    source.add_argument("--output", type=Path, required=True)
    source.set_defaults(run=sources)
    compiled = commands.add_parser("compile", help="authoring.json + snapshot -> candidates.json")
    compiled.add_argument("--authoring", type=Path, required=True)
    compiled.add_argument("--snapshot", type=Path, required=True)
    compiled.add_argument("--output", type=Path, required=True)
    compiled.set_defaults(run=compile_candidates)
    frozen = commands.add_parser("freeze", help="record the input hashes in freeze.json")
    frozen.add_argument("--candidates", type=Path, required=True)
    frozen.add_argument("--snapshot", type=Path, required=True)
    frozen.add_argument("--manifest", type=Path, default=MANIFEST)
    frozen.add_argument("--variants", type=Path, help="writing variants of this set (#3)")
    frozen.add_argument("--sealed", type=Path, help="freeze record of a set kept off the repo")
    frozen.add_argument(
        "--sidecar",
        type=Path,
        action="append",
        help="a case list (JSON array) or map hashed by name (#102)",
    )
    frozen.add_argument("--output", type=Path, required=True)
    frozen.set_defaults(run=freeze)
    args = parser.parse_args()
    try:
        return args.run(args)
    except public_filings.PublicFilingsError as exc:
        print(f"failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
