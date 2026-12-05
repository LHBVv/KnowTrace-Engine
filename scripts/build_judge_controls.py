"""Build the judge-controls-v2 calibration fixture for #57 without starting any model.

- ``constructed``: the rule-made items (part A) from the frozen public question set:
  regression and holdout only, a fixed seed, every input's SHA-256 recorded.
- ``natural-sample``: real units (part B) from finished baseline runs, stratified by unit
  kind and question type, into a new directory: ``sample.json`` (the private manifest) and
  one blind packet per annotator (``packet-claude.json``, ``packet-codex.json``). No review
  file of a run is read, so no judge verdict reaches a packet.
- ``natural-import``: the two filled receipts (and, optionally, the user's adjudication)
  into a new directory: ``natural.json`` (a v2 fixture with the natural gold),
  ``disagreements.json`` / ``disagreements.md`` and ``adjudication-template.json``.
- ``combine``: one constructed and one natural fixture into the fixture a judge run uses.
- ``provenance``: evidence entries gain their source file and location (judge v3).
- ``units``: a provenance fixture's evidence entries gain their money unit (judge v4).

Outputs are new files or directories (never overwritten); inside this checkout they must
lie under ``output/``. Inputs from the sealed blind set (by path or file SHA-256) are
refused before they are read further.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.evaluation import judge_constructed as constructed  # noqa: E402
from kb_agent.evaluation import judge_controls as controls  # noqa: E402
from kb_agent.evaluation import judge_natural as natural  # noqa: E402
from kb_agent.evaluation.common import evaluation_output_root  # noqa: E402
from kb_agent.evaluation.recording import write_json  # noqa: E402

FIXTURE = controls.FIXTURE_V2
QUESTIONS = ROOT / "eval" / "public_filings"


def read(path, sealed):
    """Bytes, SHA-256 and JSON of one input; blind-set paths and files are refused first."""
    constructed.refuse_blind(paths=[path])
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    constructed.refuse_blind(hashes=[sha], sealed=sealed)
    return json.loads(raw), sha


def sealed_inputs():
    raw = constructed.SEALED_SOURCE.read_bytes()
    return constructed.sealed_hashes(json.loads(raw))


def new_output(path):
    target = evaluation_output_root(path.absolute())
    constructed.refuse_blind(paths=[target])
    if target.exists():
        raise SystemExit(f"OUTPUT_EXISTS {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def new_directory(path):
    target = new_output(path)
    target.mkdir()
    return target


def frozen_inputs(args, sealed):
    candidates, candidates_sha = read(args.candidates.absolute(), sealed)
    freeze, freeze_sha = read(args.freeze.absolute(), sealed)
    snapshot, snapshot_sha = read(args.snapshot.absolute(), sealed)
    hashes = dict(candidates=candidates_sha, snapshot=snapshot_sha, freeze=freeze_sha)
    return candidates, freeze, snapshot, hashes


def build_constructed(args):
    sealed = sealed_inputs()
    candidates, freeze, snapshot, hashes = frozen_inputs(args, sealed)
    part, items = constructed.build(
        candidates,
        snapshot,
        freeze,
        candidates_file_sha256=hashes["candidates"],
        snapshot_file_sha256=hashes["snapshot"],
        freeze_file_sha256=hashes["freeze"],
        seed=args.seed,
        sealed=sealed,
    )
    fixture = dict(protocol=FIXTURE, constructed=part, natural=None, items=items)
    output = new_output(args.output)
    write_json(output, fixture)
    return dict(
        output=str(output),
        items=len(items),
        positives=part["positives"],
        negatives=part["negatives"],
        made=part["made"],
        short=part["short"],
        model_started=False,
    )


def run_directories(args):
    paths = [Path(p) for p in args.runs or []]
    if args.runs_file is not None:
        constructed.refuse_blind(paths=[args.runs_file.absolute()])
        text = args.runs_file.read_text(encoding="utf-8")
        paths += [Path(p) for p in natural.runs_from_file(text)]
    if not paths or len({p.absolute() for p in paths}) != len(paths):
        raise SystemExit("RUNS_REQUIRED (each once)")
    return [p.absolute() for p in paths]


def build_natural_sample(args):
    sealed = sealed_inputs()
    candidates, freeze, snapshot, hashes = frozen_inputs(args, sealed)
    inputs = natural.frozen(candidates, snapshot, freeze, hashes, sealed)
    runs = []
    for directory in run_directories(args):
        constructed.refuse_blind(paths=[directory])
        raw_bytes = (directory / "report.json").read_bytes()
        raw = json.loads(raw_bytes)
        context = natural.load_run(directory, raw, candidates, snapshot, inputs, hashes, sealed)
        runs.append(
            dict(
                label=directory.name,
                report_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                split=raw["split"],
                strategies=raw["strategies"],
                context=context,
            )
        )
    manifest = natural.build_sample(
        runs,
        candidates_file_sha256=hashes["candidates"],
        snapshot_file_sha256=hashes["snapshot"],
        freeze_file_sha256=hashes["freeze"],
        pages=natural.pages_of(snapshot),
        seed=args.seed,
    )
    output = new_directory(args.output_dir)
    write_json(output / "sample.json", manifest)
    for name, packet in natural.packets(manifest).items():
        write_json(output / f"packet-{name}.json", packet)
    return dict(
        output=str(output),
        items=len(manifest["items"]),
        strata=manifest["strata"],
        census=manifest["census"],
        model_started=False,
    )


def import_natural(args):
    sealed = sealed_inputs()
    manifest, _ = read(args.sample.absolute(), sealed)
    receipts = {}
    for name in natural.ANNOTATORS:
        receipts[name], _ = read(getattr(args, name).absolute(), sealed)
    adjudication = None
    if args.adjudication is not None:
        adjudication, _ = read(args.adjudication.absolute(), sealed)
    part, items, listing, template = natural.merge(manifest, receipts, adjudication)
    output = new_directory(args.output_dir)
    fixture = dict(protocol=FIXTURE, constructed=None, natural=part, items=items)
    if items:
        controls.validate_v2(fixture, sealed=sealed)
        write_json(output / "natural.json", fixture)
    write_json(output / "disagreements.json", listing)
    (output / "disagreements.md").write_text(
        natural.markdown(listing), encoding="utf-8", newline="\n"
    )
    write_json(output / "adjudication-template.json", template)
    return dict(
        output=str(output),
        gold=len(items),
        **{k: part[k] for k in ("sampled", "agreed", "disagreed", "adjudicated", "excluded")},
        exclusion_rate=part["exclusion_rate"],
    )


def combine(args):
    sealed = sealed_inputs()
    left, _ = read(args.constructed.absolute(), sealed)
    right, _ = read(args.natural.absolute(), sealed)
    for value in (left, right):
        controls.validate_v2(value, sealed=sealed)
    fixture = natural.combine(left, right)
    controls.validate_v2(fixture, sealed=sealed)
    output = new_output(args.output)
    write_json(output, fixture)
    return dict(output=str(output), items=len(fixture["items"]))


def provenance(args):
    """A copy of a fixture whose evidence entries name their source file and location (v3)."""
    sealed = sealed_inputs()
    data, _ = read(args.fixture.absolute(), sealed)
    controls.validate_v2(data, sealed=sealed)
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    fixture = controls.with_provenance(data, snapshot, args.runs_root.absolute())
    controls.validate_v2(fixture, sealed=sealed)
    output = new_output(args.output)
    write_json(output, fixture)
    return dict(output=str(output), items=len(fixture["items"]))


def units(args):
    """A copy of a provenance fixture whose evidence entries carry their money unit (v4)."""
    sealed = sealed_inputs()
    data, _ = read(args.fixture.absolute(), sealed)
    controls.validate_v2(data, sealed=sealed)
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    fixture = controls.with_units(data, snapshot)
    output = new_output(args.output)
    write_json(output, fixture)
    changed = sum(a != b for a, b in zip(data["items"], fixture["items"], strict=True))
    return dict(output=str(output), items=len(fixture["items"]), with_unit=changed)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)

    def frozen_arguments(command):
        command.add_argument("--candidates", type=Path, default=QUESTIONS / "candidates.json")
        command.add_argument("--freeze", type=Path, default=QUESTIONS / "freeze.json")
        command.add_argument("--snapshot", type=Path, required=True)

    made = commands.add_parser("constructed", help="Rule-made items from the frozen set")
    frozen_arguments(made)
    made.add_argument("--seed", default=constructed.DEFAULT_SEED)
    made.add_argument("--output", type=Path, required=True)
    sampled = commands.add_parser("natural-sample", help="Blind packets from baseline runs")
    frozen_arguments(sampled)
    sampled.add_argument("--runs", nargs="*", type=Path, help="Finished run directories")
    sampled.add_argument("--runs-file", type=Path, help="A runs.txt listing them")
    sampled.add_argument("--seed", default=natural.DEFAULT_SEED)
    sampled.add_argument("--output-dir", type=Path, required=True)
    merged = commands.add_parser("natural-import", help="Merge the two receipts into gold")
    merged.add_argument("--sample", type=Path, required=True)
    merged.add_argument("--claude", type=Path, required=True)
    merged.add_argument("--codex", type=Path, required=True)
    merged.add_argument("--adjudication", type=Path)
    merged.add_argument("--output-dir", type=Path, required=True)
    joined = commands.add_parser("combine", help="One fixture from constructed and natural")
    joined.add_argument("--constructed", type=Path, required=True)
    joined.add_argument("--natural", type=Path, required=True)
    joined.add_argument("--output", type=Path, required=True)
    added = commands.add_parser(
        "provenance", help="Evidence entries gain their source file and location (v3 judge)"
    )
    added.add_argument("--fixture", type=Path, required=True)
    added.add_argument("--snapshot", type=Path, required=True)
    added.add_argument(
        "--runs-root", type=Path, default=ROOT / "output" / "public-eval", help="natural origins"
    )
    added.add_argument("--output", type=Path, required=True)
    united = commands.add_parser(
        "units", help="Provenance evidence entries gain their money unit (v4 judge)"
    )
    united.add_argument("--fixture", type=Path, required=True)
    united.add_argument("--snapshot", type=Path, required=True)
    united.add_argument("--output", type=Path, required=True)
    return result


COMMANDS = {
    "constructed": build_constructed,
    "natural-sample": build_natural_sample,
    "natural-import": import_natural,
    "combine": combine,
    "provenance": provenance,
    "units": units,
}


def main(argv=None):
    args = parser().parse_args(argv)
    result = COMMANDS[args.command](args)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
