"""Regenerate the Python code for the gRPC contract copy and compare it with the tree.

The contract copy ``proto/knowtrace/engine/v1/engine.proto`` is read-only in this repository
(#18); the modules generated from it live under ``src/knowtrace/engine/v1/`` and are committed
so the runtime needs only grpcio and protobuf. CI runs this script to prove that the committed
code is exactly what the pinned grpcio-tools produces from the proto copy, and that the copy
still matches the source record in ``proto/source.json``. After a contract sync, run it with
``--write`` to regenerate in place (#22).
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTO_DIR = ROOT / "proto"
PROTO_NAME = "knowtrace/engine/v1/engine.proto"
PROTO = PROTO_DIR / PROTO_NAME
SOURCE = PROTO_DIR / "source.json"
TARGET = ROOT / "src" / "knowtrace" / "engine" / "v1"
GENERATED = ("engine_pb2.py", "engine_pb2.pyi", "engine_pb2_grpc.py")


def source_record_problems():
    record = json.loads(SOURCE.read_text(encoding="utf-8"))
    entry = record["files"][PROTO_NAME]
    digest = hashlib.sha256(PROTO.read_bytes()).hexdigest()
    if digest != entry["sha256"]:
        return [
            f"proto/{PROTO_NAME}: sha256 {digest[:12]}... does not match proto/source.json; "
            "the copy is read-only here, resync it from the Server commit instead of editing"
        ]
    return []


def generate(out_dir):
    import grpc_tools

    include = Path(grpc_tools.__file__).resolve().parent / "_proto"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"-I{PROTO_DIR}",
            f"-I{include}",
            f"--python_out={out_dir}",
            f"--grpc_python_out={out_dir}",
            f"--pyi_out={out_dir}",
            str(PROTO),
        ],
        check=True,
    )
    produced = out_dir / "knowtrace" / "engine" / "v1"
    names = sorted(path.name for path in produced.iterdir())
    if names != sorted(GENERATED):
        raise SystemExit(f"unexpected generated files: {names}")
    # protoc writes LF; the committed files are compared after newline normalisation so
    # a CRLF checkout on Windows does not count as a difference.
    return {name: (produced / name).read_bytes().replace(b"\r\n", b"\n") for name in GENERATED}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="regenerate into src/knowtrace/engine/v1/"
    )
    args = parser.parse_args(argv)
    problems = source_record_problems()
    with tempfile.TemporaryDirectory() as temp:
        generated = generate(Path(temp))
    if args.write:
        TARGET.mkdir(parents=True, exist_ok=True)
        for name, content in generated.items():
            (TARGET / name).write_bytes(content)
        print(f"wrote {len(generated)} generated modules to {TARGET.relative_to(ROOT)}")
    else:
        for name, content in generated.items():
            current = TARGET / name
            if not current.is_file():
                problems.append(f"{name}: missing; run scripts/check_proto_codegen.py --write")
            elif current.read_bytes().replace(b"\r\n", b"\n") != content:
                problems.append(
                    f"{name}: differs from the code the pinned grpcio-tools generates; "
                    "run scripts/check_proto_codegen.py --write and commit the result"
                )
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    if not args.write:
        print(f"Generated contract code matches the proto copy ({len(GENERATED)} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
