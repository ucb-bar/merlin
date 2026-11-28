"""``merlin frontend``: admit, prepare, inspect and verify model2MLIR bundles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _program_paths(values: list[str]) -> dict[str, Path]:
    pairs = {}
    for value in values:
        program, sep, path = value.partition("=")
        if not sep:
            raise SystemExit(f"expected PROGRAM=PATH, got {value!r}")
        pairs[program] = Path(path)
    return pairs


def _inspect(args: argparse.Namespace) -> int:
    from merlin.api import inspect

    root = inspect(args.bundle, out=args.out, baselines=_program_paths(args.baseline),
                          interfaces=_program_paths(args.interfaces), verify=args.verify, native=args.native,
                          snapshots=not args.no_snapshots)
    print(root / "REPORT.md")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    from merlin.api import prepare
    from merlin.compiler.frontend import FrontendRefusal

    try:
        programs = prepare(args.bundle)
    except FrontendRefusal as refusal:
        print(refusal, file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for program in programs:
        path = args.out / f"{program.name}.mlir"
        path.write_text(program.prepared_text)
        print(path)
    return 0


def _verify(args: argparse.Namespace) -> int:
    from merlin.compiler.frontend.verify_command import _run

    args.json, args.native, args.workdir = None, False, None
    return _run(args)


def register(subparsers: argparse._SubParsersAction) -> None:
    inspect = subparsers.add_parser("inspect", help="write received/validated/prepared artifacts and REPORT.md")
    inspect.add_argument("bundle", type=Path)
    inspect.add_argument("--out", type=Path, help="default: out/frontend/<workload>/<format>")
    inspect.add_argument("--baseline", action="append", default=[], metavar="PROGRAM=MLIR",
                         help="previous MLIR of a program to diff against")
    inspect.add_argument("--interfaces", action="append", default=[], metavar="PROGRAM=DIR",
                         help="directory of merlin_iface modules whose contraction shapes to compare")
    inspect.add_argument("--verify", action="store_true", help="run the independent numerical checks")
    inspect.add_argument("--native", action="store_true",
                         help="also compile each program for the host CPU with upstream MLIR/LLVM, run and time it")
    inspect.add_argument("--no-snapshots", action="store_true", help="omit the received and prepared MLIR copies")
    inspect.set_defaults(func=_inspect)

    prepare = subparsers.add_parser("prepare", help="write each program's prepared MLIR")
    prepare.add_argument("bundle", type=Path)
    prepare.add_argument("-o", "--out", type=Path, required=True)
    prepare.set_defaults(func=_prepare)

    verify = subparsers.add_parser("verify", help="same as `merlin verify`")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--min-cosine", type=float, default=0.9999)
    verify.add_argument("--max-rel-l2", type=float, default=1e-3)
    verify.set_defaults(func=_verify)
