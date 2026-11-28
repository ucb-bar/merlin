"""Inspect a shared design or construct one bounded-exact matrix test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .io import load_design


def register(subparsers):
    inspect = subparsers.add_parser("inspect", help="validate and summarize the four design files")
    inspect.add_argument("spec", type=Path)
    inspect.set_defaults(func=_checked(_inspect))
    generate = subparsers.add_parser("generate", help="construct one bounded-exact integer matrix test")
    generate.add_argument("spec", type=Path)
    generate.add_argument("--case", required=True)
    generate.add_argument("--out", type=Path, required=True)
    generate.set_defaults(func=_checked(_generate))


def _checked(callback):
    def call(args):
        try:
            return callback(args) or 0
        except (OSError, ValueError, NotImplementedError) as error:
            print(f"design: {error}", file=sys.stderr)
            return 2
    return call


def _inspect(args):
    design = load_design(args.spec)
    print(json.dumps({"target": design.name, "design_sha256": design.sha256,
                      "instructions": len(design.isa["instructions"]),
                      "memories": {name: design.memory(name) for name in design.software["memories"]},
                      "mappings": list(design.software["mappings"]),
                      "cases": [row["name"] for row in design.application["matmuls"]],
                      "unresolved": {key: view["unresolved"] for key, view in design.record().items()
                                     if isinstance(view, dict) and "unresolved" in view}}, indent=2))


def _generate(args):
    from merlin.testgen import generate_matmul

    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("test output must be a fresh directory")
    test = generate_matmul(load_design(args.spec), args.case)
    args.out.mkdir(parents=True)
    (args.out / "program.mlir").write_text(test.pop("program"), encoding="utf-8")
    (args.out / "test.json").write_text(json.dumps(test, indent=1) + "\n", encoding="utf-8")
    print(args.out)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="merlin design")
    register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except (OSError, ValueError, NotImplementedError) as error:
        parser.exit(1, f"design: {error}\n")
