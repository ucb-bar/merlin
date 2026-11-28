"""The ``merlin`` command. Each command group lives with the component that owns it.

A group module defines ``register(subparsers)``; each registered subcommand sets ``func`` to a
callable that takes the parsed arguments and returns an exit status.
"""

from __future__ import annotations

import argparse
import importlib

GROUPS = {
    "frontend": "merlin.compiler.frontend.cli",
    "circt": "merlin.tools.circt.cli",
    "cca": "merlin.tools.cca.cli",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="merlin")
    groups = parser.add_subparsers(dest="group", required=True)
    for name, module in GROUPS.items():
        importlib.import_module(module).register(groups.add_parser(name).add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
