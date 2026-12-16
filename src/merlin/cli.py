"""The ``merlin`` command. Each command group lives with the component that owns it.

A group module defines ``register(subparsers)``; each registered subcommand sets ``func`` to a
callable that takes the parsed arguments and returns an exit status. A group that is a single
command defines ``configure(parser)`` instead and sets ``func`` on the group's own parser.
"""

from __future__ import annotations

import argparse
import importlib

GROUPS = {
    "design": "merlin.contracts.cli",
    "frontend": "merlin.compiler.frontend.cli",
    "circt": "merlin.tools.circt.cli",
    "cca": "merlin.tools.cca.cli",
    "verify": "merlin.compiler.frontend.verify_command",
    "lower": "merlin.compiler.pipeline.cli",
    "schedule": "merlin.compiler.schedule.cli",
    "lib": "merlin.library",
    "oot": "merlin.oot.cli",
    "runtime": "merlin.runtime.cli",
    "agent": "merlin.agent.cli",
    "cache": "merlin.common.cache_cli",
    "out": "merlin.common.out_cli",
    "setup": "merlin.common.checkout",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="merlin")
    groups = parser.add_subparsers(dest="group", required=True)
    for name, module in GROUPS.items():
        group = importlib.import_module(module)
        if hasattr(group, "configure"):
            group.configure(groups.add_parser(name))
        else:
            group.register(groups.add_parser(name).add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
