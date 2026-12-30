"""The ``merlin`` command. Each command group lives with the component that owns it.

A group module defines ``register(subparsers)``; each registered subcommand sets ``func`` to a
callable that takes the parsed arguments and returns an exit status. A group that is a single
command defines ``configure(parser)`` instead and sets ``func`` on the group's own parser.
"""

from __future__ import annotations

import argparse
import importlib

GROUPS = {
    "design": ("merlin.contracts.cli", "inspect a design description and derive tests and workloads from it"),
    "frontend": ("merlin.compiler.frontend.cli", "check, prepare and inspect model bundles"),
    "circt": ("merlin.tools.circt.cli", "extract hardware facts from a design's RTL and show them"),
    "cca": ("merlin.tools.cca.cli", "recover accelerator commands from compiled programs and compare them"),
    "verify": ("merlin.compiler.frontend.verify_command", "prepare a model bundle and check its numbers independently"),
    "lower": ("merlin.compiler.pipeline.cli", "compile a model bundle for a design"),
    "schedule": ("merlin.compiler.schedule.cli", "inspect and check device schedules"),
    "lib": ("merlin.library", "list library transformations and select optimization guidance"),
    "oot": ("merlin.oot.cli", "create, check, run and grade out-of-tree compiler repositories"),
    "runtime": ("merlin.runtime.cli", "compile, link and run native programs"),
    "agent": ("merlin.agent.cli", "run and inspect agent experiments"),
    "cache": ("merlin.common.cache_cli", "show and shrink the cache shared between runs"),
    "out": ("merlin.common.out_cli", "show and tidy the generated-output folder"),
    "setup": ("merlin.common.checkout", "make this checkout ready to work in, or undo that"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="merlin", description="Build and evaluate accelerator compilers.")
    groups = parser.add_subparsers(dest="group", required=True)
    for name, (module, summary) in GROUPS.items():
        group = importlib.import_module(module)
        if hasattr(group, "configure"):
            group.configure(groups.add_parser(name, help=summary))
        else:
            group.register(groups.add_parser(name, help=summary).add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
