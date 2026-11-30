"""CLI for the native OOT session assembler."""
from pathlib import Path

from .native import run_oot_session


def _run(args):
    repeats = {}
    for item in args.repeat:
        name, sep, count = item.partition("=")
        if not sep or name in repeats:
            raise ValueError(f"expected one PHASE=COUNT per phase, got {item!r}")
        repeats[name] = int(count)
    run_oot_session(args.repo, args.bundle, args.out, repeats=repeats, design=args.design, engine=args.engine,
                    fidelity=args.fidelity, timeout_s=args.timeout)
    print(args.out / "session.json")


def register(commands):
    parser = commands.add_parser("run-oot", help="compile OOT phases, assemble the session ELF and execute it")
    parser.add_argument("repo", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeat", action="append", default=[], metavar="PHASE=COUNT")
    parser.add_argument("--design", type=Path)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--engine")
    select.add_argument("--fidelity")
    parser.add_argument("--timeout", type=float, default=600)
    parser.set_defaults(func=_run)
