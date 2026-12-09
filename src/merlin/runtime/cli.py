"""CLI for native sessions and self-checking ELF replay."""
from pathlib import Path

from .elf import replay_elf
from .native import run_host_session, run_oot_session
from .toolchain import Tools


def _run(args):
    repeats = {}
    for item in args.repeat:
        name, sep, count = item.partition("=")
        if not sep or name in repeats:
            raise ValueError(f"expected one PHASE=COUNT per phase, got {item!r}")
        repeats[name] = int(count)
    options = {"repeats": repeats, "design": args.design, "engine": args.engine,
               "fidelity": args.fidelity, "timeout_s": args.timeout}
    if hasattr(args, "repo"):
        run_oot_session(args.repo, args.bundle, args.out, **options)
    else:
        run_host_session(args.bundle, args.out, **options)
    print(args.out / "session.json")


def register(commands):
    parser = commands.add_parser("run-oot", help="compile OOT phases, assemble the session ELF and execute it")
    parser.add_argument("repo", type=Path)
    _session_options(parser, design_required=False)

    parser = commands.add_parser("run-host", help="compile and run a linked RV64 session using host phases")
    _session_options(parser, design_required=True)

    parser = commands.add_parser("run-elf", help="run a self-checking RV64 ELF on each selected simulator")
    parser.add_argument("elf", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--engine", action="append", required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=120)
    parser.set_defaults(func=_replay)


def _session_options(parser, *, design_required):
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeat", action="append", default=[], metavar="PHASE=COUNT")
    parser.add_argument("--design", type=Path, required=design_required)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--engine")
    select.add_argument("--fidelity")
    parser.add_argument("--timeout", type=float, default=600)
    parser.set_defaults(func=_run)


def _replay(args):
    report = replay_elf(args.elf, args.target, args.engine, args.out, sha256=args.sha256, design=args.design,
                        tools=Tools.find(), timeout_s=args.timeout)
    print(args.out / "elf-replay.json")
    return 0 if all(result["passed"] for result in report["runs"]) else 1
