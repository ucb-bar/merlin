"""CLI for native sessions and self-checking ELF replay."""
from pathlib import Path

from .elf import replay_elf, trace_grouped_elf
from .host_phase import HostProfile, compile_host
from .native import run_host_session, run_oot_session
from .toolchain import Tools, host_link_inputs


def _run(args):
    repeats = {}
    for item in args.repeat:
        name, sep, count = item.partition("=")
        if not sep or name in repeats:
            raise ValueError(f"expected one PHASE=COUNT per phase, got {item!r}")
        repeats[name] = int(count)
    options = {"repeats": repeats, "design": args.design, "engine": args.engine,
               "fidelity": args.fidelity, "timeout_s": args.timeout, "argument_layout": args.argument_layout,
               "rotate_feedback": args.rotate_feedback}
    if hasattr(args, "repo"):
        run_oot_session(args.repo, args.bundle, args.out, **options)
    else:
        run_host_session(args.bundle, args.out, **options)
    print(args.out / "session.json")


def register(commands):
    parser = commands.add_parser("compile-host", help="compile standard scalar or tensor MLIR to a host object")
    parser.add_argument("source", type=Path)
    parser.add_argument("--entry", default="forward")
    parser.add_argument("--repo", type=Path, help="load the target options from the OOT runtime profile")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the object and lowering artifacts")
    parser.add_argument("--timeout", type=float, default=300)
    parser.set_defaults(func=_compile_host)

    parser = commands.add_parser("link", help="link host and device objects into a native executable")
    parser.add_argument("inputs", nargs="+", type=Path, help="ordered objects and optional C or assembly sources")
    parser.add_argument("--repo", type=Path, help="load toolchain and link inputs from the OOT runtime profile")
    parser.add_argument("--out", type=Path, required=True, help="output ELF")
    parser.set_defaults(func=_link)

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

    parser = commands.add_parser("trace-grouped-elf", help="observe checked grouped calls on pinned functional Spike")
    parser.add_argument("elf", type=Path)
    parser.add_argument("source", type=Path, help="placed MLIR verified by the OOT compile")
    parser.add_argument("compiled", type=Path, help="OOT compile directory containing the grouped ABI receipt")
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="expected digest of the linked self-checking ELF")
    parser.add_argument("--engine", help="functional Spike option declared by the selected target")
    parser.add_argument("--sims", type=Path, help="simulator declaration directory (defaults to the target's registry)")
    parser.add_argument("--isa", help="RV64 ISA required by the linked harness")
    parser.add_argument("--out", type=Path, required=True, help="output JSON command trace")
    parser.add_argument("--timeout", type=float, default=120)
    parser.set_defaults(func=_trace_grouped)


def _session_options(parser, *, design_required):
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeat", action="append", default=[], metavar="PHASE=COUNT")
    parser.add_argument("--design", type=Path, required=design_required)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--engine")
    select.add_argument("--fidelity")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--argument-layout", choices=("auto", "near", "far"), default="auto",
                        help="use the built-in RV64 near or far argument layout (auto selects for large images)")
    parser.add_argument("--rotate-feedback", action="store_true",
                        help="alternate disjoint buffers for eligible recurrent state")
    parser.set_defaults(func=_run)


def _compile_host(args):
    source = args.source.resolve(strict=True)
    profile = HostProfile.load(args.repo) if args.repo is not None else HostProfile()
    args.out.mkdir(parents=True)
    artifact = compile_host(source, args.out, None, args.timeout, profile=profile, entry=args.entry,
                            destination=args.out / "host.o")
    print(artifact)


def _link(args):
    inputs = [source.resolve(strict=True) for source in args.inputs]
    output = args.out.resolve()
    if output in inputs:
        raise ValueError("the link output must differ from each input")
    tools = Tools.find(repo=args.repo)
    output.parent.mkdir(parents=True, exist_ok=True)
    if error := tools.link(inputs, output, link_inputs=host_link_inputs(tools.profile, include_device=True)):
        raise RuntimeError(f"native link: {error}")
    print(args.out)


def _replay(args):
    report = replay_elf(args.elf, args.target, args.engine, args.out, sha256=args.sha256, design=args.design,
                        tools=Tools.find(), timeout_s=args.timeout)
    print(args.out / "elf-replay.json")
    return 0 if all(result["passed"] for result in report["runs"]) else 1


def _trace_grouped(args):
    import subprocess
    import sys

    from merlin.common.digest import write_pretty_json
    from merlin.oot.engines import ToolsMissing

    try:
        report = trace_grouped_elf(args.elf, args.source, args.compiled, sha256=args.sha256, design=args.design,
                                   engine=args.engine, isa=args.isa, sims=args.sims, tools=Tools.find(),
                                   timeout_s=args.timeout)
        write_pretty_json(args.out, report, mkdir=True)
    except (OSError, KeyError, TypeError, ValueError, ToolsMissing, subprocess.SubprocessError) as error:
        print(f"grouped command trace failed ({error})", file=sys.stderr)
        return 1
    print(args.out)
    return 0
