"""CLI for lifting, comparing, and checking accelerator programs."""

from __future__ import annotations

import json
from pathlib import Path

from merlin.tools.cca import api, citations, oracle, sources


def _register(text: str) -> tuple[str, int]:
    name, _, value = text.partition("=")
    return name, int(value, 0)


def _assumed_branch(text: str) -> tuple[int | tuple[int, int], bool]:
    at, _, direction = text.partition("=")
    if direction not in ("taken", "not-taken"):
        raise ValueError(f"{text}: expected PC=taken, PC=not-taken, or PC@VISIT= either")
    pc, _, visit = at.partition("@")
    return (int(pc, 0), int(visit)) if visit else int(pc, 0), direction == "taken"

def _placed(text: str) -> tuple[str, int]:
    name, _, address = text.partition("=")
    return name, int(address, 0)


def _buffer(text: str) -> tuple[str, tuple[str, int, int | None]]:
    reg, _, rest = text.partition("=")
    rest, _, address = rest.partition("@")
    name, _, size = rest.partition(":")
    if not (reg and name and size):
        raise ValueError(f"{text}: expected REG=NAME:BYTES or REG=NAME:BYTES@ADDRESS")
    return reg, (name, int(size, 0), int(address, 0) if address else None)


def _object_options(p) -> None:
    p.add_argument("--place", type=_placed, action="append", default=[], metavar="SECTION=ADDRESS",
                   help="override a relocatable section address (repeatable); other sections follow their "
                        "alignment starting at the target's machine.object_base (default zero)")
    p.add_argument("--buffer", type=_buffer, action="append", default=[], metavar="REG=NAME:BYTES[@ADDRESS]",
                   help="point an argument register at a buffer of unknown contents, e.g. a0=input:4096 "
                        "(repeatable; the lift chooses the address unless one is given)")


def _stages(args) -> int:
    from .stages import inventory

    result = inventory(args.phase, args.lift, args.compile_dir,
                       program_dir=args.program_dir, lower_dir=args.lower_dir, binary=args.binary)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    return 0


def _program(args) -> int:
    from merlin.contracts import load_design

    from .placed import publish

    publish(args.out, args.placed, [load_design(path) for path in args.target],
            schedule=args.schedule, probes=not args.no_probes)
    print(args.out / "opportunities.json")
    return 0


def register(commands) -> None:
    from . import experts

    experts.register(commands)
    p = commands.add_parser("program", help="project placed dispatches and storage lifetimes before lowering")
    p.add_argument("--placed", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True, action="append", help="repeat for multiple units")
    p.add_argument("--schedule", type=Path, help="check a saved program schedule against the placed source")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-probes", action="store_true")
    p.set_defaults(func=_program)

    p = commands.add_parser("stages", help="check and index the stage outputs kept from one compilation")
    for key in ("phase", "lift", "compile-dir", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    for key in ("program-dir", "lower-dir", "binary"):
        p.add_argument("--" + key, type=Path)
    p.set_defaults(func=_stages)

    p = commands.add_parser("contracts", help="inspect optimization preconditions, checkers and costs")
    p.add_argument("--entry", help="restrict output to one transformation id")
    p.set_defaults(func=_contracts)

    p = commands.add_parser("reconcile", help="verify an automatic CCA citation against a newly graded binary")
    for key in ("directory", "brief", "before-grade", "after-grade", "target", "facts", "expert-catalog", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--citation", required=True)
    p.add_argument("--before-rtl", type=Path)
    p.add_argument("--after-rtl", type=Path)
    p.set_defaults(func=_reconcile)

    p = commands.add_parser("qualify-review", help="verify automatic feedback against an exact emitted proposal")
    for key in ("session", "before-grade", "after-grade", "target", "facts", "expert-catalog", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--round", required=True, type=int)
    p.add_argument("--proposal", required=True)
    p.add_argument("--before-rtl", type=Path)
    p.add_argument("--after-rtl", type=Path)
    p.set_defaults(func=_qualify_review)

    p = commands.add_parser("advise", help="check a graded dense or direct convolution ELF and possible schedule changes")
    for key in ("grade", "expert-catalog", "target", "facts", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--expert-id", required=True)
    p.add_argument("--case", help="graded case (default highest measured cycles within the review budget)")
    p.add_argument("--observations-only", action="store_true")
    p.set_defaults(func=_advise)

    p = commands.add_parser("assemble", help="assemble a directory of .S files using an upstream Python assembler")
    p.add_argument("assembler", type=Path, help="trusted Python file exposing assemble(text)")
    p.add_argument("assembly", type=Path, help="directory containing .S files")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_assemble)

    p = commands.add_parser("lift", help="recover accelerator commands and their operands from a program")
    p.add_argument("--write-cursors-at-origin", action="store_true",
                   help="supply a known initial origin for all streaming write cursors at entry")
    given = p.add_mutually_exclusive_group(required=True)
    given.add_argument("--elf", type=Path, help="linked RISC-V executable, or relocatable object (with --entry)")
    given.add_argument("--words", type=Path, help="one hexadecimal instruction word per line")
    given.add_argument("--image", type=Path, help="raw little-endian native instruction image")
    p.add_argument("--image-run", type=Path, help="timed run directory for a verified native image")
    p.add_argument("--image-emitter", type=Path, help="trusted local native emitter for image verification")
    p.add_argument("--compile-timing", type=Path, help="timed invocation report for mixed dispatch replay")
    p.add_argument("--compile-inputs", type=Path, help="captured inputs for nested mixed dispatch replay")
    p.add_argument("--source", type=Path, help="assembly the words were assembled from")
    p.add_argument("--target", type=Path, required=True, help="spec directory or command binding")
    p.add_argument("--facts", type=Path, required=True, help="directory written by merlin circt extract")
    p.add_argument("--entry", help="entry symbol (default main for ELF files, the first word otherwise)")
    p.add_argument("--set", type=_register, action="append", default=[], metavar="REG=VALUE",
                   help="initial register value, e.g. a0=0x90000000 (repeatable)")
    p.add_argument("--assume-branch", type=_assumed_branch, action="append", default=[], metavar="PC=DIRECTION",
                   help="direction (taken or not-taken) of the branch at PC when its operands are unknown, e.g. a "
                        "check of results only the accelerator wrote; PC@N for its N-th execution only; "
                        "reported with the lift (repeatable)")
    p.add_argument("--budget", type=int, default=1_000_000_000, help="maximum scalar instructions")
    p.add_argument("--shared-only", action="store_true", help="use only ISA effects and omit compiler artifact bindings")
    p.add_argument("--max-events", type=int, default=5_000, help="commands kept individually")
    p.add_argument("--compile-dir", type=Path, help="bind a device symbol to a checked OOT commands and ISA compile")
    p.add_argument("--compile-input", type=Path, help="original placed MLIR when saved outside the compile directory")
    _object_options(p)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_lift)

    p = commands.add_parser("explore", help="follow bounded speculative branches in a lift")
    given = p.add_mutually_exclusive_group(required=True)
    given.add_argument("--elf", type=Path)
    given.add_argument("--words", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--facts", type=Path, required=True)
    p.add_argument("--entry")
    p.add_argument("--set", type=_register, action="append", default=[], metavar="REG=VALUE")
    p.add_argument("--budget", type=int, default=50_000)
    p.add_argument("--max-runs", type=int, default=7)
    p.add_argument("--max-assumptions", type=int, default=3)
    p.add_argument("--buffer", type=_buffer, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_explore)

    p = commands.add_parser("batch", help="lift several programs and write an index of their outcomes")
    given = p.add_mutually_exclusive_group(required=True)
    given.add_argument("--elf", type=Path, nargs="+", help="linked executables or relocatable objects")
    given.add_argument("--words", type=Path, nargs="+", help="files with one hexadecimal instruction per line")
    p.add_argument("--assembly-dir", type=Path, help="assembly sources named after their word files with .S extension")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--facts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--entry", help="entry symbol for ELF inputs")
    p.add_argument("--set", type=_register, action="append", default=[], metavar="REG=VALUE")
    p.add_argument("--budget", type=int, default=1_000_000_000, help="scalar instruction limit per program")
    p.add_argument("--max-events", type=int, default=5_000, help="commands kept individually per program")
    p.set_defaults(func=_batch)

    p = commands.add_parser("show", help="print a lifted program, or one command with its provenance")
    p.add_argument("out", type=Path)
    p.add_argument("--event", type=int)
    p.set_defaults(func=lambda a: print(api.show(a.out, a.event)))

    from . import calibration, forecast, panel
    from .outcomes import DEFAULT_PARITY_BPS

    p = commands.add_parser("freeze-panel", help="record pre-emission decisions for a complete panel")
    for name in ("panel", "commands-index", "target", "facts", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--transformation", action="append", required=True, help="repeat in execution order")
    p.set_defaults(func=forecast.run)

    p = commands.add_parser("screen-panel", help="screen exact command rewrites on paired public grades")
    for name in ("before", "after", "target", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--transformation", required=True)
    p.add_argument("--rtl-index", type=Path, help="JSON mapping each case to before/after RTL replay paths")
    p.add_argument("--facts", type=Path, help="also retain pre-emission cost features for calibration")
    p.add_argument("--forecast", type=Path, help="pre-emission decisions saved by freeze-panel")
    p.add_argument("--forecast-sha256", help="independently retained digest printed by freeze-panel")
    p.set_defaults(func=panel.run)

    p = commands.add_parser("calibrate", help="qualify a static estimator on separate measured panels")
    for option in ("train", "validate"):
        p.add_argument("--" + option, type=Path, action="append", required=True)
    p.add_argument("--rtl", action="store_true", help="use only paired RTL labels")
    p.add_argument("--parity-bps", type=int, default=DEFAULT_PARITY_BPS,
                   help="inclusive speedup parity band in basis points (default 100)")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=calibration.run)

    p = commands.add_parser("rolling", help="relink and recheck a trusted evaluator's rolling harness and pair")
    for option in ("root", "target", "facts", "out", "before-rtl", "after-rtl"):
        p.add_argument("--" + option, type=Path, required=not option.endswith("-rtl"))
    p.set_defaults(func=_rolling)

    for name in ("image-dma", "scale-residency"):
        p = commands.add_parser(name, help="recheck a before-and-after pair of compilations of one program")
        for option in ("before", "after", "facts", "target", "out"):
            p.add_argument("--" + option, type=Path, required=True)
        if name == "image-dma":
            p.add_argument("--emitter", type=Path, required=True)
        else:
            p.add_argument("--publication", type=Path, required=True)
            for option in ("before-trace", "after-trace"):
                p.add_argument("--" + option, required=True, help="trusted SHA-256 of uncompressed commit log")
        p.set_defaults(func=_pair)

    p = commands.add_parser("compare", help="differences between two lifted implementations")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=_compare)

    p = commands.add_parser("graph", help="verify lexical host/device dispatch coverage of a mixed compilation")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--compile-dir", type=Path, help="directory written by a compilation with host and device code (optional)")
    p.add_argument("--design", help="design identifier for a checked compilation")
    p.add_argument("--facts", type=Path, help="probe direct convolution object entries using design RTL facts")
    p.add_argument("--probe-steps", type=int, default=48_000, help="scalar instructions per direct entry")
    p.add_argument("--replay", type=Path, help="lift of the device program with its recorded execution (optional)")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_graph)

    p = commands.add_parser("schedule", help="project a checked counted matrix routine before code generation")
    p.add_argument("--commands", type=Path, required=True)
    p.add_argument("--calibration", type=Path, help="operator-supplied static calibration")
    p.add_argument("--emitted", type=Path, help="audit products, placement and dependencies against a bound lift")
    p.add_argument("--no-probes", action="store_true", help="skip library transformations and their checks")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--facts", type=Path, required=True)
    p.add_argument("--entry", required=True)
    p.add_argument("--max-events", type=int, default=100_000)
    p.add_argument("--expert-catalog", type=Path)
    p.add_argument("--expert-id")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_schedule)

    p = commands.add_parser("query", help="inspect a bounded facet of a pinned expert schedule")
    p.add_argument("--expert-catalog", type=Path, required=True)
    p.add_argument("--expert-id", required=True)
    p.add_argument("--contract-spec", type=Path, help="trusted design spec for block-scaled declarations")
    p.add_argument("--facet", default="schedule")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=5)
    p.set_defaults(func=_query)

    p = commands.add_parser("analyze", help="recover evidence of reusable optimizations from lifted effects")
    p.add_argument("candidate", type=Path, help="directory with the candidate's lifted.json")
    p.add_argument("--contract", type=Path, help="typed workload declaration for a candidate lift")
    p.add_argument("--contract-spec", type=Path, help="trusted design spec for block-scaled declarations")
    expert = p.add_mutually_exclusive_group()
    expert.add_argument("--expert", type=Path, help="expert lift directory or prepared analysis.json; give both lifts named buffers")
    expert.add_argument("--expert-catalog", type=Path, help="operator-prepared expert catalog")
    p.add_argument("--expert-id", help="expert to select from the catalog")
    p.add_argument("--transfer", action="store_true", help="compare effect motifs across target specs")
    p.add_argument("--destination-spec", type=Path, help="spec for checking the destination program")
    p.add_argument("--destination-program", type=Path, help="prepared MLIR for independent candidate discovery")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_analyze)

    p = commands.add_parser("qualify", help="recheck a cited dense schedule change on two evaluator grades")
    p.add_argument("analysis", type=Path, help="broker-issued analysis.json")
    p.add_argument("--broker-log", type=Path, required=True)
    p.add_argument("--citation", required=True)
    p.add_argument("--candidate", type=Path, required=True, help="cited lift directory")
    for side in ("before", "after"):
        p.add_argument(f"--{side}", type=Path, required=True, help="graded case directory containing forward.elf")
        p.add_argument(f"--{side}-grade", type=Path, required=True, help="evaluator's single-case dense grade JSON")
        p.add_argument(f"--{side}-rtl", type=Path, help="optional pinned gsim elf-replay.json")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--facts", type=Path, required=True)
    p.add_argument("--max-events", type=int, default=100_000)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_qualify)

    p = commands.add_parser("verify-citation", help="resolve a cited optimization hint against an evaluator broker log")
    p.add_argument("analysis", type=Path, help="analysis.json produced by the cited call")
    p.add_argument("--broker-log", type=Path, required=True, help="evaluator-owned author.jsonl")
    p.add_argument("--citation", required=True, help="SHA-256 printed for the hint")
    p.set_defaults(func=_verify_citation)

    p = commands.add_parser("oracle", help="check a lifted program against the commands of a real execution")
    p.add_argument("--elf", type=Path, required=True, help="linked RISC-V executable")
    p.add_argument("--target", type=Path, required=True, help="spec directory or command binding")
    p.add_argument("--facts", type=Path, required=True, help="directory written by merlin circt extract")
    p.add_argument("--trace", type=Path, required=True,
                   help="commit trace: spike --log-commits stderr, or a Rocket simulation's +verbose stderr")
    p.add_argument("--engine", choices=oracle.ENGINES, default="spike", help="what wrote the trace")
    p.add_argument("--entry", help="entry symbol (default main)")
    p.add_argument("--set", type=_register, action="append", default=[], metavar="REG=VALUE",
                   help="initial register value, e.g. a0=0 (repeatable)")
    p.add_argument("--budget", type=int, default=1_000_000_000, help="maximum scalar instructions")
    p.add_argument("--max-events", type=int, default=1_000_000, help="commands kept individually")
    p.add_argument("--require-exact", action="store_true",
                   help="require a nonempty complete command stream with every word and operand checked")
    p.add_argument("--follow-trace", action="store_true",
                   help="take the direction of each branch on an unknown value (and the target of each jump "
                        "through one) from the trace, recorded as assumptions, and compare the full command stream")
    p.add_argument("--out", type=Path, help="write lifted.json, report.html and oracle.json here")
    p.set_defaults(func=_oracle)

    p = commands.add_parser("check", help="report the commands of a program that a design forbids a compiler to "
                                          "emit (compiler_use in its isa.py); exit 1 when there are any")
    given = p.add_mutually_exclusive_group(required=True)
    given.add_argument("--elf", type=Path, help="linked RISC-V executable, or relocatable object (with --entry)")
    given.add_argument("--words", type=Path, help="one hexadecimal instruction word per line")
    p.add_argument("--source", type=Path, help="assembly the words were assembled from")
    p.add_argument("--target", type=Path, required=True, help="spec directory or command binding")
    p.add_argument("--facts", type=Path, required=True, help="directory written by merlin circt extract")
    p.add_argument("--design", type=Path, help="the design spec/ whose policy applies (default: the target's)")
    p.add_argument("--entry", help="entry symbol (default main for ELF files, the first word otherwise)")
    p.add_argument("--set", type=_register, action="append", default=[], metavar="REG=VALUE",
                   help="initial register value, e.g. a0=0x90000000 (repeatable)")
    p.add_argument("--assume-branch", type=_assumed_branch, action="append", default=[], metavar="PC=DIRECTION",
                   help="direction (taken or not-taken) of the branch at PC when its operands are unknown")
    p.add_argument("--budget", type=int, default=1_000_000_000, help="maximum scalar instructions")
    _object_options(p)
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(func=_check)


def _assemble(args) -> int:
    failures = sources.assemble_directory(args.assembler, args.assembly, args.out)
    print(f"assembled {len(list(args.out.glob('*.hex')))} programs; {len(failures)} failures")
    print(args.out / "assembly-errors.json")
    return int(bool(failures))


def _lift(args) -> int:
    import sys

    from xdsl.utils.exceptions import InterpretationError, ParseError, VerifyException

    try:
        lifted = api.lift(target=args.target, facts=args.facts, out=args.out, elf=args.elf, words=args.words,
                          write_cursors_at_origin=args.write_cursors_at_origin,
                          source=args.source, entry=args.entry, registers=dict(args.set), budget=args.budget,
                          max_events=args.max_events, assume_branches=dict(args.assume_branch), place=dict(args.place),
                          buffers=dict(args.buffer), compile_dir=args.compile_dir, compile_input=args.compile_input,
                          image=args.image, image_emitter=args.image_emitter, image_run=args.image_run, compile_timing=args.compile_timing,
                          compile_inputs=args.compile_inputs, shared_only=args.shared_only)
    except (OSError, ValueError, KeyError, InterpretationError, ParseError, VerifyException) as error:
        print(f"CCA lift: {error}", file=sys.stderr)
        return 1
    st = lifted["status"]
    print(f"{st['commands']} commands in {st['steps']} instructions; stopped: {st['reason']}")
    print(api.report.hardware_loops_line(lifted))
    if cursors := lifted["program"].get("write_cursors_at_origin"):
        print("Write cursors given at origin: " + ", ".join(cursors))
    if compiler := lifted.get("compiler"):
        print(f"Bound {compiler['routine']} ({compiler['scope']}) with {len(compiler.get('events', []))} mapped events")
    for a in st["assumptions"]:
        print("assumed " + api.report.assumption_line(a))
    print(f"wrote {args.out / 'lifted.json'} and {args.out / 'report.html'}")
    return 0


def _explore(args) -> int:
    receipt = api.explore(target=args.target, facts=args.facts, out=args.out, elf=args.elf, words=args.words,
                          source=args.source, entry=args.entry, registers=dict(args.set), buffers=dict(args.buffer),
                          budget=args.budget, max_runs=args.max_runs, max_assumptions=args.max_assumptions)
    print(f"{len(receipt['runs'])} speculative lifts indexed in {args.out / 'exploration.json'}")
    return 0


def _batch(args) -> int:
    if args.assembly_dir is not None and args.words is None:
        raise ValueError("--assembly-dir requires --words")
    sources = (None if args.assembly_dir is None else
               {program: args.assembly_dir / program.with_suffix(".S").name for program in args.words})
    rows = api.lift_batch(args.words or args.elf, target=args.target, facts=args.facts, out=args.out,
                          kind="words" if args.words else "elf", sources=sources, entry=args.entry,
                          registers=dict(args.set), budget=args.budget, max_events=args.max_events)
    print(f"{len(rows)} lifts indexed in {args.out / 'index.json'}")
    return 0


def _rolling(args) -> int:
    from .paired import verify as rolling

    report = rolling(root=args.root, target=args.target, facts=args.facts, out=args.out,
                     before_rtl=args.before_rtl, after_rtl=args.after_rtl)
    print(report["mechanism"], report["citation"], json.dumps(report["timing"]))
    return 0


def _pair(args) -> int:
    from . import paired

    kwargs = {k: getattr(args, k) for k in ("before", "after", "facts", "target", "out")}
    if hasattr(args, "emitter"):
        report = paired.verify(**kwargs, emitter=args.emitter)
    else:
        report = paired.verify(**kwargs, publication=args.publication, before_trace=args.before_trace,
                                     after_trace=args.after_trace)
    print(report["mechanism"], report["citation"])
    return 0


def _compare(args) -> int:
    result = api.compare(args.a, args.b, args.out)
    coverage = result["coverage"]
    print(f"{coverage['compared_axes']} axes compared, {len(coverage['unknown_axes'])} fields without full evidence")
    if not coverage["complete"]:
        for side, reason in coverage["stop"].items():
            print(f"{side.upper()} stopped: {reason}")
    for d in result["differences"]:
        print(f"{d['axis']:<8} {d['key']:<40} {str(d['a'])[:40]:<42} {str(d['b'])[:40]}")
    for role in result.get("applicability", {}).get("roles", []):
        for c in role["candidates"]:
            cap = c["adopt"]
            print(f"capability  {role['role']}: {c['for'].upper()} could use {cap['command']} as {c['used_by'].upper()} does "
                  f"(defined {cap['defined_at']}, decoded in {', '.join(cap['decoded_in']) or 'no module'})")
    for f in result.get("applicability", {}).get("fields", []):
        readers = ", ".join(f"{r['bits']} bits {'/'.join(r['names']) or r['slice']}" for r in f["rtl_readers"]) or "none"
        print(f"field       {f['command']}.{f['field']}: A {f['a'][:6]} B {f['b'][:6]}; RTL readers: {readers}")
    return 0


def _graph(args):
    from .graph import attach_replay, graph_coverage

    record = graph_coverage(args.source, args.compile_dir, design=args.design, facts=args.facts, probe_steps=args.probe_steps)
    if args.replay:
        attach_replay(record, args.replay)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "graph.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Lexical dispatch coverage", json.dumps(record["coverage"]))
    return 0


def _contracts(args) -> int:
    from .contracts import catalog

    items = catalog()
    if args.entry and args.entry not in items:
        raise ValueError(f"unknown transformation {args.entry}")
    print(json.dumps(items[args.entry] if args.entry else items, indent=2))
    return 0


def _qualify_review(args) -> int:
    from .followup import qualify_review

    report = qualify_review(session=args.session, round_index=args.round, proposal=args.proposal,
                            before_grade=args.before_grade, after_grade=args.after_grade, target=args.target,
                            facts=args.facts, expert_catalog=args.expert_catalog, out=args.out,
                            before_rtl=args.before_rtl, after_rtl=args.after_rtl)
    print(json.dumps(report, indent=2))
    return 0


def _reconcile(args) -> int:
    from .followup import reconcile

    report = reconcile(directory=args.directory, brief=args.brief, citation=args.citation,
                       before_grade=args.before_grade, after_grade=args.after_grade, target=args.target,
                       facts=args.facts, expert_catalog=args.expert_catalog, out=args.out,
                       before_rtl=args.before_rtl, after_rtl=args.after_rtl)
    print(f"Matched {report['case']}, after minus before {report['modeled_cycle_delta']:+} modeled cycles")
    if report.get("rtl"):
        print(f"RTL replay {report['rtl']['cycle_delta']:+} cycles")
    for probe in report["probes"]:
        print(f"{probe['id']} proposal {probe.get('proposal_effect', probe['status'])}, emitted {probe['emitted_effect']}")
    return 0


def _advise(args) -> int:
    from . import advice

    grade = json.loads(args.grade.read_bytes())
    case = args.case or advice.focus(grade, args.target, args.facts)
    result = advice.diagnose(grade=grade, case=case, target=args.target, facts=args.facts,
                             expert_catalog=args.expert_catalog, expert_id=args.expert_id,
                             admission=not args.observations_only, out=args.out)
    print(advice.render(result))
    return 0


def _schedule(args) -> int:
    from .declared import publish

    record = publish(args.out, commands=args.commands, emitted=args.emitted, target=args.target, facts=args.facts,
                     entry=args.entry, max_events=args.max_events, expert_catalog=args.expert_catalog,
                     expert_id=args.expert_id, probes=not args.no_probes, calibration=args.calibration)

    print(f"Checked command IR for {args.entry}. See {args.out / 'schedule.json'}")
    if expert := record.get("expert"):
        print("Plan minus expert", json.dumps(expert["plan_minus_expert"]))
        if prefix := expert.get("before_first_compute"):
            print("Plan minus expert before first compute (issue order only)", json.dumps(prefix["plan_minus_expert"]))
    return 0


def _query(args) -> int:
    print(json.dumps(api.query(expert_catalog=args.expert_catalog, expert_id=args.expert_id,
                               contract_spec=getattr(args, "contract_spec", None),
                               facet=args.facet, offset=args.offset, limit=args.limit), indent=2))
    return 0


def _analyze(args) -> int:
    result, receipts = api.analyze_with_citations(
        args.candidate, args.out, expert=args.expert, expert_catalog=args.expert_catalog, expert_id=args.expert_id,
        contract=getattr(args, "contract", None), transfer=getattr(args, "transfer", False),
        contract_spec=getattr(args, "contract_spec", None),
        destination_spec=getattr(args, "destination_spec", None),
        destination_program=getattr(args, "destination_program", None),
    )
    if receipts["citations"] and (sink := getattr(args, "broker_evidence", None)) is not None:
        sink.update(receipts)
    print(f"wrote {args.out / 'analysis.json'}")
    print(f"wrote {args.out / 'opportunities.json'}")
    print(f"explore {args.out / 'phase.html'}")
    for citation, record in receipts["citations"].items():
        print(f"CCA citation {record['family']} {citation}")
    for side in ("candidate", "expert"):
        if record := result.get(side):
            print(f"{side}: {len(record['observations'])} observations, {len(record['barriers'])} unresolved effects, "
                  f"path complete: {record['path']['complete']}")
            if record.get("reason"):
                print(record["reason"])
            if schedule := record.get("schedule"):
                coverage = schedule["coverage"]
                print(f"  {coverage['unknown_operands']} unresolved operands, "
                      f"{len(schedule['replicated_bodies'])} replicated loop bodies, "
                      f"{len(schedule['alternating_buffers'])} alternating buffer examples")
                if spatial := schedule.get("spatial"):
                    print("  Spatial reconstruction",spatial["status"],spatial.get("reason",""))
                    if order := spatial.get("order"):
                        print("  Product traversal",order["instances"],order.get("outer_to_inner",order["status"]))
                        print("  Resident weight products",spatial["resident_weight_products"])
                if live := schedule.get("lifetimes"):
                    print("  Peak observed live rows",live["peak_live_rows"])
                if t := schedule.get("timeline"):
                    print("  Device DMA stage intersections", t["dma_channel_intersections"])
                if first := schedule.get("first_compute"):
                    print(f"  First compute at event {first['event']} after {first.get('loads', 0)} loads "
                          f"and {first.get('known_bytes', 0)} known requested bytes")
            for witness in record.get("block_scaled", {}).get("witnesses", [])[:4]:
                print(f"  Block-scaled {witness['kind']} from {witness['producer']} to {witness['consumer']}")
            if compiler := record.get("compiler"):
                print(f"  OOT routine {compiler['routine']} ({compiler['scope']})")
                for step in compiler["passes"][:8]:
                    changed = "changed" if step["changed_selected_commands"] else "unchanged"
                    print(f"  {step['pass']}: selected command stream {changed}")
    if "contract_comparison" in result:
        print(f"Workload comparison: {result['contract_comparison']}")
        if differences := result["contract_differences"]:
            print(f"Different workload fields: {', '.join(differences)}")
        if gaps := result["target_identity_gaps"]:
            print(f"Unmatched target identity fields: {', '.join(gaps)}")
        if result["contract_comparison"] in ("matching_checked_schedules", "matching_declared_workloads"):
            left, right = (result[side].get("effect_profile", {}).get("host_footprints", {})
                           for side in ("candidate", "expert"))
            for direction in ("read", "write"):
                a, b = (view.get(direction, {}).get("by_buffer", {}) for view in (left, right))
                for name in sorted(a.keys() & b.keys())[:8]:
                    print(f"  {name} {direction}: candidate {a[name]['requests']} requests / "
                          f"{a[name]['footprint_bytes']} footprint bytes, expert {b[name]['requests']} requests / "
                          f"{b[name]['footprint_bytes']} footprint bytes")
    if delta := result.get("rolling_delta"):
        print(f"Grouped transport removes {delta['fences_removed']} fences "
              f"and uses {delta['extra_cache_bytes']} additional cache bytes")
    if delta := next((h for h in result.get("compiler_hints", ()) if "candidate_delay_cycles" in h), None):
        print(f"native {delta['relation']}, explicit delay cycles "
              f"{delta['candidate_delay_cycles']} → {delta['expert_delay_cycles']}")
    opportunities = result.get("opportunities", [])
    for row in result.get("extra_operand_reads", ()):
        print(f"{row['buffer']} has {row['extra_footprint_bytes']} extra requested footprint bytes "
              f"over the same {row['unique_bytes']} bytes of the input")
        if witness := row["candidate"].get("repeated_interval"):
            print(f"  Candidate requests {witness['requests']} both read byte interval {witness['range']}.")
        if route := row.get("library_route"):
            print(f"  Library {route['id']}: {route['when']}")
    for row in opportunities[:5]:
        print(f"{row['kind']} ({row['status']}): candidate loads {row['candidate_loads'][:2]}, "
              f"expert loads {row['expert_loads'][:2]}")
    if len(opportunities) > 5:
        print(f"{len(opportunities) - 5} more opportunities recorded in analysis.json")
    for row in result.get("compiler_hints", []):
        marker = "Cross-target hypothesis" if row.get("status") == "cross_target_hypothesis" else "Inspect"
        if row.get("relation") == "scale_reload":
            witness = row["candidate"]
            print(f"  Event {witness['reload']} reloads {witness['scale_bytes']} scale bytes between "
                  f"requantization {witness['producer']} and product {witness['consumer']}")
        evidence = f" using expert loads {row['expert_loads'][:2]}" if row["expert_loads"] else ""
        print(f"{marker} {row['family']}{evidence}. Check applicability in placed MLIR.")
        if row.get("relation") == "same_requests_different_staging":
            print(f"  {row['buffer']} in {row['memory']}, {row['candidate']['rows_per_band']} rows per band")
            for side in ("candidate", "expert"):
                view = row[side]
                print(f"  {side} requests touching each band {view['requests_touching_band']}, "
                      f"band sequence {view['band_sequence']}, first-use gaps in commands {view['first_use_gap_commands']}")
        if row.get("relation") == "matching_effect_witness":
            print(f"  Matching logical buffer ranges at candidate loads {row['candidate_loads'][:2]}.")
        if destination := row.get("destination"):
            print(f"  Destination {destination['status']}: {len(destination['candidates'])} legal candidates to inspect.")
        for route in row.get("library_routes", ()):
            print(f"  Library {route['id']}: {route['when']}")
        for example in row.get("examples", []):
            name = example["buffer"][:48]
            print(f"  {name!r}: {example['rows'][0]} → {example['rows'][1]} rows, {example['row_bytes']} bytes/row, "
                  f"stride {example['stride_bytes']}, step {example['step_bytes']} bytes, {example['overlap_rows']} shared rows ({example['overlap_bytes']} bytes). "
                  f"Loads {example['loads']}, consumers {example['consumers']}.")
        if row.get("examples"):
            if row["candidate_kind"] is None:
                print("  Candidate overlap is unestablished in the lift.")
            print("  Derive each iteration's required rows from candidate indexing. Retain completed rows still in use "
                  "and load only entering rows. Check padding and tails against the reference and time the linked binary.")
    return 0


def _qualify(args) -> int:
    from .feedback import qualify

    result = qualify(**{k: getattr(args, k) for k in (
        "analysis", "broker_log", "citation", "candidate", "before", "after", "before_grade", "after_grade",
        "target", "facts", "before_rtl", "after_rtl", "max_events", "out")})
    print(json.dumps({k: result[k] for k in ("mechanism", "modeled_cycle_delta", "rtl") if k in result}, indent=2))
    return 0


def _verify_citation(args) -> int:
    print(json.dumps(citations.verify(args.analysis, args.broker_log, args.citation), indent=2))
    return 0


def _oracle(args) -> int:
    r = oracle.check(elf=args.elf, target=args.target, facts=args.facts, trace=args.trace, engine=args.engine,
                     entry=args.entry, registers=dict(args.set), budget=args.budget, max_events=args.max_events,
                     out=args.out, follow=args.follow_trace)
    print(f"{r['verdict']}: {r['why']}")
    print(f"executed {r['executed']}{'' if r['trace_complete'] else '+'}, lifted {r['lifted']}, "
          f"matched {r['matched']}; CCA stopped: {r['stop']['reason']}")
    if args.follow_trace:
        taken = r["assumed_from_trace"]
        print(f"{'full lift to the end of the program' if r['full'] else 'not a full lift'}; "
              f"{taken['decisions']} decision(s) at {taken['instructions']} instruction(s) taken from the trace")
    if r["first_mismatch"]:
        print(f"first mismatch: executed {r['first_mismatch']['executed']}, lifted {r['first_mismatch']['lifted']}")
    if args.out:
        print(f"wrote {args.out / 'oracle.json'}")
    if args.require_exact and not r["exact_command_match"]:
        print("Exact command check failed. Inspect path completeness, command count, words and operands.")
        return 1
    return 0 if r["verdict"] == "ok" else 1


def _check(args) -> int:
    r = api.check(target=args.target, facts=args.facts, elf=args.elf, words=args.words, source=args.source,
                  design=args.design, entry=args.entry, registers=dict(args.set), budget=args.budget,
                  assume_branches=dict(args.assume_branch), place=dict(args.place), buffers=dict(args.buffer))
    status = 1 if r["findings"] else 2 if r["unresolved"] else 0
    if args.json:
        print(json.dumps(r, indent=1))
        return status
    for f in r["unresolved"]:
        print(f"0x{f['pc']:x}  {f['class']:<28} {f['instruction']:<28} unresolved: {f['reason']}")
    for f in r["findings"]:
        ran = f"executed {f['executed']}x" if f["executed"] else "in the code, not reached by the lift"
        print(f"0x{f['pc']:x}  {f['class']:<28} {f['instruction']:<28} {ran}: forbidden by {f['rule']}")
    lift = r["lift"]
    print(f"{len(r['findings'])} forbidden command(s) in {r['program']} under {r['design']} "
          f"({len(r['forbidden'])} instruction(s) forbidden); the lift saw {lift['commands']} command(s) and "
          f"stopped: {lift['reason']}; {lift['code_words']} code word(s) swept")
    return status
