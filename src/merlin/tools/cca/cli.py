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


def register(commands) -> None:
    p = commands.add_parser("assemble", help="assemble a directory of .S files using an upstream Python assembler")
    p.add_argument("assembler", type=Path, help="trusted Python file exposing assemble(text)")
    p.add_argument("assembly", type=Path, help="directory containing .S files")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_assemble)

    p = commands.add_parser("lift", help="recover accelerator commands and their operands from a program")
    given = p.add_mutually_exclusive_group(required=True)
    given.add_argument("--elf", type=Path, help="linked RISC-V executable, or relocatable object (with --entry)")
    given.add_argument("--words", type=Path, help="one hexadecimal instruction word per line")
    p.add_argument("--source", type=Path, help="assembly the words were assembled from")
    p.add_argument("--target", type=Path, required=True, help="design description (cca.json)")
    p.add_argument("--facts", type=Path, required=True, help="directory written by merlin circt extract")
    p.add_argument("--entry", help="entry symbol (default main for ELF files, the first word otherwise)")
    p.add_argument("--set", type=_register, action="append", default=[], metavar="REG=VALUE",
                   help="initial register value, e.g. a0=0x90000000 (repeatable)")
    p.add_argument("--assume-branch", type=_assumed_branch, action="append", default=[], metavar="PC=DIRECTION",
                   help="direction (taken or not-taken) of the branch at PC when its operands are unknown, e.g. a "
                        "check of results only the accelerator wrote; PC@N for its N-th execution only; "
                        "reported with the lift (repeatable)")
    p.add_argument("--budget", type=int, default=1_000_000_000, help="maximum scalar instructions")
    p.add_argument("--max-events", type=int, default=5_000, help="commands kept individually")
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

    p = commands.add_parser("compare", help="differences between two lifted implementations")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=_compare)

    p = commands.add_parser("analyze", help="recover evidence of reusable optimizations from lifted effects")
    p.add_argument("candidate", type=Path, help="directory with the candidate's lifted.json")
    expert = p.add_mutually_exclusive_group()
    expert.add_argument("--expert", type=Path, help="expert lift directory or prepared analysis.json; give both lifts named buffers")
    expert.add_argument("--expert-catalog", type=Path, help="operator-prepared expert catalog")
    p.add_argument("--expert-id", help="expert to select from the catalog")
    p.add_argument("--transfer", action="store_true", help="compare effect motifs across target specs")
    p.add_argument("--destination-spec", type=Path, help="spec for checking the destination program")
    p.add_argument("--destination-program", type=Path, help="prepared MLIR for independent candidate discovery")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_analyze)

    p = commands.add_parser("verify-citation", help="resolve a cited optimization hint against an evaluator broker log")
    p.add_argument("analysis", type=Path, help="analysis.json produced by the cited call")
    p.add_argument("--broker-log", type=Path, required=True, help="evaluator-owned author.jsonl")
    p.add_argument("--citation", required=True, help="SHA-256 printed for the hint")
    p.set_defaults(func=_verify_citation)

    p = commands.add_parser("oracle", help="check a lifted program against the commands of a real execution")
    p.add_argument("--elf", type=Path, required=True, help="linked RISC-V executable")
    p.add_argument("--target", type=Path, required=True, help="design description (cca.json)")
    p.add_argument("--facts", type=Path, required=True, help="directory written by merlin circt extract")
    p.add_argument("--trace", type=Path, required=True,
                   help="commit trace: spike --log-commits stderr, or a Rocket simulation's +verbose stderr")
    p.add_argument("--engine", choices=oracle.ENGINES, default="spike", help="what wrote the trace")
    p.add_argument("--entry", help="entry symbol (default main)")
    p.add_argument("--set", type=_register, action="append", default=[], metavar="REG=VALUE",
                   help="initial register value, e.g. a0=0 (repeatable)")
    p.add_argument("--budget", type=int, default=1_000_000_000, help="maximum scalar instructions")
    p.add_argument("--max-events", type=int, default=1_000_000, help="commands kept individually")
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
    p.add_argument("--target", type=Path, required=True, help="design description (cca.json)")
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
    lifted = api.lift(target=args.target, facts=args.facts, out=args.out, elf=args.elf, words=args.words,
                      source=args.source, entry=args.entry, registers=dict(args.set), budget=args.budget,
                      max_events=args.max_events, assume_branches=dict(args.assume_branch), place=dict(args.place),
                      buffers=dict(args.buffer))
    st = lifted["status"]
    print(f"{st['commands']} commands in {st['steps']} instructions; stopped: {st['reason']}")
    print(api.report.hardware_loops_line(lifted))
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


def _analyze(args) -> int:
    result, receipts = api.analyze_with_citations(
        args.candidate, args.out, expert=args.expert, expert_catalog=args.expert_catalog, expert_id=args.expert_id,
        transfer=getattr(args, "transfer", False), destination_spec=getattr(args, "destination_spec", None),
        destination_program=getattr(args, "destination_program", None),
    )
    if receipts["citations"] and (sink := getattr(args, "broker_evidence", None)) is not None:
        sink.update(receipts)
    print(f"wrote {args.out / 'analysis.json'}")
    for citation, record in receipts["citations"].items():
        print(f"CCA citation {record['family']} {citation}")
    for side in ("candidate", "expert"):
        if record := result.get(side):
            print(f"{side}: {len(record['observations'])} observations, {len(record['barriers'])} unresolved effects, "
                  f"path complete: {record['path']['complete']}")
            if record.get("reason"):
                print(record["reason"])
    opportunities = result.get("opportunities", [])
    for row in opportunities[:5]:
        print(f"{row['kind']} ({row['status']}): candidate loads {row['candidate_loads'][:2]}, "
              f"expert loads {row['expert_loads'][:2]}")
    if len(opportunities) > 5:
        print(f"{len(opportunities) - 5} more opportunities recorded in analysis.json")
    for row in result.get("compiler_hints", []):
        marker = "Cross-target hypothesis" if row.get("status") == "cross_target_hypothesis" else "Inspect"
        print(f"{marker} {row['family']} using expert loads {row['expert_loads'][:2]}. "
              "Check applicability in placed MLIR.")
        if destination := row.get("destination"):
            print(f"  Destination {destination['status']}: {len(destination['candidates'])} legal candidates to inspect.")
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
    return 0 if r["verdict"] == "ok" else 1


def _check(args) -> int:
    r = api.check(target=args.target, facts=args.facts, elf=args.elf, words=args.words, source=args.source,
                  design=args.design, entry=args.entry, registers=dict(args.set), budget=args.budget,
                  assume_branches=dict(args.assume_branch), place=dict(args.place), buffers=dict(args.buffer))
    if args.json:
        print(json.dumps(r, indent=1))
        return 1 if r["findings"] else 0
    for f in r["findings"]:
        ran = f"executed {f['executed']}x" if f["executed"] else "in the code, not reached by the lift"
        print(f"0x{f['pc']:x}  {f['class']:<28} {f['instruction']:<28} {ran}: forbidden by {f['rule']}")
    lift = r["lift"]
    print(f"{len(r['findings'])} forbidden command(s) in {r['program']} under {r['design']} "
          f"({len(r['forbidden'])} instruction(s) forbidden); the lift saw {lift['commands']} command(s) and "
          f"stopped: {lift['reason']}; {lift['code_words']} code word(s) swept")
    return 1 if r["findings"] else 0
