"""``merlin cca lift``, ``merlin cca show`` and ``merlin cca compare``."""

from __future__ import annotations

from pathlib import Path

from merlin.tools.cca import api


def _register(text: str) -> tuple[str, int]:
    name, _, value = text.partition("=")
    return name, int(value, 0)


def _assumed_branch(text: str) -> tuple[int, bool]:
    pc, _, direction = text.partition("=")
    if direction not in ("taken", "not-taken"):
        raise ValueError(f"{text}: expected PC=taken or PC=not-taken")
    return int(pc, 0), direction == "taken"


def register(commands) -> None:
    p = commands.add_parser("lift", help="recover accelerator commands and their operands from a program")
    given = p.add_mutually_exclusive_group(required=True)
    given.add_argument("--elf", type=Path, help="linked RISC-V executable")
    given.add_argument("--words", type=Path, help="one hexadecimal instruction word per line")
    p.add_argument("--source", type=Path, help="assembly the words were assembled from")
    p.add_argument("--target", type=Path, required=True, help="design description (cca.json)")
    p.add_argument("--facts", type=Path, required=True, help="directory written by merlin circt extract")
    p.add_argument("--entry", help="entry symbol (default main for ELF files, the first word otherwise)")
    p.add_argument("--set", type=_register, action="append", default=[], metavar="REG=VALUE",
                   help="initial register value, e.g. a0=0x90000000 (repeatable)")
    p.add_argument("--assume-branch", type=_assumed_branch, action="append", default=[], metavar="PC=DIRECTION",
                   help="direction (taken or not-taken) of the branch at PC when its operands are unknown, e.g. a "
                        "check of results only the accelerator wrote; reported with the lift (repeatable)")
    p.add_argument("--budget", type=int, default=1_000_000_000, help="maximum scalar instructions")
    p.add_argument("--max-events", type=int, default=5_000, help="commands kept individually")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_lift)

    p = commands.add_parser("show", help="print a lifted program, or one command with its provenance")
    p.add_argument("out", type=Path)
    p.add_argument("--event", type=int)
    p.set_defaults(func=lambda a: print(api.show(a.out, a.event)))

    p = commands.add_parser("compare", help="differences between two lifted implementations")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=_compare)


def _lift(args) -> int:
    lifted = api.lift(target=args.target, facts=args.facts, out=args.out, elf=args.elf, words=args.words,
                      source=args.source, entry=args.entry, registers=dict(args.set), budget=args.budget,
                      max_events=args.max_events, assume_branches=dict(args.assume_branch))
    st = lifted["status"]
    print(f"{st['commands']} commands in {st['steps']} instructions; stopped: {st['reason']}")
    for a in st["assumptions"]:
        print(f"assumed branch at 0x{a['pc']:x} {'taken' if a['taken'] else 'not taken'} {a['applied']} times")
    print(f"wrote {args.out / 'lifted.json'} and {args.out / 'report.html'}")
    return 0


def _compare(args) -> int:
    result = api.compare(args.a, args.b, args.out)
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
