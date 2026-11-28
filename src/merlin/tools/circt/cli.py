"""``merlin circt extract`` and ``merlin circt show``."""

from __future__ import annotations

from pathlib import Path

from merlin.tools.circt import api
from merlin.tools.circt.report import listing


def register(commands) -> None:
    p = commands.add_parser("extract", help="lower RTL with CIRCT and extract facts with their source lines")
    given = p.add_mutually_exclusive_group(required=True)
    given.add_argument("--fir", type=Path, help="elaborated FIRRTL")
    given.add_argument("--hw", type=Path, help="generic HW IR with locations (skips lowering)")
    p.add_argument("--top", required=True, help="module whose closure is analyzed")
    p.add_argument("--source-root", type=Path, required=True, help="directory source locators are relative to")
    p.add_argument("--command", action="append", default=[], metavar="PATH:PORT",
                   help="command source, e.g. Top:io_cmd_bits_* or Top/core/decoder:io_instr (repeatable)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", help="design name shown in the report")
    p.add_argument("--firtool")
    p.add_argument("--circt-opt")
    p.set_defaults(func=_extract)

    p = commands.add_parser("show", help="print a fact with its IR ops and source excerpts")
    p.add_argument("out", type=Path, help="directory written by extract")
    p.add_argument("fact", nargs="?", help="fact id; omit to list all facts")
    p.add_argument("--kind", help="only list facts of this kind")
    p.set_defaults(func=_show)


def _extract(args) -> int:
    facts = api.extract(top=args.top, out=args.out, source_root=args.source_root, fir=args.fir, hw=args.hw,
                        commands=args.command, name=args.name, firtool=args.firtool, circt_opt=args.circt_opt)
    kinds = {}
    for f in facts.facts:
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    print(f"{facts.design}: " + ", ".join(f"{n} {k}" for k, n in kinds.items()))
    print(f"wrote {args.out / 'facts.json'} and {args.out / 'report.html'}")
    return 0


def _show(args) -> int:
    if args.fact:
        print(api.show(args.out, args.fact))
        return 0
    facts, _ = api.load(args.out)
    if args.kind:
        facts.facts = facts.of_kind(args.kind)
    print(listing(facts))
    return 0
