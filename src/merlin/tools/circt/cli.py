"""``merlin circt extract`` and ``merlin circt show``."""

from __future__ import annotations

from pathlib import Path

from merlin.tools.circt import api
from merlin.tools.circt.configuration import extraction_options
from merlin.tools.circt.report import listing


def register(commands) -> None:
    p = commands.add_parser("extract", help="lower RTL with CIRCT and extract facts with their source lines")
    given = p.add_mutually_exclusive_group()
    given.add_argument("--fir", type=Path, help="elaborated FIRRTL")
    given.add_argument("--hw", type=Path, help="generic HW IR with locations (skips lowering)")
    p.add_argument("--design", type=Path, help="design or spec directory containing the CIRCT declaration in config.py")
    p.add_argument("--input-mode", choices=("auto", "fir", "hw"), help="choose the input for a configured design")
    p.add_argument("--top", help="module whose closure is analyzed")
    p.add_argument("--source-root", type=Path, help="directory source locators are relative to")
    p.add_argument("--command", action="append", metavar="PATH:PORT",
                   help="command source, e.g. Top:io_cmd_bits_* or Top/core/decoder:io_instr (repeatable)")
    p.add_argument("--packed-input", action="append", metavar="PATH:PORT",
                   help="indexed packed input group at PATH, with an optional port-prefix wildcard (repeatable)")
    p.add_argument("--register-array", action="append", metavar="PATH:STEM",
                   help="register array whose indexed elements are declared by this stem (repeatable)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", help="design name shown in the report")
    p.add_argument("--firtool")
    p.add_argument("--circt-opt")
    p.add_argument("--no-html", action="store_true", help="write machine-readable facts only")
    p.set_defaults(func=_extract)

    from merlin.tools.circt import controller

    p = commands.add_parser("controller", help="replay an isolated command controller from trusted HW MLIR")
    for name in ("target", "facts", "fir", "elf", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--module", required=True)
    p.add_argument("--entry", required=True)
    p.add_argument("--cycles", type=int, default=4096)
    p.add_argument("--ready-period", type=int, default=1,
                   help="accept controller outputs every N ticks (one is always ready)")
    p.add_argument("--service-period", type=int, default=0,
                   help="model one completion per nonempty queue every N ticks (zero disables)")
    p.add_argument("--firtool", default="firtool")
    p.add_argument("--verilator", default="verilator")
    p.set_defaults(func=controller.run)

    p = commands.add_parser("coverage", help="compare extracted RTL facts with the spec")
    p.add_argument("facts", type=Path, help="directory written by extract")
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--commands", "--cca-target", type=Path, required=True,
                   help="Target command binding for the ISA and RTL catalog")
    p.add_argument("--out", type=Path, required=True, help="JSON report path")
    p.set_defaults(func=_coverage)

    p = commands.add_parser("show", help="print a fact with its IR ops and source excerpts")
    p.add_argument("out", type=Path, help="directory written by extract")
    p.add_argument("fact", nargs="?", help="fact id; omit to list all facts")
    p.add_argument("--kind", help="only list facts of this kind")
    p.set_defaults(func=_show)


def _extract(args) -> int:
    if args.design is not None:
        options = extraction_options(args.design.name, design=args.design, fir=args.fir, hw=args.hw,
                                     source_root=args.source_root, mode=args.input_mode,
                                     firtool=args.firtool, circt_opt=args.circt_opt)
    else:
        if not (args.top and args.source_root and (args.fir or args.hw)) or args.input_mode:
            raise ValueError("pass --design, or supply --top, --source-root and --fir or --hw")
        options = {"source_root": args.source_root, "fir": args.fir, "hw": args.hw,
                   "firtool": args.firtool, "circt_opt": args.circt_opt}
    for key, value in (("top", args.top), ("name", args.name), ("commands", args.command),
                       ("packed_inputs", args.packed_input), ("register_arrays", args.register_array)):
        if value is not None:
            options[key] = value
    facts = api.extract(out=args.out, html=not args.no_html, **options)
    kinds = {}
    for f in facts.facts:
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    print(f"{facts.design}: " + ", ".join(f"{n} {k}" for k, n in kinds.items()))
    outputs = [args.out / "facts.json"]
    if not args.no_html:
        outputs.append(args.out / "report.html")
    print("wrote " + " and ".join(map(str, outputs)))
    return 0


def _coverage(args) -> int:
    from merlin.common.digest import write_pretty_json
    from merlin.compiler.schedule import from_design
    from merlin.contracts import load_design
    from merlin.contracts.hardware.facts import derive
    from merlin.contracts.isa.command_binding import load_command_binding
    from merlin.tools.circt.coverage import rtl_coverage

    facts, _ = api.load(args.facts)
    design = load_design(args.design)
    target = load_command_binding(args.commands, args.facts)
    machine = from_design(design, facts, commands=target)
    hardware = derive(design, facts)
    write_pretty_json(args.out, rtl_coverage(design, facts, target, machine, hardware), mkdir=True)
    print(args.out)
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
