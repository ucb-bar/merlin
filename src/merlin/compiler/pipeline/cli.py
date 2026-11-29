"""``merlin lower BUNDLE --design SPEC [--plan PLAN] --out DIR``: see ``merlin.compiler.pipeline``."""

from __future__ import annotations

from pathlib import Path

from merlin.compiler.pipeline import CHECKS, lower, write


def configure(parser) -> None:
    parser.description = "Lower a bundle's programs to merlin_iface v1 for the given units."
    parser.add_argument("bundle", type=Path, help="m2m.bundle.v1 directory")
    parser.add_argument("--design", type=Path, action="append", default=[], required=True,
                        help="a unit's design description directory (repeat for several units)")
    parser.add_argument("--plan", type=Path, help="merlin.plan.v1 JSON (default: no transforms, default placement)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--check", choices=CHECKS, default="final",
                        help="compare with the prepared program after the last phase (default), after every "
                             "transform too, or not at all")
    parser.add_argument("--stages", action="store_true", help="also write normalized.mlir and transformed.mlir")
    parser.set_defaults(func=_main)


def _main(args) -> int:
    from merlin.contracts import load_design

    lowered = lower(args.bundle, [load_design(d) for d in args.design], args.plan, check_level=args.check,
                    keep_stages=args.stages)
    write(lowered, args.out, args.plan)
    for result in lowered:
        interface, placement = result.record["interface"], result.record["placement"]
        checked = result.record.get("check", {}).get("final", {}).get("ok")
        print(f"{result.name}: {placement['sites_by_placement']} sites; dispatches {interface['dispatches']}; "
              f"host ops {interface['host_ops']}" + ("; bit-exact" if checked else ""))
    print(f"wrote {args.out}")
    return 0
