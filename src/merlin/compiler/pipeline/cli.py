"""``merlin lower BUNDLE --design SPEC [--plan PLAN] --out DIR``: see ``merlin.compiler.pipeline``."""

from __future__ import annotations

from pathlib import Path

from merlin.compiler.pipeline import CHECKS, load_plan, lower, write


def configure(parser) -> None:
    parser.description = "Lower a bundle's programs to merlin_iface for the given units."
    parser.add_argument("bundle", type=Path, help="m2m.bundle directory")
    parser.add_argument("--design", type=Path, action="append", default=[], required=True,
                        help="a unit's design description directory (repeat for several units)")
    parser.add_argument("--plan", type=Path, help="merlin.plan JSON (default: no transforms, default placement)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--check", choices=CHECKS, default="final",
                        help="compare with the prepared program after the last phase (default), after every "
                             "transform too, or not at all")
    parser.add_argument("--stages", action="store_true", help="also write normalized.mlir and transformed.mlir")
    parser.add_argument("--auto-dispatch", action="store_true", help="discover representative dispatch comparisons")
    parser.add_argument("--dispatch-runner", type=Path, help="time checked complete programs using this executable")
    parser.add_argument("--dispatch-budget", type=int, default=16, help="maximum representative comparisons per program")
    parser.add_argument("--dispatch-repeats", type=int, default=3, help="paired measurements per comparison")
    parser.add_argument("--dispatch-timeout", type=float, default=300, help="seconds allowed for one runner invocation")
    parser.set_defaults(func=_main)


def _main(args) -> int:
    from merlin.compiler.placement.experiment import DispatchRunner
    from merlin.contracts import load_design

    plan = load_plan(args.plan)
    if args.auto_dispatch or args.dispatch_runner:
        plan["placement"].setdefault("automatic", {})
    runner = DispatchRunner(args.dispatch_runner, budget=args.dispatch_budget, repeats=args.dispatch_repeats,
                            timeout=args.dispatch_timeout) if args.dispatch_runner else None
    lowered = lower(args.bundle, [load_design(d) for d in args.design], plan, check_level=args.check,
                    keep_stages=args.stages, dispatch_runner=runner)
    write(lowered, args.out, plan)
    for result in lowered:
        interface, placement = result.record["interface"], result.record["placement"]
        checked = result.record.get("check", {}).get("final", {}).get("ok")
        print(f"{result.name}: {placement['sites_by_placement']} sites; dispatches {interface['dispatches']}; "
              f"host ops {interface['host_ops']}" + ("; bit-exact" if checked else ""))
        if result.dispatch_search is not None:
            study = result.dispatch_search
            measured = sum("median_ratio" in trial for trial in study["comparisons"])
            print(f"  dispatch selection {study['status']}, {measured}/{study['comparison_count']} "
                  f"representative comparisons measured")
    print(f"wrote {args.out}")
    return 0
