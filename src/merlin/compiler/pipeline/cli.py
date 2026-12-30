"""``merlin lower BUNDLE --design SPEC [--plan PLAN] --out DIR``: see ``merlin.compiler.pipeline``."""

from __future__ import annotations

from pathlib import Path

from merlin.compiler.pipeline import CHECKS, load_plan, lower, write


def configure(parser) -> None:
    parser.description = "Lower a bundle to placed MLIR for the given units."
    parser.add_argument("bundle", type=Path, help="m2m.bundle directory")
    parser.add_argument("--design", type=Path, action="append", default=[], required=True,
                        help="a unit's design description directory (repeat for several units)")
    parser.add_argument("--plan", type=Path, help="merlin.plan JSON (default: no transforms, default placement)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--check", choices=CHECKS, default="final",
                        help="compare with the prepared program after the last phase (default), after every "
                             "transform too, or not at all")
    parser.add_argument("--stages", action="store_true", help="also write intermediate IR, including the input to dispatch search")
    boundaries = parser.add_mutually_exclusive_group()
    boundaries.add_argument("--structured-dispatches", action="store_true",
                            help="emit standard MLIR bodies for supported convolution and scaled projections")
    boundaries.add_argument("--outlined-dispatches", action="store_true",
                            help="emit placed functions and calls (the default)")
    boundaries.add_argument("--interface-dispatches", action="store_true",
                            help="emit merlin_iface dispatch regions, for a compiler that reads that format")
    parser.add_argument("--auto-dispatch", action="store_true", help="discover representative dispatch comparisons")
    runners = parser.add_mutually_exclusive_group()
    runners.add_argument("--dispatch-runner", type=Path, help="time checked complete programs using this executable")
    runners.add_argument("--dispatch-rv64", action="store_true", help="time programs with the built-in OOT RV64 runner")
    parser.add_argument("--dispatch-oot", type=Path, help="OOT repository for the built-in RV64 runner")
    parser.add_argument("--dispatch-engine", help="simulator for the built-in RV64 runner")
    parser.add_argument("--dispatch-invocation", choices=("first", "warm"),
                        help="measure the first call or the call after one complete warmup")
    parser.add_argument("--dispatch-budget", type=int, default=16, help="maximum representative comparisons per program")
    parser.add_argument("--dispatch-repeats", type=int, default=3, help="paired measurements per comparison")
    parser.add_argument("--dispatch-timeout", type=float, default=300, help="seconds allowed for one runner invocation")
    parser.set_defaults(func=_main)


def _main(args) -> int:
    from merlin.compiler.placement.experiment import DispatchRunner
    from merlin.contracts import load_design

    plan = load_plan(args.plan)
    options = {"budget": args.dispatch_budget, "repeats": args.dispatch_repeats, "timeout": args.dispatch_timeout}
    runner = None
    if not args.dispatch_rv64 and any((args.dispatch_oot, args.dispatch_engine, args.dispatch_invocation)):
        raise ValueError("--dispatch-oot, --dispatch-engine and --dispatch-invocation require --dispatch-rv64")
    if args.dispatch_rv64:
        runner = DispatchRunner.rv64(repository=args.dispatch_oot, engine=args.dispatch_engine,
                                     invocation=args.dispatch_invocation, **options)
    elif args.dispatch_runner:
        runner = DispatchRunner(args.dispatch_runner, **options)
    if args.auto_dispatch or runner is not None:
        plan["placement"].setdefault("automatic", {})
    outlined = not (args.interface_dispatches or args.structured_dispatches)
    if args.dispatch_oot is not None and not (args.structured_dispatches or args.outlined_dispatches
                                               or args.interface_dispatches):
        from merlin.oot.repository.manifest import load

        outlined = load(args.dispatch_oot).outlined_dispatches
    lowered = lower(args.bundle, [load_design(d) for d in args.design], plan, check_level=args.check,
                    keep_stages=args.stages, dispatch_runner=runner, structured=args.structured_dispatches,
                    outlined=outlined)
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
            if reuse := study.get("tile_reuse_search"):
                measured = sum("median_ratio" in trial for trial in reuse["comparisons"])
                print(f"  tile residency {reuse['status']}, {measured}/{reuse['comparison_count']} comparisons measured")
    print(f"wrote {args.out}")
    return 0
