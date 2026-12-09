"""``merlin oot``: check, probe, compile with, run, qualify, create and export out-of-tree compiler repositories,
lower a model for one, and list the simulators a design declares to run their output.

``check``, ``probe``, ``run``, ``qualify``, ``offload`` and ``rtl-checks`` take ``--verdict`` to print a
grading verdict, so they can be grader tiers; with no repository argument they grade ``$MERLIN_LOOP_WORKSPACE``.
``rtl-checks`` is advisory: its verdict says ``"advisory": true`` and never gates a grade, except for the rules
``--gate`` names.
``run`` and ``qualify`` take ``--fidelity LEVEL`` (the first usable option of the design's
``sims/<LEVEL>.json``) or ``--engine NAME`` (that option only); ``sims`` lists them.
``run`` and ``qualify`` given several compilers (directories, or ``PATH@REV`` git revisions) grade them
together on the same programs (sites, phases) and compare them (:mod:`merlin.oot.grading.versions`);
``qualify --baseline`` measures one compiler's speed against another without letting the baseline fail it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from merlin.common import cpu_pool, disk, paths
from merlin.oot.engines import FIDELITIES
from merlin.oot.grading import probe
from merlin.oot.grading import run as execution
from merlin.oot.grading import versions as grading_versions
from merlin.oot.repository import layout, scaffold, versions
from merlin.oot.repository.manifest import FLAVORS, INPUTS, PREPARED, ManifestError

UNPINNED = ("accept a simulator build that differs from its pin (verdict marks metrics.engine_build.pinned false); "
            "with --fidelity, the first available option runs whatever its pin state")  # fmt: skip
QUALIFY_BUNDLE = "MERLIN_QUALIFY_BUNDLE"  # the model bundle qualify grades when no --bundle is given
SITE_MAX_MACS = 1 << 21  # qualify's default bound on a contraction site
JOBS_HELP = (f"at most this many programs worked on at once (default: ${execution.JOBS_ENV}, else the CPU "
             "allowance; the host's CPU pool is the real limit); an engine that batches (FireSim) still executes "
             "one group at a time")  # fmt: skip
PRIORITY_HELP = (f"the CPU pool priority of this run's work (default: ${cpu_pool.PRIORITY_ENV}, else grade); "
                 "'check' for an author's self-check, served after grading")  # fmt: skip


def _simulator_options(parser, default: str) -> None:
    """``--fidelity`` | ``--engine``, ``--unpinned``, ``--design`` and ``--sims``: the options of a simulator run."""
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--fidelity", choices=FIDELITIES,
                       help=f"the first usable option of the design's sims/<LEVEL>.json, falling back in order "
                            f"(default: {default})")  # fmt: skip
    which.add_argument("--engine", metavar="NAME", help="one declared simulator by name, with no fallback")
    parser.add_argument("--unpinned", action="store_true", help=UNPINNED)
    parser.add_argument("--design", type=Path, help="the target's design (default: $MERLIN_OOT_DESIGN, else "
                        "examples/designs/<target>)")  # fmt: skip
    parser.add_argument("--sims", type=Path, help="a sims/ directory to choose from instead of the design's")
    parser.add_argument("--priority", choices=tuple(cpu_pool.NAMES), help=PRIORITY_HELP)
    parser.add_argument("--max-cycles", metavar="N|none", type=_max_cycles,
                        help="FireSim (fpga-sim): stop a program after N target cycles, or 'none' for no limit "
                        "(default: the declaration's run.max_cycles, at most 2^31-1)")  # fmt: skip
    parser.set_defaults(default_fidelity=default)


def _max_cycles(value: str) -> str:
    if value.strip().lower() == "none":
        return "none"
    if int(value) < 1:
        raise ValueError(f"--max-cycles must be at least 1 or 'none', not {value}")
    return str(int(value))


def _simulator(args) -> dict:
    if getattr(args, "priority", None):  # in the environment, so the processes this run starts inherit it
        os.environ[cpu_pool.PRIORITY_ENV] = args.priority
    if getattr(args, "max_cycles", None):  # read by the FireSim driver (merlin.oot.engines.drivers.firesim)
        from merlin.oot.engines.drivers import firesim

        os.environ[firesim.MAX_CYCLES_ENV] = args.max_cycles
    fidelity = args.fidelity or (None if args.engine else args.default_fidelity)
    return dict(engine=args.engine, fidelity=fidelity, unpinned=args.unpinned, sims=args.sims, design=args.design)


def _repo(args) -> Path:
    repo = args.repo
    if isinstance(repo, list):  # run's REPO[@REV] ...: one repository here (several go to _run_versions)
        repo = repo[0] if repo else None
    if repo is not None:
        return repo.resolve()
    return Path(os.environ.get("MERLIN_LOOP_WORKSPACE", ".")).resolve()


def _check(args) -> int:
    forbid = list(args.forbid)
    if args.forbid_file:
        forbid += [line.strip() for line in args.forbid_file.read_text().splitlines() if line.strip()]
    report = layout.check(_repo(args), forbid=forbid, design=args.design)
    if args.input and report.manifest and report.manifest.input != args.input:
        report.error("input", f"this study requires {args.input}; repository declares {report.manifest.input}")
    if args.verdict:
        checks = [{"name": f"{f.severity}/{f.code}", "passed": f.severity != "error", "detail": f.message}
                  for f in report.findings] or [{"name": "layout", "passed": True}]  # fmt: skip
        errors, warnings = len(report.errors), len(report.findings) - len(report.errors)
        summary = f"merlin.oot layout: {errors} errors, {warnings} warnings"
        print(json.dumps({"passed": report.ok, "summary": summary, "checks": checks}))
        return 0
    for f in report.findings:
        print(f"{f.severity:<7} {f.code:<11} {f.message}")
    comp = report.composition
    if comp is not None and comp.base is not None:
        print(f"\nchain: {comp.chain_text}")
        for op, owners in sorted(comp.owners.items()):
            print(f"  {op:<36} {' + '.join(owners)}")
    print("ok" if report.ok else f"{len(report.errors)} errors")
    return 0 if report.ok else 1


def _families(args) -> tuple[str, ...] | None:
    """``--families a,b``; None means the manifest's ``accepts``."""
    names = [n.strip() for n in (args.families or "").split(",") if n.strip()]
    return tuple(names) or None


def _probe(args) -> int:
    report = probe.probe(
        _repo(args), count=args.count, seed=args.seed, timeout_s=args.timeout, sandbox=args.sandbox,
        families=_families(args), design=args.design,
    )  # fmt: skip
    if args.verdict:
        checks = [{"name": r.program, "passed": r.passed, "detail": r.detail} for r in report.results]
        if report.build_error:
            checks = [{"name": "build", "passed": False, "detail": report.build_error}]
        passed = sum(c["passed"] for c in checks)
        summary = f"{passed}/{len(checks)} unseen programs compiled through every level (seed {report.seed})"
        print(json.dumps({"passed": report.passed, "summary": summary, "checks": checks, "seed": report.seed,
                          "programs": report.programs}))  # fmt: skip
        return 0
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


def _compile(args) -> int:
    try:
        record = probe.compile(_repo(args), args.input, args.out, timeout_s=args.timeout, sandbox=args.sandbox,
                               bundle=args.bundle, context=args.context, through=args.through)
    except (RuntimeError, ManifestError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for stage in record["stages"]:
        print(f"{stage['level']:<12} {args.out / stage['ir']}")
    return 0


def _dispatch(args) -> int:
    from merlin.contracts import load_design
    from merlin.compiler.placement.experiment import DispatchRunner
    from merlin.oot.repository.dispatch_catalog import choices, publish, read_catalog, replay, tune

    try:
        design = load_design(args.design)
        if args.engine is not None and not args.rv64_runner:
            raise ValueError("--engine requires --rv64-runner")
        if args.publish:
            directory, record = publish(args.publish, design, args.repo, catalog=args.catalog,
                                        limit=args.limit, elements=frozenset(args.element))
            report = {"catalog": str(directory / "catalog.json"), "programs": record["programs"]}
        elif args.choice:
            if not args.program or not args.out:
                raise ValueError("replaying a dispatch choice requires --program and --out")
            report = replay(args.repo, args.catalog, design, args.program, args.choice, args.out, bundle=args.bundle)
        elif args.runner or args.rv64_runner:
            if not args.out or args.program:
                raise ValueError("tuning measures the complete catalog and requires --out")
            options = {"budget": args.budget, "repeats": args.repeats, "timeout": args.timeout}
            runner = (DispatchRunner.rv64(repository=args.repo, engine=args.engine, **options)
                      if args.rv64_runner else DispatchRunner(args.runner, **options))
            report = tune(args.repo, args.catalog, design, args.out, runner, bundle=args.bundle)
        elif args.admission:
            from merlin.oot.repository.admission import publish_aten_admission, publish_precision_proposals

            read_catalog(args.repo, args.catalog, design)
            precision = publish_precision_proposals(args.repo, design, catalog_name=args.catalog)
            admission = publish_aten_admission(args.repo, design, catalog_name=args.catalog)
            report = {"admission": admission, "precision_proposals": precision}
        else:
            directory, _, record = read_catalog(args.repo, args.catalog, design, bundle=args.bundle)
            programs = [args.program] if args.program else record["programs"]
            report = {name: choices(directory, record, name)[0] for name in programs}
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


def _check_interfaces(args) -> int:
    from merlin.oot.grading.interface_cases import check_interfaces

    try:
        variants = {}
        for name, path in args.variant:
            if name in variants:
                raise ValueError(f"duplicate interface variant {name!r}")
            variants[name] = Path(path)
        platform = {"arc": args.arc} if args.arc is not None else None
        report = check_interfaces(args.repo, args.bundle, args.program, variants, args.out, mode=args.mode,
                                  design=args.design, engine=args.engine, platform=platform, timeout_s=args.timeout)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


def _run(args) -> int:
    if len(args.repo) > 1 or any(grading_versions.is_revision(str(r)) for r in args.repo):
        return _run_versions(args)
    options = dict(
        count=args.count, seed=probe.eval_seed(args.seed), families=_families(args), sandbox=args.sandbox,
        timeout_s=args.timeout, max_dim=args.max_dim, isa=args.isa, keep=args.keep, jobs=args.jobs, **_simulator(args),
    )  # fmt: skip
    try:
        out = args.out or execution.default_out(args.engine or options["fidelity"], options["seed"])
        disk.check_free(out, what="merlin oot run", cap=disk.size(disk.GRADE_FLOOR))
        base = execution.baseline_repo(args.baseline, args.baseline_from_env)
        report = execution.run(_repo(args), out=out / "candidate" if base else out, **options)
        baseline = None
        if base:
            baseline = execution.run(base.resolve(), out=out / "baseline", **options)
        if args.escalate:  # programs the engine read no result for are judged on another fidelity
            again = {k: options[k] for k in ("count", "families", "max_dim", "sandbox", "timeout_s", "isa", "unpinned",
                                             "sims", "design", "jobs")}  # fmt: skip
            for repo, one in ((_repo(args), report), (base, baseline)):
                if one is not None:
                    execution.escalate(repo.resolve(), one, fidelity=args.escalate, **again)
    except (execution.ToolsMissing, disk.DiskFull) as exc:
        if args.verdict:  # a host without the engine (or without disk) is a grader error, not a failing compiler
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise
    result = execution.verdict(report, baseline)
    if args.min_speedup is not None:
        result = min_speedup(result, args.min_speedup, baseline is not None)
    if args.verdict:
        print(json.dumps(result))
        return 0
    print(json.dumps({**result, "report": report.to_dict()}, indent=2))
    return 0 if result["passed"] else 1


def min_speedup(result: dict, bound: float, baselined: bool) -> dict:
    """``run --min-speedup X``: a ``speedup`` check that fails unless the geomean speedup over the baseline is at least X.

    Without a baseline there is nothing to compare, so the check fails and says so: a confirm tier that
    measures nothing must not pass.
    """
    speed = (result.get("metrics") or {}).get("speedup")
    if not baselined:
        check = {"name": "speedup", "passed": False, "detail": "no baseline: pass --baseline or --baseline-from-env "
                 "with MERLIN_BASELINE set"}  # fmt: skip
    elif speed is None:
        check = {"name": "speedup", "passed": False, "detail": "no program was correct and timed on both versions"}
    else:
        check = {"name": "speedup", "passed": speed >= bound,
                 "detail": f"geomean speedup over the baseline {speed}x, needs at least {bound}x"}  # fmt: skip
    return {**result, "passed": result["passed"] and check["passed"], "checks": [*result["checks"], check]}


def _run_versions(args) -> int:
    """``merlin oot run A B@REV ...``: every version on the same programs, one verdict each and a comparison.

    The first version is the baseline speeds are measured against; ``--baseline`` (or
    ``--baseline-from-env``) adds one before the others instead.
    """
    specs = [str(r) for r in args.repo]
    base = execution.baseline_repo(args.baseline, args.baseline_from_env)
    if base is not None:
        specs.insert(0, str(base))
    options = dict(
        count=args.count, seed=probe.eval_seed(args.seed), families=_families(args), sandbox=args.sandbox,
        timeout_s=args.timeout, max_dim=args.max_dim, isa=args.isa, keep=args.keep, jobs=args.jobs, **_simulator(args),
    )  # fmt: skip
    try:
        out = args.out or execution.default_out(args.engine or options["fidelity"], options["seed"])
        disk.check_free(out, what="merlin oot run", cap=disk.size(disk.GRADE_FLOOR))
        grading = grading_versions.grade(specs, out=out, **options)
    except (execution.ToolsMissing, disk.DiskFull, grading_versions.VersionError) as exc:
        if args.verdict:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise
    result = grading.verdict()
    if args.verdict:
        print(json.dumps(result))
        return 0
    print(json.dumps({**result, "grading": grading.to_dict()}, indent=2))
    return 0 if result["passed"] else 1


def model_bundle(args) -> str | None:
    """The model bundle: ``--bundle``, else the variable ``--bundle-env`` names, else ``$MERLIN_QUALIFY_BUNDLE``
    (each from the environment or ``.env``)."""
    if getattr(args, "bundle", None):
        return str(args.bundle)
    return paths.env(getattr(args, "bundle_env", None) or QUALIFY_BUNDLE)


def _sites(value: str) -> int | None:
    """``--sites N`` or ``--sites all`` (None: every eligible site)."""
    if value.strip().lower() == "all":
        return None
    count = int(value)
    if count < 1:
        raise ValueError(f"--sites must be at least 1 or 'all', not {value}")
    return count


def _qualify(args) -> int:
    """``merlin oot qualify``: one compiler (``--baseline`` measures its speed against another), or several
    versions graded together (``A B@REV ...``, as ``run`` grades them), on sites or whole phases."""
    from merlin.oot.grading import phase, qualify

    bundle = model_bundle(args)
    if not bundle:
        name = args.bundle_env or QUALIFY_BUNDLE
        print(f"error: no model bundle: pass --bundle or set {name} (environment or .env)", file=sys.stderr)
        return 2
    if args.compile_only and not args.whole_phase:
        print("error: --compile-only compiles whole phases: add --whole-phase", file=sys.stderr)
        return 2
    several = len(args.repo) > 1 or any(grading_versions.is_revision(str(r)) for r in args.repo)
    try:
        base = execution.baseline_repo(args.baseline, args.baseline_from_env)
        options = dict(program=args.program, sandbox=args.sandbox, out=args.out, timeout_s=args.timeout,
                       isa=args.isa, keep=args.keep, jobs=args.jobs, **_simulator(args))  # fmt: skip
        if args.whole_phase:
            if not (args.fidelity or args.engine):  # a whole phase is graded on RTL unless told otherwise; a
                # compile-only check executes nothing, so any engine of the target will do for its link
                options["fidelity"] = "functional" if args.compile_only else "cycle-accurate"
            options["compile_only"] = args.compile_only
            if args.out:
                disk.check_free(args.out, what="whole-phase qualification", cap=disk.size(disk.GRADE_FLOOR))
        else:
            max_macs = SITE_MAX_MACS if args.max_macs is None else args.max_macs
            options |= dict(count=args.sites, seed=args.seed, max_macs=max_macs)
        if args.blocks:
            if several or base is not None or args.whole_phase:
                raise ValueError("--blocks grades one compiler: not with --whole-phase, --baseline or several versions")
            from merlin.oot.grading.blocks import qualify_blocks

            options.pop("keep")
            options["max_macs"] = args.max_macs
            result = qualify_blocks(_repo(args), Path(bundle).resolve(), **options)
        elif several:  # every version on the same sites (or phases); the baseline, if any, is graded first
            specs = [*([str(base)] if base is not None else []), *(str(r) for r in args.repo)]
            grading = (phase.grade if args.whole_phase else qualify.grade)(specs, Path(bundle).resolve(), **options)
            result = grading.verdict()
            if not args.verdict:
                result = {**result, "grading": grading.to_dict()}
        elif args.whole_phase:
            result = phase.qualify_phase(_repo(args), Path(bundle).resolve(), baseline=base, **options)
        else:
            result = qualify.qualify(_repo(args), Path(bundle).resolve(), baseline=base, **options)
    except (execution.ToolsMissing, disk.DiskFull, grading_versions.VersionError, OSError, ValueError) as exc:
        if args.verdict:  # no engine or no bundle on this host is a grader error, not a failing compiler
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise
    print(json.dumps(result) if args.verdict else json.dumps(result, indent=2))
    return 0 if args.verdict or result["passed"] else 1


def _sims_dirs(args) -> list[Path]:
    """The sims/ directories ``sims`` lists: ``--sims``, the ``--design``s, the ``--target``s' designs, else every
    design under examples/designs (one without a sims/ directory is listed as declaring nothing)."""
    from merlin.oot import designs
    from merlin.oot.engines import declarations

    if args.sims:
        return [args.sims]
    if args.design:
        return [d / declarations.SIMS for d in args.design]
    if args.target:
        return [declarations.sims_dir(t) for t in args.target]
    return [d / declarations.SIMS for d in designs.shipped()]


def _sims(args) -> int:
    import difflib

    from merlin.oot.engines import build, declarations

    try:
        tools = execution.Tools.find()
    except execution.ToolsMissing:
        tools = None
    try:
        directories = _sims_dirs(args)
    except execution.ToolsMissing as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.repin:
        if os.environ.get("MERLIN_LOOP_RUN_DIR"):  # an agent's tools include these subcommands
            print("error: --repin is for maintainers, not inside a run", file=sys.stderr)
            return 2
        found = [declarations.option(d, args.repin) for d in directories if d.is_dir()
                 and any(o.name == args.repin for lv in declarations.levels(d) for o in lv.options)]  # fmt: skip
        if len(found) != 1:
            where = "several designs; pass --design" if found else "no design"
            print(f"error: {args.repin} is declared in {where}", file=sys.stderr)
            return 2
        path = found[0].file
        old = path.read_text()
        try:
            new = json.dumps(declarations.repin(build(found[0]), tools), indent=2) + "\n"
        except (execution.ToolsMissing, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        diff = list(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{path}", f"b/{path}"))
        sys.stdout.writelines(diff or [f"{path}: unchanged\n"])
        path.write_text(new)
        return 0
    if args.setup:
        if os.environ.get("MERLIN_LOOP_RUN_DIR"):
            print("error: --setup is for maintainers, not inside a run", file=sys.stderr)
            return 2
        return _sims_setup([d.parent for d in directories], dry_run=args.dry_run, clone_into=args.clone)
    try:  # a malformed declaration (e.g. run.concurrency or run.cpus not a positive integer) fails the listing
        rows = declarations.survey(tools, [d for d in directories if d.is_dir()])
        empty = [d.parent.name for d in directories if not d.is_dir() or not declarations.levels(d)]
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"options": rows, "undeclared": empty}, indent=2))
    else:
        print(f"{'design':<12} {'fidelity':<15} {'#':<2} {'engine':<22} {'available':<10} {'pin':<9} chosen")
        for r in rows:
            print(f"{r['design']:<12} {r['fidelity']:<15} {r['rank']:<2} {r['engine']:<22} "
                  f"{'yes' if r['available'] else 'no':<10} {r['pin']:<9} {'<-' if r['chosen'] else ''}")  # fmt: skip
            for line in ([r["detail"]] if r["detail"] else []) + (r["reasons"] if r["pin"] == "mismatch" else []):
                print(f"    {line}")
            if r["bindings"]:
                print("    from: " + ", ".join(f"{k} ({v})" for k, v in r["bindings"].items()))
            if r["limits"]["concurrency"] or r["limits"]["cpus"] > 1:
                cap = r["limits"]["concurrency"]
                print(f"    runs: {f'at most {cap} at once on this host' if cap else 'no cap'}, "
                      f"{r['limits']['cpus']} CPU slot(s) each")  # fmt: skip
        for name in empty:
            print(f"{name:<12} no simulator declared (see examples/designs/{name}/sims/README.md)")
    bad = [r for r in rows if r["available"] and r["pin"] == "mismatch"]
    return 1 if args.check and bad else 0


def _sims_setup(design_dirs: list[Path], *, dry_run: bool, clone_into: Path | None) -> int:
    """``merlin oot sims --setup``: bind each design's variables to checkouts and builds this host already has."""
    from merlin.oot.engines import setup

    unresolved = 0
    for design in design_dirs:
        findings = setup.plan(design)
        print(f"{design.name}: {len(findings)} variable(s); search roots: "
              f"{', '.join(map(str, setup.roots(design))) or f'none (set ${setup.SEARCH_ENV})'}")  # fmt: skip
        for f in findings:
            now = f"{f.value} ({f.origin})" if f.value else "unset"
            print(f"  {f.state:<8} {f.variable:<34} {f.kind:<6} {f.wants}  [{', '.join(f.options)}]")
            print(f"           now: {now}")
            if f.write:
                print(f"           found: {f.write}")
            if f.detail:
                print(f"           {f.detail}")
            if f.state == "missing" and f.clone and clone_into is None:
                print(f"           fetch: {' '.join(f.clone)}  (or --clone DIR)")
        if dry_run:
            planned = {f.variable: f.write for f in findings if f.state == "found" and f.write}
            for key, value in planned.items():
                print(f"  would set in {design / '.env'}: {key}={value}")
            unresolved += sum(f.state in ("missing", "conflict") for f in findings)
            continue
        try:
            changes = setup.apply(findings, clone_into=clone_into)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for path, lines in changes.items():
            for line in lines:
                print(f"  {path / '.env'}: {line}")
        unresolved += sum(f.state in ("missing", "conflict") for f in findings)
    if dry_run:
        print("(dry run: nothing written)")
    return 1 if unresolved else 0


# ---- rtl-checks: the advisory RTL checks (merlin.oot.grading.rtlchecks) ---------------------------------


def _rtl_checks(args) -> int:
    """``merlin oot rtl-checks``: advisory hardware-legality checks on the command streams of fresh programs.

    Draws programs as ``run`` does (``--seed``, else ``$MERLIN_EVAL_SEED``, else fresh), compiles each,
    traces the RoCC commands ``forward()`` issues on Spike and checks them against the RTL facts
    (``--facts``, else ``$MERLIN_RTL_FACTS``) under the protocol in the design's ``rtl-checks.json``.
    The verdict has ``"advisory": true``, one check per
    program and rule (``<program>/<rule>``, details with expected, got and a fix hint), and no golden
    values. No facts, toolchain or Spike, or a target without a protocol, is a grader error (exit 2).
    ``--min-level N`` makes the tier a no-op inside an agent run below level N (from the run's grant.json).
    ``--gate RULE,...`` makes those rules gate (the tier fails on a finding of one) and the others stay
    advisory; below ``--min-level`` only the gated rules are run and reported.
    """
    from merlin.oot.grading import rtlchecks

    gate = tuple(r for r in (args.gate or "").split(",") if r)
    unknown = [r for r in gate if r not in rtlchecks.RULES]
    if unknown:
        print(f"error: --gate names no rule: {', '.join(unknown)}; rules: {', '.join(rtlchecks.RULES)}", file=sys.stderr)
        return 2
    level = rtlchecks.granted_level()
    below = bool(args.min_level and level is not None and level < args.min_level)
    if below and not gate:
        summary = f"advisory RTL checks are an EL{args.min_level} treatment; this run is EL{level}"
        result = {"passed": True, "advisory": True, "summary": summary, "checks": []}
        print(json.dumps(result) if args.verdict else json.dumps(result, indent=2))
        return 0
    try:
        report = rtlchecks.rtl_checks(
            _repo(args), count=args.count, seed=probe.eval_seed(args.seed), families=_families(args),
            sandbox=args.sandbox, out=args.out, timeout_s=args.timeout, max_dim=args.max_dim, isa=args.isa,
            facts=args.facts, design=args.design,
        )  # fmt: skip
    except execution.ToolsMissing as exc:  # FactsMissing included: no facts is a grader error
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = rtlchecks.verdict(report)
    if gate:
        result = rtlchecks.gated(result, gate, advisory=not below)
    if args.verdict:
        print(json.dumps(result))
        return 0
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def _register_rtl_checks(commands) -> None:
    rc = commands.add_parser(
        "rtl-checks", help="advisory RTL checks on the accelerator commands compiled programs issue"
    )
    rc.add_argument("repo", type=Path, nargs="?")
    rc.add_argument("--facts", type=Path, help="merlin circt extract output directory (default: $MERLIN_RTL_FACTS)")
    rc.add_argument("--design", type=Path, help="the design whose rtl-checks.json holds the command protocol "
                    "(default: $MERLIN_OOT_DESIGN, else examples/designs/<target>)")  # fmt: skip
    rc.add_argument("--count", type=int, default=3)
    rc.add_argument("--seed", type=int, help="default: $MERLIN_EVAL_SEED, else a fresh seed")
    rc.add_argument("--families", metavar="A,B", help="program families, comma-separated (default: the manifest's)")
    rc.add_argument("--max-dim", type=int, default=16, help="largest m, k or n drawn")
    rc.add_argument("--timeout", type=float, default=300.0, help="seconds per compile and per trace")
    rc.add_argument("--isa", help="spike --isa (e.g. rv64gcv for vector code)")
    rc.add_argument(
        "--out", type=Path, help="where traces go (default: $MERLIN_LOOP_RUN_DIR/oot-run/..., else a temp dir)"
    )
    rc.add_argument("--min-level", type=int, default=0, help="inside an agent run below this level, check nothing "
                    "(with --gate: only the gated rules)")  # fmt: skip
    rc.add_argument("--gate", metavar="RULE,...", help="rules whose findings fail the tier (e.g. "
                    "fence_before_return,output_store_coverage); the others stay advisory")  # fmt: skip
    rc.add_argument("--verdict", action="store_true", help="print an advisory grading verdict (JSON)")
    rc.add_argument("--sandbox", action="store_true", help="compile under codex sandbox ($MERLIN_LOOP_DENY hidden)")
    rc.set_defaults(func=_rtl_checks)


# ---- offload: the products run on the accelerator (merlin.oot.grading.offload) --------------------------


def _offload(args) -> int:
    """``merlin oot offload``: check that fresh programs compute on the accelerator, not the host core.

    Draws programs as ``run`` does, compiles each and runs it on Spike with every RoCC command
    skipped. A program fails when it issues no accelerator command, or when at least
    ``--max-host-fraction`` of its output elements are right anyway. No toolchain or Spike is a
    grader error (exit 2).
    """
    from merlin.oot.grading import offload

    try:
        report = offload.offload(
            _repo(args), count=args.count, seed=probe.eval_seed(args.seed), families=_families(args),
            sandbox=args.sandbox, out=args.out, timeout_s=args.timeout, max_dim=args.max_dim, isa=args.isa,
            max_host_fraction=args.max_host_fraction,
        )  # fmt: skip
    except execution.ToolsMissing as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = offload.verdict(report)
    if args.verdict:
        print(json.dumps(result))
        return 0
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def _register_offload(commands) -> None:
    from merlin.oot.grading.offload import HOST_FRACTION

    of = commands.add_parser("offload", help="check that compiled programs compute on the accelerator")
    of.add_argument("repo", type=Path, nargs="?")
    of.add_argument("--count", type=int, default=3)
    of.add_argument("--seed", type=int, help="default: $MERLIN_EVAL_SEED, else a fresh seed")
    of.add_argument("--families", metavar="A,B", help="program families, comma-separated (default: the manifest's)")
    of.add_argument("--max-dim", type=int, default=16, help="largest m, k or n drawn")
    of.add_argument("--timeout", type=float, default=300.0, help="seconds per compile and per Spike run")
    of.add_argument("--isa", help="spike --isa (e.g. rv64gcv for vector code)")
    of.add_argument("--max-host-fraction", type=float, default=HOST_FRACTION,
                    help="fail a program when this fraction of its outputs is right without the accelerator")
    of.add_argument("--out", type=Path, help="where programs go (default: $MERLIN_LOOP_RUN_DIR/oot-run/..., "
                    "else a temp dir)")  # fmt: skip
    of.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    of.add_argument("--sandbox", action="store_true", help="compile under codex sandbox ($MERLIN_LOOP_DENY hidden)")
    of.set_defaults(func=_offload)


def _new(args) -> int:
    levels = None if args.levels == "auto" else [x for x in args.levels.split(",") if x]
    try:
        files = scaffold.create(
            args.dest, target=args.target, flavor=args.flavor, levels=levels,
            base=args.extends, base_commit=args.base_commit, unit=args.unit, design=args.design,
            input=args.input, specir_source=args.specir_source,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {len(files)} files to {args.dest}")
    return 0


def _lower(args) -> int:
    from merlin.contracts import load_design
    from merlin.oot.repository.hooks import HookRefusal, lower

    designs = args.design or ([Path(os.environ["MERLIN_OOT_DESIGN"])] if os.environ.get("MERLIN_OOT_DESIGN") else [])
    if not designs:
        print("error: give --design (repeatable) or set $MERLIN_OOT_DESIGN", file=sys.stderr)
        return 2
    try:
        record = lower(_repo(args), args.bundle, [load_design(d) for d in designs], args.out, check_level=args.check)
    except HookRefusal as exc:
        for problem in exc.problems:
            print(f"refused: {problem}", file=sys.stderr)
        return 1
    for name, row in record["programs"].items():
        forms = ", ".join(f"{k} x{v}" for k, v in sorted(row["forms"].items())) or "no dispatches"
        print(f"{name}: {forms}; check {row['check']}")
        for refused in row["refused"][:10]:
            print(f"  refused: {refused['form']} at {', '.join(refused['sites'])} (accepts {record['accepts']})")
    print(f"wrote {args.out}" + ("" if record["ok"] else ": some dispatches have forms the repository does not accept"))
    return 0 if record["ok"] else 1


def _export(args) -> int:
    git_dir = args.run_dir / "oot.git" if (args.run_dir / "oot.git").is_dir() else args.run_dir
    versions.export(git_dir, args.dest)
    print(f"{args.dest}: {', '.join(versions.versions(git_dir)) or 'no versions yet'}")
    return 0


def _index_preparation(args) -> int:
    from merlin.oot.repository.preparation import publish

    for path in publish(args.run_dir, config=args.config, quantization=args.quantization, cca=args.cca):
        print(path)
    return 0


def register(commands) -> None:
    index = commands.add_parser("index-preparation", help="publish an artifact tree in each prepared OOT repository")
    index.add_argument("run_dir", type=Path, help="prep run containing experiment-inputs.json")
    index.add_argument("--config", type=Path, help="study preparation.json pinned by the handoff")
    index.add_argument("--quantization", type=Path, help="saved Notebook 01a artifact directory")
    index.add_argument("--cca", type=Path, help="saved Notebook 07 artifact directory with the upstream batch")
    index.set_defaults(func=_index_preparation)
    check = commands.add_parser("check", help="check the merlin.oot layout and compiler-not-library rules")
    check.add_argument("repo", type=Path, nargs="?")
    check.add_argument(
        "--forbid", action="append", default=[], metavar="NAME", help="a case/model name code must not use"
    )
    check.add_argument("--forbid-file", type=Path, help="one forbidden name per line")
    check.add_argument("--input", choices=INPUTS, help="require this compiler input")
    check.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    check.add_argument("--design", type=Path,
                       help="check the manifest's families against this design (default: $MERLIN_OOT_DESIGN)")
    check.set_defaults(func=_check)
    lo = commands.add_parser("lower", help="lower a bundle to merlin_iface on a repository's terms, and admit it")
    lo.add_argument("repo", type=Path, nargs="?")
    lo.add_argument("--bundle", type=Path, required=True, help="an m2m.bundle directory")
    lo.add_argument("--design", type=Path, action="append",
                    help="a unit's design (repeatable; default $MERLIN_OOT_DESIGN)")
    lo.add_argument("--out", type=Path, required=True)
    lo.add_argument("--check", choices=("final", "each", "none"), default="final",
                    help="the bit-exact check against the prepared program")
    lo.set_defaults(func=_lower)
    dispatch = commands.add_parser("dispatch", help="publish, inspect, or replay a checked OOT dispatch catalog")
    dispatch.add_argument("repo", type=Path)
    dispatch.add_argument("catalog", help="name under the repository's experiment/dispatch directory")
    dispatch.add_argument("--design", type=Path, required=True)
    action = dispatch.add_mutually_exclusive_group()
    action.add_argument("--publish", type=Path, metavar="BUNDLE", help="prepare the catalog for this capture")
    action.add_argument("--choice", action="append", help="replay a cover or residency ID, repeat to compose choices")
    action.add_argument("--runner", type=Path, help="measure and confirm choices using a dispatch runner")
    action.add_argument("--rv64-runner", action="store_true", help="measure choices with the built-in RV64 runner")
    dispatch.add_argument("--engine", help="simulator for the built-in RV64 runner")
    action.add_argument("--admission", action="store_true", help="report ATen lineage and conditional precision options")
    dispatch.add_argument("--program", help="select a program from the catalog")
    dispatch.add_argument("--out", type=Path, help="output directory for replay")
    dispatch.add_argument("--bundle", type=Path, help="locate a moved input bundle by its pinned hash")
    dispatch.add_argument("--limit", type=int, default=64, help="cover limit per component when publishing")
    dispatch.add_argument("--element", action="append", default=[], help="as-authored extension element type")
    dispatch.add_argument("--budget", type=int, default=16, help="paired comparisons per program when tuning")
    dispatch.add_argument("--repeats", type=int, default=3, help="repeated pairs per comparison")
    dispatch.add_argument("--timeout", type=float, default=300, help="seconds per runner invocation")
    dispatch.set_defaults(func=_dispatch)
    verify = commands.add_parser("check-interfaces", help="compile and check MLIR variants on saved inputs")
    verify.add_argument("repo", type=Path)
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--program", required=True)
    verify.add_argument("--variant", nargs=2, metavar=("NAME", "MLIR"), action="append", required=True)
    verify.add_argument("--mode", choices=("tile", "image", "rv64"), required=True)
    verify.add_argument("--design", type=Path)
    verify.add_argument("--engine", help="declared simulator for RV64 verification")
    verify.add_argument("--arc", type=Path, help="Atlas Arc installation for image verification")
    verify.add_argument("--out", type=Path, required=True)
    verify.add_argument("--timeout", type=float, default=300)
    verify.set_defaults(func=_check_interfaces)
    pr = commands.add_parser("probe", help="compile unseen programs through every dialect level")
    pr.add_argument("repo", type=Path, nargs="?")
    pr.add_argument("--count", type=int, default=6)
    pr.add_argument("--seed", type=int, help="default: $MERLIN_EVAL_SEED, else a fresh seed each time")
    pr.add_argument("--families", metavar="A,B", help="program families, comma-separated (default: the manifest's)")
    pr.add_argument("--design", type=Path, help="design to use when lowering prepared program families")
    pr.add_argument("--timeout", type=float, default=300.0, help="seconds per program")
    pr.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    pr.add_argument(
        "--sandbox",
        action="store_true",
        help="run the repository's code under codex sandbox ($MERLIN_LOOP_DENY hidden)",
    )
    pr.set_defaults(func=_probe)
    ex = commands.add_parser("run", help="compile unseen programs, run them on a simulator and check every output")
    ex.add_argument("repo", type=Path, nargs="*", metavar="REPO[@REV]",
                    help="the compiler (default: $MERLIN_LOOP_WORKSPACE); several, or PATH@REV git revisions, are "
                    "graded together on the same programs and compared with the first")  # fmt: skip
    _simulator_options(ex, execution.DEFAULT_FIDELITY)
    ex.add_argument("--count", type=int, default=4)
    ex.add_argument("--seed", type=int, help="default: $MERLIN_EVAL_SEED, else a fresh seed")
    ex.add_argument("--families", metavar="A,B", help="program families, comma-separated (default: the manifest's)")
    ex.add_argument("--max-dim", type=int, default=96, help="largest m, k or n drawn")
    ex.add_argument("--timeout", type=float, default=300.0, help="seconds per compile and per engine run")
    ex.add_argument("--jobs", type=int, help=JOBS_HELP)
    ex.add_argument("--isa", help="spike --isa (e.g. rv64gcv for vector code)")
    ex.add_argument(
        "--out", type=Path, help="where ELFs go (default: $MERLIN_LOOP_RUN_DIR/oot-run/..., else a temp dir)"
    )
    ex.add_argument("--baseline", type=Path, help="a second repository: same programs, report speedups over it")
    ex.add_argument(
        "--baseline-from-env",
        action="store_true",
        help="without --baseline, compare with $MERLIN_BASELINE (a seeded run's seed version), when it is set",
    )
    ex.add_argument("--escalate", choices=FIDELITIES, metavar="LEVEL", help="run a program the engine gave no result "
                    "for (a trap, crash or hang) again at LEVEL: it is judged there and left out of the speedup")  # fmt: skip
    ex.add_argument("--min-speedup", type=float, metavar="X", help="with a baseline: also fail unless the geomean "
                    "speedup over it is at least X (a confirm tier: is it faster on this engine?)")  # fmt: skip
    ex.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    ex.add_argument("--sandbox", action="store_true", help="compile under codex sandbox ($MERLIN_LOOP_DENY hidden)")
    ex.add_argument("--keep", action="store_true",
                    help="keep every program's ELF, objects and harness (default: passing programs keep only records)")
    ex.set_defaults(func=_run)
    qu = commands.add_parser("qualify", help="compile and run a model's own contraction sites, checked per site")
    qu.add_argument("repo", type=Path, nargs="*", metavar="REPO[@REV]",
                    help="the compiler (default: $MERLIN_LOOP_WORKSPACE); several, or PATH@REV revisions, are "
                    "graded together on the same sites (or phases) and compared with the first")  # fmt: skip
    qu.add_argument("--bundle", type=Path,
                    help="an m2m.bundle directory (default: $MERLIN_QUALIFY_BUNDLE, environment or .env)")
    qu.add_argument("--bundle-env", metavar="NAME", help=f"without --bundle, the variable naming the bundle (environment "
                    f"or .env; default {QUALIFY_BUNDLE}), so tiers can grade several models")  # fmt: skip
    qu.add_argument("--program", help="one program of the bundle (default: all)")
    qu.add_argument("--whole-phase", action="store_true", help="compile each entire phase and execute on stored tensors")
    qu.add_argument("--compile-only", action="store_true", help="with --whole-phase: compile and link every phase, "
                    "execute none (the whole model compiles; forbidden instructions still fail)")  # fmt: skip
    qu.add_argument("--blocks", action="store_true",
                    help="run the model's residual blocks (convolutions, epilogues, residual add, ReLU) instead of its "
                    "contraction sites; default fidelity cycle-approx")  # fmt: skip
    qu.add_argument("--sites", type=_sites, default=3, metavar="N|all",
                    help="how many contraction sites (or --blocks: blocks) to run, or 'all' (every eligible site)")
    qu.add_argument("--seed", type=int, help="default: $MERLIN_EVAL_SEED, else a fresh seed")
    _simulator_options(qu, execution.DEFAULT_FIDELITY)
    qu.add_argument("--max-macs", type=int,
                    help=f"skip sites with more multiply-accumulates (default {SITE_MAX_MACS}; 0: no bound; "
                    "--blocks: no limit)")  # fmt: skip
    qu.add_argument("--timeout", type=float, default=600.0, help="seconds per compile and per engine run")
    qu.add_argument("--jobs", type=int, help=JOBS_HELP + "; --whole-phase: by default no more phases in flight than "
                    "the engine's run.concurrency")  # fmt: skip
    qu.add_argument("--isa", help="spike --isa (e.g. rv64gcv for vector code)")
    qu.add_argument(
        "--out", type=Path, help="where ELFs go (default: $MERLIN_LOOP_RUN_DIR/oot-run/..., else a temp dir)"
    )
    qu.add_argument("--baseline", type=Path, metavar="REPO[@REV]",
                    help="a second compiler run on the same sites (or phases) and operands: per-site cycles side by "
                    "side and a geomean speedup; a site it fails never fails the candidate")  # fmt: skip
    qu.add_argument("--baseline-from-env", action="store_true",
                    help="without --baseline, compare with $MERLIN_BASELINE (a seeded run's seed version), when set")
    qu.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    qu.add_argument("--sandbox", action="store_true", help="compile under codex sandbox ($MERLIN_LOOP_DENY hidden)")
    qu.add_argument("--keep", action="store_true",
                    help="keep every site's (or phase's) ELF, objects and harness (default: a passing one keeps its "
                    "records only, and no phase keeps capture.bin once its ELF holds the bytes)")  # fmt: skip
    qu.set_defaults(func=_qualify)
    si = commands.add_parser("sims", help="list each design's simulators per fidelity level: availability on this "
                             "host, pin state and the one a run would choose")  # fmt: skip
    si.add_argument("--target", action="append", default=[], help="a target's design (default: every design)")
    si.add_argument("--design", type=Path, action="append", default=[], help="a design directory (repeatable)")
    si.add_argument("--sims", type=Path, help="a sims/ directory")
    si.add_argument("--check", action="store_true", help="exit 1 when an available option differs from its pin "
                    "(a malformed declaration, e.g. a bad run.concurrency or run.cpus, always exits 1)")  # fmt: skip
    si.add_argument("--json", action="store_true", help="print the rows as JSON")
    si.add_argument("--repin", metavar="ENGINE", help="rewrite ENGINE's declaration from this host and print the diff")
    si.add_argument("--setup", action="store_true", help="point each design's variables at matching checkouts and "
                    "builds under $MERLIN_EXT_SEARCH, written to <design>/.env")  # fmt: skip
    si.add_argument("--dry-run", action="store_true", help="with --setup: print what would be written")
    si.add_argument("--clone", type=Path, metavar="DIR", help="with --setup: clone missing sources into DIR")
    si.set_defaults(func=_sims)
    _register_rtl_checks(commands)
    _register_offload(commands)
    from merlin.oot.grading import sections

    sections.register(commands)
    comp = commands.add_parser("compile", help="compile one program with a repository's driver and check its record")
    comp.add_argument("repo", type=Path)
    comp.add_argument("input", type=Path, help="a program in the repository's input format")
    comp.add_argument("--out", type=Path, required=True)
    comp.add_argument("--timeout", type=float, default=600.0)
    comp.add_argument("--sandbox", action="store_true", help="run the repository's code under codex sandbox")
    comp.add_argument("--context", type=Path, help="context.json emitted for this program by oot lower")
    comp.add_argument("--bundle", type=Path, help="the bundle the program came from (its recipe goes into {context})")
    comp.add_argument("--through", choices=("tile",), help="stop at the verified virtual tile stage")
    comp.set_defaults(func=_compile)
    new = commands.add_parser("new", help="create a repository in the merlin.oot layout")
    new.add_argument("dest", type=Path)
    new.add_argument("--target", required=True)
    new.add_argument("--flavor", choices=FLAVORS, required=True)
    new.add_argument("--levels", required=True,
                     help="levels from the input side down (e.g. tile,isa), or auto to use only generated levels")
    new.add_argument("--extends", type=Path, help="a base repository to inherit (copied to base/<target>-mlir, pinned)")
    new.add_argument("--base-commit", help="the base's commit, when it is not a git checkout")
    new.add_argument("--unit", help="the hardware unit the extension adds (default <target>_unit)")
    new.add_argument("--design", type=Path, help="generate the ISA and supported tile operations from these design views")
    new.add_argument("--specir-source", type=Path, help="trusted SpecIR checkout used to assemble --design")
    new.add_argument("--input", choices=INPUTS, default=PREPARED, help="what Merlin hands the compiler")
    new.set_defaults(func=_new)
    export = commands.add_parser("export", help="clone a run's compiler history (every round and version)")
    export.add_argument("run_dir", type=Path, help="an agent run directory, or a git directory")
    export.add_argument("dest", type=Path)
    export.set_defaults(func=_export)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m merlin.oot")
    register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
