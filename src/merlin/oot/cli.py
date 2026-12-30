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
from merlin.oot.repository.manifest import DEVICE_IMAGE, FLAVORS, INPUTS, OUTPUT, PREPARED, ManifestError, refusal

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


def _manifest_refusal(args, error: ManifestError) -> int:
    print(json.dumps(refusal(error), indent=None if args.verdict else 2))
    return 0 if args.verdict else 1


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
                          "programs": report.programs, "not_drawn": report.not_drawn}))  # fmt: skip
        return 0
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


def _artifacts(args) -> int:
    from merlin.contracts import load_design
    from merlin.oot.artifacts import export

    try:
        print(export(args.out, build=args.build, lower=args.lower, source=args.source, placed=args.placed,
                     design=load_design(args.design) if args.design else None, cca=args.cca, elf=args.elf,
                     lift=args.lift, numerical=args.numerical, timing=args.timing, reconciliation=args.reconciliation))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        print(f"artifacts: {error}", file=sys.stderr)
        return 1
    return 0


def _command_analysis(args, repo, options):
    import shutil
    from tempfile import TemporaryDirectory

    from merlin.common.digest import sha256_file
    from merlin.compiler.target.common.loops.scf_commands import read_schedules
    from merlin.tools.cca.declared import publish

    record = probe.compile(repo, args.input, args.out, through="commands", **options)
    commands = args.out / record["stages"][-1]["ir"]
    schedules = read_schedules(commands.read_text())
    whole = not args.cca_entry and (len(schedules) != 1 or any(s.window or s.offset is not None
                                                             for s in schedules.values()))
    if whole and args.cca_expert_catalog:
        raise ValueError("choose one dense routine with --cca-entry for expert comparison")
    # Keep expert material out of the candidate's working directory until it has exited.
    with TemporaryDirectory() as temp:
        if whole:
            from merlin.contracts import load_design
            from merlin.tools.cca import placed

            analysis = placed.publish(temp, args.input, [load_design(args.design)], commands=commands,
                                      target=args.design, facts=args.facts, probes=not args.no_probes)
        else:
            analysis = publish(temp, commands=commands, target=args.design, facts=args.facts,
                               entry=args.cca_entry or next(iter(schedules)), expert_catalog=args.cca_expert_catalog,
                               expert_id=args.cca_expert_id, probes=not args.no_probes)
        if args.with_cca:
            digest = analysis["commands_sha256"]
            record = probe.compile(repo, args.input, args.out, resume_commands=digest, **options)
            kept = [s for s in record["stages"] if s["level"] == "commands"]
            if len(kept) != 1 or sha256_file(args.out / kept[0]["ir"]) != digest:
                raise ValueError("resumed compilation changed the analyzed command schedule")
        shutil.copytree(temp, args.out / "cca")
    print(f"CCA          {args.out / 'cca/cca.mlir'}")
    return record


def _compile(args) -> int:
    analyze = args.through == "cca" or args.with_cca
    if args.with_cca and args.through:
        print("error: choose a stop point or --with-cca", file=sys.stderr)
        return 2
    if analyze and not args.design:
        print("error: CCA requires --design", file=sys.stderr)
        return 2
    if bool(args.cca_expert_catalog) != bool(args.cca_expert_id):
        print("error: supply both --cca-expert-catalog and --cca-expert-id", file=sys.stderr)
        return 2
    if (args.cca_expert_catalog or args.cca_entry or args.no_probes) and not analyze:
        print("error: CCA options require --through cca or --with-cca", file=sys.stderr)
        return 2
    if args.validate and (args.through or not all((args.design, args.facts, args.commands, args.lean_project))):
        print("error: --validate requires a full compile plus --design, --facts, --commands and --lean-project",
              file=sys.stderr)
        return 2
    try:
        repo = _repo(args)
        from merlin.contracts import load_design
        from merlin.oot.repository.manifest import PLACED_INPUTS, SHARED_COMMANDS, load

        manifest = load(repo)
        placed = args.input if manifest.input in PLACED_INPUTS else None
        options = dict(timeout_s=args.timeout, sandbox=args.sandbox, bundle=args.bundle, context=args.context,
                       design=args.design)
        if analyze and any(d.name == SHARED_COMMANDS for d in manifest.dialects):
            if not args.facts:
                raise ValueError("command CCA requires --facts")
            record = _command_analysis(args, repo, options)
        else:
            if analyze:
                from merlin.tools.cca.placed import publish

                if not placed or args.cca_entry or args.cca_expert_catalog:
                    raise ValueError("program CCA requires placed input and covers all dispatches without a catalog")
                publish(args.out / "cca", placed, [load_design(args.design)], probes=not args.no_probes)
                print(args.out / "cca/cca.mlir")
                if args.through == "cca":
                    if args.artifacts:
                        from merlin.oot.artifacts import export

                        print(export(args.artifacts, placed=placed, cca=args.out / "cca",
                                     source=args.source, lower=args.lower))
                    return 0
            record = probe.compile(repo, args.input, args.out, through=args.through, **options)
        if args.artifacts:
            from merlin.oot.artifacts import export

            print(export(args.artifacts, build=args.out, placed=placed, source=args.source, lower=args.lower,
                         cca=args.out / "cca" if analyze else None,
                         design=load_design(args.design) if "device_image" in record and args.design else None))
    except (RuntimeError, ManifestError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for stage in record["stages"]:
        print(f"{stage['level']:<12} {args.out / stage['ir']}")
    if refused := probe.left_out(args.out):
        print(f"compiled without what Merlin refused: {json.dumps(refused)}", file=sys.stderr)
    if args.validate:
        return _validate_translation(args, build=args.out, destination=args.out / "validated", candidate=repo)
    return 0


def _validate_translation(args, *, build=None, destination=None, candidate=None) -> int:
    from merlin.oot.repository.translation_validation import validate

    try:
        print(validate(args.design, args.facts, args.commands, args.input, build or args.build, destination or args.out,
                       lean_project=args.lean_project, lake=args.lake, candidate=candidate))
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f"translation validation: {error}", file=sys.stderr)
        return 1
    return 0


def _prove_raw_tile(args) -> int:
    from contextlib import nullcontext
    from shutil import copytree
    from tempfile import TemporaryDirectory, mkdtemp

    from xdsl.utils.exceptions import ParseError, VerifyException

    from merlin.common.digest import sha256_file
    from merlin.contracts import load_design
    from merlin.oot import designs
    from merlin.oot.grading.input import design_path
    from merlin.oot.repository.manifest import load
    from merlin.oot.repository.translation_validation import evaluator

    receipt = None
    check = "raw-tile-translation"
    try:
        repo = _repo(args)
        manifest = load(repo)
        target = manifest.target
        view = args.design or designs.directory(target)
        if view is None:
            raise ValueError(f"no design found for {target}")
        view = design_path(target, view)
        design = load_design(view)
        if design.name != target:
            raise ValueError("the selected design differs from the compiler target")
        verifier = evaluator(design, candidate=repo)
        check = getattr(verifier, "VERDICT_NAME", check)
        proof_input = getattr(verifier, "proof_input", None)
        if not callable(proof_input):
            raise ValueError(f"the {target} verifier does not declare a raw tile proof input")
        facts = args.facts or paths.env("MERLIN_RTL_FACTS")
        if not facts and (default_facts := getattr(verifier, "default_facts", None)) is not None:
            facts = default_facts()
        lean = args.lean_project or paths.env("MERLIN_LEAN_PROJECT")
        if not facts or not lean:
            raise ValueError("set MERLIN_RTL_FACTS and MERLIN_LEAN_PROJECT or pass --facts and --lean-project")
        facts = Path(facts)
        if facts.is_dir():
            facts /= "facts.json"
        commands = args.commands
        if commands is None:
            from merlin.contracts.isa.command_binding import binding_path

            commands = binding_path(view)
        if args.out is None:
            root = execution.default_out("translation-proof", 0)
            root.mkdir(parents=True, exist_ok=True)
            out = Path(mkdtemp(prefix="raw-tile-", dir=root))
        else:
            out = args.out.resolve()
            out.mkdir(parents=True, exist_ok=False)
        source = out / "interface.mlir"
        expected = proof_input(design, outlined=manifest.outlined_dispatches)
        source.write_text(expected)
        build = out / "compile"
        scratch = TemporaryDirectory(prefix="merlin-raw-tile-") if args.sandbox else nullcontext(str(out))
        with scratch as directory:
            work = Path(directory)
            compile_input, compiled = work / source.name, work / build.name
            if args.sandbox:
                compile_input.write_text(expected)
            probe.compile(repo, compile_input, compiled, timeout_s=args.timeout, sandbox=args.sandbox,
                          design=view, deny=(out,) if args.sandbox else (), scratch=work if args.sandbox else None)
            if compile_input.is_symlink() or compile_input.read_text() != expected:
                raise ValueError("the candidate modified its interface input")
            if args.sandbox:
                if compiled.is_symlink() or any(path.is_symlink() for path in compiled.rglob("*")):
                    raise ValueError("the proof requires regular compiler outputs")
                copytree(compiled, build)
        receipt = verifier.validate(view, facts, commands, source, build, out / "validated",
                                    lean_project=Path(lean), lake=args.lake or paths.env("MERLIN_LAKE") or "lake")
        detail = getattr(verifier, "VERDICT_SUCCESS", "The target verifier checked the raw tile compilation.")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, ParseError, VerifyException) as error:
        detail = str(error)
    passed = receipt is not None
    if args.verdict:
        artifacts = [{"path": str(receipt.resolve()), "sha256": sha256_file(receipt)}] if receipt else []
        print(json.dumps({"passed": passed, "summary": detail,
                          "checks": [{"name": check, "passed": passed, "detail": detail}],
                          "artifacts": artifacts}))
        return 0
    print(receipt if passed else detail, file=sys.stdout if passed else sys.stderr)
    return 0 if passed else 1


def _dispatch(args) -> int:
    from merlin.contracts import load_design
    from merlin.compiler.placement.experiment import DispatchRunner
    from merlin.oot.repository.dispatch_catalog import choices, publish, qualify_policy, read_catalog, replay, tune

    try:
        design = load_design(args.design)
        if (args.engine is not None or args.invocation is not None) and not args.rv64_runner:
            raise ValueError("--engine and --invocation require --rv64-runner")
        if args.discovery_only and not args.publish:
            raise ValueError("--discovery-only requires --publish")
        if args.policy and not (args.runner or args.rv64_runner):
            raise ValueError("--policy requires a measurement runner")
        if args.publish:
            directory, record = publish(args.publish, design, args.repo, catalog=args.catalog,
                                        limit=args.limit, elements=frozenset(args.element),
                                        verify_cpu=not args.discovery_only)
            report = {"catalog": str(directory / "catalog.json"), "validation": record["validation"],
                      "programs": record["programs"]}
        elif args.choice:
            if not args.program or not args.out:
                raise ValueError("replaying a dispatch choice requires --program and --out")
            report = replay(args.repo, args.catalog, design, args.program, args.choice, args.out, bundle=args.bundle)
        elif args.runner or args.rv64_runner:
            if not args.out or args.program:
                raise ValueError("tuning measures the complete catalog and requires --out")
            options = {"budget": args.budget, "repeats": args.repeats, "timeout": args.timeout}
            runner = (DispatchRunner.rv64(repository=args.repo, engine=args.engine, invocation=args.invocation, **options)
                      if args.rv64_runner else DispatchRunner(args.runner, **options))
            report = (qualify_policy(args.repo, args.catalog, design, args.out, runner, args.policy,
                                     bundle=args.bundle, min_speedup=args.min_speedup)
                      if args.policy else tune(args.repo, args.catalog, design, args.out, runner, bundle=args.bundle))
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
    return int(bool(args.policy and not report["passed"]))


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
                                  design=args.design, engine=args.engine, sims=args.sims, platform=platform,
                                  exact_float=args.exact_float, timeout_s=args.timeout)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


def _run(args) -> int:
    if args.confirm_engine and (len(args.repo) > 1 or any(grading_versions.is_revision(str(r)) for r in args.repo)
                                or args.escalate or args.baseline or args.baseline_from_env or args.unpinned):
        print("error: --confirm-engine requires one pinned candidate and no escalation", file=sys.stderr)
        return 2
    if len(args.repo) > 1 or any(grading_versions.is_revision(str(r)) for r in args.repo):
        if args.require_full_timing or args.require_candidate_timing:
            print("error: timing completeness options take a compiler directory and an optional baseline directory",
                  file=sys.stderr)
            return 2
        return _run_versions(args)
    options = dict(
        count=args.count, seed=probe.eval_seed(args.seed), families=_families(args), sandbox=args.sandbox,
        timeout_s=args.timeout, max_dim=args.max_dim, isa=args.isa, keep=args.keep, jobs=args.jobs, **_simulator(args),
    )  # fmt: skip
    report = None
    try:
        out = args.out or execution.default_out(args.engine or options["fidelity"], options["seed"])
        disk.check_free(out, what="merlin oot run", cap=disk.size(disk.GRADE_FLOOR))
        base = execution.baseline_repo(args.baseline, args.baseline_from_env)
        candidate = _repo(args).resolve()
        base = base.resolve() if base else None
        private = (out.resolve(),)
        opposed = base is not None and base != candidate
        if args.confirm_engine:
            options["confirm_engine"] = args.confirm_engine
        report = execution.run(candidate, out=out / "candidate" if base else out,
                               deny=private + ((base,) if opposed else ()), **options)
        baseline = None
        if base:
            baseline = execution.run(base, out=out / "baseline", deny=private + ((candidate,) if opposed else ()),
                                     **options)
        if args.escalate:  # programs the engine read no result for are judged on another fidelity
            again = {k: options[k] for k in ("count", "families", "max_dim", "sandbox", "timeout_s", "isa", "unpinned",
                                             "sims", "design", "jobs")}  # fmt: skip
            for repo, other, one in ((candidate, base, report), (base, candidate, baseline)):
                if one is not None:
                    execution.escalate(repo, one, fidelity=args.escalate,
                                       deny=private + ((other,) if opposed else ()), **again)
    except ManifestError as exc:
        if base is not None and base != candidate and report is not None:
            print(f"error: baseline {exc}", file=sys.stderr)
            return 2
        return _manifest_refusal(args, exc)
    except (execution.ToolsMissing, disk.DiskFull, ValueError) as exc:
        if args.verdict:  # a host without the engine (or without disk) is a grader error, not a failing compiler
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise
    result = execution.verdict(report, baseline, require_full_timing=args.require_full_timing,
                               require_candidate_timing=args.require_candidate_timing)
    if "metrics" in result:
        from merlin.oot.grading.measurement import FIRST_PROTOCOL

        result["metrics"]["invocation_protocol"] = FIRST_PROTOCOL
    if args.min_speedup is not None:
        result = min_speedup(result, args.min_speedup, baseline is not None)
    if args.verdict:
        print(json.dumps(result))
        return 0
    print(json.dumps({**result, "report": report.to_dict()}, indent=2))
    return 0 if result["passed"] else 1


def _grade_panel(args) -> int:
    from merlin.oot.grading import panel

    try:
        variable = args.panel_env or panel.PANEL_ENV[args.kind]
        source = args.panel or paths.env(variable)
        if not source:
            raise ValueError(f"set {variable} to the prepared {args.kind} panel")
        dense_variable = args.dense_env or panel.DENSE_ENV
        dense = paths.env(dense_variable) if args.kind == "dense" else None
        if args.kind == "dense" and not dense:
            raise ValueError(f"set {dense_variable} to the prepared dense bundle")
        captures = (args.captures or paths.env(panel.CAPTURES_ENV)) if args.kind == "historical" else None
        receipt = args.qualified_baseline
        if args.qualified_baseline_env:
            value = paths.env(args.qualified_baseline_env)
            if not value:
                raise ValueError(f"set {args.qualified_baseline_env} to a qualified timing baseline")
            receipt = Path(value)
        if args.kind == "historical" and not captures:
            raise ValueError("set MERLIN_HISTORICAL_CAPTURES or pass --captures")
        label = args.kind
        if getattr(args, "development_case", False):
            if args.kind != "performance" or args.development_family or len(args.case or ()) != 1:
                raise ValueError("a development case requires one public performance witness")
            source = Path(source).parent
            args.witness = True
        if args.kind == "performance":
            panel.validate_family(Path(source).parent if args.development_family else Path(source), args.family)
            if args.catalog_baseline:
                if args.development_family:
                    raise ValueError("catalog baselines require the evaluation panel")
                receipt = panel.catalog_baseline(Path(source), args.family)
            label = f"{label}-{args.family}"
        elif args.family is not None or args.catalog_baseline:
            raise ValueError("--family requires --kind performance")
        historical = args.historical_reference or (paths.env(args.historical_reference_env) if args.historical_reference_env else None)
        if args.historical_reference_env and not historical:
            raise ValueError(f"set {args.historical_reference_env} to a frozen historical reference")
        result = panel.grade(_repo(args), Path(source), args.kind, args.out or execution.default_out(label, 0),
                             dense=Path(dense) if dense else None,
                             captures=Path(captures) if captures else None, main_only=args.main_only,
                             baseline=execution.baseline_repo(args.baseline, args.baseline_from_env),
                             names=args.case, fidelity=args.fidelity or "cycle-approx",
                             timeout_s=args.timeout, jobs=args.jobs, design=args.design,
                             reuse_baseline=args.reuse_baseline, paired=args.paired, family=args.family,
                             require_reusable_plan=args.require_reusable_plan,
                             require_weight_reuse=args.require_weight_reuse,
                             require_dispatch=args.require_dispatch, min_case_speedup=args.min_case_speedup,
                             baseline_timing_domain=args.baseline_timing_domain, baseline_receipt=receipt,
                             qualify_baseline=args.qualify_baseline, witness=args.witness,
                             development_family=args.development_family,
                             runtime_evidence=args.runtime_evidence, precheck=args.precheck,
                             transfer_probes_only=args.transfer_probes,
                             keep_artifacts=args.keep_artifacts,
                             word_poison=args.word_poison,
                             all_functional=args.all_functional, invocation=args.invocation,
                             verify_command_schedule=args.verify_command_schedule,
                             prove=args.prove,
                             historical_reference=Path(historical) if historical else None)
    except (OSError, ValueError, KeyError, execution.ToolsMissing) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=None if args.verdict else 2))
    return 0 if args.verdict or result["passed"] else 1


def _historical_series(args) -> int:
    from merlin.oot.grading import historical_series

    try:
        historical_series.compare(args.catalog, args.figure_data, args.out, coverage=args.coverage, firesim=args.firesim,
                              libraries=args.libraries, references=args.reference)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(args.out / "comparison.json")
    return 0


def _historical_libraries(args) -> int:
    from merlin.oot.grading import historical_libraries

    try:
        historical_libraries.replay(args.archive, args.panel, args.captures, args.out, names=args.case,
                               jobs=args.jobs, timeout=args.timeout)
    except (OSError, ValueError, KeyError, execution.ToolsMissing) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(args.out / "libraries.json")
    return 0


def _grade_session(args) -> int:
    from merlin.oot.grading import session

    try:
        private = paths.env(session.ENV)
        if not private:
            raise ValueError(f"missing private evaluator directory ${session.ENV}")
        result = session.grade(_repo(args), Path(private), out=args.out, timeout_s=args.timeout,
                               link_only=args.link_only)
    except (OSError, ValueError, KeyError, execution.ToolsMissing, grading_versions.VersionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=None if args.verdict else 2))
    return 0 if args.verdict or result["passed"] else 1


def _frozen_fpga(args) -> int:
    from merlin.oot.grading.frozen import evaluate

    try:
        report = evaluate(args.out, run=args.run, design=args.design, coverage=args.coverage,
                          catalog=args.catalog, reference=args.reference, libraries=args.libraries, execute=args.execute)
    except (OSError, ValueError, KeyError, execution.ToolsMissing, versions.VersionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{report['commit'][:12]}  FPGA measurements {report['timed']}/{report['total']}  {args.out / 'status.json'}")
    return int(args.execute and not report["complete"])


def _grade_images(args) -> int:
    from merlin.oot.grading import image_panel

    def evaluator_path(name):
        value = getattr(args, name) or paths.env(getattr(args, f"{name}_env"))
        if not value:
            raise ValueError(f"set {getattr(args, f'{name}_env')} or pass --{name}")
        return Path(value)

    try:
        baseline = args.baseline or (paths.env(args.baseline_env) if args.baseline_env else None)
        if args.baseline_env and not baseline:
            raise ValueError(f"set {args.baseline_env} to a checked baseline receipt")
        mode = "interlocked" if args.interlocked else "strict"
        tier = "speed" if baseline else "correctness"
        out = args.out or execution.default_out(f"device-images-{mode}-{tier}", 0) / "panel"
        result = image_panel.grade(_repo(args), evaluator_path("panel"), args.design, evaluator_path("checker"),
                                   evaluator_path("runner"), out,
                                   baseline=baseline, interlocked=args.interlocked, timeout=args.timeout)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=None if args.verdict else 2))
    return 0 if args.verdict or result["passed"] else 1


def _prepare_image_panel(args) -> int:
    from merlin.oot.grading.image_panel import create_panel

    try:
        create_panel(args.design, args.runner, args.case, args.out)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(args.out)
    return 0


def _grade_rv64_panel(args) -> int:
    from merlin.oot.engines import ToolsMissing
    from merlin.oot.grading import rv64_panel

    try:
        panel = args.panel or paths.env(args.panel_env)
        sims = args.sims or paths.env(args.sims_env)
        if not panel or not sims:
            raise ValueError(f"set {args.panel_env} and {args.sims_env} to the prepared inputs")
        baseline = args.baseline or (paths.env(args.baseline_env) if args.baseline_env else None)
        if args.baseline_env and not baseline:
            raise ValueError(f"set {args.baseline_env} to a checked baseline receipt")
        label = "speed" if baseline else "correctness"
        out = args.out or execution.default_out(f"{args.panel_env.lower()}-{label}", 0) / "panel"
        result = rv64_panel.grade(_repo(args), Path(panel), Path(sims), out, design=args.design,
                                 baseline=baseline, timeout=args.timeout)
    except (OSError, ValueError, KeyError, ToolsMissing) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=None if args.verdict else 2))
    return 0 if args.verdict or result["passed"] else 1


def _prepare_rv64_panel(args) -> int:
    from merlin.oot.grading.rv64_panel import create_panel

    try:
        create_panel(args.design, args.case, args.out)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(args.out)
    return 0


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
    if args.placement_evidence and (not args.whole_phase or args.compile_only):
        print("error: --placement-evidence requires whole-phase execution", file=sys.stderr)
        return 2
    if args.paired and (not args.whole_phase or args.compile_only or len(args.repo) > 1):
        print("error: --paired requires whole-phase execution of one candidate and a baseline", file=sys.stderr)
        return 2
    fixed = args.qualified_baseline_env or args.qualify_baseline
    if fixed and (not (args.whole_phase or args.blocks) or args.paired or args.compile_only or len(args.repo) > 1):
        print("error: qualified model timing requires one compiler and whole-phase or block execution", file=sys.stderr)
        return 2
    several = len(args.repo) > 1 or any(grading_versions.is_revision(str(r)) for r in args.repo) and not args.paired
    try:
        base = execution.baseline_repo(args.baseline, args.baseline_from_env)
        if args.invocation and (not (args.whole_phase or args.blocks) or several or args.compile_only or args.paired):
            raise ValueError("--invocation requires --whole-phase or --blocks without --paired or --compile-only")
        if fixed and several:
            raise ValueError("qualified phase timing takes one compiler directory")
        receipt = None
        if args.qualified_baseline_env:
            receipt = paths.env(args.qualified_baseline_env)
            if not receipt:
                raise ValueError(f"set {args.qualified_baseline_env} to a qualified phase baseline")
        options = dict(program=args.program, sandbox=args.sandbox, out=args.out, timeout_s=args.timeout,
                       isa=args.isa, keep=args.keep, jobs=args.jobs, **_simulator(args))  # fmt: skip
        if args.runtime_evidence and not (args.whole_phase or args.blocks):
            raise ValueError("--runtime-evidence requires --whole-phase or --blocks")
        if args.limit_host_work and not args.whole_phase:
            raise ValueError("--limit-host-work requires --whole-phase")
        if args.limit_code_growth and (several or not args.whole_phase):
            raise ValueError("--limit-code-growth requires --whole-phase and one compiler directory")
        if args.exact_float and not args.whole_phase:
            raise ValueError("--exact-float requires --whole-phase")
        if args.whole_phase:
            if not (args.fidelity or args.engine):  # a whole phase is graded on RTL unless told otherwise; a
                # compile-only check executes nothing, so any engine of the target will do for its link
                options["fidelity"] = "functional" if args.compile_only else "cycle-approx" if fixed or args.invocation else "cycle-accurate"
            options["compile_only"] = args.compile_only
            options["placement_evidence"] = args.placement_evidence
            options["runtime_evidence"] = args.runtime_evidence
            options["paired"] = args.paired
            options["limit_host_work"] = args.limit_host_work
            options["exact_float"] = args.exact_float
            options["max_work"] = args.max_macs
            if args.paired and not (args.fidelity or args.engine):
                options["fidelity"] = "cycle-approx"
            if args.out:
                disk.check_free(args.out, what="whole-phase qualification", cap=disk.size(disk.GRADE_FLOOR))
        else:
            max_macs = SITE_MAX_MACS if args.max_macs is None else args.max_macs
            options |= dict(count=args.sites, seed=args.seed, max_macs=max_macs)
        if args.blocks:
            if several or args.whole_phase:
                raise ValueError("--blocks accepts a compiler directory and an optional baseline directory")
            from merlin.oot.grading.blocks import qualify_blocks

            if not (args.fidelity or args.engine):
                options["fidelity"] = "cycle-approx"
            options.pop("keep")
            options["max_macs"] = args.max_macs
            options["baseline"] = base
            options.update(baseline_receipt=receipt, qualify_baseline=args.qualify_baseline,
                           runtime_evidence=args.runtime_evidence)
            result = qualify_blocks(_repo(args), Path(bundle).resolve(), invocation=args.invocation, **options)
        elif several:  # every version on the same sites (or phases); the baseline, if any, is graded first
            specs = [*([str(base)] if base is not None else []), *(str(r) for r in args.repo)]
            grading = (phase.grade if args.whole_phase else qualify.grade)(specs, Path(bundle).resolve(), **options)
            result = grading.verdict()
            if not args.verdict:
                result = {**result, "grading": grading.to_dict()}
        elif args.whole_phase:
            result = phase.qualify_phase(_repo(args), Path(bundle).resolve(), baseline=base, invocation=args.invocation,
                                         baseline_receipt=receipt, qualify_baseline=args.qualify_baseline,
                                         limit_code_growth=args.limit_code_growth, **options)
        else:
            result = qualify.qualify(_repo(args), Path(bundle).resolve(), baseline=base, **options)
    except (execution.ToolsMissing, disk.DiskFull, grading_versions.VersionError, OSError, ValueError) as exc:
        if args.verdict:  # no engine or no bundle on this host is a grader error, not a failing compiler
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise
    print(json.dumps(result) if args.verdict else json.dumps(result, indent=2))
    return 0 if args.verdict or result["passed"] else 1


def _check_operators(args) -> int:
    from merlin.oot.grading import operators

    device = args.device and args.device.read_text().split()
    result = operators.check_operators(args.repo.resolve(), args.derived, args.core, args.out, device=device,
                                       design=args.design, sims=args.sims, unpinned=args.unpinned, sandbox=args.sandbox,
                                       jobs=args.jobs, timeout_s=args.timeout)
    print(operators.table(result))
    return 0 if result["passed"] else 1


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
            if "profile" in r:
                print(f"    profile with merlin oot profile --target {r['target']} --engine {r['engine']}")
            if r["bindings"]:
                print("    from: " + ", ".join(f"{k} ({v})" for k, v in r["bindings"].items()))
            if r["limits"]["concurrency"] or r["limits"]["cpus"] > 1:
                cap = r["limits"]["concurrency"]
                print(f"    runs: {f'at most {cap} at once on this host' if cap else 'no cap'}, "
                      f"{r['limits']['cpus']} CPU slot(s) each")  # fmt: skip
        for name in empty:
            print(f"{name:<12} no simulator declared (see examples/designs/{name}/README.md)")
    bad = [r for r in rows if r["available"] and r["pin"] == "mismatch"]
    return 1 if args.check and bad else 0


def _spec_test(args) -> int:
    """``merlin oot spec-test``: does the hardware do what the spec says each command does?"""
    from merlin.oot import spec_test
    from merlin.oot.grading import command_checks

    design = command_checks.load(args.target)
    if design is None:
        print(f"error: {args.target} has no design spec", file=sys.stderr)
        return 2
    options = dict(seed=args.seed, each=args.count, fidelity=args.fidelity, engine=args.engine,
                   timeout_s=args.timeout, perturb_unused=not args.zero_unused)
    try:
        results = spec_test.run(design, args.target, args.out / "spec", only=args.only, wait=not args.no_wait, **options)
        right = results and all(result.passed for result in results)
        changed = spec_test.alterations(design, args.target, args.out / "altered", **options) if args.alter and right else []
    except execution.ToolsMissing as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not results:
        print("no command programs matched the selection", file=sys.stderr)
        return 1
    print("\n".join(spec_test.report(results)))
    for outcome in ("also right", "no difference", "noticed") if changed else ():
        facts = [what for what, found in changed if found == outcome]
        print(f"{len(facts)} changed facts: {outcome}", *([] if outcome == "noticed" else facts), sep="\n  ")
    return 0 if right else 1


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
    traces the commands ``forward()`` issues on Spike and checks them against the design's ``spec/``.
    The verdict has ``"advisory": true``, one check per
    program and rule (``<program>/<rule>``, details with expected, got and a fix hint), and no golden
    values. No toolchain or Spike, or a target without a spec, is a grader error (exit 2).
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
            design=args.design, passes=args.passes or "pass_results" in gate,
        )  # fmt: skip
    except ManifestError as exc:
        return _manifest_refusal(args, exc)
    except execution.ToolsMissing as exc:  # SpecMissing included: no spec is a grader error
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
    rc.add_argument("--design", type=Path, help="the design whose spec describes the commands "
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
    rc.add_argument("--passes", action="store_true", help="also build each program with and without every pass, and "
                    "compare what the commands compute (rule pass_results)")  # fmt: skip
    rc.add_argument("--gate", metavar="RULE,...", help="rules whose findings fail the tier (e.g. "
                    "fence_before_return,output_store_coverage); the others stay advisory")  # fmt: skip
    rc.add_argument("--verdict", action="store_true", help="print an advisory grading verdict (JSON)")
    rc.add_argument("--sandbox", action="store_true", help="compile under bubblewrap ($MERLIN_LOOP_DENY hidden)")
    rc.set_defaults(func=_rtl_checks)


# ---- offload: the products run on the accelerator (merlin.oot.grading.offload) --------------------------


def _offload(args) -> int:
    """``merlin oot offload``: check that fresh programs compute on the accelerator, not the host core.

    Require correct output and product dataflow on pinned Annotated Spike. Independently
    skip all commands and count matches only at mathematically observable positions.
    """
    from merlin.oot.grading import offload

    try:
        report = offload.offload(
            _repo(args), count=args.count, seed=probe.eval_seed(args.seed), families=_families(args),
            sandbox=args.sandbox, out=args.out, timeout_s=args.timeout, max_dim=args.max_dim, isa=args.isa,
            max_host_fraction=args.max_host_fraction,
        )  # fmt: skip
    except ManifestError as exc:
        return _manifest_refusal(args, exc)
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
                    help="fail a program when this fraction of observable outputs is right without the accelerator")
    of.add_argument("--out", type=Path, help="where programs go (default: $MERLIN_LOOP_RUN_DIR/oot-run/..., "
                    "else a temp dir)")  # fmt: skip
    of.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    of.add_argument("--sandbox", action="store_true", help="compile under bubblewrap ($MERLIN_LOOP_DENY hidden)")
    of.set_defaults(func=_offload)


def _new(args) -> int:
    levels = None if args.levels == "auto" else [x for x in args.levels.split(",") if x]
    try:
        files = scaffold.create(
            args.dest, target=args.target, flavor=args.flavor, levels=levels,
            base=args.extends, base_commit=args.base_commit, unit=args.unit, design=args.design,
            input=args.input,
            accepts=tuple(args.accepts),
            author_lowering=args.author_lowering, outlined_dispatches=args.outlined_dispatches,
            split_pipeline=args.split_pipeline, output=args.output, library_passes=True,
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
        record = lower(_repo(args), args.bundle, [load_design(d) for d in designs], args.out, check_level=args.check,
                       keep_stages=args.keep_stages)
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


def _index_study_tests(args) -> int:
    from merlin.oot.repository.study_tests import publish_study_tests

    try:
        if not (args.functional or args.performance or args.proof or args.native):
            raise ValueError("provide a functional gate, performance gate, proof or native receipt")
        print(publish_study_tests(args.repo, functional=args.functional, performance=args.performance,
                                  proofs=args.proof, native=args.native))
        return 0
    except (OSError, ValueError) as error:
        print(f"study tests: {error}", file=sys.stderr)
        return 2


def register(commands) -> None:
    index = commands.add_parser("index-preparation", help="publish an artifact tree in each prepared OOT repository")
    index.add_argument("run_dir", type=Path, help="prep run containing experiment-inputs.json")
    index.add_argument("--config", type=Path, help="study preparation.json pinned by the handoff")
    index.add_argument("--quantization", type=Path, help="saved Notebook 01a artifact directory")
    index.add_argument("--cca", type=Path, help="saved Notebook 07 artifact directory with the upstream batch")
    index.set_defaults(func=_index_preparation)
    gates = commands.add_parser("index-study-tests", help="publish experiment gate indexes in a generated OOT repository")
    gates.add_argument("repo", type=Path)
    gates.add_argument("--functional", type=Path)
    gates.add_argument("--performance", type=Path)
    gates.add_argument("--proof", type=Path, action="append", default=[])
    gates.add_argument("--native", nargs=2, metavar=("SCOPE", "RECEIPT"), action="append", default=[])
    gates.set_defaults(func=_index_study_tests)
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
    lo = commands.add_parser("lower", help="lower and admit a bundle in the repository's placed input format")
    lo.add_argument("repo", type=Path, nargs="?")
    lo.add_argument("--bundle", type=Path, required=True, help="an m2m.bundle directory")
    lo.add_argument("--design", type=Path, action="append",
                    help="a unit's design (repeatable; default $MERLIN_OOT_DESIGN)")
    lo.add_argument("--out", type=Path, required=True)
    lo.add_argument("--keep-stages", action="store_true", help="retain normalized, global and dispatch MLIR")
    lo.add_argument("--check", choices=("final", "each", "none"), default="final",
                    help="the bit-exact check against the prepared program")
    lo.set_defaults(func=_lower)
    dispatch = commands.add_parser("dispatch", help="publish, inspect, or replay a checked OOT dispatch catalog")
    dispatch.add_argument("repo", type=Path)
    dispatch.add_argument("catalog", help="name under the repository's experiment/dispatch directory")
    dispatch.add_argument("--design", type=Path, required=True)
    action = dispatch.add_mutually_exclusive_group()
    action.add_argument("--publish", type=Path, metavar="BUNDLE", help="prepare the catalog for this capture")
    action.add_argument("--choice", action="append",
                        help="replay a cover, region or residency ID, repeat to compose choices")
    action.add_argument("--runner", type=Path, help="measure and confirm choices using a dispatch runner")
    action.add_argument("--rv64-runner", action="store_true", help="measure choices with the built-in RV64 runner")
    dispatch.add_argument("--engine", help="simulator for the built-in RV64 runner")
    dispatch.add_argument("--invocation", choices=("first", "warm"),
                          help="measure the first call or the call after one complete warmup")
    dispatch.add_argument("--policy", type=Path, help="qualify a reusable compiler plan against the catalog baseline")
    dispatch.add_argument("--min-speedup", type=float, default=1.0, help="policy qualification floor per changed program")
    action.add_argument("--admission", action="store_true", help="report ATen lineage and conditional precision options")
    dispatch.add_argument("--program", help="select a program from the catalog")
    dispatch.add_argument("--out", type=Path, help="output directory for replay")
    dispatch.add_argument("--bundle", type=Path, help="locate a moved input bundle by its pinned hash")
    dispatch.add_argument("--limit", type=int, default=64, help="cover limit per component when publishing")
    dispatch.add_argument("--discovery-only", action="store_true",
                          help="verify the interface without interpreting the baseline on CPU")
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
    verify.add_argument("--sims", type=Path, help="simulator declarations for RV64 verification")
    verify.add_argument("--exact-float", action="store_true", help="compare floating point bytes exactly in RV64 mode")
    verify.add_argument("--arc", type=Path, help="the design's Arc model for image verification")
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
        help="run the repository's code under bubblewrap ($MERLIN_LOOP_DENY hidden)",
    )
    pr.set_defaults(func=_probe)
    ex = commands.add_parser("run", help="compile unseen programs, run them on a simulator and check every output")
    ex.add_argument("repo", type=Path, nargs="*", metavar="REPO[@REV]",
                    help="the compiler (default: $MERLIN_LOOP_WORKSPACE); several, or PATH@REV git revisions, are "
                    "graded together on the same programs and compared with the first")  # fmt: skip
    _simulator_options(ex, "cycle-approx")
    ex.add_argument("--confirm-engine", help="require the same passing ELF to pass on a named RTL engine")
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
        help="without --baseline, compare with $MERLIN_BASELINE (the compiler version a run started from), when it is set",
    )
    ex.add_argument("--escalate", choices=FIDELITIES, metavar="LEVEL", help="run a program the engine gave no result "
                    "for (a trap, crash or hang) again at LEVEL: it is judged there and left out of the speedup")  # fmt: skip
    ex.add_argument("--min-speedup", type=float, metavar="X", help="with a baseline: also fail unless the geomean "
                    "speedup over it is at least X (a confirm tier: is it faster on this engine?)")  # fmt: skip
    timing = ex.add_mutually_exclusive_group()
    timing.add_argument("--require-full-timing", action="store_true",
                        help="require cycles for every case and for its baseline when one is provided")
    timing.add_argument("--require-candidate-timing", action="store_true",
                        help="require candidate cycles for every case and compare speed on the timed baseline cases")
    ex.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    ex.add_argument("--sandbox", action="store_true", help="compile under bubblewrap ($MERLIN_LOOP_DENY hidden)")
    ex.add_argument("--keep", action="store_true",
                    help="keep every program's ELF, objects and harness (default: passing programs keep only records)")
    ex.set_defaults(func=_run)
    fixed = commands.add_parser("grade-panel", help="compile and execute a prepared fixed test panel")
    fixed.add_argument("repo", type=Path, nargs="?")
    fixed.add_argument("--kind", choices=("functional", "dense", "historical", "performance"), required=True)
    fixed.add_argument("--family", help="select a family from a prepared performance panel")
    fixed.add_argument("--require-reusable-plan", action="store_true",
                       help="refuse per-input fusion selections in the compiler being graded")
    fixed.add_argument("--require-weight-reuse", action="store_true",
                       help="verify weight-load reduction for a shared-projection speedup")
    fixed.add_argument("--require-dispatch",
                       choices=("direct_convolution", "biased_direct_convolution", "scaled", "shared", "shared_scaled"),
                       help="require verified lowering and device commands for this dispatch on every case")
    fixed.add_argument("--runtime-evidence", action="store_true",
                       help="establish device compute from the executed ELF instead of a placement receipt")
    fixed.add_argument("--verify-command-schedule", action="store_true",
                       help="match the checked commands stage against executed instructions and operands")
    fixed.add_argument("--prove", action="store_true",
                       help="pass a case only when its binary is proved to compute what its source says, for every input")
    fixed.add_argument("--keep-artifacts", action="store_true", help="retain compiled IR and executables for inspection")
    fixed.add_argument("--word-poison", action="store_true",
                       help="initialize captured outputs and compare exact results with RV64 word copies")
    fixed.add_argument("--min-case-speedup", type=float,
                       help="require this paired speedup on every case")
    fixed.add_argument("--baseline-timing-domain", action="store_true",
                       help="score only on cases the pinned baseline timing model supports; check all outputs")
    fixed.add_argument("--panel", type=Path)
    fixed.add_argument("--panel-env")
    fixed.add_argument("--dense-env", help="environment variable naming the dense panel's input bundle")
    fixed.add_argument("--captures", type=Path, help="checked PyTorch replay directory for the historical panel")
    fixed.add_argument("--main-only", action="store_true", help="use the 16 main workloads")
    fixed.add_argument("--all-functional", action="store_true", help="grade every case in the functional gate inventory")
    fixed.add_argument("--case", action="append", help="restrict to selected case IDs for a smoke run")
    fixed.add_argument("--development-case", action="store_true", help="check one public family witness")
    fixed.add_argument("--development-family", action="store_true",
                       help="check every public witness of one family without a timing baseline")
    fixed.add_argument("--witness", action="store_true", help="qualify one public timing witness before measuring cycles")
    fixed.add_argument("--transfer-probes", action="store_true",
                       help="check executed transfers on dense shapes crossing the spec's DMA row limit")
    fixed.add_argument("--precheck", action="store_true", help="check executed compute in the annotated timing window")
    fixed.add_argument("--design", type=Path)
    fixed.add_argument("--fidelity", choices=("functional", "cycle-approx"))
    fixed.add_argument("--timeout", type=float, default=300)
    fixed.add_argument("--jobs", type=int)
    fixed.add_argument("--out", type=Path)
    fixed.add_argument("--invocation", choices=("first", "warm"),
                       help="time the first call or execute one complete warm-up before measurement")
    fixed.add_argument("--baseline", type=Path)
    fixed.add_argument("--baseline-from-env", action="store_true")
    qualified = fixed.add_mutually_exclusive_group()
    qualified.add_argument("--catalog-baseline", action="store_true", help="use the family baseline beside panel.json")
    qualified.add_argument("--qualified-baseline", type=Path, help="fixed timing baseline checked before launch")
    qualified.add_argument("--qualified-baseline-env", help="environment variable naming a fixed timing baseline")
    qualified.add_argument("--qualify-baseline", action="store_true",
                           help="measure and publish a reference for an entire performance family")
    fixed.add_argument("--reuse-baseline", action="store_true",
                       help="reuse a checked development baseline with the same compiler, inputs and engine")
    fixed.add_argument("--paired", action="store_true", help="measure the frozen historical cases on Annotated Spike")
    historical = fixed.add_mutually_exclusive_group()
    historical.add_argument("--historical-reference", type=Path, help="complete timing receipt for the historical roster")
    historical.add_argument("--historical-reference-env", help="environment variable naming a historical timing receipt")
    fixed.add_argument("--verdict", action="store_true")
    fixed.set_defaults(func=_grade_panel)
    figures = commands.add_parser("historical-series", help="export historical figure data with a frozen compiler")
    figures.add_argument("--catalog", type=Path, required=True, help="the frozen historical cases.json")
    figures.add_argument("--figure-data", type=Path, required=True, help="the archived series notes directory")
    figures.add_argument("--coverage", type=Path, help="historical-coverage.json from the frozen compiler")
    figures.add_argument("--firesim", type=Path, help="frozen-fpga directory with its reviewed plan and raw measurement logs")
    figures.add_argument("--libraries", type=Path, help="pinned same-engine libraries.json from historical-libraries")
    figures.add_argument("--reference", action="append", default=[], type=Path,
                         help="compare all cases with a pinned historical-reference.json, repeat for each compiler")
    figures.add_argument("--out", type=Path, required=True)
    figures.set_defaults(func=_historical_series)
    libraries = commands.add_parser("historical-libraries", help="replay the original libraries on Annotated Spike")
    libraries.add_argument("--archive", type=Path, required=True, help="restored frozen kernel evaluation directory")
    libraries.add_argument("--panel", type=Path, required=True, help="frozen historical catalog and fixture directory")
    libraries.add_argument("--captures", type=Path, required=True, help="checked PyTorch replay directory")
    libraries.add_argument("--case", action="append", help="restrict replay to selected case IDs")
    libraries.add_argument("--jobs", type=int)
    libraries.add_argument("--timeout", type=float, default=900)
    libraries.add_argument("--out", type=Path, required=True)
    libraries.set_defaults(func=_historical_libraries)
    session = commands.add_parser("grade-session", help="check one complete session in the frozen evaluator")
    session.add_argument("repo", type=Path, nargs="?")
    session.add_argument("--out", type=Path)
    session.add_argument("--timeout", type=float, default=18000)
    session.add_argument("--link-only", action="store_true",
                         help="stage the self-checking ELF for FPGA, without awarding a numerical pass")
    session.add_argument("--verdict", action="store_true")
    session.set_defaults(func=_grade_session)
    frozen = commands.add_parser("frozen-fpga", help="verify a promoted compiler and plan its final FireSim measurements")
    frozen.add_argument("run", type=Path, help="finished repeat containing stages.json, oot.git and final/")
    frozen.add_argument("--design", required=True, type=Path, help="frozen design directory containing spec/ and sims/")
    frozen.add_argument("--coverage", type=Path, help="complete historical-coverage.json from this compiler")
    frozen.add_argument("--catalog", type=Path, help="pinned cases.json")
    frozen.add_argument("--reference", type=Path, help="matched historical reference with archived FPGA cycles")
    frozen.add_argument("--libraries", type=Path, help="add both matching stock controls from historical-libraries")
    frozen.add_argument("--out", type=Path, required=True)
    frozen.add_argument("--execute", action="store_true", help="submit pending jobs for a previously verified plan")
    frozen.set_defaults(func=_frozen_fpga)
    images = commands.add_parser("grade-images", help="compile device images and check them on reference cases kept from the compiler author")
    images.add_argument("repo", type=Path, nargs="?")
    images.add_argument("--design", type=Path, required=True)
    for name in ("panel", "checker", "runner", "baseline"):
        images.add_argument(f"--{name}", type=Path)
        default = f"MERLIN_IMAGE_{name.upper()}" if name != "baseline" else None
        images.add_argument(f"--{name}-env", default=default)
    images.add_argument("--out", type=Path)
    images.add_argument("--interlocked", action="store_true", help="use the model's interlocked execution mode")
    images.add_argument("--timeout", type=float, default=120)
    images.add_argument("--verdict", action="store_true")
    images.set_defaults(func=_grade_images)
    image_panel = commands.add_parser("prepare-image-panel", help="pin checked interfaces for device image grading")
    image_panel.add_argument("--design", type=Path, required=True)
    image_panel.add_argument("--runner", type=Path, required=True)
    image_panel.add_argument("--case", nargs=4, metavar=("NAME", "INTERFACE", "BUNDLE", "PROGRAM"),
                             action="append", required=True)
    image_panel.add_argument("--out", type=Path, required=True)
    image_panel.set_defaults(func=_prepare_image_panel)
    rv64_panel = commands.add_parser("grade-rv64-panel", help="check captured programs on their pinned RV64 profiles")
    rv64_panel.add_argument("repo", type=Path, nargs="?")
    rv64_panel.add_argument("--design", type=Path, required=True)
    rv64_panel.add_argument("--panel", type=Path)
    rv64_panel.add_argument("--panel-env", default="MERLIN_RV64_PANEL")
    rv64_panel.add_argument("--sims", type=Path)
    rv64_panel.add_argument("--sims-env", default="MERLIN_RV64_SIMS")
    rv64_panel.add_argument("--baseline", type=Path)
    rv64_panel.add_argument("--baseline-env")
    rv64_panel.add_argument("--timeout", type=float, default=120)
    rv64_panel.add_argument("--out", type=Path)
    rv64_panel.add_argument("--verdict", action="store_true")
    rv64_panel.set_defaults(func=_grade_rv64_panel)
    rv64_inputs = commands.add_parser("prepare-rv64-panel", help="pin checked interfaces and RV64 engine selections")
    rv64_inputs.add_argument("--design", type=Path, required=True)
    rv64_inputs.add_argument("--case", nargs=5, metavar=("NAME", "INTERFACE", "BUNDLE", "PROGRAM", "ENGINE"),
                             action="append", required=True)
    rv64_inputs.add_argument("--out", type=Path, required=True)
    rv64_inputs.set_defaults(func=_prepare_rv64_panel)
    qu = commands.add_parser("qualify", help="compile and run a model's own contraction sites, checked per site")
    qu.add_argument("repo", type=Path, nargs="*", metavar="REPO[@REV]",
                    help="the compiler (default: $MERLIN_LOOP_WORKSPACE); several, or PATH@REV revisions, are "
                    "graded together on the same sites (or phases) and compared with the first")  # fmt: skip
    qu.add_argument("--bundle", type=Path,
                    help="an m2m.bundle directory (default: $MERLIN_QUALIFY_BUNDLE, environment or .env)")
    qu.add_argument("--bundle-env", metavar="NAME", help=f"without --bundle, the variable naming the bundle (environment "
                    f"or .env; default {QUALIFY_BUNDLE}), so tiers can grade several models")  # fmt: skip
    qu.add_argument("--program", help="one program of the bundle (default: all)")
    qu.add_argument("--invocation", choices=("first", "warm"),
                    help="whole phase or residual blocks on Annotated Spike, first call or one complete warm-up")
    qu.add_argument("--whole-phase", action="store_true", help="compile each entire phase and execute on stored tensors")
    qu.add_argument("--compile-only", action="store_true", help="with --whole-phase: compile and link every phase, "
                    "execute none (the whole model compiles; forbidden instructions still fail)")  # fmt: skip
    qu.add_argument("--placement-evidence", action="store_true",
                    help="require eligible sites on the device and observe compute in the whole-phase timing trace")
    qu.add_argument("--runtime-evidence", action="store_true",
                    help="with --whole-phase or --blocks: require accelerator compute in the measured execution")
    qu.add_argument("--limit-host-work", action="store_true",
                    help="with --whole-phase on functional Spike: fail a program whose host computes on its data")
    qu.add_argument("--limit-code-growth", action="store_true",
                    help="with --whole-phase: also compile each accepted form at two sizes, and fail one whose code grows "
                    "with the tensor")
    qu.add_argument("--exact-float", action="store_true",
                    help="with --whole-phase: compare floating outputs byte for byte, not within the float policy")
    qu.add_argument("--paired", action="store_true",
                    help="warm, measure and resume the baseline and candidate separately on Annotated Spike")
    qualified = qu.add_mutually_exclusive_group()
    qualified.add_argument("--qualified-baseline-env", help="environment variable naming a checked whole-phase baseline")
    qualified.add_argument("--qualify-baseline", action="store_true", help="publish a checked whole-phase timing baseline")
    qu.add_argument("--blocks", action="store_true",
                    help="run the model's residual blocks (convolutions, epilogues, residual add, ReLU) instead of its "
                    "contraction sites; default fidelity cycle-approx")  # fmt: skip
    qu.add_argument("--sites", type=_sites, default=3, metavar="N|all",
                    help="how many contraction sites (or --blocks: blocks) to run, or 'all' (every eligible site)")
    qu.add_argument("--seed", type=int, help="default: $MERLIN_EVAL_SEED, else a fresh seed")
    _simulator_options(qu, execution.DEFAULT_FIDELITY)
    qu.add_argument("--max-macs", type=int,
                    help=f"skip sites with more multiply-accumulates (default {SITE_MAX_MACS}; 0: no bound; "
                    "--blocks: no limit; --whole-phase: no limit, and it bounds loop steps plus tensor elements)")  # fmt: skip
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
                    help="without --baseline, compare with $MERLIN_BASELINE (the version a run started from), when set")
    qu.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    qu.add_argument("--sandbox", action="store_true", help="compile under bubblewrap ($MERLIN_LOOP_DENY hidden)")
    qu.add_argument("--keep", action="store_true",
                    help="keep every site's (or phase's) ELF, objects and harness (default: a passing one keeps its "
                    "records only, and no phase keeps capture.bin once its ELF holds the bytes)")  # fmt: skip
    qu.set_defaults(func=_qualify)
    ops = commands.add_parser("check-operators", help="check every core ATen operation: on the device by a compiler for "
                              "those that belong to it, else on the CPU by Merlin")  # fmt: skip
    ops.add_argument("repo", type=Path, help="the compiler repository")
    ops.add_argument("--derived", type=Path, required=True, help="output of `merlin design support`")
    ops.add_argument("--core", type=Path, required=True, help="output of `merlin design core`")
    ops.add_argument("--device", type=Path, metavar="FILE", help="the overloads that belong to the device, separated by "
                     "whitespace (default: those that the derived suite covers)")  # fmt: skip
    ops.add_argument("--out", type=Path, required=True, help="empty directory for the programs and operators.json")
    ops.add_argument("--design", type=Path, required=True, help="the target's design")
    ops.add_argument("--sims", type=Path, help="a sims/ directory to choose from instead of the design's")
    ops.add_argument("--unpinned", action="store_true", help=UNPINNED)
    ops.add_argument("--sandbox", action="store_true",
                     help="compile under bubblewrap (both suites and $MERLIN_LOOP_DENY hidden)")
    ops.add_argument("--timeout", type=float, default=600.0, help="seconds per compile and per simulator run")
    ops.add_argument("--jobs", type=int, help=JOBS_HELP)
    ops.set_defaults(func=_check_operators)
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
    from merlin.oot.engines import profiling

    profiling.register(commands)
    st = commands.add_parser("spec-test", help="run each described command on a design's simulator and compare memory with the spec")
    st.add_argument("--target", required=True)
    st.add_argument("--out", type=Path, required=True, help="where the generated programs and logs go")
    st.add_argument("--count", type=int, default=8, help="random cases per command (default 8)")
    st.add_argument("--seed", type=int, default=0)
    st.add_argument("--fidelity", default="cycle-accurate")
    st.add_argument("--engine", help="a declared engine, instead of the first usable one of --fidelity")
    st.add_argument("--only", help="a pattern for case names")
    st.add_argument("--alter", action="store_true", help="then change each fact of the spec on purpose, and list those that the hardware does not contradict")
    st.add_argument("--zero-unused", action="store_true", help="also leave ignored and unclassified payload bits zero")
    st.add_argument("--no-wait", action="store_true", help="do not wait between steps, so overlapping commands must be kept in order")
    st.add_argument("--timeout", type=float, default=120.0)
    st.set_defaults(func=_spec_test)
    _register_rtl_checks(commands)
    _register_offload(commands)
    from merlin.oot.grading import certify, sections

    sections.register(commands)
    certify.register(commands)
    artifacts = commands.add_parser("artifacts", help="write a portable compilation tree from kept stage outputs")
    artifacts.add_argument("--out", type=Path, required=True, help="fresh output directory")
    for option in ("build", "lower", "source", "placed", "design", "cca", "elf", "lift",
                   "numerical", "timing", "reconciliation"):
        artifacts.add_argument(f"--{option}", type=Path)
    artifacts.set_defaults(func=_artifacts)
    comp = commands.add_parser("compile", help="compile one program with a repository's driver and check its record")
    comp.add_argument("repo", type=Path)
    comp.add_argument("input", type=Path, help="a program in the repository's input format")
    comp.add_argument("--out", type=Path, required=True)
    comp.add_argument("--timeout", type=float, default=600.0)
    comp.add_argument("--sandbox", action="store_true", help="run the repository's code under bubblewrap")
    comp.add_argument("--context", type=Path, help="context.json emitted for this program by oot lower")
    comp.add_argument("--bundle", type=Path, help="the bundle the program came from (its recipe goes into {context})")
    comp.add_argument("--through", choices=("tile", "cca"), help="stop at virtual tiles or checked command CCA")
    comp.add_argument("--source", type=Path, help="captured program directory for --artifacts")
    comp.add_argument("--lower", type=Path, help="directory kept from an earlier lowering, for --artifacts")
    comp.add_argument("--artifacts", type=Path, help="publish ordered snapshots in a fresh directory")
    comp.add_argument("--with-cca", action="store_true", help="inspect checked commands and resume lowering")
    comp.add_argument("--no-probes", action="store_true", help="skip trial transformations during --through cca")
    comp.add_argument("--cca-entry", help="select a command routine when the program contains multiple dispatches")
    comp.add_argument("--cca-expert-catalog", type=Path, help="pinned expert analyses for --through cca")
    comp.add_argument("--cca-expert-id", help="matched workload in the expert catalog")
    comp.add_argument("--validate", action="store_true", help="validate the supported raw tile lowering and object")
    for option in ("design", "facts", "commands", "lean-project"):
        comp.add_argument(f"--{option}", type=Path)
    comp.add_argument("--lake", default="lake")
    comp.set_defaults(func=_compile)
    validate = commands.add_parser("validate-translation", help="check a raw tile compilation with its maintained target verifier")
    validate.add_argument("input", type=Path, help="the original placed MLIR program")
    for option in ("design", "facts", "commands", "build", "out", "lean-project"):
        validate.add_argument(f"--{option}", required=True, type=Path)
    validate.add_argument("--lake", default="lake")
    validate.set_defaults(func=_validate_translation)
    proof = commands.add_parser("prove-raw-tile", help="compile a spec-derived tile and verify the candidate's output")
    proof.add_argument("repo", type=Path, nargs="?")
    for option in ("design", "facts", "commands", "out", "lean-project"):
        proof.add_argument(f"--{option}", type=Path)
    proof.add_argument("--timeout", type=float, default=120.0)
    proof.add_argument("--lake")
    proof.add_argument("--sandbox", action="store_true")
    proof.add_argument("--verdict", action="store_true")
    proof.set_defaults(func=_prove_raw_tile)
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
    new.add_argument("--input", choices=INPUTS, default=PREPARED, help="what Merlin hands the compiler")
    new.add_argument("--author-lowering", action="store_true", help="leave every target conversion for the author")
    new.add_argument("--outlined-dispatches", action="store_true", help="accept placed standard MLIR functions")
    new.add_argument("--accepts", action="append", default=[], metavar="FORM",
                     help="declare a supported dispatch form (repeatable; defaults depend on the scaffold)")
    new.add_argument("--output", choices=(OUTPUT, DEVICE_IMAGE), default=OUTPUT,
                     help="lower to LLVM or emit a native device image from the last target dialect")
    new.add_argument("--split-pipeline", action="store_true", help="write separate shared passes and placement policy")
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
