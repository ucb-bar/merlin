"""Commands: ``run``, ``study``, ``status``, ``tools``, ``levels``, ``loops``, ``doctor`` and ``final``.

``register(commands)`` follows the ``merlin`` command's group convention (see
``merlin/cli.py``); ``python -m merlin.agent`` runs the same commands on their own.
Experiment flags on ``run`` and ``tools`` override the config, so an ablation
study is one config and a list of flag sets::

    python -m merlin.agent run loop.json --level 3
    python -m merlin.agent run loop.json --level 4 --without cca   # out/experiments/<design>/<name>/runs/<id>
    python -m merlin.agent run staged.json --parallel 3   # a config with "stages": runs them in order
    python -m merlin.agent run staged.json --stage performance   # runs or resumes one stage of the newest run
    python -m merlin.agent study study.json --plan     # every run, its directory and status; runs nothing
    python -m merlin.agent study study.json            # runs what is new, resumes what was interrupted
    python -m merlin.agent study study.json --parallel 4   # the same, four runs at once
    python -m merlin.agent study study.json --report   # rebuilds results.* from the run directories; runs nothing

Exit codes: 0 solved, 1 stopped without solving, 2 bad config or run directory,
3 interrupted (rate limit, quota, agent did not run, grader error) and resumable. A staged run
exits 0 when every stage it ran finished (some may have fallen back), 1 when a stage found no
version to keep, 3 when it was interrupted.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import logging
import os
import sys
from pathlib import Path
from unittest.mock import patch

from merlin.agent import stages
from merlin.agent.architect import (
    Architect,
    RunError,
    bindings,
    merlin_source,
    resolve_grant,
    tool_input_problems,
)
from merlin.agent.codex.overrides import toml_value
from merlin.agent.codex.settings import RUNNERS
from merlin.agent.codex.tools import config_entries
from merlin.agent.config import FEEDBACK, FEEDBACK_LEVELS, ConfigError, RunConfig, load_config
from merlin.agent.experiments import LEVELS, level_tools
from merlin.agent.loops import LOOPS
from merlin.agent.nodes.tools import TOOLS, BrokerLaunch, toolset
from merlin.agent.state import STATE_FILE, RunState
from merlin.agent.study import blocking, evaluate_frozen, load_study, plan, run_study, write_results
from merlin.agent.subagents import ROLES


def _command(func):
    """Report config and run-directory errors as exit status 2 instead of a traceback."""

    @functools.wraps(func)
    def wrapper(args: argparse.Namespace) -> int:
        try:
            design = getattr(args, "design", None)
            study = getattr(args, "study", None)
            if isinstance(study, Path) and study.is_dir() and study.name == "spec":
                if design and design != study.parent.name:
                    raise ConfigError("--design conflicts with the given spec")
                design = study.parent.name
            if design:
                with patch.dict(os.environ, {"MERLIN_EXPERIMENT_DESIGN": design}):
                    return func(args)
            return func(args)
        except (ConfigError, RunError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    return wrapper


@_command
def _describe(args):
    from merlin.agent.config import read_settings

    from merlin.agent.experiments.recipes import preview

    settings = read_settings(args.study)
    if "start" in settings:
        load_study(args.study)
    if "start" in settings and not args.expanded:
        settings = preview(settings)
    elif "start" in settings:
        settings["configurations"] = settings.pop("arms")
    print(json.dumps(settings, indent=2))
    return 0


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _experiment_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--level", type=int, help="override experiment.level")
    parser.add_argument("--with", dest="add", action="append", default=[], metavar="TOOL", help="grant a tool")
    parser.add_argument("--without", dest="drop", action="append", default=[], metavar="TOOL", help="remove a tool")
    parser.add_argument("--feedback-level", choices=FEEDBACK_LEVELS, help="override experiment.feedback_level")
    parser.add_argument(
        "--feedback", action="append", default=[], choices=FEEDBACK, help="turn on a feedback treatment"
    )


def _configured(args: argparse.Namespace) -> RunConfig:
    # --resume and --stage continue this config's newest run unless --run-dir names one.
    latest = bool(getattr(args, "resume", False) or getattr(args, "stage", None))
    config = load_config(args.config, run_dir=getattr(args, "run_dir", None), latest=latest,
                         variant=getattr(args, "variant", None))
    e = config.experiment
    experiment = dataclasses.replace(
        e,
        level=args.level if args.level is not None else e.level,
        add=(*e.add, *args.add),
        drop=(*e.drop, *args.drop),
        feedback=tuple(dict.fromkeys((*e.feedback, *args.feedback))),
        feedback_level=args.feedback_level or e.feedback_level,
    )
    config = dataclasses.replace(config, experiment=experiment)
    if getattr(args, "loop", None):
        config = dataclasses.replace(config, loop=args.loop)
    if getattr(args, "runner", None):
        config = dataclasses.replace(config, codex=dataclasses.replace(config.codex, runner=args.runner))
    if getattr(args, "max_rounds", None):
        config = dataclasses.replace(config, budget=dataclasses.replace(config.budget, max_rounds=args.max_rounds))
    return config


@_command
def _run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if stages.declared(args.config, variant=args.variant):
        return _run_stages(args)
    if args.stage or args.parallel or args.authoring_seconds:
        raise ConfigError("--stage, --parallel and --authoring-seconds need a config with stages")
    config = _configured(args)
    result = Architect(config).run(resume=args.resume)
    print(json.dumps(json.loads((config.run_dir / "summary.json").read_text()), indent=2))
    return result.exit_code


def _run_stages(args: argparse.Namespace) -> int:
    """A config with ``stages``: run them in order (or only ``--stage``), resuming with ``--resume``."""
    plan = stages.load(args.config, _configured(args))
    status = stages.StageDriver(plan, parallel=args.parallel).run(
        resume=args.resume, only=args.stage, authoring_seconds=args.authoring_seconds)
    record = json.loads((plan.run_dir / stages.STAGES_FILE).read_text())
    print("\n".join(stages.describe(record)))
    print(f"\n{plan.run_dir / stages.STAGES_FILE}")
    return {"done": 0, "failed": 1}.get(status, 3)


@_command
def _activity(args: argparse.Namespace) -> int:
    from merlin.agent.activity import export

    try:
        result = export(args.verdict, args.out, calibration=args.calibrate_from, traces=args.counter_trace)
        if args.plot or args.plot_measured:
            from merlin.agent.activity_plot import render
            try:
                tiers = None
                if args.plot_measured:
                    tiers = set(json.loads(args.verdict.read_text()).get("measured", {}))
                    if not tiers:
                        raise ConfigError("--plot-measured requires a grade with measurement tiers")
                render(args.out, tiers=tiers)
            except ImportError as exc:
                raise ConfigError("install matplotlib for --plot") from exc
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(str(exc)) from exc
    return 0


@_command
def _workflow(args: argparse.Namespace) -> int:
    from merlin.agent.workflow import inventory
    from merlin.contracts import load_design

    try:
        report = inventory(load_design(args.spec))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(str(exc)) from exc
    print(json.dumps(report, indent=2))
    return 0


@_command
def _study(args: argparse.Namespace) -> int:
    from merlin.agent.preflight import declared_inputs, prepared_environment, require_timing_baselines

    try:
        from merlin.agent.workflow import protocol

        args.study = protocol(args.study)
        from merlin.agent.config import read_settings

        settings = read_settings(args.study)
        start = settings.get("start")
        if start and start != "frozen" and args.continue_from:
            raise ConfigError(f"start: {start} cannot use --continue-from")
        if start == "frozen" and not (args.plan or args.report or args.evaluate_frozen or args.continue_from):
            raise ConfigError("start: frozen requires --continue-from RUN COMMIT")
        roles = declared_inputs(args.study)
        if args.out is None and "output" in settings:
            if args.prepared_inputs:
                args.out = args.prepared_inputs.resolve().parent
            elif args.report or args.evaluate_frozen:
                raise ConfigError("select a prepared launch with --prepared-inputs or --out")
        if args.prepared_inputs is None and roles is not None:
            if roles.keys() & {"dense_cases", "window_cases"} or (not args.report and not args.plan):
                raise ConfigError("this study requires --prepared-inputs from agent prepare")
        environment = prepared_environment(args.study, args.prepared_inputs) if args.prepared_inputs is not None else None
        if not args.report and (not args.plan or environment is not None):
            for config in load_study(args.study).run_configs:
                require_timing_baselines(config.path, environment or {}, variant=config.variant)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise ConfigError(str(exc)) from exc
    if environment is None:
        return _run_study(args)
    with patch.dict(os.environ, environment):
        return _run_study(args)


@_command
def _prepare(args: argparse.Namespace) -> int:
    import shutil
    import subprocess

    from merlin.agent.preflight import declared_inputs, prepare_receipt, resolve_inputs, reusable_inputs
    from merlin.common import disk
    from merlin.common.digest import write_pretty_json

    supplied = {}
    for binding in args.input:
        name, separator, value = binding.partition("=")
        if not separator or not value or name in supplied:
            raise ConfigError(f"expected one NAME=PATH binding for each input: {binding!r}")
        supplied[name] = value
    try:
        from merlin.agent.workflow import protocol

        from merlin.agent.config import read_settings
        from merlin.agent.study import launch_output

        study = protocol(args.study.resolve(strict=True))
        settings = read_settings(study)
        if args.out is None:
            if "output" not in settings:
                raise ConfigError("specify --out or declare output in the study YAML")
            args.out = launch_output(study, settings, reserve=True)
        if args.reuse_inputs:
            supplied = reusable_inputs(study, args.reuse_inputs) | supplied
        generated = {}
        from merlin.agent.case_inputs import case_inputs, generated_files, materialize

        if cases := case_inputs(declared_inputs(study) or {}):
            kind, _ = cases
            if generated_files(*cases).keys() & supplied.keys():
                raise ConfigError("generated test panels do not take --input overrides")
            if (args.out / kind).exists():
                raise ConfigError(f"{kind} preparation requires a fresh --out directory")
            generated = materialize(*cases, study, args.out.resolve() / kind)
            supplied.update(generated)
        if args.refresh_dispatch:
            from merlin.agent.preflight import publish_dispatch_catalogs

            catalogs = publish_dispatch_catalogs(study, supplied, args.out.resolve() / "dispatch")
            generated.update(catalogs)
            supplied.update(catalogs)
        environment = resolve_inputs(study, supplied)
        args.out.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, "-m", "merlin.agent", "doctor", str(study)]
        with (args.out / "doctor.log").open("w") as log:
            doctor = subprocess.run(argv, env=os.environ | environment, stdout=log, stderr=subprocess.STDOUT)
        record = prepare_receipt(study, environment, doctor_exit=doctor.returncode,
                                 free_bytes=shutil.disk_usage(args.out).free, minimum=disk.min_free())
        for name, path in generated.items():
            record["environment"][name] = path.relative_to(args.out.resolve()).as_posix()
        if "derived_workflows" in record:
            write_pretty_json(args.out / "workflow.json", record["derived_workflows"])
        if "output" in settings:
            from merlin.agent.config import settings_digest
            from merlin.common.experiment import git_state
            from datetime import datetime, timezone

            write_pretty_json(args.out / "settings.json", settings)
            write_pretty_json(args.out / "launch.json", {
                "design": settings.get("design"), "start": settings.get("start"),
                "name": settings.get("name", study.stem), "version": settings["output"].get("version", 1),
                "prepared": datetime.now(timezone.utc).isoformat(), "study_sha256": settings_digest(study),
                "git": git_state(), "cpu_budget": settings.get("cpu_budget"),
                "authoring_seconds": settings.get("authoring_seconds"), "repeats": settings.get("repeats", 1),
            })
        write_pretty_json(args.out / "prep.json", record)
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        raise ConfigError(str(exc)) from exc
    print(args.out / "prep.json")
    return 0 if record["compiler_preflight_passed"] else 1


def _run_study(args: argparse.Namespace) -> int:
    study = load_study(args.study, out=args.out, latest=args.plan or args.report)
    runs, problems = plan(study)
    if args.repeat is not None and not 0 <= args.repeat < study.repeats:
        raise ConfigError(f"repeat must be in [0, {study.repeats})")
    selected = [run for run in runs if (not args.only or run.grant == args.only)
                and (args.repeat is None or run.repeat == args.repeat)]
    if args.only and not selected:
        raise RunError(f"no configuration has grant {args.only}; see --plan")
    continuation = None
    if args.continue_from:
        from merlin.agent.config import Seed
        from merlin.oot.repository import versions

        if not study.full_stages or not study.defer_final or study.authoring_seconds is None:
            raise ConfigError("a performance continuation needs a timed staged study with deferred final grades")
        root = Path(args.continue_from[0]).resolve(strict=True)
        history = root / "oot.git"
        if not history.is_dir():
            raise ConfigError("the continuation source must be a staged run with oot.git")
        commit = versions.head(history, f"{args.continue_from[1]}^{{commit}}")
        continuation = Seed(root, commit)
    if args.qualify_seed:
        from merlin.agent.study import qualify_seed

        if args.plan or args.report or args.evaluate_frozen or blocking(problems):
            raise ConfigError("use --qualify-seed alone on a valid prepared study")
        for run in selected:
            report = qualify_seed(study, runs, run, continuation)
            print(json.dumps(report, indent=2))
            if not report["passed"]:
                return 3
        return 0
    if args.plan:
        scope = " (all stages)" if study.full_stages else ""
        if continuation is not None:
            scope = f" (performance from {continuation.ref})"
        print(f"{study.name}: {len(selected)} runs in {study.out}, {args.parallel or study.parallel} at once{scope}")
        for run in selected:
            print(f"  {run.status:<6} {run.grant:<28} rep {run.repeat}  {run.run_dir}")
        for problem in problems:
            print(f"  ! {problem}")
        return 1 if blocking(problems) else 0
    if args.report:
        write_results(study, runs)
        print((study.out / "results.md").read_text())
        return 0
    for problem in problems:
        print(f"warning: {problem}", file=sys.stderr)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.evaluate_frozen:
        if not study.defer_final or blocking(problems):
            raise ConfigError("frozen evaluation needs a prepared staged study with defer_final enabled")
        failures = evaluate_frozen(study, runs, only=args.only, repeat=args.repeat, parallel=args.parallel)
        write_results(study, runs)
        return 3 if failures else 0
    run_study(study, only=args.only, repeat=args.repeat, parallel=args.parallel, continuation=continuation)
    print((study.out / "results.md").read_text())
    return 0 if selected and all(run.succeeded for run in selected) else 3


@_command
def _status(args: argparse.Namespace) -> int:
    from merlin.oot.grading.measurement import INDEX, describe

    for line in describe(args.run_dir):
        print(line)
    if (args.run_dir / INDEX).is_file():
        return 0
    if (args.run_dir / stages.STAGES_FILE).is_file():
        print("\n".join(stages.describe(json.loads((args.run_dir / stages.STAGES_FILE).read_text()))))
        return 0
    if not (args.run_dir / STATE_FILE).is_file():
        raise RunError(f"no run in {args.run_dir}")
    state = RunState.load(args.run_dir)
    print(
        f"{state.name}: {state.grant or '-'}, {len(state.rounds)} rounds, "
        f"stop={state.stop_reason or 'running/interrupted'}, "
        f"tokens={state.total_tokens:,}{'' if state.usage_complete else '+ (lower bound)'}"
    )
    rows = [(r, "") for r in state.rounds] + [(r, " overrun (after the stop; decides nothing)") for r in state.overrun]
    for r, note in rows:
        v = r.verdict_obj
        verdict = "grade pending" if r.pending else "error" if v.error else ("PASS" if v.passed else "fail")
        status = (r.report or {}).get("status", "-")
        review = (r.notes.get("reviewer") or {}).get("verdict")
        print(
            f"  round {r.index}:{note} {r.turn_status:<10} {verdict:<5} {v.n_passed}/{len(v.checks)} "
            f"tier={v.tier or '-'} agent={status} audit={'clean' if r.audit.get('clean', True) else 'FLAGGED'}"
            + (f" review={review}" if review else "")
            + (f" grade={r.grade_s:.0f}s" if r.grade_s is not None else "")
            + (f" same-as-round={r.same_as}" if r.same_as is not None else "")
            + (f" tools={json.dumps(r.tool_calls, separators=(',', ':'))}" if r.tool_calls else "")
        )
    if state.best_round is not None:
        print(f"  best round: {state.best_round}")
    if state.best_objective is not None:
        print(f"  best score: {state.best_objective['score']:.4g} (round {state.best_objective['round']})")
    for restore in state.restores:
        print(f"  restored round {restore['to']} after round {restore['after']}")
    if state.final:
        fraction = state.final.get("fraction")
        print(
            f"  final: {'PASS' if state.final.get('passed') else 'fail'}"
            + (f" {fraction:.2f}" if fraction is not None else "")
            + f" seed={state.final.get('seed')}"
        )
    for path in sorted((args.run_dir / "toolsets").glob("*.json")):
        seen = json.loads(path.read_text())
        role, skills = seen.get("role", "thread"), seen["skills"] or "-"
        print(f"  {role} {seen['thread_id']}: {len(seen['tools'])} tools, skills={skills}")
        if seen["unexpected"]:
            print(f"    switched off but exposed: {', '.join(seen['unexpected'])}")
    return 0


@_command
def _tools(args: argparse.Namespace) -> int:
    """Show the grant a config resolves to and the Codex config each role gets. Runs nothing."""
    config = _configured(args)
    grant = resolve_grant(config)
    bound = bindings(config, grant)
    print(f"{grant.id} ({grant.level.name})")
    if grant.level.note:
        print(f"  note: {grant.level.note}")
    for tool in grant.tools:
        actions = ", ".join(a.name for a in tool.served(bound.get(tool.name, {})))
        supplied = ", ".join(f"{p}={path}" for p, path in sorted(bound.get(tool.name, {}).items()))
        print(
            f"  {tool.name:<17} {tool.transport.value:<6} {tool.summary}"
            + (f"\n{'':26}actions: {actions}" if actions else "")
            + (f"\n{'':26}supplied by the run: {supplied}" if supplied else "")
        )
    for problem in tool_input_problems(config, grant):
        print(f"  ! {problem}")
    deny = (*config.codex.deny_read, merlin_source(), *(b.path for b in config.tool_inputs if b.path))
    broker = BrokerLaunch(config.workspace, deny, config.run_dir / "broker" / "<role>.jsonl", bindings=bound,
                          compiler_profile=config.compiler_profile, exclude_hw_ctrl=config.exclude_hw_ctrl)
    entries = config_entries(toolset(grant.tools, broker))
    print("\ncodex config:")
    for key, value in entries:
        print(f"  -c {key}={toml_value(value)}")
    return 0


@_command
def _levels(args: argparse.Namespace) -> int:
    for number, level in LEVELS.items():
        print(f"{level.id}  {level.name:<24} {', '.join(level_tools(number)) or '(no Merlin tools)'}")
        if level.note:
            print(f"     note: {level.note}")
    print("\ntools:", ", ".join(sorted(TOOLS)))
    return 0


@_command
def _loops(args: argparse.Namespace) -> int:
    for loop in LOOPS.values():
        print(f"{loop.name}: {loop.summary}")
        print(f"  steps: {' -> '.join(s.name + (f'({s.role})' if hasattr(s, 'role') else '') for s in loop.steps)}")
        for role in loop.roles:
            print(f"  {role}: {ROLES[role].summary}")
    return 0


@_command
def _doctor(args: argparse.Namespace) -> int:
    from merlin.agent import doctor

    checks = doctor.run(args.config, levels=args.level)
    for c in checks:
        print(f"  {c.status:<5} {c.name:<36} {c.detail}")
    failed = [c for c in checks if c.status == "fail"]
    print(f"\n{len(failed)} failing check(s)" if failed else "\nready")
    return 1 if failed else 0


@_command
def _qualify(args: argparse.Namespace) -> int:
    from merlin.agent import qualification

    try:
        return qualification.run(args)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ConfigError(str(error)) from error


@_command
def _final(args: argparse.Namespace) -> int:
    """Grade a stopped run's final tiers again, without agent turns."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    final = Architect(load_config(args.config, run_dir=args.run_dir, latest=True, variant=args.variant)).grade_final()
    print(json.dumps({k: v for k, v in final.items() if k != "verdict"}, indent=2))
    return 0 if final.get("passed") else 1


def register(commands) -> None:
    run = commands.add_parser("run", help="run or resume an experiment")
    run.add_argument("config", type=Path)
    run.add_argument("--variant", help="select a named run overlay from an inline study")
    run.add_argument("--run-dir", type=Path, help="override the config's run directory (default: a new run in "
                     "out/experiments/<design>/<name>/runs/; with --resume, this config's newest)")  # fmt: skip
    run.add_argument("--loop", help="override the config's loop")
    run.add_argument("--runner", choices=RUNNERS, help="override codex.runner")
    run.add_argument("--max-rounds", type=int, help="override budget.max_rounds")
    run.add_argument("--resume", action="store_true", help="continue an interrupted run in the same run directory")
    run.add_argument("--stage", metavar="NAME", help="a config with stages: run or resume only this stage (earlier "
                     "stages must have finished; default run directory: this config's newest)")  # fmt: skip
    run.add_argument("--parallel", type=_positive, metavar="N",
                     help="a config with stages: authors at once, each in its own process (default: all of a stage's)")  # fmt: skip
    run.add_argument("--authoring-seconds", type=_positive, metavar="N",
                     help="a config with stages: stop authoring after this wall-clock time, then grade the best version")  # fmt: skip
    _experiment_flags(run)
    run.set_defaults(func=_run)
    study = commands.add_parser("study", help="run every configuration of a study, resuming where it stopped")
    study.add_argument("study", type=Path)
    study.add_argument("--plan", action="store_true", help="list the runs and check the study; run nothing")
    study.add_argument("--qualify-seed", action="store_true",
                       help="run the generated or frozen seed checks and timing probes without starting agents")
    study.add_argument("--continue-from", nargs=2, metavar=("RUN", "REF"),
                       help="run only the performance stage from a pinned functional compiler")
    study.add_argument("--prepared-inputs", type=Path, help="use the pinned environment from a passing prep.json")
    study.add_argument("--report", action="store_true", help="rebuild the results from finished runs; run nothing")
    study.add_argument("--evaluate-frozen", action="store_true", help="evaluate promoted tags after authoring has stopped")
    study.add_argument("--only", metavar="GRANT", help="run only the configuration with this grant id, e.g. EL3@performance~library")
    study.add_argument("--repeat", type=int, metavar="INDEX", help="run only this zero-based repeat")
    study.add_argument("--out", type=Path, help="override the study's output directory (default: the newest unfinished "
                       "run of this study under out/experiments/<design>/<name>/runs/, else a new one)")  # fmt: skip
    study.add_argument("--parallel", type=_positive, metavar="N",
                       help="runs at once, each in its own process (default: the study's \"parallel\", else 1)")  # fmt: skip
    study.set_defaults(func=_study)
    prepare = commands.add_parser("prepare", help="check and pin a study's declared inputs without launching agents")
    activity = commands.add_parser("activity", help="export per-program host, device, traffic and roofline data")
    activity.add_argument("verdict", type=Path)
    plots = activity.add_mutually_exclusive_group()
    plots.add_argument("--plot", action="store_true", help="plot activity and rated rooflines as PDF and PNG")
    plots.add_argument("--plot-measured", action="store_true", help="plot only measurement tiers, keeping all CSV rows")
    activity.add_argument("--counter-trace", type=Path, action="append", default=[], help="scope-bound RTL or board JSONL")
    activity.add_argument("--calibrate-from", type=Path, help="disjoint development grade with the same timing model")
    activity.add_argument("--out", type=Path, required=True)
    activity.set_defaults(func=_activity)
    workflow = commands.add_parser("workflow", help="show the capabilities declared by an accelerator spec")
    workflow.add_argument("spec", type=Path)
    workflow.set_defaults(func=_workflow)
    prepare.add_argument("study", type=Path)
    prepare.add_argument("--reuse-inputs", type=Path, help="reuse paths from prep.json and recheck every input")
    prepare.add_argument("--refresh-dispatch", action="store_true",
                         help="rebuild CPU-checked public catalogs from the initial compiler profile")
    prepare.add_argument("--input", action="append", default=[], metavar="NAME=PATH")
    prepare.add_argument("--out", type=Path, help="exact directory, overriding the study output policy")
    prepare.set_defaults(func=_prepare)
    qualify = commands.add_parser("qualify", help="screen recipes and verify selected captures on pinned inputs")
    checks = qualify.add_subparsers(dest="mode", required=True)
    for name, description, specific in (
        ("screen", "compare declared recipes on the visible cohort", ("workload", "calibration")),
        ("quality", "check the deployed PyTorch export against FP32 on the holdout", ("capture", "floating", "deployed")),
        ("interface", "check the lowered interface against deployed PyTorch on the holdout", ("capture", "lowered")),
    ):
        check = checks.add_parser(name, help=description)
        for option in ("config", "design", "roster", "inputs", "out", *specific):
            check.add_argument(f"--{option}", type=Path, required=True)
        check.set_defaults(func=_qualify)
    status = commands.add_parser("status", help="summarize a run directory")
    status.add_argument("run_dir", type=Path)
    status.set_defaults(func=_status)
    tools = commands.add_parser("tools", help="show the tools a config grants, without running anything")
    tools.add_argument("config", type=Path)
    tools.add_argument("--variant", help="select a named run overlay from an inline study")
    _experiment_flags(tools)
    tools.set_defaults(func=_tools)
    levels = commands.add_parser("levels", help="list the experiment levels and the tools each grants")
    levels.set_defaults(func=_levels)
    loops = commands.add_parser("loops", help="list the loops with their steps and roles")
    loops.set_defaults(func=_loops)
    doctor = commands.add_parser("doctor", help="check this machine (and a run config) before spending tokens")
    doctor.add_argument("config", type=Path, nargs="?", help="a run config, or a study file (checks every configuration)")
    doctor.add_argument(
        "--level", type=int, action="append", default=[], help="check the tool inputs at this level (repeatable)"
    )
    doctor.set_defaults(func=_doctor)
    describe = commands.add_parser("describe", help="print resolved study settings without launching agents")
    describe.add_argument("study", type=Path)
    describe.add_argument("--expanded", action="store_true", help="include all evaluator commands and input roles")
    describe.set_defaults(func=_describe)
    for cmd in (describe, study, prepare, doctor, tools):
        cmd.add_argument("--design", help="select a design under examples/designs")
    final = commands.add_parser("final", help="grade a stopped run's final tiers again, without agent turns")
    final.add_argument("config", type=Path)
    final.add_argument("--variant", help="select a named run overlay from an inline study")
    final.add_argument("--run-dir", type=Path, help="override the config's run directory")
    final.set_defaults(func=_final)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m merlin.agent", description="Run Codex agents in Merlin experiments."
    )
    register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args)
