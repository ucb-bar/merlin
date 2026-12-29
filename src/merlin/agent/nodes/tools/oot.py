"""The out-of-tree repository format: check the layout, probe the compiler and execute its output (``merlin oot``).

The broker serves these actions through :func:`register`: ``check`` is ``merlin oot``'s
own subcommand; ``probe``, ``offload`` and ``run`` are bounded for the agent. All compile under
bubblewrap (hiding the broker's ``--deny`` paths) and draw programs from the
agent's own seed space, so no call reproduces a grader's held-out programs; ``run``
executes at most :data:`MAX_COUNT` small programs, on a cycle model or RTL simulator; ``fpga-sim`` is refused, since the
machine's one FPGA serves final tiers only. Only the design's own declarations are used: the
agent cannot point a run at another ``sims/`` directory. The variables that select held-out
programs or the baseline are removed from their environment (:data:`HIDDEN_ENV`), and
they never read them.

``operators`` is not a sample: it runs the command of the run's own operator gate (``RunConfig.operator_gate``)
on the public derived programs, or on some of them, so its verdict is the gate's. The run binds that command, which
names the programs, so no argument of the agent's reaches another bundle.

``compare`` is its own tool, ``ablation``, that no level grants, so a run that lacks it keeps the tools it
always had. It grades the compiler against a copy without one of its passes on the same programs
(:mod:`merlin.oot.grading.versions`) and says whether to keep the pass.

``run`` and ``compare`` may also go to the background (``wait: false``): the broker queues it as a job on a
snapshot of the repository and returns a job id; ``oot_status`` and ``oot_result`` report on it
(:mod:`merlin.agent.nodes.tools.jobs`). Either way the run takes the shared CPU allowance at the
session's class (``$MERLIN_CPU_PRIORITY``, ``CHECK`` for the agent; :mod:`merlin.agent.nodes.cpu`),
and its outputs go to the session's scratch directory (``$MERLIN_AGENT_SCRATCH``) when there is one.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes import cpu
from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport
from merlin.agent.nodes.tools.jobs import MAX_WAIT_S, SCRATCH_ENV
from merlin.common import cpu_pool
from merlin.oot.grading.diagnostics import failure_graphs

MAX_COUNT, MAX_DIM, TIMEOUT_S = 8, 32, 120.0
# oot_compare draws larger programs: on small ones a gain drowns in what the code's address costs.
COMPARE_COUNT, COMPARE_DIM = 4, 96
DETAIL_CHARS = 15_000  # of failure details in one reply, below the broker's cap on output
LONGEST = 40  # programs whose cycles one reply names
PUBLIC_SEED = 0
# Agent seeds draw from [2^30, 2^31); evaluation seeds must lie below 2^30 (RunConfig.validate).
SEED_SPACE = 2**30
HIDDEN_ENV = ("MERLIN_EVAL_SEED", "MERLIN_EXECUTION_RECEIPTS", "MERLIN_BASELINE", "MERLIN_BASELINE_RECEIPTS", "MERLIN_FINAL", "MERLIN_ALLOW_FPGA", "MERLIN_FROZEN_EVALUATION",
              "MERLIN_ROUND_DIR", "MERLIN_SNAPSHOT_DIGEST", "MERLIN_PROGRESS_TIER", "MERLIN_DEVELOPMENT_PROGRESS")

TOOLS = (
    ToolSpec(
        name="oot",
        summary="Check the merlin.oot layout of the compiler repository, compile unseen programs through it "
        "and execute what it generates.",
        transport=Transport.BROKER,
        module=__name__,
        actions=(
            Action(
                "oot_check",
                "Check the repository layout, the dialect-level chain and the compiler-not-library rules.",
                ("check",),
                (Param("repo", "path", "repository root (default: the workspace)", positional=True),),
            ),
            Action(
                "oot_probe",
                "Compile freshly drawn programs through every dialect level and report what failed.",
                ("probe",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("count", "int", "number of programs (default 6)"),
                    Param("seed", "int", "fix the random programs, to reproduce a failure"),
                    Param("families", "str", "program families to lower with the candidate's plan, comma-separated"),
                ),
            ),
            Action(
                "oot_offload",
                "Check accelerator dependence on public witnesses. Inspect the MLIR and host graph on failure, "
                "retired command names, product readouts and counts of mathematically observable outputs.",
                ("offload",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("count", "int", f"number of programs, at most {MAX_COUNT} (default 2)"),
                    Param("seed", "int", "fix the random programs, to reproduce a failure"),
                    Param("families", "str", "program families, comma-separated (default: the manifest's)"),
                    Param("max_dim", "int", f"largest m, k or n, at most {MAX_DIM} (default 16)"),
                ),
            ),
            Action(
                "oot_run",
                "Compile a few programs, run the generated code on a simulator and compare every output element "
                "with the reference. Returns each program's result and its harness, log and compile directory. "
                "Use cycle-approx (default) for numerical checks and cycle ESTIMATES. "
                "Inspect busy cycles and instruction counts in metrics.profile_by_program. "
                "Use cycle-accurate on small cases to check synchronization and completion on RTL. "
                "Slow levels (cycle-accurate) can take minutes. Pass wait=false to submit the run as "
                "a background job on a snapshot of the repository as it is now, keep working, and collect it with "
                "oot_result (oot_status shows whether it is queued, with its place in the queue, or running). A few "
                "jobs run at once; more wait their turn. Jobs end with your turn. Pass an out directory inside "
                "the workspace to inspect generated files. Omitting out keeps those files in broker scratch.",
                ("run",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("fidelity", "str", "cycle-approx (default) or cycle-accurate"),
                    Param("engine", "str", "one timing engine instead of a level (spike-timing, verilator, "
                          "gsim)"),
                    Param("count", "int", f"number of programs, at most {MAX_COUNT} (default 2)"),
                    Param("seed", "int", f"which programs (default {PUBLIC_SEED}); the same seed draws the same ones"),
                    Param("families", "str", "program families, comma-separated (default: the manifest's)"),
                    Param("max_dim", "int", f"largest m, k or n, at most {MAX_DIM} (default 16)"),
                    Param("isa", "str", "spike --isa, e.g. rv64gcv for vector code"),
                    Param("out", "out", "new workspace directory for harness, compile artifacts and logs, such as .tmp/replay"),
                ),
                background=True,
            ),
            Action(
                "oot_operators",
                "Grade the compiler on the derived operator programs with the grader's own operator check: the same "
                "programs, options and limits, so the verdict is the grader's. Returns every failing case with the "
                "grader's detail. It always runs as a background job on a snapshot of the repository as it is now and "
                "returns a job id: keep working, and collect it with oot_result.",
                ("operators",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("cases", "str", "case names, comma-separated; failed: those that failed when they last ran "
                          "here; all: every case", required=True),
                    Param("gate", "path", "the operator check of this run", required=True),
                ),
                background=True,
                detached=True,
                requires_bound=("gate",),
                workspace_repo=True,
            ),
            Action(
                "oot_images",
                "For device-image compilers, list the public cases or check up to four. "
                "Each case returns its first failure or estimated device cycles. Use out to inspect the placed inputs.",
                ("images",),
                (
                    Param("repo", "path", "compiler workspace", positional=True),
                    Param("names", "list", "public cases to run, omitted to list them"),
                    Param("out", "out", "new workspace directory for inputs, compiler files and execution logs"),
                    Param("spec", "path", "bound design", required=True),
                    Param("panel", "path", "bound development panel", required=True),
                    Param("checker", "path", "bound image checker", required=True),
                    Param("runner", "path", "bound timing engine", required=True),
                ),
                requires_bound=("spec", "panel", "checker", "runner"),
                background=True, workspace_repo=True,
            ),
            Action(
                "oot_status",
                "State of background oot jobs: queued (with position in the queue), running, or done; with "
                "how many run at once and how busy the machine is. Without job, every job of this session.",
                (),
                (Param("job", "str", "a job id from oot_run(wait=false) or oot_operators (default: all jobs)"),),
                job="status",
            ),
            Action(
                "oot_result",
                "The result of a background job of oot_run (the same reply it gives when it waits) or oot_operators. "
                "If the job is not done within wait_s seconds, returns its status instead; call again later.",
                (),
                (
                    Param("job", "str", "a job id from oot_run(wait=false) or oot_operators", required=True),
                    Param("wait_s", "int", f"seconds to wait for it to finish, at most {MAX_WAIT_S} (default 60; "
                          "0 only looks)"),
                ),
                job="result",
            ),
        ),
    ),
    ToolSpec(
        name="ablation",
        summary="Time the compiler with and without one of its passes.",
        transport=Transport.BROKER,
        module=__name__,
        actions=(
            Action(
                "oot_compare",
                "Test whether one pass earns its place: compile the same few programs with your compiler and with a "
                "copy that leaves the pass out, run both, and compare correctness and cycles. decision is keep "
                "(correct everywhere, faster somewhere, slower nowhere), drop, mixed, no_change (the generated code is "
                "identical), too_close (within noise_cycles, what the code's address alone can cost) or inconclusive, "
                "with the reason and each program's cycles. The default cycle-approx "
                "cycles are ESTIMATES; confirm a small gain with fidelity=cycle-accurate. Runs like oot_run, so "
                "wait=false submits it as a background job.",
                ("compare",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("without", "str", "the pass to leave out: its name in dialect/transforms/pipeline.json, or a "
                          "global transform of the plan", required=True),
                    Param("fidelity", "str", "cycle-approx or cycle-accurate (default cycle-approx)"),
                    Param("engine", "str", "one declared engine instead of a level"),
                    Param("count", "int", f"number of programs, at most {COMPARE_COUNT} (default {COMPARE_COUNT})"),
                    Param("seed", "int", f"which programs (default {PUBLIC_SEED}); the same seed draws the same ones"),
                    Param("families", "str", "program families, comma-separated (default: the manifest's)"),
                    Param("max_dim", "int", f"largest m, k or n, at most {COMPARE_DIM} (default {COMPARE_DIM})"),
                    Param("isa", "str", "spike --isa, e.g. rv64gcv for vector code"),
                    Param("schedule_design", "path", "Evaluator-bound design for schedule replay"),
                ),
                bound_only=("schedule_design",),
                background=True,
            ),
        ),
    ),
)


def register(commands) -> None:
    """``merlin oot``'s subcommands, with ``run`` replaced by the agent's bounded version."""
    from merlin.oot import cli

    cli.register(commands)
    commands.choices["probe"].set_defaults(func=_probe, seed=PUBLIC_SEED)
    commands.choices["run"].set_defaults(func=_run, count=2, max_dim=16, seed=PUBLIC_SEED)
    images = commands.add_parser("images")
    images.add_argument("repo", type=Path, nargs="?")
    images.add_argument("--names", action="append")
    images.add_argument("--out", type=Path)
    for name in ("spec", "panel", "checker", "runner"):
        images.add_argument(f"--{name}", type=Path, required=True)
    images.set_defaults(func=_images)
    compare = commands.add_parser("compare")
    compare.add_argument("repo", nargs="?", type=Path)
    compare.add_argument("--without", required=True)
    compare.add_argument("--schedule-design", type=Path)
    for name in ("fidelity", "engine", "families", "isa"):
        compare.add_argument(f"--{name}")
    for name, default in (("count", COMPARE_COUNT), ("seed", PUBLIC_SEED), ("max-dim", COMPARE_DIM)):
        compare.add_argument(f"--{name}", type=int, default=default)
    compare.set_defaults(func=_compare)
    commands.choices["offload"].set_defaults(func=_offload, count=2, max_dim=16, seed=PUBLIC_SEED)
    operators = commands.add_parser("operators")
    operators.add_argument("repo", type=Path)
    operators.add_argument("--cases", required=True)
    operators.add_argument("--gate", type=Path, required=True)
    operators.set_defaults(func=_operators)


def agent_seed(seed: int | None) -> int:
    """Map the agent's seed into [2^30, 2^31), where no evaluation seed lies (config refuses them)."""
    return SEED_SPACE + (PUBLIC_SEED if seed is None else seed) % SEED_SPACE


@contextlib.contextmanager
def _candidate(args):
    """Run foreground checks with the same source exclusions as background grading."""
    from merlin.agent.nodes.steps.snapshot import IGNORE
    from merlin.common import cache
    from merlin.oot.cli import _repo

    repo = _repo(args)
    if not (repo / "merlin-oot.json").is_file():
        yield repo  # Let the checker diagnose the missing manifest.
        return
    with tempfile.TemporaryDirectory(dir=os.environ.get(SCRATCH_ENV) or None) as temp:
        if Path(temp).resolve().is_relative_to(repo):
            raise ValueError("the check snapshot needs scratch storage outside the compiler repository")
        yield cache.copy_tree(repo, Path(temp) / "candidate", ignore=IGNORE)


def _probe(args) -> int:
    from copy import copy
    from merlin.oot.cli import _probe as probe

    args = copy(args)
    args.seed, args.sandbox = agent_seed(args.seed), True
    with _without(HIDDEN_ENV), _candidate(args) as repo:
        args.repo = repo
        return probe(args)


def _offload(args) -> int:
    from merlin.oot.cli import _families
    from merlin.oot.grading import offload

    if not 1 <= args.count <= MAX_COUNT or not 1 <= args.max_dim <= MAX_DIM:
        print(f"error: count must be 1..{MAX_COUNT} and max_dim 1..{MAX_DIM}")
        return 2
    with _without(HIDDEN_ENV), tempfile.TemporaryDirectory(dir=os.environ.get(SCRATCH_ENV)) as temp:
        try:
            with _candidate(args) as repo:
                report = offload.offload(repo, count=args.count, seed=agent_seed(args.seed),
                                         families=_families(args), sandbox=True, out=Path(temp),
                                         timeout_s=TIMEOUT_S, max_dim=args.max_dim)
        except (offload.ToolsMissing, RuntimeError, ValueError) as exc:
            print(f"error: {exc}")
            return 2
        rows = []
        for result in report.results:
            row = {"program": result.program, "passed": result.passed, "detail": result.detail,
                   "witnesses": result.witnesses}
            if not result.passed:
                row["diagnostics"] = failure_graphs(Path(temp) / result.program)
            rows.append(row)
        passed = offload.verdict(report)["passed"]
        print(json.dumps({"passed": passed, "build_error": report.build_error, "programs": rows}))
        return 0 if passed else 1


def _operators(args) -> int:
    """Run the gate's command on the chosen cases; report, and remember beside the command, those that fail."""
    from merlin.oot import cli

    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(required=True))
    gate = parser.parse_args(json.loads(args.gate.read_text()))
    programs = json.loads((gate.bundle / "bundle.json").read_text())["programs"]
    known = [p["name"] for p in programs]
    record = args.gate.with_name("operator-failures.json")

    def failures() -> set[str]:
        return set(json.loads(record.read_text())) if record.is_file() else set()

    named = {"all": set(known), "failed": failures()}.get(args.cases)
    chosen = {name.strip() for name in args.cases.split(",") if name.strip()} if named is None else named
    if unknown := sorted(chosen - set(known)):
        print(f"error: no operator program {', '.join(unknown)}; the names run from {known[0]} to {known[-1]}")
        return 2
    if not chosen:
        print("error: no case failed when it last ran here; name cases, or ask for all")
        return 2
    output = io.StringIO()
    with tempfile.TemporaryDirectory(dir=os.environ.get(SCRATCH_ENV) or None) as out:
        gate.repo, gate.out, gate.verdict, gate.sandbox = [args.repo], Path(out), True, True
        gate.program = None if args.cases == "all" else chosen
        with _without(HIDDEN_ENV), contextlib.redirect_stdout(output):
            if code := gate.func(gate):
                return code
    verdict = json.loads(output.getvalue())
    passed = {c["name"] for c in verdict["checks"] if c["passed"]}
    left = failures() - chosen | chosen - passed
    write_json(record, sorted(left))
    details, others, room = {}, [], DETAIL_CHARS
    for check in verdict["checks"]:
        if check["passed"]:
            continue
        room -= len(check["detail"])
        if room > 0:
            details[check["name"]] = check["detail"]
        else:
            others.append(check["name"])
    slow = {p["name"] for p in programs if p.get("slow")}  # No hardware check runs these.
    cycles = verdict.get("metrics", {}).get("cycles_by_program", {})
    longest = dict(sorted(((n, c) for n, c in cycles.items() if n not in slow), key=lambda item: -item[1])[:LONGEST])
    print(json.dumps({"passed": verdict["passed"], "summary": verdict["summary"], "failing": details,
                      "failing_without_detail": ",".join(others), "failed_when_last_run": len(left),
                      "most_cycles": longest}, indent=1))  # fmt: skip
    return 0 if verdict["passed"] else 1


@contextlib.contextmanager
def _without(names: tuple[str, ...]):
    saved = {n: os.environ.pop(n) for n in names if n in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _images(args) -> int:
    """Replay a bounded subset of the broker's development panel with the normal grader."""
    from merlin.oot.grading import image_panel

    try:
        if not args.names:
            _, cases = image_panel.load_panel(args.panel)
            print(json.dumps({"programs": list(cases)}))
            return 0
        if len(args.names) > MAX_COUNT:
            raise ValueError(f"select at most {MAX_COUNT} programs")
        with (_without(HIDDEN_ENV), _candidate(args) as repo,
              tempfile.TemporaryDirectory(dir=os.environ.get(SCRATCH_ENV) or None) as temp):
            result = image_panel.grade(repo, args.panel, args.spec, args.checker, args.runner,
                                       args.out or Path(temp) / "runs", names=args.names, timeout=TIMEOUT_S)
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({"passed": result["passed"], "checks": result["checks"],
                      "cycles_by_program": result["metrics"]["cycles_by_program"], "timing_scope": "device"}))
    return 0 if result["passed"] else 1


def _run(args) -> int:
    from merlin.oot.cli import _families, _repo, _simulator
    from merlin.oot.grading import run as execution

    if not 1 <= args.count <= MAX_COUNT or not 1 <= args.max_dim <= MAX_DIM:
        print(f"error: count must be 1..{MAX_COUNT} and max_dim 1..{MAX_DIM}")
        return 2
    args.sims = args.design = None  # only the design's own declarations: a sims/ file names what gets executed
    if not _timing_request(args, _repo(args)):
        return 2
    out = args.out
    if out is None:
        out = Path(tempfile.mkdtemp(prefix="merlin-oot-", dir=os.environ.get(SCRATCH_ENV) or None))
    else:
        try:
            out.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            print(f"error: cannot create output directory: {exc}")
            return 2
    jobs = execution.jobs_for(args.count)
    with _without(HIDDEN_ENV), _candidate(args) as repo:
        try:
            report = cpu.run_at(
                cpu.priority(cpu_pool.CHECK), execution.run, repo, cpus=jobs, label=f"oot_run {out.name}",
                count=args.count, seed=agent_seed(args.seed), families=_families(args), sandbox=True, out=out,
                timeout_s=TIMEOUT_S, max_dim=args.max_dim, isa=args.isa, jobs=jobs, **_simulator(args),
            )  # fmt: skip
        except (execution.ToolsMissing, RuntimeError, ValueError) as exc:
            print(f"error: {exc}")
            return 2
    verdict = execution.verdict(report)
    programs = []
    for r in report.results:
        dest = out / r.program
        files = {"harness": dest / "harness.c", "log": dest / f"{report.engine}.log", "compile": dest / "compile"}
        programs.append(
            {**({"diagnostics": failure_graphs(dest)} if not r.passed else {}), "program": r.program, "family": r.family, "shape": r.shape, "passed": r.passed, "detail": r.detail,
             "cycles": r.cycles, **{k: str(p) for k, p in files.items() if p.exists()}}
        )  # fmt: skip
    summary = (f"{verdict['counts']['passed']}/{len(report.results)} programs correct on {report.engine} "
               f"(seed {args.seed}){execution.unmeasured(verdict['checks'])}")  # fmt: skip
    if verdict["metrics"]["fidelity"] == "cycle-approx":
        summary += "; cycles are cycle-approx estimates, not measurements"
    print(json.dumps({"passed": verdict["passed"], "summary": summary, "build_error": report.build_error,
                      "counts": verdict["counts"], "not_measured": verdict["not_measured"],
                      "metrics": verdict["metrics"], "out": str(out), "programs": programs}, indent=1))  # fmt: skip
    return 0 if verdict["passed"] else 1


def _compare(args) -> int:
    """The workspace's compiler against a copy without one pass, on the same programs, engine and seed."""
    from merlin.agent.nodes.steps.snapshot import IGNORE
    from merlin.common import cache
    from merlin.oot.cli import _families, _repo
    from merlin.oot.engines import declarations
    from merlin.oot.grading import run as execution
    from merlin.oot.grading import versions
    from merlin.oot.repository.hooks import without_pass
    from merlin.oot.repository.manifest import SHARED_COMMANDS, load

    if not 1 <= args.count <= COMPARE_COUNT or not 1 <= args.max_dim <= COMPARE_DIM:
        print(f"error: count must be 1..{COMPARE_COUNT} and max_dim 1..{COMPARE_DIM}")
        return 2
    repo = _repo(args)
    if not _timing_request(args, repo):
        return 2
    fidelity = args.fidelity or (None if args.engine else "cycle-approx")
    jobs = execution.jobs_for(2 * args.count)
    feedback = {}
    scratch = tempfile.TemporaryDirectory(prefix="merlin-oot-compare-", dir=os.environ.get(SCRATCH_ENV) or None)
    with scratch as tmp, _without(HIDDEN_ENV):
        out = Path(tmp)
        try:
            other = cache.copy_tree(repo, out / "without", ignore=IGNORE)
            without_pass(other, args.without)
            manifest = load(repo)
            inspect = args.schedule_design is not None and any(d.name == SHARED_COMMANDS for d in manifest.dialects)
            grading = cpu.run_at(
                cpu.priority(cpu_pool.CHECK), versions.grade, [f"without={other}", f"with={repo}"], cpus=jobs,
                label=f"oot_compare {out.name}", engine=args.engine, fidelity=fidelity, count=args.count,
                seed=agent_seed(args.seed), families=_families(args), sandbox=True, out=out / "runs",
                timeout_s=TIMEOUT_S, max_dim=args.max_dim, isa=args.isa, jobs=jobs, keep=inspect,
            )  # fmt: skip
            engine = declarations.option(declarations.sims_dir(manifest.target), grading.reports[0].engine)
            if inspect:
                from merlin.oot.grading.schedule_feedback import compare_schedules

                feedback["schedule"] = cpu.run_at(cpu.priority(cpu_pool.CHECK), compare_schedules,
                                                  grading, args.schedule_design, label="paired schedule replay")
        except (execution.ToolsMissing, RuntimeError, ValueError, OSError) as exc:
            print(f"error: {exc}")
            return 2
    comparison, report = grading.comparison(), grading.reports[0]
    noise = engine.run.get("placement_cycles")
    print(json.dumps({**versions.decide(grading, noise or 0), "pass": args.without, "engine": report.engine,
                      "fidelity": report.fidelity, "noise_cycles": noise if noise is not None else "not measured",
                      "speedup": comparison["speedup"]["with"],
                      "cycles": comparison["cycles"], "seed": args.seed, **feedback}, indent=1))
    return 0


def _timing_request(args, repo: Path) -> bool:
    """Constrain agent numerical execution to timing models and RTL."""
    fidelity = args.fidelity
    if args.engine:
        from merlin.oot.engines import ToolsMissing, declarations
        from merlin.oot.repository.manifest import load

        try:
            directory = declarations.sims_dir(load(repo).target)
            fidelity = declarations.option(directory, args.engine).fidelity
        except (ToolsMissing, ValueError, OSError) as exc:
            print(f"error: {exc}")
            return False
    if fidelity == "fpga-sim":
        print("error: FPGA execution is available in final grader tiers only")
        return False
    if fidelity == "functional":
        print("error: use cycle-approx for outputs and cycles, or cycle-accurate for small RTL checks")
        return False
    return True
