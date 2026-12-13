"""The out-of-tree repository format: check the layout, probe the compiler and execute its output (``merlin oot``).

The broker serves these actions through :func:`register`: ``check`` is ``merlin oot``'s
own subcommand; ``probe``, ``offload`` and ``run`` are bounded for the agent. All compile under
``codex sandbox`` (hiding the broker's ``--deny`` paths) and draw programs from the
agent's own seed space, so no call reproduces a grader's held-out programs; ``run``
executes at most :data:`MAX_COUNT` small programs, at any fidelity level the design declares below
``fpga-sim`` (``cycle-approx`` gives estimated cycles mid-turn; graded cycles come from
``cycle-accurate``), or on one declared engine by name; ``fpga-sim`` is refused, since the
machine's one FPGA serves final tiers only. Only the design's own declarations are used: the
agent cannot point a run at another ``sims/`` directory. The variables that select held-out
programs or the baseline are removed from their environment (:data:`HIDDEN_ENV`), and
they never read them.

``run`` may also go to the background (``wait: false``): the broker queues it as a job on a
snapshot of the repository and returns a job id; ``oot_status`` and ``oot_result`` report on it
(:mod:`merlin.agent.nodes.tools.jobs`). Either way the run takes the shared CPU allowance at the
session's class (``$MERLIN_CPU_PRIORITY``, ``CHECK`` for the agent; :mod:`merlin.agent.nodes.cpu`),
and its outputs go to the session's scratch directory (``$MERLIN_AGENT_SCRATCH``) when there is one.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path

from merlin.agent.nodes import cpu
from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport
from merlin.agent.nodes.tools.jobs import MAX_WAIT_S, SCRATCH_ENV
from merlin.common import cpu_pool

MAX_COUNT, MAX_DIM, TIMEOUT_S = 4, 32, 120.0
PUBLIC_SEED = 0
# Agent seeds draw from [2^30, 2^31); evaluation seeds must lie below 2^30 (RunConfig.validate).
SEED_SPACE = 2**30
HIDDEN_ENV = ("MERLIN_EVAL_SEED", "MERLIN_BASELINE", "MERLIN_FINAL", "MERLIN_ALLOW_FPGA")

TOOLS = (
    ToolSpec(
        name="oot",
        summary="Check the merlin.oot layout of the compiler repository, compile unseen programs through it "
        "and execute what it generates.",
        transport=Transport.BROKER,
        module=__name__,
        actions=(
            Action(
                "oot_check_public",
                "Compile the current workspace and check the experiment's public case. Returns the grader verdict.",
                ("check-public",),
                (Param("public_check", "path", "operator-supplied public grader", required=True),),
                requires_binding="public_check",
            ),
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
                ),
            ),
            Action(
                "oot_offload",
                "Compile freshly drawn programs and run each on Spike with every accelerator command skipped: "
                "reports how many commands forward() issued and how many output elements are right without them. "
                "A program that issues none, or whose outputs are mostly right anyway, computed on the host core.",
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
                "Pick a fidelity level (the design's first available simulator for it runs; metrics.engine names "
                "it): functional (Spike; its cycles are not timing), cycle-approx (Spike plus a timing model; runs "
                "in milliseconds; its cycles are ESTIMATES, not measurements, with busy cycles per unit and "
                "instruction classes in metrics.profile_by_program) or cycle-accurate (the RTL: exact cycles, slow). "
                "Or name one engine (spike, spike-timing, verilator, gsim). The Spike-based levels execute each "
                "accelerator command at once, so code that races the accelerator (such as returning before the "
                "final fence) can pass there and fail on the RTL; the RTL decides correctness and graded cycles.Slow levels (cycle-accurate) can take minutes: pass wait=false to submit the run as "
                "a background job on a snapshot of the repository as it is now, keep working, and collect it with "
                "oot_result (oot_status shows whether it is queued, with its place in the queue, or running). A few "
                "jobs run at once; more wait their turn. Jobs end with your turn.",
                ("run",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("fidelity", "str", "functional, cycle-approx or cycle-accurate (default functional)"),
                    Param("engine", "str", "one declared engine instead of a level (spike, spike-timing, verilator, "
                          "gsim)"),
                    Param("count", "int", f"number of programs, at most {MAX_COUNT} (default 2)"),
                    Param("seed", "int", f"which programs (default {PUBLIC_SEED}); the same seed draws the same ones"),
                    Param("families", "str", "program families, comma-separated (default: the manifest's)"),
                    Param("max_dim", "int", f"largest m, k or n, at most {MAX_DIM} (default 16)"),
                    Param("isa", "str", "spike --isa, e.g. rv64gcv for vector code"),
                ),
                background=True,
            ),
            Action(
                "oot_status",
                "State of background oot_run jobs: queued (with position in the queue), running, or done; with "
                "how many run at once and how busy the machine is. Without job, every job of this session.",
                (),
                (Param("job", "str", "a job id from oot_run(wait=false) (default: all jobs)"),),
                job="status",
            ),
            Action(
                "oot_result",
                "The result of a background oot_run job, the same reply oot_run gives when it waits. If the job is "
                "not done within wait_s seconds, returns its status instead; call again later.",
                (),
                (
                    Param("job", "str", "a job id from oot_run(wait=false)", required=True),
                    Param("wait_s", "int", f"seconds to wait for it to finish, at most {MAX_WAIT_S} (default 60; "
                          "0 only looks)"),
                ),
                job="result",
            ),
        ),
    ),
)


def register(commands) -> None:
    """``merlin oot``'s subcommands, with ``run`` replaced by the agent's bounded version."""
    from merlin.oot import cli

    cli.register(commands)
    public = commands.add_parser("check-public", help="run the experiment's bound public check")
    public.add_argument("--public-check", type=Path, required=True)
    public.set_defaults(func=_check_public)
    commands.choices["probe"].set_defaults(func=_probe, seed=PUBLIC_SEED)
    commands.choices["run"].set_defaults(func=_run, count=2, max_dim=16, seed=PUBLIC_SEED)
    commands.choices["offload"].set_defaults(func=_offload, count=2, max_dim=16, seed=PUBLIC_SEED)


def agent_seed(seed: int | None) -> int:
    """Map the agent's seed into [2^30, 2^31), where no evaluation seed lies (config refuses them)."""
    return SEED_SPACE + (PUBLIC_SEED if seed is None else seed) % SEED_SPACE


def _check_public(args) -> int:
    from merlin.agent.config import GradeTier
    from merlin.agent.nodes.steps.grade import CommandGrader

    checker = args.public_check
    tier = GradeTier("public", ("{python}", str(checker), "--public"), checker.parent, 240)
    grader = CommandGrader(tier, env=cpu.env(cpu_pool.CHECK))
    with _without(HIDDEN_ENV), tempfile.TemporaryDirectory() as work:
        result = grader.grade(Path.cwd(), 0, Path(work))
    print(json.dumps(result.to_dict()))
    return 2 if result.error else int(not result.passed)


def _probe(args) -> int:
    from merlin.oot.cli import _probe as probe

    args.seed, args.sandbox = agent_seed(args.seed), True
    with _without(HIDDEN_ENV):
        return probe(args)


def _offload(args) -> int:
    from merlin.oot.cli import _offload as offload

    if not 1 <= args.count <= MAX_COUNT or not 1 <= args.max_dim <= MAX_DIM:
        print(f"error: count must be 1..{MAX_COUNT} and max_dim 1..{MAX_DIM}")
        return 2
    args.seed, args.sandbox, args.out = agent_seed(args.seed), True, None
    with _without(HIDDEN_ENV):
        return offload(args)


@contextlib.contextmanager
def _without(names: tuple[str, ...]):
    saved = {n: os.environ.pop(n) for n in names if n in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _run(args) -> int:
    from merlin.oot.cli import _families, _repo, _simulator
    from merlin.oot.grading import run as execution

    if not 1 <= args.count <= MAX_COUNT or not 1 <= args.max_dim <= MAX_DIM:
        print(f"error: count must be 1..{MAX_COUNT} and max_dim 1..{MAX_DIM}")
        return 2
    args.sims = args.design = None  # only the design's own declarations: a sims/ file names what gets executed
    if _fpga(args, _repo(args)):
        print(f"error: {args.engine or args.fidelity} runs on the machine's single FPGA, in final grader tiers only")
        return 2
    out = Path(tempfile.mkdtemp(prefix="merlin-oot-run-", dir=os.environ.get(SCRATCH_ENV) or None))
    jobs = execution.jobs_for(args.count)
    with _without(HIDDEN_ENV):
        try:
            report = cpu.run_at(
                cpu.priority(cpu_pool.CHECK), execution.run, _repo(args), cpus=jobs, label=f"oot_run {out.name}",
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
            {"program": r.program, "family": r.family, "shape": r.shape, "passed": r.passed, "detail": r.detail,
             "cycles": r.cycles, **{k: str(p) for k, p in files.items() if p.exists()}}
        )  # fmt: skip
    correct = sum(r.passed for r in report.results)
    summary = f"{correct}/{len(report.results)} programs correct on {report.engine} (seed {args.seed})"
    if verdict["metrics"]["fidelity"] == "cycle-approx":
        summary += "; cycles are cycle-approx estimates, not measurements"
    print(json.dumps({"passed": verdict["passed"], "summary": summary, "build_error": report.build_error,
                      "metrics": verdict["metrics"], "out": str(out), "programs": programs}, indent=1))  # fmt: skip
    return 0 if verdict["passed"] else 1


def _fpga(args, repo: Path) -> bool:
    """Whether the run asks for the FPGA: the ``fpga-sim`` level, or an engine declared at that level."""
    if args.fidelity == "fpga-sim":
        return True
    if not args.engine:
        return False
    from merlin.oot.engines import ToolsMissing, declarations
    from merlin.oot.repository.manifest import load

    try:
        return declarations.option(declarations.sims_dir(load(repo).target), args.engine).fidelity == "fpga-sim"
    except (ToolsMissing, ValueError, OSError):
        return False  # not declared: the run itself says so
