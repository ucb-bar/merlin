"""The out-of-tree repository format: check the layout, probe the compiler and execute its output (``merlin oot``).

The broker serves these actions through :func:`register`: ``check`` is ``merlin oot``'s
own subcommand; ``probe`` and ``run`` are bounded for the agent. Both compile under
``codex sandbox`` (hiding the broker's ``--deny`` paths) and draw programs from the
agent's own seed space, so no call reproduces a grader's held-out programs; ``run``
executes at most :data:`MAX_COUNT` small programs, on any registered local engine (``spike-timing``
gives approximate cycles mid-turn; graded cycles come from the RTL); an ``fpga`` engine is
refused, since the machine's one FPGA serves final tiers only. The variables that select held-out
programs or the baseline are removed from their environment (:data:`HIDDEN_ENV`), and
they never read them.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

MAX_COUNT, MAX_DIM, TIMEOUT_S = 4, 32, 120.0
PUBLIC_SEED = 0
# Agent seeds draw from [2^30, 2^31); evaluation seeds must lie below 2^30 (RunConfig.validate).
SEED_SPACE = 2**30
HIDDEN_ENV = ("MERLIN_EVAL_SEED", "MERLIN_BASELINE", "MERLIN_FINAL", "MERLIN_ALLOW_FPGA")

TOOLS = (
    ToolSpec(
        name="oot",
        summary="Check the merlin.oot.v1 layout of the compiler repository, compile unseen programs through it "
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
                ),
            ),
            Action(
                "oot_run",
                "Compile a few programs, run the generated code on an engine and compare every output element "
                "with the reference. Returns each program's result and its harness, log and compile directory. "
                "Engines: spike (functional; its cycles are not timing), spike-timing (Spike plus a timing model; runs "
                "in milliseconds; its cycles are APPROXIMATE estimates, not measurements, with busy cycles per unit "
                "and instruction classes in metrics.profile_by_program) and verilator (the RTL: exact cycles, slow). "
                "Both Spike engines run Gemmini's Spike model, which rejects some code the RTL runs correctly; "
                "the RTL decides correctness and graded cycles.",
                ("run",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("engine", "str", "spike, spike-timing (approximate cycles) or verilator (default spike)"),
                    Param("count", "int", f"number of programs, at most {MAX_COUNT} (default 2)"),
                    Param("seed", "int", f"which programs (default {PUBLIC_SEED}); the same seed draws the same ones"),
                    Param("families", "str", "program families, comma-separated (default: the manifest's)"),
                    Param("max_dim", "int", f"largest m, k or n, at most {MAX_DIM} (default 16)"),
                    Param("isa", "str", "spike --isa, e.g. rv64gcv for vector code"),
                ),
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


def agent_seed(seed: int | None) -> int:
    """Map the agent's seed into [2^30, 2^31), where no evaluation seed lies (config refuses them)."""
    return SEED_SPACE + (PUBLIC_SEED if seed is None else seed) % SEED_SPACE


def _probe(args) -> int:
    from merlin.oot.cli import _probe as probe

    args.seed, args.sandbox = agent_seed(args.seed), True
    with _without(HIDDEN_ENV):
        return probe(args)


@contextlib.contextmanager
def _without(names: tuple[str, ...]):
    saved = {n: os.environ.pop(n) for n in names if n in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _run(args) -> int:
    from merlin.oot import run as execution
    from merlin.oot.cli import _families, _repo

    if not 1 <= args.count <= MAX_COUNT or not 1 <= args.max_dim <= MAX_DIM:
        print(f"error: count must be 1..{MAX_COUNT} and max_dim 1..{MAX_DIM}")
        return 2
    from merlin.oot import engines

    if args.engine in engines.names() and engines.get(args.engine).fidelity == "fpga":
        print(f"error: {args.engine} runs on the machine's single FPGA, in final grader tiers only")
        return 2
    out = Path(tempfile.mkdtemp(prefix="merlin-oot-run-"))
    with _without(HIDDEN_ENV):
        try:
            report = execution.run(
                _repo(args), engine=args.engine, count=args.count, seed=agent_seed(args.seed),
                families=_families(args), sandbox=True, out=out, timeout_s=TIMEOUT_S, max_dim=args.max_dim,
                isa=args.isa,
            )  # fmt: skip
        except (execution.ToolsMissing, RuntimeError, ValueError) as exc:
            print(f"error: {exc}")
            return 2
    verdict = execution.verdict(report)
    programs = []
    for r in report.results:
        dest = out / r.program
        files = {"harness": dest / "harness.c", "log": dest / f"{args.engine}.log", "compile": dest / "compile"}
        programs.append(
            {"program": r.program, "family": r.family, "shape": r.shape, "passed": r.passed, "detail": r.detail,
             "cycles": r.cycles, **{k: str(p) for k, p in files.items() if p.exists()}}
        )  # fmt: skip
    correct = sum(r.passed for r in report.results)
    summary = f"{correct}/{len(report.results)} programs correct on {args.engine} (seed {args.seed})"
    if verdict["metrics"]["fidelity"] == "approximate":
        summary += "; cycles are approximate estimates, not measurements"
    print(json.dumps({"passed": verdict["passed"], "summary": summary, "build_error": report.build_error,
                      "metrics": verdict["metrics"], "out": str(out), "programs": programs}, indent=1))  # fmt: skip
    return 0 if verdict["passed"] else 1
