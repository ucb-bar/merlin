"""The out-of-tree repository format: check the layout, probe the compiler and execute its output (``merlin oot``).

The broker serves these actions through :func:`register`: ``check`` is ``merlin oot``'s
own subcommand; ``probe``, ``offload`` and ``run`` are bounded for the agent. All compile under
``codex sandbox`` (hiding the broker's ``--deny`` paths) and draw programs from the
agent's own seed space, so no call reproduces a grader's held-out programs; ``run``
executes at most :data:`MAX_COUNT` small programs or :data:`MAX_LAYERS` of the size of a layer (:data:`MAX_RTL_COUNT` on the RTL), at any fidelity level the design declares below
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
from types import SimpleNamespace

from merlin.agent.nodes import cpu
from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport
from merlin.agent.nodes.tools.jobs import MAX_WAIT_S, SCRATCH_ENV
from merlin.common import cpu_pool

MAX_COUNT, MAX_DIM, TIMEOUT_S = 40, 96, 120.0
MAX_PRODUCT_DIM, LARGE_TIMEOUT_S = 2048, 600.0      # for images with large matrix products
MAX_RTL_COUNT = 4
MAX_LAYERS, MAX_FORM, MAX_LAYER = 4, 512, 4096
RTL_TIMEOUT_S = 900.0  # the RTL needs minutes for a program that Spike finishes in a second
PUBLIC_SEED = 0
# Agent seeds draw from [2^30, 2^31); evaluation seeds must lie below 2^30 (RunConfig.validate).
SEED_SPACE = 2**30
HIDDEN_ENV = ("MERLIN_EVAL_SEED", "MERLIN_BASELINE", "MERLIN_BASELINE_RECEIPTS", "MERLIN_FINAL", "MERLIN_ALLOW_FPGA")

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
                "accelerator command at once, so check completion against RTL when qualifying a schedule. "
                f"Slow levels (cycle-accurate) can take minutes: a program is stopped after {RTL_TIMEOUT_S:.0f} s there and "
                f"after {TIMEOUT_S:.0f} s on the other levels. Pass wait=false to submit the run as "
                "a background job on a snapshot of the repository as it is now, keep working, and collect it with "
                "oot_result (oot_status shows whether it is queued, with its place in the queue, or running). A few "
                "jobs run at once; more wait their turn. Jobs end with your turn. Pass an out directory inside "
                "the workspace to inspect generated files. Omitting out keeps those files in broker scratch.",
                ("run",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("fidelity", "str", "functional, cycle-approx or cycle-accurate (default functional)"),
                    Param("engine", "str", "one declared engine instead of a level (spike, spike-timing, verilator, "
                          "gsim)"),
                    Param("count", "int", f"number of programs, at most {MAX_COUNT}, or {MAX_RTL_COUNT} on the RTL "
                          "(default 2)"),
                    Param("seed", "int", f"which programs (default {PUBLIC_SEED}); the same seed draws the same ones"),
                    Param("families", "str", "program families, comma-separated (default: the manifest's)"),
                    Param("max_dim", "int", f"largest m, k or n, at most {MAX_DIM} (default 16). For at most {MAX_LAYERS} programs "
                          f"up to {MAX_FORM}, or {MAX_LAYER} with families=dispatch_operation, which then draws one large product each"),
                    Param("only", "str", "with families=dispatch_operation: draw from these ISA operations only, comma-separated"),
                    Param("isa", "str", "spike --isa, e.g. rv64gcv for vector code"),
                    Param("out", "out", "new workspace directory for harness, compile artifacts and logs, such as .tmp/replay"),
                ),
                background=True,
            ),
            Action(
                "oot_tiles",
                "For a compiler whose manifest lists tile mappings: compile programs of one to six device tiles, run them on "
                "a simulator and compare every bit. For each mapping one more program multiplies matrices of several tiles, "
                "which the host cuts and puts together. These are the kinds of programs that `merlin oot tiles` grades, with "
                "operands from your own seed. With timing (cycle-approx, cycle-accurate) metrics.utilization_by_program is "
                "the share of the cycles that the multiplications need at least. Pass wait=false for cycle-accurate, as in "
                "oot_run.",
                ("tiles",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("fidelity", "str", "functional, cycle-approx or cycle-accurate (default functional)"),
                    Param("engine", "str", "one declared engine instead of a level"),
                    Param("mappings", "str", "some of the manifest's tile mappings, comma-separated (default: all)"),
                    Param("seed", "int", f"which operands (default {PUBLIC_SEED})"),
                    Param("out", "out", "new workspace directory for harness, compile artifacts and logs, such as .tmp/tiles"),
                ),
                background=True,
            ),
            Action(
                "oot_modules",
                "Compile whole captured programs, such as a normalization or a small transformer layer, run them on a "
                "simulator and compare every output. The host computes what is not placed. Without programs all of the "
                "bundle run, at about ten seconds each, so name the ones that you work on, or pass wait=false. The directory of "
                "a program has compile/input.interface.mlir, the input that the compiler got.",
                ("modules",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("programs", "str", "names, comma-separated (default: all)"),
                    Param("fidelity", "str", "functional, cycle-approx or cycle-accurate (default functional)"),
                    Param("engine", "str", "one declared engine instead of a level"),
                    Param("out", "out", "new workspace directory for compile artifacts and logs, such as .tmp/modules"),
                    Param("bundle", "path", "the captured programs", required=True),
                ),
                background=True,
                requires_bound=("bundle",),
            ),
            Action(
                "oot_images",
                "For a compiler that emits device images: compile programs, run their images on the simulator that the "
                "grader uses and compare the outputs. Give a panel of example programs, all of it or some names, or "
                "a placed MLIR program of your own, whose inputs are drawn from the seed and whose expected outputs come "
                "from the arithmetic in its placed functions, or a number of operations: then programs of the ISA operations "
                "in the manifest are drawn from the seed, first one for each. Returns the result of each program: the first problem and "
                "the cycles. The out directory keeps the input, the compiler's output and the files of the run "
                "(verification.json with the simulator's command line, reports, memories, traces).",
                ("images",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("panel", "path", "panel.json of the example programs"),
                    Param("names", "str", "programs of the panel, comma-separated (default: all)"),
                    Param("program", "path", "a placed MLIR program instead of a panel"),
                    Param("operations", "int", f"draw this many programs of ISA operations instead, at most {MAX_COUNT}"),
                    Param("only", "str", "draw the operations from these names of the manifest only, comma-separated"),
                    Param("max_dim", "int", f"with operations: matrix products of up to this many rows, columns and depth, at "
                          f"most {MAX_PRODUCT_DIM} (default: three tiles)"),
                    Param("seed", "int", f"inputs of your own program, or which operations (default {PUBLIC_SEED})"),
                    Param("interlocked", "bool", "let the simulator wait at hazards that otherwise are errors; an image "
                          "that needs this is not correct"),
                    Param("out", "out", "new workspace directory for the files, such as .tmp/images"),
                    Param("checker", "path", "the evaluator's image checker", required=True),
                    Param("runner", "path", "the evaluator's simulator", required=True),
                ),
                background=True,
                requires_bound=("checker", "runner"),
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
    commands.choices["probe"].set_defaults(func=_probe, seed=PUBLIC_SEED)
    commands.choices["run"].set_defaults(func=_run, count=2, max_dim=16, seed=PUBLIC_SEED)
    commands.choices["tiles"].set_defaults(func=_tiles, seed=PUBLIC_SEED)
    commands.choices["offload"].set_defaults(func=_offload, count=2, max_dim=16, seed=PUBLIC_SEED)
    modules = commands.add_parser("modules")
    modules.add_argument("repo", type=Path, nargs="?")
    modules.add_argument("--programs")
    cli._simulator_options(modules, "functional")
    modules.add_argument("--out", type=Path)
    modules.add_argument("--bundle", type=Path, required=True)
    modules.set_defaults(func=_modules, seed=PUBLIC_SEED)
    images = commands.add_parser("images")
    images.add_argument("repo", type=Path, nargs="?")
    source = images.add_mutually_exclusive_group(required=True)
    source.add_argument("--panel", type=Path)
    source.add_argument("--program", type=Path)
    source.add_argument("--operations", type=int)
    images.add_argument("--names")
    images.add_argument("--only")
    images.add_argument("--max-dim", type=int, default=0)
    images.add_argument("--seed", type=int, default=PUBLIC_SEED)
    images.add_argument("--interlocked", action="store_true")
    images.add_argument("--out", type=Path)
    for name in ("checker", "runner"):
        images.add_argument(f"--{name}", type=Path, required=True)
    images.set_defaults(func=_images)


def agent_seed(seed: int | None) -> int:
    """Map the agent's seed into [2^30, 2^31), where no evaluation seed lies (config refuses them)."""
    return SEED_SPACE + (PUBLIC_SEED if seed is None else seed) % SEED_SPACE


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


def _output(out: Path | None, label: str) -> Path:
    """A new directory: the one the agent names, else one in the scratch directory of the session."""
    if out is None:
        return Path(tempfile.mkdtemp(prefix=f"merlin-oot-{label}-", dir=os.environ.get(SCRATCH_ENV) or None))
    out.mkdir(parents=True, exist_ok=False)
    return out


def _images(args) -> int:
    from merlin.oot.cli import _repo
    from merlin.oot.grading import image_panel

    design = os.environ.get("MERLIN_OOT_DESIGN")
    if not design:
        print("error: the run must supply a target design")
        return 2
    try:
        out = _output(args.out, "images")
        options = {"interlocked": args.interlocked, "timeout": LARGE_TIMEOUT_S if args.max_dim or args.program else TIMEOUT_S}
        evaluator = design, args.checker, args.runner, out / "runs"
        with _without(HIDDEN_ENV):
            if args.operations:
                if not 1 <= args.operations <= MAX_COUNT:
                    raise ValueError(f"operations must be 1..{MAX_COUNT}")
                if not 0 <= args.max_dim <= MAX_PRODUCT_DIM:
                    raise ValueError(f"max_dim must be 1..{MAX_PRODUCT_DIM}")
                only = tuple(name.strip() for name in args.only.split(",")) if args.only else ()
                results = image_panel.grade_operations(_repo(args), *evaluator, count=args.operations,
                                                       seed=agent_seed(args.seed), max_dim=args.max_dim, only=only, **options)["cases"]
            elif args.program:
                results = {"program": image_panel.try_program(_repo(args), args.program.read_text(), *evaluator,
                                                              seed=args.seed, **options)}
            else:
                names = [name.strip() for name in args.names.split(",")] if args.names else None
                results = image_panel.grade(_repo(args), args.panel, *evaluator, names=names, **options)["cases"]
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    programs = [{"program": name, "passed": row["passed"], "detail": row["summary"], "cycles": row["cycles"],
                 "files": str(out / "runs" / name)} for name, row in results.items()]
    correct = sum(row["passed"] for row in programs)
    print(json.dumps({"passed": correct == len(programs), "summary": f"{correct}/{len(programs)} programs correct",
                      "programs": programs}, indent=1))
    return 0 if correct == len(programs) else 1


def _run(args) -> int:
    from merlin.oot.cli import _families, _only
    from merlin.oot.grading import run as execution

    if not (1 <= args.count <= MAX_COUNT and 1 <= args.max_dim <= MAX_DIM):
        largest = MAX_LAYER if _families(args) == ("dispatch_operation",) else MAX_FORM
        if not (1 <= args.count <= MAX_LAYERS and MAX_DIM < args.max_dim <= largest):
            print(f"error: count must be 1..{MAX_COUNT} and max_dim 1..{MAX_DIM}, or for large products 1..{MAX_LAYERS} and "
                  f"{MAX_DIM + 1}..{largest}")
            return 2

    def work(repo, *, priority, **options):
        report = execution.run(repo, count=args.count, families=_families(args), max_dim=args.max_dim, only=_only(args), isa=args.isa,
                               priority=priority, **options)
        return report, execution.verdict(report)

    return _execute(args, "run", args.count, work)


def _tiles(args) -> int:
    from merlin.oot.grading import tile_programs

    def work(repo, *, priority, **options):
        report, least = tile_programs.grade(repo, mappings=args.mappings.split(",") if args.mappings else None,
                                            priority=priority, **options)
        return report, tile_programs.verdict(report, least)

    return _execute(args, "tiles", MAX_RTL_COUNT, work)


def _modules(args) -> int:
    """Whole programs of the bundle that the experiment names. A capture in the formats of the device is compared with the
    arithmetic of its placed functions, as the grader does."""
    from merlin.api import load_bundle
    from merlin.oot.grading import phase

    bundle = load_bundle(args.bundle)
    names = [name.strip() for name in args.programs.split(",")] if args.programs else [p.name for p in bundle.programs]

    def work(repo, *, priority, seed, **options):
        result = phase.qualify_phase(repo, args.bundle, program=",".join(names), priority=priority,
                                     placed_arithmetic=bundle.format == "as_authored", **options)
        ran = [SimpleNamespace(program=row["name"], family="module", shape={}, passed=row["passed"], detail=row["detail"],
                               cycles=(result["metrics"].get("cycles_by_program") or {}).get(row["name"]), folder=f"phase-{index}")
               for index, row in enumerate(result["checks"])]
        return SimpleNamespace(results=ran, engine=result["engine"], build_error=None), result

    return _execute(args, "modules", len(names), work)


def _execute(args, label, count, work) -> int:
    """Run programs on a simulator and print each one's result. ``work`` returns the report and its verdict."""
    from merlin.oot.cli import _repo, _simulator
    from merlin.oot.grading import run as execution

    args.sims = args.design = None  # only the design's own declarations: a sims/ file names what gets executed
    level = _level(args, _repo(args))
    if level == "fpga-sim":
        print(f"error: {args.engine or args.fidelity} runs on the machine's single FPGA, in final grader tiers only")
        return 2
    if level == "cycle-accurate" and count > MAX_RTL_COUNT:
        print(f"error: count must be 1..{MAX_RTL_COUNT} on the RTL")
        return 2
    try:
        out = _output(args.out, label)
    except OSError as exc:
        print(f"error: cannot create output directory: {exc}")
        return 2
    jobs, limit = execution.jobs_for(count), RTL_TIMEOUT_S if level == "cycle-accurate" else TIMEOUT_S
    with _without(HIDDEN_ENV):
        try:
            report, verdict = cpu.run_at(
                cpu.priority(cpu_pool.CHECK), work, _repo(args), cpus=jobs, label=f"oot_{label} {out.name}",
                seed=agent_seed(args.seed), sandbox=True, out=out, timeout_s=limit, jobs=jobs, **_simulator(args),
            )  # fmt: skip
        except (execution.ToolsMissing, RuntimeError, ValueError) as exc:
            print(f"error: {exc}")
            return 2
    programs = []
    for r in report.results:
        dest = out / getattr(r, "folder", r.program)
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


def _level(args, repo: Path) -> str | None:
    """The fidelity level the run asks for, or the one that declares its engine; None if no level declares it."""
    if not args.engine:
        return args.fidelity or "functional"
    from merlin.oot.engines import ToolsMissing, declarations
    from merlin.oot.repository.manifest import load

    try:
        return declarations.option(declarations.sims_dir(load(repo).target), args.engine).fidelity
    except (ToolsMissing, ValueError, OSError):
        return None  # not declared: the run itself says so
