"""The architect: the coordinator that owns a run.

It is code, not a model, so every run is reproducible and comparable:

1. **Grant.** Resolve the experiment (level plus ablation) into the tools the
   agents receive, refuse to start if a granted tool cannot be served here, and
   record the grant with the run.
2. **Staff.** Open one Codex session per role the loop names
   (:mod:`merlin.agent.subagents`), each with its own sandbox, tools and thread.
3. **Run.** Every round, check the budgets, then run the loop's steps in order
   (:mod:`merlin.agent.loops`) until a step returns a stop reason. The steps after
   ``Record`` (``Version``, ``Decide``) need the round's verdict: they run when the
   round is *decided*, at once when grading blocks, and in round order, as soon as a
   decision needs them, when rounds are graded in the background (``grader.background``,
   :mod:`merlin.agent.nodes.steps.background`). The decisions are the same either way;
   rounds the author ran past a stopping decision are kept apart as ``overrun``.
4. **Record.** Checkpoint after every round, so ``resume`` continues an
   interrupted run, and write ``summary.json`` when it stops.
5. **Final grade.** When the run stops, grade the final tiers once on the best
   round (``state.best_round``; the last graded round when there is none). Their
   result is recorded, never fed back and never part of a stop decision, so the
   held-out checks stay held out. A compiler run then tags that round's files as
   ``version-<n>`` (and, with ``stage``, tags the round's commit with the stage name).

Agents never grade, audit or stop themselves: grading runs outside their sandbox
on a snapshot, and the stop rules are applied here, not by the agent.

Merlin's own source is hidden from every agent at every level. Merlin tools reach
the agent only through the broker, which serves exactly the granted actions.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from merlin.agent import experiments, loops
from merlin.agent.codex import Runner, create_runner
from merlin.agent.codex import version as codex_version
from merlin.agent.codex.tools import Toolset, install_skills
from merlin.agent.codex.transcript import write_json
from merlin.agent.config import GradeTier, RunConfig
from merlin.agent.experiments import Grant
from merlin.agent.loops import Loop
from merlin.agent.nodes.steps import snapshot as snapshots
from merlin.agent.nodes.steps.background import Grades, Result, fill
from merlin.agent.nodes.steps.base import RETRY, RoundContext, log
from merlin.agent.nodes.steps.decide import StopReason, before_round, shortfall_key, turn_seconds
from merlin.agent.nodes.steps.grade import Ladder, Verdict, check_kernel_fixtures, ladder_from_tiers
from merlin.agent.nodes.steps.snapshot import IGNORE
from merlin.agent.nodes.tools import (
    TOOLS,
    BrokerLaunch,
    Transport,
    skill_tool,
    toolset,
    unavailable,
    unbindable,
)
from merlin.agent.prices import cost
from merlin.agent.state import CHECKPOINT, STATE_FILE, RoundRecord, RunState
from merlin.agent.subagents import ROLES, Session
from merlin.common import cache, disk
from merlin.common import experiment as experiment_record
from merlin.common.digest import sha256_file
from merlin.common.paths import read_dotenv, repo_root
from merlin.oot.repository import layout, provenance, scaffold, versions


class RunError(RuntimeError):
    pass


@dataclass
class RunResult:
    reason: StopReason
    state: RunState
    grant: Grant

    @property
    def converged(self) -> bool:
        return self.reason.converged

    @property
    def exit_code(self) -> int:
        return self.reason.exit_code

    @property
    def final_passed(self) -> bool | None:
        """The final tiers' result; None when there are none or they were skipped."""
        return (self.state.final or {}).get("passed")

    @property
    def final_fraction(self) -> float | None:
        return (self.state.final or {}).get("fraction")


#: What the ``optimized`` compiler profile leaves readable: the library and the modules it imports.
LIBRARY_PACKAGES = frozenset({"__init__.py", "common", "compiler", "contracts", "infra", "runtime", "tools",
                              "verification"})


def merlin_source() -> Path:
    """The Merlin package directory, hidden from agents so levels and ablations hold."""
    return Path(importlib.import_module("merlin").__file__).resolve().parent


def grader_digests(tiers: Sequence[GradeTier]) -> dict[str, str | None]:
    """Identify built-in graders by their code. Their cwd can contain live jobs."""
    result = {}
    builtin = None
    for tier in tiers:
        if tier.argv[1:3] != ("-m", "merlin.oot"):
            result[tier.name] = provenance.digest(tier.cwd)
            continue
        if builtin is None:
            root = merlin_source()
            # The two library directories can be symlinks in a checkout.
            paths = (root, root / "compiler/global_opt", root / "compiler/target")
            builtin = provenance.text_digest(json.dumps([provenance.digest(path) for path in paths]))
        result[tier.name] = builtin
    return result


def library_hidden(library: Path, readable: set[Path]) -> list[Path]:
    """Everything under ``library`` outside ``readable``, as few paths as possible."""
    folders = {parent for path in readable for parent in path.parents}

    def walk(folder):
        for path in sorted(folder.iterdir()):
            if path in folders:
                yield from walk(path)
            elif path.name == "__pycache__":  # a cached module says as much as its source
                yield from (cached for cached in sorted(path.iterdir())
                            if folder / f"{cached.name.partition('.')[0]}.py" not in readable)
            elif path not in readable:
                yield path

    return list(walk(library))


def grader_inputs(config: RunConfig) -> tuple[Path, ...]:
    """Receipts and compiler sources held outside the authoring workspace."""
    protected = [path for path in (config.baseline_receipts, config.comparison_baseline, config.execution_receipts) if path is not None]
    target = config.native_target or (config.oot.target if config.oot and config.oot.author_lowering else None)
    if target:
        from merlin.oot.designs import publication_paths

        protected.extend(publication_paths(target))
    return tuple(Path(path).resolve() for path in protected)


def _git_metadata(root: Path) -> list[Path]:
    """Follow actual worktree pointers. An empty snapshot marker points nowhere."""
    entry = root / ".git"
    if not entry.is_file():
        return []
    prefix, separator, value = entry.read_text().partition(":")
    if not separator or prefix != "gitdir" or not value.strip():
        return []
    directory = (root / value.strip()).resolve()
    common = directory / "commondir"
    paths = [directory]
    if common.is_file() and (pointer := common.read_text().strip()):
        paths.append((directory / pointer).resolve())
    return paths


def private_tool_inputs(config: RunConfig) -> list[Path]:
    """The tool inputs to hide: all but what the task hands the author too, such as the design's public spec."""
    handed = {path.resolve() for path in config.inputs.values()}
    return [p for b in config.tool_inputs if (p := b.private_path) is not None and p.resolve() not in handed]


_SYSTEM = ("bin", "boot", "dev", "etc", "lib", "lib32", "lib64", "libx32", "nix", "opt", "proc", "run", "sbin", "snap", "sys",
           "usr", "var")


def unlisted(allowed: Sequence[Path], root: Path = Path("/")) -> Iterator[Path]:
    """Every path outside the system directories that is neither allowed nor on the way to an allowed path.

    A link is left out, because its target is hidden or allowed where it is.
    """
    allowed = [q for p in allowed for q in (p, p.resolve())]

    def walk(directory):
        for child in sorted(directory.iterdir()):
            if child.is_symlink() or child in allowed or directory == root and (child.name in _SYSTEM or child.is_file()):
                continue
            if any(child in a.parents for a in allowed):
                yield from walk(child)
            else:
                yield child

    return walk(root)


def answer_paths(config: RunConfig, extra: Sequence[Path] = ()) -> tuple[Path, ...]:
    """The paths that hold answers, records or references.

    - the config's ``codex.deny_read`` (the grader and other task-private files);
    - Merlin's own source, except the generic compiler modules under the ``optimized`` and ``planner`` profiles;
      ``planner`` also hides every library file that a generated ``commands`` compiler does not read, and an
      author who writes the lowering under ``optimized`` reads the library entries shown on a second design
      (:func:`merlin.library.offered`), not the planner or the generated lowering;
    - this run's records: graded snapshots and verdicts, the compiler history, the state, the final grade,
      the baseline graders compare against;
    - other runs: sibling run directories, and ``extra`` (a study passes every other arm's run
      directory, which may not exist yet; the sandbox masks it all the same);
    - of the checkout's examples and outputs, everything but the design's spec, what the task hands the
      author and its own run;
    - ``$MERLIN_AGENT_DENY``, from the environment and from ``.env`` (paths joined by ``os.pathsep``): what only
      this machine holds, such as the hardware vendor's own kernels or notes that would answer the task;
    - the inputs the run supplies to tools (``task.tool_inputs``), in every arm: an arm without the tool
      must not read what the tool would have been given.
    """
    run = config.run_dir
    records = ("utilization.jsonl", "rounds", "oot.git", "versions", CHECKPOINT, "summary.json", "broker", "toolsets", "final", "baseline",
               "measure", "gates", "oot-run", "grant.json", "phase-usage.jsonl", "telemetry")
    own = [run / name for name in records]
    siblings = []
    if run.parent.is_dir():
        siblings = [p for p in run.parent.iterdir() if p.is_dir() and p != run and (p / STATE_FILE).exists()]
    # Both lists apply: a launcher's own list must not switch off what the checkout says this machine holds.
    listed = (os.environ.get("MERLIN_AGENT_DENY", ""), read_dotenv(repo_root() / ".env").get("MERLIN_AGENT_DENY", ""))
    machine = [Path(p) for paths in listed for p in paths.split(os.pathsep) if p]
    bound = private_tool_inputs(config)
    references = list(grader_inputs(config))
    source = merlin_source()
    if config.compiler_profile in ("optimized", "planner"):
        references.extend(path for path in source.iterdir() if path.name not in LIBRARY_PACKAGES)
        # CCA has its own treatment even when the compiler library is visible.
        references.append(source / "tools" / "cca")
    else:
        references.append(source)
    if config.compiler_profile:
        root = repo_root()
        references.extend((root / "docs", root / ".git", root / "tests", root / "tmp", root / "lib/prompts"))
        # Of the examples and the outputs, an author reads its design's spec, what the task hands it and its own run.
        target = config.native_target if config.oot is None else config.oot.target
        spec = root / "examples" / "designs" / target / "spec"
        given = {form for path in (spec, *config.inputs.values(), run, config.workspace)
                 for form in (path.absolute(), path.resolve())}
        for folder in (root / "examples", root / "out"):
            if folder.is_dir():
                references.extend(library_hidden(folder, given))
        # Grant the spec alone. A new sibling directory cannot silently become an author input.
        if spec.parent.is_dir():
            references.extend(path for path in spec.parent.iterdir() if path != spec)
        library = root / "lib/transformations"
        if config.compiler_profile in ("planner", "optimized") and config.oot and config.oot.author_lowering:
            # Both authors may inspect the same generic compiler. Neither gets a planner implementation.
            from merlin.library import offered_sources

            lowering = source / "compiler" / "lower"
            references.extend((lowering / "machine_level.py", *lowering.glob("__pycache__/machine_level.*")))
            if config.compiler_profile == "optimized":
                references.extend(library_hidden(library, offered_sources()))
            else:
                references.append(library)
        elif config.compiler_profile == "planner":
            from merlin.oot.repository.scaffold import PLANNER_SOURCES

            references.extend(library_hidden(library, {library / name for name in PLANNER_SOURCES}))
        elif config.compiler_profile != "optimized":
            references.append(library)
        references.extend(_git_metadata(root))
        references.append(root / ".env")
        # Readable .pth files can supply third-party dependencies. Hide the package paths themselves.
        references.extend(path for path in root.glob(".venv/**/site-packages/merlin*") if path.suffix != ".pth")
        if config.compiler_profile == "native":
            locations = dict.fromkeys([*map(Path, filter(None, sys.path)), *root.glob(".venv/**/site-packages")])
            for location in locations:
                references.extend(location.glob("xdsl*"))
    if config.oot and config.oot.author_lowering:
        from merlin.common.paths import experiment_dir

        archived = repo_root() / "out/tutorials/experiment-prep"
        references.extend(sorted(archived.glob(f"*/oot/{config.oot.target}-native")))
        if config.source:
            design, name = experiment_record.identify(config.source, config.name)
            runs = experiment_dir(design, name) / "runs"
            references.extend(sorted(path for path in runs.glob("*") if path.is_dir() and path not in run.parents))
    # A draw of `merlin design support` keeps its seed and a second copy of each case beside its programs.
    draws = [path.parent for path in config.private_inputs if (path.parent / "support.json").is_file()]
    paths = [*config.codex.deny_read, *config.private_inputs, *draws, *own, *siblings, *extra, *machine,
             *bound, *references]
    return _outermost(paths, config.workspace.resolve())


def _allowed() -> list[Path]:
    return [Path(p) for p in os.environ.get("MERLIN_AGENT_ALLOW", "").split(os.pathsep) if p]


def allow_problem(config: RunConfig) -> str | None:
    """Why the author could read files that nobody meant to show it. Codex reads only what the run grants."""
    if config.codex.runner != "claude" or _allowed():
        return None
    return ("set MERLIN_AGENT_ALLOW to the folders that a Claude Code author may read, "
            "because it reads everything else on this machine without it")


def hidden_paths(config: RunConfig, extra: Sequence[Path] = ()) -> tuple[Path, ...]:
    """Everything the sandbox hides from the agent, beyond what the runner hides itself.

    These are the :func:`answer_paths` and Merlin's cache. With ``$MERLIN_AGENT_ALLOW``, they are also everything on
    this machine outside the system directories, the run and the listed paths, so that nobody has to list what to hide.
    The audit does not look for those others: an ordinary command names ``/tmp`` or ``~/.bashrc``.
    """
    paths = [*answer_paths(config, extra), cache.root()]
    if listed := _allowed():
        paths += unlisted([*listed, config.run_dir, config.workspace, Path(sys.prefix), Path(sys.base_prefix)])
    return _outermost(paths, config.workspace.resolve())


def _outermost(paths: Sequence[Path], workspace: Path) -> tuple[Path, ...]:
    # A path that contains the workspace would hide the workspace itself; such entries are dropped.
    kept = [
        p for p in dict.fromkeys(Path(p).resolve() for p in paths) if not (workspace == p or p in workspace.parents)
    ]
    kept_set = set(kept)
    return tuple(path for path in kept if not kept_set.intersection(path.parents))


def resolve_grant(config: RunConfig) -> Grant:
    e = config.experiment
    try:
        unknown = [n for n in config.task_tools if n not in TOOLS]
        if unknown:
            raise ValueError(f"task.tools names unknown tools {unknown}")
        extra = [skill_tool(p) for p in config.skills] + [TOOLS[n] for n in config.task_tools]
        return experiments.resolve(
            e.level, add=e.add, drop=e.drop, extra=extra, feedback=e.feedback, feedback_level=e.feedback_level
        )
    except ValueError as exc:
        raise RunError(str(exc)) from exc


def input_problem(path: Path, deny: Sequence[Path], runner: str) -> str | None:
    """Why the author cannot use an input that the task tells it to read.

    An input may hold hidden files with Codex, whose shell hides them. Claude's Read tool opens them.
    """
    path = path.resolve()
    if hidden := next((p for p in deny if p == path or p in path.parents), None):
        return f"{path} is hidden by {hidden}"
    if runner == "claude" and (inside := next((p for p in deny if path in p.parents), None)):
        return f"{path} holds {inside}, which is hidden"
    return None if path.exists() else f"{path} does not exist"


def _draw_problems(config: RunConfig) -> Iterator[str]:
    """Why the private operator programs are not a second, seeded draw. No message names the seed."""
    draw, public = config.operator_draw, config.operator_programs
    if draw is None:
        yield "not set, so the final grade would have no programs that the author never saw"
        return
    support, bundle = draw.parent / "support.json", draw / "bundle.json"
    if not (support.is_file() and bundle.is_file()):
        yield f"{draw}: not the programs directory of `merlin design support --seed`"
    elif json.loads(support.read_text()).get("seed") is None:
        yield f"{support}: has no seed, so these are the public programs and not a fresh draw"
    elif public and (public / "bundle.json").is_file() and sha256_file(public / "bundle.json") == sha256_file(bundle):
        yield f"{draw}: holds the public programs of {public}"


def tool_input_problems(config: RunConfig, grant: Grant) -> list[str]:
    """Why the run's bound tool inputs cannot be hidden from this arm or supplied to it.

    Every bound input must resolve (an unset ``$NAME`` cannot be hidden, in any arm); those of granted
    tools must also exist, since the broker supplies them.
    """
    problems = []
    if "cca-brief" in grant.feedback and "cca" not in grant.names:
        problems.append("cca-brief requires a CCA grant")
    if config.compiler_profile:
        from merlin.testgen.workload.public_tests import validate

        try:
            if config.public_tests is None:
                raise ValueError("set MERLIN_PUBLIC_STUDY_TESTS to a published public test directory")
            validate(config.public_tests)
        except (OSError, ValueError) as exc:
            problems.append(f"public study tests: {exc}")
    if config.operator_programs is not None:
        support = config.operator_programs.parent / "support.json"
        if not support.is_file():
            problems.append(f"{config.operator_programs}: not the programs directory of `merlin design support`")
        else:
            read = json.loads(support.read_text()).get("observations", {}).get("bundles", {})
            problems += [f"{support}: made from the calls of {path}, which the author may not read"
                         for path in config.private_inputs
                         if (path / "bundle.json").is_file() and sha256_file(path / "bundle.json") in read]
    if config.operator_draw_env:
        problems += [f"${config.operator_draw_env}: {problem}" for problem in _draw_problems(config)]
    granted = set(grant.names)
    for bound in config.tool_inputs:
        problem = unbindable(bound.tool, bound.param) or bound.problem
        if problem is None and bound.tool in granted and not bound.path.exists():
            problem = f"task.tool_inputs {bound.name}: {bound.path} does not exist"
        if problem is None and bound.tool in granted and bound.name == "expert_sources.collection":
            from merlin.tools.cca.experts import read_sources

            catalog = config.bound("cca").get("expert_catalog") if "cca" in granted else None
            try:
                read_sources(bound.path, catalog=catalog)
            except (ValueError, OSError) as exc:
                problem = f"task.tool_inputs {bound.name}: {exc}"
        if problem is None and bound.tool in granted and bound.name == "cca.expert_catalog":
            from merlin.tools.cca.api import expert_ids

            try:
                ids = expert_ids(bound.path)
                if "cca-brief" in grant.feedback and len(ids) != 1:
                    problems.append("cca-brief requires one designated development expert")
            except (ValueError, OSError) as exc:
                problem = f"task.tool_inputs {bound.name}: {exc}"
        if problem:
            problems.append(problem)
    return problems


def bindings(config: RunConfig, grant: Grant) -> dict[str, dict[str, Path]]:
    """The inputs the broker supplies in this arm: the bound parameters of granted tools only."""
    found = {t: config.bound(t) for t in grant.names if config.bound(t)}
    if "oot" in grant.names and config.operator_gate:
        found.setdefault("oot", {})["gate"] = config.run_dir / "broker" / "operator-gate.json"
    return found


def tool_input_records(config: RunConfig, grant: Grant) -> dict[str, dict[str, dict]]:
    """Each bound input with its sha256, and whether this arm's grant receives it (else it is only hidden)."""
    records: dict[str, dict[str, dict]] = {}
    for bound in config.tool_inputs:
        path = bound.path
        records.setdefault(bound.tool, {})[bound.param] = {
            "spec": bound.spec,
            "path": str(path) if path else None,
            "sha256": provenance.digest(path) if path else None,
            "granted": bound.tool in grant.names,
        }
    return records


class Architect:
    def __init__(
        self,
        config: RunConfig,
        *,
        runners: Mapping[str, Runner] | None = None,
        grader: Ladder | None = None,
        final_grader: Ladder | None = None,
        sleep=time.sleep,
        extra_deny: Sequence[Path] = (),
    ):
        self.config = config
        self.loop: Loop = _loop(config.loop)
        self.grant = resolve_grant(config)
        problems = [p for p in (*map(unavailable, self.grant.tools), allow_problem(config)) if p]
        problems += tool_input_problems(config, self.grant)
        if problems:
            raise RunError("; ".join(problems))
        if config.team_slot:
            extra_deny = (*extra_deny, config.team_slot.parent)
        self.deny = hidden_paths(config, extra_deny)
        self.answers = answer_paths(config, extra_deny)
        if problems := [f"the author cannot read {name}: {problem}" for name, path in config.inputs.items()
                        if (problem := input_problem(path, self.deny, config.codex.runner))]:
            raise RunError("; ".join(problems))
        # Inputs the broker supplies to granted tools (task.tool_inputs); hidden from the agent in every arm.
        self.bindings = bindings(config, self.grant)
        self.tool_inputs: dict | None = None
        # A compiler run keeps its graded rounds and versions in <run_dir>/oot.git.
        self.versioned = config.oot is not None or any(s.name == "version" for s in self.loop.steps)
        if config.stage is not None and not self.versioned:
            raise RunError(f"stage {config.stage!r} tags a commit in oot.git, which only a compiler run keeps")
        self._runners = runners
        # Final tiers never grade a round; they grade the best round once, after the run stops.
        self.final_tiers = tuple(t for t in config.tiers if t.final)
        self.oot_design = config.inputs[config.oot.design_input] if config.oot and config.oot.design_input else None
        self.grader = grader or ladder_from_tiers([t for t in config.tiers if not t.final],
                                                 parallel_measures=config.grading.parallel_measures,
                                                 parallel_gates=config.grading.parallel_gates)
        if config.tuning_witness:
            self.grader.tuning_witness = config.tuning_witness
        if config.concurrent_tuning:
            self.grader.ready_gates = frozenset(name for group in config.early_gates for name in group)
        self.final_grader = final_grader or (
            ladder_from_tiers(self.final_tiers, complete=True) if self.final_tiers else None
        )
        # Sandboxed graders (merlin oot probe --sandbox) hide the same paths from the code under test,
        # except where graded trees live: the round directories, the baseline (and, for final tiers, final/).
        graded = (self.run_dir / "rounds", self.baseline_dir, config.comparison_baseline, self.run_dir / "measure",
                  self.run_dir / "gates")
        grading_deny = os.pathsep.join(str(p) for p in self.deny if p not in graded)
        final_deny = os.pathsep.join(str(p) for p in self.deny if p not in (*graded, self.final_dir))
        # Measure and advisory tiers grade the same round snapshot as the ladder, so they get the same environment.
        in_loop = (*getattr(self.grader, "graders", ()), *getattr(self.grader, "measure", ()),
                   *getattr(self.grader, "advisory", ()))  # fmt: skip
        for tier in in_loop:
            tier.env.setdefault("MERLIN_LOOP_DENY", grading_deny)
            if config.execution_receipts is not None:
                tier.env["MERLIN_EXECUTION_RECEIPTS"] = str(config.execution_receipts)
            if not tier.tier.advisory and (config.live_feedback or (config.early_tuning and not tier.tier.measure)):
                tier.env["MERLIN_PROGRESS_TIER"] = tier.tier.name
            if config.grading_deadline is not None:
                tier.deadline = config.grading_deadline
            if config.compiler_profile and config.eval_seed is not None:
                tier.env.setdefault("MERLIN_EVAL_SEED", str(config.eval_seed))
        for tier in getattr(self.final_grader, "graders", ()):
            tier.env.setdefault("MERLIN_LOOP_DENY", final_deny)
            tier.env.setdefault("MERLIN_FINAL", "1")
            tier.env["MERLIN_FROZEN_EVALUATION"] = "1"
            if config.eval_seed is not None:
                tier.env.setdefault("MERLIN_EVAL_SEED", str(config.eval_seed))
        if config.oot and config.oot.author_lowering:
            for tier in (*in_loop, *getattr(self.final_grader, "graders", ())):
                tier.env["MERLIN_AGENT_AUTHORS_LOWERING"] = "1"
        if config.compiler_profile:
            for tier in (*in_loop, *getattr(self.final_grader, "graders", ())):
                tier.env["MERLIN_COMPILER_PROFILE"] = config.compiler_profile
                if config.native_target:
                    tier.env["MERLIN_NATIVE_TARGET"] = config.native_target
        from merlin.contracts.isa.policy import EXCLUDE_HW_CTRL

        for tier in (*in_loop, *getattr(self.final_grader, "graders", ())):
            tier.env[EXCLUDE_HW_CTRL] = str(int(config.exclude_hw_ctrl))
        if self.oot_design:
            for tier in (*in_loop, *getattr(self.final_grader, "graders", ())):
                tier.env["MERLIN_OOT_DESIGN"] = str(self.oot_design)
        # A seeded run is compared with where it started: every tier may read the seed version
        # (merlin oot run --baseline-from-env). Without a seed there is no baseline.
        if config.seed is not None:
            for tier in (*in_loop, *getattr(self.final_grader, "graders", ())):
                tier.env.setdefault("MERLIN_BASELINE", str(config.comparison_baseline or self.baseline_dir))
                if config.baseline_receipts is not None:
                    tier.env["MERLIN_BASELINE_RECEIPTS"] = str(config.baseline_receipts)
        self.merlin_tools = {
            t.name: tuple(a.name for a in t.served(self.bindings.get(t.name, {})))
            for t in self.grant.tools
            if t.transport is Transport.BROKER
        }
        self._sleep = sleep
        self._pruned: set[int] = set()  # rounds whose build output is gone

    @property
    def run_dir(self) -> Path:
        return self.config.run_dir

    @property
    def final_dir(self) -> Path:
        return self.run_dir / "final"

    @property
    def baseline_dir(self) -> Path:
        return self.run_dir / "baseline"

    # ---- setup ----------------------------------------------------------------------------

    def _start(self, resume: bool) -> RunState:
        cfg = self.config
        try:
            disk.guard(self.run_dir, what=f"run {cfg.name}", suggest_archives=False)
        except disk.DiskFull as exc:
            raise RunError(str(exc)) from None
        if resume:
            if not (self.run_dir / STATE_FILE).is_file():
                raise RunError(f"nothing to resume in {self.run_dir}")
            state = RunState.load(self.run_dir)
            if state.stop_reason and not StopReason(state.stop_reason).resumable:
                raise RunError(f"run already finished ({state.stop_reason}); start a new run directory")
            state.stop_reason = None
        else:
            if (self.run_dir / STATE_FILE).exists():
                raise RunError(f"{self.run_dir} already holds a run; pass --resume or choose another run directory")
            self.run_dir.mkdir(parents=True, exist_ok=True)
            state = RunState(name=cfg.name)
            self._init_workspace(state)
        self._extract_baseline(state)
        if not cfg.workspace.is_dir():
            raise RunError(f"workspace {cfg.workspace} does not exist")
        if cfg.oot and not resume:
            from merlin.oot.repository.prepared_kernels import fingerprint

            try:
                state.kernels_sha256 = fingerprint(cfg.workspace)
            except (OSError, ValueError) as exc:
                raise RunError(str(exc)) from exc
        if state.grant and state.grant != self.grant.id:
            log.info("experiment changed from %s to %s; sessions start fresh threads", state.grant, self.grant.id)
        state.grant = self.grant.id
        skills = tuple(t.skill_dir for t in self.grant.tools if t.transport is Transport.SKILL)
        for skill in install_skills(Toolset(skills=skills), cfg.workspace):
            log.info("skill installed: %s", skill.relative_to(cfg.workspace))
        self.tool_inputs = tool_input_records(cfg, self.grant)
        write_json(self.run_dir / "grant.json", {**self.grant.to_dict(), "tool_inputs": self.tool_inputs})
        state.save(self.run_dir)
        return state

    @property
    def history(self) -> Path:
        return self.run_dir / "oot.git"

    def _init_workspace(self, state: RunState) -> None:
        """Fill a new workspace: from a seed, a template, or (for a compiler run) a fresh scaffold."""
        cfg = self.config
        if cfg.seed is not None:
            versions.init(self.history, seed=cfg.seed.source)
            ref = cfg.seed.ref or (versions.versions(self.history) or ["HEAD"])[-1]
            commit = versions.extract(self.history, ref, cfg.workspace)
            state.seed = {"source": str(cfg.seed.source), "ref": ref, "commit": commit}
            log.info("seeded from %s at %s (%s)", cfg.seed.source, ref, commit[:12])
            self._copy_operator_suite()
            return
        if cfg.oot and cfg.oot.author_lowering and cfg.workspace.exists() and any(cfg.workspace.iterdir()):
            raise RunError("agent-authored lowering requires an empty starter workspace")
        if cfg.workspace_template is not None and not cfg.workspace.exists():
            cache.copy_tree(cfg.workspace_template, cfg.workspace, ignore=IGNORE)
            origin = f"template {cfg.workspace_template.name}"
        elif cfg.oot is not None and (not cfg.workspace.exists() or cfg.oot.author_lowering):
            o = cfg.oot
            base, pin = self._base(state) if o.extends else (None, None)
            scaffold.create(
                cfg.workspace, target=o.target, flavor=o.flavor, levels=list(o.levels),
                base=base, base_commit=pin, unit=o.unit, design=self.oot_design, input=o.input, accepts=o.accepts,
                dispatch_schedules=o.dispatch_schedules,
                exclude_hw_ctrl=cfg.exclude_hw_ctrl,
                author_lowering=o.author_lowering, host_compilation=o.host_compilation,
                outlined_dispatches=o.outlined_dispatches, split_pipeline=o.split_pipeline, output=o.output,
                library_passes=cfg.compiler_profile == "optimized" and not o.author_lowering,
            )
            if cfg.compiler_profile == "framework":
                from merlin.oot.repository.hooks import PLACEMENT_POLICY, PLAN

                path = cfg.workspace / (PLACEMENT_POLICY if o.split_pipeline else PLAN)
                plan = json.loads(path.read_text())
                plan["placement"].pop("automatic", None)
                write_json(path, plan)
            origin = f"merlin.oot scaffold ({o.flavor}, {o.input}, levels {', '.join(o.levels)})"
            if base is not None:
                origin += f", extending {state.base['target']} at {pin[:12]}"
                shutil.rmtree(base.parent, ignore_errors=True)
        else:
            if cfg.compiler_profile == "native":
                cfg.workspace.mkdir(parents=True, exist_ok=True)
                if any(cfg.workspace.iterdir()):
                    raise RunError("the native compiler must start in an empty workspace")
            origin = "existing workspace" if cfg.compiler_profile != "native" else "empty native compiler"
        if cfg.public_tests is not None:
            from merlin.testgen.workload.public_tests import install

            install(cfg.public_tests, cfg.workspace / "public-tests")
        self._copy_operator_suite()
        if self.versioned and cfg.workspace.is_dir():
            versions.init(self.history)
            versions.commit(self.history, cfg.workspace, f"start: {origin}")

    def _copy_operator_suite(self) -> None:
        """Give the author the suite of this run, in place of one that a seed brought along."""
        if (programs := self.config.operator_programs) is not None:
            suite = self.config.workspace / "tests/capsules/operators"
            shutil.rmtree(suite, ignore_errors=True)
            cache.copy_tree(programs.parent, suite, ignore=shutil.ignore_patterns(programs.name))

    def _extract_baseline(self, state: RunState) -> None:
        """Extract the seed version once into ``<run_dir>/baseline``, the repository graders compare against.

        The seed record (source, ref, commit) already names it; ``baseline`` adds where it lies in the run.
        """
        if state.seed is None or self.baseline_dir.is_dir():
            return
        versions.extract(self.history, state.seed["commit"], self.baseline_dir)
        state.seed["baseline"] = self.baseline_dir.name

    def _base(self, state: RunState) -> tuple[Path, str]:
        """Extract the base an SoC run extends (a run's version, or a git repository's ref) for vendoring."""

        from merlin.oot.repository.manifest import load as load_manifest

        source = self.config.oot.extends.source
        git_dir = (
            source / "oot.git"
            if (source / "oot.git").is_dir()
            else source / ".git"
            if (source / ".git").exists()
            else source
        )
        ref = self.config.oot.extends.ref or (versions.versions(git_dir) or ["HEAD"])[-1]
        tree = Path(tempfile.mkdtemp(prefix="merlin-base-")) / "base"
        commit = versions.extract(git_dir, ref, tree)
        target = load_manifest(tree).target
        state.base = {"source": str(source), "ref": ref, "commit": commit, "target": target}
        log.info("extending %s from %s at %s (%s)", target, source, ref, commit[:12])
        return tree, commit

    def _grade_seed(self, state: RunState, grades: Grades) -> None:
        """Prepare the seed feedback for round 0, using the stage's verified grade when available."""
        seed_dir = self.run_dir / "rounds" / "seed"
        stage_grade = self.config.seed_grade
        if stage_grade is not None and stage_grade[0] == state.seed["commit"]:
            commit, eval_seed, path = stage_grade
            verdict = Verdict.from_dict(json.loads(path.read_text()))
            write_json(seed_dir / "source.json", {"kind": "stage-selection", "commit": commit,
                                                 "eval_seed": eval_seed, "sha256": sha256_file(path)})
        else:
            snapshot = versions.snapshot_into(self.config.workspace, seed_dir / "snapshot")
            verdict = grades.now(self.grader, snapshot, -1)
        write_json(seed_dir / "verdict.json", verdict.to_dict())
        state.seed["verdict"] = verdict.to_dict()
        state.save(self.run_dir)

    def _sessions(self, state: RunState) -> dict[str, Session]:
        cfg = self.config
        scratch = self.run_dir / "scratch"
        scratch.mkdir(exist_ok=True)
        prompt_dir = self.run_dir / "prompts"
        base = replace(cfg.codex, deny_read=self.deny, read=(prompt_dir, *cfg.inputs.values()), temp=scratch)
        author_lowering = bool(cfg.oot and cfg.oot.author_lowering)
        guide_instructions, guide_records = self._optimization_guides()
        prompt_dir.mkdir(exist_ok=True)
        if cfg.seed and cfg.public_tests:
            # Preserve the promoted tree byte for byte. A continuation may have a different public cohort.
            from merlin.testgen.workload.public_tests import install, validate

            examples = prompt_dir / "public-tests"
            if not examples.exists():
                install(cfg.public_tests, examples)
            elif validate(examples) != validate(cfg.public_tests):
                raise RunError("the public inputs changed while resuming the seeded run")
        if guide_records:
            write_json(prompt_dir / "optimization-guides.json", guide_records)
        if gate := self.bindings.get("oot", {}).get("gate"):
            write_json(gate, cfg.operator_gate)
        sessions = {}
        for role in self.loop.roles:
            subagent = ROLES[role]
            broker = BrokerLaunch(cfg.workspace, self.deny, self.run_dir / "broker" / f"{role}.jsonl",
                                  team_slot=cfg.team_slot if role == "author" else None,
                                  design=self.oot_design, bindings=self.bindings, jobs=cfg.codex.jobs,
                                  author_lowering=author_lowering, compiler_profile=cfg.compiler_profile,
                                  exclude_hw_ctrl=cfg.exclude_hw_ctrl, prioritize_checks=cfg.prioritize_checks,
                                  progress=self.run_dir / "rounds" if cfg.live_feedback else None)
            settings = subagent.settings(base, toolset(self.grant.tools, broker))
            record = state.sessions.setdefault(role, {})
            fingerprint = settings.fingerprint()
            if role == "author" and guide_records:
                guide_identity = json.dumps(guide_records, sort_keys=True)
                fingerprint["optimization_guides"] = hashlib.sha256(guide_identity.encode()).hexdigest()
            if record.get("thread_id") and record.get("fingerprint") != fingerprint:
                log.info("%s: settings or tools changed since its thread started; starting a new thread", role)
                record.update(thread_id=None, thread_usage=None)
            record["fingerprint"] = fingerprint
            instructions = subagent.instructions(cfg.instructions, self.grant.tools, self.bindings)
            if cfg.exclude_hw_ctrl:
                from merlin.agent.prompts import text

                instructions += "\n" + text("developer/controller-policy")

            if cfg.seed and cfg.public_tests:
                instructions += (f"\nUse the published examples for this study under '{prompt_dir / 'public-tests'}'. "
                                 "Any examples inside the starting compiler belong to its earlier study.\n")
            if role == "author":
                instructions += guide_instructions
            (prompt_dir / f"{role}.md").write_text(instructions)
            runner = (
                self._runners[role]
                if self._runners is not None
                else create_runner(settings, cfg.workspace, instructions)
            )
            sessions[role] = Session(subagent, runner, record, settings.thread == "continue", settings.tools)
        return sessions

    def _optimization_guides(self) -> tuple[str, list[dict]]:
        if not self.config.optimization_guides:
            return "", []
        from merlin.agent.nodes.tools.development import guides_for
        if self.oot_design is None:
            raise RunError("optimization guides require an OOT design input")
        available = guides_for(self.oot_design)
        guides = [available[name] for name in self.config.optimization_guides]
        evidence = [{"id": item.id, "sha256": sha256_file(item.path), "sources": item.sources} for item in guides]
        reading = "\n".join(f"- `{item.id}` — {item.title}" for item in guides)
        return (
            "\n\n### Optimization guides for this worker\n\n"
            "Read the relevant guide using `development_guides(id=...)`. Check its prerequisites against "
            "the input IR and target facts before choosing a transformation.\n\n" + reading + "\n",
            evidence,
        )

    # ---- run ------------------------------------------------------------------------------

    def run(self, *, resume: bool = False) -> RunResult:
        state = self._start(resume)
        # A run in out/experiments/<design>/<name>/runs/ records itself there (run.json, experiment.json).
        cfg = self.config
        inputs = {**cfg.inputs, **{f"{b.tool}.{b.param}": b.path for b in cfg.tool_inputs if b.path}}
        with experiment_record.recording(self.run_dir, cfg.source, inputs) as outcome:
            result = self._run(state)
            outcome.update(status="interrupted" if result.reason.resumable else "done", detail=result.reason.value,
                           compress=False)  # fmt: skip
        return result

    def _run(self, state: RunState) -> RunResult:
        schedule = self.config.grading
        with _sigterm_raises(), Grades(self.grader, self.run_dir, background=schedule.background,
                                       lanes=schedule.lanes) as grades:  # fmt: skip
            if self.config.grade_seed and state.seed is not None and "verdict" not in state.seed:
                self._grade_seed(state, grades)
            sessions = self._sessions(state)
            log.info("%s: loop %s, %s, roles %s, %s grading", self.config.name, self.loop.name, self.grant.id,
                     ", ".join(sessions), "background" if grades.background else "blocking")  # fmt: skip
            try:
                reason = self._rounds(state, sessions, grades)
            finally:
                for session in sessions.values():
                    session.close()
            grade_deadline = self.config.grading_deadline
            if reason is StopReason.GRADER_ERROR and grade_deadline is not None and time.time() >= grade_deadline:
                reason = StopReason.WALL_BUDGET
            state.stop_reason = reason.value
            self._final(state, grades)
        if self.versioned and self.history.is_dir():
            self._release(state, reason)
        state.save(self.run_dir)
        write_json(self.run_dir / "summary.json", self._summary(state, reason))
        # Transcripts and logs are evidence for people; nothing reads them back once the run has stopped.
        disk.finish_run(self.run_dir)
        log.info("stopped: %s%s", reason.value, " (converged)" if reason.converged else "")
        return RunResult(reason, state, self.grant)

    def _rounds(self, state: RunState, sessions: dict[str, Session], grades: Grades) -> StopReason:
        """Run rounds until a stop; decide each round in order, as late as the schedule allows.

        Blocking: round ``k`` is decided before round ``k + 1`` starts. Background: before round ``k``
        starts, rounds up to ``k - 1 - ahead`` are decided; a budget or turn stop first decides every
        earlier round, since in blocking mode those decisions would have come first.
        """
        ahead = self.config.grading.ahead if grades.background else 0
        self._resubmit(state, grades)
        while True:
            reason = self._settle(state, sessions, grades, state.next_round - 1 - ahead)
            if reason is None:
                deadline = self.config.authoring_deadline
                remaining = deadline - time.time() if deadline is not None else None
                if not turn_seconds(state, self.config.budget, remaining):
                    reason = StopReason.WALL_BUDGET
                else:
                    reason = before_round(state, self.config.budget, self.config.price) or self._round(
                        state, sessions, grades
                    )
                if reason is not None:
                    reason = self._settle(state, sessions, grades, state.next_round - 1) or reason
            # A later submitted grade can already have solved the failure. Settle it
            # before handing the workspace to a recovery team or freezing the best.
            if reason in (StopReason.FAMILY_READY, StopReason.STAGNATED):
                while state.decided < len(state.rounds):
                    decision = self._settle(state, sessions, grades, state.next_round - 1)
                    if decision and decision not in (StopReason.FAMILY_READY, StopReason.STAGNATED):
                        reason = decision
                        break
            if reason is not None:
                self._set_overrun_apart(state, grades)
                return reason

    def _context(self, state: RunState, sessions: dict[str, Session], grades: Grades, index: int) -> RoundContext:
        return RoundContext(
            config=self.config,
            state=state,
            index=index,
            round_dir=self._round_dir(index),
            sessions=sessions,
            grader=self.grader,
            answers=self.answers,
            sleep=self._sleep,
            merlin_tools=self.merlin_tools,
            grades=grades,
        )

    def _round_dir(self, index: int) -> Path:
        return self.run_dir / "rounds" / f"{index:03d}"

    @property
    def _split(self) -> int:
        """Where the loop's steps split: those up to ``Record`` run in the round, the rest when it is decided."""
        return [s.name for s in self.loop.steps].index("record") + 1

    def _round(self, state: RunState, sessions: dict[str, Session], grades: Grades) -> StopReason | None:
        """One round up to its record: brief, turns, snapshot, grade (or its submission), audit, record."""
        ctx = self._context(state, sessions, grades, state.next_round)
        for step in self.loop.steps[: self._split]:
            result = step.run(ctx)
            if result is RETRY:
                return None
            if isinstance(result, StopReason):
                state.save(self.run_dir)
                return result
        return None

    def _settle(self, state: RunState, sessions: dict[str, Session], grades: Grades, upto: int) -> StopReason | None:
        """Decide every undecided round up to ``upto``, in order, waiting for exactly their grades.

        Each round gets its verdict, then the steps after ``Record`` (``Version``, ``Decide``) run on it.
        """
        while state.decided < len(state.rounds) and state.rounds[state.decided].index <= upto:
            record = state.rounds[state.decided]
            if record.pending:
                started = time.monotonic()
                fill(record, self._await(record, grades), self._round_dir(record.index))
                state.grade_wait_s += time.monotonic() - started
            ctx = self._context(state, sessions, grades, record.index)
            snapshot = ctx.round_dir / "snapshot"
            ctx.graded_path = snapshot if self.config.snapshot and snapshot.is_dir() else None
            ctx.digest, ctx.verdict, ctx.grade_s = record.digest, record.verdict_obj, record.grade_s
            reason = None
            for step in self.loop.steps[self._split :]:
                result = step.run(ctx)
                if isinstance(result, StopReason):
                    reason = result
                    break
            state.decided += 1
            self._prune(state)
            state.save(self.run_dir)
            if reason is not None:
                return reason
        return None

    def _await(self, record: RoundRecord, grades: Grades) -> Result:
        """A pending round's grade: from the background session, or graded now (a resumed run that now blocks)."""
        if grades.background:
            return grades.result(record.index, wait=True)
        started = time.monotonic()
        verdict = grades.now(self.grader, self._round_dir(record.index) / "snapshot", record.index)
        return Result(verdict, round(time.monotonic() - started, 3))

    def _resubmit(self, state: RunState, grades: Grades) -> None:
        """A resumed background run: grade again the rounds whose grade the interruption lost."""
        if not grades.background:
            return
        for record in state.rounds:
            if record.pending:
                log.info("round %d: its grade was lost when the run stopped; grading it again", record.index)
                grades.submit(record.index, self._round_dir(record.index) / "snapshot", record.digest, state)

    def _set_overrun_apart(self, state: RunState, grades: Grades) -> None:
        """Move rounds run after the stopping decision out of the result, once their grades are in.

        They are graded (nothing is cancelled) and kept in ``state.overrun``, their directories renamed
        ``rounds/<NNN>.overrun`` (``.overrun-2`` and so on after a resume); the workspace goes back to the last decided round's snapshot, so what
        follows (final tiers, the version, a resume) sees exactly what blocking mode would have.
        """
        extra = state.rounds[state.decided :]
        if not extra:
            return
        started = time.monotonic()
        for record in extra:
            if record.pending:
                fill(record, self._await(record, grades), self._round_dir(record.index))
        state.grade_wait_s += time.monotonic() - started
        del state.rounds[state.decided :]
        for record in extra:
            moved, n = self.run_dir / "rounds" / f"{record.index:03d}.overrun", 1
            while moved.exists():  # a resumed run that ran past a stop again
                n += 1
                moved = moved.with_name(f"{record.index:03d}.overrun-{n}")
            if self._round_dir(record.index).is_dir():
                self._round_dir(record.index).rename(moved)
            snapshots.prune(moved, self.run_dir, record.index)
        state.overrun += extra
        last = state.last
        state.next_round = last.index + 1 if last else 0
        if last is not None:
            snapshots.restore_round(self.run_dir, last.index, last.commit, self.config.workspace)
        log.info("rounds %s ran past the stop; recorded as overrun, workspace back at round %s",
                 ", ".join(str(r.index) for r in extra), last.index if last else "-")  # fmt: skip
        state.save(self.run_dir)

    def _prune(self, state: RunState) -> None:
        """Drop the build output of decided rounds that are neither the best nor the last decided one."""
        keep = {state.best_round, state.rounds[state.decided - 1].index if state.decided else None}
        for record in state.rounds[: state.decided]:
            if record.index in keep or record.index in self._pruned or record.pending:
                continue
            snapshots.prune(self._round_dir(record.index), self.run_dir, record.index)
            self._pruned.add(record.index)

    # ---- final grade ----------------------------------------------------------------------

    def _best(self, state: RunState) -> RoundRecord | None:
        """Preserve a functional snapshot if no version has met the performance objective."""
        if state.best_round is not None:
            with contextlib.suppress(KeyError):
                return state.round(state.best_round)
        if (objective := self.config.objective) is not None:
            functional = [row for row in state.rounds if not row.pending and row.verdict_obj.passed
                          and not row.verdict_obj.error and row.audit.get("clean", True)]
            if functional:
                return max(functional, key=lambda row: (*shortfall_key(row.verdict_obj, objective), -row.index))
        if self.config.grading_deadline is not None and time.time() >= self.config.grading_deadline:
            choices = (row for row in reversed(state.rounds) if not row.pending and not row.verdict_obj.error
                       and row.audit.get("clean", True))
        else:
            choices = reversed(state.rounds)
        return next((row for row in choices if not any(
            check.name == "lifted-kernel-fixtures" for check in row.verdict_obj.failing())), None)

    def _final(self, state: RunState, grades: Grades | None = None, *, again: bool = False) -> None:
        """Grade the final tiers once on the best round (:meth:`_best`), into ``state.final``.

        A resumed run that stops again with the same best round keeps its final grade;
        ``again`` (the ``final`` command) grades anyway. The result never changes the stop reason.
        """
        if self.final_grader is None:
            return
        best = self._best(state)
        done = state.final is not None and state.final.get("verdict") is not None
        if done and not again and best is not None and state.final.get("round") == best.index:
            log.info("final tiers already graded round %d; not grading again", best.index)
            return
        result = {
            "verdict": None,
            "passed": None,
            "fraction": None,
            "seed": self.config.eval_seed,
            "graders": grader_digests(self.final_tiers),
            "commit": None,
            "round": None,
            "artifacts": [],
        }
        if best is None:
            state.final = {**result, "skipped": "no round was graded"}
            log.info("final tiers skipped: no round was graded")
            return
        target = self._final_target(best)
        started = time.monotonic()
        if grades is not None:
            verdict = grades.now(self.final_grader, target, best.index)
        else:
            verdict = self.final_grader.grade(target, best.index, self.run_dir)
        fraction = verdict.n_passed / len(verdict.checks) if verdict.checks else float(verdict.passed)
        state.final = {
            **result,
            "verdict": verdict.to_dict(),
            "passed": verdict.passed,
            "fraction": round(fraction, 4),
            "commit": best.commit,
            "round": best.index,
            "artifacts": self._final_artifacts(verdict),
            "grade_s": round(time.monotonic() - started, 3),
        }
        write_json(self.final_dir / "verdict.json", verdict.to_dict())
        log.info("final tiers on round %d: %s, %d/%d checks", best.index,
                 "error" if verdict.error else ("PASS" if verdict.passed else "fail"),
                 verdict.n_passed, len(verdict.checks))  # fmt: skip

    def _final_target(self, best) -> Path:
        """What a round graded: its commit (compiler runs), else its snapshot, else the workspace."""
        if best.commit and self.history.is_dir():
            tree = self.final_dir / "workspace"
            shutil.rmtree(tree, ignore_errors=True)
            versions.extract(self.history, best.commit, tree)
            return tree
        snapshot = self.run_dir / "rounds" / f"{best.index:03d}" / "snapshot"
        return snapshot if snapshot.is_dir() else self.config.workspace

    def _final_artifacts(self, verdict: Verdict) -> list[dict]:
        """Copy the files the final tiers reported into ``final/artifacts`` and list them for reproduction."""
        dest = self.final_dir / "artifacts"
        shutil.rmtree(dest, ignore_errors=True)
        listed = []
        for artifact in verdict.artifacts:
            source = Path(str(artifact.get("path", "")))
            entry = {"path": str(source), "sha256": None, "run": artifact.get("run")}
            if source.is_file():
                dest.mkdir(parents=True, exist_ok=True)
                copy = dest / source.name
                n = 1
                while copy.exists():
                    copy, n = dest / f"{n}-{source.name}", n + 1
                cache.place(source, copy)
                entry.update(path=str(copy.relative_to(self.run_dir)), sha256=provenance.digest(copy),
                             source=str(source))  # fmt: skip
            else:
                entry["missing"] = True
            listed.append(entry)
        return listed

    def grade_final(self) -> dict:
        """Grade a stopped run's final tiers again, without agent turns.

        Updates ``checkpoint/state.json`` and ``summary.json``; the version tag and its records stay as released.
        """
        if not (self.run_dir / STATE_FILE).is_file():
            raise RunError(f"no run in {self.run_dir}")
        if self.final_grader is None:
            raise RunError("the config has no final tiers")
        state = RunState.load(self.run_dir)
        if not state.stop_reason:
            raise RunError(f"the run in {self.run_dir} has not stopped; final tiers grade a stopped run")
        self._final(state, again=True)
        state.save(self.run_dir)
        path = self.run_dir / "summary.json"
        summary = (
            json.loads(path.read_text()) if path.is_file() else self._summary(state, StopReason(state.stop_reason))
        )
        summary.update(self._final_summary(state))
        write_json(path, summary)
        return state.final

    def _final_summary(self, state: RunState) -> dict:
        final = state.final or {}
        return {
            "final_passed": final.get("passed"),
            "final_fraction": final.get("fraction"),
            "final_skipped": final.get("skipped"),
        }

    # ---- versions -------------------------------------------------------------------------

    def _release(self, state: RunState, reason: StopReason) -> None:
        """Tag the best round (:meth:`_best`) as the next version, with experiment/REPORT.md and
        experiment/reproduce.json in it; with ``stage``, also tag the best round's commit with the stage name."""
        version = versions.next_version(self.history)
        best = self._best(state)
        if state.kernels_sha256 is not None and best is None:
            log.info("no eligible compiler snapshot to release")
            return
        tree = self._released_tree(best, self.run_dir / "versions" / version)
        if refusal := check_kernel_fixtures(tree, state.kernels_sha256):
            log.info("compiler release refused: %s", refusal.checks[0].detail)
            return
        record = self._experiment_record(state, reason, version)
        checks = {"merlin.oot layout": "not a compiler run"}
        if self.config.oot is not None:
            check = layout.check(tree)
            errors = [f.message for f in check.errors]
            checks["merlin.oot layout"] = "ok" if not errors else f"{len(errors)} errors: " + "; ".join(errors[:5])
            checks["layout warnings"] = str(len(check.findings) - len(check.errors))
        if state.last is not None:
            checks["last grade"] = state.last.verdict_obj.summary.replace("\n", "; ") or "-"
        if best is not None:
            checks["released round"] = f"round {best.index} (the best round)"
        report = provenance.report_markdown(record, self._round_rows(state), checks)
        for root in (tree, self.config.workspace):
            (root / "experiment").mkdir(exist_ok=True)
            write_json(root / "experiment" / "reproduce.json", record)
            (root / "experiment" / "REPORT.md").write_text(report)
        message = f"{version}: {reason.value} after {len(state.rounds)} rounds [{self.grant.id}]"
        commit = versions.commit(self.history, tree, message)
        versions.tag(self.history, version, f"{self.config.name} {self.grant.id}: {reason.value}")
        state.versions.append({"version": version, "commit": commit, "stop_reason": reason.value,
                               "grant": self.grant.id, "round": best.index if best else None})  # fmt: skip
        log.info("%s tagged at %s in %s", version, commit[:12], self.history)
        stage = self.config.stage
        if stage is not None:
            target = best.commit if best is not None and best.commit else commit
            versions.tag(self.history, stage, f"{self.config.name} {self.grant.id}: {reason.value}, "
                         f"round {best.index if best else '-'}", ref=target)  # fmt: skip
            log.info("stage %s tagged at %s", stage, target[:12])

    def _released_tree(self, best: RoundRecord | None, dest: Path) -> Path:
        """The files of the round a version releases: its commit, else its snapshot, else the workspace."""
        if best is not None and best.commit:
            shutil.rmtree(dest, ignore_errors=True)
            versions.extract(self.history, best.commit, dest)
            return dest
        snapshot = self._round_dir(best.index) / "snapshot" if best is not None else None
        return versions.snapshot_into(snapshot if snapshot is not None and snapshot.is_dir() else self.config.workspace,
                                      dest)  # fmt: skip

    def _round_rows(self, state: RunState) -> list[dict]:
        rows = []
        for r in state.rounds:
            v = r.verdict_obj
            grade = "error" if v.error else ("pass" if v.passed else "fail")
            checks = f"{v.n_passed}/{len(v.checks)}"
            rows.append({"index": r.index, "grade": grade, "checks": checks, "tier": v.tier or "-", "commit": r.commit})
        return rows

    def _experiment_record(self, state: RunState, reason: StopReason, version: str) -> dict:
        cfg, c, e = self.config, self.config.codex, self.config.experiment
        last = state.last.verdict_obj if state.last else None
        flags = [f"--level {e.level}", *(f"--with {t}" for t in e.add), *(f"--without {t}" for t in e.drop)]
        flags += [f"--feedback-level {e.feedback_level}", *(f"--feedback {f}" for f in e.feedback)]
        # Spell out what the command line can override, so the command repeats this run exactly.
        flags += [f"--loop {self.loop.name}", f"--runner {c.runner}"]
        if cfg.budget.max_rounds is not None:
            flags.append(f"--max-rounds {cfg.budget.max_rounds}")
        if cfg.source_variant is not None:
            flags += [f"--variant {cfg.source_variant}"]
        digests = grader_digests(cfg.tiers)
        grader = [
            {
                "name": t.name,
                "argv": list(t.argv),
                "timeout_s": t.timeout_s,
                "final": t.final,
                "advisory": t.advisory,
                "source_sha256": digests[t.name],
            }
            for t in cfg.tiers
        ]
        sections = {
            "target": cfg.oot.target if cfg.oot else cfg.name,
            "version": version,
            "run": {"name": cfg.name, "run_dir": str(self.run_dir), "config": str(cfg.source) if cfg.source else None},
            "loop": self.loop.name,
            "roles": list(self.loop.roles),
            "agent": {
                "runner": c.runner,
                # The CLI the runner actually launches (the SDK runner bundles its own), and the pin if any.
                "cli": codex_version.detect(codex_version.binary(c)),
                "cli_version_pin": c.cli_version,
                "helpers": c.helpers,
                "jobs": c.jobs,
                "model": c.model,
                "effort": c.effort,
                "thread": c.thread,
                "sandbox": c.sandbox,
                "network": c.network,
                "config_overrides": list(c.config_overrides),
                "price": dataclasses.asdict(cfg.price) if cfg.price else None,
            },
            "experiment": {**self.grant.to_dict(), "grant": self.grant.id},
            "budget": dataclasses.asdict(cfg.budget),
            "grading": dataclasses.asdict(cfg.grading),
            "objective": cfg.objective.to_dict() if cfg.objective else None,
            "stage": cfg.stage,
            "oot": dataclasses.asdict(cfg.oot) if cfg.oot else None,
            "task": {
                "task_sha256": provenance.text_digest(cfg.task),
                "instructions_sha256": provenance.text_digest(cfg.instructions),
                "grader": grader,
                "eval_seed": cfg.eval_seed,
                "skills": {p.name: provenance.digest(p) for p in cfg.skills},
                "task_tools": list(cfg.task_tools),
                "tool_inputs": self.tool_inputs or tool_input_records(cfg, self.grant),
                "forbidden": list(cfg.forbidden),
                "hidden_paths": [str(x) for x in self.deny],
                "prompts": {p.stem: provenance.digest(p) for p in sorted((self.run_dir / "prompts").glob("*.md"))},
                "optimization_guides": provenance.digest(self.run_dir / "prompts" / "optimization-guides.json"),
            },
            "seed": {k: v for k, v in (state.seed or {}).items() if k != "verdict"} or None,
            "base": state.base,
            "outcome": {
                "stop_reason": reason.value,
                "rounds": len(state.rounds),
                "overrun_rounds": len(state.overrun),
                "best_round": state.best_round,
                "best_objective": state.best_objective,
                "restores": state.restores,
                "total_tokens": state.total_tokens,
                "usage": state.usage,
                "usage_complete": state.usage_complete,
                "cost_usd": self._cost(state),
                "active_wall_s": round(state.active_wall_s, 1),
                "final_grade": last.to_dict() if last else None,
                "failing_checks": [ch.name for ch in last.failing()][:30] if last else [],
            },
            # The final tiers' result (graded after the stop, never fed back), with copied artifacts.
            "final": state.final,
            "history": {
                "git_dir": str(self.history),
                "rounds": [{"index": r.index, "commit": r.commit} for r in state.rounds],
            },
            "reproduce": {
                "command": f"python -m merlin.agent run {cfg.source or '<run.json>'} {' '.join(flags)} --run-dir <new>",
                "note": "the config pins model, effort, the rest of the budget and the seed; repositories give "
                "the exact commits, and a dirty repository means its working tree differed from that commit",
            },
        }
        if cfg.source_variant is not None:
            sections["run"]["config_variant"] = cfg.source_variant
        repositories = {"merlin": merlin_source()}
        if cfg.seed is not None:
            repositories["seed"] = cfg.seed.source
        if cfg.oot is not None and cfg.oot.extends is not None:
            repositories["base"] = cfg.oot.extends.source
        return provenance.record(sections, repositories=repositories, inputs=dict(cfg.inputs))

    def _summary(self, state: RunState, reason: StopReason) -> dict:
        last = state.last
        return {
            "name": state.name,
            "loop": self.loop.name,
            "grant": self.grant.id,
            "starts_from": self.config.starts_from,
            "stop_reason": reason.value,
            "converged": reason.converged,
            "resumable": reason.resumable,
            "rounds": len(state.rounds),
            "best_round": state.best_round,
            **({"best_objective": state.best_objective, "restores": state.restores} if self.config.objective else {}),
            "final_verdict": last.verdict if last else None,
            **self._final_summary(state),
            "never_passed": _never_passed(state),
            "usage": state.usage,
            "usage_complete": state.usage_complete,
            "cost_usd": self._cost(state),
            "active_wall_s": round(state.active_wall_s, 1),
            # Time in agent turns (all roles, retries included) against time spent grading rounds.
            "agent_s": round(state.active_wall_s, 1),
            "grade_s": round(sum(r.grade_s or 0.0 for r in state.rounds), 3),
            # How grades were scheduled, and how long the loop waited for them (background: only for decisions).
            "grading": "background" if self.config.grading.background else "blocking",
            "grade_wait_s": round(state.grade_wait_s, 3),
            # Rounds run past the stopping decision (background grading): graded, outside the result.
            "overrun_rounds": [r.index for r in state.overrun],
            "threads": {role: s.get("thread_id") for role, s in state.sessions.items()},
            "versions": state.versions,
            "seed": {k: v for k, v in (state.seed or {}).items() if k != "verdict"} or None,
        }

    def _cost(self, state: RunState) -> float | None:
        """USD spent, when the run has a price (a lower bound if some turn's usage was unknown)."""
        spent = cost(state.usage, self.config.price)
        return None if spent is None else round(spent, 4)


@contextlib.contextmanager
def _sigterm_raises():
    """While a run is in progress on the main thread, SIGTERM raises SystemExit.

    So the run ends as on any exception: sessions close, every running grader tier is killed with
    its process group, and the grading session's scratch directory is removed. A handler someone
    else installed is left alone.
    """
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGTERM) is not \
            signal.SIG_DFL:  # fmt: skip
        yield
        return

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _never_passed(state: RunState) -> list[str]:
    """Checks that failed in every graded round they appeared in: what the agent never got right."""
    failed: dict[str, None] = {}
    passed: set[str] = set()
    for r in state.rounds:
        v = r.verdict_obj
        if v.error:
            continue
        for c in v.checks:
            if c.passed:
                passed.add(c.name)
            elif c.passed is False:
                failed.setdefault(c.name)
    return [name for name in failed if name not in passed]


def _loop(name: str) -> Loop:
    try:
        return loops.get(name)
    except ValueError as exc:
        raise RunError(str(exc)) from exc
