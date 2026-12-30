"""Run configuration: the task, the loop, the experiment, how Codex runs, how rounds are graded and bounded.

A config is a JSON or YAML file. Relative paths resolve against the file's directory,
so an example folder can be run from anywhere::

    {"name": "requantize",
     "task": {"prompt_file": "task.md", "instructions_file": "instructions.md",
              "skills": ["skills/public-check"], "paths": {"DESIGN": "../spec"},
              "tool_inputs": {"cca": {"target": "../spec", "facts": "$MERLIN_RTL_FACTS"}}},
     "workspace_template": "starter",
     "loop": "improve",
     "experiment": {"level": 3, "with": [], "without": [], "feedback_level": "checks"},
     "codex": {"runner": "exec", "effort": "low", "deny_read": ["grader"]},
     "grader": {"tiers": [{"name": "public", "argv": ["python3", "grade.py"], "cwd": "grader"}],
                "background": false, "lanes": 2, "ahead": 1},
     "budget": {"max_rounds": 3},
     "audit": {"forbidden": ["grade.py"]}}

An ``objective`` makes the run optimize past "passes": a tier marked ``"measure": true`` scores every
round whose gating ladder passed, and the run keeps the best-scoring round (see :class:`Objective`)::

    "grader": {"tiers": [{"name": "public", ...}, {"name": "perf", ..., "measure": true}]},
    "objective": {"tier": "perf", "metric": "speedup", "min_gain": 0.02, "target": 1.5},
    "stage": "performance"

A ``"stages"`` list runs the config as stages (functional, performance, full-model), each choosing its tiers
and overriding the rest; :mod:`merlin.agent.stages` reads it, :func:`load_config` loads the base. A tier marked
``"exclusive": "fpga"`` holds a host-wide limit of one while it runs (see :class:`GradeTier`).

The agent's tools are never listed here directly: the experiment's level grants
them, and ``with`` / ``without`` ablate (see :mod:`merlin.agent.experiments`).

``task.tool_inputs`` binds tool parameters to files the run supplies (see :class:`BoundInput`).
A value is a path relative to this file, or ``$NAME`` (optionally ``$NAME/sub/path``) for a
machine path from the environment or ``.env`` (:func:`merlin.common.paths.env`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from string import Template

import yaml

from merlin.agent.codex.settings import CodexSettings, ConfigError, inside
from merlin.agent.prices import Price
from merlin.common.paths import env as config_env
from merlin.oot.repository.manifest import DEVICE_IMAGE, INPUTS, OUTPUT, PLACED, PLACED_INPUTS, PREPARED

__all__ = [
    "BoundInput",
    "Budget",
    "DEFAULT_FEEDBACK_LEVEL",
    "FEEDBACK",
    "FEEDBACK_LEVELS",
    "ConfigError",
    "Experiment",
    "GradeSchedule",
    "GradeTier",
    "Objective",
    "OotSpec",
    "RunConfig",
    "Seed",
    "default_run_dir",
    "load_config",
]


@dataclass(frozen=True)
class GradeTier:
    """One rung of the grading ladder: a command that prints a verdict as JSON."""

    name: str
    argv: tuple[str, ...]
    cwd: Path
    timeout_s: float = 600.0
    # A final tier never runs in the loop: it runs once, after the run stops, on the last graded state.
    # Its result is recorded but decides nothing, so the author cannot tune against it.
    final: bool = False
    # An advisory tier runs every round after the ladder, even when the ladder stopped early. Its result
    # is recorded and shown in the brief, but never decides passed, score, plateau or the stop.
    advisory: bool = False
    # A measure tier runs after the ladder, only when the ladder passed, and never changes passed. Its
    # result is recorded like an advisory tier's (Verdict.measured); an objective reads its score from it.
    measure: bool = False
    # A host-wide resource only one tier may use at a time (e.g. "fpga"): the tier holds
    # merlin.common.cpu_pool.limit(exclusive, 1) while it runs, so parallel pipelines queue for it.
    exclusive: str | None = None
    # Consecutive correctness tiers in one group all run after earlier gates pass.
    gate_group: str | None = None

    @property
    def historical(self) -> bool:
        """An archive comparison must never influence authoring or selection."""
        return any(
            arg.partition("=")[0] == "--historical-reference-env"
            or arg == "--kind=historical"
            or (arg == "--kind" and i + 1 < len(self.argv) and self.argv[i + 1] == "historical")
            for i, arg in enumerate(self.argv)
        )


@dataclass(frozen=True)
class GradeSchedule:
    """When rounds are graded: between rounds (blocking, the default) or in the background.

    In the background, a round's snapshot is graded while the author's next round runs. Decisions
    stay in round order and identical to blocking mode: before round ``k`` starts, every round up to
    ``k - 1 - ahead`` has been graded and decided, waiting for exactly those grades. So the author
    may run at most ``ahead`` rounds past the last decided one, and when a decision stops the run
    those rounds are graded and recorded as ``overrun``, never part of the result.
    """

    background: bool = False
    # At most this many round grades run at once; later ones queue, the newest snapshot first.
    lanes: int = 2
    # Rounds the author may run past the last decided round (background only).
    ahead: int = 1
    group_failures: bool = False
    # Independent measure tiers after correctness, sharing the same CPU pool.
    parallel_measures: int = 1
    parallel_gates: int = 1


@dataclass(frozen=True)
class Budget:
    max_rounds: int | None = 5
    min_rounds: int = 1
    round_timeout_s: float = 1800.0
    max_wall_s: float | None = None
    max_total_tokens: int | None = None
    # Stop when the run's cost reaches this many USD; needs a price.
    max_cost_usd: float | None = None
    plateau_rounds: int = 2
    max_rate_limit_waits: int = 3
    rate_limit_wait_s: float = 300.0
    # With an objective: after this many rounds in a row that do not count, put the best round's files back.
    restore_after: int | None = None
    accept_author_stop: bool = True
    stagnation_rounds: int | None = None


@dataclass(frozen=True)
class Objective:
    """What a run optimizes once its rounds pass: ``metric`` of measure tier ``tier``, higher is better.

    Only a round whose gating ladder passed counts; its score is the measure tier's ``metrics[metric]``
    (``speedup``: the geomean over the baseline, from ``merlin oot run --baseline-from-env``). Passing no
    longer stops the run: it stops on a plateau (no gain of at least ``min_gain``, relative to the best
    score, for ``budget.plateau_rounds`` rounds), when the score reaches ``target``, or on a budget.
    The best-scoring round is the run's result (see :mod:`merlin.agent.nodes.steps.decide`).
    """

    tier: str
    metric: str = "speedup"
    min_gain: float = 0.02
    target: float | None = None
    # Minimum values of this same metric on additional measure tiers.
    minimums: dict[str, float] = field(default_factory=dict)
    # More measure tiers: the score is the geometric mean of the metric over ``tier`` and these.
    also: tuple[str, ...] = ()

    @property
    def tiers(self) -> tuple[str, ...]:
        """Every measure tier the score depends on."""
        return tuple(dict.fromkeys((self.tier, *self.also, *self.minimums)))

    def for_tier(self, tier: str) -> "Objective":
        """Score a specialist on its assigned measurement alone."""
        return replace(self, tier=tier, minimums={}, also=())

    def __setstate__(self, state: dict) -> None:
        # A running study may spawn a worker with an Objective pickled before
        # these fields existed. A missing field retains the original policy.
        self.__dict__.update({"minimums": {}, "also": (), **state})

    def to_dict(self) -> dict:
        record = asdict(self)
        return {k: v for k, v in record.items() if v or k not in ("minimums", "also")}


PRIORITY_FEEDBACK = {
    "cycles-only": "rank measured programs by elapsed cycles",
    "nominal-utilization": "rank measured programs by share of nominal peak",
    "roofline": "rank measured programs by service gaps and demand sensitivity",
}

# Optional feedback treatments are named in the grant id.
FEEDBACK = {
    **PRIORITY_FEEDBACK,
    "cca-brief": "compare the latest checked binary with a pinned development expert",
    "cca-admission": "add pass decisions and independently checked catalog proposals to cca-brief",
    "unused-tools": "list the granted Merlin tools the author did not call last round",
    "diagnosis": "name what the timed programs spend their cycles on",
    "library": "diagnosis, and the library passes that relieve it",
}

# How much the brief tells the author between rounds, least first; each level adds to the one before.
# A level other than the default is named in the grant id (EL3@performance).
FEEDBACK_LEVELS = {
    "verdict": "per round: passed or not and how many checks pass; no check names, details or grader summary",
    "checks": "plus the grader summary, the failing checks with details, regressions and the measured and advisory tiers",
    "performance": "plus the last round's cycles per tier, each labelled with its fidelity and engine",
    "profile": "plus the engines' profile measurements (busy cycles, utilization, instruction mix, traces)",
}
DEFAULT_FEEDBACK_LEVEL = "checks"


def validate_feedback(
    feedback: tuple[str, ...], feedback_level: str, *, cca_bound: bool, design_input: bool, compiler_profile: str | None,
) -> None:
    """Check feedback against the effective arm, both at recipe expansion and at launch."""
    unknown = [f for f in feedback if f not in FEEDBACK]
    if "cca-admission" in feedback and "cca-brief" not in feedback:
        raise ConfigError("cca-admission requires cca-brief")
    if "cca-brief" in feedback and (feedback_level == "verdict" or not cca_bound):
        raise ConfigError("cca-brief requires checks or higher and bound CCA expert_catalog, target and facts")
    if unknown:
        raise ConfigError(f"unknown experiment.feedback {unknown}; known: {', '.join(FEEDBACK)}")
    if PRIORITY_FEEDBACK.keys() & set(feedback) and (len(feedback) != 1 or feedback_level != "performance"):
        raise ConfigError("priority feedback requires a single treatment and performance feedback_level")
    if {"diagnosis", "library"} & set(feedback) and (
        not design_input or feedback_level not in ("performance", "profile")
    ):
        raise ConfigError("experiment.feedback diagnosis and library need oot.design_input, and feedback_level "
                          "performance or profile")
    if "library" in feedback and compiler_profile != "optimized":
        raise ConfigError("experiment.feedback library needs compiler_profile optimized: the author reads the library")
    if not isinstance(feedback_level, str) or feedback_level not in FEEDBACK_LEVELS:
        raise ConfigError(
            f"unknown experiment.feedback_level {feedback_level!r}; "
            f"known: {', '.join(FEEDBACK_LEVELS)}"
        )


@dataclass(frozen=True)
class Experiment:
    """Which level the agent works at, the ablation applied to it, and how much feedback it gets."""

    level: int = 1
    add: tuple[str, ...] = ()
    drop: tuple[str, ...] = ()
    feedback: tuple[str, ...] = ()
    feedback_level: str = DEFAULT_FEEDBACK_LEVEL


@dataclass(frozen=True)
class BoundInput:
    """A tool parameter the run supplies (``task.tool_inputs``), never the agent.

    The broker injects it into the tool's calls when the arm's grant includes the tool, and
    removes it from the schema the agent sees. The path is hidden from the agent in every arm,
    so arms without the tool cannot read what it would have been given.
    """

    tool: str
    param: str
    # As written in the config: a relative path or ``$NAME[/rest]``.
    spec: str
    # None when ``spec`` names a variable that is not set on this machine.
    path: Path | None

    @property
    def name(self) -> str:
        return f"{self.tool}.{self.param}"

    @property
    def private_path(self) -> Path | None:
        """A CCA bank includes all the relative analysis files alongside its catalog."""
        if self.name == "cca.expert_catalog" and self.path is not None:
            return self.path.parent
        return self.path

    @property
    def problem(self) -> str | None:
        """Why this input cannot be hidden or supplied, or None."""
        if self.path is None:
            variable = self.spec[1:].split("/", 1)[0]
            return f"task.tool_inputs {self.name}: ${variable} is not set (environment or .env)"
        return None


@dataclass(frozen=True)
class Seed:
    """Start from an earlier compiler instead of an empty one: a run directory or a git repository."""

    source: Path
    ref: str | None = None  # default: the source's latest version tag, else its HEAD


@dataclass(frozen=True)
class OotSpec:
    """The run builds an out-of-tree compiler in the merlin.oot layout (see merlin.oot).

    ``extends`` makes it an SoC compiler on top of a base: an earlier run's version (its
    ``oot.git``) or a git repository, vendored pinned at ``base/<target>-mlir``. ``unit``
    names the hardware unit the SoC adds. ``input`` is what Merlin hands the compiler:
    ``merlin.prepared`` (the prepared program; the compiler places and lowers everything) or
    ``merlin.placed`` (the program Merlin placed using standard MLIR functions and calls).
    """

    target: str
    flavor: str
    levels: tuple[str, ...]
    extends: Seed | None = None
    unit: str | None = None
    design_input: str | None = None
    input: str = PREPARED
    accepts: tuple[str, ...] = ()
    dispatch_schedules: tuple[str, ...] = ()
    author_lowering: bool = False
    host_compilation: str | None = None
    outlined_dispatches: bool = False
    split_pipeline: bool = False
    output: str = OUTPUT


@dataclass(frozen=True)
class RunConfig:
    name: str
    task: str
    instructions: str
    workspace: Path
    run_dir: Path
    loop: str = "improve"
    experiment: Experiment = field(default_factory=Experiment)
    skills: tuple[Path, ...] = ()
    # Tools that come with the task, granted at every level (and removable by name like any tool).
    task_tools: tuple[str, ...] = ()
    # Paths the task names ($NAME in its text): recorded with digests and repositories for reproduction.
    inputs: dict[str, Path] = field(default_factory=dict)
    # Tool parameters the run supplies (task.tool_inputs): injected by the broker, hidden from the agent.
    tool_inputs: tuple[BoundInput, ...] = ()
    # Inputs owned by grading. They must never be visible to the candidate or author.
    private_inputs: tuple[Path, ...] = ()
    public_tests: Path | None = None
    operator_programs: Path | None = None
    # The variable that names a second, seeded draw of the operator programs, which only the final grade uses.
    operator_draw_env: str | None = None
    operator_draw: Path | None = None
    compiler_profile: str | None = None
    exclude_hw_ctrl: bool = False
    native_target: str | None = None
    authoring_deadline: float | None = None
    grading_deadline: float | None = None
    oot: OotSpec | None = None
    seed: Seed | None = None
    source: Path | None = None
    source_variant: str | None = None
    workspace_template: Path | None = None
    codex: CodexSettings = field(default_factory=CodexSettings)
    tiers: tuple[GradeTier, ...] = ()
    snapshot: bool = True
    grading: GradeSchedule = field(default_factory=GradeSchedule)
    budget: Budget = field(default_factory=Budget)
    forbidden: tuple[str, ...] = ()
    # Seed for the programs final tiers draw (MERLIN_EVAL_SEED); a study sets one for all its arms.
    eval_seed: int | None = None
    # USD per million tokens for the run's model (see merlin.agent.prices), for cost and max_cost_usd.
    price: Price | None = None
    # Optimize past passing: a measure tier's metric (None: the run stops when every gating tier passes).
    objective: Objective | None = None
    # A stage name: the best round's commit in oot.git is also tagged with it (moved if it exists).
    stage: str | None = None
    # The stage section of every round's brief, written by the stage driver (merlin.agent.stages).
    stage_brief: str | None = None
    # Stage-owned evaluator records shared by all of its candidate rounds.
    baseline_receipts: Path | None = None
    execution_receipts: Path | None = None
    comparison_baseline: Path | None = None
    optimization_guides: tuple[str, ...] = ()
    # Stage selection already graded this original seed under the stage's common evaluation seed.
    seed_grade: tuple[str, int, Path] | None = None
    # Team members can start from a known functional snapshot while its broader timing is running.
    grade_seed: bool = True
    # Interactive public replays in team stages share the CPU pool with broader grades.
    prioritize_checks: bool = False
    # Expose provisional timing only for explicitly enabled development stages.
    early_tuning: bool = False
    early_gates: tuple[tuple[str, ...], ...] = ()
    # The stage controller watches the grader while the original author continues repair.
    concurrent_tuning: bool = False
    # Assigned only by the stage driver. Sibling workspaces remain private.
    team_slot: Path | None = None
    # Internal only. A provisional worker scores its own gate execution, never a release grade.
    tuning_witness: tuple[str, str] | None = None

    @property
    def live_feedback(self) -> bool:
        """Allow pending development results without requiring a second team stage."""
        return (self.grading.background and self.experiment.feedback_level in ("performance", "profile")
                and (self.early_tuning or self.objective is not None))

    def bound(self, tool: str) -> dict[str, Path]:
        """The parameters of ``tool`` the run supplies, by name (resolved ones only)."""
        return {b.param: b.path for b in self.tool_inputs if b.tool == tool and b.path is not None}

    @property
    def operator_gate(self) -> tuple[str, ...] | None:
        """The ``merlin oot`` arguments of the gate that grades all of ``operator_programs``, which they name by path."""
        for tier in self.tiers:
            argv = tier.argv
            if (tier.final or tier.advisory or tier.measure or "--max-macs" in argv
                    or not {"merlin.oot", "--bundle-env"} <= set(argv)):
                continue
            programs = config_env(argv[argv.index("--bundle-env") + 1])
            if programs and Path(programs).resolve() == self.operator_programs:
                return (*argv[argv.index("merlin.oot") + 1:], "--bundle", str(self.operator_programs))
        return None

    @property
    def starts_from(self) -> str:
        """What the author's compiler is before its first turn.

        ``empty`` or a ``scaffold`` whose lowering the author writes; or one that already compiles
        programs: a ``seed`` version, a ``template`` or one Merlin ``generated``.
        """
        if self.seed is not None or self.workspace_template is not None:
            return "seed" if self.seed is not None else "template"
        if self.oot is None:
            return "empty"
        return "scaffold" if self.oot.author_lowering else "generated"

    def validate(self) -> None:
        c = self.codex
        c.validate()
        if not self.tiers:
            raise ConfigError("grader.tiers must name at least one grading command")
        both = [t.name for t in self.tiers if t.final and t.advisory]
        if both:
            raise ConfigError(f"grader tiers {both} are both final and advisory; a tier is one or the other")
        mixed = [t.name for t in self.tiers if t.measure and (t.final or t.advisory)]
        if mixed:
            raise ConfigError(f"grader tiers {mixed} are measure and also final or advisory; a tier is one of them")
        concurrent = [t.name for t in self.tiers if t.gate_group or t.measure]
        if len(set(concurrent)) != len(concurrent):
            raise ConfigError("parallel grader tiers need unique names")
        for tier in self.tiers:
            if tier.historical and not tier.final:
                raise ConfigError("historical comparisons require a final tier after compiler selection")
            if (tier.gate_group or tier.measure) and not _stage_name(tier.name):
                raise ConfigError("parallel grader tiers require filesystem-safe names")
            if tier.gate_group is not None and (
                tier.final or tier.measure or tier.advisory or not _stage_name(tier.gate_group)
            ):
                raise ConfigError(f"grader tier {tier.name!r}: gate_group requires a named correctness group")
        groups = [t.gate_group for t in self.tiers if not (t.final or t.measure or t.advisory)]
        for group in set(groups) - {None}:
            first, count = groups.index(group), groups.count(group)
            if groups[first:first + count] != [group] * count:
                raise ConfigError(f"grader correctness group {group!r} must be consecutive")
        unnamed = [t.name for t in self.tiers if t.exclusive is not None and not _stage_name(t.exclusive)]
        if unnamed:
            raise ConfigError(f"grader tiers {unnamed}: exclusive must name a resource (letters, digits, '.', '_', '-')")
        if all(t.final or t.advisory or t.measure for t in self.tiers):
            raise ConfigError(
                "grader.tiers needs a tier that is not final and not advisory and not measure: only those grade rounds"
            )
        self._validate_objective()
        g = self.grading
        if g.parallel_gates < 1:
            raise ConfigError("grader.parallel_gates must be at least 1")
        if g.lanes < 1 or g.ahead < 1 or g.parallel_measures < 1:
            raise ConfigError("grader.lanes, grader.ahead and grader.parallel_measures must be at least 1")
        if g.background and not self.snapshot:
            raise ConfigError("grader.background needs grader.snapshot: a grade cannot run on a workspace being edited")
        validate_feedback(
            self.experiment.feedback, self.experiment.feedback_level,
            cca_bound={"expert_catalog", "target", "facts"} <= self.bound("cca").keys(),
            design_input=bool(self.oot and self.oot.design_input),
            compiler_profile=self.compiler_profile,
        )
        if not self.task.strip():
            raise ConfigError("task prompt is empty")
        b = self.budget
        if type(b.accept_author_stop) is not bool:
            raise ConfigError("budget.accept_author_stop must be a boolean")
        if b.stagnation_rounds is not None and (type(b.stagnation_rounds) is not int or b.stagnation_rounds < 3):
            raise ConfigError("budget.stagnation_rounds must allow at least three decisions")
        if b.max_rounds is None:
            if (type(b.max_wall_s) not in (float, int) or not math.isfinite(b.max_wall_s)
                    or b.max_wall_s <= 0 or b.min_rounds < 0):
                raise ConfigError("wall-only budget needs a positive finite max_wall_s and nonnegative min_rounds")
        elif b.max_rounds < 1 or b.min_rounds < 0 or b.min_rounds > b.max_rounds:
            raise ConfigError("budget needs max_rounds >= 1 and 0 <= min_rounds <= max_rounds")
        if b.max_cost_usd is not None and self.price is None:
            raise ConfigError("budget.max_cost_usd needs a price section (USD per million tokens)")
        ws = self.workspace.resolve()
        if self.compiler_profile not in (None, "native", "framework", "dispatch", "planner", "optimized"):
            raise ConfigError("compiler_profile must be native, framework, dispatch, planner or optimized")
        if self.compiler_profile == "native" and (self.oot or self.seed or self.workspace_template):
            raise ConfigError("a native compiler starts in an empty workspace")
        if self.compiler_profile == "native" and not self.native_target:
            raise ConfigError("a native compiler requires a design for the evaluator")
        if self.compiler_profile not in (None, "native") and self.oot is None:
            raise ConfigError("an assisted compiler profile requires an OOT specification")
        for tier in self.tiers:
            if inside(tier.cwd.resolve(), ws):
                raise ConfigError(f"grader tier {tier.name!r} runs inside the workspace; keep graders outside it")
        for path in c.deny_read:
            if inside(ws, path.resolve()):
                raise ConfigError(f"deny_read path {path} contains the workspace")
        for path in self.private_inputs:
            if inside(ws, path) or inside(path, ws):
                raise ConfigError(f"grader.private_inputs path {path} overlaps the workspace")
        for bound in self.tool_inputs:
            path = bound.private_path
            if path is not None and (inside(ws, path) or inside(path, ws)):
                raise ConfigError(f"task.tool_inputs {bound.name}: {path} overlaps the workspace")
        if self.oot is not None:
            if self.oot.flavor not in ("cpp", "xdsl"):
                raise ConfigError(f"oot.flavor must be cpp or xdsl, not {self.oot.flavor!r}")
            if not self.oot.levels:
                raise ConfigError("oot.levels must name at least one dialect level")
            if self.oot.input not in INPUTS:
                raise ConfigError(f"oot.input must be one of {', '.join(INPUTS)}, not {self.oot.input!r}")
            if self.oot.accepts:
                from merlin.oot.repository.forms import parse_form

                if self.oot.input not in PLACED_INPUTS or len(set(self.oot.accepts)) != len(self.oot.accepts):
                    raise ConfigError("oot.accepts must list distinct dispatch forms for placed MLIR")
                try:
                    for form in self.oot.accepts:
                        if form == "dispatch_tile":
                            raise ValueError("dispatch_tile is derived from the design's typed tile mappings")
                        if form == "dispatch_region":
                            raise ValueError("dispatch_region is derived from the design's region mappings")
                        parse_form(form)
                except ValueError as exc:
                    raise ConfigError(f"oot.accepts: {exc}") from exc
        if self.oot and self.oot.design_input and self.oot.design_input not in self.inputs:
            raise ConfigError(f"design_input {self.oot.design_input!r} is missing from task.paths")
        if self.seed is not None and self.workspace_template is not None:
            raise ConfigError("give either seed or workspace_template, not both")
        if self.oot and self.oot.author_lowering and (self.workspace_template or self.oot.extends):
            raise ConfigError("author_lowering uses the generated scaffold and its agent-authored descendants")
        # The agent's oot tools draw from [2^30, 2^31), so they can never reproduce an evaluation draw.
        if self.eval_seed is not None and not 0 <= self.eval_seed < 2**30:
            raise ConfigError("eval.seed must be in [0, 2^30): larger seeds are the agent's own")

    def _validate_objective(self) -> None:
        o, restore_after = self.objective, self.budget.restore_after
        if o is not None:
            tier = next((t for t in self.tiers if t.name == o.tier), None)
            if tier is None:
                raise ConfigError(f"objective.tier {o.tier!r} names no grader tier")
            if not tier.measure:
                raise ConfigError(f"objective.tier {o.tier!r} must be a measure tier (\"measure\": true)")
            if not o.metric:
                raise ConfigError("objective.metric must name a metric of the measure tier")
            if not o.min_gain >= 0:
                raise ConfigError("objective.min_gain must be at least 0")
            if set(o.tiers) - {t.name for t in self.tiers if t.measure}:
                raise ConfigError("objective.also and objective.minimums must name measure tiers")
        if restore_after is not None:
            if o is None:
                raise ConfigError("budget.restore_after needs an objective: only then is there a best round to restore")
            if restore_after < 1:
                raise ConfigError("budget.restore_after must be at least 1")
        if self.stage is not None and (not _stage_name(self.stage) or self.stage.startswith("version-")):
            raise ConfigError(
                f"stage {self.stage!r} must be a plain tag name (letters, digits, '.', '_', '-') not starting "
                "with version-"
            )


def _stage_name(value: str) -> bool:
    return value.isascii() and bool(value) and value[0].isalnum() and all(
        ch.isalnum() or ch in "_.-" for ch in value
    )


def _objective(data: dict | None) -> Objective | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ConfigError("objective must be an object: {\"tier\": ..., \"metric\": ..., ...}")
    unknown = set(data) - set(Objective.__dataclass_fields__)
    if unknown:
        raise ConfigError(f"unknown objective fields: {', '.join(sorted(unknown))}")
    if "tier" not in data:
        raise ConfigError("objective.tier must name the measure tier that scores rounds")
    target = data.get("target")
    minimums = data.get("minimums", {})
    if not isinstance(minimums, dict) or any(type(v) not in (int, float) or not math.isfinite(v)
                                             for v in minimums.values()):
        raise ConfigError("objective.minimums must map measure tiers to finite numbers")
    try:
        return Objective(
            tier=str(data["tier"]),
            metric=str(data.get("metric", Objective.metric)),
            min_gain=float(data.get("min_gain", Objective.min_gain)),
            target=None if target is None else float(target),
            minimums=minimums, also=tuple(map(str, data.get("also", ()))),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"objective: {exc}") from exc


def _oot(data: dict | None, rel) -> OotSpec | None:
    if not data:
        return None
    extends = data.get("extends")
    author_lowering = data.get("author_lowering", False)
    if type(author_lowering) is not bool:
        raise ConfigError("oot.author_lowering must be a boolean")
    host_compilation = data.get("host_compilation", "backend")
    outlined_dispatches = data.get("outlined_dispatches", data.get("input") == PLACED)
    if type(outlined_dispatches) is not bool or (outlined_dispatches and data.get("input") not in PLACED_INPUTS):
        raise ConfigError("oot.outlined_dispatches requires interface input")
    split_pipeline = data.get("split_pipeline", False)
    if type(split_pipeline) is not bool or (split_pipeline and data.get("input") not in PLACED_INPUTS):
        raise ConfigError("oot.split_pipeline requires placed input and a boolean setting")
    if host_compilation not in ("backend", "merlin"):
        raise ConfigError("oot.host_compilation must be backend or merlin")
    if host_compilation == "merlin" and (data["flavor"] != "xdsl" or data.get("input") not in PLACED_INPUTS):
        raise ConfigError("oot.host_compilation: merlin requires an xDSL interface compiler")
    output = data.get("output", OUTPUT)
    if output not in (OUTPUT, DEVICE_IMAGE):
        raise ConfigError("oot.output must be llvm or device_image")
    if output == DEVICE_IMAGE and (data["flavor"] != "xdsl" or data.get("input") not in PLACED_INPUTS
                                   or extends or host_compilation != "backend"):
        raise ConfigError("oot.output: device_image requires a standalone xDSL compiler with placed input")
    return OotSpec(
        target=str(data["target"]),
        flavor=str(data["flavor"]),
        levels=tuple(data["levels"]),
        extends=Seed(rel(extends["from"]), extends.get("ref")) if extends else None,
        unit=data.get("unit"),
        design_input=data.get("design_input"),
        input=str(data.get("input", PREPARED)),
        accepts=tuple(str(form) for form in data.get("accepts", ())),
        dispatch_schedules=tuple(str(name) for name in data.get("dispatch_schedules", ())),
        author_lowering=author_lowering,
        host_compilation=host_compilation,
        outlined_dispatches=outlined_dispatches,
        split_pipeline=split_pipeline,
        output=output,
    )


def _tool_inputs(data: dict, rel) -> tuple[BoundInput, ...]:
    """``task.tool_inputs``: ``{tool: {param: path or $NAME[/rest]}}``."""
    bound = []
    for tool, params in data.items():
        if not isinstance(params, dict):
            raise ConfigError(f"task.tool_inputs.{tool} must map parameter names to paths")
        for param, spec in params.items():
            spec = str(spec)
            bound.append(BoundInput(str(tool), str(param), spec, _input_path(spec, rel)))
    return tuple(bound)


def _input_path(spec: str, rel) -> Path | None:
    if not spec.startswith("$"):
        return rel(spec)
    variable, _, rest = spec[1:].partition("/")
    value = config_env(variable)
    return rel(str(Path(value) / rest)) if value else None


def _seed_path(spec, rel):
    path = _input_path(spec, rel)
    if path is None:
        raise ConfigError(f"seed.from: prepare or set {spec}")
    return path


def _tier(data: dict) -> dict:
    if data.get("hidden"):
        raise ConfigError(
            f"grader tier {data.get('name')!r}: hidden tiers are gone, because the author saw their failure counts "
            'every round; mark it "final": true to grade it once, after the run stops'
        )
    return data


def default_run_dir(path: Path, name: str, *, design: str | None = None, latest: bool = False) -> Path:
    """Where a run of the config at ``path`` goes when neither the caller nor the file names a directory.

    ``<out>/experiments/<design>/<experiment>/runs/<UTC time>-<config stem>`` (docs/12-output-directories-and-cache/README.md): the
    catalog studies use the selected design and the filename,
    else ``misc/<name>``. A new path is proposed, not created. With ``latest`` (``--resume``, ``final``)
    it is the newest run of this config instead; a new path when there is none.
    """
    from merlin.common import experiment, paths

    exp_design, exp_name = experiment.identify(path, name, design=design)
    if latest:
        found = experiment.latest(exp_design, exp_name, path.stem)
        if found is not None:
            return found
    return paths.run_dir(exp_design, exp_name, path.stem, create=False)


SETTINGS_SUFFIXES = {".json", ".yaml", ".yml"}


class _SettingsLoader(yaml.SafeLoader):
    """Use the settings schema's string keys and reject ambiguous declarations."""

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise yaml.constructor.ConstructorError(
                    None, None, f"invalid or duplicate key {key!r}", key_node.start_mark
                )
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _read_settings(path: Path) -> dict:
    try:
        contents = path.read_text()
        raw = yaml.load(contents, Loader=_SettingsLoader) if path.suffix in {".yaml", ".yml"} else json.loads(contents)
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a run settings object")
    return raw


def _parent_settings(path: Path, raw: dict) -> Path | None:
    if "extends" not in raw:
        return None
    name = raw["extends"]
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix not in SETTINGS_SUFFIXES:
        raise ConfigError(f"{path}: extends must name a sibling settings file")
    parent = (path.parent / name).resolve()
    if parent.parent != path.parent or parent == path:
        raise ConfigError(f"{path}: extends must name a different sibling settings file")
    return parent


def _merge_settings(base: dict, patch: dict) -> dict:
    merged = dict(base)
    for key, value in patch.items():
        previous = merged.get(key)
        if isinstance(previous, dict) and isinstance(value, dict):
            value = _merge_settings(previous, value)
        elif key in {"tiers", "stages"} and isinstance(previous, list) and isinstance(value, dict):
            rows = {row["name"]: row for row in previous}
            for name, changes in value.items():
                if not isinstance(changes, dict) or "name" in changes:
                    raise ConfigError(f"{key}.{name}: use the object key to name the entry")
                rows[name] = _merge_settings(rows.get(name, {"name": name}), changes)
            value = list(rows.values())
        merged[key] = value
    return merged


def excludes_hardware_control(raw: dict) -> bool:
    """Resolve a study or standalone run to the broker and grader policy."""
    if "exclude_hw_ctrl" in raw:  # never ignore a restriction the file asks for under another name
        raise ConfigError("exclude_hw_ctrl is not a setting; use compiler.hardware_control: forbidden or allowed")
    if "compiler" not in raw:
        return False
    compiler = raw["compiler"]
    if not isinstance(compiler, dict) or set(compiler) != {"hardware_control"}:
        raise ConfigError("compiler expects a hardware_control setting")
    policy = compiler["hardware_control"]
    if policy not in ("allowed", "forbidden"):
        raise ConfigError("compiler.hardware_control must be allowed or forbidden")
    return policy == "forbidden"


def read_settings(path: Path) -> dict:
    """Resolve sibling overlays and patch named grader tiers or stages in order."""
    return _settings_stack(path)[0]


def run_variants(raw: dict) -> dict:
    """Resolve named inline runs, each optionally extending another named run."""
    variants = raw.get("runs", {})
    if not isinstance(variants, dict):
        raise ConfigError("study.runs must be a mapping of run names to overlays")
    if variants and not isinstance(raw.get("run"), dict):
        raise ConfigError("study.runs requires an inline base run")
    for name, overlay in variants.items():
        if not isinstance(name, str) or not _stage_name(name) or not isinstance(overlay, dict):
            raise ConfigError("study.runs must map plain names to settings mappings")

    resolved = {}

    def resolve(name, seen):
        if name in seen:
            raise ConfigError(f"study.runs.{name}: cycle in named run overlays")
        if name not in resolved:
            overlay = variants[name]
            parent = overlay.get("extends")
            if "extends" in overlay and (not isinstance(parent, str) or parent not in variants):
                raise ConfigError(f"study.runs.{name}: extends must name another inline run")
            base = raw["run"] if parent is None else resolve(parent, seen | {name})
            resolved[name] = _merge_settings(base, {key: value for key, value in overlay.items() if key != "extends"})
        return resolved[name]

    for name in variants:
        resolve(name, set())
    return resolved


def read_run_settings(path: Path, *, variant: str | None = None) -> dict:
    """Read standalone run settings or resolve one run from a study document."""
    raw = read_settings(path)
    if "arms" in raw:
        base = raw.get("run")
        if not isinstance(base, dict):
            raise ConfigError(f"{path}: expected inline run settings")
        if variant is None:
            return base
        variants = run_variants(raw)
        if variant in variants:
            return variants[variant]
    if variant is not None:
        raise ConfigError(f"{path}: unknown inline run {variant!r}")
    return raw


def _settings_stack(path: Path, seen=frozenset()):
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"{path}: cycle in run configuration overlays")
    raw = _read_settings(path)
    if "experiment" in raw and isinstance(raw["experiment"], str):
        from merlin.agent.experiments.recipes import expand

        return expand(path, raw)
    parent = _parent_settings(path, raw)
    if parent is None:
        return raw, (path,)
    base, inputs = _settings_stack(parent, seen | {path})
    return _merge_settings(base, {k: v for k, v in raw.items() if k != "extends"}), (*inputs, path)


def settings_base(path: Path) -> Path:
    """Resolve study inputs relative to the public YAML and inline run files relative to their base."""
    return _settings_stack(path)[1][0].parent


def settings_digest(path: Path, *, variant: str | None = None) -> str:
    """Pin every settings file, preserving existing standalone and one-overlay receipts."""
    from merlin.common.digest import sha256_bytes, sha256_file

    _, sources = _settings_stack(path)
    digests = [sha256_file(source) for source in reversed(sources)]
    if variant is not None:
        return sha256_bytes(("\n".join([*digests, variant])).encode())
    return digests[0] if len(digests) == 1 else sha256_bytes("".join(digests).encode())


def load_config(path: Path, *, run_dir: Path | None = None, latest: bool = False,
                variant: str | None = None) -> RunConfig:
    """Read standalone or inline run settings. ``run_dir`` overrides the file's value.

    Without either, the run goes to :func:`default_run_dir` (``latest``: the newest existing run).
    A config may name its ``"design"`` when its folder does not say it.
    An overlay can extend a sibling config with ``"extends"``. Objects merge, lists replace,
    and an object keyed by stage or grader-tier name patches entries without moving them.
    ``variant`` selects a named inline overlay in a study.
    """
    path = path.resolve()
    base = settings_base(path)
    raw = read_run_settings(path, variant=variant)
    if "tools" in raw:
        raise ConfigError("the 'tools' section is gone: grant tools with experiment.level, 'with' and 'without'")

    def rel(value: str | None) -> Path | None:
        return None if value is None else (base / value).resolve()

    def text(section: dict, key: str) -> str:
        if f"{key}_file" in section:
            raw_text = (base / section[f"{key}_file"]).read_text()
        else:
            raw_text = str(section.get(key, ""))
        try:
            return Template(raw_text).substitute(paths) if paths else raw_text
        except (KeyError, ValueError) as exc:
            raise ConfigError(f"task.{key}: no value for placeholder {exc}; add it to task.paths") from exc

    name = str(raw.get("name") or path.stem)
    task = raw.get("task", {})
    paths = {}
    for key, spec in task.get("paths", {}).items():
        resolved = _input_path(str(spec), rel)
        if resolved is None:
            variable = str(spec).removeprefix("$").partition("/")[0]
            raise ConfigError(f"task.paths.{key}: set {variable} to the public input path")
        paths[str(key)] = str(resolved)
    experiment = raw.get("experiment", {})
    grader = raw.get("grader", {})
    budget = raw.get("budget", {})
    unknown = set(budget) - set(Budget.__dataclass_fields__)
    if unknown:
        raise ConfigError(f"unknown budget fields: {', '.join(sorted(unknown))}")

    oot = _oot(raw.get("oot"), rel)
    if oot and oot.author_lowering and raw.get("seed"):
        raise ConfigError("author_lowering starts from a fresh scaffold; only later stages may inherit a candidate")

    run_path = path if variant is None else path.with_name(f"{path.stem}-{variant}{path.suffix}")
    resolved_run_dir = (run_dir or rel(raw.get("run_dir"))
                        or default_run_dir(run_path, name, design=raw.get("design"), latest=latest))  # fmt: skip
    private_inputs = []
    declared_private_inputs = grader.get("private_inputs", [])
    if not isinstance(declared_private_inputs, list):
        raise ConfigError("grader.private_inputs must be a list")
    for value in declared_private_inputs:
        if not isinstance(value, str) or not value:
            raise ConfigError("grader.private_inputs entries must be paths or $VARIABLE references")
        if resolved := _input_path(value, rel):
            private_inputs.append(resolved)
    for tier in grader.get("tiers", ()):
        argv = tier.get("argv", ())
        for i, arg in enumerate(argv):
            option, inline, value = arg.partition("=")
            if option in ("--qualified-baseline-env", "--historical-reference-env", "--bundle-env", "--panel-env"):
                binding = value if inline or i + 1 == len(argv) else argv[i + 1]
                if not binding or binding.startswith("-"):
                    raise ConfigError(f"{option} requires an environment variable")
                if path_value := config_env(binding):
                    private_inputs.append(rel(path_value))
    draw_env = grader.get("operator_draw_env")
    draw = rel(config_env(draw_env) or None) if draw_env else None
    if draw is not None:
        private_inputs.append(draw)
    prompt = text(task, "prompt")
    if raw.get("loop") == "compiler" and not prompt:
        from .prompts import text as template

        prompt = template("turns/compiler")
    exclude_hw_ctrl = excludes_hardware_control(raw)
    config = RunConfig(
        exclude_hw_ctrl=exclude_hw_ctrl,
        name=name,
        task=prompt,
        instructions=text(task, "instructions"),
        workspace=rel(raw.get("workspace")) or resolved_run_dir / "workspace",
        run_dir=resolved_run_dir,
        loop=str(raw.get("loop", "improve")),
        experiment=Experiment(
            level=int(experiment.get("level", 1)),
            add=tuple(str(t) for t in experiment.get("with", ())),
            drop=tuple(str(t) for t in experiment.get("without", ())),
            feedback=tuple(str(f) for f in experiment.get("feedback", ())),
            feedback_level=str(experiment.get("feedback_level", DEFAULT_FEEDBACK_LEVEL)),
        ),
        skills=tuple(rel(p) for p in task.get("skills", ())),
        task_tools=tuple(str(t) for t in task.get("tools", ())),
        inputs={k: Path(v) for k, v in paths.items()},
        tool_inputs=_tool_inputs(task.get("tool_inputs", {}), rel),
        private_inputs=tuple(dict.fromkeys(private_inputs)),
        public_tests=rel(config_env(task["public_tests_env"])) if task.get("public_tests_env") else None,
        operator_programs=(rel(config_env(task["operator_programs_env"]))
                           if task.get("operator_programs_env") else None),
        operator_draw_env=draw_env,
        operator_draw=draw,
        compiler_profile=raw.get("compiler_profile"),
        native_target=raw.get("design") if raw.get("compiler_profile") == "native" else None,
        oot=oot,
        seed=Seed(_seed_path(raw["seed"]["from"], rel), raw["seed"].get("ref")) if raw.get("seed") else None,
        source=path,
        source_variant=variant,
        workspace_template=rel(raw.get("workspace_template")),
        codex=CodexSettings.from_dict(raw.get("codex", {}), {}, rel),
        tiers=tuple(
            GradeTier(
                name=str(t["name"]),
                argv=tuple(str(a) for a in t["argv"]),
                cwd=rel(t.get("cwd", ".")),
                timeout_s=float(t.get("timeout_s", 600)),
                final=bool(t.get("final", False)),
                advisory=bool(t.get("advisory", False)),
                measure=bool(t.get("measure", False)),
                exclusive=None if t.get("exclusive") is None else str(t["exclusive"]),
                gate_group=None if t.get("gate_group") is None else str(t["gate_group"]),
            )
            for t in map(_tier, grader.get("tiers", ()))
        ),
        snapshot=bool(grader.get("snapshot", True)),
        grading=GradeSchedule(
            background=bool(grader.get("background", False)),
            lanes=int(grader.get("lanes", GradeSchedule.lanes)),
            ahead=int(grader.get("ahead", GradeSchedule.ahead)),
            group_failures=bool(grader.get("group_failures", False)),
            parallel_measures=int(grader.get("parallel_measures", 1)),
            parallel_gates=int(grader.get("parallel_gates", 1)),
        ),
        budget=Budget(**budget),
        forbidden=tuple(str(p) for p in raw.get("audit", {}).get("forbidden", ())),
        eval_seed=raw.get("eval", {}).get("seed"),
        price=Price.from_dict(raw.get("price")),
        objective=_objective(raw.get("objective")),
        stage=None if raw.get("stage") is None else str(raw["stage"]),
    )
    # Studies replace this experiment with their explicit treatment. Direct
    # runs may opt out with feedback: [] even when all evidence is available.
    if "feedback" not in experiment and config.objective and config.loop == "compiler":
        from dataclasses import replace

        from merlin.agent.experiments import level_tools
        from merlin.agent.nodes.steps.cca import qualified_feedback

        arm = config.experiment
        enabled = (set(level_tools(arm.level)) | set(config.task_tools) | set(arm.add)) - set(arm.drop)
        if selected := qualified_feedback(config, enabled):
            config = replace(config, experiment=replace(config.experiment, feedback=selected))
    config.validate()
    return config
