"""Grade several versions of one compiler together: ``merlin oot run REPO@REV REPO@REV2 DIR ...``.

A version is a compiler under test: a directory, or a git revision of a repository
(``PATH@REV``; ``PATH`` may be a checkout, a subdirectory of one, a bare repository or an
agent run directory, whose ``oot.git`` holds every graded round). A revision is written into
a scratch tree under the run directory with ``git archive REV | tar -x`` (no clone, no
worktree, no history) and deleted when grading ends. ``LABEL=SPEC`` names a version;
otherwise its label is the directory's name, with ``@REV`` for a revision.

Every version is graded as :func:`merlin.oot.grading.run.run` grades it alone, at the same
fidelity, on the same engine and with the same seed, so each version's verdict (cycles, and
pass or fail per program) is the one ``merlin oot run`` gives for it. What the versions share:

- the programs: drawn once per family list (versions that accept the same families get the
  same programs), with their seeded inputs and reference outputs computed once;
- the CPU pool: every version's programs go into one pool of workers, ordered longest first
  across versions (:func:`~merlin.oot.grading.run.expected_costs`), each compile holding a CPU
  slot and each simulation the engine's concurrency cap and ``run.cpus`` slots, exactly as in
  one run; nothing is sized N times to the whole machine;
- simulations: programs whose ELFs are byte-identical (same sha256: same compiled code, same
  harness) are simulated once, and every version with that ELF takes the outcome. The runs
  cache (:mod:`merlin.common.cache`, ``runs``) keeps a pass that has no key by tree, so a later
  grading takes it too;
- the runs cache itself: a version whose tree, programs and engine build are unchanged since
  an earlier grading reuses its outcomes, and every simulated outcome is recorded for each
  version that produced it.

The result (:class:`Grading`) holds one :class:`~merlin.oot.grading.run.RunReport` per version
(``verdicts()``: one :func:`~merlin.oot.grading.run.verdict` each), and ``comparison()``: cycles
per program side by side, the programs whose pass or fail differs between versions, and each
version's speed against the baseline version (the first, unless ``baseline`` names another):
the baseline's cycles over the version's per program, geometric mean over programs both pass;
above 1 is faster.

A model's sites and whole phases are graded the same way: :func:`merlin.oot.grading.qualify.grade`
and :func:`merlin.oot.grading.phase.grade` build one :class:`Lane` per version over the same
captured operands and hand them to :func:`execute`, the pool ``grade`` uses. :func:`select` picks
the version a stage keeps: the highest metric among the versions that pass every gate, else the
baseline.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path

from merlin.common import cache, cpu_pool
from merlin.common.text import portable_name
from merlin.oot.grading import run as execution
from merlin.oot.grading.measurement import final_evaluation
from merlin.oot.grading.probe import _jail, _run, draw, eval_seed, kinds_for
from merlin.oot.grading.run import Outcome, RunReport, Tools
from merlin.oot.repository import versions as history
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.verification import reference

#: Where revisions are written, under the run directory; deleted when grading ends.
SCRATCH = "revisions"


class VersionError(ValueError):
    pass


# ---- versions ---------------------------------------------------------------------------------


@dataclass
class Version:
    """One compiler under test: a directory graded in place, or a revision written to a scratch tree."""

    label: str
    spec: str
    repo: Path
    revision: str | None = None
    commit: str | None = None
    # Written by this grading under <out>/revisions and deleted after it.
    scratch: bool = False

    def describe(self) -> dict:
        return {"label": self.label, "spec": self.spec, "repo": str(self.repo), "revision": self.revision,
                "commit": self.commit}  # fmt: skip


def split(spec: str) -> tuple[str | None, str, str | None]:
    """``[LABEL=]PATH[@REV]`` as (label, path, revision); an existing path is a directory, whatever it contains."""
    label, rest = None, str(spec)
    name, equal, specifier = rest.partition("=")
    if equal and name and specifier and portable_name(name, replacement="") == name and not Path(rest).exists():
        label, rest = name, specifier
    if Path(rest).exists() or "@" not in rest:
        return label, rest, None
    path, revision = rest.rsplit("@", 1)
    if not revision:
        raise VersionError(f"{spec}: no revision after '@'")
    return label, path or ".", revision


def is_revision(spec: str) -> bool:
    """Whether ``spec`` names a git revision (``PATH@REV``) rather than a directory."""
    try:
        return split(spec)[2] is not None
    except VersionError:
        return True


def _git(path: Path, *args: str) -> subprocess.CompletedProcess:
    # As merlin.oot.repository.versions runs git: no hooks, filters, system or user configuration.
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0"}  # fmt: skip
    return subprocess.run(["git", *history._SAFE, "-C", str(path), *args], check=False, capture_output=True, env=env)


def checkout(path: Path, revision: str, dest: Path) -> str:
    """Write the files of ``revision`` (of the repository at ``path``) into ``dest``; return the commit id.

    ``git archive`` run in a subdirectory of a checkout archives that subdirectory, so a compiler
    that lives inside a larger repository is written alone. An agent run directory's ``oot.git``
    is used when ``path`` has one.
    """
    if (path / "oot.git").is_dir():
        path = path / "oot.git"
    if not path.is_dir():
        raise VersionError(f"{path}: not a directory")
    found = _git(path, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}")
    if found.returncode != 0:
        raise VersionError(f"{path}: no revision {revision!r} ({found.stderr.decode().strip() or 'unknown'})")
    commit = found.stdout.decode().strip()
    archive = _git(path, "archive", "--format=tar", commit)
    if archive.returncode != 0:
        raise VersionError(f"cannot archive {revision} of {path}: {archive.stderr.decode().strip()}")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True, capture_output=True)
    return commit


def materialize(specs: list[str], scratch: Path) -> list[Version]:
    """The versions ``specs`` name, revisions written under ``scratch``; labels are unique and safe as file names."""
    found: list[Version] = []
    labels: set[str] = set()
    try:
        for spec in specs:
            label, path, revision = split(spec)
            label = label or (f"{Path(path).resolve().name}@{revision}" if revision else Path(path).resolve().name)
            label = portable_name(label, extra="@._~^+-").strip("-.") or "version"
            base, n = label, 2
            while label in labels:
                label, n = f"{base}-{n}", n + 1
            labels.add(label)
            if revision is None:
                if not Path(path).is_dir():
                    raise VersionError(f"{spec}: not a directory")
                found.append(Version(label, str(spec), Path(path).resolve()))
                continue
            dest = scratch / label
            if dest.exists():
                shutil.rmtree(dest)
            version = Version(label, str(spec), dest.resolve(), revision, scratch=True)
            found.append(version)
            version.commit = checkout(Path(path).resolve(), revision, dest)
    except BaseException:
        cleanup(found)
        raise
    return found


def cleanup(versions: list[Version]) -> None:
    """Delete the scratch trees of revisions (and their directory once empty)."""
    for version in versions:
        if version.scratch:
            shutil.rmtree(version.repo, ignore_errors=True)
            try:
                version.repo.parent.rmdir()
            except OSError:
                pass


# ---- grading ----------------------------------------------------------------------------------


@dataclass
class Grading:
    """Every version's run report, in the order given, and what grading them together shared."""

    versions: list[Version]
    reports: list[RunReport]
    baseline: int = 0
    out: str = ""
    # Workers in the one pool (merlin.oot.grading.run.jobs_for over every version's programs).
    jobs: int = 1
    # Engine runs executed; per version, the programs that took another version's run of the same ELF (whose).
    simulations: int = 0
    same_elf: dict[str, dict[str, str]] = field(default_factory=dict)
    seconds: float = 0.0
    # (version index, its run verdict) -> its verdict as its own command prints it (qualify: the model's sites).
    decorate: Callable | None = field(default=None, repr=False, compare=False)

    @property
    def labels(self) -> list[str]:
        return [v.label for v in self.versions]

    @property
    def shared(self) -> int:
        return sum(len(programs) for programs in self.same_elf.values())

    @property
    def passed(self) -> bool:
        if self.decorate is not None:
            return bool(self.reports) and all(v["passed"] for v in self.verdicts().values())
        return bool(self.reports) and all(r.passed for r in self.reports)

    def verdict_of(self, index: int, baseline: int | None = None) -> dict:
        """Version ``index``'s verdict, alone or (``baseline``) with its speed against that version measured, the
        baseline's failures reported and never counted against it (``merlin.oot.grading.run.verdict``, ``gate`` off)."""
        base = None if baseline is None else self.reports[baseline]
        one = execution.verdict(self.reports[index], base, gate=False)
        return self.decorate(index, one) if self.decorate else one

    def verdicts(self) -> dict[str, dict]:
        """One verdict per version: what ``merlin oot run --verdict`` (or ``qualify``) prints for it alone."""
        return {v.label: self.verdict_of(n) for n, v in enumerate(self.versions)}

    def comparison(self) -> dict:
        return compare(self.labels, self.reports, self.baseline)

    def verdict(self) -> dict:
        """A grading verdict: one check per version (passes when all its programs pass), the comparison in metrics."""
        verdicts, comparison = self.verdicts(), self.comparison()
        base = self.labels[self.baseline]
        checks = []
        for label, one in verdicts.items():
            detail = one["summary"]
            speed = comparison["speedup"].get(label)
            if label != base and speed:
                detail += f"; {speed}x the speed of {base}"
            states = [c["passed"] for c in one["checks"]]
            undecided = None in states and False not in states
            checks.append({"name": label, "passed": None if undecided else one["passed"], "detail": detail})
        report = self.reports[self.baseline]
        parts = [f"{label} {sum(bool(c['passed']) for c in one['checks'])}/{len(one['checks'])}"
                 f"{execution.unmeasured(one['checks'])}" for label, one in verdicts.items()]  # fmt: skip
        summary = f"{len(checks)} versions on {report.engine} (seed {report.seed}), programs correct: {', '.join(parts)}"
        metrics = {**comparison, "simulations": self.simulations, "shared": self.shared, "same_elf": self.same_elf,
                   "seconds": self.seconds}  # fmt: skip
        return {"passed": self.passed, "summary": summary, "checks": checks, "metrics": metrics,
                "versions": verdicts, "seed": report.seed, "engine": report.engine,
                "programs": report.programs}  # fmt: skip

    def to_dict(self) -> dict:
        return {"versions": [v.describe() for v in self.versions], "baseline": self.labels[self.baseline],
                "out": self.out, "jobs": self.jobs, "simulations": self.simulations, "same_elf": self.same_elf,
                "seconds": self.seconds, "passed": self.passed,
                "reports": {v.label: r.to_dict() for v, r in zip(self.versions, self.reports, strict=True)}}  # fmt: skip


def compare(labels: list[str], reports: list[RunReport], baseline: int = 0) -> dict:
    """Cycles per program side by side, pass or fail differences, and each version's speed against ``baseline``.

    ``cycles[program][label]`` is None where the version failed that program (or did not draw it).
    ``differences[program][label]`` is None where the program was not measured.
    ``speedup[label]`` is the geometric mean over programs both pass of the baseline's cycles over the
    version's (above 1: faster than the baseline).
    """
    programs: list[str] = []
    outcomes: list[dict[str, Outcome]] = []
    for report in reports:
        outcomes.append({r.program: r for r in report.results})
        programs += [p["name"] for p in report.programs if p["name"] not in programs]
    cycles = {p: {label: (o[p].cycles if p in o and o[p].passed else None) for label, o in zip(labels, outcomes)}
              for p in programs}  # fmt: skip
    passed = {p: {label: p in o and o[p].passed for label, o in zip(labels, outcomes)} for p in programs}
    differences = {p: row for p, row in passed.items() if len(set(row.values())) > 1}
    base = labels[baseline]
    speedup, by_program = {}, {}
    for label in labels:
        ratios = {p: round(row[base] / row[label], 4) for p, row in cycles.items() if row[base] and row[label]}
        by_program[label] = ratios
        speedup[label] = execution.geomean(ratios.values())
    return {"baseline": base, "programs": programs, "cycles": cycles,
            "cycles_geomean": {label: execution.geomean(c for c in (row[label] for row in cycles.values()) if c)
                               for label in labels},
            "passed": {label: r.passed for label, r in zip(labels, reports)}, "differences": differences,
            "speedup": speedup, "speedup_by_program": by_program}  # fmt: skip


def decide(grading: Grading, noise: int = 0) -> dict:
    """Whether the last version of an A/B grading is worth keeping over the baseline: ``{decision, reason}``.

    ``keep``: every program is correct and timed on both, some are faster and none is slower.
    ``drop``: an output became wrong, or some are slower and none faster. ``mixed``: some faster, some slower.
    ``no_change``: the generated code is byte-identical. ``too_close``: every difference is within ``noise``
    cycles, what moving identical code in memory can cost (the engine's ``run.placement_cycles``); a smaller
    difference never counts as faster or slower. ``inconclusive``: the two cannot be compared.
    """
    comparison = grading.comparison()
    base, label = comparison["baseline"], grading.labels[-1]
    before, after = grading.reports[grading.baseline], grading.reports[-1]
    rows = comparison["cycles"]

    def said(decision, reason):
        return {"decision": decision, "reason": reason}

    for report, which in ((before, base), (after, label)):
        if report.build_error:
            return said("inconclusive", f"{which} does not build: {report.build_error}")
        if unmeasured := sorted(r.program for r in report.results if r.passed is None):
            return said("inconclusive", f"{which} was not measured on {', '.join(unmeasured)}")
    passed = [{r.program for r in report.results if r.passed} for report in (before, after)]
    if broken := sorted(passed[0] - passed[1]):
        return said("drop", f"{label} is wrong on {', '.join(broken)}, which {base} gets right")
    if wrong := sorted(set(comparison["programs"]) - passed[0]):
        return said("inconclusive", f"{base} is wrong on {', '.join(wrong)}: fix that first")
    if not rows:
        return said("inconclusive", "no program was compared")
    digests = [{r.program: r.sha256 for r in report.results} for report in (before, after)]
    if digests[0] == digests[1] and all(digests[0].values()):
        return said("no_change", "both versions generate byte-identical code for these programs; "
                                 "the pass did nothing here, so try programs it applies to")
    if untimed := sorted(p for p, row in rows.items() if not (row[base] and row[label])):
        return said("inconclusive", f"no cycles for {', '.join(untimed)}")
    faster = sorted(p for p, row in rows.items() if row[base] - row[label] > noise)
    slower = sorted(p for p, row in rows.items() if row[label] - row[base] > noise)
    if faster and slower:
        return said("mixed", f"faster on {', '.join(faster)} but slower on {', '.join(slower)}: "
                             "restrict the pass to the programs it helps")
    if slower:
        return said("drop", f"slower on {', '.join(slower)}")
    if not faster:
        return said("too_close", f"no program changed by more than {noise} cycles, which the code's address alone can "
                                 "cost: compare larger programs, or ones the pass should help more")
    return said("keep", f"faster on {len(faster)} of {len(rows)} programs and slower on none")


@dataclass
class Lane:
    """One version's share of the grading: its programs, where each goes, and what it shares with other lanes."""

    version: Version
    manifest: object
    plan: object
    programs: list
    report: RunReport
    out: Path
    keys: list = field(default_factory=list)
    found: list = field(default_factory=list)
    costs: list = field(default_factory=list)
    done: dict = field(default_factory=dict)
    # Each program's directory (default <out>/<program name>) and key into the shared materials (execute).
    dests: list = field(default_factory=list)
    shares: list = field(default_factory=list)
    # Grade nothing (qualify: the bundle's recipe is outside the repository's schemes).
    skip: bool = False
    # (index, outcome) once the outcome is final, before it is reported: whole-phase checks and tidying.
    finish: Callable | None = None
    progress: Callable | None = None
    prunes: bool = True

    tools: Tools | None = None

    def __post_init__(self):
        self.dests = self.dests or [self.out / p.name for p in self.programs]
        self.keys = self.keys or [None] * len(self.programs)
        self.found = self.found or [None] * len(self.programs)
        self.costs = self.costs or [1.0] * len(self.programs)

    @property
    def todo(self) -> list[int]:
        return [] if self.skip else [i for i in range(len(self.programs)) if not self.found[i]]


class _Simulations:
    """Engine runs by ELF digest: the first program with a digest executes it, the others take its outcome."""

    def __init__(self):
        self.lock, self.runs = threading.Lock(), {}

    def claim(self, key: str | tuple[int, int]) -> tuple[Future, bool]:
        with self.lock:
            if key in self.runs:
                return self.runs[key], False
            self.runs[key] = Future()
            return self.runs[key], True


class _Shared:
    """Each key's materials (inputs, expected outputs, stored outputs), made once by the first lane that needs them.

    With ``drop``, a key's value is let go once every lane that needs it has taken it, so whole-phase
    captures (large) are in memory only while their phase is being built.
    """

    def __init__(self, make: Callable, users: Counter, *, drop: bool = False):
        self.make, self.users, self.drop = make, Counter(users), drop
        self.lock, self.locks, self.values = threading.Lock(), {}, {}

    def take(self, key):
        with self.lock:
            lock = self.locks.setdefault(key, threading.Lock())
        with lock:
            if key not in self.values:
                self.values[key] = self.make(key)
            value = self.values[key]
            self.users[key] -= 1
            if self.drop and self.users[key] <= 0:
                del self.values[key]
        return value


def _take(outcome: Outcome, first: Outcome) -> Outcome:
    """``outcome`` (built, same ELF as ``first``) decided as ``first`` was: the engine would decide it the same way.

    The detail stays the engine's, so the verdict is the one grading the version alone gives;
    :attr:`Grading.same_elf` records whose run it took.
    """
    outcome.passed, outcome.cycles, outcome.detail = first.passed, first.cycles, first.detail
    outcome.profile = dict(first.profile)
    return outcome


def grade(
    specs: list[str],
    *,
    engine: str | None = None,
    fidelity: str | None = None,
    count: int = 4,
    seed: int | None = None,
    families: tuple[str, ...] | None = None,
    sandbox: bool = False,
    out: Path | None = None,
    timeout_s: float = 300.0,
    max_dim: int = 96,
    isa: str | None = None,
    tools: Tools | None = None,
    unpinned: bool = False,
    sims: Path | None = None,
    design: Path | None = None,
    keep: bool = False,
    jobs: int | None = None,
    priority: int | None = None,
    baseline: int = 0,
) -> Grading:
    """Grade every version ``specs`` names on the same programs, engine and seed, in one pool of workers.

    Options are :func:`merlin.oot.grading.run.run`'s; ``jobs`` bounds the workers of the whole
    grading, not of each version. ``baseline`` is the index of the version speeds are measured
    against. Each version's programs go to ``<out>/<label>``; revisions are written to
    ``<out>/revisions/<label>`` and deleted afterwards. Raises VersionError for a spec that names
    nothing, ToolsMissing or PinMismatch as ``run`` does, all before any program is compiled.
    :func:`merlin.oot.grading.qualify.grade` (a model's sites) and :func:`merlin.oot.grading.phase.grade`
    (its whole phases) grade versions the same way, through :func:`together` and :func:`execute`.
    """
    seed = eval_seed(seed)
    if out is None:
        out = execution.default_out(engine or fidelity or execution.DEFAULT_FIDELITY, seed)

    def grade_them(versions: list[Version], out: Path) -> Grading:
        return _grade(versions, out, engine=engine, fidelity=fidelity, count=count, seed=seed, families=families,
                      sandbox=sandbox, timeout_s=timeout_s, max_dim=max_dim, isa=isa, tools=tools, unpinned=unpinned,
                      sims=sims, design=design, keep=keep, jobs=jobs, priority=priority)  # fmt: skip

    return together(specs, out, grade_them, baseline=baseline)


def together(specs: list[str], out: Path, grade_them: Callable, *, baseline: int = 0) -> Grading:
    """Write ``specs``' revisions under ``<out>/revisions``, ``grade_them(versions, out)``, then delete the revisions.

    The frame every multi-version grading shares: no versions or a baseline out of range is a
    VersionError before anything is written; the grading records the baseline and its wall time.
    """
    if not specs:
        raise VersionError("no versions to grade")
    if not 0 <= baseline < len(specs):
        raise VersionError(f"baseline {baseline} is not one of the {len(specs)} versions")
    start = time.monotonic()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    versions = materialize(list(specs), out / SCRATCH)
    try:
        grading = grade_them(versions, out)
    finally:
        cleanup(versions)
    grading.baseline, grading.seconds = baseline, round(time.monotonic() - start, 2)
    return grading


def engine_for(versions: list[Version], *, fidelity, engine, tools, unpinned, sims, design) -> tuple[list, object]:
    """Every version's manifest, and the engine choice they all run on (one target: versions of one compiler)."""
    manifests = [load(v.repo) for v in versions]
    targets = sorted({m.target for m in manifests})
    if len(targets) != 1:
        raise VersionError(f"the versions compile for different targets ({', '.join(targets)}): grade them apart")
    tools = tools or Tools.find(repo=versions[0].repo)
    choice = execution.select(targets[0], fidelity=fidelity, engine=engine, tools=tools, unpinned=unpinned, sims=sims,
                              design=design)  # fmt: skip
    return manifests, choice


def _grade(versions: list[Version], out: Path, *, engine, fidelity, count, seed, families, sandbox, timeout_s, max_dim,
           isa, tools, unpinned, sims, design, keep, jobs, priority) -> Grading:  # fmt: skip
    manifests, choice = engine_for(versions, fidelity=fidelity, engine=engine, tools=tools, unpinned=unpinned,
                                   sims=sims, design=design)  # fmt: skip
    drawn = {}
    costs = {}
    lanes: list[Lane] = []
    for version, manifest in zip(versions, manifests, strict=True):
        kinds = kinds_for(families, manifest)
        key = (kinds, getattr(manifest, "tile_mappings", ()), getattr(manifest, "elementwise_mappings", ()),
               manifest.target, getattr(manifest, "outlined_dispatches", False))
        if key not in drawn:
            drawn[key] = draw(count, seed, kinds=kinds, max_dim=max_dim, unit=manifest.target,
                                manifest=manifest, design=design, declared_only=not families)
            costs[key] = execution.expected_costs(drawn[key])
        programs = drawn[key]
        lane_out = out / version.label
        report = RunReport.chosen(choice, seed, [p.describe() for p in programs], str(lane_out))
        selected = tools or Tools.find(repo=version.repo)
        identity = None if keep else execution._identity(version.repo, manifest, report, selected, isa,
                                                         batch=choice.engine.batch)  # fmt: skip
        keys = [execution._key(identity, p, i, seed) if identity else None for i, p in enumerate(programs)]
        lanes.append(Lane(version, manifest, resolve(version.repo), programs, report, lane_out, keys=keys,
                           found=[execution._reused(key) if key else None for key in keys], costs=costs[key],
                           shares=[(p.text, i) for i, p in enumerate(programs)], tools=selected))  # fmt: skip

    # A share is a program text and its index; versions that share one compile the same drawn program.
    drawn_as = {share: (program, lane.manifest.target)
                for lane in lanes for share, program in zip(lane.shares, lane.programs, strict=True)}

    def materials(share: tuple[str, int]) -> tuple[list, list, None]:  # seeded inputs and the reference's outputs
        text, index = share
        program, target = drawn_as[share]
        inputs = execution.program_inputs(program, execution.signature(text), target, None, seed, index)
        return inputs, reference.evaluate(reference.parse(text), inputs), None

    grading = Grading(versions, [lane.report for lane in lanes], out=str(out))
    execute(lanes, grading, choice.engine, materials, tools=tools, seed=seed, timeout_s=timeout_s,
            jail=_jail(()) if sandbox else None, isa=isa, unpinned=unpinned, keep=keep, jobs=jobs, priority=priority)
    return grading


def execute(lanes: list[Lane], grading: Grading, runner, materials: Callable, *, tools: Tools | None, seed: int,
            timeout_s: float, jail, isa, unpinned: bool, keep: bool, jobs: int | None, priority: int | None,
            cap: int | None = None, drop: bool = False, share_execution: bool = True) -> None:  # fmt: skip
    """Build, run and report every lane's programs in one pool; fill each lane's report and ``grading``'s tallies.

    Each version's own build step runs first, once per version that compiles anything. Then every
    program of every version is one item of :func:`merlin.oot.grading.run.ordered`, costliest first:
    its materials (``materials(share) -> (inputs, expected, goldens)``, made once per share under a
    CPU slot and, with ``drop``, let go once the last lane took them), its compile and link under a
    CPU slot, and its simulation under the engine's hold, once per distinct ELF. ``jobs`` bounds the
    workers (:func:`~merlin.oot.grading.run.jobs_for`); when it is not given, so does ``cap``.
    Setting ``share_execution=False`` runs every linked program independently. Each
    outcome is recorded in the runs cache when its lane has a key, then handed to the lane's
    ``finish``. Results keep each lane's program order.
    """
    share_execution = share_execution and not final_evaluation()
    lane_tools = {lane.version.label: (lane.tools or tools or Tools.find(repo=lane.version.repo))
                  for lane in lanes}
    envs = {label: selected.compile_env() for label, selected in lane_tools.items()}
    tools = lane_tools[lanes[0].version.label]
    level = cpu_pool.priority() if priority is None else priority

    def build(lane: Lane) -> None:  # the repository's own build step, once per version that compiles anything
        with cpu_pool.slot(priority=level, label=f"build {lane.version.label}"):
            lane_jail = jail(lane) if callable(jail) else jail
            lane.report.build_error = _run(lane.manifest.build, lane.version.repo, {}, timeout_s * 4,
                                           lane_jail, envs[lane.version.label]) or None

    building = [lane for lane in lanes if lane.todo and lane.manifest.build]
    execution.ordered(build, building, len(building))
    todo = [set() if lane.report.build_error else set(lane.todo) for lane in lanes]
    width = max((len(lane.programs) for lane in lanes), default=0)
    # Index-major: the lanes' builds of one program (equal cost) start together and share its materials.
    items = [(n, i) for i in range(width) for n in range(len(lanes)) if i in todo[n]]
    shared = _Shared(materials, Counter(lanes[n].shares[i] for n, i in items), drop=drop)
    grading.jobs = execution.jobs_for(len(items), jobs)
    if jobs is None and cap:
        grading.jobs = max(1, min(grading.jobs, cap))
    for lane in lanes:
        lane.report.jobs = grading.jobs

    def compile_and_link(item: tuple[int, int]) -> tuple[Outcome, object]:
        lane, i = lanes[item[0]], item[1]
        program = lane.programs[i]
        if lane.progress:
            lane.progress(i, "compiling")
        with cpu_pool.slot(priority=level, label=f"prepare {program.name}"):
            inputs, expected, goldens = shared.take(lane.shares[i])
        return execution._build(lane.version.repo, lane.manifest.compile, lane.plan, program, i, seed, lane.dests[i],
                                tools=lane_tools[lane.version.label], engine=runner, target=lane.manifest.target, timeout_s=timeout_s,
                                jail=jail(lane) if callable(jail) else jail,
                                env=envs[lane.version.label], isa=isa, inputs=inputs, expected=expected, goldens=goldens,
                                priority=level)  # fmt: skip

    def settle(item: tuple[int, int], outcome: Outcome) -> Outcome:
        lane, i = lanes[item[0]], item[1]
        lane.done[i] = outcome
        execution._remember(lane.keys[i], outcome)  # the engine's decision, before the lane adds its own
        if lane.finish:
            lane.finish(i, outcome)
        return outcome

    def cost(item: tuple[int, int]) -> float:
        return lanes[item[0]].costs[item[1]]

    if runner.batch == 1:
        simulations = _Simulations()
        identity = execution._engine_identity(lanes[0].report, runner, isa, timeout_s) if share_execution and not keep else None

        def one(item: tuple[int, int]) -> tuple[Outcome, bool, str | None]:
            """The outcome, whether the engine ran for it, and else the version whose run it took."""
            outcome, job = compile_and_link(item)
            if job is None:
                return settle(item, outcome), False, None
            claimed, mine = simulations.claim(outcome.sha256 if share_execution else item)
            if not mine:
                label, first = claimed.result()
                return settle(item, _take(outcome, first)), False, label
            keyed = identity and lanes[item[0]].keys[item[1]] is None
            key = cache.key("elf", {**identity, "elf": outcome.sha256}) if keyed else None
            if saved := key and execution._reused(key, "ELF"):
                claimed.set_result((lanes[item[0]].version.label, saved))
                return settle(item, _take(outcome, saved)), False, None
            try:
                if lanes[item[0]].progress:
                    lanes[item[0]].progress(item[1], "queued")
                with runner.hold(priority=level, label=f"{runner.name} {outcome.program}"):
                    if lanes[item[0]].progress:
                        lanes[item[0]].progress(item[1], "simulating")
                    begun = time.monotonic()
                    runner.execute(tools, [job], timeout_s)
                    outcome.seconds = round(outcome.seconds + time.monotonic() - begun, 2)
            except BaseException as exc:
                claimed.set_exception(exc)
                raise
            # A copy: a lane's finish may change its own outcome (a forbidden instruction), never the engine's.
            claimed.set_result((lanes[item[0]].version.label, replace(outcome, profile=dict(outcome.profile))))
            if outcome.passed and not outcome.profile:  # a profile names report files of this run
                execution._remember(key, outcome)
            return settle(item, outcome), True, None

        # Several versions share runs, and a session follows its progress, so those stay in this process.
        alone = len(lanes) == 1 and lanes[0].progress is None
        for (n, i), (outcome, ran, label) in zip(
                items, execution.ordered(one, items, grading.jobs, cost=cost, processes=alone), strict=True):  # fmt: skip
            lanes[n].done[i] = outcome
            grading.simulations += ran
            if label is not None:  # by the name the lane reports (a whole phase's, not its compiler-facing "forward")
                grading.same_elf.setdefault(lanes[n].version.label, {})[outcome.program] = label
    else:  # a batching engine (a remote one): every program built first, then each distinct ELF in groups
        firsts: dict[str | tuple[int, int], tuple[str, Outcome]] = {}
        queued, copies, built = [], [], []
        for item, (outcome, job) in zip(items, execution.ordered(compile_and_link, items, grading.jobs, cost=cost),
                                        strict=True):  # fmt: skip
            built.append((item, outcome))
            if job is None:
                continue
            key = outcome.sha256 if share_execution else item
            if key in firsts:
                copies.append((lanes[item[0]].version.label, outcome, *firsts[key]))
                continue
            firsts[key] = (lanes[item[0]].version.label, outcome)
            job.unpinned = unpinned
            queued.append(job)
            if lanes[item[0]].progress:
                lanes[item[0]].progress(item[1], "queued")
        for first in range(0, len(queued), runner.batch):
            begun = time.monotonic()
            group = queued[first : first + runner.batch]
            pending = {id(job.outcome) for job in group}
            for item, outcome in built:
                if id(outcome) in pending and lanes[item[0]].progress:
                    lanes[item[0]].progress(item[1], "simulating")
            runner.execute(tools, group, timeout_s)
            for job in group:
                job.outcome.seconds = round(time.monotonic() - begun, 2)
        for _, outcome, _, first in copies:  # every copy decided before any lane's finish changes an outcome
            _take(outcome, first)
        grading.simulations = len(queued)
        for item, outcome in built:
            settle(item, outcome)
        for label, outcome, whose, _ in copies:
            grading.same_elf.setdefault(label, {})[outcome.program] = whose
    for lane in lanes:
        if lane.report.build_error or lane.skip:
            continue
        for i in range(len(lane.programs)):
            if lane.found[i] is not None and lane.finish:
                lane.finish(i, lane.found[i])
            lane.report.results.append(lane.found[i] or lane.done[i])
        if lane.done and lane.prunes:
            execution.prune(lane.report, lane.out, keep=keep)


# ---- choosing a version -------------------------------------------------------------------------


@dataclass
class Selection:
    """The version :func:`select` chose, and every version ranked with why each was excluded.

    ``ranking`` rows are ``{label, value, eligible, reasons}``: the eligible versions first, highest
    ``value`` (the metric) first and, on a tie, the one listed earlier; then the excluded ones in the
    order listed, each with its reasons. ``fallback`` is true when no version passed every gate and
    the winner is the baseline.
    """

    winner: str
    metric: str
    fallback: bool
    ranking: list[dict]

    def to_dict(self) -> dict:
        return {"winner": self.winner, "metric": self.metric, "fallback": self.fallback, "ranking": self.ranking}


_COMPARE = {">=": float.__ge__, "<=": float.__le__, "==": float.__eq__, "!=": float.__ne__, ">": float.__gt__,
            "<": float.__lt__}  # fmt: skip


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _numeric_gate(text):
    for op in _COMPARE:
        name, present, bound = map(str.strip, text.partition(op))
        if present and name and portable_name(name, replacement="") == name:
            digits = bound.removeprefix("-")
            if digits and digits[0] in "0123456789" and all(ch in "0123456789.eE+-" for ch in digits):
                try:
                    if _finite(limit := float(bound)):
                        return name, op, bound, limit
                except ValueError:
                    break
    return None


def value(grading: Grading, label: str, metric: str, *, verdicts: dict | None = None,
          comparison: dict | None = None):  # fmt: skip
    """A version's ``metric``: its entry in the comparison (``speedup``, ``cycles_geomean``), else its verdict's
    ``metrics[metric]`` (``cycles``, ``sites_chosen``, ...); None when it has neither."""
    comparison = grading.comparison() if comparison is None else comparison
    if isinstance(comparison.get(metric), dict) and label in comparison[metric]:
        return comparison[metric][label]
    verdicts = grading.verdicts() if verdicts is None else verdicts
    return verdicts[label].get("metrics", {}).get(metric)


def select(grading: Grading, gates=("passed",), metric: str = "speedup") -> Selection:
    """The version with the highest ``metric`` among those that pass every gate; the baseline when none does.

    A gate is ``"passed"`` (the version's verdict passes), the name of a check its verdict must pass
    (``"forward.matmul_0"``, ``"quantization"``), ``"<metric> <op> <number>"`` over :func:`value` with
    op one of ``>= <= > < == !=`` (``"speedup >= 1.05"``), or a callable ``(label, verdict)`` returning
    why the version fails it, or None. A version with no numeric ``metric`` is excluded too. Ties go to
    the version listed first, so the same grading always selects the same version.
    """
    verdicts, comparison = grading.verdicts(), grading.comparison()
    eligible, excluded = [], []
    for order, label in enumerate(grading.labels):
        one, reasons = verdicts[label], []
        for gate in gates:
            if callable(gate):
                reason = gate(label, one)
            elif gate == "passed":
                reason = None if one.get("passed") else f"failed: {one.get('summary', '')}"
            elif parsed := _numeric_gate(gate):
                name, op, bound, limit = parsed
                got = value(grading, label, name, verdicts=verdicts, comparison=comparison)
                passes = _finite(got) and _COMPARE[op](float(got), limit)
                reason = None if passes else f"{name} {got} is not {op} {bound}"
            else:
                check = next((c for c in one.get("checks", ()) if c.get("name") == gate), None)
                reason = (f"no check {gate!r}" if check is None else None if check.get("passed")
                          else f"{gate} failed: {check.get('detail', '')}")  # fmt: skip
            if reason:
                reasons.append(reason)
        got = value(grading, label, metric, verdicts=verdicts, comparison=comparison)
        if not _finite(got):
            got = None
            reasons.append(f"no {metric}")
        (excluded if reasons else eligible).append((order, {"label": label, "value": got, "eligible": not reasons,
                                                            "reasons": reasons}))  # fmt: skip
    eligible.sort(key=lambda pair: (-pair[1]["value"], pair[0]))
    ranking = [row for _, row in eligible] + [row for _, row in excluded]
    if eligible:
        return Selection(ranking[0]["label"], metric, False, ranking)
    return Selection(grading.labels[grading.baseline], metric, True, ranking)


__all__ = ["Grading", "Lane", "Selection", "Version", "VersionError", "checkout", "compare", "engine_for", "execute",
           "grade", "is_revision", "materialize", "select", "split", "together", "value"]
