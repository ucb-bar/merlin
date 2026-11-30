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
  cache (:mod:`merlin.common.cache`, ``runs``) keys outcomes by the compiler's tree, not the
  ELF, so it cannot do this; within one grading the ELF digest does;
- the runs cache itself: a version whose tree, programs and engine build are unchanged since
  an earlier grading reuses its outcomes, and every simulated outcome is recorded for each
  version that produced it.

The result (:class:`Grading`) holds one :class:`~merlin.oot.grading.run.RunReport` per version
(``verdicts()``: one :func:`~merlin.oot.grading.run.verdict` each), and ``comparison()``: cycles
per program side by side, the programs whose pass or fail differs between versions, and each
version's speed against the baseline version (the first, unless ``baseline`` names another):
the baseline's cycles over the version's per program, geometric mean over programs both pass;
above 1 is faster.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

from merlin.common import cpu_pool
from merlin.oot.grading import run as execution
from merlin.oot.grading.probe import _jail, _run, draw, eval_seed
from merlin.oot.grading.run import Outcome, RunReport, Tools
from merlin.oot.repository import versions as history
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.verification import reference

#: Where revisions are written, under the run directory; deleted when grading ends.
SCRATCH = "revisions"
_LABEL = re.compile(r"^([A-Za-z0-9._-]+)=(.+)$")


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
    named = _LABEL.match(rest)
    if named and not Path(rest).exists():
        label, rest = named.group(1), named.group(2)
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
            label = re.sub(r"[^A-Za-z0-9@._~^+-]+", "-", label).strip("-.") or "version"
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

    @property
    def labels(self) -> list[str]:
        return [v.label for v in self.versions]

    @property
    def shared(self) -> int:
        return sum(len(programs) for programs in self.same_elf.values())

    @property
    def passed(self) -> bool:
        return bool(self.reports) and all(r.passed for r in self.reports)

    def verdicts(self) -> dict[str, dict]:
        """One verdict per version: what ``merlin oot run --verdict`` prints for it alone."""
        return {v.label: execution.verdict(r) for v, r in zip(self.versions, self.reports, strict=True)}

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
            checks.append({"name": label, "passed": one["passed"], "detail": detail})
        report = self.reports[self.baseline]
        parts = [f"{c['name']} {sum(x['passed'] for x in verdicts[c['name']]['checks'])}/"
                 f"{len(verdicts[c['name']]['checks'])}" for c in checks]  # fmt: skip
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
    passed = {p: {label: bool(p in o and o[p].passed) for label, o in zip(labels, outcomes)} for p in programs}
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


@dataclass
class _Lane:
    """One version's share of the grading."""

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

    @property
    def todo(self) -> list[int]:
        return [i for i in range(len(self.programs)) if not self.found[i]]


class _Simulations:
    """Engine runs by ELF digest: the first program with a digest executes it, the others take its outcome."""

    def __init__(self):
        self.lock, self.runs = threading.Lock(), {}

    def claim(self, digest: str) -> tuple[Future, bool]:
        with self.lock:
            if digest in self.runs:
                return self.runs[digest], False
            self.runs[digest] = Future()
            return self.runs[digest], True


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
    """
    if not specs:
        raise VersionError("no versions to grade")
    if not 0 <= baseline < len(specs):
        raise VersionError(f"baseline {baseline} is not one of the {len(specs)} versions")
    start = time.monotonic()
    tools = tools or Tools.find()
    seed = eval_seed(seed)
    if out is None:
        out = execution.default_out(engine or fidelity or execution.DEFAULT_FIDELITY, seed)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    versions = materialize(list(specs), out / SCRATCH)
    try:
        grading = _grade(versions, out, engine=engine, fidelity=fidelity, count=count, seed=seed, families=families,
                         sandbox=sandbox, timeout_s=timeout_s, max_dim=max_dim, isa=isa, tools=tools,
                         unpinned=unpinned, sims=sims, design=design, keep=keep, jobs=jobs, priority=priority)  # fmt: skip
    finally:
        cleanup(versions)
    grading.baseline, grading.seconds = baseline, round(time.monotonic() - start, 2)
    return grading


def _grade(versions: list[Version], out: Path, *, engine, fidelity, count, seed, families, sandbox, timeout_s, max_dim,
           isa, tools, unpinned, sims, design, keep, jobs, priority) -> Grading:  # fmt: skip
    manifests = [load(v.repo) for v in versions]
    targets = sorted({m.target for m in manifests})
    if len(targets) != 1:
        raise VersionError(f"the versions compile for different targets ({', '.join(targets)}): grade them apart")
    choice = execution.select(targets[0], fidelity=fidelity, engine=engine, tools=tools, unpinned=unpinned, sims=sims,
                              design=design)  # fmt: skip
    runner = choice.engine
    drawn: dict[tuple[str, ...], list] = {}
    costs: dict[tuple[str, ...], list[float]] = {}
    lanes: list[_Lane] = []
    for version, manifest in zip(versions, manifests, strict=True):
        kinds = tuple(families or manifest.accepts)
        if kinds not in drawn:
            drawn[kinds] = draw(count, seed, kinds=kinds, max_dim=max_dim, unit=manifest.target)
            costs[kinds] = execution.expected_costs(drawn[kinds])
        programs = drawn[kinds]
        lane_out = out / version.label
        report = RunReport.chosen(choice, seed, [p.describe() for p in programs], str(lane_out))
        lane = _Lane(version, manifest, resolve(version.repo), programs, report, lane_out)
        identity = None if keep else execution._identity(version.repo, manifest, report, tools, isa,
                                                         batch=runner.batch)  # fmt: skip
        lane.keys = [execution._key(identity, p, i, seed) if identity else None for i, p in enumerate(programs)]
        lane.found = [execution._reused(key) if key else None for key in lane.keys]
        lane.costs = costs[kinds]
        lanes.append(lane)
    jail = _jail(()) if sandbox else None
    env = tools.compile_env()
    level = cpu_pool.priority() if priority is None else priority

    def build(lane: _Lane) -> None:  # the repository's own build step, once per version that compiles anything
        with cpu_pool.slot(priority=level, label=f"build {lane.version.label}"):
            lane.report.build_error = _run(lane.manifest.build, lane.version.repo, {}, timeout_s * 4, jail, env) or None

    building = [lane for lane in lanes if lane.todo and lane.manifest.build]
    execution.ordered(build, building, len(building))
    items = [(n, i) for n, lane in enumerate(lanes) if not lane.report.build_error for i in lane.todo]
    prepared: dict[tuple[str, int], tuple[list, list]] = {}  # (program text, index) -> (inputs, expected outputs)
    for n, i in items:
        program = lanes[n].programs[i]
        if (program.text, i) not in prepared:
            inputs = execution.inputs_for(execution.signature(program.text), seed, i)
            prepared[program.text, i] = (inputs, reference.evaluate(reference.parse(program.text), inputs))
    grading = Grading(versions, [lane.report for lane in lanes], out=str(out), jobs=execution.jobs_for(len(items), jobs))
    for lane in lanes:
        lane.report.jobs = grading.jobs
    tally = threading.Lock()

    def compile_and_link(item: tuple[int, int]) -> tuple[Outcome, object]:
        lane, i = lanes[item[0]], item[1]
        program = lane.programs[i]
        inputs, expected = prepared[program.text, i]
        return execution._build(lane.version.repo, lane.manifest.compile, lane.plan, program, i, seed,
                                lane.out / program.name, tools=tools, engine=runner, target=lane.manifest.target,
                                timeout_s=timeout_s, jail=jail, env=env, isa=isa, inputs=inputs, expected=expected,
                                priority=level)  # fmt: skip

    def cost(item: tuple[int, int]) -> float:
        return lanes[item[0]].costs[item[1]]

    if runner.batch == 1:
        simulations = _Simulations()

        def one(item: tuple[int, int]) -> Outcome:
            outcome, job = compile_and_link(item)
            if job is None:
                return outcome
            claimed, mine = simulations.claim(outcome.sha256)
            if not mine:
                label, first = claimed.result()
                with tally:
                    grading.same_elf.setdefault(lanes[item[0]].version.label, {})[outcome.program] = label
                return _take(outcome, first)
            try:
                with runner.hold(priority=level, label=f"{runner.name} {outcome.program}"):
                    begun = time.monotonic()
                    runner.execute(tools, [job], timeout_s)
                    outcome.seconds = round(outcome.seconds + time.monotonic() - begun, 2)
            except BaseException as exc:
                claimed.set_exception(exc)
                raise
            claimed.set_result((lanes[item[0]].version.label, outcome))
            with tally:
                grading.simulations += 1
            return outcome

        for item, outcome in zip(items, execution.ordered(one, items, grading.jobs, cost=cost), strict=True):
            lanes[item[0]].done[item[1]] = outcome
    else:  # a batching engine (a remote one): every program built first, then each distinct ELF in groups
        firsts: dict[str, tuple[str, Outcome]] = {}
        queued, copies = [], []
        for item, (outcome, job) in zip(items, execution.ordered(compile_and_link, items, grading.jobs, cost=cost),
                                        strict=True):  # fmt: skip
            lanes[item[0]].done[item[1]] = outcome
            if job is None:
                continue
            if outcome.sha256 in firsts:
                copies.append((lanes[item[0]].version.label, outcome, *firsts[outcome.sha256]))
                continue
            firsts[outcome.sha256] = (lanes[item[0]].version.label, outcome)
            job.unpinned = unpinned
            queued.append(job)
        for first in range(0, len(queued), runner.batch):
            begun = time.monotonic()
            group = queued[first : first + runner.batch]
            runner.execute(tools, group, timeout_s)
            for job in group:
                job.outcome.seconds = round(time.monotonic() - begun, 2)
        for label, outcome, whose, first in copies:
            grading.same_elf.setdefault(label, {})[outcome.program] = whose
            _take(outcome, first)
        grading.simulations = len(queued)
    for lane in lanes:
        if lane.report.build_error:
            continue
        for i in range(len(lane.programs)):
            lane.report.results.append(lane.found[i] or lane.done[i])
            if i in lane.done:
                execution._remember(lane.keys[i], lane.done[i])
        if lane.done:
            execution.prune(lane.report, lane.out, keep=keep)
    return grading


__all__ = ["Grading", "Version", "VersionError", "checkout", "compare", "grade", "is_revision", "materialize", "split"]
