"""Qualify a compiler on a real model's contraction sites: ``merlin oot qualify``.

``probe`` and ``run`` draw synthetic programs. This module takes an ``m2m.bundle``
capture, prepares it with Merlin's frontend and lists its integer contractions
(``i8 x i8 -> i32`` matmuls; convolutions appear here already in im2col form). It
chooses a few sites (or all of them), seeded and preferring distinct shapes, and skips batched
sites and those above ``max_macs`` so RTL time stays bounded. Each chosen site becomes the
probe's ``matmul`` program with the site's own (M, K, N), and runs through
:mod:`merlin.oot.grading.run` (on the simulator it chooses) on the operands the model feeds that site: the reference
evaluates the prepared program on the bundle's arguments and keeps both operands
(activations and weights). A bundle without stored tensors gets seeded int8 operands
instead; the report says which.

This qualifies the model's contraction layer, not the model: no other op is compiled
and nothing is dispatched between sites. With a baseline compiler, the same sites run through
both on the same operands and the verdict adds ``run --baseline``'s speedup metrics; several
versions are graded together by :func:`grade` (:mod:`merlin.oot.grading.versions`).
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, prepare
from merlin.common import cpu_pool
from merlin.compiler.frontend import ir
from merlin.oot.grading import run as execution
from merlin.oot.grading import versions
from merlin.oot.grading.probe import Program, _jail, eval_seed, matmul_program
from merlin.oot.repository import forms
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import IFACE
from merlin.verification import reference
from merlin.verification.numerical import load_program


@dataclass
class Site:
    """One integer contraction of a bundle program: ``shape`` is (M, K, N), batch first when batched."""

    program: str
    region: str
    index: int  # top-level op index in the prepared program
    shape: tuple[int, ...]
    data: str = ""  # "model" or "random"
    inputs: list = field(default_factory=list, repr=False)

    @property
    def name(self) -> str:
        return f"{self.program}.{self.region}"

    @property
    def macs(self) -> int:
        return math.prod(self.shape)

    def describe(self) -> dict:
        data = {"data": self.data} if self.data else {}
        return {"site": self.name, "shape": "x".join(map(str, self.shape)), "macs": self.macs, **data}


def sites(module, program: str) -> list[Site]:
    """Every top-level integer contraction of a prepared program, named by its ``prov.region_id``."""
    found = []
    for index, op in enumerate(ir.entry_function(module).body.block.ops):
        if ir.integer_contraction(op):
            lhs, rhs = (v.type.get_shape() for v in op.inputs)
            region = op.attributes.get("prov.region_id")
            found.append(Site(program, region.data if region else f"contraction_{index}", index,
                              (*lhs, rhs[-1])))  # fmt: skip
    return found


def choose(found: list[Site], count: int | None, seed: int, max_macs: int) -> tuple[list[Site], list[dict]]:
    """``count`` sites (None: every eligible one), one per distinct shape first, seeded; and why each other site was
    skipped. A site is eligible unless batched or above ``max_macs`` multiply-accumulates (0 or less: no bound)."""
    skipped, eligible = [], []
    for s in found:
        large = max_macs > 0 and s.macs > max_macs
        reason = "batched" if len(s.shape) != 3 else f"above {max_macs} MACs" if large else ""
        if reason:
            skipped.append({**s.describe(), "reason": reason})
        else:
            eligible.append(s)
    rng = random.Random(seed)
    by_shape: dict[tuple, list[Site]] = {}
    for s in eligible:
        by_shape.setdefault(s.shape, []).append(s)
    shapes = sorted(by_shape)
    rng.shuffle(shapes)
    first = [rng.choice(by_shape[shape]) for shape in shapes]
    rest = [s for s in eligible if s not in first]
    rng.shuffle(rest)
    chosen = (first + rest)[:count] if count is not None else first + rest
    skipped += [{**s.describe(), "reason": "not drawn"} for s in eligible if s not in chosen]
    return sorted(chosen, key=lambda s: (s.program, s.index)), skipped


class _Captured(Exception):
    """Every chosen site's operands are in hand: stop evaluating the model."""


def capture(bundle: Path, program: str, module, chosen: list[Site], seed: int) -> None:
    """Fill each site's ``inputs`` with the operands the model computes, else seeded int8 values."""
    wanted = {s.index: s for s in chosen}
    if not wanted:
        return
    try:
        arguments = load_program(bundle, program, io_only=True).arguments
    except (OSError, KeyError, StopIteration, ValueError):
        arguments = None
    if arguments is not None:

        def substitute(op, index, results, env):
            if index in wanted:
                site = wanted[index]
                site.inputs, site.data = [np.asarray(env[id(v)]) for v in op.inputs], "model"
                # The site's own program must reproduce the model's contraction exactly, or this tool is wrong.
                text = matmul_program(*site.shape)
                if not np.array_equal(reference.evaluate(reference.parse(text), site.inputs)[0], results[0]):
                    raise RuntimeError(f"{site.name}: the extracted program does not reproduce the model's output")
                if all(s.data for s in chosen):
                    raise _Captured
            return None

        try:
            reference.evaluate(module, arguments, substitute=substitute)
        except _Captured:
            pass
    for i, s in enumerate(chosen):
        if not s.data:
            params = execution.signature(matmul_program(*s.shape))
            s.inputs, s.data = execution.inputs_for(params, seed, i), "random"


def capture_all(bundle: Path, modules: dict, chosen: list[Site], seed: int, jobs: int | None = None) -> None:
    """:func:`capture` for every program with a chosen site, up to ``jobs`` programs at once
    (:func:`merlin.oot.grading.run.jobs_for`), each holding a CPU slot while the model is evaluated.

    Programs are independent: each fills only its own sites, and a site's seeded fallback depends only on
    its position among its program's sites. The operands are a serial capture's, in the same order.
    """
    work = [(name, module, [s for s in chosen if s.program == name]) for name, module in modules.items()]
    work = [item for item in work if item[2]]

    def one(item) -> None:
        name, module, wanted = item
        with cpu_pool.slot(priority=cpu_pool.PREPARE, label=f"capture {name}"):
            capture(bundle, name, module, wanted, seed)

    execution.ordered(one, work, execution.jobs_for(len(work), jobs))




def _refused_recipe(repo: Path, manifest, bundle: Path) -> list[str]:
    """Why the bundle's recipe is outside the repository's ``quantization/schemes.json`` (empty: admitted)."""
    from merlin.oot.repository.hooks import admit_recipe, recipe_of
    from merlin.oot.repository.hooks import load as load_hooks

    hooks = load_hooks(repo, manifest)
    return admit_recipe(hooks.schemes, recipe_of(bundle)) if hooks.schemes else []


def operands_digest(arrays) -> str:
    """The sha256 of operands (dtype, shape and bytes of each): a site's data, for the runs cache."""
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(f"{array.dtype.str}{array.shape}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def qualify(repo: Path, bundle: Path, *, program: str | None = None, count: int | None = 3, seed: int | None = None,
            engine: str | None = None, fidelity: str | None = None, max_macs: int = 1 << 21, sandbox: bool = False,
            out: Path | None = None, timeout_s: float = 600.0, isa: str | None = None, tools=None,
            unpinned: bool = False, sims: Path | None = None, design: Path | None = None,
            jobs: int | None = None, priority: int | None = None, baseline: Path | str | None = None,
            keep: bool = False) -> dict:  # fmt: skip
    """Compile and execute ``count`` of the bundle's contraction sites (None: every eligible one); return a verdict.

    Up to ``jobs`` sites are worked on at once (:func:`merlin.oot.grading.run.jobs_for`), the largest
    first, each holding CPU slots at ``priority`` (see :mod:`merlin.oot.grading.run`), and as many
    programs are evaluated at once to capture the sites' operands (:func:`capture_all`).

    ``baseline`` (a directory or ``PATH@REV``) is graded on the same sites and operands, in the same
    pool (:func:`grade`): the verdict adds ``run --baseline``'s metrics (``baseline_cycles``, ``speedup``,
    ``speedup_by_program``, ``baseline_cycles_by_program``) and ``baseline_failed``. A site the baseline
    fails is reported there and in its check's detail, and never fails the candidate. Sites go to
    ``<out>/<site>``, or ``<out>/candidate/<site>`` and ``<out>/baseline/<site>`` with a baseline.
    """
    seed = eval_seed(seed)
    out = Path(out or execution.default_out(f"qualify-{engine or fidelity or execution.DEFAULT_FIDELITY}",
                                            seed)).resolve()  # fmt: skip
    specs = [str(repo)] if baseline is None else [str(baseline), str(repo)]
    places = [out] if baseline is None else [out / "baseline", out / "candidate"]
    grading = grade(specs, bundle, program=program, count=count, seed=seed, engine=engine, fidelity=fidelity,
                    max_macs=max_macs, sandbox=sandbox, out=out, timeout_s=timeout_s, isa=isa, tools=tools,
                    unpinned=unpinned, sims=sims, design=design, jobs=jobs, priority=priority, keep=keep,
                    places=places)  # fmt: skip
    return grading.verdict_of(len(specs) - 1, None if baseline is None else 0)


def grade(specs: list[str], bundle: Path, *, program: str | None = None, count: int | None = 3,
          seed: int | None = None, engine: str | None = None, fidelity: str | None = None, max_macs: int = 1 << 21,
          sandbox: bool = False, out: Path | None = None, timeout_s: float = 600.0, isa: str | None = None,
          tools=None, unpinned: bool = False, sims: Path | None = None, design: Path | None = None,
          jobs: int | None = None, priority: int | None = None, keep: bool = False, baseline: int = 0,
          places: list[Path] | None = None) -> versions.Grading:  # fmt: skip
    """Grade every version ``specs`` names (``[LABEL=]PATH[@REV]``) on the same sites of ``bundle``, in one pool.

    The sites are chosen and their operands captured once; each version gets the program its input
    form asks for, compiled, linked and run as :func:`qualify` runs it alone, and identical ELFs are
    simulated once (:func:`merlin.oot.grading.versions.execute`). ``grading.verdicts()`` holds each
    version's :func:`qualify` verdict; ``comparison()`` its cycles per site and speed against version
    ``baseline``. Each version's sites go to ``<out>/<label>`` (``places``, one directory per version,
    overrides that); revisions are written under ``<out>/revisions`` and deleted afterwards. An
    unchanged version reuses its earlier outcomes from the runs cache, keyed by the site's operands
    as well as its program (``keep`` and ``$MERLIN_OOT_FRESH=1`` turn that off).
    """
    seed = eval_seed(seed)
    out = out or execution.default_out(f"qualify-{engine or fidelity or execution.DEFAULT_FIDELITY}", seed)
    options = dict(program=program, count=count, seed=seed, engine=engine, fidelity=fidelity, max_macs=max_macs,
                   sandbox=sandbox, timeout_s=timeout_s, isa=isa, tools=tools, unpinned=unpinned, sims=sims,
                   design=design, jobs=jobs, priority=priority, keep=keep, places=places)  # fmt: skip
    return versions.together(specs, out, lambda found, out: _grade(found, Path(bundle), out, **options),
                             baseline=baseline)  # fmt: skip


def _grade(found_versions: list, bundle: Path, out: Path, *, program, count, seed, engine, fidelity, max_macs, sandbox,
           timeout_s, isa, tools, unpinned, sims, design, jobs, priority, keep, places) -> versions.Grading:  # fmt: skip
    manifests, choice = versions.engine_for(found_versions, fidelity=fidelity, engine=engine, tools=tools,
                                            unpinned=unpinned, sims=sims, design=design)  # fmt: skip
    if places is not None and len(places) != len(found_versions):
        raise ValueError(f"{len(places)} output directories for {len(found_versions)} versions")
    admitted = load_bundle(bundle)
    prepared = [p for p in prepare(admitted) if program in (None, p.name)]
    if not prepared:
        raise ValueError(f"{bundle}: no program {program!r}")
    modules = {p.name: reference.parse(p.prepared_text) for p in prepared}
    found = [s for name, module in modules.items() for s in sites(module, name)]
    chosen, skipped = choose(found, count, seed, max_macs)
    capture_all(admitted.path, modules, chosen, seed, jobs)
    digests = [operands_digest(s.inputs) for s in chosen]
    lanes, refusals = [], []
    for n, (version, manifest) in enumerate(zip(found_versions, manifests, strict=True)):
        lane_out = Path(places[n]).resolve() if places is not None else out / version.label
        refused = _refused_recipe(version.repo, manifest, admitted.path)
        programs = [Program(s.name, (forms.program("dispatch", *s.shape, unit=manifest.target)
                                     if manifest.input == IFACE else matmul_program(*s.shape)),
                            dict(zip("mkn", s.shape))) for s in chosen]  # fmt: skip
        report = execution.RunReport.chosen(choice, seed, [{"name": s.name, **s.describe()} for s in chosen],
                                            str(lane_out))  # fmt: skip
        selected = tools or execution.Tools.find(repo=version.repo)
        identity = None if keep else execution._identity(version.repo, manifest, report, selected, isa,
                                                         batch=choice.engine.batch)  # fmt: skip
        keys = [execution._key({**identity, "operands": digest}, p, i, seed) if identity else None
                for i, (p, digest) in enumerate(zip(programs, digests, strict=True))]  # fmt: skip
        lanes.append(versions.Lane(
            version, manifest, resolve(version.repo), programs, report, lane_out, keys=keys,
            found=[execution._reused(key) if key else None for key in keys], costs=[float(s.macs) for s in chosen],
            shares=[(p.text, i) for i, p in enumerate(programs)], skip=bool(refused), finish=_describe(chosen), tools=selected,
        ))  # fmt: skip
        refusals.append(refused)

    def materials(share: tuple[str, int]) -> tuple[list, list, None]:  # the model's operands, the reference's outputs
        text, index = share
        return chosen[index].inputs, reference.evaluate(reference.parse(text), chosen[index].inputs), None

    digest = hashlib.sha256((admitted.path / "bundle.json").read_bytes()).hexdigest()
    model = f"{admitted.workload}/{admitted.format}"
    eligible = len(chosen) + sum(s["reason"] == "not drawn" for s in skipped)

    def decorate(index: int, result: dict) -> dict:
        """A version's run verdict as ``qualify`` prints it: the model, its sites, and what was skipped."""
        lane = lanes[index]
        if refusals[index]:
            result["checks"].append({"name": "quantization", "passed": False, "detail": "; ".join(refusals[index])})
            result["passed"] = False
        if not chosen:
            bound = f"--max-macs {max_macs}" if max_macs > 0 else "no MAC bound"
            result["checks"].append({"name": "sites", "passed": False,
                                     "detail": f"no site is eligible ({bound}, batched sites skipped)"})  # fmt: skip
            result["passed"] = False
        result["metrics"] |= {"model": model, "bundle_sha256": digest, "sites_total": len(found),
                              "sites_eligible": eligible, "sites_chosen": len(chosen), "max_macs": max_macs}  # fmt: skip
        correct = sum(r.passed for r in lane.report.results)
        result["summary"] = (f"{model}: {correct}/{len(chosen)} contraction sites correct on {choice.engine.name} "
                             f"(seed {seed}; {len(found)} sites, {eligible} eligible)")  # fmt: skip
        if lane.report.build_error:
            result["summary"] = f"{model}: build failed"
        return result | {"skipped": skipped, "out": str(lane.out), "results": [asdict(r) for r in lane.report.results]}

    grading = versions.Grading(found_versions, [lane.report for lane in lanes], out=str(out), decorate=decorate)
    versions.execute(lanes, grading, choice.engine, materials, tools=tools, seed=seed, timeout_s=timeout_s,
                     jail=_jail(()) if sandbox else None, isa=isa, unpinned=unpinned, keep=keep, jobs=jobs,
                     priority=priority)  # fmt: skip
    return grading


def _describe(chosen: list[Site]):
    """A lane's ``finish``: each site's check names its shape and where its operands came from."""

    def finish(index: int, outcome: execution.Outcome) -> None:
        site = chosen[index]
        outcome.detail = f"{'x'.join(map(str, site.shape))} ({site.data} operands): {outcome.detail}"

    return finish


__all__ = ["Site", "capture", "choose", "grade", "operands_digest", "qualify", "sites"]
