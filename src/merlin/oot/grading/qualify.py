"""Qualify a compiler on a real model's contraction sites: ``merlin oot qualify``.

``probe`` and ``run`` draw synthetic programs. This module takes an ``m2m.bundle``
capture, prepares it with Merlin's frontend and lists its integer contractions
(``i8 x i8 -> i32`` matmuls; convolutions appear here already in im2col form). It
chooses a few sites, seeded and preferring distinct shapes, and skips batched sites
and those above ``max_macs`` so RTL time stays bounded. Each chosen site becomes the
probe's ``matmul`` program with the site's own (M, K, N), and runs through
:mod:`merlin.oot.grading.run` (on the simulator it chooses) on the operands the model feeds that site: the reference
evaluates the prepared program on the bundle's arguments and keeps both operands
(activations and weights). A bundle without stored tensors gets seeded int8 operands
instead; the report says which.

This qualifies the model's contraction layer, not the model: no other op is compiled
and nothing is dispatched between sites.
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
from merlin.oot.grading.probe import Program, _jail, _run, eval_seed, matmul_program
from merlin.oot.repository import forms
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import IFACE, load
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


def choose(found: list[Site], count: int, seed: int, max_macs: int) -> tuple[list[Site], list[dict]]:
    """``count`` sites, one per distinct shape first, seeded; and why each other site was skipped."""
    skipped, eligible = [], []
    for s in found:
        reason = "batched" if len(s.shape) != 3 else f"above {max_macs} MACs" if s.macs > max_macs else ""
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
    chosen = (first + rest)[:count]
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


def qualify(repo: Path, bundle: Path, *, program: str | None = None, count: int = 3, seed: int | None = None,
            engine: str | None = None, fidelity: str | None = None, max_macs: int = 1 << 21, sandbox: bool = False,
            out: Path | None = None, timeout_s: float = 600.0, isa: str | None = None, tools=None,
            unpinned: bool = False, sims: Path | None = None, design: Path | None = None,
            jobs: int | None = None, priority: int | None = None) -> dict:  # fmt: skip
    """Compile and execute ``count`` of the bundle's contraction sites on the chosen engine; return a verdict.

    Up to ``jobs`` sites are worked on at once (:func:`merlin.oot.grading.run.jobs_for`), the largest
    first, each holding CPU slots at ``priority`` (see :mod:`merlin.oot.grading.run`), and as many
    programs are evaluated at once to capture the sites' operands (:func:`capture_all`).
    """
    manifest, plan = load(repo), resolve(repo)
    tools = tools or execution.Tools.find()
    choice = execution.select(manifest.target, fidelity=fidelity, engine=engine, tools=tools, unpinned=unpinned,
                              sims=sims, design=design)  # raises ToolsMissing before any work  # fmt: skip
    engine = choice.engine.name
    seed = eval_seed(seed)
    admitted = load_bundle(bundle)
    prepared = [p for p in prepare(admitted) if program in (None, p.name)]
    if not prepared:
        raise ValueError(f"{bundle}: no program {program!r}")
    modules = {p.name: reference.parse(p.prepared_text) for p in prepared}
    found = [s for name, module in modules.items() for s in sites(module, name)]
    chosen, skipped = choose(found, count, seed, max_macs)
    capture_all(admitted.path, modules, chosen, seed, jobs)
    out = (out or execution.default_out(f"qualify-{engine}", seed)).resolve()
    report = execution.RunReport.chosen(choice, seed, [s.describe() for s in chosen], str(out))
    jail = _jail(()) if sandbox else None
    env = tools.compile_env()
    refused = _refused_recipe(repo, manifest, admitted.path)
    if manifest.build and not refused:
        report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
    todo = list(enumerate(chosen if not (report.build_error or refused) else ()))

    def one(item) -> execution.Outcome:
        index, site = item
        m, k, n = site.shape
        text = (forms.program("dispatch", m, k, n, unit=manifest.target) if manifest.input == IFACE
                else matmul_program(m, k, n))
        case = Program(site.name, text, {"m": m, "k": k, "n": n})
        outcome = execution._one(repo, manifest.compile, plan, case, index, seed, out / site.name, tools=tools,
                                 engine=choice.engine, target=manifest.target, timeout_s=timeout_s, jail=jail, env=env,
                                 isa=isa, inputs=site.inputs, priority=priority)  # fmt: skip
        outcome.detail = f"{m}x{k}x{n} ({site.data} operands): {outcome.detail}"
        return outcome

    report.jobs = execution.jobs_for(len(todo), jobs) if choice.engine.batch == 1 else 1
    report.results.extend(execution.ordered(one, todo, report.jobs, cost=lambda item: item[1].macs))
    result = execution.verdict(report)
    if refused:
        result["checks"].append({"name": "quantization", "passed": False, "detail": "; ".join(refused)})
        result["passed"] = False
    if not chosen:
        result["checks"].append({"name": "sites", "passed": False, "detail": f"no site is eligible (--max-macs "
                                 f"{max_macs}, batched sites skipped)"})  # fmt: skip
        result["passed"] = False
    digest = hashlib.sha256((admitted.path / "bundle.json").read_bytes()).hexdigest()
    model = f"{admitted.workload}/{admitted.format}"
    result["metrics"] |= {"model": model, "bundle_sha256": digest, "sites_total": len(found),
                          "sites_eligible": len(chosen) + sum(s["reason"] == "not drawn" for s in skipped),
                          "sites_chosen": len(chosen), "max_macs": max_macs}  # fmt: skip
    correct = sum(r.passed for r in report.results)
    result["summary"] = (f"{model}: {correct}/{len(chosen)} contraction sites correct on {engine} (seed {seed}; "
                         f"{len(found)} sites, {result['metrics']['sites_eligible']} eligible)")  # fmt: skip
    if report.build_error:
        result["summary"] = f"{model}: build failed"
    result |= {"skipped": skipped, "out": str(out),
               "results": [asdict(r) for r in report.results]}  # fmt: skip
    return result


__all__ = ["Site", "capture", "choose", "qualify", "sites"]
