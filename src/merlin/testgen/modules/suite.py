"""Choose the fewest modules that test what a design can compute, and capture them.

1. Capture every module of the library with model2MLIR, and read what it emits (:mod:`.scope`).
2. Choose modules that the device can run as a whole, until they have every computation and operator that such modules have.
   Add one that also needs the host only for a computation that is still missing.
3. Add the modules that are tested in many shapes around a tile, if the device can run them.
4. Write all of these as an m2m workload, with a bundle: PyTorch's inputs and results, and the lowered programs.
5. Check each lowered program against PyTorch's results with Merlin's own evaluator.

The report lists what every module tests, and what no module tests.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from merlin.common.digest import write_pretty_json
from merlin.contracts.isa.computations import COMPUTATIONS, CONVOLUTION

from .scope import MOVING, Emitted, emitted, outside, scope
from .sizes import tile_of

STORED = frozenset({"f8E4M3FN", "f8E5M2", "f16", "bf16"})       # element types that Merlin only admits if they are named


def write_workload(out, names, files, tile, sweep):
    """A directory that ``m2m capture`` takes, also with another format or recipe."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.py").write_text("from merlin.testgen.modules.library import build  # noqa: F401\n")
    (out / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "module_tests"\nentry = "model:build"\nseed = 0\n\n[params]\n'
        f"names = {json.dumps(names)}\ntile = {tile}\nsweep = {json.dumps(sweep)}\nfiles = {json.dumps([str(Path(file).resolve()) for file in files])}\n")


def capture(workload, bundle, convolutions):
    """Run ``m2m capture`` and keep the arithmetic of the modules as it is. ``convolutions`` keeps them whole, otherwise they
    become matrix products."""
    command = [sys.executable, "-m", "m2m.cli", "capture", str(workload), "--format", "as_authored", "--out", str(bundle)]
    done = subprocess.run(command + (["--conv-lowering", "direct"] if convolutions else []), capture_output=True, text=True,
                          env={**os.environ, "ATEN_CPU_CAPABILITY": "default"})
    if done.returncode:
        raise ValueError((done.stderr or done.stdout).strip().rpartition("\n")[2])      # it names the module and the reason
    return json.loads((bundle / "bundle.json").read_text())["programs"]


def verify(bundle):
    """{program: does the lowered program compute what PyTorch does?}"""
    from merlin.compiler.frontend import open_bundle, prepare
    from merlin.verification.numerical import FloatPolicy, verify_program

    return {program.name: verify_program(bundle, program.name, program.received_text, program.prepared_text,
                                         policy=FloatPolicy())["ok"]
            for program in prepare(open_bundle(bundle), elements=STORED)}


def measure(out, names, files, table, *, tile, whole, sweep):
    """Capture modules to ``out``. Returns {module: what its programs emit together}."""
    from .library import cases

    write_workload(out, names, files, tile, sweep)
    rows = {row["name"]: emitted(row, (out / "bundle" / row["dir"] / "model.mlir").read_text(), table)
            for row in capture(out, out / "bundle", whole)}
    found = {name: [rows[program] for program in cases(name, tile, sweep)] for name in names}
    return {name: Emitted(*(frozenset().union(*(getattr(one, part) for one in each)) for part in ("operators", "computations")),
                          tuple(step for one in each for step in one.steps), frozenset().union(*(one.small for one in each)))
            for name, each in found.items()}


def choose(found, limits):
    """The names of few modules that together test what ``found`` has of the scope of a design."""
    found = {name: one for name, one in found.items() if one.small <= limits.small}
    host = {name: len(outside(one.steps, limits.done)) for name, one in found.items()}
    has = {name: one.computations & limits.computations.keys() | (
        set() if host[name] else one.operators & limits.operators.keys()) for name, one in found.items()}
    chosen, done = [], set()
    for group in ([name for name in found if not host[name]], list(found)):
        left = set().union(*(has[name] for name in group)) - done
        while left:
            best = max(group, key=lambda name: (len(has[name] & left), -host[name]))
            chosen.append(best)
            done |= has[best]
            left -= has[best]
    wanted = set().union(*(has[name] for name in chosen))
    for name in chosen[:]:        # a first choice may be covered by the later ones
        if wanted <= set().union(*(has[other] for other in chosen if other != name)):
            chosen.remove(name)
    return chosen


def report(design, limits, found, chosen):
    """What the chosen modules test of a design, and what is missing. An operator that is left may still be in a module that
    was not chosen, because the device cannot run all of it."""
    computations = set().union(*(found[name].computations for name in chosen)) & limits.computations.keys()
    operators = set().union(*(found[name].operators for name in chosen)) & limits.operators.keys()
    alike = {limits.operators[name] for name in operators}
    same = {name for name, kind in limits.operators.items() if kind in alike} - operators
    return {
        "design": design.name,
        "coverage": {"computations": {"tested": len(computations), "in scope": len(limits.computations)},
                     "operators": {"tested": len(operators), "same as a tested operator": len(same),
                                   "in scope": len(limits.operators)}},
        "modules": {name: {
            "computations": sorted(found[name].computations & limits.computations.keys()),
            "operators": sorted(found[name].operators & limits.operators.keys()),
            "moves": sorted({step["computation"] for step in found[name].steps} & MOVING - limits.computations.keys()),
            "not in the design": sorted(set(outside(found[name].steps, limits.done)))} for name in chosen},
        "computations": {name: [module for module in chosen if name in found[module].computations]
                         for name in sorted(limits.computations)},
        "operators": {name: [module for module in chosen if name in found[module].operators] for name in sorted(operators)},
        "same as a tested operator": sorted(same),
        "missing": {"computations": {name: formats for name, formats in sorted(limits.computations.items())
                                     if name not in computations},
                    "operators": {name: [module for module, one in found.items() if name in one.operators]
                                  for name in sorted(limits.operators.keys() - operators - same)}},
    }


def run_modules(design, out, table, *, files=(), names=None):
    """Write the module tests of a design to ``out`` and return the report. ``table`` is that of ``merlin design aten``.

    ``files`` register more modules. ``names`` takes these modules instead of choosing."""
    from .library import EXAMPLES, add_files, cases

    out = Path(out)
    if out.exists():
        raise ValueError(f"{out} exists already")
    add_files(files)
    if unknown := set(names or ()) - EXAMPLES.keys():
        raise ValueError(f"there is no module {', '.join(sorted(unknown))}")
    limits, tile, found = scope(design, table), tile_of(design), {}
    whole = any(COMPUTATIONS[name].group == CONVOLUTION for name in limits.computations)
    if not names:
        with tempfile.TemporaryDirectory() as every:
            found = measure(Path(every), list(EXAMPLES), files, table, tile=tile, whole=whole, sweep=False)
        swept = [name for name, one in found.items() if EXAMPLES[name].sweep and one.small <= limits.small
                 and not outside(one.steps, limits.done)]
        names = swept + [name for name in choose(found, limits) if name not in swept]
    chosen = measure(out, list(names), files, table, tile=tile, whole=whole, sweep=True)
    checks = verify(out / "bundle")
    result = {"tile": tile, **report(design, limits, found | chosen, list(chosen))}
    for name, row in result["modules"].items():
        row["programs"] = {program: {"sizes": sizes, "lowered program equals PyTorch": checks[program]}
                           for program, sizes in cases(name, tile).items()}
    write_pretty_json(out / "report.json", result)
    return result
