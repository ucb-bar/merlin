"""Choose modules that test what a design can compute with as little overlap as possible, and capture them.

1. Capture every module of the library with model2MLIR, and read what it emits (:mod:`.scope`). Those that run into a known bug
   are left out (:mod:`.known`).
2. Choose the modules that test each step at least once and repeat as few steps as possible. The one that is tested in many
   shapes around a tile is always among them, if the device can run it.
3. Mix the operators at random (:mod:`.mixes`): each one in scope once, and between them some for the host.
4. Write these as an m2m workload, with a bundle: PyTorch's inputs and results, and the lowered programs.
5. Check each lowered program against PyTorch's results with Merlin's own evaluator.

The report lists what every module tests, the operators in scope that nothing calls, and why. Of every module and mix it also
says how often data goes from the array to the vector unit, to the host, and so on.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from merlin.common.digest import write_pretty_json
from merlin.contracts.isa.computations import COMPUTATIONS, CONVOLUTION

from . import known
from .scope import MOVING, Emitted, emitted, hand_offs, outside, scope, untested
from .sizes import tile_of, usual

STORED = frozenset({"f8E4M3FN", "f8E5M2", "f16", "bf16"})       # element types that Merlin only admits if they are named


def write_workload(out, names, files, tile, sweep, mixes):
    """A directory that ``m2m capture`` takes, also with another format or recipe."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.py").write_text("from merlin.testgen.modules.library import build  # noqa: F401\n")
    (out / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "module_tests"\nentry = "model:build"\nseed = 0\n\n[params]\n'
        f"names = {json.dumps(names)}\ntile = {tile}\nsweep = {json.dumps(sweep)}\n"
        f"files = {json.dumps([str(Path(file).resolve()) for file in files])}\n\n[params.mixes]\n"
        + "".join(f"{name} = {json.dumps(recipe)}\n" for name, recipe in mixes.items()))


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


def measure(out, names, files, table, *, tile, whole, sweep, mixes=None):
    """Capture modules and ``mixes`` to ``out``. Returns {module or mix: what its programs emit together}. The steps are those
    of its first shape, because another shape does not add any."""
    from .library import cases

    write_workload(out, names, files, tile, sweep, mixes or {})
    rows = {row["name"]: emitted(row, (out / "bundle" / row["dir"] / "model.mlir").read_text(), table)
            for row in capture(out, out / "bundle", whole)}
    found = {name: [rows[program] for program in cases(name, tile, sweep)] for name in names} | {
        name: [rows[name]] for name in mixes or ()}
    return {name: Emitted(*(frozenset().union(*(getattr(one, part) for one in each)) for part in ("operators", "computations")),
                          each[0].steps, frozenset().union(*(one.small for one in each)), each[0].flow)
            for name, each in found.items()}


def with_known_bugs(tile):
    """{name: what goes wrong} for the modules of the library and the operators of the pool that a batch cannot have."""
    from .library import EXAMPLES, build
    from .mixes import alone
    from .pool import OPERATORS

    programs = build({"names": list(EXAMPLES), "tile": tile, "sweep": False}, seed=0)
    found = {program.name: why for program in programs if (why := known.run(program.module, *program.inputs)[1])}
    for name in OPERATORS:
        try:
            alone(name, usual(tile))
        except known.KnownBug as bug:
            found[name] = str(bug)
    return found


def measure_each(files, table, *, tile, whole, processes, leave_out=()):
    """What each module of the library emits, and what each operator of the pool emits in a program of its own. Those in
    ``leave_out`` are not captured."""
    from .library import EXAMPLES
    from .mixes import alone
    from .pool import OPERATORS

    modules = [name for name in EXAMPLES if name not in leave_out]
    pool = {"only_" + re.sub(r"\W", "_", name): name for name in OPERATORS if name not in leave_out}
    jobs = [(modules, {})] + [([], {program: alone(pool[program], usual(tile)) for program in list(pool)[i::processes]})
                                     for i in range(processes)]
    with tempfile.TemporaryDirectory() as every, ThreadPoolExecutor(processes) as workers:
        parts = workers.map(lambda i: measure(Path(every, str(i)), jobs[i][0], files, table, tile=tile, whole=whole, sweep=False,
                                              mixes=jobs[i][1]), range(len(jobs)))
        found = {name: one for part in parts for name, one in part.items()}
    return {name: found[name] for name in modules}, {name: found[program] for program, name in pool.items()}


def _cheapest(has, cost):
    """The names that together have everything at the lowest cost. The search is exact: it always takes a thing that few have,
    and tries each of those."""
    owners = {}
    for name, things in has.items():
        for thing in things:
            owners.setdefault(thing, []).append(name)
    best = [float("inf"), ()]

    def search(left, chosen, spent):
        if spent >= best[0]:
            return
        if not left:
            best[:] = spent, chosen
            return
        rare = min(left, key=lambda thing: (len(owners[thing]), thing))
        for name in sorted(owners[rare], key=lambda name: (cost[name], name)):
            search(left - has[name], (*chosen, name), spent + cost[name])

    search(frozenset(owners), (), 0)
    return best[1]


def choose(found, limits, first=()):
    """The modules that test each step once and repeat as few steps as possible, in the order of ``found``.

    A step is a computation of the design, or one that an operator in scope is lowered to. The modules in ``first`` are taken
    in any case. A module that also needs the host is only taken for a computation that no other module has."""
    fits = {name: one for name, one in found.items() if one.small <= limits.small}
    host = {name for name, one in fits.items() if outside(one.steps, limits.done)}
    steps = {step["computation"] for ways in limits.operators.values() for way in ways for step in way} | limits.computations.keys()
    has = {name: one.computations & steps for name, one in fits.items() if name not in host}
    device = frozenset().union(*has.values())
    has |= {name: (fits[name].computations & limits.computations.keys()) - device for name in host}
    done = frozenset().union(*(has.get(name, ()) for name in first))
    cost = {name: 1 + len(_computing(one)) for name, one in fits.items()}
    chosen = {*first, *_cheapest({name: things - done for name, things in has.items() if name not in first}, cost)}
    return [name for name in found if name in chosen]


def split(pool, limits):
    """The operators of a pool that a batch has to use, and those that it can use as work for the host. The first ones run on
    the device or are in scope, such as a maximum whose position nobody reads. ``pool`` is measured: it has what a program
    with only that operator emits."""
    from .pool import full_name

    fits = {name: one for name, one in pool.items() if one.small <= limits.small}
    use = {name for name, one in fits.items() if not outside(one.steps, limits.done) or full_name(name) in limits.operators}
    return use, fits.keys() - use


def _computing(one):
    return [step for step in one.steps if step["computation"] not in MOVING]


def report(design, limits, found, chosen, mixes=(), reasons=None):
    """What the chosen modules and the mixes test of a design, how much the modules repeat, and what is missing. ``reasons``
    says why no program can call an operator."""
    names = {name: found[name].computations for name in chosen}
    tests = {name: found[name] for name in (*chosen, *mixes)}
    tested = frozenset().union(*(one.computations for one in tests.values()))
    used = frozenset().union(*(one.operators for one in tests.values())) & limits.operators.keys()
    steps = [step["computation"] for name in chosen for step in _computing(found[name])]
    return {
        "design": design.name,
        "coverage": {"computations": {"tested": len(tested & limits.computations.keys()), "in scope": len(limits.computations)},
                     "operators": {"called": len(used), "in scope": len(limits.operators)},
                     "steps": {"in all modules": len(steps), "different": len(set(steps))}},
        "modules": {name: {
            "only here": sorted(names[name] - frozenset().union(*(names[other] for other in chosen if other != name))),
            "computations": sorted(names[name] & limits.computations.keys()),
            "operators": sorted(found[name].operators & limits.operators.keys()),
            "moves": sorted({step["computation"] for step in found[name].steps} & MOVING - limits.computations.keys()),
            "hand-offs": hand_offs(found[name].flow, limits.done),
            "not in the design": sorted(set(outside(found[name].steps, limits.done)))} for name in chosen},
        "computations": {name: [test for test, one in tests.items() if name in one.computations]
                         for name in sorted(limits.computations)},
        "operators": {name: [test for test, one in tests.items() if name in one.operators] for name in sorted(used)},
        "missing": {"computations": {name: formats for name, formats in sorted(limits.computations.items()) if name not in tested},
                    "operators": {name: {"because": (reasons or {}).get(name, "no module or mix calls it"),
                                         "steps that nothing tests": sorted(untested(ways, tested))}
                                  for name, ways in sorted(limits.operators.items()) if name not in used}},
    }


def run_modules(design, out, table, *, files=(), names=None, seed=0, processes=4):
    """Write the module tests of a design to ``out`` and return the report. ``table`` is that of ``merlin design aten``.

    ``files`` register more modules. ``names`` takes these modules instead of choosing, also those with a known bug, and no
    mixes. Another ``seed`` mixes the operators in another way. ``processes`` captures run at the same time."""
    from .library import EXAMPLES, add_files, cases
    from .mixes import deal
    from .pool import LEFT_OUT, full_name

    out = Path(out)
    if out.exists():
        raise ValueError(f"{out} exists already")
    add_files(files)
    if unknown := set(names or ()) - EXAMPLES.keys():
        raise ValueError(f"there is no module {', '.join(sorted(unknown))}")
    limits, tile, found, recipes, bugs = scope(design, table), tile_of(design), {}, {}, {}
    whole = any(COMPUTATIONS[name].group == CONVOLUTION for name in limits.computations)
    if not names:
        bugs = with_known_bugs(tile)
        found, pool = measure_each(files, table, tile=tile, whole=whole, processes=processes, leave_out=bugs)
        recipes = deal(*split(pool, limits), usual(tile), seed)
        swept = [name for name, one in found.items() if EXAMPLES[name].sweep and one.small <= limits.small
                 and not outside(one.steps, limits.done)]
        names = choose(found, limits, swept)
    chosen = measure(out, list(names), files, table, tile=tile, whole=whole, sweep=True, mixes=recipes)
    checks = verify(out / "bundle")
    reasons = {full_name(name): why for name, why in (LEFT_OUT | bugs).items()}
    result = {"tile": tile, "seed": seed, **report(design, limits, found | chosen, list(names), recipes, reasons),
              "left out for a known bug": bugs}
    result["mixes"] = {name: {
        "recipe": recipe,
        "operators": sorted(chosen[name].operators),
        "on the host": outside(chosen[name].steps, limits.done),
        "hand-offs": hand_offs(chosen[name].flow, limits.done),
        "lowered program equals PyTorch": checks[name]} for name, recipe in recipes.items()}
    result["hand-offs"] = dict(sorted(sum((Counter(row["hand-offs"]) for part in ("modules", "mixes")
                                           for row in result[part].values()), Counter()).items()))
    for name, row in result["modules"].items():
        row["programs"] = {program: {"sizes": sizes, "lowered program equals PyTorch": checks[program]}
                           for program, sizes in cases(name, tile).items()}
    write_pretty_json(out / "report.json", result)
    return result
