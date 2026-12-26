"""Capture small PyTorch modules as tests of a design, and measure what they test.

1. Capture every module of the library with model2MLIR, and read what it emits (:mod:`.scope`). Those that run into a known bug
   (:mod:`.known`), or that model2MLIR or Merlin's frontend does not take in the formats of the design, are left out.
2. Take all others. What the device has no operation for is no reason to leave a module out: the operations of a design change,
   and the tests should not change with them. The report says what each module leaves to the host. If that is too much, split the
   module in the library.
3. Mix the operators that the device can run at random (:mod:`.mixes`), each one once. Put each movement of the design between
   compute steps (:mod:`.moves`) and at the end of a few modules (:mod:`.appended`), and make matrix products that its memories
   cannot hold (:mod:`.strain`).
4. Write these as an m2m workload, with a bundle: PyTorch's inputs and results, and the lowered programs.
5. Check each lowered program against PyTorch's results with Merlin's own evaluator.

All programs start in the formats of the design (:mod:`.formats`), so the host converts no inputs.

The report lists what every module tests, the operators in scope that nothing calls, and why. Of every module and mix it also
says how often data goes from the array to the vector unit, to the host, and so on. It also has the tests in which each movement
stands between two compute steps, and the largest share of each memory that a program needs (:mod:`.dependencies`).
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from merlin.common.digest import write_pretty_json
from merlin.contracts.isa.computations import COMPUTATIONS, CONTRACTIONS, CONVOLUTION
from merlin.contracts.isa.realize import TOLERANCE

from . import appended, known, moves, strain
from .dependencies import dependencies, shares
from .scope import MOVING, Emitted, emitted, hand_offs, on_host, scope, untested
from .sizes import tile_of, usual

STORED = frozenset({"f8E4M3FN", "f8E5M2", "f16", "bf16"})       # element types that Merlin only admits if they are named


def _toml(value):
    return json.dumps(value) if not isinstance(value, dict) else (
        "{" + ", ".join(f"{key} = {_toml(one)}" for key, one in value.items()) + "}")


def write_workload(out, names, files, tile, formats, sweep, recipes):
    """A directory that ``m2m capture`` takes, also with another format or recipe."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.py").write_text("from merlin.testgen.modules.library import build  # noqa: F401\n")
    (out / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "module_tests"\nentry = "model:build"\nseed = 0\n\n[params]\n'
        f"names = {json.dumps(names)}\ntile = {tile}\nsweep = {json.dumps(sweep)}\n"
        f"files = {json.dumps([str(Path(file).resolve()) for file in files])}\n\n[params.formats]\n"
        f"operand = {json.dumps(formats.operand)}\nvector = {json.dumps(formats.vector)}\n"
        + "".join(f"\n[params.{kind}]\n" + "".join(f"{name} = {_toml(recipe)}\n" for name, recipe in made.items())
                  for kind, made in recipes.items()))


def capture(workload, bundle, convolutions):
    """Run ``m2m capture`` and keep the arithmetic of the modules as it is. ``convolutions`` keeps them whole, otherwise they
    become matrix products."""
    command = [sys.executable, "-m", "m2m.cli", "capture", str(workload), "--format", "as_authored", "--out", str(bundle)]
    done = subprocess.run(command + (["--conv-lowering", "direct"] if convolutions else []), capture_output=True, text=True,
                          env={**os.environ, "ATEN_CPU_CAPABILITY": "default"})
    if done.returncode:
        raise ValueError((done.stderr or done.stdout).strip().rpartition("\n")[2])      # it names the module and the reason
    return json.loads((bundle / "bundle.json").read_text())["programs"]


def verify(bundle, formats):
    """{program: does the lowered program compute what PyTorch does, before and after Merlin prepares it?}"""
    import numpy as np

    from merlin.compiler.frontend import open_bundle, prepare
    from merlin.verification.numerical import FloatPolicy, compare, load_program, rewrite_equivalence

    policy = FloatPolicy(min_cosine=1 - TOLERANCE**2 / 2, max_rel_l2=TOLERANCE)     # integers have to be equal

    def wide(value):
        """BF16 is no floating point type of NumPy, so ``compare`` would want equal bits."""
        return value.astype(np.float32) if value.dtype.kind == "V" or value.dtype.name == "bfloat16" else value

    def agrees(program):
        data = load_program(bundle, program.name)
        rewrite, results = rewrite_equivalence(program.received_text, program.prepared_text, data.arguments)
        return rewrite["ok"] and all(compare(wide(one), wide(golden), policy)["ok"]
                                     for one, golden in zip(results, data.goldens, strict=True))

    return {program.name: agrees(program) for program in prepare(open_bundle(bundle), elements=STORED)}


def measure(out, names, recipes, files, table, *, tile, formats, whole, sweep):
    """Capture modules and the programs of ``recipes`` ({kind: {name: recipe}}) to ``out``. Returns {name: what its programs emit
    together}. The steps are those of its first shape, because another shape does not add any."""
    from .library import cases

    write_workload(out, names, files, tile, formats, sweep, recipes)
    rows = {row["name"]: emitted(row, (out / "bundle" / row["dir"] / "model.mlir").read_text(), table, formats)
            for row in capture(out, out / "bundle", whole)}
    found = {name: [rows[program] for program in cases(name, tile, sweep)] for name in names} | {
        name: [rows[name]] for made in recipes.values() for name in made}
    return {name: Emitted(*(frozenset().union(*(getattr(one, part) for one in each)) for part in ("operators", "computations")),
                          each[0].steps, frozenset().union(*(one.ends for one in each)), each[0].flow,
                          frozenset().union(*(one.factors for one in each)), each[0].nodes)
            for name, each in found.items()}


def left_out(tile, formats):
    """{name: why} for the modules of the library and the operators of the pool that a batch cannot have."""
    from .library import EXAMPLES, build
    from .mixes import alone
    from .pool import OPERATORS

    found = {}
    for name in EXAMPLES:
        try:
            program, = build({"names": [name], "tile": tile, "formats": asdict(formats), "sweep": False}, seed=0)
            why = known.run(program.module, *program.inputs)[1]
        except (RuntimeError, NotImplementedError, TypeError) as error:
            why = f"PyTorch does not run it in {formats.vector}: {str(error).partition(chr(10))[0]}"
        found |= {name: why} if why else {}
    for name in OPERATORS:
        try:
            alone(name, usual(tile), formats)
        except ValueError as why:       # a known bug is one, too
            found[name] = str(why)
    return found


def _refused(bundle):
    """{program: why Merlin does not take it}"""
    from merlin.compiler.frontend import FrontendRefusal, open_bundle
    from merlin.compiler.frontend.prepare import prepare_program

    found, programs = {}, open_bundle(bundle)
    for program in programs.programs:
        try:
            prepare_program(program, programs.format, elements=STORED, dialects=programs.dialects)
        except FrontendRefusal as why:
            found[program.name] = f"Merlin does not take it: {str(why).partition(': ')[2]}"
    return found


def _measure_all(out, names, recipes, **options):
    """``measure`` for modules or for recipes, and why it fails for some. One that model2MLIR refuses stops its whole batch, so
    each half of the batch is tried again."""
    out.mkdir()
    try:
        found, failed = measure(out / "all", names, recipes, sweep=False, **options), _refused(out / "all/bundle")
        return {name: one for name, one in found.items() if name not in failed}, failed
    except ValueError as error:
        if len(tried := [*names, *(name for made in recipes.values() for name in made)]) == 1:
            return {}, {tried[0]: f"model2MLIR does not lower it: {error}"}
    found, failed = {}, {}
    for i in range(2):
        half = _measure_all(out / str(i), names[i::2], {kind: dict(list(made.items())[i::2]) for kind, made in recipes.items()}, **options)
        found, failed = found | half[0], failed | half[1]
    return found, failed


def measure_each(files, table, recipes, *, tile, formats, whole, processes, leave_out=()):
    """What each module of the library emits, what each operator of the pool emits in a program of its own, and why some of these
    or of the ``recipes`` cannot be captured. Those in ``leave_out`` are not tried."""
    from .library import EXAMPLES
    from .mixes import alone
    from .pool import OPERATORS

    modules = [name for name in EXAMPLES if name not in leave_out]
    pool = {"only_" + re.sub(r"\W", "_", name): name for name in OPERATORS if name not in leave_out}
    jobs = [(modules, recipes)] + [
        ([], {"mixes": {program: alone(pool[program], usual(tile), formats) for program in list(pool)[i::processes]}})
        for i in range(processes)]
    with tempfile.TemporaryDirectory() as every, ThreadPoolExecutor(processes) as workers:
        parts = list(workers.map(lambda i: _measure_all(Path(every, str(i)), *jobs[i], files=files, table=table, tile=tile,
                                                        formats=formats, whole=whole), range(len(jobs))))
    found, failed = ({name: one for part in parts for name, one in part[i].items()} for i in range(2))
    return ({name: found[name] for name in modules if name in found},
            {name: found[program] for program, name in pool.items() if program in found},
            {pool.get(name, name): why for name, why in failed.items()})


def _computing(one):
    return [step for step in one.steps if step["computation"] not in MOVING]


def report(design, limits, found, chosen, mixes=(), reasons=None):
    """What the modules in ``chosen`` and the mixes test of a design, how much the modules repeat, and what is missing.
    ``reasons`` says why no program can call an operator."""
    names = {name: found[name].computations for name in chosen}
    tests = {name: found[name] for name in (*chosen, *mixes)}
    tested = frozenset().union(*(one.computations for one in tests.values()))
    used = frozenset().union(*(one.operators for one in tests.values())) & limits.operators.keys()
    steps = [step["computation"] for name in chosen for step in _computing(found[name])]
    return {
        "design": design.name,
        "coverage": {"computations": {"tested": len(tested & limits.computations.keys()), "in scope": len(limits.computations)},
                     "operators": {"called": len(used), "in scope": len(limits.operators)},
                     "steps": {"in all modules": len(steps), "different": len(set(steps))},
                     "modules": {"on the device alone": sum(not on_host(found[name], limits) for name in chosen),
                                 "in all": len(chosen)}},
        "modules": {name: {
            "only here": sorted(names[name] - frozenset().union(*(names[other] for other in chosen if other != name))),
            "computations": sorted(names[name] & limits.computations.keys()),
            "operators": sorted(found[name].operators & limits.operators.keys()),
            "moves": sorted({step["computation"] for step in found[name].steps} & MOVING - limits.computations.keys()),
            "hand-offs": hand_offs(found[name].flow, limits.done, limits.whole),
            "on the host": on_host(found[name], limits)} for name in chosen},
        "computations": {name: [test for test, one in tests.items() if name in one.computations]
                         for name in sorted(limits.computations)},
        "operators": {name: [test for test, one in tests.items() if name in one.operators] for name in sorted(used)},
        "missing": {"computations": {name: formats for name, formats in sorted(limits.computations.items()) if name not in tested},
                    "operators": {name: {"because": (reasons or {}).get(name, "no module or mix calls it"),
                                         "steps that nothing tests": sorted(untested(ways, tested))}
                                  for name, ways in sorted(limits.operators.items()) if name not in used}},
    }


def _moved(tests, limits):
    """{movement: {how two compute steps on the device depend on each other across it: [tests]}}"""
    found = {}
    for test, one in tests.items():
        for movement, kinds in dependencies(one.nodes, limits.done, limits.whole).items():
            for kind in kinds:
                found.setdefault(movement, {}).setdefault(kind, []).append(test)
    return dict(sorted(found.items()))


def _needed(tests, places, capacity, formats):
    """{memory: {what is in it: the test that needs the largest share of it, and this share}}"""
    bits = [moves.STORED[kind].itemsize * 8 for kind in (formats.operand, formats.vector)]
    each = {test: shares(one.nodes, places, capacity, *bits) for test, one in tests.items()}
    return {memory: {kind: dict(zip(("share", "test"), max((round(share[memory][i], 3), test) for test, share in each.items())))
                     for i, kind in enumerate(("operands of a product", "results that are read later"))} for memory in capacity}


def run_modules(design, out, table, *, files=(), names=None, seed=0, processes=4):
    """Write the module tests of a design to ``out`` and return the report. ``table`` is that of ``merlin design aten``.

    ``files`` register more modules. ``names`` takes only these modules, also those with a known bug, and no mixes. Another
    ``seed`` mixes the operators in another way. ``processes`` captures run at the same time."""
    from .library import EXAMPLES, add_files, cases
    from .mixes import deal
    from .pool import LEFT_OUT, full_name

    out = Path(out)
    if out.exists():
        raise ValueError(f"{out} exists already")
    add_files(files)
    limits, tile, found, bugs = scope(design, table), tile_of(design), {}, {}
    formats = limits.formats
    recipes = {"mixes": {}, "moves": moves.recipes(design, limits, tile), "appended": {},
               "memory_strain": strain.recipes(design, limits, tile)}
    if unknown := set(names or ()) - EXAMPLES.keys() - {name for made in recipes.values() for name in made}:
        raise ValueError(f"there is no module {', '.join(sorted(unknown))}")
    whole = any(COMPUTATIONS[name].group == CONVOLUTION for name in limits.computations)
    if names:
        recipes = {kind: {name: recipe for name, recipe in made.items() if name in names} for kind, made in recipes.items()}
        names = [name for name in names if name in EXAMPLES]
    else:
        bugs = left_out(tile, formats)
        found, pool, failed = measure_each(files, table, {"moves": recipes["moves"]}, tile=tile, formats=formats, whole=whole,
                                           processes=processes, leave_out=bugs)
        bugs |= failed
        bugs |= {name: f"it needs the host for {', '.join(host)}" for name, one in pool.items() if (host := on_host(one, limits))}
        bugs |= {name: "PyTorch calls another operator in these formats" for name, one in pool.items()
                 if name not in bugs and full_name(name) not in one.operators}
        products = [name for name, one in pool.items() if CONTRACTIONS & one.computations]
        recipes["mixes"] = deal([name for name in pool if name not in bugs], usual(tile), formats, seed,
                                () if limits.requantizes else products)
        recipes["moves"] = {name: recipe for name, recipe in recipes["moves"].items() if name not in bugs}
        recipes["appended"] = appended.recipes(design, limits, tile, found)
        names = list(found)
    chosen = measure(out, names, recipes, files, table, tile=tile, formats=formats, whole=whole, sweep=True)
    checks = verify(out / "bundle", formats)
    reasons = {full_name(name): why for name, why in (LEFT_OUT | bugs).items()}
    made = [name for each in recipes.values() for name in each]
    result = {"tile": tile, "seed": seed, **report(design, limits, found | chosen, names, made, reasons),
              "formats": asdict(formats), "left out": bugs}
    if not formats.integer:
        result["tolerance"] = TOLERANCE
    result |= {kind: {name: {
        "recipe": recipe,
        "operators": sorted(chosen[name].operators),
        "on the host": on_host(chosen[name], limits),
        "hand-offs": hand_offs(chosen[name].flow, limits.done, limits.whole),
        "lowered program equals PyTorch": checks[name]} for name, recipe in each.items()} for kind, each in recipes.items()}
    result["hand-offs"] = dict(sorted(sum((Counter(row["hand-offs"]) for part in ("modules", *recipes)
                                           for row in result[part].values()), Counter()).items()))
    for name, row in result["modules"].items():
        row["programs"] = {program: {"sizes": sizes, "lowered program equals PyTorch": checks[program]}
                           for program, sizes in cases(name, tile).items()}
    result["movement between compute steps"] = _moved(chosen, limits)
    result["share of the memories"] = _needed(chosen, strain.places(design), strain.capacities(design), formats)
    write_pretty_json(out / "report.json", result)
    return result
