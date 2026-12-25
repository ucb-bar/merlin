"""Programs of several device tiles in one ``forward``, checked bit for bit and timed: ``merlin oot tiles``.

``merlin oot run`` draws programs with one dispatch. A compiler can also be wrong or slow between two: a tile meets the
registers that the one before it left, two tiles can share an operand, and a unit can wait for another. The programs here
have one to six dispatches of the tile mappings that a compiler declares, and nothing else, so all their cycles come from
the code of the compiler.

The operands are those of the design's own sampler (``sample_virtual_tile``), or any bytes for a tile of integers. In every
second program some rows of the first operand and some columns of the second one are zeros, of either sign if the format has
one. The expected results are those of ``evaluate_virtual_tile``.

On a simulator with timing, a verdict also has the ``utilization``: the cycles that the mesh needs at least for the
multiplications, as a share of the cycles that the program took. It needs no other compiler to compare with, so it can score
the first round of a run. The time that a design needs to move the operands counts against it, so 1 is out of reach.

The results are kept in the run folder under the digest of the compiler. A gate and a measuring tier with the same options
simulate a program once.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np

from merlin.common import cache
from merlin.oot.engines import Outcome, select
from merlin.oot.grading import run as execution
from merlin.oot.grading.probe import Program, _jail, _run, eval_seed
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import ManifestError, load
from merlin.oot.repository.versions import SNAPSHOT_IGNORE
from merlin.runtime.toolchain import Tools


def programs(mappings, *, final=False):
    """{name: (the mapping of each dispatch, do the dispatches of one mapping share their second operand?)}"""
    found = {}
    for name in mappings:
        found |= {f"{name}_three": ([name] * 3, False), f"{name}_six_shared": ([name] * 6, True)} if final else {
            name: ([name], False), f"{name}_two": ([name] * 2, False), f"{name}_four_shared": ([name] * 4, True)}
    if len(mappings) > 1:
        found["mixed"] = ([*mappings, *reversed(mappings)], final)
    return found


def program_text(design, mappings, shared):
    """``forward`` takes both operands of each dispatch in turn, without the repeated ones, and returns every result. Also
    returns (mapping, number of the first operand, number of the second one) for each dispatch, and how many arguments."""
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import tiles
    from merlin.compiler.placement.outlined import UNITS, insert_tile, verify

    types, owner, calls, arguments = {}, {}, [], []
    for mapping in mappings:
        types[mapping] = tiles._types(design, mapping, False)
        lhs, rhs = types[mapping][0]
        first = len(arguments)
        arguments.append(lhs)
        if not (shared and mapping in owner):
            owner[mapping] = len(arguments)
            arguments.append(rhs)
        calls.append((mapping, first, owner[mapping]))
    results = [types[mapping][1] for mapping in mappings]
    block = Block(arg_types=arguments)
    module = builtin.ModuleOp([func.FuncOp("forward", (arguments, results), Region(block))])
    module.attributes[UNITS] = builtin.DictionaryAttr({design.name: builtin.StringAttr(design.sha256)})
    ops = []
    for mapping, lhs, rhs in calls:
        pins = {key: builtin.StringAttr(value) for key, value in tiles._pins(design, mapping).items()}
        ops.append(insert_tile(module, design, mapping, [block.args[lhs], block.args[rhs]], types[mapping][1], pins))
    block.add_ops((*ops, func.ReturnOp(*(op.results[0] for op in ops))))
    module.verify()
    verify(module, [design])
    return ir.print_generic(module), calls, len(arguments)


def _operands(design, mapping, signature, rng):
    from merlin.contracts.dialects.virtual import sample_virtual_tile

    return sample_virtual_tile(design, mapping, rng) or [
        rng.integers(-128, 128, size=shape, dtype=np.int8) for shape in signature.shapes[:2]]


def _with_zeros(signature, rng, operand, which):
    """Two rows of the first operand or two columns of the second one become zeros."""
    if signature.packed_format:
        return operand      # a byte holds two codes, or a code is an index into a codebook
    k = signature.mnk[2]
    operand = operand.copy()
    codes = operand.view(np.uint8)
    axis = 0 if which == 0 or signature.transposed else 1       # the axis of the rows or columns, the other one is k
    signs = (0, 128) if signature.result == "bf16" else (0, 0)
    for lane, zero in zip(rng.choice(codes.shape[axis] - signature.block_scaled, 2, replace=False), signs, strict=True):
        codes[(lane, slice(k)) if axis == 0 else (slice(k), lane)] = zero
    return operand


def _data(design, calls, count, rng, zeros):
    """The arguments of a program and its expected results, as raw words."""
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_tile_signatures

    arguments, signatures = [None] * count, virtual_tile_signatures(design)
    for mapping, *slots in calls:
        for which, (slot, value) in enumerate(zip(slots, _operands(design, mapping, signatures[mapping], rng), strict=True)):
            if arguments[slot] is None:
                arguments[slot] = _with_zeros(signatures[mapping], rng, value, which) if zeros else value
    return arguments, [
        np.frombuffer(evaluate_virtual_tile(design, mapping, arguments[lhs].tobytes(), arguments[rhs].tobytes()),
                      np.uint16 if signatures[mapping].result == "bf16" else np.int32).reshape(signatures[mapping].shapes[2])
        for mapping, lhs, rhs in calls]


def grade(repo, *, design=None, mappings=None, final=False, draws=1, seed=None, sandbox=False, timeout_s=300.0, out=None,
          **simulator):
    """Compile and run the programs for ``mappings`` (by default those that the compiler declares) with ``draws`` operands
    each. ``simulator`` chooses one, as for :func:`merlin.oot.grading.run.run`. Returns the report and {program: the least
    cycles of the mesh}."""
    from merlin.contracts import load_design
    from merlin.contracts.dialects.virtual import virtual_tile_signatures
    from merlin.oot.grading.input import design_path

    manifest, plan, tools, seed = load(repo), resolve(repo), Tools.find(repo=repo), eval_seed(seed)
    path = design_path(manifest.target, design, os.environ)
    unit = load_design(path)
    mappings = list(mappings or manifest.tile_mappings)
    if missing := set(mappings) - set(manifest.tile_mappings):
        raise ManifestError(f"merlin-oot.json must list the tile mappings {', '.join(sorted(missing))}")
    signatures = virtual_tile_signatures(unit)
    if not mappings or any(signatures[name].seeded for name in mappings):
        raise ManifestError("these programs need tile mappings without a seed")
    choice = select(manifest.target, tools=tools, design=design, **simulator)
    dim = unit.software["configuration"]["mesh_dim"]
    drawn, data, least = [], [], {}
    for label, (chosen, shared) in programs(mappings, final=final).items():
        text, calls, count = program_text(unit, chosen, shared)
        for draw in range(draws):
            index, name = len(drawn), f"{label}_{draw}"
            drawn.append(Program(name, text, {"dispatches": len(chosen)}, "dispatch_tile", design=path, interface=True))
            data.append(_data(unit, calls, count, np.random.default_rng([seed, index]), (index + seed) % 2))
            least[name] = sum(int(np.prod(signatures[mapping].mnk)) for mapping in chosen) / dim**2

    kept = None
    if root := os.environ.get("MERLIN_LOOP_RUN_DIR"):
        run = f"{choice.engine.name}-{'-'.join(mappings)}-{'final' if final else 'round'}-{draws}-{seed}"
        kept = Path(root).resolve() / "tiles" / cache.tree_digest(repo, ignore=SNAPSHOT_IGNORE)[:16] / f"{run}.json"
        if kept.is_file():
            saved = json.loads(kept.read_text())
            return execution.RunReport(**{**saved, "results": [Outcome(**row) for row in saved["results"]]}), least
    out = Path(out or (kept.with_suffix("") if kept else execution.default_out("tiles", seed))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = execution.RunReport.chosen(choice, seed, [program.describe() for program in drawn], str(out))
    jail, env = _jail((out,)) if sandbox else None, tools.compile_env()
    if manifest.build:
        report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
        if report.build_error:
            return report, least

    def one(index):
        inputs, expected = data[index]
        return execution._one(repo, manifest.compile, plan, drawn[index], index, seed, out / drawn[index].name, tools=tools,
                              engine=choice.engine, target=manifest.target, timeout_s=timeout_s, jail=jail, env=env, isa=None,
                              inputs=inputs, expected=expected)

    report.jobs = execution.jobs_for(len(drawn))
    report.results = execution.ordered(one, range(len(drawn)), report.jobs, cost=lambda i: drawn[i].shape["dispatches"])
    execution.prune(report, out)
    if kept:
        kept.write_text(json.dumps(asdict(report)))
    return report, least


def verdict(report, least):
    """The grading verdict of ``grade``, with the utilization of the mesh if the simulator has timing."""
    found = execution.verdict(report)
    if report.fidelity == "functional":     # it counts instructions
        return found
    shares = {row.program: round(least[row.program] / row.cycles, 4) for row in report.results if row.passed and row.cycles}
    found["metrics"] |= {"utilization": execution.geomean(shares.values()), "utilization_by_program": shares}
    for check in found["checks"]:
        if check["name"] in shares:
            check["detail"] += f", {shares[check['name']]:.1%} of the mesh used"
    return found
