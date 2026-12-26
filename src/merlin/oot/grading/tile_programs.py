"""Programs of several device tiles in one ``forward``, checked bit for bit and timed: ``merlin oot tiles``.

``merlin oot run`` draws programs with one dispatch. A compiler can also be wrong or slow between two: a tile meets the
registers that the one before it left, two tiles can share an operand, and a unit can wait for another. The programs here
have one to six dispatches of the tile mappings that a compiler declares, and nothing else, so all their cycles come from
the code of the compiler. One more program for each mapping multiplies matrices of several tiles. The host cuts them into
tiles and puts the result together, so this one is only checked and not rated.

The operands are those of the design's own sampler (``sample_virtual_tile``), or any bytes for a tile of integers. In every
second program some rows of the first operand and some columns of the second one are zeros, of either sign if the format has
one. The expected results are those of ``evaluate_virtual_tile``.

On a simulator with timing, a verdict also has the ``utilization``: the cycles that the mesh needs at least for the
multiplications, as a share of the cycles that the program took. It needs no other compiler to compare with, so it can score
the first round of a run. The time that a design needs to move the operands counts against it, so 1 is out of reach.

In a run, the results are kept in its folder under the digest of the compiler. A gate and a measuring tier with the same
options simulate a program once.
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
        pins = {key: builtin.StringAttr(value) for key, value in tiles.tile_pins(design, mapping).items()}
        ops.append(insert_tile(module, design, mapping, [block.args[lhs], block.args[rhs]], types[mapping][1], pins))
    block.add_ops((*ops, func.ReturnOp(*(op.results[0] for op in ops))))
    module.verify()
    verify(module, [design])
    return ir.print_generic(module), calls, len(arguments)


def product_text(design, mapping, rows, columns):
    """``forward`` multiplies two matrices of ``rows`` and ``columns`` tiles whose common side is that of one tile. Also
    returns the calls and how many tiles both matrices have, as :func:`program_text` does."""
    from xdsl.dialects import builtin, func, tensor
    from xdsl.ir import Block, Region

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import tiles
    from merlin.compiler.placement.outlined import UNITS, insert_tile, verify

    (lhs, rhs), result = tiles._types(design, mapping, False)
    along = _columns(design, mapping)

    def grown(kind, counts):
        shape = [size * count for size, count in zip(kind.get_shape(), counts, strict=True)]
        return builtin.TensorType(kind.element_type, shape)

    whole = grown(result, (rows, columns))
    arguments = [grown(lhs, (rows, 1)), grown(rhs, (1, columns) if along else (columns, 1))]
    block = Block(arg_types=arguments)
    module = builtin.ModuleOp([func.FuncOp("forward", (arguments, [whole]), Region(block))])
    module.attributes[UNITS] = builtin.DictionaryAttr({design.name: builtin.StringAttr(design.sha256)})
    pins = {key: builtin.StringAttr(value) for key, value in tiles.tile_pins(design, mapping).items()}

    def part(value, kind, axis, index):
        offsets = [index * size if i == axis else 0 for i, size in enumerate(kind.get_shape())]
        return tensor.ExtractSliceOp.from_static_parameters(value, offsets, list(kind.get_shape()))

    firsts = [part(block.args[0], lhs, 0, i) for i in range(rows)]
    seconds = [part(block.args[1], rhs, along, i) for i in range(columns)]
    empty = tensor.EmptyOp([], whole)
    ops, total, calls = [*firsts, *seconds, empty], empty.results[0], []
    for i, a in enumerate(firsts):
        for j, b in enumerate(seconds):
            call = insert_tile(module, design, mapping, [a.results[0], b.results[0]], result, pins)
            m, n = result.get_shape()
            joined = tensor.InsertSliceOp.from_static_parameters(call.results[0], total, [i * m, j * n], [m, n])
            ops += [call, joined]
            total = joined.results[0]
            calls.append((mapping, i, rows + j))
    block.add_ops((*ops, func.ReturnOp(total)))
    module.verify()
    verify(module, [design])
    return ir.print_generic(module), calls, rows + columns


def _columns(design, mapping):
    """The axis of the second operand of a tile that runs along the columns of the result."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    return 0 if virtual_tile_signatures(design)[mapping].transposed else 1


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


def _joined(design, mapping, data, rows, columns):
    """The data of :func:`product_text` from that of its tiles."""
    tiles, results = data
    return ([np.concatenate(tiles[:rows]), np.concatenate(tiles[rows:], _columns(design, mapping))],
            [np.block([results[i * columns:(i + 1) * columns] for i in range(rows)])])


def grade(repo, *, design=None, mappings=None, final=False, draws=1, seed=None, sandbox=False, timeout_s=300.0, out=None,
          jobs=None, priority=None, **simulator):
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

    def add(label, text, calls, count, finish=lambda found: found, rated=True):
        for draw in range(draws):
            index, name = len(drawn), f"{label}_{draw}"
            drawn.append(Program(name, text, {"dispatches": len(calls)}, "dispatch_tile", design=path, interface=True))
            data.append(finish(_data(unit, calls, count, np.random.default_rng([seed, index]), (index + seed) % 2)))
            if rated:
                least[name] = sum(int(np.prod(signatures[mapping].mnk)) for mapping, *_ in calls) / dim**2

    for label, (chosen, shared) in programs(mappings, final=final).items():
        add(label, *program_text(unit, chosen, shared))
    grid = (3, 2) if final else (2, 2)
    for mapping in mappings:
        if not signatures[mapping].block_scaled:        # the scales of an operand are part of its tile
            add(f"{mapping}_product", *product_text(unit, mapping, *grid),
                lambda found, mapping=mapping: _joined(unit, mapping, found, *grid), rated=False)

    kept = None
    if out is None and (root := os.environ.get("MERLIN_LOOP_RUN_DIR")):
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
                              inputs=inputs, expected=expected, priority=priority)

    report.jobs = execution.jobs_for(len(drawn), jobs)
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
    shares = {row.program: round(least[row.program] / row.cycles, 4) for row in report.results
              if row.passed and row.cycles and row.program in least}
    found["metrics"] |= {"utilization": execution.geomean(shares.values()), "utilization_by_program": shares}
    for check in found["checks"]:
        if check["name"] in shares:
            check["detail"] += f", {shares[check['name']]:.1%} of the mesh used"
    return found
