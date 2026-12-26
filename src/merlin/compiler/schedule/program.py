"""Choose image boundaries in an already placed, straight-line tile program."""

from dataclasses import dataclass
from itertools import pairwise

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from merlin.compiler.discovery.residency import product_groups
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.residuals import dependency_slice
from merlin.compiler.interface import DISPATCH, verify
from merlin.compiler.interface.tiles import REUSE, TILE


@dataclass(frozen=True)
class TileGroup:
    """One image with ports indexed into the original arguments and results."""

    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    module: builtin.ModuleOp


def _products(block):
    """Each return must end one private K chain, optionally followed by a scale."""
    ops = list(block.ops)[:-1]
    position = {id(op): i for i, op in enumerate(ops)}
    start = 0
    for value in block.last_op.operands:
        members = dependency_slice(value.owner, 0, position)
        end = start + len(members)
        if not members or members != list(range(start, end)):
            return
        chain = ops[start:end]
        if any(len(op.results) != 1 or not op.results[0].has_one_use() for op in chain):
            return
        tiles = chain
        if ir.op_name(chain[-1]) == DISPATCH:
            *tiles, readout = chain
            body = readout.regions[0].block
            if (not tiles or readout.operands[0] is not tiles[-1].results[0] or len(body.ops) != 2
                    or "contract_sha256" not in readout.attributes
                    or any(readout.attributes[k].get_values() for k in ("resident", "resident_results"))
                    or [x.data for x in body.first_op.attributes["epilogue"]] != ["scale"]):
                return
        if any(ir.op_name(op) != TILE for op in tiles) or len(tiles[0].operands) != 2:
            return
        if any(len(b.operands) != 3 or b.operands[2] is not a.results[0] for a, b in pairwise(tiles)):
            return
        yield chain
        start = end


def _project(module, design, chains, outputs):
    """Preserve port order and translate selected partials to local tile indices."""
    source = ir.entry_function(module).body.block
    ops = [op for i in outputs for op in chains[i]]
    used = {v for op in ops for v in op.operands}
    inputs = tuple(v.index for v in source.args if v in used)
    types = [source.args[i].type for i in inputs]
    block = Block(arg_types=types)
    mapping = {source.args[i]: v for i, v in zip(inputs, block.args, strict=True)}
    for op in ops:
        block.add_op(op.clone(value_mapper=mapping))
    results = [mapping[source.last_op.operands[i]] for i in outputs]
    block.add_op(func.ReturnOp(*results))
    name = ir.entry_function(module).sym_name.data
    function = func.FuncOp(name, (types, [r.type for r in results]), Region(block))
    part = builtin.ModuleOp([function], attributes=module.attributes.copy())
    edges = []
    depth = sum(ir.op_name(op) == TILE for op in chains[0])
    start = outputs[0] * depth
    end = start + len(outputs) * depth
    for edge in part.attributes.pop(REUSE, ()):
        a, b = (edge.data[k].value.data for k in ("producer", "consumer"))
        if (start <= a < end) != (start <= b < end):
            raise ValueError("an image boundary would split a selected residency edge")
        if start <= a < end:
            edges.append(builtin.DictionaryAttr({**edge.data, "producer": builtin.IntegerAttr(a - start, 64),
                                                 "consumer": builtin.IntegerAttr(b - start, 64)}))
    if edges:
        part.attributes[REUSE] = builtin.ArrayAttr(edges)
    part.verify()
    verify(part, [design])
    return TileGroup(inputs, outputs, part)


def tile_plans(module, design):
    """Offer the connected run, disjoint adjacent pairs and a split fallback.

    Require identical mapping, depth and epilogue. Physical admission, including
    image capacity, belongs to the OOT compiler. An empty menu means no choice.
    """
    module.verify()
    function = ir.entry_function(module)
    if len(function.body.blocks) != 1 or verify(module, [design])["host_ops"]:
        return []
    block = function.body.block
    if not isinstance(block.last_op, func.ReturnOp):
        return []
    chains = list(_products(block))
    if (len(chains) < 2 or len(chains) != len(block.last_op.operands)
            or sum(map(len, chains)) != len(block.ops) - 1):
        return []
    pins = {tuple(op.attributes[k] for k in ("unit", "mapping", "contract_sha256"))
            for chain in chains for op in chain}
    if len(pins) != 1 or len({tuple(map(ir.op_name, chain)) for chain in chains}) != 1:
        return []
    if any(edge.data["kind"].data != "retain_rounded_partial" for edge in module.attributes.get(REUSE, ())):
        return []

    # Use the same connectivity rule as schedule.program.group (upstream 40d974445)
    # on each side in K order. Equal operand bytes do not imply shared storage.
    operands = [{(side, tuple(op.operands[side] for op in chain if ir.op_name(op) == TILE))
                 for side in (0, 1)} for chain in chains]
    indices = tuple(range(len(chains)))
    plans, pairs = [], []
    for run in product_groups(indices):
        if run == indices:
            live = set(operands[0])
            for panel in operands[1:]:
                if live.isdisjoint(panel):
                    break
                live.update(panel)
            else:
                plans.append((TileGroup(tuple(range(len(block.args))), indices, module),))
        elif (not pairs or pairs[-1][-1] < run[0]) and operands[run[0]] & operands[run[1]]:
            pairs.append(run)
    if not plans and not pairs:
        return []
    split = tuple(_project(module, design, chains, (i,)) for i in indices)
    if pairs:
        starts = {run[0]: _project(module, design, chains, run) for run in pairs}
        ends = {run[-1] for run in pairs}
        plans.append(tuple(starts.get(i, split[i]) for i in indices if i not in ends))
    plans.append(split)
    return plans


def compare_tile_plans(plans, measure, *, repeats=3):
    """Measure complete plans. Keep split launches unless a fresh pair confirms the gain."""
    from merlin.compiler.placement.experiment import TrialUnavailable, compare_choices

    def cuts(plan):
        return "+".join(str(len(group.outputs)) for group in plan)

    if not plans:
        raise ValueError("expected at least one legal grouping")
    choices = {cuts(plan): plan for plan in plans}
    split = cuts(plans[-1])
    component = {"class": "tile_groups", "sites": [g.outputs[0] for g in plans[-1]],
                 "baseline": split, "options": {key: [key] for key in choices}, "complete_for_candidates": True}

    def run(ids):
        key, = ids
        receipt = measure(choices[key])
        if receipt.get("passed", True) is not True:
            raise TrialUnavailable(receipt.get("summary", "failed launch verification"))
        if type(receipt.get("cycles")) is not int or receipt["cycles"] <= 0:
            raise TrialUnavailable("expected positive elapsed cycles for the whole plan")
        return receipt

    (winner,), report = compare_choices([component], [split], run, len(choices) - 1, repeats)
    return choices[winner], {**report, "selected": winner}
