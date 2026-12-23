"""Share the prefixes of admitted, single-use ordered dispatch chains.

An e-node calls a placement alternative by ID at its original SSA boundary.
Only the IDs extracted from the graph enter placement. Ordinary outlining still
owns the transpose, the numerical contract and the live results.
"""

from xdsl.dialects import builtin, equivalence, func
from xdsl.ir import Block, Region
from xdsl.parser import Parser
from xdsl.transforms.eqsat_add_costs import EqsatAddCostsPass
from xdsl.transforms.eqsat_extract import EqsatExtractPass

from merlin.compiler.frontend import ir


def chain_graph(sites, rows):
    """Build a device e-class per exact source result, or decline a non-chain.

    Call only on the filtered alternatives from build_alternatives. Discovery
    checked effects, reduction order and the domain of the captured operands.
    A cut can be removed only by an admitted region for that exact interval.
    """
    rows = [r for r in rows if r["unit"] != "host"]
    if len(sites) < 2 or not rows:
        return None
    first = rows[0]["signature"]
    if first.get("execution") not in ("ordered", "virtual"):
        return None
    singles = {r["sites"][0]: r for r in rows if len(r["sites"]) == 1}
    if (singles.keys() != set(sites) or any(len(r["outputs"]) != 1 for r in rows)
            or any(r["unit"] != rows[0]["unit"] for r in rows)):
        return None
    stages = [singles[s]["signature"].get("parameters", {}).get("stages") for s in sites]
    if not all(stages):
        return None
    results = [singles[s]["outputs"][0] for s in sites]
    if len(set(results)) != len(sites):
        return None
    positions = {s: i for i, s in enumerate(sites)}
    segments = [set(singles[s]["ops"]) for s in sites]
    if sum(map(len, segments)) != len(set().union(*segments)):
        return None

    producers = {v: [] for v in results}
    types = {}
    for row in rows:
        signature = row["signature"]
        if any(signature.get(k) != first.get(k)
               for k in ("execution", "unit", "design", "mapping", "requirements", "tile_storage", "fields")):
            return None
        names = row["sites"]
        start = positions[names[0]]
        stop = start + len(names)
        if (names != sites[start:stop] or row["outputs"] != [results[stop - 1]]
                or signature.get("parameters", {}).get("stages") != [s for part in stages[start:stop] for s in part]
                or signature.get("exit") != singles[names[-1]]["signature"].get("exit")
                or set(row["ops"]) != set().union(*segments[start:stop])):
            return None
        inputs = {v for name in names for v in singles[name]["inputs"]} - set(results[start:stop])
        dependency = [v for v in row["inputs"] if v in producers]
        if set(row["inputs"]) != inputs or dependency != ([results[start - 1]] if start else []):
            return None
        for role in ("input", "output"):
            values, type_names = row[role + "s"], signature[role + "_types"]
            if len(values) != len(type_names):
                return None
            for value, ty in zip(values, type_names, strict=True):
                if types.setdefault(value, ty) != ty:
                    return None
        producers[results[stop - 1]].append(row)

    ctx = ir.context()
    dtypes = {s: Parser(ctx, s).parse_type() for s in set(types.values())}
    arguments = [v for v in types if v not in producers]
    entry = Block(arg_types=[dtypes[types[v]] for v in arguments])
    values = dict(zip(arguments, entry.args, strict=True))
    body, declarations = Block(), []
    for result, choices in producers.items():
        alternatives = []
        for row in choices:
            args = [values[v] for v in row["inputs"]]
            symbol = "region_" + row["id"]
            outputs = [dtypes[types[result]]]
            declarations.append(func.FuncOp.external(symbol, [v.type for v in args], outputs))
            call = func.CallOp(symbol, args, outputs)
            body.add_op(call)
            alternatives.append(call.results[0])
        group = equivalence.ClassOp(*alternatives)
        body.add_op(group)
        values[result] = group.result
    root = values[results[-1]]
    body.add_op(equivalence.YieldOp(root))
    graph = equivalence.GraphOp([root.type], Region(body))
    entry.add_ops([graph, func.ReturnOp(*graph.outputs)])
    function = func.FuncOp("covers", ([a.type for a in entry.args], [root.type]), Region(entry))
    module = builtin.ModuleOp([*declarations, function])
    module.verify()
    return module


def region_id(call):
    return call.callee.root_reference.data.removeprefix("region_")


def extract(graph, costs=None):
    """Minimize dispatch count, or independent serial region costs, on a clone."""
    program = graph.clone()
    ctx = ir.context(dialects=(equivalence.Equivalence,))
    if costs is not None:
        for op in program.walk():
            if isinstance(op, func.CallOp):
                cost = costs.get(region_id(op))
                if type(cost) is not int or cost < 0:
                    return None
                op.attributes[equivalence.EQSAT_COST_LABEL] = builtin.IntAttr(cost)
    EqsatAddCostsPass(default=1).apply(ctx, program)
    EqsatExtractPass().apply(ctx, program)
    program.verify()
    return [region_id(op) for op in program.walk() if isinstance(op, func.CallOp)]


def paths(graph):
    """Walk the typed graph for small exhaustive controls, in execution order."""
    body = ir.entry_function(graph).body.block.first_op.body.block
    root, = body.last_op.operands
    stack = [(root.owner, ())]
    while stack:
        group, suffix = stack.pop()
        for value in group.operands:
            call = value.owner
            ids = (region_id(call), *suffix)
            dependencies = [v.owner for v in call.operands if isinstance(v.owner, equivalence.ClassOp)]
            if dependencies:
                previous, = dependencies
                stack.append((previous, ids))
            else:
                yield ids
