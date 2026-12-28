"""Source edges between single-site regions, before backend admission.

A view can change physical order. Recording its path never authorizes erasing
the view or omitting a writeback. Grouping still checks the placed program.
"""

from collections import defaultdict

from xdsl.dialects import tensor
from xdsl.dialects.linalg.ops import GenericOp, ReduceOp, TransposeOp

from .contraction import float_factors
from .convolution_window import match, whole_window
from .elementwise import computation


def uncovered_reductions(ops, search):
    """Report top-level reductions left outside the selected device regions.

    Include operations with no placement site. A complete local cover can
    otherwise hide an entire numerical reduction from the compiler author.
    """
    selected = set(search["selected"])
    device = [row for row in search["alternatives"] if row["unit"] != "host"]
    covered = {i for row in device if row["id"] in selected for i in row["ops"]}
    offered = {i for row in device for i in row["ops"]}
    blocked = {i for row in search["refusals"] if row["code"] == "backend_capability" for i in row["ops"]}
    result = []
    for i, op in enumerate(ops):
        if i in covered:
            continue
        if isinstance(op, ReduceOp):
            axes = list(op.dimensions.get_values())
        elif isinstance(op, GenericOp):
            axes = [j for j, it in enumerate(op.iterator_types) if it.data.value == "reduction"]
        else:
            continue
        if not axes:
            continue
        reason = "unmatched"
        if i in offered:
            reason = "host_by_choice"
        elif i in blocked:
            reason = "backend_capability"
        result.append({"index": i, "op": op.name, "reason": reason, "reduction_axes": axes,
                       "operands": [str(v.type) for v in op.operands], "results": [str(v.type) for v in op.results],
                       "body": [child.name for child in op.walk() if child is not op]})
    return result


def _sources(region, ops, positions):
    params = region["parameters"]
    first = ops[region["ops"][0]]
    if "elementwise" in params:
        return computation(ops[region["ops"][-1]], positions)[0]
    if "transposed" in params:
        return float_factors(first, transposed=params["transposed"])
    if "direct_convolution" in params:
        window = whole_window(first) or match(*first.inputs, first.results[0])
        return window.image, window.weights
    return first.inputs


def _origin(value, producers):
    path = []
    while value not in producers and isinstance(value.owner, (tensor.CollapseShapeOp, tensor.ExpandShapeOp, TransposeOp)):
        op = value.owner
        if isinstance(op, TransposeOp):
            previous = op.inputs[0]
            detail = {"permutation": list(op.permutation.get_values())}
        else:
            previous = op.src
            detail = {"reassociation": [[axis.value.data for axis in group] for group in op.reassociation]}
        path.append((op, {"op": op.name, **detail, "type": str(value.type)}))
        value = previous
    return value, path[::-1]


def connections(ops, sites, discovered, supports_region):
    """Find direct and layout-mediated dataflow for dot, window and lane mappings."""
    positions = {op: i for i, op in enumerate(ops)}
    result = []
    for design, found in discovered:
        producers = defaultdict(list)
        consumers = defaultdict(list)
        for section in ("regions", "direct_convolutions", "float_products", "elementwise"):
            for region in found.get(section, ()):
                indices = region["ops"]
                roots = [i for i in indices if i in sites]
                if len(roots) != 1:
                    continue
                route = {"site": sites[roots[0]].site, "mapping": region["mapping"], "ops": indices,
                         "features": sorted(region["parameters"]),
                         "admitted": supports_region is None or supports_region(region)}
                for value in ops[indices[-1]].results:
                    producers[value].append(route)
                for port, value in enumerate(_sources(region, ops, positions)):
                    consumers[value, port, route["site"]].append(route)

        for (value, port, _), routes in consumers.items():
            origin, path = _origin(value, producers)
            if origin not in producers:
                continue
            # A side use at any stage of a layout chain may need the original
            # representation. Keep its exact position for the backend to inspect.
            uses = []
            for current, next_op in zip([origin, *(op.results[0] for op, _ in path)],
                                        [*(op for op, _ in path), None], strict=True):
                uses.extend({"op": use.operation.name, "index": positions.get(use.operation), "port": use.index}
                            for use in current.uses if use.operation is not next_op)
            result.append({"unit": design.name, "source": positions[origin.owner], "result": origin.index,
                           "type": str(origin.type), "consumer_input": port,
                           "layout": [detail for _, detail in path],
                           "uses": sorted(uses, key=lambda r: (str(r["index"]), r["op"], r["port"])),
                           "producers": producers[origin], "consumers": routes})
    return result
