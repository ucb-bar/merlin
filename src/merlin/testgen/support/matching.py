"""Connect functional ATen values to checked tensor equations and possible hardware paths."""

from __future__ import annotations

from dataclasses import asdict
from math import prod

from merlin.compiler.semantic.indexed import (
    contraction,
    discover_indexed,
    permutation,
    pointwise,
    reduction,
)
from merlin.compiler.semantic.saturation import Budget
from merlin.contracts.indexed import (
    Axis,
    Equation,
    Tensor,
    max_zero,
)
from merlin.contracts.isa.policy import forbidden, instruction_uses
from merlin.contracts.kernels import identity
from merlin.contracts.numerics.indexed import signed_panel

from .expressions import Expression, normalize


def _axes(shape: tuple[int, ...], prefix: str) -> tuple[Axis, ...]:
    return tuple(Axis(f"{prefix}{i}", n) for i, n in enumerate(shape))


def _equation(node: Expression, inputs: tuple[Tensor, ...], result: Tensor) -> Equation:
    """Build the source from FX shapes and arguments, independently of hardware bindings."""
    axes = _axes(node.shape, "i")
    out = result[axes]
    left, *rest = inputs
    op = node.op
    if op == "matmul":
        right, = rest
        return contraction(left, right, result)
    if op == "conv2d":
        if len(rest) != 1 or node.attrs["groups"] != 1 or any(node.attrs["padding"]):
            raise ValueError("direct affine form requires explicit bias, groups and padding lowered separately")
        return contraction(left, rest[0], result, stride=node.attrs["stride"], dilation=node.attrs["dilation"])
    if op in ("add", "sub", "mul", "minimum", "maximum"):
        right, = rest
        return pointwise(op, left, right, result)
    elif op == "relu":
        value = max_zero(left[axes])
    elif op == "permute":
        return permutation(left, result, node.attrs["axes"])
    elif op in ("sum", "amin", "amax") and not node.attrs["keepdim"]:
        return reduction(left, result, node.attrs["axes"], operation=op.removeprefix("a"))
    elif op == "reshape" and left.shape == result.shape:
        value = left[axes]
    else:
        raise ValueError(f"no checked indexed form for {op}")
    return Equation(out, value, "exact")


def _bound(node, inputs, bounds):
    """A sufficient no-overflow condition for exact signed integer interpretation."""
    maximum = [bounds[x.name] for x in inputs]
    if node.op in ("matmul", "conv2d"):
        depth = inputs[0].shape[-1] if node.op == "matmul" else prod(inputs[1].shape[1:])
        return prod(maximum) * depth
    if node.op == "sum":
        return maximum[0] * prod(inputs[0].shape[i] for i in node.attrs["axes"])
    if node.op in ("add", "sub"):
        return sum(maximum)
    if node.op == "mul":
        return prod(maximum)
    return maximum[0]


def _lower(graph):
    """Fold widening into exact arithmetic only. Unsupported nodes stay visible."""
    values, bounds, equations, sites = {}, {}, [], {}
    gaps = [asdict(error) for error in graph.refusals]
    widened = {}
    for i, node in enumerate(graph.nodes):
        try:
            if node.dtype == "float32":
                result = Tensor(f"v{i}", node.shape, node.dtype)
                if node.op != "input":
                    if node.op not in ("add", "sub", "mul") or any(values[x].dtype != node.dtype for x in node.inputs):
                        raise ValueError("requires same-type FP32 pointwise operands")
                    equations.append(_equation(node, tuple(values[x] for x in node.inputs), result))
                    sites[result.name] = node
                values[node.id] = result
                continue
            if node.dtype not in {"int8", "int16", "int32", "int64"}:
                raise ValueError("requires an explicit floating or packed numerical contract")
            limit = 1 << (int(node.dtype[3:]) - 1)
            result = Tensor(f"v{i}", node.shape, node.dtype)
            if node.op == "input":
                bounds[result.name] = limit
            elif node.op == "cast":
                source = values[node.inputs[0]]
                if source.dtype != "int8" or node.dtype != "int32" or node.shape != source.shape:
                    raise ValueError("only lossless byte widening into arithmetic is proved")
                widened[node.id] = source
                continue
            else:
                args = tuple(widened[x] if x in widened and node.op in ("matmul", "conv2d", "add", "sub", "mul", "sum")
                             else values[x] for x in node.inputs)
                eq = _equation(node, args, result)
                bound = _bound(node, args, bounds)
                if eq.numerical_policy == "wrap":
                    bound = limit  # Maximum magnitude after modular arithmetic.
                elif bound >= limit and node.op in ("matmul", "conv2d", "mul", "sum", "add", "sub"):
                    raise ValueError("unproved signed intermediate or result range")
                equations.append(eq)
                bounds[result.name] = bound
                sites[result.name] = node
            values[node.id] = result
        except (ValueError, KeyError, IndexError) as error:
            gaps.append({"id": node.id, "op": node.op, "reason": str(error)})
    for output in graph.outputs:
        if output in widened:
            gaps.append({"id": output, "op": "cast", "reason": "observable widening"})
    return tuple(equations), sites, gaps


def _products(design, equations, sites, excluded):
    """Keep proved panel arithmetic distinct from an admitted instruction or a native window."""
    candidates = []
    for eq in equations:
        if eq.op != "sum_product" or {eq.numerical_policy, *eq.input_policies} != {"exact"}:
            continue
        result = eq.output.tensor
        site = sites[result.name]
        depth = prod(axis.extent for axis in eq.axes[len(result.shape):])
        for key, mapping in design.software["mappings"].items():
            bindings = design.software.get("readout_bindings", {}).get(key, {})
            raw = [b for b in bindings if not design.numerics["readouts"][b]["steps"]
                   and not excluded.intersection(instruction_uses(design, key, b))]
            if not raw or not (derived := signed_panel(design, key, depth)):
                continue
            panel, proof = derived
            if (result.dtype != panel.output.tensor.dtype
                    or any(a.dtype != b.dtype for a, b in zip(eq.inputs, panel.inputs, strict=True))):
                continue
            descriptor = panel.descriptor(key, input_storages=(mapping["operand_storage"],) * 2,
                                          output_storage=mapping["result_storage"])
            same = descriptor.accepts(eq.node(), eq.input_nodes())
            rule = design.numerics["reductions"][mapping["reduction"]]
            widths = {role: design.numerics["formats"][rule[role]]["bits"]
                      for role in ("operand", "partial_sum", "accumulator", "result")}
            requires = ["zero_seed", "storage", "placement", "compiler_admission"]
            if not same:
                requires.append("tiling")
            if site.op == "conv2d":
                requires.append("window_indexing")
            if mapping["transpose_weights"]:
                requires.append("weight_transpose")
            if depth % mapping["tile"][2]:
                requires.append("reduction_tail")
            if depth > proof["panel_length"]:
                requires.append("panel_accumulation")
            candidates.append({
                "site": site.id, "mapping": key, "proof": proof, "readouts": raw, "requires": requires,
                "panel": {"equation": panel.record(), "signature": identity(panel), "tile_mnk": mapping["tile"],
                          "signed_bits": widths, "source_matches": same},
            })
    return candidates


_DEFAULT_BUDGET = Budget()


def analyze(exported, design, *, budget: Budget = _DEFAULT_BUDGET, include_graph: bool = False) -> dict:
    """Derive candidates from a real export. This does not run an OOT compiler."""
    cutoff = {"schema": "merlin.indexed_equivalence.v1", "design_sha256": design.sha256,
              "complete": False, "limit": "nodes", "matches": [], "fusion_candidates": [],
              "device_execution": "unverified", "budget": vars(budget).copy()}
    if len(exported.graph.nodes) > budget.nodes:
        return cutoff
    graph = normalize(exported)
    if len(graph.nodes) > budget.nodes:
        return cutoff
    equations, sites, gaps = _lower(graph)
    # An internal fork can retire after the last branch. Opaque consumers still need their inputs.
    modeled = {node.id for node in sites.values()}
    external = {n.name for n in exported.graph.nodes if any(u.name not in modeled for u in n.users)}
    preserve = {key for key, node in sites.items() if node.id in graph.outputs or node.id in external}
    report = discover_indexed(design, equations, preserve, budget, include_graph=include_graph)
    excluded = set(forbidden(design))
    for match in report["matches"]:
        node = sites[match["site"]]
        match.update(source=node.source, source_site=node.site)
    if any(n.dtype == "bfloat16" for n in graph.nodes):
        report["lanes"] = _lanes(graph, design, excluded)
    report.update(source_sites={key: n.id for key, n in sites.items()}, source=[asdict(n) for n in graph.nodes], outputs=graph.outputs,
                  refusals=gaps, integer_lowering_complete=not gaps,
                  product_candidates=_products(design, equations, sites, excluded))
    return report


def _lane_sources(result, nodes):
    """Enumerate same-shape unary subgraphs up to the depth of the measured grammar."""
    def render(node, leaf, depth):
        if node.id == leaf:
            return "x"
        if (not depth or not node.inputs or node.op not in
                {"unary", "relu", "maximum", "add", "mul", "where", "zeros_like"}):
            return None
        args = [render(nodes[key], leaf, depth - 1) for key in node.inputs]
        if None in args:
            return None
        if node.op == "where" and set(node.attrs) == {"scalar"}:
            args.insert(1, repr(float(node.attrs["scalar"])))
        elif node.attrs:
            return None
        return f"{node.source}({', '.join(args)})"

    leaves = set(result.inputs)
    leaves.update(x for name in result.inputs for x in nodes[name].inputs)
    for key in sorted(leaves):
        leaf = nodes[key]
        if leaf.shape == result.shape and leaf.dtype == "bfloat16" and (expression := render(result, key, 2)):
            yield expression, key


def _lanes(graph, design, excluded):
    """Only associate the measured domain with a structurally identical source."""
    from .lanes import qualify_lanes

    evidence = qualify_lanes(design)
    nodes = {n.id: n for n in graph.nodes}
    mappings = design.software.get("elementwise_mappings", {})
    claims = []
    for n in graph.nodes:
        if n.dtype != "bfloat16" or not n.inputs:
            continue
        expressions = dict(_lane_sources(n, nodes))
        for lane in evidence["rows"]:
            for match in lane["matches"]:
                if match["source"] not in expressions:
                    continue
                for name, binding in mappings.items():
                    instr = binding.get("instruction", {}).get("id")
                    if not instr or instr in excluded or binding["semantics"] != lane["lane"]:
                        continue
                    tile = (binding.get("max_rows"), binding.get("columns"))
                    claims.append({"source_site": n.site, "input": expressions[match["source"]],
                                   "mapping": name, "instruction": instr,
                                   "reference_sha256": lane["reference_sha256"], "evidence": match,
                                   "requires": ([] if match["guard"] == "all" else ["input_domain"])
                                   + ([] if tile == n.shape else ["shape"])
                                   + ["compiler_admission"]})
    return {"candidates": claims, "screen": evidence}
