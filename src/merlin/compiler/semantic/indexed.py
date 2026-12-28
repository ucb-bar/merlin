"""Common indexed candidates for graph exports and independently parsed MLIR."""

from merlin.contracts.dataflow import handoffs
from merlin.contracts.indexed import Axis, Equation, Tensor, sum_over
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.kernels import kernels

from .saturation import saturate


def contraction(left: Tensor, right: Tensor, result: Tensor, *, stride: tuple[int, int] | None = None,
                dilation: tuple[int, int] = (1, 1)) -> Equation:
    axes = tuple(Axis(f"i{i}", n) for i, n in enumerate(result.shape))
    if stride is None:
        if (len(axes) < 2 or len(left.shape) != len(axes) or len(right.shape) != len(axes)
                or left.shape[:-2] != right.shape[:-2] or left.shape[-1] != right.shape[-2]):
            raise ValueError("requires explicit equal batch maps and matching contraction dimensions")
        *batch, i, j = axes
        k = Axis("k", left.shape[-1])
        value = sum_over(k, left[*batch, i, k] * right[*batch, k, j])
    else:
        n, f, y, x = axes
        c, r, s = tuple(Axis(f"k{i}", n) for i, n in enumerate(right.shape[1:]))
        sy, sx = stride
        dy, dx = dilation
        value = sum_over((c, r, s), left[n, c, y * sy + r * dy, x * sx + s * dx] * right[f, c, r, s])
    return Equation(result[axes], value, "exact")


def _dispatches(matches, preserve, flow, bindings, budget):
    """Expose possible value handoffs. Keep observable or shared intermediates live."""
    paths = []
    checks = 0
    by_site = {}
    for match in matches:
        by_site.setdefault(match["site"], []).append(match)
    for consumer in matches:
        target = bindings[consumer["mapping"]]
        for port, value in enumerate(consumer["inputs"]):
            for producer in by_site.get(value, ()):
                checks += 1
                if checks > budget.checks:
                    return paths, "checks"
                source = bindings[producer["mapping"]]
                edges = handoffs(flow, {source.name}, {target.name}) if flow else []
                if edges and source.output == target.inputs[port]:
                    paths.append({"producer": value, "consumer": consumer["site"], "port": port,
                                  "mappings": [source.name, target.name], "edges": edges,
                                  "storage": source.output,
                                  "preserve_intermediate": value in preserve,
                                  "requires": ["lifetime", "issue_order", "compiler_admission"]})
    return paths, None


def discover_indexed(design, equations, preserve, budget):
    """Match pure arithmetic and enumerate connected producer-consumer pairs."""
    excluded = set(forbidden(design))
    bindings = {k.name: k for k in kernels(design) if k.instruction.partition(".")[0] not in excluded}
    report = saturate(equations, tuple(bindings.values()), budget)
    paths, limit = _dispatches(report["matches"], preserve, design.software.get("dataflow"), bindings, budget)
    if limit:
        report.update(complete=False, limit=limit)
    report.update(design_sha256=design.sha256, source_equations=[e.record() for e in equations],
                  fusion_candidates=paths, device_execution="unverified")
    return report
