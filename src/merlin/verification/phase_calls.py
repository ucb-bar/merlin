"""Match the recorded device calls of a captured model to its matrix products, in program order.

The archive stores [batch..., M, K] by [batch..., N, K]. A shared
two-dimensional weight flattens all leading left dimensions into M.
A batched weight requires exactly matching batch axes. Other layouts and
partial broadcasts require a different decomposition witness.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod

from merlin.common.digest import canonical_sha256, is_sha256
from merlin.contracts.views import Record


@dataclass(frozen=True)
class Phase:
    name: str
    graph: Record
    receipt: Record
    products: Sequence[Record]


@dataclass(frozen=True)
class Interval:
    phase: str
    node: str
    start: int
    stop: int
    mkn: tuple[int, int, int]
    launches: int
    binding_sha256: str


def _ports(graph: Record) -> None:
    """Derive region ports from the program's definitions and last uses."""
    instructions = graph["instructions"]
    regions = graph["regions"]
    keys = [op["key"] for op in instructions]
    if len(set(keys)) != len(keys) or keys != [k for group in regions for k in group["operations"]]:
        raise ValueError("region order does not partition the instructions")
    available = [*graph["inputs"], *graph["bindings"]]
    defined = set(available)
    if len(defined) != len(available):
        raise ValueError("overlapping graph inputs and bindings")
    operations = {}
    for op in instructions:
        if not set(op["reads"]) <= defined:
            raise ValueError(f"{op['key']} uses an undefined value")
        for value in op["writes"]:
            if value in defined:
                raise ValueError(f"{value} has a second definition")
            defined.add(value)
        operations[op["key"]] = op
    live = set(graph["returns"])
    if not live <= defined:
        raise ValueError("undefined return")
    for group in reversed(regions):
        target = group["target"]
        if target not in ("device", "host") or not group["operations"]:
            raise ValueError("expected a nonempty host or device region")
        inputs: dict[str, None] = {}
        outputs: dict[str, None] = {}
        for key in group["operations"]:
            op = operations[key]
            if op["target"] != target:
                raise ValueError(f"{key} disagrees on placement")
            for value in op["reads"]:
                if value not in outputs:
                    inputs[value] = None
            outputs.update(dict.fromkeys(op["writes"]))
        if list(inputs) != group["inputs"] or [v for v in outputs if v in live] != group["outputs"]:
            raise ValueError(f"{key} has inconsistent region ports")
        live.difference_update(outputs)
        live.update(inputs)


def _extent(values: Sequence[int]) -> None:
    if any(type(v) is not int or v < 1 for v in values):
        raise ValueError("expected positive integer dimensions")


def _shape(row: Record) -> tuple[int, tuple[int, int, int]]:
    a, b, y = (row[k] for k in ("lhs", "rhs_physical", "result"))
    _extent([*a, *b, *y])
    if len(a) < 2 or len(b) < 2 or a[-1] != b[-1] or y != [*a[:-1], b[-2]]:
        raise ValueError("inconsistent contraction shapes")
    if len(b) > 2 and a[:-2] != b[:-2]:
        raise ValueError("unsupported batch mapping")
    batch = prod(b[:-2])
    return batch, (prod(a[:-1]) // batch, a[-1], b[-2])


def reconcile(phases: Sequence[Phase], execution: Record) -> list[Interval]:
    """Check placement and shape coverage, binding each interval to its ordered bytes.

    The caller authenticates the archive and its binaries separately. Two
    equal-shaped calls may have different data, so the returned digest includes
    the arguments, result and ordered program/ABI pairs for every physical call.
    """
    if not phases or len({p.name for p in phases}) != len(phases):
        raise ValueError("expected distinct phase instances")
    calls = execution["calls"]
    abi = execution["tile_abi"]
    tm, tn = abi["tile_m"], abi["tile_n"]
    _extent([tm, tn])
    intervals = []
    start = 0
    for phase in phases:
        graph, receipt = phase.graph, phase.receipt
        if graph["design_sha256"] != execution["design_sha256"]:
            raise ValueError(f"{phase.name} uses a different design")
        _ports(graph)
        counts = Counter(r["target"] for r in graph["regions"])
        if counts.total() != receipt["regions_executed"] or dict(counts) != receipt["region_counts"]:
            raise ValueError(f"{phase.name} has inconsistent region counts")
        ops = [op for op in graph["instructions"] if op["target"] == "device"]
        for op, row in zip(ops, phase.products, strict=True):
            if (op["key"], op["op"]) != (row["node"], row["operation"]):
                raise ValueError(f"{phase.name} disagrees on device order at {op['key']}")
            batch, shape = _shape(row)
            m, _, n = shape
            tiles = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
            stop = start + batch
            if stop > len(calls):
                raise ValueError(f"{op['key']} missing physical calls")
            bindings = []
            launches = 0
            for index in range(start, stop):
                call = calls[index]
                _extent(call["mkn"])
                if tuple(call["mkn"]) != shape or not call["programs"]:
                    raise ValueError(f"physical call {index} disagrees with {op['key']}")
                args, result = call["operand_sha256"], call["output_sha256"]
                if len(args) != 2 or not all(is_sha256(x) for x in [*args, result]):
                    raise ValueError(f"unbound tensors at physical call {index}")
                programs = []
                for program in call["programs"]:
                    code, ports = program["program_sha256"], program["abi_sha256"]
                    _extent([program["launches"]])
                    if not is_sha256(code) or not is_sha256(ports) or program["launches"] != tiles:
                        raise ValueError(f"unbound program or incorrect tile count at physical call {index}")
                    programs.append((code, ports, tiles))
                    launches += tiles
                bindings.append((args, result, programs))
            digest = canonical_sha256((phase.name, op, row, start, bindings))
            intervals.append(Interval(phase.name, op["key"], start, stop, shape, launches, digest))
            start = stop
    if start != len(calls) or execution["contractions"] != start:
        raise ValueError("physical call inventory differs from the placement")
    return intervals
