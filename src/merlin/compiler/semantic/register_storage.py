"""Check one serial register assignment for an indexed equation region.

A port such as rs1 identifies bits in a word. The selected engine and its
register file identify storage. One SSA value must satisfy every port that
names it, including all uses in a diamond. Inputs remain immutable here.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import lcm

from merlin.contracts.hardware.lanes import VectorMode
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.isa.lane_ops import RegisterPorts
from merlin.contracts.isa.policy import form_restrictions, require_form
from merlin.contracts.isa.vector_ops import MapLanes, VectorBinding, vector_engine
from merlin.contracts.kernels import Kernel
from merlin.contracts.model import Design
from merlin.contracts.views import Record

from .allocation_types import CandidateGraph, StorageBank, Value
from .instruction import AddressConstraint
from .search.allocation import check_assignment
from .search.allocation_schedule import interference_edges


@dataclass(frozen=True)
class _PortSet:
    file: str
    span: int
    register_bytes: int
    active_bytes: int
    ranges: tuple[range, ...]
    fixed: dict[str, int]


def _ports(design: Design, engine: str, kernel: Kernel, mode: Record, vector: VectorMode | None) -> _PortSet:
    fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
    size = design.software["memories"][kernel.output]["bytes"]
    unit, span = size, 1
    fixed = {}
    if "vector_operation" in mode:
        if vector is None:
            raise ValueError("unselected vector register geometry")
        binding = VectorBinding.read(mode)
        ports = binding.ports
        tensor = kernel.equation.output.tensor
        if (not isinstance(binding.rule, MapLanes) or vector.engine != vector_engine(design.software)
                or tensor.shape != (vector.active,) or tensor.dtype != f"int{vector.element_bits}"):
            raise ValueError("vector mode differs from the selected active slice")
        fixed[binding.rule.bypass] = 1
        unit, span = vector.register_bits // 8, vector.group.numerator
    else:
        ports = RegisterPorts.read(mode)
    if kernel.registers != (*ports.sources, ports.destination):
        raise ValueError("register ports disagree with the equation")

    def domain(field: str) -> range:
        valid = fields[field].domain(xlen=design.isa["xlen"])
        first = max(valid.start, int(ports.hardwired_zero))
        stop = valid.stop
        if fixed and vector is not None:
            stop = min(stop, vector.engine.registers - span + 1)
        step = lcm(valid.step, span)
        return range(first + (-first % step), stop, step)

    return _PortSet(f"{engine}:{ports.register_file}", span, unit, size,
                    tuple(domain(p) for p in kernel.registers), fixed)


def _intersect(a: range, b: range) -> range:
    step = lcm(a.step, b.step)
    lower = max(a.start, b.start)
    return range(lower + (-lower % step), min(a.stop, b.stop), step)


def _place(graph: CandidateGraph, order: tuple[int, ...], banks: tuple[StorageBank, ...],
           domains: dict[int, range]) -> dict[int, int]:
    # A group occupies aligned registers of identical width within each file.
    # Place the most constrained values first. Failure is not an UNSAT result.
    conflicts = interference_edges(graph, order, banks)
    offsets: dict[int, int] = {}
    for i in sorted(domains, key=lambda k: len(domains[k])):
        occupied = {r for j, r in offsets.items() if (min(i, j), max(i, j)) in conflicts}
        index = next((base for base in domains[i] if base not in occupied), None)
        if index is None:
            raise ValueError(f"{graph.value(i).source_node}: no first fit among interfering register groups")
        offsets[i] = index
    ok, reason = check_assignment(graph, order, offsets, banks)
    if not ok:
        raise ValueError(reason)
    return offsets


def register_assignment(design: Design, stages: Sequence[Record], engines: Sequence[str],
                        bindings: Mapping[str, Kernel], outputs: Sequence[str], vector: VectorMode | None) -> Record:
    """Compute a checkable placement, including the fields needed to reproduce its register uses."""
    flow = design.software["dataflow"]
    restrictions = dict(form_restrictions(design))
    producers = {s["site"]: e for s, e in zip(stages, engines, strict=True)}
    modes = {row["id"]: row for row in design.isa["instructions"]}
    values: list[Value] = []
    order: list[int] = []
    domains: dict[int, range] = {}
    ids: dict[str, int] = {}
    signatures: dict[str, tuple[str, str, tuple[int, ...], int]] = {}
    active_bytes: dict[int, int] = {}
    widths: dict[str, int] = {}
    capacities: dict[str, int] = {}
    issues = []
    for stage, engine in zip(stages, engines, strict=True):
        site = stage["site"]
        kernel = bindings[stage["mapping"]]
        if kernel.name not in flow["engines"][engine]:
            raise ValueError(f"{site}: instruction unavailable on {engine}")
        require_form(restrictions, kernel.instruction)
        if any(key in producers and [producers[key], engine] not in flow["edges"] for key in stage["inputs"]):
            raise ValueError(f"{site}: undeclared register handoff")
        spec = _ports(design, engine, kernel, modes[kernel.instruction], vector)
        bank = spec.file
        if widths.setdefault(bank, spec.register_bytes) != spec.register_bytes:
            raise ValueError(f"{site}: register width changes within {bank}")
        refs = []
        valid: list[AddressConstraint] = []
        tensors = (*kernel.equation.inputs, kernel.equation.output.tensor)
        for j, (key, tensor, indices) in enumerate(zip((*stage["inputs"], site), tensors, spec.ranges, strict=True)):
            signature = (bank, tensor.dtype, tensor.shape, spec.span)
            if signatures.setdefault(key, signature) != signature:
                raise ValueError(f"{key}: incompatible register file, element type or shape")
            output = j == len(kernel.inputs)
            if key not in ids:
                i = ids[key] = len(values)
                values.append(Value(i, key, bank, spec.span, (), key, "input"))
                domains[i] = indices
                active_bytes[i] = spec.active_bytes
            elif output:
                raise ValueError(f"{key}: multiple definitions or non-topological use")
            i = ids[key]
            allowed = domains[i] = _intersect(domains[i], indices)
            if not allowed:
                raise ValueError(f"{key}: no common nonconstant register on {bank}")
            port = "out" if output else f"in{j}"
            valid.extend((AddressConstraint("at_least", port, value=indices.start),
                          AddressConstraint("at_most", port, value=indices.stop - 1),
                          AddressConstraint("aligned", port, value=indices.step)))
            capacities[bank] = max(capacities.get(bank, 0), indices[-1] + spec.span)
            refs.append(i)
        i = refs[-1]
        values[i] = Value(i, site, bank, spec.span, tuple(refs[:-1]), site, "instruction", tuple(valid))
        order.append(i)
        issues.append((site, kernel, refs, spec))
    immutable = tuple(v.id for v in values if v.kind == "input")
    graph = CandidateGraph(tuple(values), (*immutable, *(ids[x] for x in outputs)))
    banks = tuple(StorageBank(name, name, size, "register") for name, size in capacities.items())
    offsets = _place(graph, tuple(order), banks, domains)
    fields = []
    for site, kernel, refs, spec in issues:
        args = dict(zip(kernel.registers, (offsets[i] for i in refs), strict=True)) | spec.fixed
        encode(design.isa["instructions"], kernel.instruction, args)
        fields.append({"site": site, "instruction": kernel.instruction, "fields": args,
                       "sources": [values[i].source_node for i in refs[:-1]], "file": spec.file,
                       "lanes": kernel.equation.output.tensor.shape[0]})
    result: Record = {"status": "checked", "scope": "serial_registers", "unit_bytes": widths, "bindings": fields,
                      "register_limits": capacities,
                      "placements": [{"site": v.source_node, "storage": v.storage, "offset": offsets[v.id],
                                      "extent": v.extent, "active_bytes": active_bytes[v.id]}
                                     for v in values]}
    if vector is not None and any(spec.fixed for *_, spec in issues):
        result["vector"] = {"register_bits": vector.register_bits, "element_bits": vector.element_bits,
                            "active": vector.active, "group": str(vector.group)}
    return result
