"""Generate short physical handoffs for declared register feedback paths."""

from collections import defaultdict
from collections.abc import Mapping

import numpy as np

from merlin.common.digest import canonical_sha256
from merlin.compiler.semantic.register_storage import register_assignment
from merlin.contracts.hardware.lanes import VectorMode
from merlin.contracts.isa.encoding import encode
from merlin.contracts.kernels import Kernel, kernels
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.tools.cca.register_trace import reconcile_registers
from merlin.verification.lane_registers import LaneRegisters, LaneUpdate
from merlin.verification.vector_registers import VectorRegisters, VectorUpdate

from .indexed import evaluate
from .vectors import _set, slice_setter


def _replay(design: Design, pair: tuple[Kernel, Kernel], placement: Record, mode: VectorMode | None) -> Record:
    tensor = pair[0].equation.output.tensor
    width, = tensor.shape
    dtype = np.dtype(tensor.dtype)
    unsigned = np.dtype(f"uint{8 * dtype.itemsize}")
    offsets = {row["site"]: row["offset"] for row in placement["placements"]}
    values = {k: ((np.arange(width) * n + b) % 23 - 11).astype(dtype)
              for k, n, b in (("x", 5, 3), ("y", 7, 18), ("t", 3, 5))}
    raw = {k: v.view(unsigned).tolist() for k, v in values.items()}
    setup = None
    cpu: VectorRegisters | LaneRegisters
    if mode is None:
        bank = placement["bindings"][0]["file"].split(":", 1)[1]
        cpu = LaneRegisters(design, {(bank, offsets[k]): tuple(v) for k, v in raw.items()})
    else:
        cpu = VectorRegisters(design, register_bits=mode.register_bits)
        try:
            setter = slice_setter(cpu, mode)
        except ValueError as error:
            return {"status": "blocked", "reason": str(error)}
        setup = _set(cpu, setter, cpu.control.encode(mode.element_bits, mode.group), width)
        for k, index in offsets.items():
            size = len(cpu.vectors.read(index, mode))
            data = raw.get(k, [])
            cpu.vectors.write(index, mode, data + [41] * (size - len(data)))

    trace: list[LaneUpdate | VectorUpdate] = []
    words = []
    for kernel, issue in zip(pair, placement["bindings"], strict=True):
        word = encode(cpu.modes, issue["instruction"], issue["fields"])
        words.append(hex(word))
        if isinstance(cpu, VectorRegisters):
            update = cpu.step(word)
            if not isinstance(update, VectorUpdate) or update.values[width:] != update.before[width:]:
                raise ValueError("unexpected register update or clobbered tail")
            trace.append(update)
        else:
            trace.append(cpu.step(word, (1 << width) - 1))
        result = evaluate(kernel.equation, tuple(values[k] for k in issue["sources"]))
        if result.view(unsigned).tolist() != list(trace[-1].values[:width]):
            raise ValueError(f"{kernel.name}: decoded register handoff differs from the indexed equation")
        values[issue["site"]] = result
    witness = reconcile_registers(placement, trace)
    return {"assignment_sha256": canonical_sha256(placement),
            "status": "checked_cpu", "words": words, "setup": setup, "handoffs": witness["handoffs"],
            "case_sha256": canonical_sha256({"inputs": raw, "registers": placement, "words": words,
                                             "results": [list(step.values) for step in trace]})}


def qualify_chains(design: Design, modes: Mapping[str, VectorMode]) -> Record:
    """One adjacent pair per producer, rotating among compatible binary mappings."""
    flow = design.software.get("dataflow", {})
    bindings = {k.name: k for k in kernels(design) if k.registers}
    reports: Record = {}
    for engine, names in flow.get("engines", {}).items():
        if [engine, engine] not in flow["edges"]:
            continue
        groups: dict[tuple[str, int], list[Kernel]] = defaultdict(list)
        for name in names:
            if name not in bindings:
                continue
            k = bindings[name]
            out = k.equation.output.tensor
            if (len(k.inputs) == 2 and len(out.shape) == 1 and out.shape[0] <= 4096
                    and k.equation.numerical_policy in {"wrap", "fp32_rne"}
                    and all((t.dtype, t.shape) == (out.dtype, out.shape) for t in k.equation.inputs)):
                groups[out.dtype, out.shape[0]].append(k)
        for group in groups.values():
            for first, second in zip(group, group[1:] + group[:1], strict=True):
                key = f"{engine}/{first.name}/{second.name}"
                stages = [{"site": "p", "mapping": first.name, "inputs": ["x", "y"]},
                          {"site": "q", "mapping": second.name, "inputs": ["p", "t"]}]
                try:
                    plan = register_assignment(design, stages, (engine, engine), bindings, ["q"], modes.get(engine))
                except ValueError as error:
                    reports[key] = {"status": "blocked", "reason": str(error)}
                    continue
                reports[key] = _replay(design, (first, second), plan, modes.get(engine))
    if reports:
        identity = design.sha256
        for report in reports.values():
            report["design_sha256"] = identity
    return reports
