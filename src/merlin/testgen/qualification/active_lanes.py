"""Replay the actual indexed probe inputs on a decoded register instruction."""

from __future__ import annotations

from dataclasses import replace

from merlin.common.digest import canonical_sha256
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.isa.lane_ops import RegisterPorts
from merlin.contracts.isa.vector_ops import vector_engine
from merlin.contracts.kernels import Kernel, kernels
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.verification.lane_registers import LaneRegisters

from .indexed import Array, evaluate
from .vectors import selected_slice


def check_sample(design: Design, kernel: Kernel, arrays: tuple[Array, ...]) -> Record:
    """Check one instruction on the same values used for PyTorch, export and MLIR."""
    if kernel not in kernels(design):
        raise ValueError(f"{kernel.name}: sample requires the declared instruction and tensor equation")
    name = kernel.instruction
    row = next(m for m in design.isa["instructions"] if m["id"] == name)
    if not kernel.registers:
        raise ValueError(f"{name}: expected a register equation")
    expected = evaluate(kernel.equation, arrays)
    if "vector_operation" in row:
        engine = vector_engine(design.software)
        assert engine.control is not None
        bits = expected.itemsize * 8
        required = expected.size * bits
        width = min(4096, max(2 * engine.control.maximum_bits, 1 << required.bit_length()))
        group = next((g for g in engine.control.groups if g >= 1 and width * g >= required), None)
        if group is None:
            raise ValueError("sample exceeds the maximum vector group within the replay budget")
        mode = replace(engine.mode(register_bits=width, element_bits=bits, group=group), active=expected.size)
        case = selected_slice(design, mode, kernel.name, operands=arrays)
        return dict(case, synthetic_register_bits=width, device_executed=False)

    cpu = LaneRegisters(design)
    ports = RegisterPorts.read(row)
    fields = {f["name"]: OperandField(**f) for f in row["operands"]}
    values = ports.allocate(fields, xlen=cpu.xlen)
    word = encode(cpu.modes, name, values)
    n = cpu.warp.width

    def raw(data: Array) -> tuple[int, ...]:
        if data.shape != (n,):
            raise ValueError(f"{name}: one sampled element required per thread")
        return tuple(int(x) for x in data.view(f"uint{data.itemsize * 8}"))

    bank = ports.register_file
    initial = {(bank, values[key]): raw(data) for key, data in zip(ports.sources, arrays, strict=True)}
    dst = bank, values[ports.destination]
    before = initial.setdefault(dst, (17,) * n)
    masks = [(1 << n) - 1, sum(1 << bit for bit in range(0, n, 2))]
    results = []
    for mask in masks:
        cpu.registers = dict(initial)
        update = cpu.step(word, mask)
        wanted = tuple(v if mask >> i & 1 else before[i] for i, v in enumerate(raw(expected)))
        if (update.instruction != name or update.destination != dst or update.values != wanted
                or cpu.registers != {**initial, dst: wanted}):
            raise ValueError(f"{name}: register write differs from the indexed sample")
        results.append(list(update.values))
    return {"status": "checked_cpu", "device_executed": False, "instruction": name, "fields": values,
            "word": hex(word), "masks": [hex(m) for m in masks],
            "case_sha256": canonical_sha256([[list(raw(a)) for a in arrays], results])}
