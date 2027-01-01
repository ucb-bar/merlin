"""Bounded, encoded configuration and predication witnesses for scalable engines."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256
from merlin.contracts.hardware.lanes import VectorMode
from merlin.contracts.hardware.strips import IllegalMode
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.policy import require_form
from merlin.contracts.isa.vector_ops import (
    FloatOp,
    Fold,
    MapLanes,
    SetLength,
    VectorBinding,
    vector_engine,
)
from merlin.contracts.model import Design
from merlin.contracts.numerics.arithmetic import ScalarEvaluator
from merlin.contracts.numerics.words import Extend, Saturating, WordOp
from merlin.contracts.views import Record
from merlin.verification.vector_memory import MemoryWindow, TransferUpdate
from merlin.verification.vector_registers import (
    LengthUpdate,
    VectorRegisters,
    VectorUpdate,
)

if TYPE_CHECKING:
    from .indexed import Array


@lru_cache(maxsize=128)
def _reference(op: WordOp | Extend | Saturating, bits: int) -> ScalarEvaluator:
    return ScalarEvaluator(op.equation(bits))


def _modes(cpu: VectorRegisters) -> Iterator[VectorMode]:
    bits = cpu.control.minimum_bits
    while bits <= cpu.control.maximum_bits:
        for group in cpu.control.groups:
            try:
                yield cpu.mode(bits, group)
            except IllegalMode:
                continue
        bits *= 2


def _setter(cpu: VectorRegisters, preferred: str, raw: int, length: int) -> str:
    """An inline configuration can represent only part of the request and mode space."""
    def supports(name: str) -> bool:
        binding = cpu.bindings[name]
        rule = binding.rule
        assert isinstance(rule, SetLength)
        return all(field in binding.ports.sources or binding.fields[field].accepts(value, xlen=cpu.xlen)
                   for field, value in ((rule.request, length), (rule.mode, raw)))

    if supports(preferred):
        return preferred
    for other in _setters(cpu):
        if supports(other):
            return other
    raise ValueError(f"no legal configuration for requested length {length} and mode {raw:#x}")


def _set(cpu: VectorRegisters, name: str, raw: int, length: int) -> Record:
    binding = cpu.bindings[name]
    rule = binding.rule
    assert isinstance(rule, SetLength)
    fields = binding.ports.allocate(binding.fields, xlen=cpu.xlen)
    destination = fields[binding.ports.destination]
    cpu.scalars.clear()
    for field, value in ((rule.request, length), (rule.mode, raw)):
        if field in binding.ports.sources:
            cpu.scalars[fields[field]] = value
        else:
            fields[field] = value
    before = [[k, v] for k, v in cpu.scalars.items()]
    word = encode(cpu.modes, name, fields)
    outcome = cpu.step(word)
    if (not isinstance(outcome, LengthUpdate) or outcome.instruction != name
            or cpu.scalars[destination] != outcome.length or cpu.start != 0):
        raise ValueError("configuration writeback disagrees with the selected mode")
    return {"instruction": name, "word": hex(word), "fields": fields, "scalars": before,
            "mode": hex(outcome.encoded), "length": outcome.length, "illegal": outcome.mode is None}


def _configurations(cpu: VectorRegisters, name: str) -> list[Record]:
    cases = []
    for mode in _modes(cpu):
        for tail, masked in ((False, False), (True, True), (True, False), (False, True)):
            raw = cpu.control.encode(mode.element_bits, mode.group, tails=tail, masked=masked)
            length = min(mode.capacity, 3) if tail else 0
            case = _set(cpu, name, raw, length)
            if case["illegal"] or case["mode"] != hex(raw) or case["length"] != length:
                raise ValueError("legal vector mode failed to round trip")
            cases.append(case)
    field = cpu.control.group
    reserved = 1 << (field.offset + field.bit_width - 1)
    bad = _set(cpu, name, reserved, 1)
    if not bad["illegal"] or bad["length"] or bad["mode"] != hex(1 << (cpu.xlen - 1)):
        raise ValueError("reserved group code must set the illegal-mode flag and clear length")
    return [*cases, bad]


def _allocate(binding: VectorBinding, dest: VectorMode, source: VectorMode, mask: int | None) -> dict[str, int]:
    return binding.ports.allocate(binding.fields, xlen=dest.register_bits, reserve=mask, alias=dest == source,
                                  destination_size=dest.group.numerator, source_size=source.group.numerator,
                                  registers=dest.engine.registers)


def _apply(cpu: VectorRegisters, config: str, name: str, mode: VectorMode, source: VectorMode,
           fields: dict[str, int], *, masked: bool, length: int | None = None,
           operands: tuple[Array, ...] | None = None) -> Record:
    binding = cpu.bindings[name]
    rule = binding.rule
    assert isinstance(rule, MapLanes)
    op, bits = rule.operation, mode.element_bits
    if length is None:
        length = max(1, mode.capacity - int(masked))
    raw = cpu.control.encode(bits, mode.group, tails=masked, masked=masked)
    setup = _set(cpu, _setter(cpu, config, raw, length), raw, length)
    if setup["illegal"] or setup["length"] != length:
        raise ValueError("cannot establish vector mode for probe")
    if masked:
        predicate = cpu.mode(cpu.control.minimum_bits)
        pattern = int.from_bytes(bytes([0x95]) * (predicate.element_bits // 8), "little")
        cpu.vectors.write(cpu.control.mask_register, predicate, [pattern] * predicate.capacity)
    # Seed the destination first. For an in-place operation the source supplies its prior value.
    dst = fields[binding.ports.destination]
    width = max(mode.capacity, cpu.register_bits // bits)
    cpu.vectors.write(dst, mode, [17] * width)
    inputs = []
    for i, key in enumerate(binding.ports.sources):
        sign = 1 << (source.element_bits - 1)
        boundary = [sign - 1, 0, sign, 2 * sign - 1, 1, source.element_bits, sign + 1]
        if isinstance(op, FloatOp):
            import struct

            fmt = "<f" if bits == 32 else "<d"
            boundary = [int.from_bytes(struct.pack(fmt, f), "little") for f in (1.5, -2., 3., 0.25, -1.25)]
            cpu.rounding = 0
        width = max(source.capacity, cpu.register_bits // source.element_bits)
        values = [boundary[(j + 2 * i) % len(boundary)] for j in range(width)]
        if operands is not None:
            values[:length] = operands[i].view(f"uint{source.element_bits}").tolist()
        cpu.vectors.write(fields[key], source, values)
        inputs.append(values)
    cpu.clear_saturation(completed=True)
    word = encode(cpu.modes, name, {**fields, rule.bypass: int(not masked)})
    result = cpu.step(word)
    if not isinstance(result, VectorUpdate) or result.instruction != name:
        raise ValueError("unexpected instruction during vector replay")
    active = sum(1 << j for j in range(length) if not masked or 0x95 >> (j % 8) & 1)
    if isinstance(op, Fold):
        if result.activity.active != 1:
            raise ValueError("reduction must write exactly one element")
    elif active != result.activity.active or (masked and result.activity.preserved):
        raise ValueError("mask or tail policy disagrees with the lane partition")
    if isinstance(op, FloatOp):
        import struct

        if result.exceptions:
            raise ValueError("exact floating sample raised an exception")
        fmt = "<f" if bits == 32 else "<d"
        for i in range(length):
            if active >> i & 1:
                a, b = (struct.unpack(fmt, x[i].to_bytes(bits // 8, "little"))[0] for x in inputs)
                expected = {FloatOp.ADD: a + b, FloatOp.SUB: a - b, FloatOp.MUL: a * b}[op]
                if int.from_bytes(struct.pack(fmt, expected), "little") != result.values[i]:
                    raise ValueError("floating lane differs from the exact dyadic sample")
    elif isinstance(op, Fold):
        if bits <= 32:
            combine = _reference(op.operation, bits)
            total = inputs[1][0]
            for i in range(length):
                if active >> i & 1:
                    total = combine(total, inputs[0][i])
            if result.values[0] != total:
                raise ValueError("reduction differs from scalar fold")
    elif bits <= 32:
        reference = _reference(op, bits)
        for i in range(length):
            if active >> i & 1 and result.values[i] != reference(*(x[i] for x in inputs)):
                raise ValueError(f"lane {i} differs from traced scalar arithmetic")
    return {"word": hex(word), "setup": setup, "element_bits": bits, "group": str(mode.group),
            "predicate_byte": 0x95 if masked else None, "inputs": inputs, "before": list(result.before),
            "values": list(result.values), "active": hex(active), "agnostic": hex(result.activity.agnostic),
            "written": hex(result.activity.active), "clipped": hex(result.clipped),
            "scalar_checked": bits <= 32 or isinstance(op, FloatOp), "exceptions": result.exceptions,
            "rounding": cpu.rounding if isinstance(op, FloatOp) else None}


def _arithmetic(cpu: VectorRegisters, config: str, name: str, omitted: list[Record]) -> list[Record]:
    binding = cpu.bindings[name]
    assert isinstance(binding.rule, MapLanes)
    op = binding.rule.operation
    cases = []
    for mode in _modes(cpu):
        source = mode
        if isinstance(op, FloatOp) and mode.element_bits not in (32, 64):
            continue
        if isinstance(op, Extend):
            try:
                source = cpu.mode(mode.element_bits // op.factor, mode.group / op.factor)
            except IllegalMode:
                continue
        for masked in (False, True):
            try:
                if not binding.fields[binding.rule.bypass].accepts(int(not masked), xlen=cpu.xlen):
                    raise ValueError("mask choice is outside the encoded field domain")
                fields = _allocate(binding, mode, source, cpu.control.mask_register if masked else None)
            except ValueError as error:
                omitted.append({"element_bits": mode.element_bits, "group": str(mode.group),
                                "masked": masked, "reason": str(error)})
                continue
            cases.append(_apply(cpu, config, name, mode, source, fields, masked=masked))
    if not cases:
        raise ValueError("no compatible element widths for the operation")
    return cases


def _transfers(cpu: VectorRegisters, config: str, name: str) -> list[Record]:
    """Compare planar register values with interleaved bytes, including masked gaps."""
    binding = cpu.transfers[name]
    rule = binding.rule
    element = rule.element_bits
    size = element // 8
    control = cpu.control
    data = cpu.mode(element)
    fields = binding.fields
    counts = fields[rule.segments_minus_one].domain(xlen=cpu.xlen)
    base = 64
    cases = []
    for count in range(1, rule.max_registers + 1):
        if count - 1 not in counts:
            continue
        registers = fields[binding.registers].domain(xlen=cpu.xlen)
        reg = next((i for i in range(cpu.engine.registers - count + 1)
                    if i in registers and control.mask_register not in range(i, i + count)), None)
        if reg is None:
            continue
        for masked in (False, True):
            length = max(1, data.capacity - int(masked))
            if rule.ordered_index:
                length = min(length, 1 + ((1 << element) - 1) // (count * size))
            raw = control.encode(element)
            setup = _set(cpu, _setter(cpu, config, raw, length), raw, length)
            cpu.scalars[1] = base
            cpu.vectors.write(control.mask_register, data, [0x55 * ((1 << element) - 1) // 255] * data.capacity)
            args = {binding.registers: reg, binding.base: 1, rule.segments_minus_one: count - 1,
                    rule.bypass: int(not masked)}
            pitch = count + int(rule.byte_stride is not None)
            if rule.byte_stride:
                args[rule.byte_stride] = 2
                cpu.scalars[2] = pitch * size
            if rule.ordered_index:
                idx = next((i for i in fields[rule.ordered_index].domain(xlen=cpu.xlen)
                            if i != control.mask_register and i not in range(reg, reg + count)), None)
                if idx is None:
                    raise ValueError("no disjoint index register available")
                args[rule.ordered_index] = idx
                cpu.vectors.write(idx, data, [max(0, length - 1 - i) * count * size for i in range(data.capacity)])
            word = encode(cpu.modes, name, args)
            initial = bytearray((37 * i + 3) % 256 for i in range(data.capacity * pitch * size))
            window = MemoryWindow(base, initial.copy())
            matrix = []
            for j in range(count):
                row = [(17 * i + 7 * j) % (1 << element) for i in range(data.capacity)]
                cpu.vectors.write(reg + j, data, row)
                matrix.append(row)
            outcome = cpu.step(word, memory=window)
            if not isinstance(outcome, TransferUpdate) or outcome.fault or outcome.instruction != name:
                raise ValueError("expected a complete vector transfer")
            expected = initial.copy()
            for record in range(data.capacity * count):
                i, j = divmod(record, count)
                if i >= length or (masked and i % 2):
                    continue
                row_index = length - 1 - i if rule.ordered_index else i
                offset = (row_index * pitch + j) * size
                span = slice(offset, offset + size)
                if binding.store:
                    expected[span] = matrix[j][i].to_bytes(size, rule.byteorder)
                else:
                    matrix[j][i] = int.from_bytes(initial[span], rule.byteorder)
            if (expected != window.data or any(cpu.vectors.read(reg + j, data) != tuple(row)
                                               for j, row in enumerate(matrix))):
                raise ValueError("vector memory and planar element reference disagree")
            cases.append({"setup": setup, "word": hex(word), "fields": args, "address": base,
                          "active": hex(outcome.activity.active), "accesses": len(outcome.accesses),
                          "bytes": size * len(outcome.accesses), "registers": matrix,
                          "memory_sha256": canonical_sha256(list(expected))})
            if rule.byte_stride:
                cases[-1]["stride_bytes"] = pitch * size
    if not cases:
        raise ValueError("no disjoint vector memory witness")
    return cases


def _setters(cpu: VectorRegisters) -> list[str]:
    setters = [k for k, v in cpu.bindings.items() if isinstance(v.rule, SetLength) and k not in cpu.rules]
    # Prefer a register AVL so that a large group cannot overflow an inline count.
    setters.sort(key=lambda key: len(cpu.bindings[key].ports.sources), reverse=True)
    candidates = []
    for name in setters:
        binding = cpu.bindings[name]
        try:
            binding.ports.allocate(binding.fields, xlen=cpu.xlen)
        except ValueError:
            continue
        candidates.append(name)
    return candidates


def slice_setter(cpu: VectorRegisters, mode: VectorMode) -> str:
    """Check setup separately so an unavailable mode cannot conceal a replay failure."""
    setters = _setters(cpu)
    if cpu.engine != mode.engine or not setters or mode.active is None:
        raise ValueError("expected the same vector engine and an available length setter")
    if mode.register_bits > 4096:
        raise ValueError("vector slice exceeds the replay budget")
    return _setter(cpu, setters[0], cpu.control.encode(mode.element_bits, mode.group), mode.active)


def selected_slice(design: Design, mode: VectorMode, mapping: str, *,
                   operands: tuple[Array, ...] | None = None) -> Record:
    """Configure the selected width, grouping and length, then check the indexed equation."""
    import numpy as np

    from merlin.contracts.kernels import kernels

    from .indexed import evaluate

    kernel = next((k for k in kernels(design) if k.name == mapping and k.registers), None)
    if not kernel or mode.active is None:
        raise ValueError("expected a register equation and a selected active length")
    cpu = VectorRegisters(design, register_bits=mode.register_bits)
    name = kernel.instruction
    try:
        setter = slice_setter(cpu, mode)
        require_form(cpu.rules, name)
    except ValueError as error:
        return {"status": "blocked", "reason": str(error)}
    binding = cpu.bindings.get(name)
    if not binding or not isinstance(binding.rule, MapLanes):
        raise ValueError(f"{name}: expected a vector arithmetic form")
    result = kernel.equation.output.tensor
    bits = mode.element_bits
    if result.dtype != f"int{bits}" or result.shape != (mode.active,):
        raise ValueError(f"{mapping}: selected mode differs from the equation")
    if operands is not None and (len(operands) != len(binding.ports.sources) or any(
            x.shape != result.shape or x.dtype != result.dtype for x in operands)):
        raise ValueError("sample operands disagree with active lane types or shape")
    fields = _allocate(binding, mode, mode, None)
    case = _apply(cpu, setter, name, mode, mode, fields, masked=False, length=mode.active, operands=operands)
    operands = tuple(np.array(x[:mode.active], dtype=f"uint{bits}").view(result.dtype) for x in case["inputs"])
    expected = evaluate(kernel.equation, operands).view(f"uint{bits}").tolist()
    if case["values"][:mode.active] != expected or case["values"][mode.active:] != case["before"][mode.active:]:
        raise ValueError(f"{mapping}: register result differs from indexed equation or changed the tail")
    return {"status": "checked_cpu", "instruction": name, "setup": case["setup"], "word": case["word"],
            "active": mode.active, "element_bits": bits, "group": str(mode.group),
            "case_sha256": canonical_sha256(case)}


def qualify_vectors(design: Design, *, register_bits: int | None = None) -> dict[str, Record]:
    """Use a synthetic width for a standalone ISA. Keep physical profile results separate."""
    modes = [m for m in design.isa["instructions"] if "vector_operation" in m or "vector_transfer" in m]
    if not modes:
        return {}
    control = vector_engine(design.software).control
    assert control is not None
    width = 2 * control.maximum_bits if register_bits is None else register_bits
    cpu = VectorRegisters(design, register_bits=width)
    setters = _setters(cpu)
    rows = {}
    for mode in modes:
        name = mode["id"]
        row: Record = {"register_bits": width, "synthetic_width": register_bits is None,
                       "device_executed": False, "fx_match": False}
        rows[name] = row
        try:
            require_form(cpu.rules, name)
            if width > 4096:
                raise ValueError("vector test generation exceeds the lane budget")
            if name in cpu.transfers:
                if not setters:
                    raise ValueError("requires an available vector length setter")
                cases = _transfers(cpu, setters[0], name)
                row["accesses"] = sum(c["accesses"] for c in cases)
            elif name not in cpu.bindings:
                raise ValueError("unavailable vector command")
            elif isinstance(cpu.bindings[name].rule, SetLength):
                cases = _configurations(cpu, name)
                row["reserved"] = cases[-1]
            elif setters:
                omitted: list[Record] = []
                cases = _arithmetic(cpu, setters[0], name, omitted)
                if omitted:
                    row["omitted"] = omitted
                row["scalar_cases"] = sum(c["scalar_checked"] for c in cases)
            else:
                raise ValueError("requires an available vector length setter")
            row.update(status="partial" if row.get("omitted") else "checked_cpu", cases=len(cases), cases_sha256=canonical_sha256(cases),
                       example=cases[0])
        except ValueError as error:
            row.update(status="blocked", reason=str(error))
    return rows
