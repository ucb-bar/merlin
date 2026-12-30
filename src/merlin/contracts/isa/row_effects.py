"""Derive rectangular host transfers from typed instruction cases and bound local memories."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

from ..formulas import Formula, all_of, any_of, negate
from ..programming import Memory, SoftwareTarget, Step
from ..views import Record
from .access import WindowCopies
from .rocc import Form, Instruction, InstructionCatalog, SourceRegisters
from .rocc_binding import Fields, RoCCBinding

T = TypeVar("T")


def _one(values: Iterable[T], what: str) -> T:
    items = list(values)
    if not items or any(item != items[0] for item in items[1:]):
        raise ValueError(f"expected one consistent {what}")
    return items[0]


def _direct(reference: object) -> str:
    match reference:
        case ["this", str(name)]:
            return name
    raise ValueError(f"expected a direct operand, got {reference}")


def _guard(terms: list[Formula]) -> Formula:
    if not terms:
        raise ValueError("expected at least one guard")
    return terms[0] if len(terms) == 1 else all_of(*terms)


def _ordinary_mode(cases: list[Record], config: Form, scope: str) -> Formula:
    """Select the unique unbanked mode shared by all ordinary stores."""
    common = [test for test in cases[0]["when"] if test[0][:2] == ["last", config.name]
              and all(test in case["when"] for case in cases)]
    required = [[["this", expr[2]], truth] for expr, truth in common if len(expr) == 3]
    if len(required) != len(common) or config.behavior.get("bank"):
        raise ValueError("expected a direct unbanked store selector")
    tests = _one((case["when"] for case in config.behavior["cases"] if case["op"] == "config"
                  and all(test in case["when"] for test in required)), "ordinary store mode")
    fields = Fields(config.registers, scope=f"{scope}.{config.name}")
    terms = []
    for expr, truth in tests:
        field = getattr(fields, _direct(expr))
        terms.append(field if truth else field == 0)
    return _guard(terms)


def _row_layout(registers: SourceRegisters, source: Record, *, width: Formula, prefix_format: str | None,
                zero_is_period: bool) -> tuple[Formula, Formula, Formula]:
    """The last block uses the selected output format. Earlier blocks use the prefix format."""
    name = _direct(source["rows"])
    field = _one((f for layout in (registers.rs1, registers.rs2) for f in layout or () if f.name == name),
                 "encoded row counter")
    if zero_is_period and (type(field.width) is not int or not 1 <= field.width <= 64):
        raise ValueError("expected an explicit row counter width")
    fields = Fields(registers)
    rows = getattr(fields, name)
    columns = getattr(fields, _direct(source["columns"]))
    valid = columns > 0
    if zero_is_period:
        period = 1 << field.bit_width
        rows = (rows + (period - 1)) % period + 1
    else:
        valid = all_of(rows > 0, valid)
    width_bytes = Formula.symbol("element_bytes")
    if prefix_format is None:
        return valid, rows, columns * width_bytes
    prefix = (columns - 1) // width * width * Formula.symbol(f"bytes.{prefix_format}")
    tail = (columns - 1) % width + 1
    return valid, rows, prefix + tail * width_bytes


def bind_row_store(binding: RoCCBinding, command: str, step: Step, *, config: Form, config_command: str, memories: tuple[Memory, ...], width: Formula,
                   prefix_format: str | None = None, zero_is_period: bool = False) -> None:
    """Check that the raw readout controls partition every plain write into two formats."""
    if not isinstance(step.instruction, Instruction):
        raise ValueError("row store requires a register payload")
    form, = (f for f in step.instruction.payloads if f.name == step.form)
    cases = [c for c in form.behavior["cases"] if c["op"] != "pool"]
    if not cases or not step.controls or any(v != 1 for v in step.controls.values()):
        raise ValueError("expected positive raw readout flags and ordinary store cases")
    formats = {memory.name: memory.format for memory in memories}
    lanes = {memory.name: memory.row_elements for memory in memories}
    guards = Fields(form.registers)
    full = _guard([getattr(guards, key) for key in step.controls])
    sources = []
    outputs: dict[bool, list[str]] = {True: [], False: []}
    for case in cases:
        source, = (item for item in case["reads"] if isinstance(item, dict))
        dest, = case["writes"]
        if (case["op"] not in ("move", "rescale") or dest["memory"] != "host"
                or dest["transposed"] or source["transposed"] or source["stride"] is not None
                or not isinstance(dest["stride"], list) or dest["stride"][:2] != ["last", config.name]
                or source["memory"] not in lanes or source["block_stride"] != lanes[source["memory"]]):
            raise ValueError("expected a rectangular local-to-host store with matching block stride")
        sources.append({key: source[key] for key in ("at", "rows", "columns", "block_stride")})
        tests = {expr[1]: truth for expr, truth in case["when"] if expr[0] == "this"}
        if not step.controls.keys() <= tests.keys():
            raise ValueError("store case does not resolve every raw readout flag")
        is_raw = all(tests[key] for key in step.controls)
        outputs[is_raw].append(dest["format"] or formats[source["memory"]])
    layout = _one(sources, "store geometry")
    raw = _one(outputs[True], "raw output format")
    narrow = _one(outputs[False], "alternate output format")
    if prefix_format and prefix_format not in formats.values():
        raise ValueError("unknown prefix format")
    plain = _ordinary_mode(cases, config, config_command)
    valid, rows, size = _row_layout(form.registers, layout, width=width,
                                    prefix_format=prefix_format, zero_is_period=zero_is_period)
    binding.command(command, requires=plain)
    binding.write_rows(command, when=plain, requires=valid, rows=rows, row_bytes=size,
                       formats=((full, raw), (None, narrow)))


def bind_banked_load(binding: RoCCBinding, form: Form, *, config: Form, repeat: str, width: Formula, address_bits: Formula, broadcast_zero_stride: bool,
                     copy_fields: tuple[str, ...], selector: str, window: WindowCopies | None) -> None:
    """Derive the row count, repeat limit and copy exclusions from the load cases."""
    if not config.behavior.get("bank"):
        raise ValueError("expected a banked configuration")
    limits = []
    for case in config.behavior["cases"]:
        limits.append(_one((expr[2] for expr, truth in case["when"]
                            if truth and expr[:2] == ["<=", ["this", repeat]]), "repeat bound"))
    writes = [dest for case in form.behavior["cases"] for dest in case["writes"]]
    row_count = _one((_direct(dest["rows"]) for dest in writes), "transfer rows")
    accumulate = _one((_direct(dest["accumulate"]) for dest in writes if dest["accumulate"] is not False),
                      "accumulation flag")
    for case in form.behavior["cases"]:
        writes_prior = case["writes"][0]["accumulate"] is not False
        if [["this", selector], writes_prior] not in case["when"]:
            raise ValueError("load accumulation does not follow the selected memory")
    bank = Fields.bank(config.registers)
    dest = Fields(form.registers)
    # Local replication follows the host read. Its layout affects copies, not the request width.
    extent = getattr(dest, row_count) <= width
    count = getattr(bank, repeat)
    plain = count <= _one(limits, "repeat bound") if window is None else count <= 1
    allowed = plain if window is None else any_of(plain, negate(getattr(dest, selector)))
    binding.transfer(
        form.name,
        host_requires=extent,
        requires=all_of(allowed, extent),
        window=(window, count) if window is not None else None,
        address_bits=address_bits,
        broadcast_zero_stride=broadcast_zero_stride,
        accumulate_when=all_of(getattr(dest, selector), getattr(dest, accumulate)),
        copy_when=all_of(plain, negate(getattr(dest, selector)), negate(getattr(dest, accumulate))),
        copy_fields=tuple(getattr(bank, field) for field in copy_fields),
    )


def banked_rows(binding: RoCCBinding, software: SoftwareTarget, *, config: str, config_command: str,
                load: str, store: str, load_mode: str, store_mode: str, selector: str, width: Formula,
                address_bits: Formula, broadcast_zero_stride: bool, copy_fields: tuple[str, ...],
                zero_is_period: bool, window: WindowCopies | None = None) -> None:
    """Bind a single array's load contexts and raw readout to its ISA cases."""
    isa = software.isa
    if not isinstance(isa, InstructionCatalog) or len(software.dot) != 1:
        raise ValueError("banked rows require one array and a host-issued ISA")
    unit, = software.dot
    if unit.readout is None or not isinstance(unit.operands.A, Memory):
        raise ValueError("row transfer requires a memory-backed operand")
    forms = {form.name: form for form in isa[config].payloads}
    ingress, = isa[load].payloads
    bind_banked_load(
        binding, ingress, config=forms[load_mode], repeat=software.programming["row_transfer"]["repeat"],
        width=width, address_bits=address_bits, broadcast_zero_stride=broadcast_zero_stride,
        selector=selector, copy_fields=copy_fields, window=window,
    )
    bind_row_store(
        binding, store, unit.readout, config=forms[store_mode], config_command=config_command,
        memories=software.memories, width=width, prefix_format=unit.operands.A.format, zero_is_period=zero_is_period,
    )
