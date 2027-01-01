"""Derive rectangular host transfers from typed instruction cases and bound local memories."""

from __future__ import annotations

from ..formulas import Formula, all_of, any_of, negate
from ..programming import Memory, Step
from .access import WindowCopies
from .operands import InstructionCase, Value
from .projections import consistent, direct_field
from .rocc import Form, Instruction, SourceRegisters
from .rocc_binding import Fields, RoCCBinding


def _guard(terms: list[Formula]) -> Formula:
    if not terms:
        raise ValueError("expected at least one guard")
    return terms[0] if len(terms) == 1 else all_of(*terms)


def _ordinary_mode(cases: list[InstructionCase], config: Form, scope: str) -> Formula:
    """Select the unique unbanked mode shared by all ordinary stores."""
    common = [test for test in cases[0].tests if test[0][:2] == ["last", config.name]
              and all(test in case.tests for case in cases)]
    required = [(["this", expr[2]], truth) for expr, truth in common if len(expr) == 3]
    if len(required) != len(common) or config.bank:
        raise ValueError("expected a direct unbanked store selector")
    tests = consistent((case.tests for case in config.cases if not case.writes
                  and all(test in case.tests for test in required)), "ordinary store mode")
    fields = Fields(config.registers, scope=f"{scope}.{config.name}")
    terms = []
    for expr, truth in tests:
        field = getattr(fields, direct_field(expr))
        terms.append(field if truth else field == 0)
    return _guard(terms)


def _row_layout(registers: SourceRegisters, name: str, cols: str, *, width: Formula,
                prefix_format: str | None, zero_is_period: bool) -> tuple[Formula, Formula, Formula]:
    """The last block uses the selected output format. Earlier blocks use the prefix format."""
    fields = Fields(registers)
    rows, columns = fields[name], fields[cols]
    valid = columns > 0
    if zero_is_period:
        bits = rows.origin.encoding.width if rows.origin else None
        if type(bits) is not int or not 1 <= bits <= 64:
            raise ValueError("expected an explicit row counter width")
        period = 1 << bits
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
    if not isinstance(step.instruction, Instruction) or step.form is None:
        raise ValueError("row store requires a register payload")
    form = step.instruction.payload(step.form)
    cases = [c for c in form.cases if c.result.op != "pool"]
    if not cases or not step.controls or any(v != 1 for v in step.controls.values()):
        raise ValueError("expected positive raw readout flags and ordinary store cases")
    formats = {memory.name: memory.format for memory in memories}
    lanes = {memory.name: memory.row_elements for memory in memories}
    guards = Fields(form.registers)
    full = _guard([getattr(guards, key) for key in step.controls])
    sources = []
    outputs: dict[bool, list[str]] = {True: [], False: []}
    for case in cases:
        result = case.result
        source, = result.tiles
        dest = result.destination
        if (result.op not in ("move", "rescale") or dest.memory != "host"
                or dest.transposed is not False or source.transposed is not False or source.stride is not None
                or not isinstance(dest.stride, Value) or dest.stride.node[:2] != ["last", config.name]
                or source.memory not in lanes or source.block_stride != lanes[source.memory]):
            raise ValueError("expected a rectangular local-to-host store with matching block stride")
        sources.append((direct_field(source.at), direct_field(source.rows), direct_field(source.columns), source.block_stride))
        tests = {expr[1]: truth for expr, truth in case.tests if expr[0] == "this"}
        if not step.controls.keys() <= tests.keys():
            raise ValueError("store case does not resolve every raw readout flag")
        is_raw = all(tests[key] for key in step.controls)
        outputs[is_raw].append(dest.format or formats[source.memory])
    _, height, cols, _ = consistent(sources, "store geometry")
    raw = consistent(outputs[True], "raw output format")
    narrow = consistent(outputs[False], "alternate output format")
    if prefix_format and prefix_format not in formats.values():
        raise ValueError("unknown prefix format")
    plain = _ordinary_mode(cases, config, config_command)
    valid, rows, size = _row_layout(form.registers, height, cols, width=width,
                                    prefix_format=prefix_format, zero_is_period=zero_is_period)
    binding.command(command, requires=plain)
    binding.write_rows(command, when=plain, requires=valid, rows=rows, row_bytes=size,
                       formats=((full, raw), (None, narrow)))


def bind_banked_load(binding: RoCCBinding, form: Form, *, config: Form, repeat: str, width: Formula, address_bits: Formula, broadcast_zero_stride: bool,
                     copy_fields: tuple[str, ...], selector: str, window: WindowCopies | None) -> None:
    """Derive the row count, repeat limit and copy exclusions from the load cases."""
    if not config.bank:
        raise ValueError("expected a banked configuration")
    limits = []
    for case in config.cases:
        limits.append(consistent((expr[2] for expr, truth in case.tests
                            if truth and expr[:2] == ["<=", ["this", repeat]]), "repeat bound"))
    writes = [case.result.destination for case in form.cases]
    row_count = consistent((direct_field(dest.rows) for dest in writes), "transfer rows")
    accumulate = consistent((direct_field(dest.accumulate) for dest in writes if dest.accumulate is not False),
                      "accumulation flag")
    for case, target in zip(form.cases, writes, strict=True):
        if (["this", selector], target.accumulate is not False) not in case.tests:
            raise ValueError("load accumulation does not follow the selected memory")
    bank = Fields(config.registers, scope="{bank}")
    dest = Fields(form.registers)
    # Local replication follows the host read. Its layout affects copies, not the request width.
    extent = getattr(dest, row_count) <= width
    count = getattr(bank, repeat)
    plain = count <= consistent(limits, "repeat bound") if window is None else count <= 1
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
