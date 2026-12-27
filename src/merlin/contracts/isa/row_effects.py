"""Derive rectangular host transfers from typed instruction cases and bound local memories."""

from .rocc_binding import Fields
from merlin.contracts.formulas import Formula, all_of, negate


def _one(items, what):
    items = list(items)
    if not items or any(item != items[0] for item in items[1:]):
        raise ValueError(f"expected one consistent {what}")
    return items[0]


def _direct(reference):
    match reference:
        case ["this", str(name)]:
            return name
    raise ValueError(f"expected a direct operand, got {reference}")


def _guard(terms):
    if not terms:
        raise ValueError("expected at least one guard")
    return terms[0] if len(terms) == 1 else all_of(*terms)


def _ordinary_mode(cases, config, scope):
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


def _row_layout(registers, source, *, width, prefix_format, zero_is_period):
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
        period = 1 << field.width
        rows = (rows + (period - 1)) % period + 1
    else:
        valid = all_of(rows > 0, valid)
    width_bytes = Formula.symbol("element_bytes")
    if prefix_format is None:
        return valid, rows, columns * width_bytes
    prefix = (columns - 1) // width * width * Formula.symbol(f"bytes.{prefix_format}")
    tail = (columns - 1) % width + 1
    return valid, rows, prefix + tail * width_bytes


def bind_row_store(binding, command, step, *, config, config_command, memories, width,
                   prefix_format=None, zero_is_period=False):
    """Check that the raw readout controls partition every plain write into two formats."""
    form, = (f for f in step.instruction.payloads if f.name == step.form)
    cases = [c for c in form.behavior["cases"] if c["op"] != "pool"]
    if not cases or not step.controls or any(v != 1 for v in step.controls.values()):
        raise ValueError("expected positive raw readout flags and ordinary store cases")
    formats = {memory.name: memory.format for memory in memories}
    lanes = {memory.name: memory.row_elements for memory in memories}
    guards = Fields(form.registers)
    full = _guard([getattr(guards, key) for key in step.controls])
    sources = []
    outputs = {True: [], False: []}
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
        raw = all(tests[key] for key in step.controls)
        outputs[raw].append(dest["format"] or formats[source["memory"]])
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


def bind_banked_load(binding, form, *, config, repeat, width, address_bits, broadcast_zero_stride,
                     copy_fields, selector):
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
    bank = Fields.bank(config.registers)
    dest = Fields(form.registers)
    binding.transfer(
        form.name,
        requires=all_of(getattr(bank, repeat) <= _one(limits, "repeat bound"), getattr(dest, row_count) <= width),
        address_bits=address_bits,
        broadcast_zero_stride=broadcast_zero_stride,
        copy_when=all_of(negate(getattr(dest, selector)), negate(getattr(dest, accumulate))),
        copy_fields=tuple(getattr(bank, field) for field in copy_fields),
    )
