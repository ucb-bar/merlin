"""What the instructions of an ISA compute, and in which data formats.

An ISA view lists its operations in ``operations``. One operation is the use of one instruction, or of the few that
only make sense together, such as the commands that carry a loop's arguments and the one that launches it::

    "loop_matmul": {
        "kind": "matmul",                         what it computes, from computations.py
        "unit": "mesh",                           the function unit that does it
        "instructions": ["LOOP_WS_CONFIG_BOUNDS", ..., "LOOP_WS"],
        "operands": {"a": ["m", "k"], "b": ["k", "n"], "c": ["m", "n"]}, "results": ["c"],
        "storage": {"a": ["host"], "b": ["host"], "c": ["host"]},
        "axes": {"a": {"block": "k"}, "b": {"block": "k"}},
        "limits": {"SCRATCHPAD_ROWS": ["(m + n) * k / 16"]},   what it takes of the sizes in config.py
        "csr_reads": ["formats", "mesh_settings", "load_settings[0]"],   the state it depends on
        "csrs": {"mesh_settings.ws": 1},          the values that state must have
        "formats": [{"a": "mxfp8", "b": "mxfp8", "c": "bf16", "csrs": {"formats.a_format": 0, ...}}, ...]}

* The **arguments** of an operation are passed with every use: the size of each index (``m``), the address of each
  operand (``a``), its row pitch (``a.pitch``), and the addresses of the scales and codebooks of a block-scaled
  operand (``a.scales``, ``a.scales.pitch``, ``a.codebook``). ``arguments`` describes any other one.
* ``fields`` gives the instruction fields, as ``INSTRUCTION.field``. A value is an integer, or an expression over the
  arguments such as ``"n / 16"``, where ``/`` must come out even. ``csrs`` takes the same. A field that is in neither
  is an option, 0 unless a use sets it. ``sizes`` gives the indices that have one fixed size, or the size of another index.
* ``limits`` says how much a use takes of a size that the hardware is built with: rows of a memory, bytes of one
  transfer. The key is a constant of ``config.py``, which holds the number, and each amount is an expression over the
  arguments and options. An operand at an address counts up to its last row, as in ``"a + m"``. A use that takes more
  than there is cannot be lowered. A compiler asks ``refusal`` or ``largest`` while it chooses sizes.
* Some instructions find a value in a register of the scalar core. ``registers`` names an argument for the number of
  that register and says what it must hold, as in ``{"x_register": "x"}``. The program loads it.
* The state an operation needs from earlier instructions is in ``csr_reads``. So an operation depends on the last
  write of each of these registers, and needs nothing else said about ordering.
* Each row of ``formats`` is one supported combination of operand formats, with the CSR values (``csrs``) and fixed
  arguments (``fields``) that select it. ``bytes`` marks an operand whose data the operation does not interpret. A
  combination without a row does not exist in the hardware.
* ``storage`` lists the places an operand can be in: an address space, a register file, or a CSR for a scalar.
* ``axes`` says which index of an operand each axis of its block-scaled formats runs along.
* ``layout`` gives the order of an operand's elements in memory, outermost first, as in ``{"a": ["m / 2", "k", "m % 2"]}``:
  two rows of ``a`` share a byte. ``"k % 16"`` always takes 16 places, so the next row starts at a multiple of 16. A
  number repeats every element that many times. ``a.scales`` and ``a.codebook`` have layouts of their own. In host memory
  the first entry counts the rows, which are ``a.pitch`` bytes apart. An operand there without a layout has the order of
  its indices. An element takes the next power of two of bits, so one of six bits has a byte of its own. Only the entries
  of a codebook follow each other without a gap.

What it computes is a ``kind``, or ``steps``: several kinds that one instruction does in a row. The first step takes the
first operands. Each later one takes the result so far, then the next operand that no step has used. Of two results,
the last step gives the second. ``quantize`` rounds to the format of the result and saturates, after dividing by a
scale if the step takes one. A step that needs more than this is a dictionary (:mod:`.steps`)::

    "operands": {"x": ["i", "k"], "w": ["i"], "mask": ["i"], "y": ["i"]}, "results": ["y"], "steps": [
        {"kind": "leaky_relu", "attributes": {"slope": 0.1}, "result": "bent"},
        {"kind": "reduce_max", "attributes": {"axes": ["k"]}, "result": "top"},
        {"kind": "mul", "inputs": ["top", "w"], "result": "scaled"},
        {"kind": "select", "inputs": ["mask", "scaled", "top"]}]

``inputs`` names operands and values of earlier steps, and ``result`` the value of the step or a result of the operation.
``attributes`` has the names of computations.py. A value is a number, an expression over the arguments, or an operand without
indices. An axis is the name of an index, and a ``pad`` has ``{"amounts": {"i": ["low", "high"]}}``. If a step makes an axis
longer or shorter, the result has another index there, whose size follows from the step if it can.

``constants`` fixes an operand, as in relu = max(x, 0). ``init`` names the operand a contraction starts from.
``tolerance`` names an entry of ``tolerances`` in ``nums.py``: how far a result may be from the exact one. Without it a result has to be equal. ``domain`` gives the numbers of an operand for which this holds, as in
``{"x": [-256, 88]}``, where ``None`` is no limit, or those of a result before it is rounded. Outside of them the result can be
anything.

Two more names of entries in ``nums.py`` say what the hardware does with numbers, and no program can change. ``product``,
from ``products``, is how a contraction rounds each product and each partial sum, and so where its sums end. ``scale_rule``,
from ``scale_rules``, is how an operation computes the scales of a block-scaled result. An operation without one takes the
scales as an argument, and software computes them.

``optional`` lists instructions that carry arguments an operation can do without. A format row may add its own
``instructions``, ``csr_reads``, ``limits`` and ``layout``. An instruction of an operation can also set a CSR, as one that
loads codebooks and turns them on does. ``csr_writes`` gives registers that change without such a write: ``None`` for a value
the program does not know, or the name of the CSR or copy whose old value they take. A launch that goes on with the other one of
two sets of settings has ``{"settings[0]": "settings[1]", "settings[1]": "settings[0]"}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
import re

from ..numerics.data_format import BYTES
from .csr import Command, CsrFile, forms
from .effect_expression import EffectError, Expr
from .computations import COMPUTATIONS
from .steps import check, kinds as steps, tied, with_tied

_REQUIRED = {"unit", "instructions", "operands", "results", "formats"}
_OPTIONAL = {"kind", "steps", "constants", "init", "tolerance", "domain", "product", "scale_rule", "axes", "storage", "sizes",
             "arguments", "registers", "optional", "fields", "limits", "csr_reads", "csrs", "csr_writes", "layout", "note"}
_ROW = {"csrs", "csr_reads", "csr_writes", "fields", "instructions", "layout", "limits", "note"}
# What an argument can say about an operand besides its address.
_PARTS = ("pitch", "scales", "scales.pitch", "codebook")


# A search for a legal size evaluates the same few expressions many times.
_parse = lru_cache(maxsize=4096)(Expr)


class TooLarge(ValueError):
    """A size or an address is beyond an instruction field or a limit of the hardware."""


def operations(isa):
    return isa.get("operations", {})


def format_rows(operation):
    """Each supported format combination as (operand formats, the row)."""
    return [({name: row[name] for name in operation["operands"]}, row) for row in operation["formats"]]


def indices(operation):
    """The index names of an operation's operands, including those inside an expression such as ``row * stride + i``."""
    return dict.fromkeys(name for index in operation["operands"].values() for part in index
                         for name in re.findall(r"[A-Za-z_]\w*", part))


def argument_names(operation):
    """Every name the expressions of an operation may use."""
    return frozenset((*indices(operation), *operation["operands"], *operation.get("arguments", {}),
                      *operation.get("registers", {}),
                      *(f"{operand}.{part}" for operand in operation["operands"] for part in _PARTS)))


def fields(operation, row):
    """The instruction fields an operation determines: {"INSTRUCTION.field": integer or expression}."""
    return {**operation.get("fields", {}), **row.get("fields", {})}


def csr_values(operation, row):
    """The registers an operation determines: {register: integer or expression}."""
    return {**operation.get("csrs", {}), **row.get("csrs", {})}


def layouts(operation, row):
    """The layouts that are given: {"a": [("m", "/", 2), ("k", "", ""), 8]}, with a number or a name after / and %."""
    given = {**operation.get("layout", {}), **row.get("layout", {})}
    return {name: [_place(entry) for entry in entries] for name, entries in given.items()}


def _place(entry):
    if type(entry) is int and entry > 0:
        return entry
    found = re.fullmatch(r"([A-Za-z_]\w*)(?: ([/%]) (\w+))?", entry) if isinstance(entry, str) else None
    if found is None:
        raise ValueError(f"{entry!r} is no part of a layout")
    name, sign, size = found.groups(default="")
    return name, sign, int(size) if size.isdecimal() else size


def limits(operation, row):
    """What a use takes of the sizes in config.py: [(name of the constant, expression)]."""
    taken = {**operation.get("limits", {}), **row.get("limits", {})}
    return [(name, amount) for name, amounts in taken.items() for amount in amounts]


def limiting_sizes(design):
    """The sizes in config.py that limit some operation: {name: size}."""
    names = {name for operation in operations(design.isa).values() for row in operation["formats"]
             for name, _ in limits(operation, row)}
    return {name: design.configuration["constants"][name] for name in sorted(names)}


def arguments(operation, row):
    """The arguments every use with this format row must supply."""
    names = argument_names(operation)
    values = [*fields(operation, row).values(), *csr_values(operation, row).values(),
              *operation.get("registers", {}).values()]
    used = [_parse(value, names).names for value in values if isinstance(value, str)]
    used += [_amount(operation, row, amount).names & names for _, amount in limits(operation, row)]
    return dict.fromkeys(name for group in used for name in sorted(group))


def options(isa, name, row):
    """The instruction fields that a use may set and that are 0 otherwise: {"INSTRUCTION.field": field record}."""
    operation = operations(isa)[name]
    modes = {mode["id"]: mode for mode in isa["instructions"]}
    return {key: f for carrier in _carriers(operation, row) for _, layout, _ in forms(modes[carrier]) for f in layout
            if (key := f"{carrier}.{f['name']}") not in fields(operation, row)}


def unbound(operation, row):
    """The indices without a size and the stored operands without an address: gaps in the description."""
    known = {*arguments(operation, row), *operation.get("sizes", {}), *tied(operation), *operation.get("constants", {})}
    return [name for name in (*indices(operation), *operation.get("storage", {})) if name not in known]


def _carriers(operation, row):
    """The instructions a use with this format row can consist of."""
    return dict.fromkeys([*operation["instructions"], *row.get("instructions", ()), *operation.get("optional", ())])


def _amount(operation, row, text):
    """An amount may depend on an option, such as the half of a memory a loop is told to use."""
    carriers = _carriers(operation, row)
    chosen = {name for name in re.findall(r"[A-Za-z_]\w*\.\w+", text) if name.partition(".")[0] in carriers}
    return _parse(text, argument_names(operation) | chosen)


def reads(file, operation, row):
    """The registers a use of this operation with this format row depends on."""
    return dict.fromkeys(register for name in (*operation.get("csr_reads", ()), *row.get("csr_reads", ()))
                         for register in file.registers(name))


def changes(file, operation, row):
    """The registers a use leaves changed, beyond the writes of its instructions: {register: its value, or the register whose old
    value it takes}"""
    found = {}
    for name, value in {**operation.get("csr_writes", {}), **row.get("csr_writes", {})}.items():
        registers = file.registers(name)
        values = file.registers(value) if isinstance(value, str) else [value] * len(registers)
        if len(values) != len(registers):
            raise ValueError(f"{name} cannot take the value of {value}")
        found |= zip(registers, values)
    return found


def _instruction_writes(file, operation, row, use):
    """The registers that the instructions of a use set. A field that takes an argument counts as not known."""
    given = {key: None if isinstance(value, str) else value for key, value in fields(operation, row).items()}
    chosen = {key: value for key, value in use.arguments.items() if key.partition(".")[0] in _carriers(operation, row)}
    return dict.fromkeys(register for command in _filled(file.modes, operation, row, {**chosen, **given})
                         for register in file.writes(command))


def unplaced_instructions(isa):
    """Instructions that belong to no operation and write no CSR: control, and gaps in the description."""
    used = {name for operation in operations(isa).values()
            for name in (*operation["instructions"], *operation.get("optional", ()),
                         *(extra for row in operation["formats"] for extra in row.get("instructions", ())))}
    return [mode["id"] for mode in isa["instructions"]
            if mode["id"] not in used and not any(entries for _, _, entries in forms(mode))]


def operation_of(isa, instructions):
    """The operation that a sequence of instructions carries out, or None. The sequence may also write CSRs."""
    modes, given = {mode["id"]: mode for mode in isa["instructions"]}, set(instructions)
    setters = {name for name in given if any(entries for _, _, entries in forms(modes[name]))}
    for name, operation in operations(isa).items():
        if set(operation["instructions"]) <= given and any(given <= {*_carriers(operation, row), *setters}
                                                           for row in operation["formats"]):
            return name
    return None


def validate_operations(design):
    """Check every name an operation uses: instructions, fields, registers, formats and memories."""
    isa = design.isa
    if not isinstance(operations(isa), dict):
        raise ValueError("operations must be a dictionary")
    file = CsrFile(isa)
    usable = {mode["id"]: mode for mode in isa["instructions"]
              if any(form.get("availability") not in ("disabled", "reserved") for form in mode.get("payloads") or [mode])}
    places = {*design.software["address_spaces"], *design.software["memories"],
              *design.software.get("storage_resources", {}),
              *(r["register_file"] for mode in isa["instructions"] for r in mode.get("register_operands", ())), *file.bits}
    formats = {*design.numerics["formats"], BYTES}
    constants = (design.configuration or {}).get("constants", {})
    for name, operation in operations(isa).items():
        def refuse(reason):
            raise ValueError(f"operation {name}: {reason}")

        if not isinstance(name, str) or not name.isidentifier() or not _REQUIRED <= set(operation) <= _REQUIRED | _OPTIONAL:
            refuse("invalid name or fields")
        if ("kind" in operation) == ("steps" in operation) or any(
                not isinstance(kind, str) or kind not in COMPUTATIONS for kind in steps(operation)):
            refuse("it needs one known kind, or steps that are known kinds")
        operands = operation["operands"]
        if not operands or set(operands) & _ROW or not operation["results"] or not set(operation["results"]) <= set(operands):
            refuse("it needs named operands, some of which are results")
        if any(not isinstance(index, list) or len(set(index)) != len(index) for index in operands.values()):
            refuse("each operand needs its list of distinct indices")
        if not set(operation.get("storage", {})) <= set(operands) or any(
                not set(where) <= places for where in operation.get("storage", {}).values()):
            refuse("unknown storage")
        if not {*operation.get("constants", {}), *filter(None, [operation.get("init")])} <= set(operands):
            refuse("a constant or an initial value is not one of its operands")
        for key in ("tolerance", "product", "scale_rule"):
            if operation.get(key) not in (None, *design.numerics.get(f"{key}s", {})):
                refuse(f"nums.py has no {key.replace('_', ' ')} of this name")
        for key, ends in operation.get("domain", {}).items():
            if operands.get(key) not in [operands[result] for result in operation["results"]] or len(ends) != 2 or any(
                    end is not None and not isinstance(end, (int, float)) for end in ends):
                refuse("a domain is the smallest and the largest number of an operand with the indices of a result")
        if not set(operation.get("sizes", {})) <= set(indices(operation)):
            refuse("a size belongs to an index of its operands")
        if not {size for size in operation.get("sizes", {}).values() if isinstance(size, str)} <= (
                set(indices(operation)) - set(operation.get("sizes", {}))):
            refuse("an index can only have the size of another one that is free")
        axes = operation.get("axes", {})
        if any(name not in operands or not set(bound.values()) <= set(operands[name]) for name, bound in axes.items()):
            refuse("axes bind the axes of a format to indices of an operand")
        rows = operation["formats"]
        carriers = [*operation["instructions"], *operation.get("optional", ()),
                    *(extra for row in rows for extra in row.get("instructions", ()))]
        if not operation["instructions"] or not rows or not set(carriers) <= set(usable):
            refuse("it needs instructions the design has and at least one format combination")
        seen = []
        for row in rows:
            if set(row) - _ROW != set(operands) or any(row[key] not in formats for key in operands):
                refuse("each format combination names one known format for every operand")
            for key in operands:
                if unbound := _axes(design.numerics["formats"].get(row[key], {})) - set(axes.get(key, {})):
                    refuse(f"{row[key]} has blocks along {sorted(unbound)}, which {key} does not bind")
            values = csr_values(operation, row)
            if extra := set(values) - set(reads(file, operation, row)):
                refuse(f"it requires registers it does not read: {sorted(extra)}")
            for register, value in values.items():
                if not isinstance(value, str) and (type(value) is not int or not 0 <= value < 1 << file.bits[register]):
                    refuse(f"{register} cannot hold {value}")
            changes(file, operation, row)
            for key, value in fields(operation, row).items():
                record = _field(isa, key)
                if key.partition(".")[0] not in carriers or record is None or not isinstance(value, str) and (
                        type(value) is not int or not _fits(record, value)):
                    refuse(f"{key} cannot be fixed to {value}")
            for key, entries in layouts(operation, row).items():
                operand, _, part = key.partition(".")
                used = {entry[0] for entry in entries if not isinstance(entry, int)}
                if part not in ("", "scales", "codebook") or used != set(operands.get(operand, ())):
                    refuse(f"the layout of {key} must place each of its indices")
            try:
                arguments(operation, row)
                amounts = [(limit, _amount(operation, row, amount)) for limit, amount in limits(operation, row)]
            except EffectError as error:
                refuse(error)
            for limit, amount in amounts:
                if type(constants.get(limit)) is not int or constants[limit] < 1:
                    refuse(f"config.py has no size named {limit}")
                if unknown := amount.names - argument_names(operation) - set(options(isa, name, row)):
                    refuse(f"{sorted(unknown)} is not an option")
            seen.append({key: row[key] for key in operands} | {"csrs": values, "fields": row.get("fields", {})})
        try:
            check(operation, [{key: _class(design.numerics["formats"].get(row[key])) for key in operands} for row in rows],
                  argument_names(operation))
        except ValueError as error:
            refuse(error)
        if any(a == b for i, a in enumerate(seen) for b in seen[:i]):
            refuse("a format combination is listed twice")


def _class(record):
    """Whether a format holds numbers with a fraction (f), integers (i) or truth values (b), or "" if nobody knows."""
    if record is None:
        return ""
    return "f" if record["kind"] == "floating" else "b" if record["bits"] == 1 and record["kind"] == "unsigned_integer" else "i"


def _axes(record):
    """The axis names of a format's blocks."""
    blocks = [part["block"] for part in (*record.get("scales", ()), *filter(None, [record.get("codebook")]))]
    return {axis for block in blocks for axis, _ in block if isinstance(axis, str)}


def _fits(record, value):
    return (record.get("minimum", 0) <= value <= record.get("maximum", (1 << record["width"]) - 1)
            and not value % record.get("step", 1))


def _bits(isa, register):
    """The width of one register, such as ``load_settings[1].byte_stride``."""
    name, _, key = register.partition(".")
    return isa["csrs"][name.partition("[")[0]]["fields"][key]


def _field(isa, name):
    instruction, _, key = name.partition(".")
    mode = next((mode for mode in isa["instructions"] if mode["id"] == instruction), None)
    return None if mode is None else next((f for _, layout, _ in forms(mode) for f in layout if f["name"] == key), None)


@dataclass(frozen=True)
class Use:
    """One use of an operation: the operand formats, its arguments, and the options and CSR values it chooses itself."""
    operation: str
    formats: dict
    arguments: dict = field(default_factory=dict)   # {"m": 64, "a": address, "INSTRUCTION.option": value}
    csrs: dict = field(default_factory=dict)         # registers the operation reads but leaves to the use


def select(isa, use):
    """The format row of a use. Refuses a combination the hardware does not have."""
    operation = operations(isa).get(use.operation)
    if operation is None:
        raise ValueError(f"unknown operation {use.operation!r}")
    for formats, row in format_rows(operation):
        if formats == use.formats and all(use.arguments.get(key, value) == value
                                          for key, value in row.get("fields", {}).items()):
            return row
    offered = [" x ".join(formats.values()) for formats, _ in format_rows(operation)]
    raise ValueError(f"{use.operation} does not compute {' x '.join(use.formats.values())}; it has {', '.join(offered)}")


def _given(use, operation):
    """The arguments of a use, with the sizes that are fixed."""
    given = {name: value for name, value in use.arguments.items() if name in argument_names(operation)}
    for index, size in operation.get("sizes", {}).items():
        if isinstance(size, str):
            if size not in given:
                continue
            size = given[size]
        if given.setdefault(index, size) != size:
            raise ValueError(f"{use.operation}: {index} is always {size}")
    whole = with_tied(operation, given)
    if other := [index for index in given if given[index] not in (None, whole[index])]:
        raise ValueError(f"{use.operation}: {other[0]} is always {whole[other[0]]}")
    return whole


def taken(design, use):
    """What a use takes of each size limit: [(name of the constant, amount, size)]. An amount is None if it depends on
    an argument that is not known."""
    operation, row, result = operations(design.isa)[use.operation], select(design.isa, use), []
    given = _given(use, operation)
    for name, text in limits(operation, row):
        amount = _amount(operation, row, text)
        chosen = {option: use.arguments.get(option, 0) for option in amount.names - argument_names(operation)}
        try:
            result.append((name, amount(given | chosen), design.configuration["constants"][name]))
        except EffectError as error:
            raise ValueError(f"{use.operation}: {error}") from None
    return result


def _evaluate(use, operation, row, values):
    """The integers these fields or registers get in one use."""
    given = _given(use, operation)
    if missing := [name for name in arguments(operation, row) if name not in given]:
        raise ValueError(f"{use.operation} needs {', '.join(missing)}")
    try:
        return {key: _parse(value, frozenset(given))(given) if isinstance(value, str) else value
                for key, value in values.items()}
    except EffectError as error:
        raise ValueError(f"{use.operation}: {error}") from None


def required_registers(isa, use):
    """Every register the use reads, with the value it needs. A register nobody chose a value for is an error."""
    operation, row = operations(isa)[use.operation], select(isa, use)
    fixed = _evaluate(use, operation, row, csr_values(operation, row))
    needed = reads(CsrFile(isa), operation, row)
    if extra := set(use.csrs) - set(needed):
        raise ValueError(f"{use.operation} does not read {sorted(extra)}")
    if conflict := {key for key, value in use.csrs.items() if fixed.get(key, value) != value}:
        raise ValueError(f"{use.operation}: its formats and arguments already decide {sorted(conflict)}")
    values = {**fixed, **use.csrs}
    if missing := [register for register in needed if register not in values]:
        raise ValueError(f"{use.operation} reads {missing}, which its use does not set")
    return {register: values[register] for register in needed}


def _filled(modes, operation, row, given):
    """The instructions of one use, in order. A field that ``given`` does not name has its smallest value."""
    wanted = {key.partition(".")[0] for key in given}
    needed = {*operation["instructions"], *row.get("instructions", ())}
    order = [name for name in (*operation.get("optional", ()), *row.get("instructions", ()), *operation["instructions"])
             if name in needed or name in wanted]
    result = []
    for name in dict.fromkeys(order):
        form, layout, _ = forms(modes[name])[0]
        result.append(Command(name, {f["name"]: given.get(f"{name}.{f['name']}", f.get("minimum", 0)) for f in layout}, form))
    return result


def commands(design, use):
    """The instructions of one use, in order, with all their fields. Refuses a use the hardware has no room for."""
    isa = design.isa
    operation, row = operations(isa)[use.operation], select(isa, use)
    modes = {mode["id"]: mode for mode in isa["instructions"]}
    names = argument_names(operation)
    chosen = {key: value for key, value in use.arguments.items() if key not in names}
    if unknown := set(chosen) - set(options(isa, use.operation, row)) - set(row.get("fields", {})):
        raise ValueError(f"{use.operation} has no option {sorted(unknown)}")
    result = _filled(modes, operation, row, {**chosen, **_evaluate(use, operation, row, fields(operation, row))})
    for command in result:
        for f in forms(modes[command.instruction])[0][1]:
            if (value := command.fields[f["name"]]) is not None and not _fits(f, value):
                small = value <= f.get("maximum", (1 << f["width"]) - 1)
                raise (ValueError if small else TooLarge)(
                    f"{use.operation}: {value} does not fit {command.instruction}.{f['name']}")
    for name, amount, size in taken(design, use):
        if amount is not None and amount > size:
            raise TooLarge(f"{use.operation} takes {amount} of {name}, which is {size}")
    return result


def refusal(design, use):
    """Why the hardware cannot carry out a use, as an exception, or None if it can.

    A compiler asks this while it chooses sizes. What it does not know yet, such as the addresses, may be left out.
    """
    try:
        operation, row = operations(design.isa)[use.operation], select(design.isa, use)
        unknown = [name for name in arguments(operation, row) if name not in operation.get("sizes", {})]
        use = replace(use, arguments=dict.fromkeys(unknown) | use.arguments)
        commands(design, use)
        # Loading the design checked the fixed values. The others depend on the arguments.
        passed = {key: value for key, value in csr_values(operation, row).items() if isinstance(value, str)}
        for register, value in _evaluate(use, operation, row, passed).items():
            if value is not None and value >> _bits(design.isa, register):
                raise TooLarge(f"{use.operation}: {value} does not fit {register}")
    except ValueError as error:
        return error


def largest(design, use, index, most):
    """The largest size of one index, up to ``most``, that the hardware accepts for this use. The other arguments stay,
    and may be left out as in ``refusal``. Raises the reason when no size is legal."""
    def attempt(size):
        return refusal(design, replace(use, arguments={**use.arguments, index: size}))

    # A size can also be refused because it ends inside a block. Those are stepped over: only TooLarge says that every
    # larger size is refused as well.
    best, reason, low, high = None, None, 0, most + 1
    while high - low > 1:
        middle = size = (low + high) // 2
        while size > low and (error := attempt(size)) and not isinstance(error, TooLarge):
            reason, size = reason or error, size - 1
        if size == low:
            low = middle
        elif error:
            reason, high = error, size
        else:
            best, low = size, middle
    if best is None:
        raise reason or ValueError(f"{use.operation}: {index} cannot be {most}")
    return best


def lower(design, uses, live=None):
    """The instructions of a program: each use, preceded by the CSR writes it still needs.

    ``live`` holds the register values known at the start. The default is the declared reset values.
    """
    isa = design.isa
    file, program = CsrFile(isa), []
    live = dict(file.reset if live is None else live)
    for use in uses:
        setup, live = file.configure(live, required_registers(isa, use))
        body = commands(design, use)
        program += [*setup, *body]
        for command in body:
            live = file.after(live, command)
        live |= {register: live.get(value) if isinstance(value, str) else value
                 for register, value in changes(file, operations(isa)[use.operation], select(isa, use)).items()}
        live = {register: value for register, value in live.items() if value is not None}
    return program, live


def dependencies(isa, program):
    """For each position, the earlier positions whose CSR writes it reads.

    ``program`` holds commands and uses in order. A use reads its ``csr_reads``, and writes what its instructions set
    and what ``csr_writes`` lists. A command only writes.
    """
    file, writer, result = CsrFile(isa), {}, []
    for position, item in enumerate(program):
        needs = set()
        if isinstance(item, Use):
            operation, row = operations(isa)[item.operation], select(isa, item)
            needs = {writer[register] for register in reads(file, operation, row) if register in writer}
            changed = {*changes(file, operation, row), *_instruction_writes(file, operation, row, item)}
        else:
            changed = set(file.writes(item))
        writer.update(dict.fromkeys(changed, position))
        result.append(sorted(needs))
    return result
