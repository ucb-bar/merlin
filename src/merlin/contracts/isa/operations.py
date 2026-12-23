"""What the instructions of an ISA compute, and in which data formats.

An ISA view lists its operations in ``operations``. One operation is the use of one instruction, or of the few that
only make sense together, such as the commands that carry a loop's arguments and the one that launches it::

    "loop_matmul": {
        "kind": "matmul",                         what it computes, from KINDS
        "unit": "mesh",                           the function unit that does it
        "instructions": ["LOOP_WS_CONFIG_BOUNDS", ..., "LOOP_WS"],
        "operands": {"a": ["m", "k"], "b": ["k", "n"], "c": ["m", "n"]}, "results": ["c"],
        "storage": {"a": ["host"], "b": ["host"], "c": ["host"]},
        "axes": {"a": {"block": "k"}, "b": {"block": "k"}},
        "csr_reads": ["execute", "load[0]"],      the state it depends on
        "csrs": {"execute.ws": 1},                the values that state must have
        "formats": [{"a": "mxfp8", "b": "mxfp8", "c": "bf16", "csrs": {"execute.a_format": 0, ...}}, ...]}

* The **arguments** of an operation are passed with every use: the size of each index (``m``), the address of each
  operand (``a``), its row pitch (``a.pitch``), and the addresses of the scales and codebooks of a block-scaled
  operand (``a.scales``, ``a.scales.pitch``, ``a.codebook``). ``arguments`` describes any other one.
* ``fields`` gives the instruction fields, as ``INSTRUCTION.field``. A value is an integer, or an expression over the
  arguments such as ``"n / 16"``, where ``/`` must come out even. ``csrs`` takes the same. A field that is in neither
  is an option, 0 unless a use sets it. ``sizes`` gives the indices that have one fixed size.
* The state an operation needs from earlier instructions is in ``csr_reads``. So an operation depends on the last
  write of each of these registers, and needs nothing else said about ordering.
* Each row of ``formats`` is one supported combination of operand formats, with the CSR values (``csrs``) and fixed
  arguments (``fields``) that select it. ``bytes`` marks an operand whose data the operation does not interpret. A
  combination without a row does not exist in the hardware.
* ``storage`` lists the places an operand can be in: an address space, a register file, or a CSR for a scalar.
* ``axes`` says which index of an operand each axis of its block-scaled formats runs along.

What it computes is a ``kind``, or ``steps``: several kinds that one instruction does in a row. The first step takes the
first operands. Each later one takes the result so far, then the next operand that no step has used. Of two results,
the last step gives the second. ``quantize`` rounds to the format of the result and saturates, after dividing by a
scale if the step takes one. ``constants`` fixes an operand, as in relu = max(x, 0). ``init`` names the operand a
contraction starts from. ``approximate`` marks a function the hardware does not round correctly.

``optional`` lists instructions that carry arguments an operation can do without. A format row may add its own
``instructions`` and ``csr_reads``. ``csr_writes`` gives registers the operation itself changes, with ``None`` for a
value the program does not know.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from ..numerics.data_format import BYTES
from .csr import Command, CsrFile, forms
from .effect_expression import EffectError, Expr

# The kinds of operation. A name is a linalg named operation. Where linalg has none, it is a math operation, a tosa
# reduction, or the quantize and dequantize of tensor frontends.
CONTRACTIONS = {"matmul", "conv_2d_nhwc_hwcf", "depthwise_conv_2d_nhwc_hwc"}
POOLING = {"pooling_nhwc_max", "pooling_nhwc_sum"}
BINARY = {"add", "sub", "mul", "div", "max", "min", "powf"}
UNARY = {"negf", "abs", "reciprocal", "square", "sqrt", "rsqrt", "exp", "exp2", "log", "log2", "sin", "cos", "tanh",
         "erf", "floor", "ceil", "roundeven"}
REDUCTIONS = {"reduce_sum", "reduce_max", "reduce_min"}
MOVEMENT = {"copy", "transpose", "broadcast", "fill"}
CONVERSIONS = {"quantize", "dequantize"}
KINDS = CONTRACTIONS | POOLING | BINARY | UNARY | REDUCTIONS | MOVEMENT | CONVERSIONS

_REQUIRED = {"unit", "instructions", "operands", "results", "formats"}
_OPTIONAL = {"kind", "steps", "constants", "init", "approximate", "axes", "storage", "sizes", "arguments", "optional",
             "fields", "csr_reads", "csrs", "csr_writes", "note"}
_ROW = {"csrs", "csr_reads", "csr_writes", "fields", "instructions", "note"}
# What an argument can say about an operand besides its address.
_PARTS = ("pitch", "scales", "scales.pitch", "codebook")


def operations(isa):
    return isa.get("operations", {})


def steps(operation):
    """The kinds of computation an operation does, in order."""
    return operation.get("steps") or [operation["kind"]]


def format_rows(operation):
    """Each supported format combination as (operand formats, the row)."""
    return [({name: row[name] for name in operation["operands"]}, row) for row in operation["formats"]]


def indices(operation):
    """The index names of an operation's operands, including those inside an expression such as ``row * stride + i``."""
    return dict.fromkeys(name for index in operation["operands"].values() for part in index
                         for name in re.findall(r"[A-Za-z_]\w*", part))


def argument_names(operation):
    """Every name the expressions of an operation may use."""
    return {*indices(operation), *operation["operands"], *operation.get("arguments", {}),
            *(f"{operand}.{part}" for operand in operation["operands"] for part in _PARTS)}


def fields(operation, row):
    """The instruction fields an operation determines: {"INSTRUCTION.field": integer or expression}."""
    return {**operation.get("fields", {}), **row.get("fields", {})}


def csr_values(operation, row):
    """The registers an operation determines: {register: integer or expression}."""
    return {**operation.get("csrs", {}), **row.get("csrs", {})}


def arguments(operation, row):
    """The arguments every use with this format row must supply."""
    names = argument_names(operation)
    return dict.fromkeys(name for value in (*fields(operation, row).values(), *csr_values(operation, row).values())
                         if isinstance(value, str) for name in sorted(Expr(value, names).names))


def options(isa, name, row):
    """The instruction fields that a use may set and that are 0 otherwise: {"INSTRUCTION.field": field record}."""
    operation = operations(isa)[name]
    modes = {mode["id"]: mode for mode in isa["instructions"]}
    carriers = [*operation["instructions"], *row.get("instructions", ()), *operation.get("optional", ())]
    return {key: f for carrier in dict.fromkeys(carriers) for _, layout, _ in forms(modes[carrier]) for f in layout
            if (key := f"{carrier}.{f['name']}") not in fields(operation, row)}


def unbound(operation, row):
    """The indices without a size and the stored operands without an address: gaps in the description."""
    known = {*arguments(operation, row), *operation.get("sizes", {}), *operation.get("constants", {})}
    return [name for name in (*indices(operation), *operation.get("storage", {})) if name not in known]


def reads(file, operation, row):
    """The registers a use of this operation with this format row depends on."""
    return dict.fromkeys(register for name in (*operation.get("csr_reads", ()), *row.get("csr_reads", ()))
                         for register in file.registers(name))


def changes(file, operation, row):
    """The registers a use leaves changed, beyond the writes of its instructions."""
    return {register: value for name, value in {**operation.get("csr_writes", {}), **row.get("csr_writes", {})}.items()
            for register in file.registers(name)}


def unplaced_instructions(isa):
    """Instructions that belong to no operation and write no CSR: control, and gaps in the description."""
    used = {name for operation in operations(isa).values()
            for name in (*operation["instructions"], *operation.get("optional", ()),
                         *(extra for row in operation["formats"] for extra in row.get("instructions", ())))}
    return [mode["id"] for mode in isa["instructions"]
            if mode["id"] not in used and not any(entries for _, _, entries in forms(mode))]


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
    for name, operation in operations(isa).items():
        def refuse(reason):
            raise ValueError(f"operation {name}: {reason}")

        if not isinstance(name, str) or not name.isidentifier() or not _REQUIRED <= set(operation) <= _REQUIRED | _OPTIONAL:
            refuse("invalid name or fields")
        if ("kind" in operation) == ("steps" in operation) or set(steps(operation)) - KINDS:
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
        if not set(operation.get("sizes", {})) <= set(indices(operation)):
            refuse("a size belongs to an index of its operands")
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
            try:
                arguments(operation, row)
            except EffectError as error:
                refuse(error)
            seen.append({key: row[key] for key in operands} | {"csrs": values, "fields": row.get("fields", {})})
        if any(a == b for i, a in enumerate(seen) for b in seen[:i]):
            refuse("a format combination is listed twice")


def _axes(record):
    """The axis names of a format's blocks."""
    blocks = [part["block"] for part in (*record.get("scales", ()), *filter(None, [record.get("codebook")]))]
    return {axis for block in blocks for axis, _ in block if isinstance(axis, str)}


def _fits(record, value):
    return (record.get("minimum", 0) <= value <= record.get("maximum", (1 << record["width"]) - 1)
            and not value % record.get("step", 1))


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


def _evaluate(use, operation, row, values):
    """The integers these fields or registers get in one use."""
    given = {name: value for name, value in use.arguments.items() if name in argument_names(operation)}
    for index, size in operation.get("sizes", {}).items():
        if given.setdefault(index, size) != size:
            raise ValueError(f"{use.operation}: {index} is always {size}")
    if missing := [name for name in arguments(operation, row) if name not in given]:
        raise ValueError(f"{use.operation} needs {', '.join(missing)}")
    try:
        return {key: Expr(value, set(given))(given) if isinstance(value, str) else value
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


def commands(isa, use):
    """The instructions of one use, in order, with all their fields."""
    operation, row = operations(isa)[use.operation], select(isa, use)
    modes = {mode["id"]: mode for mode in isa["instructions"]}
    names = argument_names(operation)
    chosen = {key: value for key, value in use.arguments.items() if key not in names}
    if unknown := set(chosen) - set(options(isa, use.operation, row)) - set(row.get("fields", {})):
        raise ValueError(f"{use.operation} has no option {sorted(unknown)}")
    given = {**chosen, **_evaluate(use, operation, row, fields(operation, row))}
    wanted = {key.partition(".")[0] for key in given}
    needed = {*operation["instructions"], *row.get("instructions", ())}
    order = [name for name in (*operation.get("optional", ()), *row.get("instructions", ()), *operation["instructions"])
             if name in needed or name in wanted]
    result = []
    for name in dict.fromkeys(order):
        form, layout, _ = forms(modes[name])[0]
        values = {f["name"]: given.get(f"{name}.{f['name']}", f.get("minimum", 0)) for f in layout}
        for f in layout:
            if values[f["name"]] is not None and not _fits(f, values[f["name"]]):
                raise ValueError(f"{use.operation}: {values[f['name']]} does not fit {name}.{f['name']}")
        result.append(Command(name, values, form))
    return result


def lower(isa, uses, live=None):
    """The instructions of a program: each use, preceded by the CSR writes it still needs.

    ``live`` holds the register values known at the start. The default is the declared reset values.
    """
    file, program = CsrFile(isa), []
    live = dict(file.reset if live is None else live)
    for use in uses:
        setup, live = file.configure(live, required_registers(isa, use))
        body = commands(isa, use)
        program += [*setup, *body]
        for command in body:
            live = file.after(live, command)
        live.update(changes(file, operations(isa)[use.operation], select(isa, use)))
        live = {register: value for register, value in live.items() if value is not None}
    return program, live


def dependencies(isa, program):
    """For each position, the earlier positions whose CSR writes it reads.

    ``program`` holds commands and uses in order. A use reads its ``csr_reads``; a command only writes.
    """
    file, writer, result = CsrFile(isa), {}, []
    for position, item in enumerate(program):
        needs = set()
        if isinstance(item, Use):
            operation, row = operations(isa)[item.operation], select(isa, item)
            needs = {writer[register] for register in reads(file, operation, row) if register in writer}
            changed = set(changes(file, operation, row))
        else:
            changed = set(file.writes(item))
        writer.update(dict.fromkeys(changed, position))
        result.append(sorted(needs))
    return result


def check(isa, program, live=None):
    """Follow the CSRs through commands and uses. Raises where a use finds a register unset or with another value."""
    file = CsrFile(isa)
    live = dict(file.reset if live is None else live)
    for position, item in enumerate(program):
        if isinstance(item, Use):
            for register, value in required_registers(isa, item).items():
                if live.get(register) != value:
                    held = "is not known" if register not in live else f"is {live[register]}"
                    raise ValueError(f"step {position}: {item.operation} needs {register} = {value}, but it {held}")
            _, live = lower(isa, [item], live)
        else:
            live = file.after(live, item)
    return live
