"""The legal sizes and arguments of an operation, found by asking which ones Merlin can lower.

An operation gives its instruction fields and what it takes of the hardware as expressions over its arguments. So the
smallest step and the largest value of an index need no table: ``lower`` refuses a size that does not divide evenly, does
not fit a field, or takes more than there is.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from itertools import islice, product
import re

from merlin.contracts.isa.csr import CsrFile, encode_command
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.operations import (
    Use, arguments, commands, csr_values, indices, operations, reads, required_registers, taken, unbound,
)
from merlin.contracts.isa.steps import options as choices, tied, with_tied
from merlin.contracts.numerics.data_format import BYTES, F32, DataFormat, IntegerType

IDENTITY = 0x3F800000    # 1.0 as binary32, for a scale that must not change a value
SHORT = 4                # Tiles along an index. Rounding errors add up, so a check of a longer product says less.


class Unsupported(ValueError):
    """The generator, or the description, has a gap here. The message says which."""


def terms(index):
    """The parts of an index such as ``row * stride + window_row - padding``: ({"row": "stride", "window_row": None},
    ["padding"]), which is what runs with its factor, and what is subtracted."""
    added, *subtracted = re.split(r"\s*-\s*", index)
    return dict((*re.split(r"\s*\*\s*", term), None)[:2] for term in re.split(r"\s*\+\s*", added)), subtracted


def renamed(fmt, names):
    """A format whose block axes have other names."""
    def bound(part):
        return part and replace(part, block=[(names.get(axis, axis), size) for axis, size in part.block])
    return replace(fmt, scales=tuple(map(bound, fmt.scales)), codebook=bound(fmt.codebook))


class Description:
    """What the generator asks of a design, with the parts that are looked up often."""

    def __init__(self, design):
        self.design, self.isa, self.operations = design, design.isa, operations(design.isa)
        self.file, self.modes = CsrFile(design.isa), {mode["id"]: mode for mode in design.isa["instructions"]}
        self.memories = {**design.software["address_spaces"], **{
            name: {"bytes_per_unit": row["address_unit"]["bytes"]} for name, row in design.software["memories"].items()}}
        # A record without an exponent width only names a storage type.
        self.formats = {name: DataFormat.from_record(name, row) for name, row in design.numerics["formats"].items()
                        if row["kind"] != "floating" or "exponent_bits" in row}
        self.formats[BYTES] = DataFormat(BYTES, IntegerType(8, signed=False))
        self.tile = next(iter(design.software["memories"].values()))["row_elements"]
        # A command without a payload is not sent by a host.
        self.fetched = not any(mode.get("payloads") for mode in self.modes.values())

    def format(self, operation, operand, name):
        """A format with its block axes named after the indices of an operand."""
        return renamed(self.formats[name], self.operations[operation].get("axes", {}).get(operand, {}))

    def forbidden(self, operation):
        """Does the design keep compilers from using one of its instructions?"""
        return any(self.modes[name].get("compiler_use", {}).get("policy") == "forbidden"
                   for name in self.operations[operation]["instructions"])


@dataclass(frozen=True)
class Extent:
    """``values`` has what to try for an argument that is no size."""
    step: int              # every legal size is a multiple of this
    tile: int              # one tile
    maximum: int           # the largest legal size with the other indices at one tile
    values: tuple = ()


def register_operand(target, operation, operand):
    """The register file an argument names a register of, or None."""
    for key, value in target.operations[operation].get("fields", {}).items():
        instruction, _, field = key.partition(".")
        for row in target.modes[instruction].get("register_operands", ()):
            if value == operand and row["field"] == field:
                return row
    return None


def _end(target, operation, formats, given, name, start):
    """The first local row after an operand, from what the operation takes of a memory. None if it does not say."""
    def at(row):
        return taken(target.design, Use(operation, formats, given | {name: row}))
    for step in (16, 64, 256, 1024, 4096):       # an address may have to be a multiple of something
        try:
            return next((amount for (_, amount, _), (_, moved, _) in zip(at(start), at(start + step))
                         if None not in (amount, moved) and amount != moved), None)
        except ValueError:
            continue
    return None


def placeholders(target, operation, row, sizes):
    """Every argument besides the sizes, for a use that is only lowered: distinct aligned places and tight pitches."""
    record = target.operations[operation]
    formats, given, place, free = {name: row[name] for name in record["operands"]}, {}, 0, {}
    # The addresses come last, because the rows an operand takes can depend on the other arguments.
    for name in sorted(arguments(record, row), key=lambda name: name in record["operands"]):
        if name in sizes:
            continue
        operand, _, part = name.partition(".")
        stored = operand in record["operands"] and record["operands"][operand]
        if part.endswith("pitch"):
            columns = sizes.get(stored[-1], 1) if part == "pitch" else target.tile
            given[name] = -(-columns * max(target.formats[formats[operand]].bits, 8) // 64) * 8
        elif part or name in record.get("registers", {}):
            place += 1
            given[name] = 0x1000 * place if part else place
        elif operand not in record["operands"]:
            given[name] = target.tile                        # the distance between blocks of columns
        elif (file := register_operand(target, operation, name)) is not None:
            place += file["span"]
            given[name] = place * file["span"] % (1 << file["width"])
        elif not stored:
            kind = target.formats[formats[operand]].element
            given[name] = IDENTITY if kind == F32 else kind.encode(1.0)
        elif "host" in record["storage"][operand]:
            place += 1
            given[name] = 0x1000 * place
        else:
            memory = record["storage"][operand][0]
            given[name] = free.get(memory, 0)
            stop = _end(target, operation, formats, sizes | given, name, given[name])
            free[memory] = -(-(given[name] + 256 if stop is None else stop) // 16) * 16
    return given


def undecided(target, operation, row):
    """The registers an operation reads whose value neither its formats nor its arguments decide."""
    record = target.operations[operation]
    return [name for name in reads(target.file, record, row) if name not in csr_values(record, row)]


def use(target, operation, row, sizes, given=None, options=None):
    """One use with every argument. ``given`` replaces the placeholders. A register that the description leaves open gets 1
    if it is a stride, else 0. A format row that differs from another one only by an instruction field is picked by it."""
    formats = {name: row[name] for name in target.operations[operation]["operands"]}
    picked = {key: value for key, value in row.get("fields", {}).items() if isinstance(value, int)}
    given = placeholders(target, operation, row, sizes) if given is None else given
    open_registers = {name: int(name.endswith("_stride")) for name in undecided(target, operation, row)}
    return Use(operation, formats, {**sizes, **given, **picked, **(options or {})}, open_registers)


def words(target, command):
    """The encoded operands of a command. Raises when a value does not fit its field."""
    mode = target.modes[command.instruction]
    if mode.get("payloads"):
        return encode_command(mode, command)
    return encode(target.isa["instructions"], command.instruction, command.fields)


def completed(record, sizes):
    """Sizes with the ones that are fixed, that equal another one, or that follow from a step."""
    given = record.get("sizes", {})
    sizes = {**{name: size for name, size in given.items() if not isinstance(size, str)}, **sizes}
    return with_tied(record, sizes | {name: sizes[size] for name, size in given.items() if size in sizes})


def lowers(target, operation, row, sizes, options=None):
    """Whether the hardware takes these sizes, with the operands placed one after the other."""
    try:
        one = use(target, operation, row, completed(target.operations[operation], sizes), options=options)
        target.file.configure({}, required_registers(target.isa, one))
        for command in commands(target.design, one):
            words(target, command)
        return True
    except ValueError:
        return False


def previous(record, row):
    """The operands without an address that are stored where a result is. They are what the result held before."""
    places = {tuple(record.get("storage", {}).get(name, ())): name for name in record["results"]}
    return {name: places[where] for name in unbound(record, row)
            if name not in indices(record) and (where := tuple(record["storage"][name])) in places}


def extents(target, operation, row):
    """The range of each index: {index: Extent}. Raises Unsupported when the description has a gap."""
    record = target.operations[operation]
    if missing := [name for name in unbound(record, row) if name not in previous(record, row)]:
        raise Unsupported(f"no argument gives {', '.join(missing)}")
    follow = {*tied(record), *(name for name, size in record.get("sizes", {}).items() if isinstance(size, str))}
    fixed = {name: size for name, size in record.get("sizes", {}).items() if name not in follow}
    free, tried = [name for name in indices(record) if name not in fixed and name not in follow], choices(record)
    some = (dict.fromkeys(free, scale * target.tile) | dict(zip(tried, values))
            for scale in (1, 2, 4) for values in islice(product(*tried.values()), 256))
    base = next((sizes for sizes in some if lowers(target, operation, row, sizes)), None)
    if base is None:
        raise Unsupported("no size around one tile can be lowered")

    def legal(name, size):
        return lowers(target, operation, row, base | {name: size})

    result = {name: Extent(size, size, size) for name, size in fixed.items()}
    for name in free:
        tile = base[name]
        step = next(size for size in range(1, tile + 1) if not tile % size and (
            size == tile or legal(name, tile + size) or legal(name, tile - size)))
        result[name] = Extent(step, tile, _largest(partial(legal, name), step, tile))
    for name, values in tried.items():
        found = tuple(value for value in values if legal(name, value))
        result[name] = Extent(base[name], base[name], found[-1], found)
    whole = completed(record, base)
    return result | {name: Extent(whole[name], whole[name], whole[name]) for name in follow}


def _largest(legal, step, start):
    high = start
    while legal(2 * high) and high < 1 << 40:
        high *= 2
    low, high = high // step, 2 * high // step
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if legal(middle * step) else (low, middle)
    return low * step


def short(extent, sizes):
    """Whether results of these sizes are compared. Larger ones are only turned into commands."""
    return all(e.values or sizes[name] <= max(SHORT * e.tile, e.step) for name, e in extent.items())


def shapes(target, operation, row, extent):
    """One tile, then each index alone at its limits and around a tile, and all at their smallest: [(sizes, label)]"""
    record, tile, found = target.operations[operation], {name: e.tile for name, e in extent.items()}, {}
    wanted = [(tile, "one tile")]
    for name, e in extent.items():
        wanted += [(tile | {name: size}, f"{name} = {size}") for size in e.values or sorted(
            {e.step, e.tile - e.step, e.tile + e.step, 2 * e.tile, e.maximum}) if e.values or 0 < size <= e.maximum]
    for sizes, label in [*wanted, ({name: e.step for name, e in extent.items()}, "all smallest")]:
        sizes = completed(record, sizes)
        if tuple(sizes.items()) not in found and (sizes == tile or lowers(target, operation, row, sizes)):
            found[tuple(sizes.items())] = label
    return [(dict(sizes), label) for sizes, label in found.items()]
