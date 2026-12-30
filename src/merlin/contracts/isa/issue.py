"""Find the commands that move given data or compute a given product.

The design says what each command reads and writes (:mod:`.operands`). This solves the reverse: given
the tiles wanted, which command does it, what goes in each field, and which settings must hold first.
Nothing here names a target, and a command the design does not describe is never chosen.

    issues(instructions, "move", [Data("host", pointer, 16, 16, stride=64)], Data("scratchpad", 0, 16, 16))

Numbers may be symbolic. A symbolic value can fill a field, but it never counts as equal to a constant.
"""

from __future__ import annotations

from dataclasses import dataclass

from .operands import commands, pool_inputs, satisfy, tiles


@dataclass(frozen=True)
class Data:
    """A tile a command should read or write. ``memory=None`` means it already sits in the unit."""
    memory: str | None
    at: object = 0
    rows: object = None
    columns: object = None
    stride: object = 1             # address units between rows
    block_stride: object = None    # rows between the parts of a tile wider than the memory
    accumulate: object = 0
    format: str | None = None      # what one element in host memory is; None: the same as on the chip


@dataclass(frozen=True)
class Command:
    """One command form and the value of each field that is not zero."""
    instruction: str
    form: str
    fields: dict


@dataclass(frozen=True)
class Issue:
    """``settings`` last until changed. ``commands`` go together, the one that does the work last."""
    settings: tuple[Command, ...]
    commands: tuple[Command, ...]


class NoCommand(ValueError):
    """The design describes no command that does this."""


class _Mismatch(Exception):
    pass


class _Solver:
    def __init__(self):
        self.values: dict[tuple, dict] = {}  # {command: {field: value}}; () is the command itself
        self.placed: set[tuple] = set()      # the commands that say where data sits

    def bind(self, node, value, *, places=False):
        """Make the spec's expression ``node`` equal ``value``."""
        if isinstance(node, list) and node[0] == "==" and isinstance(value, int):
            node, value = node[1], node[2] if value else int(node[2] == 0)
        if not isinstance(node, list):
            if type(value) is not type(node) and not isinstance(value, int) or value != node:
                raise _Mismatch(f"{node} is fixed, {value} is wanted")
            return
        if node[0] not in ("this", "last"):
            raise _Mismatch("the command computes this value from several fields")
        command, name = tuple(node[1:-1]) if node[0] == "last" else (), node[-1]
        if self.values.setdefault(command, {}).setdefault(name, value) != value:
            raise _Mismatch(f"{name} would need two values")
        if places:
            self.placed.add(command)

    def tile(self, declared, wanted: Data, registers):
        if wanted.memory is None:
            if declared["memory"] not in registers:
                raise _Mismatch("the operand is not one the unit keeps")
            return
        if declared["memory"] != wanted.memory:
            raise _Mismatch(f"uses {declared['memory']}, not {wanted.memory}")
        if isinstance(declared["transposed"], list):
            self.bind(declared["transposed"], 0)
        elif declared["transposed"]:
            raise _Mismatch("reads the operand transposed")
        if declared["memory"] == "host" and declared["format"] != wanted.format:
            raise _Mismatch(f"moves {declared['format'] or 'elements as they are on the chip'}, not {wanted.format}")
        self.bind(declared["at"], wanted.at, places=True)
        for name in ("rows", "columns"):
            if declared[name] is not None:
                self.bind(declared[name], getattr(wanted, name))
        for name, default in (("stride", 1), ("block_stride", None)):
            node, value = declared[name], getattr(wanted, name)
            if node is None:
                if value not in (default, None):
                    raise _Mismatch(f"has no {name}")
            elif value is not None:
                self.bind(node, value)
        self.bind(declared["accumulate"] or 0, wanted.accumulate)


def _described(form, fields):
    """``fields`` with the values that the first case of a setting which allows them needs."""
    for case in form["cases"]:
        if "updates" in case:
            continue  # A standalone issue cannot assume a previous configuration.
        values = {(): dict(fields)}
        if satisfy(case, values):
            # A form may omit a zero-valued flag on one path and bind it on another.
            # The selector still identifies a bank even when its number is zero.
            implicit = {item["name"] for reg in form.get("registers", ()) for item in reg["fields"]
                        if item.get("minimum", 0) == 0 and item["name"] != form.get("bank")}
            return {k: v for k, v in values[()].items() if type(v) is not int or v or k not in implicit}
    raise _Mismatch("the design does not describe a setting for these values")


def issues(instructions, operation: str, reads, write: Data, *, usable=lambda instruction: True) -> list[Issue]:
    """Every way the design describes to do this, in the order its instructions are declared.

    What an operation takes besides tiles, like the factor of a ``rescale``, stands in ``reads`` too; None leaves it open.
    """
    isa = {"instructions": instructions}
    described = [(row["id"], name, form) for (_, name, _, form), row in
                 zip(commands(isa), (r for r in instructions for _ in r.get("payloads") or [r])) if form.get("cases")]
    registers = {tile["through"] for *_, form in described for tile in tiles(form, "reads")} - {None}
    found, reasons = [], []
    for instruction, name, form in described:
        for case in form["cases"]:
            if case["op"] != operation or not usable(instruction):
                continue
            solver = _Solver()
            try:
                inputs = case["reads"]
                if operation == "pool" and len(inputs) != len(reads):
                    # Existing schedules materialize their own border. Keep hardware offsets zero.
                    inputs, padding = pool_inputs(inputs)
                    for field in padding:
                        solver.bind(field, 0)
                if len(inputs) != len(reads):
                    raise _Mismatch("has other operands")
                for declared, wanted in zip([*inputs, *case["writes"]], [*reads, write]):
                    solver.tile(declared, wanted, registers) if isinstance(wanted, Data) else wanted is None or solver.bind(declared, wanted)
                if not satisfy(case, solver.values):
                    raise _Mismatch("is not described for these values")
                settings, together = [], []
                for command, fields in solver.values.items():
                    if not command:
                        continue
                    owner, setting = next((i, f) for i, n, f in described if n == command[0])
                    if setting["bank"]:
                        fields = {setting["bank"]: command[1], **fields}
                    row = Command(owner, command[0], _described(setting, fields))
                    (together if command in solver.placed else settings).append(row)
                together.append(Command(instruction, name, solver.values.get((), {})))
                found.append(Issue(tuple(settings), tuple(together)))
            except _Mismatch as reason:
                reasons.append(f"{instruction} {reason}")
    if not found:
        raise NoCommand(f"no described command does this {operation}: " + ("; ".join(reasons) or "none is described"))
    return found


def registers(instructions, command: Command) -> dict[str, list[tuple[object, int, int]]]:
    """Each register the command reads, as (value, bit offset, width) for every field that is not zero."""
    row = next(row for row in instructions if row["id"] == command.instruction)
    form = next((form for form in row.get("payloads") or () if form["name"] == command.form), None)
    if form is None:
        raise NoCommand(f"{command.instruction} takes its operands in the instruction word")
    selector = form.get("selector")
    fields = {**command.fields, **({selector["field"]: selector["value"]} if selector else {})}
    result = {}
    for register in form["registers"]:
        result[register["register"]] = placed = []
        for f in register["fields"]:
            value = fields.pop(f["name"], f.get("minimum", 0))
            low, high = f.get("minimum", 0), f.get("maximum", (1 << f["width"]) - 1)
            if isinstance(value, int) and (not low <= value <= high or value % f.get("step", 1)):
                raise NoCommand(f"{command.instruction}: {f['name']} cannot hold {value}")
            if value != 0:
                placed.append((value, f["offset"], f["width"]))
    if fields:
        raise NoCommand(f"{command.instruction} has no field {sorted(fields)}")
    return result
