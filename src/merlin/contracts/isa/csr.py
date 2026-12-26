"""Control and status registers: the state a device keeps from one instruction to the next.

An ISA view declares them in ``csrs``. A CSR is a named register made of fields, and ``count`` gives it several
copies that an instruction field selects::

    "csrs": {"formats": {"meaning": "...", "fields": {"a_format": 2, "b_format": 2}},
             "load_settings": {"meaning": "...", "count": 3, "fields": {"byte_stride": 64}}}

The name says which settings the register holds. It is never an instruction or an operation: a load is an operation, and
the row stride it uses is a setting that an earlier instruction left in ``load_settings``.

An instruction, or one payload form of it, lists what it writes in ``csr_writes``::

    [{"csr": "load_settings", "index": "stream", "fields": {"byte_stride": "byte_stride"}},
     {"csr": "formats", "fields": {"a_format": "a_format"}, "unless": {"strides_only": 1}}]

A field takes the value of an instruction field (a name), a constant (an integer), or a value nobody can know before
run time (``None``). An ``index`` is an instruction field, or the number of the only copy that the instruction reaches. Without
one, a write reaches every copy. ``unless`` names instruction field values with which
the write does not happen. One field of one copy is a register, written ``formats.a_format`` or
``load_settings[1].byte_stride``. A CSR keeps its value until the next write. Reading one is an ordinary dependency on the
instruction that wrote it last.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from .encoding import _extract, encode_payload

_NAME = re.compile(r"([A-Za-z_]\w*)(?:\[(\d+)\])?(?:\.(\w+))?")


@dataclass(frozen=True)
class Command:
    """One instruction with the value of each of its fields. ``None`` is a value known only at run time.

    ``contents`` says what a scalar register must hold that a field names, where a CSR gets its value from there."""
    instruction: str
    fields: dict = field(default_factory=dict)
    form: str | None = None
    contents: dict = field(default_factory=dict)


def forms(mode):
    """(payload form name, its fields, its csr_writes) for each form, or one row for the instruction word."""
    if not mode.get("payloads"):
        return [(None, list(mode.get("operands", ())), mode.get("csr_writes", ()))]
    return [(form["name"], [f for register in form["registers"] for f in register["fields"]],
             form.get("csr_writes", ())) for form in mode["payloads"]]


def _default(row):
    return row.get("minimum", 0)


class CsrFile:
    """The registers one ISA declares and the instructions that write them."""

    def __init__(self, isa):
        self.isa, self.csrs = isa, isa.get("csrs", {})
        self.modes = {mode["id"]: mode for mode in isa["instructions"]}
        self.bits, self.reset = {}, {}
        for name, csr in self.csrs.items():
            for copy in self._copies(name):
                for key, bits in csr["fields"].items():
                    self.bits[f"{copy}.{key}"] = bits
                    if key in csr.get("reset", {}):
                        self.reset[f"{copy}.{key}"] = csr["reset"][key]

    def registers(self, name):
        """The registers a name stands for: a whole CSR, one copy of it, or one field."""
        match = _NAME.fullmatch(name) if isinstance(name, str) else None
        csr = self.csrs.get(match[1]) if match else None
        found = [] if csr is None else [
            register for register in self.bits
            if (parts := _NAME.fullmatch(register))[1] == match[1]
            and match[2] in (None, parts[2]) and match[3] in (None, parts[3])]
        if not found:
            raise ValueError(f"{name}: no such CSR")
        return tuple(found)

    def _form(self, command):
        rows = forms(self.modes[command.instruction])
        if command.form is None and len(rows) == 1:
            return rows[0]
        return next(row for row in rows if row[0] == command.form)

    def writes(self, command):
        """The registers a command writes and their new values, ``None`` where the value is not known. A field that names a scalar
        register gives the register's contents."""
        name, layout, entries = self._form(command)
        values = {f["name"]: _default(f) for f in layout} | command.fields
        values.update((key, command.contents.get(key)) for key in self._registers(command.instruction, name))
        written = {}
        for entry in entries:
            if any(values[key] == value for key, value in entry.get("unless", {}).items()):
                continue
            unsure = any(values[key] is None for key in entry.get("unless", {}))
            index = self._index(entry, values)
            unsure |= "index" in entry and index is None
            for copy in self._copies(entry["csr"], index):
                for key, source in entry["fields"].items():
                    written[f"{copy}.{key}"] = (None if unsure else values[source] if isinstance(source, str) else source)
        return written

    @staticmethod
    def _index(entry, values):
        """The copy that a write reaches, or None for every copy or one that is not known."""
        index = entry.get("index")
        return values[index] if isinstance(index, str) else index

    def _registers(self, instruction, form):
        """The fields of an instruction word that name a register."""
        return {r["field"] for r in self.modes[instruction].get("register_operands", ())} if form is None else set()

    def _copies(self, name, index=None):
        """The names of one copy of a CSR, or of all its copies."""
        count = self.csrs[name].get("count")
        return [name] if count is None else [f"{name}[{i}]" for i in (range(count) if index is None else [index])]

    def after(self, live, command):
        """The known register values after a command."""
        written = self.writes(command)
        return {key: value for key, value in {**live, **written}.items() if value is not None}

    def configure(self, live, required):
        """The commands that make every required register hold its value, and the values known afterwards.

        A register that already holds its value costs nothing. A command that also writes other registers keeps their
        known or required values. If none can, as for an instruction that clears every copy of a CSR, the command goes
        first, and what it undid is set again.
        """
        commands, start, live = [], dict(live), dict(live)
        required = {register: value for register, value in required.items()}
        for register, value in required.items():
            if register not in self.bits or type(value) is not int or not 0 <= value < 1 << self.bits[register]:
                raise ValueError(f"{register}: no such CSR field, or a value that does not fit it")
        while missing := [name for name, value in required.items() if live.get(name) != value]:
            # The instruction that sets the most registers, first among those that undo nothing.
            undoes, _, command = max(
                ((undone, sum(self.writes(found).get(name) == required[name] for name in missing), found)
                 for found, undone in self._writers(missing[0], live, required)),
                key=lambda found: (not found[0], found[1]), default=(False, 0, None))
            if command is None or undoes and command in commands:
                raise ValueError(f"no instruction sets {missing[0]} to {required[missing[0]]}")
            commands.insert(0 if undoes else len(commands), command)
            live = start
            for command in commands:
                live = self.after(live, command)
        return commands, live

    def _entries(self, register):
        csr = _NAME.fullmatch(register)
        for mode in self.modes.values():
            for name, layout, entries in forms(mode):
                form = next((f for f in mode.get("payloads", ()) if f["name"] == name), mode)
                if form.get("availability") in ("disabled", "reserved"):
                    continue
                if any(entry["csr"] == csr[1] and csr[3] in entry["fields"] for entry in entries):
                    yield mode, name, layout, entries, form.get("selector")

    def _writers(self, register, live, required):
        """The commands that set the register, one for each form of an instruction, and whether they undo another."""
        for row in self._entries(register):
            command = self._writer(row, register, live, required)
            if command is not None:
                written = self.writes(command)
                yield command, any(written.get(other, value) != value for other, value in required.items()
                                   if live.get(other) == value)

    def _writer(self, row, register, live, required):
        """One command of this form that sets the register, and gives the others their required or known values."""
        mode, name, layout, entries, selector = row
        fields, contents, registers = {f["name"]: _default(f) for f in layout}, {}, self._registers(mode["id"], name)
        if selector:
            fields[selector["field"]] = selector["value"]
        copy = _NAME.fullmatch(register)[2]
        for entry in entries:
            if isinstance(entry.get("index"), str) and copy is not None:
                fields[entry["index"]] = int(copy)
            for prefix in self._copies(entry["csr"], self._index(entry, fields)):
                for key, source in entry["fields"].items():
                    value = required.get(f"{prefix}.{key}", live.get(f"{prefix}.{key}"))
                    if isinstance(source, str) and value is not None:
                        (contents if source in registers else fields)[source] = value
        command = Command(mode["id"], fields, name, contents)
        limits = {f["name"]: f for f in layout}
        fits = all(_default(limits[key]) <= value <= limits[key].get("maximum", (1 << limits[key]["width"]) - 1)
                   for key, value in fields.items())
        return command if fits and self.writes(command).get(register) == required[register] else None


def decode_command(mode, values):
    """The command one word or RoCC payload stands for, with its form and named fields."""
    if not mode.get("payloads"):
        return Command(mode["id"], dict(values))
    for form in mode["payloads"]:
        fields = {}
        for register in form["registers"]:
            value = values.get(register["register"])
            fields.update({f["name"]: None for f in register["fields"]} if value is None
                          else _extract(register["fields"], value))
        selector = form.get("selector")
        if not selector or fields[selector["field"]] == selector["value"]:
            return Command(mode["id"], fields, form["name"])
    raise ValueError(f"{mode['id']}: no payload form matches")


def encode_command(mode, command):
    """The operand values of a command: {source register: value}, or {field: value} for a plain word."""
    if not mode.get("payloads"):
        return dict(command.fields)
    form = next(form for form in mode["payloads"] if form["name"] == command.form or command.form is None)
    return encode_payload(mode, form["name"], {
        register["register"]: {f["name"]: command.fields.get(f["name"], _default(f)) for f in register["fields"]}
        for register in form["registers"]})


def validate_csrs(isa):
    """Check the CSR declarations and every instruction's writes against each other."""
    csrs = isa.get("csrs", {})
    if not isinstance(csrs, dict):
        raise ValueError("csrs must be a dictionary of registers")
    for name, csr in csrs.items():
        if (not isinstance(name, str) or not name.isidentifier() or not isinstance(csr, dict)
                or not {"meaning", "fields"} <= set(csr) <= {"meaning", "fields", "count", "reset"}
                or not isinstance(csr["meaning"], str) or not csr["meaning"] or not csr["fields"]
                or type(csr.get("count", 1)) is not int or csr.get("count", 1) < 1):
            raise ValueError(f"{name}: a CSR needs a meaning and its fields")
        for key, bits in csr["fields"].items():
            if not key.isidentifier() or type(bits) is not int or not 1 <= bits <= 64:
                raise ValueError(f"{name}.{key}: a CSR field needs 1 to 64 bits")
        for key, value in csr.get("reset", {}).items():
            if key not in csr["fields"] or type(value) is not int or not 0 <= value < 1 << csr["fields"][key]:
                raise ValueError(f"{name}.{key}: invalid reset value")
    written = set()
    for mode in isa["instructions"]:
        for name, layout, entries in forms(mode):
            label, fields = mode["id"] + (f".{name}" if name else ""), {f["name"]: f for f in layout}
            if entries and len(fields) != len(layout):
                raise ValueError(f"{label}: a CSR write needs distinct field names")
            for entry in entries:
                csr = csrs.get(entry.get("csr"))
                if csr is None or not {"csr", "fields"} <= set(entry) <= {"csr", "fields", "index", "unless"}:
                    raise ValueError(f"{label}: a write needs a declared CSR and its fields")
                if "index" in entry and ("count" not in csr or entry["index"] not in (*fields, *range(csr["count"]))):
                    raise ValueError(f"{label}: only a CSR with several copies takes an index, a field or the number of a copy")
                if not set(entry.get("unless", {})) <= set(fields):
                    raise ValueError(f"{label}: unknown field in a write condition")
                for key, source in entry["fields"].items():
                    if (key not in csr["fields"] or isinstance(source, str) and source not in fields
                            or type(source) is int and not 0 <= source < 1 << csr["fields"][key]
                            or not isinstance(source, (str, int, type(None)))):
                        raise ValueError(f"{label}: invalid write of {entry['csr']}.{key}")
                    written.add((entry["csr"], key))
    if unwritten := {(name, key) for name, csr in csrs.items() for key in csr["fields"]} - written:
        raise ValueError(f"no instruction writes {sorted('.'.join(pair) for pair in unwritten)}")
