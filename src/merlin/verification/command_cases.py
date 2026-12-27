"""Short programs that show whether each command does what the spec says.

For every described command: fill what it reads, issue it with random sizes, rows and strides, then
copy out everything around what it wrote. The spec predicts every output byte, untouched ones
included. Each field that a program leaves at zero is then given another value: if the hardware's
answer is not the predicted one, the spec left something out. Everything here comes from the spec;
no target is named.
"""

import copy
import random
import struct
from collections import Counter
from dataclasses import dataclass
from math import gcd, lcm

from merlin.contracts.isa.operands import commands, is_setting, references, satisfy, tiles
from merlin.contracts.numerics.readout import rescale, scale_value
from merlin.verification.command_stream import Abstained, Machine, Refuted

GUARD = 2  # extra memory rows copied out on each side of what a command writes


@dataclass
class Case:
    name: str
    steps: list     # each step: the settings one command reads, then that command, as (command, field values)
    expected: dict  # output offset -> byte, or None where the spec gives no number
    waits: set      # the steps before which the host must wait, because an earlier load into the same rows may still run
    target_step: int  # the last command in this step is under test, even when setup uses the same command


class Memory(Machine):
    """The checker's machine over one input and one output region of plain bytes."""

    def __init__(self, design, output):
        super().__init__(design)
        self.region, self.bytes = output, {}

    def read_host(self, address, size):
        return ("host", address, size)

    def write_host(self, address, value):
        if address not in self.region:
            raise Refuted("writes outside the output region")
        self.bytes[address - self.region.start] = value


class Draft:
    """One command being filled in, with the settings it reads."""

    def __init__(self, isa, key, case):
        self.isa, self.key, self.case, self.values = isa, key, case, {(): {}}
        satisfy(case, self.values)
        for node in references(isa.forms[key]["cases"]):  # the settings that any case reads are issued every time
            if node[0] == "last":
                self.values.setdefault(tuple(node[1:-1]), {})
        self.most = {node[1][-1]: node[2] for node, outcome in case["when"] if node[0] == "<=" and outcome}

    def assign(self, node, value):
        """Set the fields under `node` so that it evaluates to `value`."""
        if not isinstance(node, list):
            return
        op, *rest = node
        if op in ("this", "last"):
            self.values.setdefault(tuple(rest[:-1]) if op == "last" else (), {})[rest[-1]] = value
        elif op == "low":
            self.assign(rest[0], value)
        elif op == "==":
            self.assign(rest[0], rest[1] if value else int(rest[1] == 0))
        elif isinstance(rest[0], list) and rest[0][0] == "<<":  # high and low halves
            self.assign(rest[0][1], value >> rest[0][2])
            self.assign(rest[1], value & (1 << rest[0][2]) - 1)
        else:  # a base and an offset
            self.assign(rest[0], value)
            self.assign(rest[1], 0)

    def limit(self, node, most):
        """The largest value `node` can hold, up to `most`."""
        while isinstance(node, list) and node[0] not in ("this", "last"):
            node = node[1]
        if not isinstance(node, list):
            return most
        key = self.key if node[0] == "this" else self.isa.settings[node[1]]
        return min(most, self.isa.limits[key][node[-1]], self.most.get(node[-1], most))

    def place(self, tile, row):
        store = self.isa.stores[tile["memory"]]
        self.assign(tile["at"], row * store["unit"][1] // store["unit"][0])

    def commands(self, extra=None):
        """The settings, then the command. `extra` = (command, {field: value}) changes some of its fields."""
        settings = sorted((s for s in self.values if s), key=lambda s: bool(self.isa.forms[self.owner(s)]["then"]))
        for scope in (*settings, ()):  # a setting that this command completes comes right before it
            key, values = self.owner(scope), self.values[scope]
            if scope[1:]:
                values = {**values, self.isa.forms[key]["bank"]: scope[1]}
            yield key, self.isa.complete(key, values, extra)

    def owner(self, scope):
        return self.isa.settings[scope[0]] if scope else self.key

    def unset(self):
        """(command, {field: largest value}) for each register with fields that nothing has given a value."""
        for scope, values in self.values.items():
            key = self.owner(scope)
            known = {*values, self.isa.forms[key]["bank"], (self.isa.forms[key].get("selector") or {}).get("field")}
            most = {node[1][-1]: node[2] for case in self.isa.forms[key]["cases"] for node, outcome in case["when"] if node[0] == "<=" and outcome}
            for names in self.isa.registers[key]:
                yield key, {name: most.get(name, self.isa.limits[key][name]) for name in names if name not in known}


class Commands:
    """The described commands of a design, looked up by what they move."""

    def __init__(self, design):
        rows = {key: (name, own, form) for key, name, own, form in commands(design.isa) if form.get("cases")}
        words = {row["id"]: row for row in design.isa["instructions"]}
        self.forms = {key: form for key, (_, _, form) in rows.items()}
        self.fixed = {key: words[key.partition(".")[0]].get("fixed", {}) for key in rows}
        self.fields = {key: own - set(self.fixed[key]) for key, (_, own, _) in rows.items()}
        self.registers = {key: [[f["name"] for f in r["fields"] if f["name"] in self.fields[key]] for r in form["registers"]]
                          if "registers" in form else [sorted(self.fields[key])] for key, form in self.forms.items()}
        self.settings = {name: key for key, (name, _, form) in rows.items() if is_setting(form)}
        self.limits = {key: self._limits(words[key.partition(".")[0]], self.forms[key]) for key in rows}
        machine = Machine(design)
        self.stores, self.bits = machine.stores, machine.bits
        (self.mover,) = design.software["transfers"].values()

    @staticmethod
    def _limits(word, form):
        fields = [f for r in form["registers"] for f in r["fields"]] if "registers" in form else word["operands"]
        limits = {f["name"]: f.get("maximum", (1 << f["width"]) - 1) for f in fields}
        # A field that names a scalar register stands for the whole value in that register.
        limits |= {r["field"]: (1 << 32) - 1 for r in word.get("register_operands", ()) if r["register_file"] == "scalar_register"}
        return limits | {d["name"]: d["maximum"] for d in word["operand_domains"]}

    def complete(self, key, values, extra=None):
        """Every field of a command: `values`, else what the first case that allows them needs, else zero."""
        form = self.forms[key]
        filled = ({(): dict(values)} for _ in form["cases"])
        found = next((v[()] for case, v in zip(form["cases"], filled) if satisfy(case, v)), values)
        row, selector = {**dict.fromkeys(self.fields[key], 0), **found}, form.get("selector")
        if selector:
            row[selector["field"]] = selector["value"]
        return {**row, **extra[1]} if extra and extra[0] == key else row

    def mover_for(self, memory, *, out, tested=None):
        """The move command that copies `memory` to the host or from it, or else to or from another memory.

        It is another one than the command being tested if the design has one, so that a mistake in that shows."""
        side, other = ("reads", "writes") if out else ("writes", "reads")
        found = []
        for key, form in self.forms.items():
            for case in (c for c in form["cases"] if c["op"] == "move"):
                (near,), (far,) = case[side], case[other]
                if near["memory"] == memory and near["format"] is None:
                    found.append((far["memory"] != "host", key == tested, len(found), Draft(self, key, case), near, far))
        return min(found)[3:] if found else None

    def loader(self, register):
        """The command, and its case, that loads a register file on its way to being used."""
        return next(((key, case) for key, form in self.forms.items() for case in form["cases"]
                     if any(t["through"] == register for t in tiles({"cases": [case]}, "reads"))), None)


class Generator:
    def __init__(self, design, *, seed, inputs, input_at, output_at, output_size):
        self.design, self.isa, self.random = design, Commands(design), random.Random(seed)
        self.inputs, self.input_at, self.output = inputs, input_at, range(output_at, output_at + output_size)

    def cases(self, each=8):
        """For every case of every command, `each` random programs, then others for the fields that these leave at zero:
        each field alone, and all fields of a register together. An operand that the spec forgets shows only when it
        has both rows and columns, and names rows that hold data."""
        for key, form in self.isa.forms.items():
            for case in () if is_setting(form) else form["cases"]:
                yield from (self.case(key, case) for _ in range(each))
                free = list(self.draft.unset())
                together = [(owner, {name: self.random.randint(1, min(8, most)) for name, most in fields.items() if most > 1})
                            for owner, fields in free]
                alone = [(owner, {name: value}) for owner, fields in free for name, most in fields.items()
                         for value in sorted({self.random.randint(1, most), most})]
                for extra in (*(e for e in together if e[1]), *alone):
                    try:
                        yield self.case(key, case, extra)
                    except (Abstained, Refuted):
                        pass  # the spec says that these values are not described, or not allowed

    def case(self, key, case=None, extra=None):
        self.steps, self.used, self.next_output, self.tested = [], {}, self.output.start, key
        case = case or self.random.choice(self.isa.forms[key]["cases"])
        for memory, store in self.isa.stores.items():  # the rows that an operand left at zero names must not hold zeros
            if not store["registers"] and self.isa.mover_for(memory, out=False):
                self.used[memory] = [range(store["lanes"])]
                self.transfer(memory, 0, store["lanes"], out=False)
        self.program(key, case, extra)
        op = f" ({case['op'] or 'undescribed'})" if len({c["op"] for c in self.isa.forms[key]["cases"]}) > 1 else ""
        name = f"{key}{op}" + (f" with {extra[0]} {', '.join(f'{k}={v}' for k, v in extra[1].items())}" if extra else "")
        return Case(name, self.steps, self.predict(self.steps), self.waits, self.target_step)

    def predict(self, steps):
        """Output offset -> byte, as the spec says, when each step waits for the one before. Notes which waits it needs."""
        machine, flying, self.waits = Memory(self.design, self.output), [], set()
        for at, step in enumerate(steps):
            for command, fields in step:
                touch = machine.touch(command, fields)
                if touch.write and touch.write.store and not any(p.store for p in touch.reads):
                    if any(touch.meets(load, [touch.write]) for load in flying):
                        self.waits.add(at)
                        flying = []
                    flying.append(touch)
                machine.issue(at, command, fields)
            machine.issue(at, None, {})
        return {at: self.byte(value) for at, value in machine.bytes.items()}

    # ---- one program ----

    def program(self, key, case, extra=None):
        """Fill what the command reads and the rows around what it writes, issue it, copy those rows out."""
        draft, (into,), local, shape, windows = Draft(self.isa, key, case), case["writes"], [], None, {}
        host = next((t for t in (*case["reads"], into) if isinstance(t, dict) and t["memory"] == "host"), None)
        for tile in case["reads"]:
            if not isinstance(tile, dict):
                draft.assign(tile, self.random.randint(0, 1) if isinstance(tile, list) and tile[0] == "==" else self.random.randint(1, 100))
        if case["op"] == "pool":
            windows, written = self.windows(draft, case["reads"][3:])
        for tile in case["reads"]:
            if isinstance(tile, dict) and tile is not host:
                if loader := self.isa.loader(tile["memory"]):
                    self.program(*loader)
                else:
                    *span, shape = self.tile(draft, tile, host, out=host is into, **windows)
                    local.append(span)
        if windows:
            shape = written, shape[1]
        if case["op"] in ("rescale", "pool"):
            draft.assign(case["reads"][1], int.from_bytes(struct.pack("<f", self.random.uniform(1, 2) * 2.0**self.random.randint(-24, 2)), "little"))
        if into is not host:
            *span, shape = self.tile(draft, into, host, out=host is into)
            local.append(span)
        if host:
            self.host(draft, host, local[-1][0], *shape, out=host is into, null=host["null_is_zero"])
        for memory, first, count in local:
            self.transfer(memory, first, count, out=False)
        self.target_step = len(self.steps)  # after any recursively generated producers
        self.steps.append(list(draft.commands(extra)))
        if into is not host:
            self.transfer(*local[-1], out=True)
        self.draft = draft

    def windows(self, draft, numbers):
        """Choose which windows to pool. Returns where the image has to fit, and how many rows the output spans."""
        *nodes, bank = numbers
        size, stride, *out = (self.random.randint(1, draft.limit(node, 3)) for node in (*nodes[:2], *nodes[4:6]))
        image, line = [(n - 1) * stride + size + self.random.randint(0, 1) for n in out], out[1] + self.random.randint(0, 2)
        for node, value in zip(nodes, (size, stride, *image, *out, line), strict=True):
            draft.assign(node, value)
        return {"pixels": image[0] * image[1], "bank": bank}, (out[0] - 1) * line + out[1]

    def tile(self, draft, tile, host, *, out, pixels=None, bank=None):
        """Choose where a local tile sits, or an image of so many ``pixels`` in one bank. Returns the rows around it and
        its shape."""
        memory = tile["memory"]
        store = self.isa.stores[memory]
        lanes, bits = store["lanes"], self.isa.bits[store["format"]]
        outer = self.isa.bits[host and host["format"] or store["format"]]  # of an element on the host side
        parts, step = self.isa.bits[tile["format"] or store["format"]] // bits, 1
        rows = pixels or (1 if host and host["rows"] == 1 else self.random.randint(1, draft.limit(tile["rows"], lanes)))
        wide = tile["block_stride"] is not None or host
        limit = self.isa.mover["store" if out else "load"]
        if host:  # a row of the host side must fit the data mover
            unit = limit["size_multiple"] * 8
            step = unit // gcd(unit, outer)
        most = draft.limit(tile["columns"], limit["max_row_bytes"] * 8 // outer if wide else lanes)
        if host and host["rows"] == 1:
            most = min(most, 4 * lanes)
        columns = step * self.random.choice((self.random.randint(1, most // step), most // step))
        if store["registers"]:
            rows, columns, touched = store["registers"], lanes // parts, store["registers"] * parts
        else:
            stride = self.random.randint(1, 3) if isinstance(tile["stride"], list) else tile["stride"] or 1
            block = rows + self.random.randint(0, 3) if isinstance(tile["block_stride"], list) else tile["block_stride"] or 1
            draft.assign(tile["stride"], stride)
            draft.assign(tile["block_stride"], block)
            touched = (rows - 1) * stride + 1 + (columns * parts - 1) // lanes * block
        guard = 0 if store["registers"] else GUARD
        first = self.free(memory, touched, guard, bank)
        draft.place(tile, first)
        draft.assign(tile["rows"], 1 if pixels else rows)
        draft.assign(tile["columns"], columns)
        draft.assign(tile["accumulate"], self.random.randint(0, 1))
        return memory, first - guard, touched + 2 * guard, (rows, columns)

    def free(self, memory, rows, guard, bank=None):
        """The first of `rows` rows that this case has not used yet."""
        store = self.isa.stores[memory]
        unit = store["registers"] or 1
        for _ in range(100):
            first = -(-self.random.randint(guard, store["rows"] - rows - guard) // unit) * unit
            span = range(first - guard, first + rows + guard)
            if bank and first % bank + rows > bank:
                continue
            if span.stop <= store["rows"] and all(span.stop <= u.start or u.stop <= span.start for u in self.used.get(memory, ())):
                self.used.setdefault(memory, []).append(span)
                return first
        raise Abstained(f"{memory} has no room left")

    def host(self, draft, tile, memory, rows, columns, *, out, null=False):
        """Place the host side of a move of rows x columns elements."""
        aligned = tile["aligned"] if isinstance(tile["aligned"], bool) else draft.values[()].get(tile["aligned"][1])
        size, align = self.isa.bits[tile["format"] or self.isa.stores[memory]["format"]] // 8, self.isa.mover["store" if out else "load"]["address_multiple"]
        align = lcm(align, size) if aligned else align
        stride = -(-size * columns // align) * align
        if isinstance(tile["stride"], list):
            stride += self.random.randint(0, 3) * align
        draft.assign(tile["stride"], stride)
        if tile["rows"] == 1:
            draft.assign(tile["columns"], columns * size)
        if out:
            at, self.next_output = self.next_output, self.next_output + rows * stride
        else:
            at = self.input_at + self.random.randint(0, (len(self.inputs) - rows * stride) // align) * align
            if null and tile["at"][-1] not in draft.values[()] and self.random.random() < 0.2:  # else the case needs an address
                at = 0
        draft.assign(tile["at"], at)

    def transfer(self, memory, first, count, *, out):
        """Copy whole rows between a memory and the host, through another memory if needed."""
        store, mover = self.isa.stores[memory], self.isa.mover_for(memory, out=out, tested=self.tested)
        if mover is None:
            raise Abstained(f"no described command moves {memory} {'to' if out else 'from'} the host")
        draft, near, far = mover
        unit, through = store["registers"] or 1, far["memory"]
        step = unit if unit > 1 else 1 if far["rows"] == 1 else draft.limit(near["rows"], store["lanes"])
        for row in range(first - first % unit, first + count, step):
            rows = step if unit > 1 else min(step, first + count - row)
            draft = Draft(self.isa, draft.key, draft.case)
            draft.place(near, row)
            draft.assign(near["rows"], rows)
            draft.assign(near["columns"], store["lanes"])
            draft.assign(near["block_stride"], rows)
            if through == "host":
                self.host(draft, far, memory, rows, store["lanes"], out=out)
                self.steps.append(list(draft.commands()))
                continue
            other = self.isa.stores[through]
            ratio = self.isa.bits[store["format"]] * store["lanes"] // (self.isa.bits[other["format"]] * other["lanes"])
            draft.place(far, 0)
            if not out:
                self.transfer(through, 0, rows * ratio, out=False)
            self.steps.append(list(draft.commands()))
            if out:
                self.transfer(through, 0, rows * ratio, out=True)

    # ---- predicted bytes ----

    def byte(self, value):
        part, value = value[1:] if isinstance(value, tuple) and value[0] == "part" else (0, value)
        number = self.number(value)
        return None if number is None else number >> 8 * part & 0xFF

    def number(self, value):
        """A result as a number, or None when it depends on something the spec gives no number for."""
        if isinstance(value, (Counter, frozenset)):
            total = 0
            for factors, count in dict(value).items():
                for factor in factors:
                    found = self.number(factor)
                    if found is None:
                        return None
                    count *= found
                total += count
            return total
        if value[0] == "host":
            at, size = value[1] - self.input_at, value[2]
            if not 0 <= at <= len(self.inputs) - size:
                return None
            return int.from_bytes(self.inputs[at:at + size], "little", signed=True)
        if value[0] == "apply" and value[1] == "rescale":
            number, factor, relu, bits = map(self.number, value[2:])
            return None if number is None else rescale(max(number, 0) if relu else number, scale_value(factor), bits)
        if value[0] == "apply" and value[1] == "maximum":
            found = [*map(self.number, value[2:])]
            return None if None in found else max(found)
        return value[1] if value[0] == "constant" else None


def altered(design):
    """(what changed, the design with it) for each fact in the spec about what a command does."""
    def changes(case):
        for at, (node, outcome) in enumerate(case["when"]):
            yield f"without {'' if outcome else 'not '}{_text(node)}", ("when",), [*case["when"][:at], *case["when"][at + 1:]]
            if node[0] == "<=":
                yield f"{_text(node)} plus one", ("when", at, 0, 2), node[2] + 1
        for side in ("reads", "writes"):
            for at, tile in enumerate(case[side]):
                if not isinstance(tile, dict):
                    yield f"{side} {_text(tile)} as 1", (side, at), 1
                    continue
                known = {name: value for name, value in tile.items() if value is not None and not isinstance(value, str)}
                flags = {"transposed": case["op"] == "matmul", "accumulate": side == "writes" and tile["memory"] != "host",
                         "null_is_zero": side == "reads" and tile["memory"] == "host", "aligned": side == "reads" and tile["memory"] == "host"}
                for name, value in known.items():
                    others = [["+", value, 1]] if name == "at" else [v for v in (True, False) if v is not value and flags[name]] if name in flags \
                        else [value + 1 if isinstance(value, int) else 1]
                    yield from ((f"{side} {tile['memory']} {name} as {_text(other)}", (side, at, name), other) for other in others)

    for key, _, _, form in commands(design.isa):
        for number, case in enumerate(form.get("cases", ())):
            for what, path, value in changes(case):
                other = copy.deepcopy(design)
                node = next(row for name, _, _, row in commands(other.isa) if name == key)["cases"][number]
                for part in path[:-1]:
                    node = node[part]
                node[path[-1]] = value
                yield f"{key} case {number}: {what}", other


def _text(node):
    if not isinstance(node, list):
        return str(node)
    if node[0] in ("this", "last"):
        return ".".join(map(str, node[node[0] == "this":]))
    if node[0] == "all":
        return " and ".join(f"{_text(field)}={value}" for field, value in node[1:])
    return f"{_text(node[1])} {node[0]} {_text(node[2])}"
