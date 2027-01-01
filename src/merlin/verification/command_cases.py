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
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from math import gcd, lcm

from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.isa.operands import (
    commands,
    is_setting,
    pool_inputs,
    references,
    results,
    satisfy,
    tiles,
)
from merlin.contracts.isa.stream import read_conflict, stream_rules
from merlin.contracts.numerics.declarations import BF16, E4M3
from merlin.contracts.numerics.readout import rescale, scale_value
from merlin.verification.command_stream import Abstained, Machine, Place, Refuted

GUARD = 2  # extra memory rows copied out on each side of what a command writes


@dataclass
class Case:
    name: str
    steps: list     # each step: the settings one command reads, then that command, as (command, field values)
    expected: dict  # output offset -> byte, or None where the spec gives no number
    waits: set      # the steps before which the host must wait, because an earlier load into the same rows may still run
    target_step: int  # the last command in this step is under test, even when setup uses the same command
    readbacks: tuple = ()  # separate host intervals to distinguish for a multi-output instruction


class Memory(Machine):
    """The checker's machine over one input and one output region of plain bytes."""

    def __init__(self, design, output, number):
        super().__init__(design)
        self.region, self.bytes = output, {}
        self.numerics, self.number = design.numerics, number
        self.design = design
        self.products_by_name = {}
        for name, mapping in design.software.get("mappings", {}).items():
            for stage in mapping["stages"]:
                if stage["role"] in ("first_product", "next_product"):
                    self.products_by_name.setdefault(stage["instruction"], set()).add(name)

    def join(self, parts):
        values = [self.number(p) for p in parts]
        if None in values:
            return self.padding()
        return "constant", sum((value & 255) << (8 * i) for i, value in enumerate(values))

    def _words(self, source):
        import numpy as np

        rows, cols = source.rows, source.columns or source.width
        read = self.reader(source, source.format, rows, cols)
        mask = (1 << self.bits[source.format]) - 1
        values = [self.number(read(r, c)) for r in range(rows) for c in range(cols)]
        if None in values:
            raise Abstained("input tile has unknown bytes")
        return np.array([v & mask for v in values], dtype=np.uint16).reshape(rows, cols)

    def _signed_product(self, rule, lhs, rhs, into):
        """Evaluate the partial sum before widening. A symbolic dot loses this boundary."""
        from merlin.contracts.numerics.arithmetic import ScalarEvaluator

        functions = self.numerics["functions"]
        mac, add = (ScalarEvaluator(functions[rule[role]]) for role in ("mac", "add"))
        rows, cols, depth = into.rows, into.columns, lhs.columns
        if None in (rows, cols, depth) or lhs.rows != rows or lhs.through or rhs.through:
            raise Abstained("signed product needs an explicit, unpadded tile")
        a, b = self.reader(lhs, None, rows, depth), self.reader(rhs, None, depth, cols)
        seed = self.reader(into, None, rows, cols) if into.accumulate else None

        def known(value):
            number = self.number(value)
            if number is None:
                raise Abstained("signed product reads unknown data")
            return number

        result = {}
        for i in range(rows):
            for j in range(cols):
                partial = 0
                for k in range(depth):
                    partial = mac(known(a(i, k)), known(b(k, j)), partial)
                result[i, j] = ("constant", add(known(seed(i, j)) if seed else 0, partial))
        dest = copy.copy(into)
        dest.accumulate = False
        self._output(dest, into.format, rows, cols, result)

    def _apply(self, command, op, sources, into):
        if op == "config":
            return
        case = self.active_case
        if op == "matmul" and self.numerics["formats"][into.format]["kind"] == "signed_integer":
            names = self.products_by_name.get(command.partition(".")[0], ())
            rules = {self.design.software["mappings"][name]["reduction"] for name in names}
            if len(rules) > 1:
                raise Abstained("ambiguous signed reduction policy")
            if rules:
                rule = self.numerics["reductions"][next(iter(rules))]
                if rule["unsupported"]:
                    raise Abstained(rule["unsupported"])
                # Keep the symbolic path when every signed prefix fits, including both minima.
                partial = self.bits[rule["partial_sum"]]
                magnitude = 1 << (self.bits[rule["operand"]] - 1)
                depth = sources[0].columns
                if partial < self.bits[into.format] and (depth is None or depth * magnitude**2 >= 1 << (partial - 1)):
                    return self._signed_product(rule, *sources, into)
        if op == "matmul" and self.numerics["formats"][into.format]["kind"] == "floating":
            from .tile_numerics import product

            names = self.products_by_name.get(command.partition(".")[0], set())
            if len(names) != 1:
                raise Abstained("floating product needs one reduction policy")
            result = product(self.design, next(iter(names)), *map(self._words, sources),
                             self._words(into) if into.accumulate else None)
            values = {(r, c): ("constant", int(result[r, c])) for r in range(into.rows) for c in range(into.columns)}
            dest = copy.copy(into)
            dest.accumulate = False
            self._output(dest, into.format, into.rows, into.columns, values)
            return
        if not (case.get("numerical") or case.get("block")):
            return super()._apply(command, op, sources, into)
        from .tile_numerics import evaluate, quantize_blocks

        shape = self.extent(sources, into)
        args = [self._words(src) if isinstance(src, Place) else src for src in sources]
        if block := case.get("block"):
            formats = self.numerics["formats"]
            if (not BF16.matches(formats[sources[0].format])
                    or formats[case["writes"][0]["format"]]["bits"] != 8):
                raise Abstained("unsupported block quantization formats")
            if op == "block_codes":
                self.block_results = quantize_blocks(args[0], self.numerics["policy"], self.block_shape,
                                                     block["elements"], block, self.codebook, self.number, driver=self.driver)
                if mirror := block.get("mirror"):
                    values = self.block_results[1].tobytes()
                    self.planes.setdefault(mirror, {}).update({i: ("constant", x) for i, x in enumerate(values)})
            result = self.block_results[int(op == "block_scales")].reshape(shape)
        else:
            result = evaluate(self.numerics, case["numerical"], args, shape)
        values = {(r, c): ("constant", int(result[r, c])) for r in range(shape[0]) for c in range(shape[1])}
        self._output(into, into.format, *shape, values)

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
        self.extents: dict[tuple, int] = {}
        self.axes: dict[tuple, tuple] = {}
        satisfy(case, self.values)
        for node in references(case if "block" in case else isa.forms[key]["cases"]):
            if node[0] == "last":
                if len(node) == 4 and isinstance(node[2], str):
                    self.values[()].setdefault(node[2], 0)
                    self.values.setdefault((node[1], self.values[()][node[2]]), {})
                else:
                    self.values.setdefault(tuple(node[1:-1]), {})
        self.most = {node[1][-1]: node[2] for node, outcome in case["when"] if node[0] == "<=" and outcome}

    def assign(self, node, value):
        """Set the fields under `node` so that it evaluates to `value`."""
        if not isinstance(node, list):
            return
        op, *rest = node
        if op in ("this", "last"):
            field = self._field(node)
            self.values.setdefault(field[1:-1], {})[field[-1]] = value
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

    def _field(self, node: list) -> tuple:
        """Resolve a bank selector before identifying equal fields across operands."""
        if node[0] == "last" and len(node) == 4 and isinstance(node[2], str):
            return node[0], node[1], self.values[()][node[2]], node[3]
        return tuple(node)

    def product_axes(self) -> None:
        """Choose a conforming (M, K) @ (K, N) -> (M, N) probe when both fields are explicit."""
        lhs, rhs = self.case["reads"]
        out, = self.case["writes"]
        for a, b in ((lhs["rows"], out["rows"]), (lhs["columns"], rhs["rows"]),
                     (rhs["columns"], out["columns"])):
            if not all(isinstance(node, list) and node[0] in ("this", "last") for node in (a, b)):
                continue  # A resident register product can have implicit or padded extents.
            x, y = self._field(a), self._field(b)
            left, right = self.axes.get(x, x), self.axes.get(y, y)
            self.axes = {key: left if group == right else group for key, group in self.axes.items()}
            self.axes[x] = self.axes[y] = left

    def requested(self, node: object, extra, default: int) -> int:
        """Apply a direct field override before reserving the physical rows it selects."""
        if not isinstance(node, list) or node[0] not in ("this", "last"):
            return default
        _, *scope, field = self._field(node)
        owner = self.owner(tuple(scope))
        request = extra[1] if extra and extra[0] == owner else {}
        return request.get(field, default)

    def transposed(self, tile, extra) -> bool:
        node = tile["transposed"]
        if type(node) is bool:
            return node
        if not isinstance(node, list) or node[0] not in ("this", "last"):
            raise Abstained("transpose mode is not a direct field")
        _, *scope, field = self._field(node)
        values = self.values.setdefault(tuple(scope), {})
        return bool(values.setdefault(field, self.requested(node, extra, 0)))

    def extent(self, node: object, proposed: int) -> int:
        """Bind a shared command or setting field once, before reserving any dependent rows."""
        if type(node) is int:
            return node
        if not isinstance(node, list) or node[0] not in ("this", "last"):
            return proposed
        key = self._field(node)
        value = self.extents.setdefault(self.axes.get(key, key), proposed)
        if value > self.limit(node, value):
            raise Abstained("shared tile extent exceeds the operand range")
        return value

    def adds_to_destination(self) -> bool:
        """A null (zero) source cannot witness addition into an existing destination."""
        add = self.case["writes"][0]["accumulate"]
        if isinstance(add, list) and add[0] == "this":
            return bool(self.values[()].get(add[1]))
        return bool(add)

    def place(self, tile, row):
        store = self.isa.stores[tile["memory"]]
        self.assign(tile["at"], row * store["unit"][1] // store["unit"][0])

    def placement_filter(self, tile: dict) -> Callable[[int], bool] | None:
        """Check physical read banks against already assigned source operands."""
        rule = self.isa.stream.get(self.key.partition(".")[0], {})
        at = tile["at"]
        if not rule.get("read_pairs") or not isinstance(at, list) or at[0] != "this":
            return None
        unit, step = self.isa.stores[tile["memory"]]["unit"]
        return lambda row: not read_conflict(rule, {**self.values[()], at[1]: row * step // unit})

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
        self.stream = stream_rules(design.isa)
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
        # Standalone commands cannot rely on a previously initialized bank.
        cases = [case for case in form["cases"] if "updates" not in case]
        filled = ({(): dict(values)} for _ in cases)
        found = next((v[()] for case, v in zip(cases, filled) if satisfy(case, v)), values)
        row, selector = {**dict.fromkeys(self.fields[key], 0), **found}, form.get("selector")
        if selector:
            row[selector["field"]] = selector["value"]
        return {**row, **extra[1]} if extra and extra[0] == key else row

    def mover_for(self, memory, *, out, tested=None):
        """First step of a shortest copy path to or from the host, avoiding cyclic routes."""
        side, other = ("reads", "writes") if out else ("writes", "reads")
        queue = deque([(memory, None)])
        visited = {memory}
        while queue:
            here, first = queue.popleft()
            for key in sorted(self.forms, key=lambda k: k == tested):
                for case in self.forms[key]["cases"]:
                    if case["op"] != "move":
                        continue
                    near, = case[side]
                    far, = case[other]
                    there = far["memory"]
                    if near["memory"] != here or near["format"] or there in visited:
                        continue
                    if tested and near["copy"]:
                        selector = near["copy"][-1]
                        if self.fixed[key].get(selector) != self.fixed[tested].get(selector):
                            continue
                    step = first or (key, case, near, far)
                    if there == "host":
                        op, rule, src, dst = step
                        return Draft(self, op, rule), src, dst
                    visited.add(there)
                    queue.append((there, step))
        return None

    def loader(self, register):
        """The command, and its case, that loads a register file on its way to being used."""
        return next(((key, case) for key, form in self.forms.items() for case in form["cases"]
                     if any(t["through"] == register for t in tiles({"cases": [case]}, "reads"))), None)


class Generator:
    def __init__(self, design, *, seed, inputs, input_at, output_at, output_size, driver=None):
        self.driver = driver
        self.witness = False
        self.input_cursor = None
        self.design, self.isa, self.random = design, Commands(design), random.Random(seed)
        self.inputs, self.input_at, self.output = inputs, input_at, range(output_at, output_at + output_size)
        nums = design.numerics
        self.float_probes = {stage["instruction"] for mapping in design.software.get("mappings", {}).values()
                             if E4M3.matches(nums["formats"][nums["reductions"][mapping["reduction"]]["operand"]])
                             for stage in mapping["stages"] if stage["role"] in ("load_weights", "first_product", "next_product")}
        if self.float_probes:
            # A finite normal input pool for both E4M3 lanes and BF16 seeds. Keep random raw bytes for other probes.
            n = len(inputs) // 2
            self.inputs = bytes((b & 128) | (32 + b % 48) for b in inputs[:n]) + inputs[n:]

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

    def case(self, key, case=None, extra=None, *, witness=False):
        """Witness programs aim for fully observable results. Fuzzing also samples padded windows and no-ops."""
        self.witness = witness
        self.steps, self.used, self.next_output, self.tested = [], {}, self.output.start, key
        case = case or self.random.choice(self.isa.forms[key]["cases"])
        self.readbacks = ()
        self.float_probe = key.partition(".")[0] in self.float_probes
        if not self._mapped_probe(key, case, extra):
            self._random_probe(key, case, extra)
        operations = {c.get("identity") or c["op"] for c in self.isa.forms[key]["cases"]}
        op = f" ({case.get('identity') or case['op'] or 'undescribed'})" if len(operations) > 1 else ""
        name = f"{key}{op}" + (f" with {extra[0]} {', '.join(f'{k}={v}' for k, v in extra[1].items())}" if extra else "")
        return Case(name, self.steps, self.predict(self.steps), self.waits, self.target_step, self.readbacks)

    def _random_probe(self, key, case, extra):
        for memory, store in self.isa.stores.items():  # the rows that an operand left at zero names must not hold zeros
            if store["registers"] and store["rows"] >= 4 * store["registers"]:
                self.used[memory] = [range(2 * store["registers"])]  # reserve a staging pair for indirect moves
            if not store["registers"] and self.isa.mover_for(memory, out=False):
                self.used[memory] = [range(store["lanes"])]
                self.transfer(memory, 0, store["lanes"], out=False)
        self.program(key, case, extra)

    def _fixed_stages(self, stages):
        """Resolve only unambiguous straight-line transfers and fixed-address products."""
        drafts = []
        for stage in stages:
            controls = stage.get("controls", ())
            choices = [k for k in self.isa.forms if k.partition(".")[0] == stage["instruction"]
                       and all(c.get("payload", "") == k.partition(".")[2] and "constant" in c for c in controls)]
            if len(choices) != 1 or len(self.isa.forms[choices[0]]["cases"]) != 1:
                return []
            name, = choices
            rule, = self.isa.forms[name]["cases"]
            if rule["op"] not in ("move", "matmul"):
                return []
            draft = Draft(self.isa, name, rule)
            draft.values[()].update({c["field"]: c["constant"] for c in controls})
            drafts.append(draft)
        fixed = [t for d in drafts if d.case["op"] == "matmul" for t in (*d.case["reads"], *d.case["writes"])]
        if not fixed or not all(type(t[f]) is int for t in fixed for f in ("at", "rows", "columns")):
            return []
        return drafts

    def _mapped_probe(self, key, case, extra):
        """Replay declared stages where literal local operands preclude random placement."""
        for mapping in self.design.software.get("mappings", {}).values():
            stages = mapping["stages"]
            if not any(s["instruction"] == key.partition(".")[0] for s in stages):
                continue
            drafts = self._fixed_stages(stages)
            positions = [i for i, d in enumerate(drafts) if d.key == key and d.case == case]
            if not positions:
                continue
            # Removing a later accumulating write exposes a defined old value.
            for i, draft in enumerate(drafts):
                target = i == positions[-1]
                if draft.case["op"] == "move":
                    src, = draft.case["reads"]
                    dst, = draft.case["writes"]
                    out = dst["memory"] == "host"
                    host, local = (dst, src) if out else (src, dst)
                    if host["memory"] != "host" or not all(type(local[f]) is int for f in ("rows", "columns")):
                        raise Abstained("mapped probe requires direct, fixed-shape transfers")
                    args = draft, host, local["memory"], local["rows"], local["columns"]
                    if target and not out:
                        # Initialize the same slot for the omission control.
                        self.host(*args, out=False)
                        self.steps.append(list(draft.commands()))
                    self.host(*args, out=out)
                if target:
                    self.draft, self.target_step = draft, len(self.steps)
                self.steps.append(list(draft.commands(extra if target else None)))
            return True
        return False

    def predict(self, steps):
        """Output offset -> byte, as the spec says, when each step waits for the one before. Notes which waits it needs."""
        machine, flying, self.waits = Memory(self.design, self.output, self.number), [], set()
        machine.driver = self.driver
        for at, step in enumerate(steps):
            for command, fields in step:
                touch = machine.touch(command, fields)
                if touch.write and touch.write.store and not any(p.store for p in touch.reads):
                    if any(touch.meets(load, touch.writes) for load in flying):
                        self.waits.add(at)
                        flying = []
                    flying.append(touch)
                machine.issue(at, command, fields)
            machine.issue(at, None, {})
        return {at: self.byte(value) for at, value in machine.bytes.items()}

    # ---- one program ----

    def program(self, key, case, extra=None):
        """Fill what the command reads and the rows around what it writes, issue it, copy those rows out."""
        if "block" in case:
            return self.block_program(key, case, extra)
        into = case["writes"][0]
        parallel = len(case["writes"]) > 1
        draft, local, shape, windows = Draft(self.isa, key, case), [], None, {}
        if self.witness and case["op"] == "matmul":
            draft.product_axes()
        transfers = case["reads"] if parallel else [*case["reads"], into]
        host = next((t for t in transfers if isinstance(t, dict) and t["memory"] == "host"), None)
        if parallel and host:
            raise Abstained("simultaneous host transfers need a shared input binding")
        for tile in case["reads"]:
            if not isinstance(tile, dict):
                draft.assign(tile, self.random.randint(0, 1) if isinstance(tile, list) and tile[0] == "==" else self.random.randint(1, 100))
        if case.get("numerical"):
            for ref in references(case["reads"]):
                if ref[0] == "last":
                    owner = self.isa.settings[ref[1]]
                    draft.assign(ref, self.isa.limits[owner][ref[-1]] // 2)
        if case["op"] == "pool":
            reads, padding = pool_inputs(case["reads"])
            windows, written = self.windows(draft, reads[3:], padding)
        for index, tile in enumerate(case["reads"]):
            if parallel and tile in case["reads"][:index]:
                continue
            if isinstance(tile, dict) and tile is not host:
                if loader := self.isa.loader(tile["memory"]):
                    self.program(*loader)
                else:
                    *span, shape = self.tile(draft, tile, host, out=host is into, extra=extra, **windows)
                    local.append(span)
        if windows:
            shape = written, shape[1]
        if case["op"] in ("rescale", "pool"):
            draft.assign(case["reads"][1], int.from_bytes(struct.pack("<f", self.random.uniform(1, 2) * 2.0**self.random.randint(-24, 2)), "little"))
        outputs = []
        for destination in case["writes"]:
            if parallel and destination["memory"] == "host":
                rows, columns = destination["rows"], destination["columns"]
                if not all(type(n) is int and n > 0 for n in (rows, columns)):
                    raise Abstained("a mixed readback needs fixed or block output geometry")
                start = self.next_output
                self.host(draft, destination, None, rows, columns, out=True)
                outputs.append((start - self.output.start, self.next_output - self.output.start))
            elif destination is not host:
                *span, shape = self.tile(draft, destination, host, out=False, extra=extra)
                local.append(span)
                outputs.append(span)
        if host:
            self.host(draft, host, local[-1][0], *shape, out=host is into, null=host["null_is_zero"])
        for memory, first, count in local:
            self.transfer(memory, first, count, out=False)
        self.target_step = len(self.steps)  # after any recursively generated producers
        self.steps.append(list(draft.commands(extra)))
        intervals = []
        for span in outputs:
            if len(span) == 2:  # host result already has a readback interval
                intervals.append(span)
                continue
            start = self.next_output
            if not self.isa.mover_for(span[0], out=True, tested=key):
                self.observe_consumer(key, span)
            else:
                self.transfer(*span, out=True)
            intervals.append((start - self.output.start, self.next_output - self.output.start))
        if len(intervals) > 1:
            self.readbacks = tuple(intervals)
        self.draft = draft

    def consumer_path(self, key, memory):
        """Search declared register consumers. Side inputs must themselves have a load path."""
        queue = deque([(key, memory, [])])
        visited = {(key, memory)}
        while queue:
            previous, here, path = queue.popleft()
            for name, form in self.isa.forms.items():
                for case in form["cases"]:
                    reads = case["reads"]
                    operands = reads + case["writes"]
                    if (not reads or case.get("block") or not satisfy(case, {(): {}})
                            or any(not isinstance(t, dict) or not self.isa.stores.get(t["memory"], {}).get("registers")
                                   for t in operands) or any(t["accumulate"] for t in case["writes"])):
                        continue
                    # Each simultaneous result depends only on its own slice of the inputs.
                    for output, (op, sources, dest) in enumerate(results(case, self.driver)):
                        if not dest or not (op or case.get("numerical")):
                            continue
                        there = dest["memory"]
                        if (name, there) in visited:
                            continue
                        for source in sources:
                            if source["memory"] != here:
                                continue
                            if source["copy"]:
                                selector = source["copy"][-1]
                                if self.isa.fixed[name].get(selector) != self.isa.fixed[previous].get(selector):
                                    continue
                            if any(not self.isa.mover_for(tile["memory"], out=False, tested=name)
                                   for tile in reads if tile != source):
                                continue
                            steps = [*path, (name, case, reads.index(source), output)]
                            if self.isa.mover_for(there, out=True, tested=name):
                                return steps
                            visited.add((name, there))
                            queue.append((name, there, steps))
                            break
        raise Abstained(f"no described consumer path from {memory} to the host")

    def observe_consumer(self, key, span):
        """Allocate disjoint side inputs and follow the selected chain to a readable result."""
        memory, first, _ = span
        for name, case, index, output in self.consumer_path(key, memory):
            draft = Draft(self.isa, name, case)
            reads = case["reads"]
            draft.place(reads[index], first)
            for i, tile in enumerate(reads):
                if tile == reads[index] or tile in reads[:i]:
                    continue
                address, rows = self._register_span(draft, tile)
                self.transfer(tile["memory"], address, rows, out=False)
            spans = [self._register_span(draft, tile) for tile in case["writes"]]
            first, count = spans[output]
            memory = case["writes"][output]["memory"]
            if not satisfy(case, draft.values):
                raise Abstained("register assignment violates consumer predicate")
            self.steps.append(list(draft.commands()))
        self.transfer(memory, first, count, out=True)

    def _register_span(self, draft, tile):
        memory = tile["memory"]
        store = self.isa.stores[memory]
        parts, remainder = divmod(self.isa.bits[tile["format"] or store["format"]], self.isa.bits[store["format"]])
        if not parts or remainder:
            raise Abstained("unknown register packing")
        count = store["registers"] * parts
        first = self.free(memory, count, 0, alignment=parts, allowed=draft.placement_filter(tile))
        draft.place(tile, first)
        return first, count

    def block_program(self, key, case, extra):
        """Choose the smallest legal multi-group shape and observe both local codes and host scales."""
        draft = Draft(self.isa, key, case)
        block = case["block"]
        from merlin.contracts.isa.access import RowBands

        default = lcm(block["row_step"], (block.get("tile") or 1) * block.get("packing", 1))
        m = draft.requested(block["rows"], extra, default)
        if m <= 0 or m % block["row_step"] or m % block["packing"]:
            raise Refuted("illegal block geometry")
        beat = block.get("column_step", block["elements"]) // block["elements"]
        groups = lcm(block["multiple"] // gcd(block["multiple"], m), beat)
        if block.get("tile") and groups == 1:
            groups = 2
        n = draft.requested(block["columns"], extra, groups * block["elements"])
        groups = n // block["elements"]
        if n <= 0 or n % (block["elements"] * beat) or m * groups % block["multiple"]:
            raise Refuted("illegal block geometry")
        if table := block.get("codebook"):
            draft.assign(table["base"], self.input_at)
            draft.assign(table["bits"], table["entry_width"])
            draft.assign(table["count"], 2)
            draft.assign(table["log_rows"], (m - 1).bit_length() - 1)
        if m * groups > block["limit"] or m > self.isa.mover["store"]["max_row_bytes"]:
            raise Abstained("no bounded scale tile fits")
        draft.assign(block["rows"], m)
        draft.assign(block["columns"], n)
        src = case["reads"][0]
        codes, scales = case["writes"]
        spans = []
        for tile in (src, codes):
            memory = tile["memory"]
            rows = m * n // tile["columns"]
            if tile is codes:
                # Initialize and read the reserved holes too, so stray writes are observable.
                rows = RowBands(m // block["packing"], n // tile["columns"], block.get("tile") or 1).capacity
            first = self.free(memory, rows, 0)
            draft.place(tile, first)
            self.transfer(memory, first, rows, out=False)
            spans.append((memory, first, rows))
        draft.assign(scales["at"], self.next_output)
        self.next_output += groups * m
        self.target_step = len(self.steps)
        self.steps.append(list(draft.commands(extra)))
        split = self.next_output - self.output.start
        self.transfer(*spans[1], out=True)
        self.readbacks = ((split, self.next_output - self.output.start), (0, split))
        self.draft = draft

    def windows(self, draft, numbers, padding):
        """Choose which windows to pool. Returns where the image has to fit, and how many rows the output spans."""
        *nodes, bank = numbers
        size, stride, *out = (self.random.randint(1, draft.limit(node, 3)) for node in (*nodes[:2], *nodes[4:6]))
        image = [(n - 1) * stride + size for n in out]
        if padding:
            for axis, field in enumerate(padding):
                before = self.random.randint(0, draft.limit(field, size - 1))
                after = self.random.randint(0, min(size - 1, image[axis] - before - 1))
                draft.assign(field, before)
                image[axis] -= before + after
        else:
            image = [n + self.random.randint(0, 1) for n in image]
        line = out[1] + self.random.randint(0, 2)
        for node, value in zip(nodes, (size, stride, *image, *out, line), strict=True):
            draft.assign(node, value)
        return {"pixels": image[0] * image[1], "bank": bank}, (out[0] - 1) * line + out[1]

    def tile(self, draft, tile, host, *, out, pixels=None, bank=None, extra=None):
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
            if not pixels:
                rows = draft.extent(tile["rows"], rows)
            columns = draft.extent(tile["columns"], columns)
            stride = (draft.extent(tile["stride"], draft.requested(tile["stride"], extra, self.random.randint(1, 3)))
                      if isinstance(tile["stride"], list) else tile["stride"] or 1)
            block = (draft.extent(tile["block_stride"], rows + self.random.randint(0, 3))
                     if isinstance(tile["block_stride"], list) else tile["block_stride"] or 1)
            draft.assign(tile["stride"], stride)
            draft.assign(tile["block_stride"], block)
            physical = (columns, rows) if draft.transposed(tile, extra) else (rows, columns)
            touched = (physical[0] - 1) * stride + 1 + (physical[1] * parts - 1) // lanes * block
        alignment = parts if store["registers"] else 1
        if not store["registers"] and not host and tile["rows"] is None and tile["columns"] is None:
            peers = [self.isa.stores[p["memory"]] for p in tiles({"cases": [draft.case]})
                     if p["memory"] in self.isa.stores and self.isa.stores[p["memory"]]["registers"]]
            if len(peers) == 1:
                alignment = touched = rows = peers[0]["registers"]
                columns = peers[0]["lanes"]
        guard = 0 if store["registers"] else GUARD
        first = self.free(memory, touched, guard, bank, alignment=alignment, allowed=draft.placement_filter(tile))
        draft.place(tile, first)
        draft.assign(tile["rows"], 1 if pixels else rows)
        draft.assign(tile["columns"], columns)
        draft.assign(tile["accumulate"], self.random.randint(0, 1))
        return memory, first - guard, touched + 2 * guard, (rows, columns)

    def free(self, memory, rows, guard, bank=None, *, alignment=1, allowed=None):
        """The first of `rows` rows that this case has not used yet."""
        store = self.isa.stores[memory]
        unit = (store["registers"] or 1) * alignment
        if rows + 2 * guard > store["rows"]:
            raise Abstained(f"{memory} cannot fit {rows} rows with {guard} guard rows on each side")
        for _ in range(100):
            first = -(-self.random.randint(guard, store["rows"] - rows - guard) // unit) * unit
            span = range(first - guard, first + rows + guard)
            if (bank and first % bank + rows > bank) or (allowed and not allowed(first)):
                continue
            if span.stop <= store["rows"] and all(span.stop <= u.start or u.stop <= span.start for u in self.used.get(memory, ())):
                self.used.setdefault(memory, []).append(span)
                return first
        # A random miss is not a capacity proof. Check the remaining aligned holes.
        candidates = RowLayout(store["rows"], bank).starts(
            rows, live=self.used.get(memory, ()), alignment=unit, guard=guard)
        first = next((start for start in candidates if allowed is None or allowed(start)), None)
        if first is None:
            detail = " satisfying the read ports" if allowed else ""
            raise Abstained(f"{memory} has no contiguous span of {rows} rows with alignment {unit}{detail}")
        self.used.setdefault(memory, []).append(range(first - guard, first + rows + guard))
        return first

    def host(self, draft, tile, memory, rows, columns, *, out, null=False):
        """Place the host side of a move of rows x columns elements."""
        aligned = tile["aligned"] if isinstance(tile["aligned"], bool) else draft.values[()].get(tile["aligned"][1])
        size, align = self.isa.bits[tile["format"] or self.isa.stores[memory]["format"]] // 8, self.isa.mover["store" if out else "load"]["address_multiple"]
        align = lcm(align, size) if aligned else align
        stride = -(-size * columns // align) * align
        if isinstance(tile["stride"], list):
            stride += self.random.randint(0, 3) * align
        draft.assign(tile["stride"], stride)
        if tile["rows"] == 1 and memory is not None:
            draft.assign(tile["columns"], columns * size)
        if out:
            at, self.next_output = self.next_output, self.next_output + rows * stride
        elif self.input_cursor is not None:
            at = self.input_at + self.input_cursor
            if at % align or stride != size * columns or self.input_cursor + rows * stride > len(self.inputs):
                raise Abstained("application panel needs aligned contiguous transfers")
            self.input_cursor += rows * stride
        else:
            size = len(self.inputs) // 2 if self.float_probe else len(self.inputs)
            at = self.input_at + self.random.randint(0, (size - rows * stride) // align) * align
            if null and tile["at"][-1] not in draft.values[()] and self.random.random() < 0.2:
                if not (self.witness and draft.case["op"] == "move" and draft.adds_to_destination()):
                    at = 0
        draft.assign(tile["at"], at)

    def _initialize_register(self, memory, first, count):
        """Seed a register with an overwrite when it has no input transfer."""
        for key, form in self.isa.forms.items():
            for case in form["cases"]:
                if len(case["writes"]) != 1 or case["op"] != "matmul":
                    continue
                dest, = case["writes"]
                if dest["memory"] != memory or dest["accumulate"] or dest["copy"]:
                    continue
                if any(not self.isa.stores.get(t["memory"], {}).get("registers") or t["copy"]
                       or not self.isa.mover_for(t["memory"], out=False, tested=self.tested) for t in case["reads"]):
                    continue
                if count != self.isa.stores[memory]["registers"]:
                    continue
                draft = Draft(self.isa, key, case)
                draft.place(dest, first)
                for tile in case["reads"]:
                    address, rows = self._register_span(draft, tile)
                    self.transfer(tile["memory"], address, rows, out=False)
                if not satisfy(case, draft.values):
                    raise Abstained("register assignment violates producer predicate")
                self.steps.append(list(draft.commands()))
                return True
        return False

    def transfer(self, memory, first, count, *, out):
        """Copy whole rows between a memory and the host, through another memory if needed."""
        store, mover = self.isa.stores[memory], self.isa.mover_for(memory, out=out, tested=self.tested)
        if mover is None:
            if not out and store["registers"] and self._initialize_register(memory, first, count):
                return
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
            ratio, remainder = divmod(self.isa.bits[store["format"]] * store["lanes"],
                                      self.isa.bits[other["format"]] * other["lanes"])
            if remainder or not ratio:
                raise Abstained("nonintegral staging row ratio")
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
        if value[0] == "part":
            word = self.number(value[2])
            return None if word is None else (word >> (value[1] * 8)) & 255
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
    if node[0] == "forward_rows":
        return f"forward_rows({', '.join(map(_text, node[1:]))})"
    return f"{_text(node[1])} {node[0]} {_text(node[2])}"
