"""Interpret and expand BF16 row programs using the selected lane mappings."""

from merlin.contracts.numerics.elementwise import reference_table


def _wide(x):
    import numpy as np

    return (np.asarray(x, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def _bits(x, *, truncate=False):
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    if not truncate:
        bits = bits + np.uint32(0x7fff) + ((bits >> 16) & 1)
    return np.where(np.isnan(x), 0x7fc0, bits >> 16).astype(np.uint16)


def _key(x):
    import numpy as np

    return np.where(x & 0x8000, ~x, x ^ 0x8000)


def _tree_sum(words):
    """Accumulate adjacent pairs in FP32. The caller selects the BF16 rounding point."""
    total = _wide(words)
    while total.shape[-1] > 1:
        total = total[..., ::2] + total[..., 1::2]
    return total[..., 0]


def _reduce(x, pad, width, *, maximum):
    import numpy as np

    while x.shape[-1] > 1:
        tail = -x.shape[-1] % width
        if tail:
            x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, tail)], constant_values=pad)
        groups = x.reshape(*x.shape[:-1], -1, width)
        if maximum:
            key = _key(groups).max(axis=-1)
            x = np.where(key & 0x8000, key ^ 0x8000, ~key)
        else:
            x = _bits(_tree_sum(groups))
    return x


def _operand(name, value):
    import numpy as np

    if name == "epsilon":
        if type(value) is not float or not np.isfinite(value) or value < 0:
            raise ValueError("expected a finite nonnegative normalization epsilon")
        return _bits(value)
    if (not isinstance(value, np.ndarray) or value.dtype not in (np.float32, np.uint16)
            or not value.ndim or not value.size):
        raise ValueError("expected nonempty FP32 or BF16 rows")
    return _bits(value) if value.dtype == np.float32 else value


def _word(value):
    return int(_bits(value))


class RowPrograms:
    """Resolve operations by semantic role. Reject ambiguous tile widths and opcodes."""

    bits = staticmethod(_bits)
    wide = staticmethod(_wide)

    def __init__(self, design):
        self.rules = design.numerics["elementwise"]
        self.programs = design.software["row_programs"]
        self.instructions, self.operations, self.semantics = {}, {}, {}
        widths = set()
        for mapping in design.software["elementwise_mappings"].values():
            key = mapping["semantics"]
            rule = self.rules[key]
            if rule["rounding"] == "function" or len(rule["operations"]) != 1:
                continue
            op, = rule["operations"]
            if op not in {"row_sum_f32_tree_broadcast", "row_max_total_broadcast", "maximum",
                          "add", "subtract", "multiply"} and rule["rounding"] != "table":
                continue
            instruction = mapping["instruction"]["id"]
            if op in self.instructions or instruction in self.operations:
                raise ValueError(f"ambiguous row operation {op}")
            if rule.get("nan", 0x7fc0) != 0x7fc0:
                raise ValueError("row arithmetic requires canonical quiet NaN")
            self.instructions[op] = instruction
            self.operations[instruction] = op
            self.semantics[instruction] = key
            widths.add(mapping["columns"])
        if len(widths) != 1:
            raise ValueError("expected one common row width")
        self.tile, = widths
        if self.tile < 2 or self.tile & (self.tile - 1):
            raise ValueError("pairwise reduction requires power-of-two rows")

    def lookup(self, key, words):
        import numpy as np

        return np.frombuffer(reference_table(self.rules[key]), dtype="<u2")[words]

    def lanes(self):
        """The tile of lane indices that a spanned row program reads."""
        import numpy as np

        tile = self.tile
        return np.tile(_bits(np.arange(tile, dtype=np.float32)), (tile, 1))


    def _cumsum(self, width):
        """Spell the cumulative sums of rows that fit in one tile.

        For each lane the later lanes read +0, and one reduction adds the row pairwise in FP32 and rounds once. A maximum
        with -inf keeps a word and one with +inf hides it, so an infinity reaches only the sums that hold it. A NaN sum
        fills its row. Padded lanes read the last sum. The product that negates a row gives each NaN as 0x7fc0.
        """
        if not 0 < width <= self.tile:
            raise ValueError("cumsum: a spelled cumulative sum takes a row of one tile")
        stages, memo = [], {}

        def emit(instruction, *args):
            if (instruction, *args) not in memo:
                memo[instruction, *args] = f"t{len(stages)}"
                stages.append([memo[instruction, *args], instruction, *args])
            return memo[instruction, *args]

        def negate(value):
            return emit(self.instructions["multiply"], value, 0xbf80)

        out = before = None
        for lane in range(width):
            offset = emit(self.instructions["subtract"], emit(self.instructions["multiply"], "lanes", _word(4)), _word(4 * lane + 2))
            after = emit(self.instructions["multiply"], offset, 0x7f00)  # -inf up to this lane, +inf after it
            upto = negate(after)
            kept = negate(emit(self.instructions["maximum"], upto, 0x8000))  # -inf up to this lane, +0 after it
            total = emit(self.instructions["row_sum_f32_tree_broadcast"], emit(self.instructions["maximum"], negate(emit(self.instructions["maximum"], negate("x"), after)), kept), 0)
            if lane < width - 1:
                total = emit(self.instructions["maximum"], total, after)
            if lane:
                total = emit(self.instructions["maximum"], total, before)
            placed, before = negate(total), upto  # the negated sum in this lane, -inf in the others
            out = emit(self.instructions["maximum"], out, placed) if lane else placed
        return {"inputs": ["x", "lanes"], "stages": stages, "outputs": [emit(self.instructions["subtract"], 0, out)]}  # no sum is -0


    def span(self, program, width):
        """Spell a row program over the complete tiles that hold one logical row of width lanes.

        Padded lanes hold +0, and read the padding word in each reduction. A sum
        reduces every tile, places the partials one per lane of a further tile, and
        reduces that, as evaluate does for a wide row. Masks come from the lanes tile and keep every word: a negated maximum
        with -inf on kept lanes acts as a minimum, so the other lanes read one word.

        The logical lanes equal evaluate of the program on the logical row, except
        in a softmax row that holds a negative NaN when width is no multiple of the
        tile. Negation makes that NaN positive, so it becomes the maximum.
        A cumsum has no program for a logical row and fits in one tile.
        """

        if program == "cumsum":
            return self._cumsum(width)
        tile = self.tile
        count, tail = -(-width // tile), width % tile
        spec = self.programs[program]
        first, *rest = spec["inputs"]
        if not any(self.operations[stage[1]] in ("row_sum_f32_tree_broadcast", "row_max_total_broadcast") for stage in spec["stages"]):
            raise ValueError(f"{program} reduces no row")
        if width < 2:  # evaluate adds no +0 to a one-lane sum, so LayerNorm of -0 would differ in sign
            raise ValueError(f"{program}: a padded row of one lane can change the sign of zero")
        stages, memo = [], {}

        def emit(instruction, *args):
            if (instruction, *args) not in memo:
                memo[instruction, *args] = f"t{len(stages)}"
                stages.append([memo[instruction, *args], instruction, *args])
            return memo[instruction, *args]

        def masks(apart):
            """+0, -inf, and -inf where apart is +0, and +inf, -0, and +0 where it is at least 1/2."""
            huge = emit(self.instructions["multiply"], emit(self.instructions["multiply"], apart, 0x7f00), 0x7f00)
            below = emit(self.instructions["reciprocal"], emit(self.instructions["multiply"], huge, 0xbf80))
            return huge, below, emit(self.instructions["add"], below, 0)

        def select(value, kept, other):
            """Keep the lanes where kept is -inf, and read the other lanes of other."""
            flipped = emit(self.instructions["maximum"], emit(self.instructions["multiply"], value, 0xbf80), kept)
            return emit(self.instructions["maximum"], emit(self.instructions["multiply"], flipped, 0xbf80), other)

        def place(partial, lane):  # the partial at lane, and -0 elsewhere
            offset = emit(self.instructions["subtract"], "lanes", _word(lane))
            _, below, above = masks(emit(self.instructions["multiply"], offset, offset))
            return select(partial, above, below)

        def reduce(instruction, parts, pad):
            maximum = self.operations[instruction] == "row_max_total_broadcast"
            if pad != (0xff80 if maximum else 0):
                raise ValueError(f"{program}: a spelled row pads a sum with +0 and a maximum with -inf")
            parts = list(parts)
            if tail:  # padded lanes read the padding word
                huge, below, above = masks(emit(self.instructions["maximum"], emit(self.instructions["subtract"], "lanes", _word(tail - 0.5)), 0))
                if maximum:
                    flipped = emit(self.instructions["multiply"], parts[-1], 0xbf80)
                    flipped = emit(self.instructions["maximum"], flipped, emit(self.instructions["add"], huge, below))
                    parts[-1] = emit(self.instructions["multiply"], flipped, 0xbf80)
                else:
                    parts[-1] = select(parts[-1], below, above)
            partials = [emit(instruction, part, pad) for part in parts]
            if maximum:  # every lane of a partial holds it
                for partial in partials[1:]:
                    partials[0] = emit(self.instructions["maximum"], partials[0], partial)
                return partials[0]
            while len(partials) > 1:
                groups, partials = [partials[i:i + tile] for i in range(0, len(partials), tile)], []
                for group in groups:
                    total = place(group[0], 0)
                    for lane, partial in enumerate(group[1:], 1):
                        total = emit(self.instructions["add"], total, place(partial, lane))
                    if len(group) < tile:
                        total = emit(self.instructions["add"], total, 0)  # unused lanes read +0
                    partials.append(emit(instruction, total, pad))
            return partials[0]

        values = {first: [f"{first}{i}" for i in range(count)], "inv_n": [_word(1.0 / width)] * count}
        values.update((name, [name] * count) for name in rest if name != "inv_n")
        for name, instruction, *args in spec["stages"]:
            operands = [values[v] if isinstance(v, str) else [v] * count for v in args]
            if self.operations[instruction] in ("row_sum_f32_tree_broadcast", "row_max_total_broadcast"):
                values[name] = [reduce(instruction, operands[0], args[1])] * count
            else:
                values[name] = [emit(instruction, *column) for column in zip(*operands)]
        used = {v for stage in stages for v in stage[2:]}
        inputs = [*values[first], *(["lanes"] if "lanes" in used else []),
                  *(name for name in rest if name != "inv_n")]
        return {"inputs": inputs, "stages": stages, "outputs": values[spec["stages"][-1][0]]}


    def evaluate(self, program, data, **operands):
        """Execute a row program, a spelled program from span, or a unary table on CPU FP32 or raw BF16 rows."""
        import numpy as np


        if isinstance(program, str) and self.rules.get(program, {}).get("rounding") == "table":
            if operands:
                raise ValueError(f"{program} expects one input")
            return self.lookup(program, _operand("x", data))
        spec = program if isinstance(program, dict) else self.programs[program]
        first, *rest = spec["inputs"]
        expected = set(rest) - {"inv_n"}
        if operands.keys() != expected:
            raise ValueError(f"{program} expects inputs {[first, *sorted(expected)]}")
        operands[first] = data
        values = {name: _operand(name, value) for name, value in operands.items()}
        if "inv_n" in rest:
            values["inv_n"] = _bits(1.0 / data.shape[-1])
        width = self.tile
        with np.errstate(invalid="ignore", over="ignore"):
            for name, instruction, *inputs in spec["stages"]:
                op = self.operations[instruction]
                a, *rhs = [values[v] if isinstance(v, str) else np.uint16(v) for v in inputs]
                if op in ("row_sum_f32_tree_broadcast", "row_max_total_broadcast"):
                    value = _reduce(a, rhs[0], width, maximum=op == "row_max_total_broadcast")
                elif op == "maximum":
                    value = np.where(_key(a) > _key(rhs[0]), a, rhs[0])
                elif op in ("add", "subtract", "multiply"):
                    fn = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}[op]
                    value = _bits(fn(_wide(a), _wide(rhs[0])), truncate=self.rules[self.semantics[instruction]]["rounding"] == "truncate")
                else:
                    value = self.lookup(self.semantics[instruction], a)
                values[name] = value
        return tuple(values[name] for name in spec["outputs"]) if "outputs" in spec else value
