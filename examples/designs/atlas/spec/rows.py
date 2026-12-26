"""Atlas BF16 row programs. Intermediates are raw words, including broadcast scalars."""

from .config import AtlasConfig

# A row reduction's second operand pads the last partial register pair.
_INVERSE_STD = [
    ["total", "VREDSUM_ROW_BF16", "squares", 0],
    ["variance", "VMUL_BF16", "total", "inv_n"],
    ["adjusted", "VADD_BF16", "variance", "epsilon"],
    ["root", "VSQRT", "adjusted"],
    ["scale", "VRECIP_BF16", "root"],
]

_EXP_FLOOR = 0xc300  # -128

_SIGMOID = [
    ["negative", "VSUB_BF16", 0, "x"],
    ["clamped", "VMAX_BF16", "negative", _EXP_FLOOR],
    ["exp", "VEXP", "clamped"],
    ["denominator", "VADD_BF16", 0x3f80, "exp"],
    ["gate", "VRECIP_BF16", "denominator"],
]

PROGRAMS = {
    "phase": {"inputs": ["x", "frequencies"], "stages": [["angle", "VMUL_BF16", "x", "frequencies"]]},
    "sigmoid": {"inputs": ["x"], "stages": _SIGMOID},
    "silu": {
        "inputs": ["x"],
        "stages": [*_SIGMOID, ["out", "VMUL_BF16", "x", "gate"]],
    },
    "gelu_tanh": {
        "inputs": ["x"],
        "stages": [
            ["square", "VMUL_BF16", "x", "x"],
            ["cube", "VMUL_BF16", "square", "x"],
            ["cubic", "VMUL_BF16", "cube", 0x3d37],  # 0.044715
            ["sum", "VADD_BF16", "x", "cubic"],
            ["scaled", "VMUL_BF16", "sum", 0x3f4c],  # sqrt(2/pi)
            ["tanh", "VTANH", "scaled"],
            ["shifted", "VADD_BF16", "tanh", 0x3f80],
            ["gate", "VMUL_BF16", "shifted", 0x3f00],
            ["out", "VMUL_BF16", "x", "gate"],
        ],
    },
    "residual_add": {
        "inputs": ["x", "residual"],
        "stages": [["out", "VADD_BF16", "x", "residual"]],
    },
    "rms_norm": {
        "inputs": ["x", "inv_n", "epsilon"],
        "stages": [
            ["squares", "VSQUARE_BF16", "x"],
            *_INVERSE_STD,
            ["out", "VMUL_BF16", "x", "scale"],
        ],
    },
    "layer_norm": {
        "inputs": ["x", "inv_n", "epsilon"],
        "stages": [
            ["sum", "VREDSUM_ROW_BF16", "x", 0],
            ["mean", "VMUL_BF16", "sum", "inv_n"],
            ["centered", "VSUB_BF16", "x", "mean"],
            ["squares", "VMUL_BF16", "centered", "centered"],
            *_INVERSE_STD,
            ["out", "VMUL_BF16", "centered", "scale"],
        ],
    },
    # VEXP can wrap for large negative inputs, including additive mask values.
    "softmax": {
        "inputs": ["x"],
        "stages": [
            ["peak", "VREDMAX_ROW_BF16", "x", 0xff80],
            ["shifted", "VSUB_BF16", "x", "peak"],
            ["clamped", "VMAX_BF16", "shifted", _EXP_FLOOR],
            ["exp", "VEXP", "clamped"],
            ["sum", "VREDSUM_ROW_BF16", "exp", 0],
            ["scale", "VRECIP_BF16", "sum"],
            ["out", "VMUL_BF16", "exp", "scale"],
        ],
    },
}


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
            total = _wide(groups)
            while total.shape[-1] > 1:
                total = total[..., ::2] + total[..., 1::2]
            x = _bits(total[..., 0])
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


def _lookup(op, words):
    import numpy as np

    from merlin.contracts.numerics.elementwise import reference_table
    from .nums import ELEMENTWISE

    return np.frombuffer(reference_table(ELEMENTWISE[op]), dtype="<u2")[words]


def _word(value):
    return int(_bits(value))


def lanes():
    """The tile of lane indices that a spanned row program reads."""
    import numpy as np

    tile = AtlasConfig().tile
    return np.tile(_bits(np.arange(tile, dtype=np.float32)), (tile, 1))


def _cumsum(width):
    """Spell the cumulative sums of rows that fit in one tile.

    For each lane the later lanes read +0, and one reduction adds the row pairwise in FP32 and rounds once. A maximum
    with -inf keeps a word and one with +inf hides it, so an infinity reaches only the sums that hold it. A NaN sum
    fills its row. Padded lanes read the last sum. The product that negates a row gives each NaN as 0x7fc0.
    """
    if not 0 < width <= AtlasConfig().tile:
        raise ValueError("cumsum: a spelled cumulative sum takes a row of one tile")
    stages, memo = [], {}

    def emit(instruction, *args):
        if (instruction, *args) not in memo:
            memo[instruction, *args] = f"t{len(stages)}"
            stages.append([memo[instruction, *args], f"{instruction}_BF16", *args])
        return memo[instruction, *args]

    def negate(value):
        return emit("VMUL", value, 0xbf80)

    out = before = None
    for lane in range(width):
        offset = emit("VSUB", emit("VMUL", "lanes", _word(4)), _word(4 * lane + 2))
        after = emit("VMUL", offset, 0x7f00)  # -inf up to this lane, +inf after it
        upto = negate(after)
        kept = negate(emit("VMAX", upto, 0x8000))  # -inf up to this lane, +0 after it
        total = emit("VREDSUM_ROW", emit("VMAX", negate(emit("VMAX", negate("x"), after)), kept), 0)
        if lane < width - 1:
            total = emit("VMAX", total, after)
        if lane:
            total = emit("VMAX", total, before)
        placed, before = negate(total), upto  # the negated sum in this lane, -inf in the others
        out = emit("VMAX", out, placed) if lane else placed
    return {"inputs": ["x", "lanes"], "stages": stages, "outputs": [emit("VSUB", 0, out)]}  # no sum is -0


def span(program, width):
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
    from .isa import atlas

    if program == "cumsum":
        return _cumsum(width)
    tile = AtlasConfig().tile
    count, tail = -(-width // tile), width % tile
    spec = PROGRAMS[program]
    first, *rest = spec["inputs"]
    if not any(atlas.vector_operations[stage[1]] in ("row_sum", "row_max") for stage in spec["stages"]):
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
        huge = emit("VMUL_BF16", emit("VMUL_BF16", apart, 0x7f00), 0x7f00)
        below = emit("VRECIP_BF16", emit("VMUL_BF16", huge, 0xbf80))
        return huge, below, emit("VADD_BF16", below, 0)

    def select(value, kept, other):
        """Keep the lanes where kept is -inf, and read the other lanes of other."""
        flipped = emit("VMAX_BF16", emit("VMUL_BF16", value, 0xbf80), kept)
        return emit("VMAX_BF16", emit("VMUL_BF16", flipped, 0xbf80), other)

    def place(partial, lane):  # the partial at lane, and -0 elsewhere
        offset = emit("VSUB_BF16", "lanes", _word(lane))
        _, below, above = masks(emit("VMUL_BF16", offset, offset))
        return select(partial, above, below)

    def reduce(instruction, parts, pad):
        maximum = atlas.vector_operations[instruction] == "row_max"
        if pad != (0xff80 if maximum else 0):
            raise ValueError(f"{program}: a spelled row pads a sum with +0 and a maximum with -inf")
        parts = list(parts)
        if tail:  # padded lanes read the padding word
            huge, below, above = masks(emit("VMAX_BF16", emit("VSUB_BF16", "lanes", _word(tail - 0.5)), 0))
            if maximum:
                flipped = emit("VMUL_BF16", parts[-1], 0xbf80)
                flipped = emit("VMAX_BF16", flipped, emit("VADD_BF16", huge, below))
                parts[-1] = emit("VMUL_BF16", flipped, 0xbf80)
            else:
                parts[-1] = select(parts[-1], below, above)
        partials = [emit(instruction, part, pad) for part in parts]
        if maximum:  # every lane of a partial holds it
            for partial in partials[1:]:
                partials[0] = emit("VMAX_BF16", partials[0], partial)
            return partials[0]
        while len(partials) > 1:
            groups, partials = [partials[i:i + tile] for i in range(0, len(partials), tile)], []
            for group in groups:
                total = place(group[0], 0)
                for lane, partial in enumerate(group[1:], 1):
                    total = emit("VADD_BF16", total, place(partial, lane))
                if len(group) < tile:
                    total = emit("VADD_BF16", total, 0)  # unused lanes read +0
                partials.append(emit(instruction, total, pad))
        return partials[0]

    values = {first: [f"{first}{i}" for i in range(count)], "inv_n": [_word(1.0 / width)] * count}
    values.update((name, [name] * count) for name in rest if name != "inv_n")
    for name, instruction, *args in spec["stages"]:
        operands = [values[v] if isinstance(v, str) else [v] * count for v in args]
        if atlas.vector_operations[instruction] in ("row_sum", "row_max"):
            values[name] = [reduce(instruction, operands[0], args[1])] * count
        else:
            values[name] = [emit(instruction, *column) for column in zip(*operands)]
    used = {v for stage in stages for v in stage[2:]}
    inputs = [*values[first], *(["lanes"] if "lanes" in used else []),
              *(name for name in rest if name != "inv_n")]
    return {"inputs": inputs, "stages": stages, "outputs": values[spec["stages"][-1][0]]}


def evaluate(program, data, **operands):
    """Execute a row program, a spelled program from span, or a unary table on CPU FP32 or raw BF16 rows."""
    import numpy as np

    from .isa import atlas
    from .nums import TABLES

    if isinstance(program, str) and program in TABLES:
        if operands:
            raise ValueError(f"{program} expects one input")
        return _lookup(program, _operand("x", data))
    spec = program if isinstance(program, dict) else PROGRAMS[program]
    first, *rest = spec["inputs"]
    expected = set(rest) - {"inv_n"}
    if operands.keys() != expected:
        raise ValueError(f"{program} expects inputs {[first, *sorted(expected)]}")
    operands[first] = data
    values = {name: _operand(name, value) for name, value in operands.items()}
    if "inv_n" in rest:
        values["inv_n"] = _bits(1.0 / data.shape[-1])
    width = AtlasConfig().tile
    with np.errstate(invalid="ignore", over="ignore"):
        for name, instruction, *inputs in spec["stages"]:
            op = atlas.vector_operations[instruction]
            a, *rhs = [values[v] if isinstance(v, str) else np.uint16(v) for v in inputs]
            if op in ("row_sum", "row_max"):
                value = _reduce(a, rhs[0], width, maximum=op == "row_max")
            elif op == "maximum":
                value = np.where(_key(a) > _key(rhs[0]), a, rhs[0])
            elif op in ("add", "sub", "mul"):
                fn = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[op]
                value = _bits(fn(_wide(a), _wide(rhs[0])), truncate=op != "mul")
            else:
                value = _lookup(op, a)
            values[name] = value
    return tuple(values[name] for name in spec["outputs"]) if "outputs" in spec else value
