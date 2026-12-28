"""Concrete raw-word execution of instruction equations for observable command probes."""

from functools import lru_cache

from merlin.contracts.numerics.arithmetic import ScalarEvaluator
from merlin.contracts.numerics.elementwise import reference_table

from .command_stream import Abstained
from .row_programs import _bits, _key, _reduce, _wide


def quantize_blocks(words, policy, shape, elements, block=None, table=None, read=None):
    """Scale each group before rounding and packing. Scale bytes are stored by block then row."""
    import numpy as np


    scale = policy["operand_scale"]
    if scale["codec"] != "E8M0" or scale["elements"] != elements:
        raise Abstained("incompatible block scale policy")
    m, n = shape
    x = _wide(words).reshape(m, n // elements, elements)
    with np.errstate(all="ignore"):
        peak = np.maximum(np.abs(x).max(-1), scale["minimum_absmax"])
        exponent = np.frexp(peak)[1] - 1 - scale["exponent_shift"]
        codes = np.clip(exponent + scale["bias"], 0, scale["nonfinite_code"] - 1)
        factors = np.ldexp(np.ones_like(peak), codes - scale["bias"])
        y = x / np.where(np.isfinite(peak), factors, np.where(np.isnan(peak), np.float32(np.nan), peak))[..., None]
        codes = np.where(np.isfinite(peak), codes, scale["nonfinite_code"])
        return _encoded(y, block or {}, table, read), codes.T.astype("u1")


def _nearest(grid, mag):
    import numpy as np

    hi = np.searchsorted(grid, mag).clip(1, len(grid) - 1)
    midpoint = (grid[hi - 1] + grid[hi]) / 2
    return hi - ((mag < midpoint) | ((mag == midpoint) & (hi % 2 == 1)))


def _indices(y, table, read):
    """Round to E3M2, then minimize unsigned fixed-width magnitude distance with signed operands."""
    import numpy as np

    if not table or table["bits"] != 6 or table["entries"] != 16:
        raise Abstained("requires 16 six-bit entries")
    m = y.shape[0]
    indexes = np.arange(m) >> table["log_rows"]
    books = []
    for index in range(int(indexes[-1]) + 1):
        word = read(("host", table["base"] + 12 * index, 12))
        if word is None:
            raise Abstained("unknown lookup table")
        books.append([(word >> (6 * i)) & 63 for i in range(16)])
    positive = np.arange(32)
    exponent = positive >> 2
    grid = np.where(exponent, (4 + (positive & 3)) << (exponent - 1).clip(0), positive)
    distance = grid & ((1 << table["distance_bits"]) - 1)
    keys = np.concatenate([distance, -distance])
    query = _nearest(grid / 16, np.where(np.isfinite(y), np.abs(y), 0)) | (np.signbit(y) << 5)
    candidates = keys[np.array(books)[indexes]]
    return np.abs(keys[query][..., None] - candidates[:, None, None, :]).argmin(-1)


def _encoded(y, block, table, read):
    import numpy as np

    from merlin.contracts.numerics.mx_block import _e4m3

    codec = block.get("codec", "e4m3fn")
    if codec == "e4m3fn":
        grid = np.array([a * 2.0**b for a, b in map(_e4m3, range(127))])
        values = np.where(np.isnan(y), 127, _nearest(grid, np.abs(y)) | (np.signbit(y).astype(int) << 7))
    elif codec in ("e2m1_via_e3m1", "e3m2_index"):
        sign = np.signbit(y).astype(int)
        y = _wide(_bits(y))
        if codec == "e3m2_index":
            lanes = _indices(y, table, read)
        else:
            # The intermediate E3M1 rounding changes the boundaries from direct E2M1 conversion.
            a = np.abs(y)
            if np.any(a >= 2):
                raise Abstained("expected block-normalized magnitudes below two")
            mag = np.select([a <= .3125, a <= .625, a <= 1.25, a < 1.75], [0, 1, 2, 3], 4)
            lanes = np.where(np.isnan(y), 7 | (sign << 3), mag | (((mag != 0) & np.signbit(y)).astype(int) << 3))
        values = lanes[::2] | (lanes[1::2] << 4)
    else:
        raise Abstained("unsupported block code format")
    if tile := block.get("tile"):
        values = values.reshape(values.shape[0] // tile, tile, -1, tile).transpose(0, 2, 1, 3)
    return values.astype("u1")


@lru_cache(maxsize=32)
def _table(digest, sign_insensitive):
    """The words of a checked table. The digest names the content, so one read is enough."""
    import numpy as np

    return np.frombuffer(reference_table({"sha256": digest, "sign_insensitive": sign_insensitive}), dtype="<u2")


def evaluate(numerics, spec, args, shape):
    """Apply only a directly bound rule. A program containing the instruction is insufficient."""
    import numpy as np

    rule = numerics["elementwise"][spec["rule"]] if "rule" in spec else spec
    op, = rule["operations"]
    x, *rest = args
    if spec.get("vertical_input"):
        x = np.concatenate(np.hsplit(x, 2))
    with np.errstate(all="ignore"):
        if rule["rounding"] == "function":
            fn = ScalarEvaluator(numerics["functions"][rule["function"]])
            y = np.vectorize(fn, otypes=[np.uint16])(x, *rest)
        elif rule["rounding"] == "table":
            y = _table(rule["sha256"], rule.get("sign_insensitive", False))[x]
        elif op in ("add", "subtract", "multiply"):
            if rule["rounding"] not in ("truncate", "nearest_even"):
                raise Abstained("unrecognized arithmetic rounding")
            fn = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}[op]
            y = _bits(fn(_wide(x), _wide(rest[0])), truncate=rule["rounding"] == "truncate")
        elif op in ("maximum", "minimum"):
            select = np.greater if op == "maximum" else np.less
            y = np.where(select(_key(x), _key(rest[0])), x, rest[0])
        elif op == "row_sum_f32_tree_broadcast":
            if x.shape[1] & (x.shape[1] - 1):
                raise Abstained("balanced reduction requires a power of two")
            y = np.broadcast_to(_reduce(x, 0, x.shape[1], maximum=False), x.shape)
        elif op == "column_sum_f32_sequential":
            y = np.broadcast_to(_bits(np.add.accumulate(_wide(x), axis=0)[-1], truncate=True), x.shape)
        elif op in ("row_max_total_broadcast", "row_min_total_broadcast",
                    "column_max_total_broadcast", "column_min_total_broadcast"):
            axis = 0 if op.startswith("column") else 1
            best = np.argmax if "_max_" in op else np.argmin
            index = best(_key(x), axis=axis, keepdims=True)
            y = np.broadcast_to(np.take_along_axis(x, index, axis=axis), x.shape)
        elif op == "transpose_e4m3":
            y = x.T
        elif op in ("fill_all", "fill_row", "fill_col", "fill_one"):
            y = np.zeros(shape, dtype=np.uint16)
            y[:1 if op in ("fill_row", "fill_one") else None, :1 if op in ("fill_col", "fill_one") else None] = x
        else:
            raise Abstained(f"no numerical evaluator for {op}")
    if spec.get("vertical_output"):
        y = np.hstack(np.vsplit(y.reshape(shape[0] * 2, shape[1] // 2), 2))
    if y.size != shape[0] * shape[1]:
        raise Abstained("numerical result does not fill destination")
    return y.reshape(shape)


def product(design, mapping, lhs, rhs, seed):
    """Use the existing executable tile contract, including its admission checks and seed policy."""
    import numpy as np
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile

    seeds = () if seed is None else (seed.astype("<u2").tobytes(),)
    if lhs.max() > 255 or rhs.max() > 255:
        raise Abstained("expected byte-encoded tile operands")
    raw = evaluate_virtual_tile(design, mapping, lhs.astype("u1").tobytes(), rhs.T.astype("u1").tobytes(), *seeds)
    return np.frombuffer(raw, dtype="<u2").reshape(lhs.shape[0], rhs.shape[1])


def matrix_product(design, mapping, lhs, rhs):
    """The BF16 words of an FP8 product of any size, [m, k] by [k, n], cut into the tiles of the mapping.

    Zeros fill up the last tiles, and the sums continue over k from tile to tile. Every block scale is one.
    """
    import numpy as np
    from merlin.contracts.dialects.virtual import evaluate_panels, virtual_tile_signatures

    signature = virtual_tile_signatures(design)[mapping]
    (m, n, k), rows, columns = signature.mnk, len(lhs), rhs.shape[1]
    depth = -len(rhs) % k
    lhs, rhs = np.pad(lhs, ((0, -rows % m), (0, depth))), np.pad(rhs, ((0, depth), (0, -columns % n)))
    words = np.empty((len(lhs), rhs.shape[1]), "<u2")

    def panel(left, right):
        if signature.lane_precision:
            one = design.numerics["policy"]["operand_scale"]["bias"]
            left, right = (np.pad(tile, pad, constant_values=one) for tile, pad in (
                (left, ((0, 0), (0, 1))), (right, ((0, 1), (0, 0)))))
        return left.tobytes(), (right.T if signature.transposed else right).tobytes()

    for i in range(0, len(lhs), m):
        for j in range(0, rhs.shape[1], n):
            panels = (panel(lhs[i:i + m, s:s + k], rhs[s:s + k, j:j + n]) for s in range(0, len(rhs), k))
            words[i:i + m, j:j + n] = np.frombuffer(evaluate_panels(design, mapping, panels), "<u2").reshape(m, n)
    return words[:rows, :columns]
