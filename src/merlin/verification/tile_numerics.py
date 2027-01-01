"""Concrete raw-word execution of instruction equations for observable command probes."""

from merlin.contracts.numerics.arithmetic import ScalarEvaluator
from merlin.contracts.numerics.elementwise import BINARY, ROWS, reference_table

from .command_stream import Abstained
from .row_programs import _bits, _key, _reduce, _tree_sum, _wide


class ConversionDisagreement(Abstained):
    """The same operands require different goldens under declared driver policies."""

    def __init__(self, report):
        self.report = report
        first = report["first"]
        names = ", ".join(first["values"])
        super().__init__(f"block conversion differs across {names} in {report['different_bytes']} bytes"
                         f" (first at {first['index']} with values {first['values']}). Select a driver")


def _normalize(words, policy, shape, elements):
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
    return y, codes.T.astype("u1")


def _predictions(y, models, block, table, read):
    # A codebook is an input to the conversion. Observe each address just once
    # so that a changing memory cannot masquerade as a rounding discrepancy.
    from functools import cache

    lookup = None if read is None else cache(read)
    return {name: _encoded(y, block or {}, table, lookup, **rule) for name, rule in models.items()}


def conversion_agreement(words, policy, shape, elements, block=None, table=None, read=None):
    """Compare raw code bytes under all declared rules using one common scale plane."""
    from merlin.common.digest import sha256_bytes

    y, scales = _normalize(words, policy, shape, elements)
    models = policy.get("block_conversion")
    if not models:
        raise Abstained("no declared conversion profiles")
    predictions = _predictions(y, models, block, table, read)
    return {"scale_sha256": sha256_bytes(scales.tobytes()),
            "codes_sha256": {k: sha256_bytes(v.tobytes()) for k, v in predictions.items()},
            **_disagreement(predictions)}


def _disagreement(predictions):
    import numpy as np

    first = next(iter(predictions.values()))
    different = np.zeros_like(first, dtype=bool)
    for values in predictions.values():
        different |= values != first
    count = int(different.sum())
    if not count:
        return {"different_bytes": 0, "first": None}
    index = tuple(int(i) for i in np.unravel_index(different.argmax(), different.shape))
    return {"different_bytes": count,
            "first": {"index": list(index), "values": {k: int(v[index]) for k, v in predictions.items()}}}


def quantize_blocks(words, policy, shape, elements, block=None, table=None, read=None, *, driver=None):
    """Return one driver's result or require byte agreement before sharing a golden."""
    y, scales = _normalize(words, policy, shape, elements)
    models = policy.get("block_conversion", {})
    if not models:
        return _encoded(y, block or {}, table, read), scales
    if driver is not None:
        if driver not in models:
            raise Abstained(f"no block conversion policy for {driver}")
        return _encoded(y, block or {}, table, read, **models[driver]), scales
    predictions = _predictions(y, models, block, table, read)
    report = _disagreement(predictions)
    if report["different_bytes"]:
        raise ConversionDisagreement(report)
    return next(iter(predictions.values())), scales


def _nearest(grid, mag):
    import numpy as np

    hi = np.searchsorted(grid, mag).clip(1, len(grid) - 1)
    midpoint = (grid[hi - 1] + grid[hi]) / 2
    return hi - ((mag < midpoint) | ((mag == midpoint) & (hi % 2 == 1)))


def _indices(y, table, read, magnitude_bits, poison):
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
    if magnitude_bits is None:
        magnitude_bits = table.get("distance_bits")
    if magnitude_bits is None:
        raise Abstained("missing codebook magnitude precision")
    distance = grid & ((1 << magnitude_bits) - 1)
    keys = np.concatenate([distance, -distance])
    query = _nearest(grid / 16, np.where(np.isfinite(y), np.abs(y), 0)) | (np.signbit(y) << 5)
    if poison is not None:
        query = np.where(np.isnan(y), poison & 63, query)
    candidates = keys[np.array(books)[indexes]]
    return np.abs(keys[query][..., None] - candidates[:, None, None, :]).argmin(-1)


def _encoded(y, block, table, read, *, magnitude_bits=None, poison=None):
    import numpy as np

    from merlin.contracts.numerics.mx_block import _e4m3

    codec = block.get("codec", "e4m3fn")
    if codec == "e4m3fn":
        grid = np.array([a * 2.0**b for a, b in map(_e4m3, range(127))])
        values = np.where(np.isnan(y), 127 if poison is None else poison, _nearest(grid, np.abs(y)) | (np.signbit(y).astype(int) << 7))
    elif codec in ("e2m1_via_e3m1", "e3m2_index"):
        sign = np.signbit(y).astype(int)
        y = _wide(_bits(y))
        if codec == "e3m2_index":
            lanes = _indices(y, table, read, magnitude_bits, poison)
        else:
            # The intermediate E3M1 rounding changes the boundaries from direct E2M1 conversion.
            a = np.abs(y)
            if np.any(a >= 2):
                raise Abstained("expected block-normalized magnitudes below two")
            mag = np.select([a <= .3125, a <= .625, a <= 1.25, a < 1.75], [0, 1, 2, 3], 4)
            special = 7 | (sign << 3) if poison is None else poison & 15
            lanes = np.where(np.isnan(y), special, mag | (((mag != 0) & np.signbit(y)).astype(int) << 3))
        values = lanes[::2] | (lanes[1::2] << 4)
    else:
        raise Abstained("unsupported block code format")
    # Leave the codes in logical order. The destination maps them to physical rows.
    return values.astype("u1")


def _fold_rows(words, operation, group):
    """Broadcast one result per complete group, with no intermediate BF16 round."""
    import numpy as np

    count, width = words.shape
    groups = count // group
    full = words[:groups * group]
    if operation == "row_max_total_broadcast":
        rows = full.reshape(groups, group * width)
        best = np.argmax(_key(rows), axis=1)
        value = rows[np.arange(groups), best]
    elif operation == "row_sum_f32_tree_broadcast":
        if width & (width - 1):
            raise Abstained("balanced reduction requires a power of two")
        with np.errstate(invalid="ignore", over="ignore"):
            subtotals = _tree_sum(full).reshape(groups, group)
            # Seed with the first subtotal to preserve an all-negative-zero sum.
            value = _bits(np.add.accumulate(subtotals, axis=1)[:, -1])
    else:
        raise Abstained("expected a row reduction")
    return np.broadcast_to(value[:, None], (groups, width))


def evaluate_rows(numerics, spec, args, *, group=1, broadcast=False):
    """Execute a stream of BF16 rows with a decoded group size and optional second result."""
    import numpy as np

    if type(group) is not int or group <= 0:
        raise Abstained("expected a positive group size")
    x, *rest = args
    if np.ndim(x) != 2 or not x.shape[1] or x.dtype != np.uint16:
        raise Abstained("expected physical rows of BF16 words")
    count, width = x.shape
    rules = numerics.get("elementwise", {})
    rule = rules[spec["rule"]] if "rule" in spec else spec
    op, = rule["operations"]
    if len(rest) != int(op in BINARY):
        raise Abstained("source count disagrees with lane operation")
    if spec.get("magnitude"):
        x = x & 0x7fff
    if op in ROWS:
        return (_fold_rows(x, op, group),)
    if rest and np.ndim(rest[0]):
        y, = rest
        rows = (count + group - 1) // group if broadcast else count
        if y.shape != (rows, width) or y.dtype != np.uint16:
            raise Abstained("second source does not span the declared row groups")
        rest = [y[np.arange(count) // group] if broadcast else y]
    primary = evaluate(numerics, rule, [x, *rest], x.shape)
    if then := spec.get("then"):
        primary = evaluate(numerics, rules[then], [primary], x.shape)
    if secondary := spec.get("secondary"):
        reduction, = rules[secondary]["operations"]
        return primary, _fold_rows(primary, reduction, group)
    return (primary,)


def evaluate(numerics, spec, args, shape):
    """Apply only a directly bound rule. A program containing the instruction is insufficient."""
    import numpy as np

    if "secondary" in spec:
        raise Abstained("a secondary result requires two destinations")
    if "then" in spec or "magnitude" in spec:
        result, = evaluate_rows(numerics, spec, args)
        if result.shape != shape:
            raise Abstained("numerical result does not fill destination")
        return result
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
            y = np.frombuffer(reference_table(rule), dtype="<u2")[x]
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
            if rule["rounding"] not in ("truncate", "nearest_even"):
                raise Abstained("unrecognized column sum rounding")
            # Starting with the first row would preserve an all-negative-zero column.
            total = np.zeros(x.shape[1:], dtype=np.float32)
            for row in _wide(x):
                total += row
            y = np.broadcast_to(_bits(total, truncate=rule["rounding"] == "truncate"), x.shape)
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
