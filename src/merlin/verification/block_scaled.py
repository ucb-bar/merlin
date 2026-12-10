"""Declared MX block-scaled matrix arithmetic, evaluated exactly on raw operand and scale codes.

The evaluator reads only public design data: the mapping's reduction tile, the selected mesh,
the numerical policy and the native-projection configuration. It recognizes the policy's rule
texts as a closed vocabulary, so a changed rule refuses instead of being reinterpreted. Where
the design is silent, the choice is named in ``INTERPRETATION`` and inputs that would depend on
undeclared behavior are refused (``OutsideDomain``). Every value is an integer significand
times a power of two; only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

PRODUCT_RULES = {"truncate to three fraction bits without exponent clamping": 3}
REDUCTION_RULE = "round both inputs to lane precision (nearest even), then add exactly"
TILE_RULE = "scale tile sum, round to BF16, accumulate tiles in BF16"
SCALE_DECODE = "2**(code - bias), for codes 0 through 254"
KERNEL_COMPARISON = "exact BF16 bits against the selected independent kernel golden"
# Named element formats: (exponent bits, fraction bits, top-exponent use).
ELEMENTS = {"fp8.e4m3.raw": (4, 3, "finite_and_nan"), "bf16.raw": (8, 7, "ieee")}
SCALE_LAYOUTS = {"a": "[K/32][M]", "b": "[K/32][N]"}

INTERPRETATION = {
    "lane_format": "IEEE-style binary format: bias 2**(exponent_bits-1)-1, gradual underflow below "
                   "2**(1-bias), nearest-even rounding",
    "lane_sum": "the exact sum of the two rounded inputs is rounded to the same lane's precision",
    "tile_order": "reduction tiles of one output are accumulated in ascending K order from zero",
    "scale_product": "both block scales multiply the tile sum exactly before the single BF16 rounding",
    "signed_zero": "unresolved by the design: zero results are emitted as +0 and compare equal to -0",
}
DOMAIN = {
    "operand": "finite E4M3 codes; the NaN codes 0x7F and 0xFF are refused",
    "scale": "E8M0 codes 0 through 254; the nonfinite code 255 has no declared decode and is refused",
    "lanes": "no rounded lane value reaches 2**(bias+1); lane overflow behavior is undeclared",
    "result": "no BF16 rounding reaches 2**128; BF16 overflow behavior is undeclared",
}


class OutsideDomain(ValueError):
    """The inputs reach behavior the design does not declare."""


@dataclass(frozen=True)
class BlockScaledArithmetic:
    operand: str
    product_fraction_bits: int
    lanes: tuple[tuple[int, int], ...]
    tile_k: int
    scale_block: int
    scale_bias: int
    scale_nonfinite: int
    accumulator: str
    k_multiple: int | None
    mn_multiple: int | None

    def record(self) -> dict:
        return {
            "operand": self.operand, "accumulator": self.accumulator, "result": self.accumulator,
            "product": {"fraction_bits": self.product_fraction_bits, "rounding": "toward_zero",
                        "exponent_clamp": False},
            "lanes": [list(lane) for lane in self.lanes], "tile_k": self.tile_k,
            "scale": {"codec": "E8M0", "block": self.scale_block, "bias": self.scale_bias,
                      "nonfinite_code": self.scale_nonfinite, "layouts": dict(SCALE_LAYOUTS),
                      "application": "multiply"},
            "shape": {"k_multiple": self.k_multiple, "m_and_n_multiple": self.mn_multiple},
            "interpretation": dict(INTERPRETATION), "domain": dict(DOMAIN),
        }


def _require(condition, reason):
    if not condition:
        raise NotImplementedError(f"MX block-scaled golden: {reason}")


def _nested(narrow, wide):
    (e1, m1), (e2, m2) = narrow, wide
    b1, b2 = (1 << (e1 - 1)) - 1, (1 << (e2 - 1)) - 1
    return m2 >= m1 and b2 >= b1 and (1 - b2) - m2 <= (1 - b1) - m1


def resolve(design, mapping: str) -> BlockScaledArithmetic:
    """The declared arithmetic of ``mapping``, or NotImplementedError naming what is missing."""
    binding = design.software["mappings"][mapping]
    rule = design.numerics["reductions"][binding["reduction"]]
    formats = design.numerics["formats"]
    operand, accumulator, result = (formats[rule[role]] for role in ("operand", "accumulator", "result"))
    _require(operand.get("kind") == "floating" and operand.get("name") in ELEMENTS
             and ELEMENTS[operand["name"]][2] == "finite_and_nan", "the operand is not a named FP8 format")
    _require(accumulator.get("name") == result.get("name") == "bf16.raw", "the accumulator and result are not BF16")
    policy = design.reduction_policy(mapping)
    selected = next((p for p in policy.get("projection_formats", ())
                     if p["name"] == policy.get("selected_projection")), None)
    _require(selected is not None and selected["operand"] == {"name": operand["name"], "bits": operand["bits"]}
             and selected.get("payload_kind") == "encoded_float" and selected.get("elements_per_byte") == 1,
             "only the unpacked encoded-float projection is implemented (FP4/FP6 packing and codebooks are not)")
    _require(policy.get("product") in PRODUCT_RULES, f"unrecognized product rule {policy.get('product')!r}")
    _require(policy.get("reduction") == REDUCTION_RULE, f"unrecognized lane rule {policy.get('reduction')!r}")
    _require(policy.get("tile_accumulation") == TILE_RULE, f"unrecognized tile rule {policy.get('tile_accumulation')!r}")
    _require(policy.get("output_scale_direction") == "multiply", "block scales are not declared multiplicative")
    _require(policy.get("kernel_comparison") == KERNEL_COMPARISON, "no exact BF16 kernel comparison is declared")
    scale = policy.get("operand_scale") or {}
    _require(scale.get("codec") == "E8M0" and scale.get("decode") == SCALE_DECODE
             and scale.get("elements") == policy.get("scale_block"), "the E8M0 block scale is not declared")
    configuration = design.software.get("configuration", {})
    lanes = policy.get("lane_precision_by_mesh", {}).get(str(configuration.get("mesh_dim")))
    tile_k = binding["tile"][2]
    _require(lanes is not None and len(lanes) == tile_k, "no lane precision for the mapping's reduction tile")
    lanes = tuple((int(e), int(m)) for e, m in lanes)
    _require(all(_nested(a, b) for a, b in zip(lanes, lanes[1:])) and _nested(lanes[-1], ELEMENTS["bf16.raw"][:2]),
             "lane formats do not widen monotonically into BF16")
    _require(scale["elements"] % tile_k == 0, "reduction tiles straddle scale blocks")
    native = configuration.get("native_projection") or {}
    if native:
        _require(native.get("scale_layouts") == SCALE_LAYOUTS and scale["elements"] == 32,
                 "unrecognized scale layouts")
    return BlockScaledArithmetic(
        operand=operand["name"], product_fraction_bits=PRODUCT_RULES[policy["product"]], lanes=lanes,
        tile_k=tile_k, scale_block=scale["elements"], scale_bias=scale["bias"],
        scale_nonfinite=scale["nonfinite_code"], accumulator="bf16.raw",
        k_multiple=native.get("k_multiple"), mn_multiple=native.get("m_and_n_multiple"))


# ------------------------------------------------------------------ exact dyadic rounding

def _rne(a: int, shift: int) -> int:
    """Nearest-even quotient of a nonnegative integer by 2**shift (shift > 0)."""
    q = a >> shift
    r = a - (q << shift)
    half = 1 << (shift - 1)
    return q + (r > half or (r == half and q & 1))


def round_float(n: int, e: int, exponent_bits: int, fraction_bits: int) -> tuple[int, int]:
    """n * 2**e rounded to an IEEE-style format, as (significand, exponent); raises on overflow."""
    if n == 0:
        return 0, 0
    bias = (1 << (exponent_bits - 1)) - 1
    a = -n if n < 0 else n
    grid = max(a.bit_length() - 1 + e, 1 - bias) - fraction_bits
    if grid > e:
        a, e = _rne(a, grid - e), grid
    if a and a.bit_length() - 1 + e > bias:
        raise OutsideDomain(f"a value rounds beyond the ({exponent_bits},{fraction_bits}) range")
    return (-a if n < 0 else a), e


def add(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    (n1, e1), (n2, e2) = x, y
    if not n1:
        return y
    if not n2:
        return x
    e = min(e1, e2)
    return (n1 << (e1 - e)) + (n2 << (e2 - e)), e


def bf16_bits(value: tuple[int, int]) -> int:
    n, e = value
    if n == 0:
        return 0
    sign, a = (0x8000, -n) if n < 0 else (0, n)
    top = a.bit_length() - 1 + e
    if top < -126:
        shift = e + 133
        return sign | (a << shift if shift >= 0 else a >> -shift)
    width = a.bit_length()
    fraction = a << (8 - width) if width <= 8 else a >> (width - 8)
    return sign | ((top + 127) << 7) | (fraction & 0x7F)


def decode_operand(code: int, exponent_bits: int = 4, fraction_bits: int = 3) -> int:
    """A finite FN code as an integer count of its format's smallest subnormal."""
    if type(code) is not int or not 0 <= code < 1 << (1 + exponent_bits + fraction_bits):
        raise ValueError("operand codes are unsigned bytes")
    sign = code >> (exponent_bits + fraction_bits)
    field = (code >> fraction_bits) & ((1 << exponent_bits) - 1)
    fraction = code & ((1 << fraction_bits) - 1)
    if field == (1 << exponent_bits) - 1 and fraction == (1 << fraction_bits) - 1:
        raise OutsideDomain(f"operand code {code:#04x} is NaN")
    magnitude = fraction if field == 0 else ((1 << fraction_bits) | fraction) << (field - 1)
    return -magnitude if sign else magnitude


# ------------------------------------------------------------------ projection

def project(arithmetic: BlockScaledArithmetic, lhs, lhs_scales, rhs, rhs_scales) -> list[list[int]]:
    """BF16 result bits of lhs (M x K codes) times rhs (K x N codes) with [K/32][M] and [K/32][N] scales."""
    exponent_bits, fraction_bits, _ = ELEMENTS[arithmetic.operand]
    m, k = len(lhs), len(lhs[0]) if lhs else 0
    n = len(rhs[0]) if rhs else 0
    blocks = -(-k // arithmetic.scale_block)
    if (not m or not k or not n or len(rhs) != k or any(len(row) != k for row in lhs)
            or any(len(row) != n for row in rhs) or len(lhs_scales) != blocks or len(rhs_scales) != blocks
            or any(len(row) != m for row in lhs_scales) or any(len(row) != n for row in rhs_scales)):
        raise ValueError("operands and [K/32][M], [K/32][N] scales must have matching shapes")
    for row in (*lhs_scales, *rhs_scales):
        for code in row:
            if type(code) is not int or not 0 <= code <= arithmetic.scale_nonfinite:
                raise ValueError("scale codes are unsigned bytes")
            if code == arithmetic.scale_nonfinite:
                raise OutsideDomain(f"scale code {code} is the nonfinite E8M0 code")
    unit = 2 * (1 - ((1 << (exponent_bits - 1)) - 1) - fraction_bits)  # product of two subnormal steps
    keep = arithmetic.product_fraction_bits + 1
    values = {}
    a_rows = [[values.setdefault(c, decode_operand(c, exponent_bits, fraction_bits)) for c in row] for row in lhs]
    b_cols = [[values.setdefault(rhs[r][c], decode_operand(rhs[r][c], exponent_bits, fraction_bits))
               for r in range(k)] for c in range(n)]

    def product(x, y):
        p = x * y
        a = -p if p < 0 else p
        width = a.bit_length()
        if width > keep:
            a = (a >> (width - keep)) << (width - keep)
        return -a if p < 0 else a

    # Each lane rounds into a format whose grid is a multiple of the product unit.
    lane_rules = []
    for e_bits, m_bits in arithmetic.lanes:
        bias = (1 << (e_bits - 1)) - 1
        lane_rules.append((m_bits, (1 - bias) - m_bits - unit, 1 << (bias + 1 - unit)))

    def lane(value, rule):
        if not value:
            return 0
        m_bits, floor, limit = rule
        a = -value if value < 0 else value
        shift = max(a.bit_length() - 1 - m_bits, floor)
        if shift > 0:
            a = _rne(a, shift) << shift
        if a >= limit:
            raise OutsideDomain("a lane value reaches the lane format's overflow threshold")
        return -a if value < 0 else a

    caches = [dict() for _ in lane_rules]
    tiles = [(start, min(start + arithmetic.tile_k, k), start // arithmetic.scale_block)
             for start in range(0, k, arithmetic.tile_k)]
    bias = arithmetic.scale_bias
    out = []
    for i, a_row in enumerate(a_rows):
        bits_row = []
        for j, b_col in enumerate(b_cols):
            total = (0, 0)
            for start, stop, block in tiles:
                s = 0
                for index in range(start, stop):
                    lane_index = index - start
                    p = product(a_row[index], b_col[index])
                    cache = caches[lane_index]
                    r = cache.get(p)
                    if r is None:
                        r = cache[p] = lane(p, lane_rules[lane_index])
                    s = lane(s + r, lane_rules[lane_index])
                shift = unit + lhs_scales[block][i] + rhs_scales[block][j] - 2 * bias
                scaled = round_float(s, shift, 8, 7)
                total = round_float(*add(total, scaled), 8, 7)
            bits_row.append(bf16_bits(total))
        out.append(bits_row)
    return out
