# Declare mixed precision

## Floating formats and rounding

Both [Atlas engines](../../examples/designs/atlas/spec/nums.py) use the same
[floating formats](../../src/merlin/contracts/numerics/declarations.py).

```python
E4M3, BF16, FP32 = fmt.E4M3, fmt.BF16, fmt.FP32
```

The systolic array (`AtlasMath.mxu0`) rounds after each **multiply-add**.
The tree (`mxu1`) aligns products to a common exponent, sums integers
and rounds once. A push from FP8 uses the E8M0 encoding of one.

```python
sums(accumulator, engine)[:] = convert("seed_fp8", mreg(source), E8M0_ONE)
```

A pop to FP8 uses the scale register selected by the instruction.

```python
scale = last.SELI["scale_register"].scale_bits
```

```python
mreg(destination)[:] = convert("narrow_fp8", sums(accumulator, engine), scale)
```

Rounding can carry into the exponent. The scale already includes the
BF16 bias, so the conversion adds only the E4M3 bias.

```python
exponent = BF16.exponent(x)
rounded = BF16.round_significand(x, E4M3, rounding="rne")
carry = rounded == 2 * FP8_UNIT
biased = exponent - scale + carry + E4M3.bias
code = biased * FP8_UNIT | E4M3.fraction(rounded)
```

The two paths differ at the top code. Packing clamps the magnitude to
448. Narrowing can keep the code for 480 when the exponent still fits.

## Mixed precision

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/nums.py) declares product
truncation separately from the precision of the running sum.

```python
class MxGemminiMath:
    """Truncate a * b before adding it to the sum.

    In each lane, R rounds to that lane's format, ties to even.
    The update is R(R(previous) + R(product)). Restore the block
    scale before accumulating tiles in BF16.
    """

    fp8 = scaled.Truncate(fraction_bits=3, flush_below_exp=-16, saturate=448)
    fp6 = scaled.Truncate(fraction_bits=3, saturate=448)
    fp4 = scaled.Truncate(fraction_bits=3)

    # Only the 16- and 32-lane meshes use a reduced-precision prefix.
    precision = scaled.LanePrecision(
        first(8, Float(e=4, m=4)),
        next_(2, Float(e=4, m=5)),
        next_(5, Float(e=4, m=6)),
        remaining(BF16),
    )
    lanes = (
        scaled.LaneSchedule((4, 8)),
        precision.schedule(16, 32, accumulator=BF16),
    )
```

The 4- and 8-lane meshes accumulate entirely in BF16. Larger meshes
use BF16 after the first 15 lanes. Each `BlockProduct` couples a decoder to its
truncation rule. FP4 packing rounds to E3M1 first. Multiplication uses E2M1.

```python
quad = BlockProduct("mx_fp4", FP4_QUAD, fp4, PACKED, TILE_REFERENCE)
indexed = BlockProduct("mx_fp6_lut", FP6_LUT, fp6, PACKED, TILE_REFERENCE)
```

In the [selector table](../../examples/designs/mx_gemmini/spec/isa.py),
each column corresponds to one field in `CONFIG.execute`.

```python
math = nums.MxGemminiMath
self.modes = (math.single, math.quad, math.indexed) if cfg.mixed_products else (math.single,)
formats = {p.format.config_code: p for p in self.modes}

# A and B use the same format. Only indexed FP6 enables lookup. Neither input uses an alternate.
fields = mode.a_format, mode.b_format, mode.lut, mode.alt_format, mode.weight_alt_xor
products = {
    (code, code, int(code == FP6_LUT.config_code), 0, 0): issue_rules.ProductMode(product.name)
    for code, product in formats.items()
}
self.issue.reductions("COMPUTE_PRELOADED", "COMPUTE_ACCUMULATE", select=fields, cases=products)
```

Loops select the output independently. An enabled format requantizes.
Full precision returns the raw accumulator.

```python
outputs = {**dict.fromkeys(formats), FULL_PRECISION: nums.RAW}
self.issue.reductions(
    "LOOP_WS", "LOOP_CONV_WS", select=fields, cases=products, readout=(mode.out_format, outputs),
)
```

If the allowed outputs depend on the inputs, list the legal combinations
in `cases` instead. An omitted combination stays unknown.

Next → [Share lookup tables between designs](share-lookup-tables.md)
