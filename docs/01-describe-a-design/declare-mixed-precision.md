# Declare mixed precision

## Floating formats and rounding

[Atlas](../../examples/designs/atlas/spec/nums.py) uses the same input and
accumulator formats on both engines. The shared
[format declarations](../../src/merlin/contracts/numerics/declarations.py)
supply their field widths and biases.

```python
E4M3, BF16, FP32 = fmt.E4M3, fmt.BF16, fmt.FP32
```

The systolic array rounds a running sum after each **multiply-add**. The tree
aligns products to a common exponent, sums integers and rounds once.
The two rules appear together in `AtlasMath.mxu0` and `AtlasMath.mxu1`.
A push from FP8 uses the E8M0 encoding of one. A pop to FP8 reads the scale
selected by the instruction.

```python
sums(accumulator, engine)[:] = convert("seed_fp8", mreg(source), E8M0_ONE)
```

```python
scale = last.SELI["scale_register"].scale_bits
mreg(destination)[:] = convert("narrow_fp8", sums(accumulator, engine), scale)
```

In [Atlas](../../examples/designs/atlas/spec/nums.py), rounding the significand
can carry into the exponent. The scale is already encoded with the BF16
bias, so the conversion adds only the E4M3 bias.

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

    fp8 = Truncate(fraction_bits=3, flush_below_exp=-16, saturate=448)
    fp6 = Truncate(fraction_bits=3, saturate=448)
    fp4 = Truncate(fraction_bits=3)

    # Only the 16- and 32-lane meshes use a reduced-precision prefix.
    precision = LanePrecision(
        first(8, Float(e=4, m=4)),
        next_(2, Float(e=4, m=5)),
        next_(5, Float(e=4, m=6)),
        remaining(BF16),
    )
    lanes = (
        LaneSchedule((4, 8)),
        precision.schedule(16, 32, accumulator=BF16),
    )
```

The 4- and 8-lane meshes accumulate in BF16 throughout. On the 16- and
32-lane meshes the first 15 lanes use the three specified formats. The
remaining lanes use BF16. The scale applies to an entire block.
Each `BlockProduct` pairs a decoder with its truncation rule. Packing FP4
first rounds the BF16 value to E3M1. The FP4 multiplier consumes E2M1.

```python
quad = BlockProduct("mx_fp4", FP4_QUAD, fp4, PACKED, TILE_REFERENCE)
indexed = BlockProduct("mx_fp6_lut", FP6_LUT, fp6, PACKED, TILE_REFERENCE)
```

Next → [Share lookup tables between designs](share-lookup-tables.md)
