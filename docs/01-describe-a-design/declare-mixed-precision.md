# Declare mixed precision

## Floating formats and rounding

Both [Atlas engines](../../examples/designs/atlas/spec/nums.py) use the same
[floating formats](../../src/merlin/contracts/numerics/declarations.py).

```python
E4M3, BF16, FP32 = fmt.E4M3, fmt.BF16, fmt.FP32
```

The systolic array (`mxu0`) rounds each product and running sum to BF16.
The tree (`mxu1`) aligns products to a common exponent, sums integers
and rounds once. A push from FP8 uses the E8M0 encoding of one.

```python
VMATPUSH_AFP8 = C.write(ops.seed_fp8(packed_src, E8M0_ONE), "Seed from FP8.")
```

A pop to FP8 uses the scale register selected by the instruction.

```python
scale = last.SELI["scale_register"].scale_bits
```

```python
VMATPOP_FP8 = packed_dst.write(ops.narrow_fp8(C, scale), "Scale and narrow the accumulator.")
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

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/nums.py) specifies the order of
the dot product because the running sum is rounded. Each iteration consumes
the previous result. Nothing here sets an issue rate.

```python
def accumulate(
    a: tuple[Term, ...], b: tuple[Term, ...], scale_a: Term, scale_b: Term,
    previous: Term, truncate: scaled.Truncate,
) -> Term:
    """One ordered dot on decoded operands. The two scales are shared across a block."""
    partial = Term(0)
    for k, precision in enumerate(lane_precision(len(a))):
        product = truncate(a[k] * b[k])
        x = precision.round(partial)
        y = precision.round(product)
        partial = precision.round(x + y)

    scaled_sum = BF16.round(partial * scale_a * scale_b)
    return BF16.round(previous + scaled_sum)
```

The loop specifies an order of **rounding**. Each step consumes the previous
rounded sum. Changing the order can change the bits. The loop leaves the
pipeline depth, number of physical multipliers and cycle count open.
The scale belongs to the block. The two halves of the block use the same
scales, with one BF16 update per half.

```python
E4M4 = Float(e=4, m=4)
E4M5 = Float(e=4, m=5)
E4M6 = Float(e=4, m=6)
prefix = (E4M4,) * 8 + (E4M5,) * 2 + (E4M6,) * 5


def lane_precision(dim: int) -> tuple[fmt.BinaryFloat, ...]:
    if dim <= 8:
        return (BF16,) * dim
    return prefix + (BF16,) * (dim - len(prefix))
```

The first 15 terms use reduced precision on the wider meshes.
For FP4, packing rounds to E3M1 first. Multiplication uses E2M1.

A fixed FP4 or FP6 product can use a 4- or 8-lane mesh. Switching
formats between K blocks requires at least 16 lanes and a build that
supports both formats.

The [instruction declaration](../../examples/designs/mx_gemmini/spec/isa.py)
selects a product using the two input formats, the lookup enable and the
alternate format bits from `CONFIG.execute`. The selectors must match a
declared case. The hardware loops select their output separately. Full
precision returns the raw accumulator.

Next → [Share lookup tables between designs](share-lookup-tables.md)
