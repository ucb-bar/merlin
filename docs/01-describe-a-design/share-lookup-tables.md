# Share lookup tables between designs

## Pinned lookup tables

A LUT declares how many values an index can select and how wide each
value is. In [MX-Gemmini](../../examples/designs/mx_gemmini/spec/nums.py),
a four-bit index selects six bits. Sixteen entries occupy twelve bytes.
A codebook adds a fitting policy. The native and tile encoders use the
same table shape and different samples.

```python
FP6_TABLE = LUT(16, FP6.bits)
NATIVE_BOOK = FP6_TABLE.codebook(group_size=16, activation_fit="tensor", weight_fit="group", max_iterations=50)
TILE_BOOK = replace(NATIVE_BOOK, group_size=2, activation_fit="group")
```

The activation index groups rows and the weight index groups columns.
The controller can **transfer** several tables in one request. It rounds the
request to whole beats once. These tables feed the matrix path.

[Atlas](../../examples/designs/atlas/spec/nums.py) and
[MX-Gemmini](../../examples/designs/mx_gemmini/spec/nums.py) use
`fmt.BF16_LUT.references` to pin the BF16 tables by digest. A table maps
each BF16 input word to one output word. Verify the measured tables
against the declared digests and package them with the design.

```sh
merlin design import-numerics "$SPEC" "$TABLES" --bundle "$DESIGN/provenance/tables"
```

## Which parts of a VPU can the next design reuse?

MX's `VpuMath.scala` at `6ef699ba` credits the Atlas lane boxes. Compare Atlas
`0079c054` under `vector/laneBoxes` with the BF16 parameters in
`sp26-fp-units` at `9a0cc09c` and its `vpuLUTs` directory.

| Function | Q1.16 coefficient at index i, rounded to the nearest integer | Entries |
| --- | --- | --- |
| Exp after range reduction | `65536 * 2**(i/32)` | 32 |
| Reciprocal | `65536 / (1 + i/128)` | 128 |
| Square root | `65536 * sqrt(1 + i/128)` | 128 |

All 288 coefficients agree. Range reduction, rounding and exceptional
cases still affect the result. Running every BF16 input through the
isolated DIM16 MX VPU in Verilator gave these differences from the
bundled Atlas tables.

| MX selector | Atlas reference | Different words out of 65,536 |
| --- | --- | ---: |
| EXP | exp | 14,884 |
| RCP | reciprocal | 506 |
| RSQRT | square root followed by reciprocal | 0 |

For exp at −512 (`0xc400`), Atlas returns one and MX returns zero.
MX cuts off at −128. For reciprocal at `0x7e81`, Atlas returns `0x007e`
and MX returns zero. MX exposes no standalone square root selector.

The MX immediate-row contract covers ADDS and MULS. Both round to BF16
with ties to even. Atlas VADD and VSUB take bits 31 through 16 of the FP32
result (`AddSubSumVec.scala`). Its **multiply** rounds to nearest even.
Across all BF16 inputs and 18 immediate values, the two designs agreed
on all 1,179,648 products and differed on 42,582 sums.

See [reduction order](../03-check-a-design-against-hardware/check-rounding-when-sums-are-split.md) for the generated continuation checks.

Lane operations, saturating sums, pooling and move groups have their own page.

Next → [Declare elementwise mappings](declare-elementwise-mappings.md)
