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

Atlas and MX-Gemmini use `BF16_LUT.references` to pin complete BF16 output tables by digest. They stand in
[`TABLES`](../../examples/designs/atlas/spec/nums.py) and in
[`ELEMENTWISE`](../../examples/designs/mx_gemmini/spec/nums.py). A table maps
each BF16 input word to one output word. Verify the measured tables
against the declared digests and package them with the design.

```sh
merlin design import-numerics "$SPEC" "$TABLES" --bundle "$DESIGN/provenance/tables"
```

## Which parts of a VPU can the next design reuse?

MX's `VpuMath.scala` at `573c801c` credits the Atlas lane boxes. The
coefficient equations are the same at `6ef699ba`. Compare Atlas
`0079c054` under `vector/laneBoxes` with the BF16 parameters in
`sp26-fp-units` at `9a0cc09c` and its `vpuLUTs` directory.

| Function | Q1.16 coefficient at index i, rounded to the nearest integer | Entries |
| --- | --- | --- |
| Exp after range reduction | `65536 * 2**(i/32)` | 32 |
| Reciprocal | `65536 / (1 + i/128)` | 128 |
| Square root | `65536 * sqrt(1 + i/128)` | 128 |

The three grids agree on all 288 coefficients. The observed Atlas tables
include range reduction, rounding and exceptional cases. Comparing their
65,536 words per function with an evaluation of the MX source equations
gave exact agreement for square root and 506 reciprocal differences.
For example, at input `0x7e81`, Atlas records `0x007e` and MX returns
zero. For exp at −512 (`0xc400`), Atlas records one and MX returns zero.
MX applies an explicit cutoff at −128. Its RSQRT selector feeds the square
root into reciprocal. The intermediate square root has no standalone selector.

These are source comparisons against the bundled reference data. The
MX lane contract names a rule for each operation of `VPU_EXEC` except RAMAX, EXPSUB and
EXPSUM. Its sums and products round to BF16 with ties to even. Atlas VADD and VSUB take bits 31 through 16 of the FP32
result (`AddSubSumVec.scala`). Its **multiply** rounds to nearest even.

See [reduction order](../03-check-a-design-against-hardware/check-rounding-when-sums-are-split.md) for the generated continuation checks.

Lane operations, saturating sums, pooling and move groups have their own page.

Next → [Declare elementwise mappings](declare-elementwise-mappings.md)
