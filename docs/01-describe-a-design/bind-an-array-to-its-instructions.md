# Bind an array to its instructions

A mapping binds a numerical equation to instructions and storage.
The array supplies the **tile dimensions**, stationary operand and arithmetic.
The row port supplies the instruction steps and readouts.

When migrating a spec, pass a product to `PreloadedRows.mapping` and
`RegisterProducts.unit` in place of the separate `tile` and `equation`
arguments. `MatrixEngine.bind` also takes a product in place of `tile` and
`math`. For a rectangular tile or an unspecified organization, use
`MatrixProduct(tile=(m, n, k), arithmetic=rule)`.

```python
def compute(self) -> Compute:
    array = SystolicArray(tile=self.cfg.mesh_dim, arithmetic=MATRIX, stationary="rhs")
    scratchpad = self.memory["scratchpad"]
    accumulator = self.memory["accumulator"]
    rows = self.rows
    matmul = rows.mapping(
        "matmul", product=array, registers=self.isa.mesh,
        operand=scratchpad, accumulator=accumulator, accumulate="accumulate_destination",
        result=signed_result(Accumulator.bits), readout=rows.raw,
    )
    vector = VectorUnit.local(accumulator, *LANES)
    return Compute((matmul,), vector, readouts={matmul.name: rows.scaled(matmul)})
```

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) binds three
modes to the default array. The standalone 32-lane profile stops at FP8. The packed modes expand M and N by their
respective packing factors and reduce one scale block. Only the lookup
mode needs the two extra codebook settings.

```python
def compute(self) -> Compute:
    array = BlockScaledArray(tile=self.cfg.dim, block=SCALE_BLOCK, packing=(2, 2))
    loop = self.matrix_port()
    fp8 = loop.bind("projection", array.native(nums.FP8_PRODUCT), retained=("rhs",))
    if not self.cfg.mixed_products:
        return Compute((fp8,))

    fp4 = loop.bind("matmul_fp4", array.packed(nums.FP4_PRODUCT))
    fp6 = loop.bind(
        "matmul_fp6_lut", array.packed(nums.LUT_PRODUCT),
        state={"load_activation_codebooks": self.isa["MX_LOAD_LUT"]},
        settings=self.isa.matrix.settings("bind_weight_codebooks"),
    )
    return Compute((fp8, fp4, fp6))
```

Next → [Declare engines and paths](declare-engines-and-paths.md)
