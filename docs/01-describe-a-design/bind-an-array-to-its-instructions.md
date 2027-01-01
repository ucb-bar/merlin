# Bind an array to its instructions

Start with one tile of [Gemmini](../../examples/designs/gemmini/spec/sw.py).
The program names a destination and a **weight tile** with `PRELOAD`.
A compute instruction can replace the weights or reuse them.

`preloaded` binds that instruction pair to a square array. It takes the
tile dimensions from the weight register read by the product and the result width from the
accumulator. The matrix arithmetic, the accumulate flag and any vector
operations on the same rows are choices for the architect.

```python
def compute(self) -> hw.Compute:
    return self.preloaded(
        "matmul", MATRIX, rows=self.rows, stationary="rhs", accumulate="accumulate_destination", vector=LANES,
    )
```

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) binds three
modes to the default array. The standalone 32-lane profile stops at FP8. The packed modes expand M and N by their
respective packing factors and reduce one scale block. Only the lookup
mode needs the two extra codebook settings.

```python
def compute(self) -> hw.Compute:
    isa = self.isa
    return self.scaled(
        isa.matrix, tile=self.cfg.dim, windows=self.cfg.windows, result=hw.result(BF16, FP32),
        stationary=MatrixLoop.domain.stationary, settings=("bind_scales", "bind_scale_strides", *isa.panels),
        table_settings=("bind_weight_codebooks",), table_loads={"load_activation_codebooks": isa["MX_LOAD_LUT"]},
        projection=nums.fp8_dot, matmul_fp4=nums.fp4_dot, matmul_fp6_lut=nums.fp6_lut_dot,
    )
```

The launch selector table supplies the products that the selected mesh can execute.
The names in `sw.py` tell a program how to request each product. Adding
a name alone cannot enable a product. A lookup product also needs its
table inputs. A direct product can retain a weight tile between launches.
Merlin finds `CONFIG` on its own, because its fields select the product.

For a rectangular array use `MatrixProduct(tile=(m, n, k), arithmetic=rule)`
with an explicit mapping.

Next → [Declare engines and paths](declare-engines-and-paths.md)
