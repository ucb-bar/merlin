# Follow matrix panels through a launch

## The product in `sw.py`

[Gemmini](../../examples/designs/gemmini/spec/sw.py) and
[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) name the command that
latches the two descriptors. Its two successors either replace the resident
weights or read them. The binder checks those effects against the same tile
and resolves the physical signals from the encoding. The order in a list
cannot select which operation replaces the weights.

```python
stages=ctrl.ProductStages.resident(self.isa, "PRELOAD"),
```

In [Gemmini](../../examples/designs/gemmini/spec/sw.py), the expression
determines the traversal. A spans I and K, B spans K and J, and the seed
D and destination C span I and J. The launch bounds count tiles.

```python
A = lhs.via(MVIN, transpose=v.transpose_a)
B = rhs.via(MVIN2, transpose=v.transpose_b, trim=False)
D = bias.via(MVIN3, spacing=narrow_if(v.low_d))
C = out.via(MVOUT, full=v.full_c)

product = C.write(A @ B + D)
```

The grid binds the loop bounds, tail padding and DMA limits once. Each
panel supplies a base address, **tile stride** and skip bit. The load command
selects a configuration bank, which supplies the pitch and any width bit.

```python
loop = self.isa.registers("LOOP_WS")
bounds = loop.bounds
grid = MatrixLayout(
    widths=WIDTH, tile=self.cfg.mesh_dim, offset_bits=OFFSET_BITS, burst_bytes=self.cfg.dma.max_bytes,
    bounds={"i": bounds.max_i, "j": bounds.max_j, "k": bounds.max_k},
    padding=(bounds.pad_i, bounds.pad_j, bounds.pad_k),
)
ab, dc = loop.operands, loop.result
inputs, outputs = loop.operand_strides, loop.result_stride
lhs  = grid.input("A", ab.a_address, inputs.a_stride, v.skip_load_a)
rhs  = grid.input("B", ab.b_address, inputs.b_stride, v.skip_load_b)
bias = grid.input("D", dc.d_address, outputs.d_stride, v.skip_load_d, narrow_when="shrink")
out  = grid.output("C", dc.c_address, outputs.c_stride, v.skip_store)

rows = self.rows
MVIN, MVIN2, MVIN3 = rows.load_ports("MVIN", "MVIN2", "MVIN3")
MVOUT = rows.store_pitch
```

The two widths come from the element and accumulator types in `nums.py`.

```python
WIDTH = ElementWidths(Element.bits, Accumulator.bits)
narrow_if = WIDTH.narrow_if
```

For D, `shrink` controls how many bytes the load reads per element.
`low_d` controls the spacing between elements. For B, `trim=False` keeps
the final group of rows intact even when K has padding.

## Convolution

Both matrix designs bind the same six setup words in the same order.

```python
image, tile, kernel = loop.image, loop.tile, loop.kernel
layout, inputs, outputs = loop.strides, loop.inputs, loop.outputs
```

The [Gemmini loop](../../examples/designs/gemmini/spec/sw.py) describes
sampling, padding and pooling. The [MX loop](../../examples/designs/mx_gemmini/spec/sw.py)
also counts the scale transfers and describes a second output beat.

Use `Stencil` for a sliding window, [`Stage` groups](../../tests/unit/contracts/test_staged_sequence.py)
for a longer sequence or [`machine`](../../tests/unit/contracts/test_behavior.py)
for a finite protocol.

Next → [Bind scale and codebook transfers](bind-scale-transfers.md)
