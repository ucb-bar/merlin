# Follow matrix panels through a launch

## The product in `sw.py`

[Gemmini](../../examples/designs/gemmini/spec/sw.py) and
[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) name the command that
latches the two descriptors. Its two successors either replace the resident
weights or read them. The binder checks those effects against the same tile
and resolves the physical signals from the encoding. The order in a list
cannot select which operation replaces the weights.

## Which word supplies each field?

The sequencer exposes the launch as `loop.command` and each retained
setting by its port name. In [MX](../../examples/designs/mx_gemmini/spec/isa.py),
scale DMA checks the K extent even when the launch skips computation.

```python
launch, bounds = loop.command, loop.bounds
managed = scales.a != 0
```

An address of zero leaves scale management to software. Otherwise,
the scale rows must fit the load window.

```python
rows = bounds.k // (SCALE_BLOCK // cfg.dim)
loop.require(managed, ScaleWindow.load.fits(rows=rows))
```

For Gemmini the loop bounds count tiles. A spans I and K, B spans K and
J, and the seed D and destination C span I and J. Each source register
pair carries two bases or two strides in the order declared by the ISA.

```python
loop = self.isa.registers("LOOP_WS")
bounds = loop.bounds
grid = ctrl.MatrixLayout(
    widths=self.widths, tile=self.cfg.mesh_dim, offset_bits=OFFSET_BITS, burst_bytes=self.cfg.dma.max_bytes,
    bounds={"i": bounds.max_i, "j": bounds.max_j, "k": bounds.max_k},
    padding=(bounds.pad_i, bounds.pad_j, bounds.pad_k),
)
lhs, rhs = ctrl.panel_pair(loop.operands, loop.operand_strides)
seed, out = ctrl.panel_pair(loop.result, loop.result_stride)
MVIN, MVIN2, MVIN3 = grid.loads(self.rows.load_ports)
A = MVIN("A", lhs, v.skip_load_a, transpose=v.transpose_a)
B = MVIN2("B", rhs, v.skip_load_b, transpose=v.transpose_b, trim=False)
D = MVIN3("D", seed, v.skip_load_d, narrow_when="shrink", spacing=self.widths.narrow_if(v.low_d))
C = grid.output("C", out, v.skip_store, pitch=self.rows.store_pitch, full=v.full_c)
product = C.write(A @ B + D)
```

The ISA assigns load banks in the order shown, even though the decoder
lists `MVIN2` first. The element and accumulator types determine both widths. For D,
`shrink` controls how many bytes the load reads per element and `low_d`
controls the spacing between elements. For B, `trim=False` keeps the
final group of rows intact even when K has padding.

`grid.fits_partition` checks that each in-flight launch fits its
share of the **scratchpad** and accumulator. The two storage limits come
from the selected configuration.

## Convolution

The six setup words have the same roles on both arrays. Gemmini
unpacks the last two by source register order.

```python
loop = self.isa.registers("LOOP_CONV_WS")
image, tile, kernel, layout = loop.image, loop.tile, loop.kernel, loop.strides
bias, source = ctrl.register_pair(loop.inputs)
weights, destination = ctrl.register_pair(loop.outputs)
```

For `LOOP_CONV_WS`, both designs bind the input image `X`, filter `W`,
bias `D` and output image `Y` to the setup registers. `Conv2D` sums
products over filter rows, columns and input channels. The
[Gemmini loop](../../examples/designs/gemmini/spec/sw.py) adds the bias
before optional max pooling. The bypass bit selects the unpooled result. The
[MX encoding](../../examples/designs/mx_gemmini/spec/isa_encoding.py) fixes
`no_pool` to one and disables rotation and transposes. Its
[loop](../../examples/designs/mx_gemmini/spec/sw.py) can therefore use a
channels-last raster with `product = Y.write(convolution + D)` and describe the additional scale transfers and
second output beat directly.

Use `Stencil` for a sliding window, [`Stage` groups](../../tests/unit/contracts/test_staged_sequence.py)
for a longer sequence or [`machine`](../../tests/unit/contracts/test_behavior.py)
for a finite protocol.

Next → [Bind scale and codebook transfers](bind-scale-transfers.md)
