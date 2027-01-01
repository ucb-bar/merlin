# Bind scale and codebook transfers

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) keeps B in
the array across I. The loop fetches scales and optional lookup tables
with the panels. A separate stage selects the scale window before the
array consumes it.

```python
domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=DMA.offset_limit)
resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)
blocks = domain.grouped_along(v.K, elements=v.sw.scale_block, step=v.T)
tiles = domain.paired(rows=v.ipair, columns=v.pair, columns_per_unit=2, address_limit=DMA.loop_end, fold=Packing.fold)
scales = blocks.planes(
    ctrl.PlaneLoad.pitched(CATALOG, "MX_LOAD_SCALES"), rows=v.scale_rows, beat_bytes=config.SCALE_WORD_BYTES,
    lhs=ctrl.ScalePlane("A scales", v.A_scale, shift=v.narrow_act, when=v.A_scales_loaded),
    rhs=ctrl.ScalePlane("B scales", v.B_scale, shift=v.narrow_type, when=v.scale_managed),
)
```

## Read the product

The three load ports supply A, B and the seed D. The output layout
determines the traversal, including the paired tiles and their address limit.

```python
A = DMA.input(v.A).via(self.load_port("MVIN"), transpose=v.transpose_a)
B = DMA.input(v.B).via(self.load_port("MVIN2"), transpose=v.transpose_b, trim=False)
D = DMA.input(v.D, narrow=v.low_d).via(self.load_port("MVIN3"), requires=v.bias_width_matches)
C = self.domain.output(v.C, self.tiles)
product = C.write(A @ B + D)
```

The launch selects D’s element spacing. Its load port selects the transfer
width. MX requires them to agree whenever the loop loads D. The
`bias_width_matches` equation reads the flag from `D.via`, so changing
the assigned port also changes the source of the check.

## Fetch the operands

The same product supplies the panel reads and the multiply counts.
The two extra requests below bring in the scales and lookup tables.
An unmanaged launch can use the resident scales.

```python
fetch = product.fetch(
    requires=self.active, MX_LOAD_SCALES=self.scales.requests,
    MX_LOAD_LUT=tuple(HALF_TABLES.request(*table) for table in Packing.lookups),
)
mux = Equations(self.issue, Packing.tables(self.blocks.complete), self.scales.equations, ScaleWindow.selected)
scale = Stage(equations=mux, counts=self.counts)
multiply = product.issue(self.products, enabled=v.executes)
```

## Scale state across launches

The [scale window](../../examples/designs/mx_gemmini/spec/isa.py) gets
its field widths from the [configuration word](../../examples/designs/mx_gemmini/spec/isa_encoding.py).
A managed product sets the base to zero and takes tile counts from the
launch. Skipping execution preserves the configured base and counts,
even when scale DMA runs.

```python
walk = nums.Packing.scale_walk(current.dram, current.i, current.j)
managed = all_of(v.scale_managed, v.executes)
selected = nums.Packing.scale_walk(
    base=select(managed, 0, current.dram),
    rows=select(managed, layout["i"].truncate(v.I), current.i),
    columns=select(managed, layout["j"].truncate(v.J), current.j),
)
```

The resident path checks the format tags, the three configured tile
counts and complete K groups before reusing a window. Its writeback
can target the opposite activation half. Both checks use the same plane
sizes as the load path.

Next → [Declare arithmetic](declare-arithmetic.md)
