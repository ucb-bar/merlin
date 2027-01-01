# Bind scale and codebook transfers

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) keeps B in
the array across I. The loop fetches scales and optional lookup tables
with the panels. A separate stage selects the scale window before the
array consumes it.

```python
domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=DMA.offset_limit)
resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)
blocks = domain.grouped_along(v.K, elements=v.sw.scale_block, step=v.T)
output = domain.paired(rows=v.ipair, columns=v.pair, columns_per_unit=2, address_limit=DMA.loop_end, fold=Packing.fold)
scales = blocks.planes(
    ctrl.PlaneLoad.pitched(CATALOG, "MX_LOAD_SCALES"), rows=v.scale_rows, beat_bytes=config.SCALE_WORD_BYTES,
    lhs=ctrl.ScalePlane("A scales", v.A_scale, shift=v.narrow_act, when=v.A_scales_loaded),
    rhs=ctrl.ScalePlane("B scales", v.B_scale, shift=v.narrow_type, when=v.scale_managed),
)
```

The load ports use the same product as Gemmini. For D, the launch
selects the spacing and the DMA stream selects the transfer width.
The guard checks that the two agree when D is loaded.

```python
MVIN, MVIN2, MVIN3 = self.load_ports("MVIN", "MVIN2", "MVIN3")
A = DMA.input(v.A).via(MVIN, transpose=v.transpose_a)
B = DMA.input(v.B).via(MVIN2, transpose=v.transpose_b, trim=False)
D = DMA.input(v.D, narrow=v.low_d).via(MVIN3, requires=v.bias_width_matches)
layout = Equations(
    Packing.pairing, self.output.geometry(r.bounds.pad_i), Packing.pitches,
    bias_width_matches=v.low_d == MVIN3.flag("shrunk"),
    store_aligned=self.output.aligned(skip=v.skip_store), layernorm=LoopWS.layernorm,
)
setup = Stage(equations=Equations(LoopWS.flags, OUTPUT.host, layout, DMA.bursts))
fetch = self.domain.loads(A @ B + D).fetch(
    limit=self.output.address_limit, requires=LoopWS.active, MX_LOAD_SCALES=self.scales.requests,
    MX_LOAD_LUT=tuple(HALF_TABLES.request(*table) for table in Packing.lookups),
)
mux = Equations(LoopWS.issue, Packing.tables(self.blocks.complete), self.scales.equations, ScaleWindow.selected)
scale = Stage(equations=mux, counts=LoopWS.counts)
multiply = self.domain.issue(self.products, enabled=v.executes)
```

## Scale state across launches

The [scale window](../../examples/designs/mx_gemmini/spec/isa.py) gets
its field widths from the [configuration word](../../examples/designs/mx_gemmini/spec/isa_encoding.py).
A managed product sets the base to zero and takes tile counts from the
launch. Skipping execution preserves the configured base and counts,
even when scale DMA runs.

```python
managed = all_of(v.scale_managed, v.executes)
replacement = Equations(
    scale_base=select(managed, 0, current.dram),
    scale_tiles_i=select(managed, layout["i"].truncate(v.I), current.i),
    scale_tiles_j=select(managed, layout["j"].truncate(v.J), current.j),
)
selected = Equations(replacement, nums.Packing.scales)
```

The resident path checks the format tags, the three configured tile
counts and complete K groups before reusing a window. Its writeback
can target the opposite activation half. Both checks use the same plane
sizes as the load path.

Next → [Declare arithmetic](declare-arithmetic.md)
