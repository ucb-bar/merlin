# Bind scale and codebook transfers

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) keeps B in
the array across I. The loop fetches scales and optional lookup tables
with the panels. The product selects the scale window. Fetch and compute
may overlap.

```python
domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=DMA.offset_limit)
resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)
blocks = domain.grouped_along(v.K, elements=v.sw.scale_block, step=v.T)
tiles = domain.paired(rows=v.ipair, columns=v.pair, columns_per_unit=2, address_limit=DMA.loop_end, fold=Packing.fold)
```

The pitch field gives the byte step.

```python
SCALES = ctrl.PlaneLoad("MX_LOAD_SCALES", "E8M0 scale DMA", direct=("i", "j", "k", "resident"))
```

## Read the product

Each input carries its own scales and lookup table, next to its address.
The two sides are enabled independently.

```python
MVIN, MVIN2, MVIN3 = DMA.loads(self.load_ports("MVIN"))
scales = SCALES.port(self.isa, self.blocks, rows=v.scale_rows)
A = MVIN(
    v.A, transpose=v.transpose_a, scales=scales(v.A_scale, shift=v.narrow_act, when=v.A_scales_loaded),
    table=HALF_TABLES.at("activation codebooks", v.A_lut, books=v.act_books, bits=v.lut_bits_a),
)
B = MVIN2(
    v.B, transpose=v.transpose_b, trim=False, scales=scales(v.B_scale, shift=v.narrow_type, when=v.scale_managed),
    table=HALF_TABLES.at("weight codebooks", v.B_lut, books=v.weight_books, bits=v.lut_bits_b),
)
D = MVIN3(v.D, narrow=v.low_d, requires=v.bias_width_matches)
C = self.domain.output(v.C, self.tiles)
return C.write(A @ B + D)
```

The ISA binds the three loads to banks 0, 1 and 2. Their bank order
selects the ports for A, B and the seed D. The output layout
determines the traversal, including the paired tiles and their address limit.

The launch selects D’s element spacing. Its load port selects the transfer
width. MX requires them to agree whenever the loop loads D. The
`bias_width_matches` equation reads the flag from `product.seed.via`, so
changing the assigned port also changes the source of the check.

## Read the packing rule

A direct FP6 value occupies one byte. With a lookup table, each FP6
index occupies four bits. The [arithmetic](../../examples/designs/mx_gemmini/spec/nums.py)
uses that distinction to decide how many values fit in a row.

```python
def direct_fp6(fmt: Formula, lut: Formula) -> Formula:
    return (fmt == MX_FP6) & ~lut


def packed(fmt: Formula, alternate: Formula, lut: Formula) -> Formula:
    """Direct FP6 occupies a byte. An FP6 table index occupies a nibble."""
    return ((fmt != MX_FP8) | alternate) & ~direct_fp6(fmt, lut)
```

The format field is an integer. The alternate and lookup selectors
are single bits, so `~lut` means that lookup is off.

## Fetch the operands

`product.fetch` loads the panels together with the scales and tables that
A and B carry. An unmanaged launch can reuse resident scales.

```python
fetch = product.fetch(self.flags, self.stores.host, layout, DMA.bursts, requires=self.active)
multiply = self.domain.issue(
    self.products, self.routing, Packing.tables(self.blocks.complete), product.scales.equations,
    ScaleWindow.selected, enabled=v.executes, CONFIG_SCALE_MEM=v.executes * v.scale_managed,
)
```

## Scale state across launches

The [scale window](../../examples/designs/mx_gemmini/spec/isa.py) gets
its field widths from the [configuration word](../../examples/designs/mx_gemmini/spec/isa_encoding.py).
A managed product sets the base to zero and takes tile counts from the
launch. Skipping execution preserves the configured base and counts,
even when scale DMA runs.

```python
walk = nums.Packing.scale_walk(current.dram, current.i, current.j)
managed = flag.scale_managed & flag.executes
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
