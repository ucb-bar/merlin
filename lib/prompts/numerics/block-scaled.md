---
id: numerics/block-scaled
title: Block-scaled formats
requires: ["block_scaled"]
any: []
facts: ["Design.numerics.formats", "Design.numerics.reductions", "Design.numerics.functions", "Machine.array_edge", "Machine.memories[].row_bytes", "Machine.memories[].rows", "Design.software.mappings[].tile"]
sources: []
---

# Block-scaled formats

Applies when operands are stored as narrow elements (possibly sub-byte) that share one scale or
exponent per block of `Bs` consecutive elements along K (microscaling-style formats). Use it to
align blocks with tiles, lay out scales, decide where scales are applied, and decode efficiently.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols

- `Bs` = block size along K (elements sharing one scale), element bits `eb`, scale format and bits
  `sb` (`Design.numerics.formats`).
- Tile K extent `Tk` (`Design.software.mappings[].tile`, or `E = Machine.array_edge` steps).
- Effective bits per element: `eb + sb / Bs`.
- A scale is typically a power of two (shared exponent) or a small float; the dot product of one
  block pair is `s_a * s_b * sum_{i in block} a_i * b_i`.

## What to measure first

- Fraction of cycles spent decoding/unpacking elements and applying scales vs MACs.
- Bytes moved per useful MAC including scale bytes.
- Number of scale applications per output (ideal: once per block pair inside the datapath, or once
  per output if scales are uniform).

## Alignment

- Choose `Tk` as a multiple of `Bs` so no block straddles two K tiles; then each K tile carries
  whole blocks and `Tk / Bs` scales per row. If `Bs > Tk`, a block spans several K steps and its
  scale must be held across them.
- K tails: the last block may be partial. Pad elements with zero (zero contributes nothing whatever
  the scale) and keep the block's real scale; never pad the scale with an arbitrary value if the
  padded elements could be non-zero.
- Block boundaries follow the logical K index of the reference, not the physical layout after
  packing; transposes and im2col must keep blocks along K.

## Scale storage and layout

- Store scales in a separate dense array, laid out so the scales for one K tile of one operand
  panel are contiguous (e.g. `[row][k_block]` matching the panel's traversal order), and loaded
  alongside the element tile.
- Interleaving scales inside element rows breaks row alignment of the element data; prefer a
  separate scale region unless the design's operand path expects interleaving.
- Prepack constant weights with their scales offline in the device layout.

## Where to apply scales

- **Per block inside the datapath:** the hardware multiplies each block-pair partial sum by
  `s_a * s_b` (or adds exponents) before accumulating into a wide accumulator. Exact to the
  format's definition; requires the unit to support it.
- **Per block in software:** accumulate each block pair's integer/narrow partial sum separately,
  scale, then add into a wide float accumulator. Costs one scale-multiply per block pair per
  output; acceptable only when `Bs` is large relative to that overhead.
- **At readout:** legal only if the scale is uniform along all of K for that output (e.g. one
  scale per row of A and one per column of B). Then accumulate raw products across K and apply
  `s_a[m] * s_b[n]` once at readout. Not legal when scales vary per block along K.
- Check which of these the reference performs: applying per block vs at the end changes rounding
  even when it is algebraically equal.

## Packing sub-byte elements

- Pack `8 / eb` elements per byte in K order, with a declared nibble/bit order; keep each block
  starting on a byte (ideally a row) boundary so unpacking is shift-and-mask without carries.
- Row capacity in elements is `row_bytes * 8 / eb`; tile and capacity planning must use packed
  sizes for elements plus scale bytes.
- Sign extension for signed sub-byte integers and the element-to-value table for tiny floats must
  match the format definition exactly.

## Decode costs

- If the datapath cannot consume the packed format, a decode step (unpack, sign-extend or table
  lookup, multiply by scale) runs on a vector or host unit; it can dominate. Decode once into the
  operand store and reuse across the other operand's tiles rather than decoding per use.
- Decoding constant weights at load time trades memory for compute; measure both.

## Legality and numerics hazards

- Scale application order and precision are part of the contract; folding `s_a * s_b` into one
  multiply may round differently from two multiplies.
- Shared-exponent formats can underflow small elements of a block with one large element; that is
  the format's behavior and the reference must use the same block grouping.
- Changing `Bs` or block alignment (e.g. by a layout transform) is a different format, not a
  schedule change.

## Anti-patterns

- `Tk` not a multiple of `Bs`, splitting blocks across tiles.
- Applying scales at readout when they vary along K.
- Re-decoding constant weights every call.
- Capacity planning in unpacked element sizes.
- Verifying only with uniform scales, which hides block-alignment bugs; test with distinct scales
  per block and partial final blocks.
