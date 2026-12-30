---
id: compute/outer-product
title: Outer-product and matrix-accumulator tile units
requires: ["outer_product"]
any: []
facts: ["Machine.units[].lanes", "Machine.units[].in_flight", "Machine.latencies[]", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].accumulates", "Design.numerics.reductions", "Design.software.mappings[].tile"]
sources: []
---

# Outer-product and matrix-accumulator tile units

Applies when one instruction takes a column vector `a` (length `T_m`) and a row vector `b`
(length `T_n`) and adds their outer product `a b^T` into a `T_m x T_n` accumulator tile held in
dedicated tile registers or an accumulator array. Each K step is a rank-1 update; K is the
streaming loop.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols

- `T_m x T_n` = accumulator tile shape (from `Design.software.mappings[].tile` or the accumulator
  memory's `rows` x elements per `row_bytes`).
- `Z` = number of accumulator tiles the unit holds at once (accumulator memory `rows` / `T_m`, or
  the declared tile-register count).
- `P` = latency of one rank-1 update into the same tile (`Machine.latencies[]`).
- `V` = operand vector length the feeding unit loads per instruction (`Machine.units[].lanes`).

## What to measure first

- Useful MACs / (cycles x `T_m x T_n`): rank-1 throughput attainment.
- Operand bytes loaded per rank-1 update: ideal is `T_m + T_n` elements; more means re-packing or
  misaligned panels.
- Accumulator spill/fill count (tile stores/loads that are not the final readout).
- Dependent-update stalls: back-to-back updates into one tile when `P > 1`.

## Levers

**Shape the register block from accumulator capacity.** With `Z` tiles, compute an output block of
`z_m x z_n` tiles (`z_m * z_n <= Z`) so one loaded `a` panel slice feeds `z_n` updates and one `b`
slice feeds `z_m`. Arithmetic intensity per K step is `z_m*T_m*z_n*T_n / (z_m*T_m + z_n*T_n)`;
prefer the most square block that fits.
- Costs: leaves fewer tiles for double-buffering readout.
- Verify: operand bytes per MAC fall by the predicted ratio; cycles fall.

**Make K the inner streaming loop.** For each output block: zero (or bias-load) the tiles, loop
over all K issuing one rank-1 update per tile per k, then read out once. Do not put K outside the
output block loop — that forces spilling every tile every k.
- Verify: tile stores per output block = one readout.

**Pack operand panels.** Store A as K-major panels of `z_m*T_m` contiguous elements per k and B as
K-major panels of `z_n*T_n` per k, so each update loads unit-stride vectors. Prepack constant
weights offline (see `compute/scalar-host`).
- Costs: pack time and buffer for the activation panel; amortize over N/(z_n*T_n) reuses.
- Verify: operand loads are unit-stride and full-width; packing time measured separately.

**Interleave tiles to hide update latency.** Issue updates round-robin across the `z_m*z_n` tiles
so consecutive updates target different tiles; with at least `P` tiles in rotation the unit never
waits on its own result.
- Verify: stall cycles on accumulator dependency approach zero.

**Avoid accumulator spills.** A spill writes `T_m*T_n` wide elements and a fill reads them back —
far more bytes than the operands of one update. Spill only when K must be split (e.g. memory-bound
panels), and then split into as few segments as capacity allows.
- Verify: spill/fill bytes vs operand bytes; cycles with and without the split.

**Overlap readout with the next block.** If `Z` permits, reserve some tiles for the next output
block and read out the finished ones while the next block's K loop runs. Fuse bias, scale,
activation and narrowing into the readout path when the design declares it.
- Verify: readout cycles hidden under compute; exact outputs.

## Interaction with the feeding vector unit

- The vector unit loads `a` and `b` slices; if it cannot load `T_m + T_n` elements per update at
  the update rate, the tile unit starves. Compare required bytes/cycle with the vector load path.
- Keep operand slices in vector registers across the `z_n` (or `z_m`) updates that reuse them; one
  load per slice per k, not per update.
- Mode switches between vector and tile execution can have a cost; batch tile work into long runs.
- Epilogues that the tile unit cannot apply run on the vector unit after readout; keep them in
  registers and fuse into the readout loop instead of a separate pass over memory.

## Legality and numerics hazards

- Tile initialization: the first update must start from zero or the bias, not from a stale tile.
- Ragged edges: M/N tails smaller than `T_m`/`T_n` need masked updates or zero-padded panels and
  masked readout; never store padded rows/columns into real output.
- Floating rank-1 accumulation order is k-sequential per element; splitting K and summing segments
  later changes rounding (see `numerics/mixed-precision-float`).
- Widening products (narrow operands into wide tile elements) bound K by the accumulator width.

## Anti-patterns

- One output tile at a time with operands reloaded per update (intensity of a single tile only).
- Spilling tiles every k because the loop nest put K outermost.
- Repacking constant weights on every call.
- Using the tile unit for very small K where setup and readout dominate; time it against the
  vector path instead of assuming the matrix unit wins.
