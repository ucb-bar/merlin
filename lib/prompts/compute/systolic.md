---
id: compute/systolic
title: Systolic arrays
requires: ["systolic"]
any: []
facts: ["Machine.array_edge", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].banks", "Machine.memories[].accumulates", "Machine.units[].in_flight", "Machine.syncs[].depth", "Design.software.mappings[].tile", "Design.software.mappings[].stages"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/heavy-pass-recipes/reference/dense-recipes.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/shape-schedule-selection/reference/capacity-pipeline.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/roofline-and-utilization/reference/levers.md", "merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json"]
---

# Systolic arrays

Applies when contractions (matmul, pointwise and im2col-style convolution, attention products) run
on a square grid of multiply-accumulate cells of edge `E = Machine.array_edge`, fed from an operand
store and draining into an accumulator. Use it to pick the dataflow, tile sizes, loop order and
overlap for each contraction.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols

- `E` = `Machine.array_edge`; the primitive tile is `E x E` (M x N) with K stepped in units of `E`.
- `R_op`, `R_acc` = `rows` of the operand store and of the accumulator store (`Machine.memories[]`,
  the accumulator is the one with `accumulates`); `B_op`, `B_acc` = their `row_bytes`.
- `tiles_m = ceil(M/E)`, `tiles_k = ceil(K/E)`, `tiles_n = ceil(N/E)`.
- A full-K panel of one operand costs `tiles_k * E` operand rows; one output tile costs `E`
  accumulator rows.

## The three dataflows

| Dataflow | Resident in cells | Streams through | Reuse per operand | Wins when |
|---|---|---|---|---|
| Weight-stationary (WS) | one `E x E` block of B (K x N) | A rows enter, partial sums flow to the accumulator | B block reused across all M rows of the tile run; A used once per B block; partials leave every step | M is long relative to E (many rows share one weight block); K and N moderate |
| Output-stationary (OS) | one `E x E` block of C | A and B both stream along K | C stays in the cells for the whole K loop; no partial-sum traffic | K is deep relative to E; output is small enough that M x N tiles are few |
| Input-stationary (IS) | one `E x E` block of A (M x K) | B columns stream, partials leave | A block reused across all N columns | N is long relative to E; M short (decode-like, few rows) |

- WS pays a preload of `E` rows per weight block, amortized over the M rows that reuse it. If
  `tiles_m` is small the preload dominates: check preload count x preload latency against compute.
- OS pays fill (`~2E` skew cycles) and a drain/readout of `E` rows per output tile, amortized over
  `tiles_k` steps; a shallow K (`tiles_k` near one) makes OS mostly fill and drain.
- IS is WS with roles swapped; prefer it only when the hardware supports it and N/E dominates.
- Which dataflows exist is a trait (`weight_stationary`, `output_stationary`, `input_stationary`);
  some designs switch per command. Never assume a dataflow the design does not declare.

## What to measure first

- Useful MACs / (cycles x `E^2`): compute-ceiling attainment. Compare with useful / padded MACs
  to separate padding waste from stalls.
- Count of preloads, compute commands, loads and readouts per call (decoded from the emitted
  stream, not from the plan).
- Requested operand bytes vs logical bytes of A, B and C: a ratio above one is re-fetch.
- Busy fraction of load, compute and store units, and how much they overlap.

## Levers

**Tile to the array edge.** Choose M, N tile extents as multiples of `E` and K steps of `E`.
- Helps: every compute command fills all rows/columns.
- Costs: padding on ragged edges (see below).
- Verify: useful/padded MACs approaches one; cycles drop on ragged shapes too.

**Pad partial tiles explicitly.** Zero-pad K tails in both operands (zeros contribute nothing);
mask or discard padded M/N rows/columns at readout.
- Helps: keeps one command shape; avoids a slow scalar tail.
- Costs: wasted MACs of `(E - K mod E)/E` per K step; never pad K with non-zero garbage.
- Verify: exact output on shapes with `M, K, N` each not a multiple of `E`, including `< E`.

**Keep the accumulator resident across K.** Accumulate all `tiles_k` partials of an output tile
in the accumulator before reading it out once. An output block of `b_m x b_n` tiles needs
`b_m * b_n * E` accumulator rows, so `b_m * b_n <= R_acc / E` (half of that if you double-buffer
the accumulator).
- Helps: removes partial-sum readout and reload; one readout per output tile.
- Costs: accumulator capacity bounds the output block; larger blocks need more operand rows.
- Verify: readout count equals number of output tiles; accumulator store not re-read by host.

**Choose the full-K panel or segmented K from operand capacity.**
- Full-K panel pair fits when `tiles_k * (E + E) <= R_op` (one M panel + one N panel): retain the
  panel, iterate the other operand.
- Segmented K fits while `tiles_k * E + 2 * E <= R_op` (full LHS panel plus two RHS segments):
  keep LHS resident, double-buffer RHS K segments.
- Beyond that, split K into partial sums or shrink the panel; report a refusal rather than a
  silent fallback.
- Verify: loads per call fall; compare cycles of both families on shapes either side of each bound.

**Loop order to keep the larger-reuse operand stationary.** With WS, iterate M innermost under a
fixed weight block (K, N outer). With OS, iterate K innermost. Traversal of output tiles
(N before M or M before N) decides which operand is reloaded; no order wins everywhere.
- Verify: operand load bytes per useful MAC; time both orders per shape class.

**Retain the array-resident operand across tiles.** When consecutive output tiles reuse the same
weight block (same K, N indices), skip the re-preload, if the design guarantees the cells keep it.
- Verify: preload count drops; outputs exact; the design declares preload persistence.

**Double-buffer operand stores.** Split the operand window in two slots per streaming operand;
load slot `i+1` while computing from slot `i`. Requires `2 x` the streaming footprint.
- Costs: halves the largest resident tile; needs ordering (load waits on prior reader of the slot).
- Verify: load/compute overlap fraction rises; total cycles fall (overlap alone is not a win).

**Overlap readout/epilogue with compute.** Split the accumulator into two windows; read out
window A (scale, bias, activation, narrowing) while computing into window B; or issue a tile's
readout as soon as its last K step commits.
- Costs: halves the output block; needs a declared read-after-pending-write guarantee.
- Verify: accumulator-busy cycles and drain count fall; exact outputs.

**Cut issue and configuration overhead.** Hoist configuration out of loops, merge repeated
configuration, issue larger commands, remove fences that order nothing (keep only those the
design's ordering does not already give). Queue depths (`Machine.syncs[].depth`,
`Machine.units[].in_flight`) bound how much can be issued ahead.
- Verify: host issue cycles and command count fall; cycles fall.

## Legality and numerics hazards

- Operand, accumulator and in-flight double-buffer windows must not overlap; reserve rows used
  by other live kernels before splitting stores.
- A K-step drain orders load-after-compute, compute-after-load and accumulator updates. Remove it
  only where the design's command ordering provably orders the same pairs.
- Accumulate vs overwrite: the first K step must overwrite (or start from the bias), later steps
  accumulate. Getting this wrong on the first K tile of a reused accumulator address leaks the
  previous tile's sums.
- Padding rows/columns must never be written to real output addresses.
- Integer accumulation order is free; floating accumulation order is not (see numerics prompts).

## Anti-patterns

- A fixed LHS/RHS split of the operand store written into the lowering regardless of shape.
- Tile sizes chosen by `if M == ...`; use capacity predicates and measured crossovers instead.
- Fencing every command "to be safe" — prevents all overlap.
- Reading out partial sums to main memory between K tiles when the accumulator could hold them.
- Claiming a speedup from fewer commands or fewer drains without matched cycle measurements.
