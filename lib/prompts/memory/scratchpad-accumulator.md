---
id: memory/scratchpad-accumulator
title: Scratchpad and accumulator stores
requires: ["scratchpad", "accumulator"]
any: []
facts: ["Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].banks", "Machine.memories[].accumulates", "Machine.array_edge", "Design.software.memories[].address_unit", "Design.software.mappings[].tile", "Design.numerics.reductions"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/shape-schedule-selection/reference/capacity-pipeline.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/storage.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/overlap.md", "merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json"]
---

# Scratchpad and accumulator stores

Applies when the compiler places data explicitly in a software-managed operand store (scratchpad)
and a separate accumulator store that holds wide partial sums and supports accumulate-on-write.
Use it to plan capacity, assign addresses, decide residency, and avoid silent corruption.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols and units

- Operand store: `R_op` rows of `B_op` bytes; accumulator store: `R_acc` rows of `B_acc` bytes
  (`Machine.memories[]`; pick stores by role and row width, never by name).
- Elements per row: `B_op / bytes(operand format)` and `B_acc / bytes(accumulator format)`
  (formats from `Design.numerics.reductions`). With an array of edge `E`, one `E x E` operand tile
  is `E` operand rows; one output tile is `E` accumulator rows.
- Address unit: `Design.software.memories[].address_unit` says whether addresses count bytes,
  words, lines or local rows. Some designs encode the store selection and accumulate/overwrite
  mode in high bits of a row address.

## What to measure first

- Peak live rows per store over the schedule vs `R_op` / `R_acc`.
- Loads per useful MAC and re-fetched bytes (requested vs logical operand bytes).
- Readouts per output tile (ideal: one) and accumulator-busy cycles.
- Address ranges of every live operand and result window, decoded from the emitted commands.

## Capacity planning

- Reserve first: rows held by other live kernels, constants, or a resident operand from a previous
  layer. Split only what remains.
- Operand windows: `lhs_rows + rhs_rows (+ second slots when double-buffered) <= R_op_free`.
  A full-K panel costs `ceil(K/E) * E` rows; double-buffering a streaming operand doubles its
  window.
- Accumulator windows: an output block of `b_m x b_n` tiles needs `b_m * b_n * E` rows;
  `<= R_acc` for single, `<= R_acc / 2` per window for readout/compute overlap.
- Enumerate only blocks that fit these budgets; then choose among legal blocks by measurement, not
  by a fixed rule. A shape where no block satisfies a pipeline's premise is a refusal for that
  pipeline, and the next alternative applies.

## Levers

**Retain one operand across many tiles.** Keep the operand with the largest reuse (often constant
weights, or a full-K activation panel) resident while the other streams. Plan its window once, then
stream the other operand through the remaining rows.
- Verify: decoded load count and bytes fall; outputs exact; residency must survive between the
  commands that use it (nothing else writes those rows).

**Keep operand and partial-sum lifetimes separate.** Operand rows can be released once the compute
that reads them completes; accumulator rows live until readout completes. Release on completion,
never on issue.
- Verify: independent live intervals per window in the decoded schedule.

**Double-buffer operand windows and accumulator windows.** Alternate slots so loads into one slot
overlap compute from the other, and readout of one accumulator window overlaps compute into the
other.
- Costs: halves resident tile size; needs explicit ordering (write-after-read on slot reuse).
- Verify: overlap fraction and cycles; capacity checks pass with both slots live.

**Initialize partial sums once.** Zero or bias-load an accumulator tile at the first K step (via
overwrite mode or a preload), accumulate on later steps.
- Verify: initialization count equals output tile count; outputs exact when a window is reused for
  a different output tile.

**Read out at the final-K frontier.** Issue each tile's readout as soon as its last K step
commits, if the design guarantees readout sees the pending accumulate.

## Legality hazards (the ones that silently corrupt output)

- **Overlap from a destination chosen for a smaller tile.** An address picked for an `E`-row tile
  and then used for a larger block (or for a ragged tile that was rounded up) writes into the next
  window. Recompute every window's extent from the actual block, including padding, and check all
  live windows are disjoint.
- **Mixed address units.** Never add a byte offset to an encoded row address or vice versa;
  convert at one place (`row = byte_offset / row_bytes` with exact divisibility) and keep encoded
  mode/selection bits out of arithmetic. An off-by-`row_bytes` factor usually still lands inside
  the store and produces plausible wrong numbers.
- **Accumulate vs overwrite on readout and write.** Accumulate-mode writes add into whatever is
  there; a reused accumulator address without an overwrite first step leaks the previous tile.
  Readout may also clear or not clear; do not rely on either unless declared.
- **Accumulator element width.** Rows of the accumulator hold wider elements than operand rows;
  an operand-store row count is not an accumulator row count.
- **Release on issue.** Reusing rows whose reader has been issued but not completed races.
- **Padding writes.** Padded rows/columns of a ragged tile must land in owned scratch, never in a
  neighboring live window or real output.

## Anti-patterns

- A fixed split of the operand store (some rows for LHS, the rest for RHS) independent of shape.
- Hard-coded accumulator base addresses reused across differently sized tiles.
- Byte offsets computed and then passed where row addresses are expected.
- Reading out partial sums to main memory between K tiles when the accumulator can hold them.
- Assuming capacity grants overlap: overlap also needs the design's ordering guarantees.
