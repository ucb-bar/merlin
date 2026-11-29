---
id: compute/reduction-tree
title: Adder-tree and dot-product engines
requires: ["reduction_tree"]
any: []
facts: ["Machine.units[].lanes", "Machine.units[].in_flight", "Machine.latencies[]", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Design.numerics.reductions", "Design.numerics.formats", "Design.software.mappings[].tile"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/roofline-and-utilization/reference/levers.md"]
---

# Adder-tree and dot-product engines

Applies when the compute unit multiplies `W` element pairs per step and sums them through an adder
tree into one (or a few) scalar results per lane: an inner-product engine. Parallelism is along K
inside a lane, and along M/N only across lanes or across independent dot products in flight.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols

- `W` = reduction width (products summed per tree pass), from the unit's `lanes` or the mapping's
  K tile (`Design.software.mappings[].tile`).
- `L` = number of independent tree lanes (output elements produced per step), `P` = tree pipeline
  depth in cycles (`Machine.latencies[]` result latency of the reduction instruction).
- `D` = independent dot products the unit accepts in flight (`Machine.units[].in_flight`).
- Partial-sum, accumulator and result formats come from `Design.numerics.reductions`.

## How it differs from a systolic array

- A systolic array reuses each operand across `E` cells spatially; a tree reuses nothing inside
  one pass: every pass consumes `W` fresh A elements and `W` fresh B elements per lane.
- So operand bandwidth per MAC is higher; reuse must come from the operand store or registers
  (broadcast one operand, keep the other in local storage), not from the datapath.
- M/N parallelism exists only through `L` lanes and pipelined independent outputs. A single
  output element with short K leaves most of the tree idle.

## What to measure first

- Useful MACs / (cycles x `W x L`): tree utilization.
- K-tail waste: fraction of passes with fewer than `W` live products.
- Stall cycles waiting on tree results (dependent accumulation) vs waiting on operands.
- Operand bytes fetched per pass vs the store's read bandwidth (`row_bytes`, ports): a tree is
  often bandwidth-bound before it is compute-bound.

## Levers

**Match K blocking to W.** Step K in chunks of exactly `W` so each pass is full; put the
`K mod W` remainder in one final pass.
- Verify: passes per output = `ceil(K/W)`; utilization on K not a multiple of `W` stays close to
  `K / (W * ceil(K/W))`.

**Handle K tails by zero-fill or masking, never by garbage.** Zero-pad both operands of the tail
pass, or use the unit's lane mask if declared. A padded value that is not zero changes the sum.
For floating formats, a padded `-0`/NaN can also change the result; pad with `+0`.
- Verify: exact output on `K < W`, `K = W + 1`, and prime K.

**Broadcast vs per-lane operands.** If the `L` lanes share one A vector (broadcast) and each takes
its own B column, A is fetched once per pass and B `L` times: lay B out so the `L` columns for one
K chunk are contiguous in one store row. If each lane has private operands, pack per-lane panels.
- Costs: broadcast forces all lanes to the same row of A (same M index), so `L` must map to N.
- Verify: operand bytes per pass and store-port busy fraction.

**Pipeline independent dot products to hide tree latency.** A dependent chain (accumulate pass
`j+1` onto the result of pass `j`) waits `P` cycles per pass. Interleave at least `min(P, D)`
independent outputs (different M or N indices) so the tree accepts a new pass every cycle.
- Costs: one live partial sum per interleaved output (registers or accumulator rows).
- Verify: issue rate approaches one pass per cycle; stall cycles on result latency drop.

**Accumulate in local registers vs a separate accumulator store.** If the tree has a feedback
register per lane, keep the running sum there for all `ceil(K/W)` passes and write once. If sums
must go to an accumulator store, group passes so each store row is updated once per K chunk
group, and read out once at the end.
- Verify: accumulator-store writes per output element; readout count equals output count.

**Split K across lanes for small M x N.** When there are fewer outputs than `L`, assign K slices of
one output to several lanes and add the lane partials afterwards.
- Costs: an extra reduction step and, for floating formats, a different summation order.
- Verify: utilization on narrow outputs; numerics within the stated tolerance.

**Fuse the epilogue into the final pass.** Bias add, scale, clamp and narrowing at the moment the
last partial sum is ready avoids storing the wide accumulator.

## Legality and numerics hazards

- Where rounding happens: products may be exact or rounded; the tree may add in full precision and
  round once at the root, or round at every adder level. Read `Design.numerics.reductions`
  (`mac`, `add`, `partial_sum`, `accumulator`) and reproduce that order in the reference.
- Floating trees are not order-equivalent to a sequential loop: changing `W`, splitting K across
  lanes or changing tail placement changes results. Integer trees are exact if no level overflows.
- Partial-sum width bounds K per pass and per accumulation: check `ceil(K/W)` passes x per-pass
  maximum against the accumulator width (see `numerics/int8-int32-accumulation`).
- Interleaving outputs must not reuse a live partial-sum location before its final write.

## Anti-patterns

- Mapping one output element per call with K below `W`: most of the tree adds zeros.
- Reading the partial sum back to the host between K chunks.
- Treating the tree like a systolic array and expecting operand reuse from the datapath.
- Assuming the root rounding of one design when the design's numerics say otherwise.
