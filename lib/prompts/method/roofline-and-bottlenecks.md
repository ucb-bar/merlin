---
id: method/roofline-and-bottlenecks
title: Roofline and bottleneck attribution
requires: []
any: []
facts: ["Machine.array_edge", "Machine.units[].lanes", "Machine.units[].kind", "Machine.units[].executes_on", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].read_ports", "Machine.latencies[].issue", "Design.software.mappings.*.tile"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/roofline-and-utilization/SKILL.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/roofline-and-utilization/reference/fields.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/roofline-and-utilization/reference/levers.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/read-command-buffer/SKILL.md"]
---

# Roofline and bottleneck attribution

Applies to every target once a kernel produces correct results and a cycle count. Use it to decide
which cost to attack next, instead of applying every available transformation.

## Floors

- **Compute floor** = ceil(useful MACs / peak MACs per cycle). Peak comes from the compute facts
  (array edge squared times multipliers per element, or lanes times ops per lane, summed over units
  that can issue at once). Useful MACs are the source operation's MACs, not the padded work.
- **Traffic floors** = logical bytes read (or written) / peak bytes per cycle of the memory path.
  Logical bytes are each tensor once, not what the program requested.
- **Bound** = the larger floor; `bound_by` names it. Gap ratio = cycles / bound; headroom = cycles -
  bound. Rank work by absolute headroom (where the cycles are) and by low utilization (where the
  attainment is poor); they find different cases.
- The floors are lower bounds, not predictions. They omit fill and drain, issue, host work, cache
  maintenance and dependencies. A schedule beating the compute floor means the accounting is wrong.

## What to measure first

- Cycles of the complete call on the target, plus the per-unit busy time if the target exposes counters.
- Requested bytes per operand / logical bytes (traffic amplification).
- Useful MACs / padded MACs (edge and padding waste).
- Commands by class per compute command: loads, configuration, compute, readout, fences. Use dynamic
  counts (static sites times trip counts).
- Host instructions between device commands.

## Attributing time

Split the call into: host issue (instruction and payload construction), transfers in, compute,
accumulator readout and transfers out, synchronization stalls, and host-side pre/post work (packing,
epilogues, cache maintenance). Intervals overlap on concurrent units; never sum overlapping unit
times into a total, and never treat a modeled reservation as measured occupancy. Missing attribution
stays unknown, not zero.

## Signal to lever

| Signal | Likely cause | Lever | Open |
|---|---|---|---|
| compute-bound, low utilization, padded/useful well above 1 | tiles do not fill the array or lanes | tile extents from array and storage facts, small tails | `mechanisms/scheduling`, `mechanisms/storage` |
| compute-bound, large gap, host or command issue busy | many small commands, per-tile configuration | larger commands, hoist/dedupe configuration, fewer fences | `mechanisms/issue`, `mechanisms/synchronization` |
| traffic-bound, amplification above 1 | operands re-fetched | keep operands resident, loop order that keeps the larger operand stationary | `mechanisms/storage`, `mechanisms/movement` |
| traffic-bound, amplification near 1, units serialized | loads, compute and readout do not overlap | double buffering, prefetch, early readout | `mechanisms/overlap` |
| many small transfers | per-transfer overhead | coalesce, strided transfers | `mechanisms/movement` |
| accumulator or local store busy | capacity or port pressure | shorter lifetimes, separate operand and partial-sum storage, earlier readout | `mechanisms/storage`, `mechanisms/overlap` |
| host work between device commands | epilogue or packing on the host | fuse epilogues into readout, hoist immutable preparation | `mechanisms/fusion`, `mechanisms/packing` |
| one kernel holds most of a connected program's time | that kernel's schedule | work its family first | all |

## Deciding what to optimize next

- Prefer a lever that serves a whole operator family or size class over one case.
- Predict what signal the lever should move (fewer bytes, fewer commands, more overlap) and check that
  signal moved before believing a cycle change.
- Keep a change only if outputs still match and complete-call cycles fall beyond measurement noise on
  the same cases, including held-out shapes.
- Re-attribute after each kept change; the bottleneck moves.

## Anti-patterns

- Optimizing instruction or command counts as if they were the score.
- Claiming utilization from a model's reservation share.
- Assuming peak rate, array size or bandwidth instead of reading the facts.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
