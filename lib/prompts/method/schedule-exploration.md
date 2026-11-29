---
id: method/schedule-exploration
title: Schedule exploration
requires: []
any: []
facts: ["Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].banks", "Machine.units[].in_flight", "Machine.array_edge", "Machine.hierarchy.levels", "Design.software.mappings.*.tile", "Design.software.memories.*"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/explore-schedules/SKILL.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/explore-schedules/reference/evidence.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/joint_pass_guidance.py"]
---

# Schedule exploration

Applies whenever a choice the compiler fixes (loop order, tile extents, buffering depth, whether to
apply a pass, epoch length) could reasonably differ by shape or by resource regime. Search the choice
instead of hand-picking it, and make the winning rule a function of shape and hardware facts.

## Define the space from facts

- Enumerate knobs that the target can actually realize: tile extents in multiples of the array edge
  or lane width, buffer slot counts up to capacity / footprint, loop orders over the source axes,
  epoch lengths up to queue depth, fusion on/off.
- Bound every knob by facts (`Machine.memories[]`, `Machine.units[].in_flight`,
  `Machine.array_edge`, `Machine.hierarchy.levels`). A knob range typed in by hand is a hidden
  hardware constant.
- Keep the space small and finite: a few values per knob, a few knobs per family. Explore small
  bundles together when one knob enables another (residency enables fewer loads only with the right
  loop order).

## Prune before measuring

1. **Legality:** each candidate must pass placement, capacity, synchronization and numerical checks.
   Storage fit is legality, not profitability.
2. **Structure:** drop duplicates (candidates that emit identical programs) and candidates whose
   emitted code does not change.
3. **Cheap screen:** rank by a static metric (requested bytes, command count, padded work) or a cost
   model, but only to order measurement. Missing metrics stay unknown, never zero.
4. **Measure** the survivors on the target, on the same inputs, under one measurement setup.

## Shapes: training and held-out

- Freeze two disjoint shape sets per family before exploring: a training set to choose with and a
  held-out set to check with. Include large shapes, tails (non-multiples of the tile), long thin
  shapes, and shapes on both sides of every capacity boundary.
- Generate shapes from random or parametric ranges, not from a workload's layer list.
- A held-out shape used to revise a rule becomes training data; replace it with a fresh one.
- If the winner on training does not hold on held-out shapes, keep alternatives or find the
  shape/resource feature that separates them; never key on the shapes themselves.

## Turning results into rules

- Express choices as predicates over hardware-relative features: tile counts, tail fraction, live
  bytes / capacity, reuse distance, transfer demand / compute demand, aspect ratio.
- Compare both sides of each proposed boundary and aligned versus ragged neighbors.
- Prefer the simpler rule when measurements cannot distinguish alternatives. Keep the incumbent
  where evidence is missing, noisy or regresses.
- Start with coarse regions; refine only where paired measurements show a crossover.

## Record why a choice won

For each kept rule record: the knob values, the predicate, the legality premises, the shapes it was
chosen and checked on, the measured gain and any regressions, and what is still unknown. For each
rejected candidate record the reason: illegal, no emitted change, numerically wrong, or slower.

## Anti-patterns

- Selecting a schedule by matching exact dimensions (`if M == ... and K == ...`).
- A table of hand-tuned schedules keyed by shape.
- Ranking on a static score and never measuring.
- Exploring on the same shapes used to report the result.
- One agent turn per parameter value instead of a bounded automated sweep.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
