---
id: mechanisms/legality
title: Legality checks
requires: []
any: ["queued_dependency", "scratchpad", "accumulator", "explicit_dma"]
facts: ["Machine.syncs[].orders", "Machine.syncs[].scope", "Machine.syncs[].depth", "Machine.hazard_resolution", "Machine.latencies[].completion", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].banks", "Design.software.memories.*.address_unit", "Machine.units[].in_flight"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/legality.md"]
---

# Legality checks

Applies before any schedule is emitted or measured. These checks refuse schedules whose synchronization or placement is unsound on the given machine; every other mechanism relies on them.

Catalog facet `legality`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Happens-before coverage of every producer-consumer pair.
- Live address ranges per store and any overlap with incoming writes.
- Whether each transformed schedule was actually re-checked.

## Mechanisms

### Check synchronization against the machine's ordering semantics (`sync_legality`)

- **Does:** Checks every producer-consumer pair for a happens-before path through syncs whose orders discharge the dependence.
- **Applies when:** The machine's event and visibility rules are declared. Traits: requires `queued_dependency`.
- **Target supplies:** Each sync's orders, scope and depth; completion kind per instruction. Facts: `Machine.syncs[].orders`, `Machine.syncs[].scope`, `Machine.syncs[].depth`, `Machine.hazard_resolution`, `Machine.latencies[].completion`.
- **Evidence it worked:** Happens-before paths, outstanding work and the visibility boundary.
- **Risks:** A fence checker cannot invent non-coherent cache maintenance.

### Check live local operands for placement and clobber hazards (`placement_legality`)

- **Does:** Refuses schedules that place a live operand where another write lands before its last read.
- **Applies when:** Storage geometry and access effects are explicit. Traits: requires `scratchpad`, `accumulator`.
- **Target supplies:** Store geometry and per-command access ranges. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Machine.memories[].banks`, `Design.software.memories.*.address_unit`.
- **Evidence it worked:** Address ranges, live operands and refused overlaps.
- **Risks:** Bank conflicts and throughput need a separate performance model.

### Represent stages, dependencies and counted loops explicitly (`schedule_tokens`)

- **Does:** Keeps stages, dependency tokens and bounded counted loops as typed structure in the schedule IR.
- **Applies when:** Kernel, call, loop and stage structure and token ownership are typed. Traits: any of `queued_dependency`, `explicit_dma`. Program prerequisite: explicit buffer ownership.
- **Target supplies:** Nothing beyond the machine model; target semantics are checked separately. Facts: `Machine.syncs[].orders`, `Machine.units[].in_flight`.
- **Evidence it worked:** IR plus selected pass order and the lowering's record of consuming it.
- **Risks:** Structural well-formedness does not prove target semantics.

## Practical notes

- Run placement and synchronization checks on the emitted program after every transformation, not only on the plan.
- Every ordering assumption names the design fact it comes from; anything unnamed is unknown and keeps its drain.
- Refusal is a valid outcome: leave the program unchanged and report the missing fact.

## Correctness hazards

- A fence checker cannot establish non-coherent cache maintenance.
- Structural well-formedness mistaken for target semantics.
- Bank conflicts treated as legality errors (they are performance).

## Anti-patterns

- Skipping checks on 'small' transformations.
- Defaulting an unknown ordering fact to 'ordered'.
- Checking the planned schedule instead of the emitted one.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
