---
id: mechanisms/synchronization
title: Synchronization mechanisms
requires: []
any: ["queued_dependency", "software_hazards", "accumulator"]
facts: ["Machine.syncs[].orders", "Machine.syncs[].scope", "Machine.syncs[].depth", "Design.software.programming.hazard_policy", "Design.software.programming.issue_order", "Machine.memories[].rows", "Design.software.readout_bindings"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/synchronization.md"]
---

# Synchronization mechanisms

Applies when commands complete asynchronously and the schedule places drains, fences or waits. These mechanisms replace per-command drains with epochs justified by declared ordering facts. Read `communication/queues-and-fences` first.

Catalog facet `synchronization`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Fences per compute and per output tile, by kind.
- Cycles stalled at each drain.
- A completion-order check over the emitted stream: every hazard pair covered by a fact or a drain.

## Mechanisms

### Remove redundant barriers and configuration (`barrier_cleanup`)

- **Does:** Proposes barriers and configuration writes that are redundant given complete command effects; never moves or inserts work.
- **Applies when:** The complete effects of every command and the original ordering law are known. Traits: requires `queued_dependency`.
- **Target supplies:** Queue completion semantics and per-command effects. Facts: `Machine.syncs[].orders`, `Machine.syncs[].scope`, `Machine.syncs[].depth`, `Design.software.programming.hazard_policy`.
- **Evidence it worked:** Fence counts and retained dependency paths.
- **Library entries:** `dense.panel_epochs`, `config.elide`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** A proposal is not authority: every removed barrier must map to an ordering fact.

### Group convolution computes into epochs drained only at boundaries (`convolution_compute_epochs`)

- **Does:** Drains the device at epoch boundaries and before stores instead of after every compute.
- **Applies when:** Hardware orders a load before the compute reading its rows, a later write after the compute or readout reading them, and accumulator results before readout, each from command-ordering facts. Traits: requires `scratchpad`, `accumulator`. Program prerequisite: convolution.
- **Target supplies:** An ordering fact (or unknown) for every hazard class; a real full drain for epoch ends. Facts: `Design.software.programming.hazard_policy`, `Design.software.programming.issue_order`, `Machine.syncs[].orders`, `Machine.syncs[].scope`.
- **Evidence it worked:** Fences per compute, commands before and after, a completion-order check with zero hazard pairs, exact outputs and cycles on the same cases.
- **Risks:** Any hazard without a fact must keep its drain.

### Merge the reduction steps of each output block into one epoch (`dense_panel_epochs`)

- **Does:** Drains once per output block instead of after every reduction step of a two-window panel pipeline.
- **Applies when:** A compute waits in hardware for the older load into its rows, a load waits for older computes reading its rows, and accumulator updates land in order, each from command-ordering facts. Traits: requires `scratchpad`, `accumulator`. Program prerequisite: dense contraction on a two-window panel pipeline.
- **Target supplies:** An ordering fact (or unknown) per hazard; a real full fence for the remaining drains. Facts: `Design.software.programming.hazard_policy`, `Design.software.programming.issue_order`, `Machine.syncs[].orders`, `Machine.syncs[].scope`.
- **Evidence it worked:** Fences per output tile, commands before and after, completion-order check with zero hazard pairs, exact outputs and cycles.
- **Library entries:** `dense.panel_epochs`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Removing the drain before readout reads partial sums.

### Retain a shared right operand across sibling products with checked epochs (`shared_rhs_epochs`)

- **Does:** Keeps the shared operand resident, loads each full-reduction left panel once across output columns, and composes per-member completion epochs.
- **Applies when:** Siblings share the same immutable complete operand, external buffers are disjoint, every output stays live, and full-reduction panels fit. Traits: requires `scratchpad`, `accumulator`. Program prerequisite: sibling dense contractions sharing one immutable right operand.
- **Target supplies:** Reuse, ordering and readout rules per member; a real final completion. Facts: `Machine.memories[].rows`, `Design.software.programming.hazard_policy`, `Machine.syncs[].orders`, `Design.software.readout_bindings`.
- **Evidence it worked:** Member and output roster, transfer rectangles and bytes per operand, configuration and completion counts, ordering verdict, exact outputs and cycles across neighboring shapes.
- **Library entries:** `dense.shared_rhs`, `dense.shared_rhs_panels`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Analyze traffic for both operands, not only the retained one; unavailable premises must keep drains.

### Order a convolution's final producer and readouts by declared dependencies (`convolution_readout_epochs`)

- **Does:** Lets readouts follow their final producer by declared dependencies, keeping a full drain at each private column-block boundary.
- **Applies when:** Accumulator read-after-write and result visibility, ordered store snapshots and finite queue progress are separately declared. Traits: requires `scratchpad`, `accumulator`. Program prerequisite: convolution.
- **Target supplies:** A fact or unknown for every readout ordering premise; pending store slots distinguished from issued work. Facts: `Design.software.programming.hazard_policy`, `Machine.syncs[].orders`, `Machine.syncs[].depth`, `Design.software.readout_bindings`.
- **Evidence it worked:** Emitted operand, store and final-drain sequence, all outputs, and complete-call cycles.
- **Risks:** Drain counts and source calls do not establish overlap or speedup.

## Correctness hazards

- Removing a drain whose hazard is not covered by a declared ordering fact.
- Using an issue- or visibility-ordered primitive where completion is required.
- Ending a call with work still in flight.

## Anti-patterns

- Treating fewer fences as a speedup without measured cycles.
- Assuming the hardware tracks a hazard because it tracks a similar one.
- Copying epoch lengths between shapes instead of deriving them from capacity and queue depth.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
