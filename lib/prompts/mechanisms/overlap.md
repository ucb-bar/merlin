---
id: mechanisms/overlap
title: Overlap mechanisms
requires: []
any: ["explicit_dma", "queued_dependency", "scratchpad"]
facts: ["Machine.units[].in_flight", "Machine.syncs[].orders", "Machine.latencies[].completion", "Machine.syncs[].depth", "Machine.units[].executes_on", "Machine.memories[].rows", "Machine.units[].queue", "Design.software.programming.hazard_policy", "Design.software.readout_bindings", "Machine.memories[].accumulates", "Machine.memories[].row_bytes"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/overlap.md"]
---

# Overlap mechanisms

Applies when transfers, compute and readout run on separate units that can be busy at the same time. These mechanisms arrange buffers and issue order so that units overlap; read `communication/queues-and-fences` first for what a fence orders.

Catalog facet `overlap`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Per-unit busy and idle cycles; compute idle while waiting for loads is the target.
- Fences per tile and whether each is a full drain, partial drain or tagged wait.
- Complete-call cycles against the sum of serial stage times.

## Mechanisms

### Prefetch transfers ahead of their consumer (`copy_prefetch`)

- **Does:** Moves transfers earlier so they complete before the work that consumes them.
- **Applies when:** Completion, aliasing and movement permissions are known; an unknown transfer dependency stays blocked. Traits: requires `explicit_dma`. Program prerequisite: independent buffers.
- **Target supplies:** In-flight limits, completion events and alias information. Facts: `Machine.units[].in_flight`, `Machine.syncs[].orders`, `Machine.latencies[].completion`.
- **Evidence it worked:** Issue and completion ordering, and time-window evidence that transfer and compute coincide.
- **Risks:** Prefetching too far raises storage pressure and can delay a transfer that is needed sooner.
- **Library entries:** `dense.stage_weights`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.

### Pipeline transfer stages through fixed buffer slots (`copy_pipeline`)

- **Does:** Issues transfers into a fixed set of buffer slots so several are in flight at once.
- **Applies when:** Concurrent transfers are admitted by the hardware and dependencies are tracked by tokens or tagged waits. Traits: requires `explicit_dma`. Program prerequisite: several outstanding transfers.
- **Target supplies:** In-flight limit per channel, channel independence, and tagged or partial waits. Facts: `Machine.units[].in_flight`, `Machine.syncs[].orders`, `Machine.syncs[].depth`, `Machine.units[].executes_on`.
- **Evidence it worked:** Slot ownership, fences, queue occupancy and complete-call timing.
- **Risks:** Pipelining transfers among themselves does not overlap them with compute; that needs its own schedule.

### Make load, issue, consume and readout lifetimes explicit for double buffering (`double_buffer_ownership`)

- **Does:** Represents each buffer slot's load issue, load completion, consumption and release separately so alternating slots can overlap.
- **Applies when:** Command issue is separate from completion and both are observable. Traits: requires `scratchpad`; any of `queued_dependency`, `explicit_dma`.
- **Target supplies:** Legal alternating storage regions and stage ordering on the target. Facts: `Machine.memories[].rows`, `Machine.syncs[].orders`, `Machine.units[].in_flight`, `Machine.units[].queue`, `Machine.units[].executes_on`.
- **Evidence it worked:** Planned versus emitted stages, live intervals and dependency waits.
- **Library entries:** `dense.panel_pipeline`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Two buffers with a fence after every operation do not overlap; check the timeline.

### Separate prologue, steady state and drain with rotating buffers (`pipeline_phases`)

- **Does:** Splits a pipelined loop into a prologue that fills the pipeline, a steady state that rotates buffer ownership, and a drain.
- **Applies when:** Stage lifetimes are finite and explicit and completion events are independent. Traits: any of `queued_dependency`, `explicit_dma`. Program prerequisite: rotating buffers across loop iterations.
- **Target supplies:** Stage completion events and slot capacity. Facts: `Machine.units[].in_flight`, `Machine.syncs[].orders`, `Machine.memories[].rows`.
- **Evidence it worked:** Stage count, slot identity, prologue and drain costs, and final completion.
- **Library entries:** `dense.panel_pipeline`, `dense.pipeline`, `contract.rotate_slots`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Short loops spend most time in prologue and drain; a deeper pipeline can lose on small shapes.

### Read out each accumulator tile at its final reduction step (`final_k_accumulator_readout_frontier`)

- **Does:** Issues each output tile's readout as soon as its last reduction step commits, instead of after the whole reduction.
- **Applies when:** The design declares when an accumulator read is safe after its pending writes, and producer retirement can overlap readout. Traits: requires `accumulator`, `scratchpad`. Program prerequisite: tiled reduction.
- **Target supplies:** The readiness rule for accumulator reads; store ordering and finite queue behavior stay exact. Facts: `Machine.syncs[].orders`, `Design.software.programming.hazard_policy`, `Design.software.readout_bindings`, `Machine.memories[].accumulates`.
- **Evidence it worked:** Readout issue points relative to final reduction commits, accumulator stall cycles and exact outputs.
- **Library entries:** `dense.ready_readout`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Reading before the last accumulation lands returns partial sums.

### Overlap readout of finished tiles with compute into disjoint accumulator space (`accumulator_readout_compute_overlap`)

- **Does:** Splits the accumulator into regions so finished tiles drain while the next tiles accumulate elsewhere.
- **Applies when:** Readout, backpressure and full-drain completion rules are separate and the regions are disjoint. Traits: requires `accumulator`, `scratchpad`; any of `queued_dependency`, `explicit_dma`.
- **Target supplies:** Whether readout and compute can run concurrently, and accumulator capacity per region. Facts: `Machine.memories[].rows`, `Machine.memories[].accumulates`, `Machine.syncs[].orders`, `Machine.units[].executes_on`.
- **Evidence it worked:** Accumulator busy cycles, overlapped readout epochs and exact outputs before and after.
- **Library entries:** `dense.readout_overlap`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Halving accumulator space per region shrinks tiles; the trade can lose on small reductions.

### Pipeline segmented reductions with a retained operand (`segmented_k_retained_operand_pipeline`)

- **Does:** Keeps one operand resident while loads for future reduction segments overlap the commits of the current one.
- **Applies when:** Reduction commits are ordered and future loads target disjoint storage. Traits: requires `scratchpad`, `accumulator`. Program prerequisite: reduction split into segments.
- **Target supplies:** Capacity-legal issue order and tile-load admission from target facts. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Machine.units[].in_flight`, `Machine.syncs[].orders`.
- **Evidence it worked:** Load and compute overlap, accumulator and local store occupancy, and exact outputs.
- **Library entries:** `dense.segmented_pipeline`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Segment boundaries change accumulation order only if commits reorder; verify order is preserved.

## Correctness hazards

- Write-after-read on a buffer slot still read by an in-flight compute.
- Reading accumulator results before the last update landed.
- Freeing a slot on issue instead of completion.

## Anti-patterns

- Two buffers with a full drain after every operation, reported as overlap.
- Claiming overlap from buffer counts or modeled bookings rather than measured cycles.
- Deep pipelines on shapes too small to leave the prologue.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
