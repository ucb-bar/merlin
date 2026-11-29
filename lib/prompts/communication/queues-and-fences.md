---
id: communication/queues-and-fences
title: Command queues, fences and hazards
requires: []
any: ["queued_dependency", "software_hazards", "hardware_hazards"]
facts: ["Machine.hazard_resolution", "Machine.syncs[].orders", "Machine.syncs[].scope", "Machine.syncs[].depth", "Machine.units[].queue", "Machine.units[].in_flight", "Machine.units[].executes_on", "Machine.latencies[].result", "Machine.latencies[].completion", "Machine.delay_instruction", "Design.software.programming.issue_order", "Design.software.programming.hazard_policy", "Design.software.programming.wait_instructions"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/joint_pass_guidance.py", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/synchronization.md", "merlin-full-model@e7df771e8: src/merlin/sched/mach/model.py"]
---

# Command queues, fences and hazards

Applies to any accelerator whose work is issued into finite queues and completes asynchronously, or
whose hazards are resolved by explicit waits or delays. Synchronization placement is both the main
correctness risk and, very often, the largest removable cost.

## Model to keep in mind

- **Issue is not completion.** A command accepted into a queue may run much later. Units sharing a
  `Machine.units[].queue` issue in order; units on different `executes_on` resources can run at once.
- **Syncs order different things.** Read `Machine.syncs[].orders` for each primitive:
  - `completion`: the named work finished. Only this discharges a data dependence.
  - `issue`: the work was accepted. Backpressure only; it reads like a fence and is not one.
  - `visibility`: writes in a scope are visible to readers in it; says nothing about a unit finishing.
  - `arrival`: all parties of a barrier arrived; orders parties, not their outstanding work.
- **Scope and depth.** `scope` is the unit or memory covered (`None` means everything: a full drain).
  `depth` marks a partial drain: wait until at most that many operations remain outstanding.
- **Hazard resolution** (`Machine.hazard_resolution`):
  - `interlocked`: hardware tracks the dependency and stalls. Reordering cannot change results, so
    exact outputs never refute a schedule; the lever is removing waits hardware already enforces, and
    the falsifier is occupancy/timing.
  - `explicit`: software must separate producer and consumer by a wait or by counted cycles. A
    reordering can change results, so bit-exact checks are a sharp test; the lever is removing
    separation more conservative than the hardware needs.
- A `counted` completion is discharged by elapsed cycles; the compiler emits `Machine.delay_instruction`
  for the count in `Machine.latencies[].result`. A `polled` completion must be waited on; a counted
  delay in its place is a bug.

## What to measure first

- Fences per tile and per output block, split by kind (full drain, partial, tagged).
- Cycles each unit is busy versus waiting. Idle compute behind a full drain is the classic loss.
- Queue occupancy: is issue stalling on a full queue (backpressure) or is the queue empty?

## Levers

- **Epochs instead of per-command drains.** Group commands whose hazards are all covered by declared
  ordering facts (hardware read-after-write tracking, ordered accumulator writes) and drain only at
  epoch boundaries and before host reads. Map each removed drain to a named fact; a hazard without a
  fact keeps its drain.
- **Partial or tagged waits.** Wait until only the prefetches you still want in flight remain, not
  until the queue is empty.
- **Software-scheduled delays.** On explicit-hazard machines, schedule independent work into the
  delay slot instead of idling, and shorten delays to the declared result latency.
- **Respect queue depth.** Keep fewer outstanding commands than the queue holds when the host has
  other useful work; fill it when the host would only stall.

## Proving overlap

- **Two buffers with per-operation fences do not demonstrate overlap.** Buffer count, slot
  alternation and drain counts are structural facts, not timing.
- Overlap is shown by a measured timeline or busy counters: load and compute intervals that coincide,
  total cycles below the sum of serial stage times, and a cycle drop on the same cases versus the
  serial baseline.
- Modeled resource bookings that overlap are not measured engine overlap; a zero overlap in a model
  does not prove absence either. Use cycles measured on the target to decide.

## Correctness hazards

- Using an `issue`- or `visibility`-ordered primitive where a `completion` is needed.
- Removing a drain before readout: results can be read before the last accumulation lands.
- Write-after-read on local storage: the next load overwrites rows an in-flight compute still reads.
- Leaving work in flight at the end of a call. Always end with a full completion.
- Assuming the hardware tracks a hazard because it tracks a similar one; read the hazard policy.

## Anti-patterns

- A full drain after every command, then crediting a two-buffer layout with overlap.
- Counted delays copied from one shape to another instead of derived from latency facts.
- Ranking schedules by fence count alone.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
