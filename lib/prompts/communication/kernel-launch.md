---
id: communication/kernel-launch
title: Kernel launch and self-hosted programs
requires: []
any: ["kernel_launch", "self_hosted", "simt"]
facts: ["Design.software.programming.ingress", "Design.software.programming.completion", "Design.software.programming.retirement", "Design.software.address_spaces", "Machine.hierarchy.levels", "Machine.syncs[]", "Machine.units[].lanes"]
sources: ["merlin-full-model@e7df771e8: src/merlin/targetgen/generate_prompt.py"]
---

# Kernel launch and self-hosted programs

Applies when the device runs its own program: the host launches a kernel onto a queue or stream
(typical for SIMT devices), or loads a program into device instruction memory and starts it. The host
pays per launch; the device program owns its own sequencing, synchronization and termination.

## Model to keep in mind

- A launch costs argument marshaling, binding buffers, queue submission and device-side startup
  (fill of warps/threads, prologue). Small kernels are dominated by this fixed cost.
- Work on one stream or queue executes in order; independent streams may overlap. Events mark points
  in a stream that the host or another stream can wait on.
- The parallel hierarchy (`Machine.hierarchy.levels`) and lane width (`Machine.units[].lanes`) decide
  how work maps to threads, groups and the whole grid. Read them; do not assume a group width.
- A self-hosted program must reach the device's declared terminator on every control path. A
  program that never halts fails before any numeric check, however correct its arithmetic.
- Where the runtime owns the harness (argument setup, output printing, halt), the kernel only
  computes over its pointer arguments. Where the program owns placement, the host and kernel must
  agree on every buffer's address (`Design.software.address_spaces`).

## What to measure first

- Launch count per inference or call, and the device time per launch versus the launch overhead.
- Idle device time between kernels (host gaps).
- Bytes copied between host and device per call and whether they are repeated.
- Occupancy and utilization of each launched kernel (lanes active over lanes available).

## Levers

- **Batch work per launch.** One launch over the whole tensor, with the grid derived from the shape,
  instead of one launch per tile or per row. Verify: launch count falls, cycles fall.
- **Fuse kernels.** Producer and consumer with matching iteration spaces become one kernel, keeping
  the intermediate in registers or local memory. Cost: register pressure, lower occupancy, lost
  parallelism; keep the unfused path and compare.
- **Bind once.** Bind immutable buffers (weights) once per session, not per call; reuse argument
  blocks across calls when only pointers change.
- **Asynchronous submission.** Enqueue the whole call and wait once on the final event rather than
  synchronizing after every kernel. Use events for cross-stream dependencies instead of host waits.
- **Place data on the device.** Keep tensors device-resident across consecutive kernels; copy only
  the call's inputs and outputs. Overlap copies with compute on separate streams when the device has
  independent copy engines.

## Correctness hazards

- Reading device output before waiting on the event that follows the producing kernel.
- Reusing an argument block or staging buffer while a previous launch still reads it.
- A self-hosted program with a path that skips the terminator, or that halts before its last store
  is visible.
- Barriers inside divergent control flow; partial groups at tensor edges that skip a barrier.
- Grid or group sizes derived from a sample shape instead of from the input dimensions and the
  hierarchy facts.

## Anti-patterns

- A launch per tile with host synchronization in between.
- Copying weights to the device on every call.
- Hand-encoding instruction words for a self-hosted program instead of deriving encodings from the
  design's ISA description and checking them by decoding.
- Fixed thread counts or tile sizes in the code generator.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
