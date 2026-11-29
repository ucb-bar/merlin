---
id: communication/coherence
title: Host memory coherence and visibility
requires: []
any: ["coherent", "noncoherent", "explicit_dma"]
facts: ["Design.software.programming.completion", "Design.software.address_spaces", "Machine.syncs[]"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json"]
---

# Host memory coherence and visibility

Applies whenever the accelerator reads or writes host memory that the host CPU also touches through
its caches. Whether the device participates in cache coherence decides which maintenance operations
the runtime must emit and where.

## Model to keep in mind

- **Coherent:** device reads snoop host caches and device writes invalidate them. No cache
  maintenance is needed, but ordering is still needed: the host's stores must be ordered before the
  doorbell or command, and the host must observe the device's completion before reading results.
- **Non-coherent:** the device reads and writes memory behind the caches. Before the device reads a
  buffer, the host must clean (write back) the lines it dirtied. Before the host reads a buffer the
  device wrote, the host must invalidate the lines so it does not hit stale copies. Some platforms
  need both on a buffer that is read and written.
- An architectural fence orders the host's own accesses; it does not write back or invalidate
  caches. A fence alone never establishes visibility on non-coherent memory.
- Device writes become visible only after the declared result-ready event
  (`Design.software.programming.completion`). "Engine idle" may precede the last write landing.
- Buffers carry memory attributes (cacheable, uncached, write-combining). An uncached buffer needs no
  maintenance but makes every host access slow.

## What to measure first

- Bytes cleaned and invalidated per call, and host cycles spent doing it.
- Whether maintenance is done per tile, per tensor or per call.
- Whether host code touches device buffers between calls (which re-dirties lines).

## Levers

- **Batch maintenance.** Clean all input buffers once before the first doorbell of a call and
  invalidate all outputs once after final completion, instead of per tile. Cost grows with bytes, so
  cover only the exact byte ranges the device reads or writes, rounded out to cache lines.
- **Skip maintenance on immutable prepared data.** Weights packed once and never written by the host
  need one clean after preparation, not one per call. Re-clean only when they are rewritten.
- **Choose attributes deliberately.** Small, frequently written control blocks (descriptors) may be
  cheaper in uncached memory; large tensors usually belong in cacheable memory with explicit
  maintenance.
- **Keep the host away from in-flight buffers.** Any host read of a buffer the device is writing can
  pull a stale line back into the cache after the invalidate.

## Correctness hazards

- **A missing clean or invalidate passes in simulation and fails on hardware.** Functional
  simulators and many cycle models share one memory image with no cache model, so they cannot see
  stale lines. Correct output in simulation says nothing about maintenance. Check it by reasoning
  from the platform contract, and by running on the real target.
- Invalidating a line that holds dirty host data you still need (partial lines at buffer edges).
  Align and size device buffers to cache-line multiples, or clean before invalidate.
- Invalidating before the device finished writing: the host can re-fetch a line mid-transfer.
- Assuming coherence because a design description says "DMA". Coherence is a platform property; if
  it is unresolved in the design, treat it as unknown and refuse to claim correctness on hardware.

## Anti-patterns

- Per-tile flush loops inside the kernel.
- Whole-cache flushes when the buffer ranges are known.
- Treating a fence as cache maintenance.
- Claiming hardware correctness from a simulator that has no cache model.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
