---
id: communication/mmio-csr
title: Memory-mapped registers and doorbells
requires: ["mmio_csr"]
any: []
facts: ["Design.software.programming.ingress", "Design.software.programming.completion", "Design.software.programming.wait_instructions", "Design.software.address_spaces", "Machine.syncs[]", "Machine.latencies[].completion"]
sources: []
---

# Memory-mapped registers, CSRs and doorbells

Applies when the host reaches the accelerator through uncached control registers: it writes
descriptors, arguments or a run bit to an MMIO window or control-status registers and reads status
words back (`Design.software.programming.ingress` names a register or CSR port).

## Model to keep in mind

- Every control access is an uncached, strongly ordered (or device-ordered) bus transaction. Its
  latency is a round trip across the interconnect and is typically far larger than a cached access.
  Reads stall the host until the response arrives; writes may be posted.
- A doorbell is the write that tells the device "work is ready". Everything the device will read for
  that work (descriptors, argument blocks, buffers) must be visible to it before the doorbell lands.
- Device-attribute mappings may merge or reorder writes depending on the platform's memory
  attributes. Write-combining mappings can coalesce or reorder stores and must never hold doorbells
  or status registers.
- Status registers report progress (busy, done, error, count of completed descriptors). Read the
  declared completion contract in `Design.software.programming.completion` to know which bit
  means results are written and visible, not merely that the engine stopped.

## What to measure first

- Number of MMIO reads and writes per unit of work, and the host cycles spent stalled on them.
- Time from doorbell to device start, and from device done to host noticing it (polling interval or
  interrupt latency).
- Whether the host spins on status while it could be preparing the next batch.

## Levers

- **Batch work per doorbell.** Build a list or ring of descriptors in ordinary memory and ring once.
  Helps whenever per-doorbell overhead is comparable to the work. Cost: more memory for descriptors,
  longer latency to first result. Verify: doorbells per call fall; total cycles fall.
- **Never do per-element MMIO.** Data goes through memory and DMA; registers carry pointers, sizes
  and control. An argument written field by field to registers is a sequence of slow transactions.
- **Prefer reads of a status word over reads of many registers.** If the design exposes a completion
  counter, read it once and derive how much finished.
- **Poll versus interrupt.** Polling is cheapest when the expected wait is short and the host has
  nothing else to do; poll with backoff and a bounded count. Interrupts suit long, variable waits
  and free the host, at the cost of entry/exit latency. A polled completion is data-dependent:
  never replace it with a fixed delay (`Machine.latencies[].completion == "polled"`).
- **Overlap host preparation with device execution.** Prepare and flush the next batch's descriptors
  while the current batch runs; ring after the current one is accepted, if the queue allows.

## Correctness hazards

- **Doorbell before descriptors are visible.** Insert the platform's write barrier (and a cache clean
  on non-coherent memory, see `communication/coherence`) between the last descriptor write and the
  doorbell write.
- **Reading results on "engine idle".** Idle may precede the final write reaching memory. Use the
  declared result-ready event, then the host-side invalidate if memory is non-coherent.
- **Write-combining on control registers.** Doorbells merged or reordered with other writes.
- **Read side effects.** Some status registers clear on read; read once and keep the value.
- **Reset and drain.** Before resetting or reprogramming the device, drain or abort outstanding DMA and
  wait for in-flight bus responses, or isolate them. A reset with transfers in flight can corrupt
  memory written after the reset. Leave the device quiescent at the end of every call.
- **Termination contract.** If the device runs a program, the host must observe its declared halt or
  done indication, not a timeout.

## Anti-patterns

- A register write per tile parameter inside the inner loop.
- Spinning on a status register with no bound and no error check.
- Treating a fixed sleep as completion.
- Hardcoding register offsets or bit masks in compiler code; take them from the design description.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
