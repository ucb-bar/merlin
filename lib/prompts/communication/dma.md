---
id: communication/dma
title: Explicit DMA engines
requires: ["explicit_dma"]
any: []
facts: ["Machine.units[].in_flight", "Machine.units[].kind", "Machine.units[].executes_on", "Machine.latencies[].completion", "Machine.syncs[]", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].banks", "Design.software.memories.*.address_unit", "Design.software.address_spaces", "Design.software.programming.wait_instructions", "Design.software.programming.completion"]
sources: ["merlin-full-model@e7df771e8: src/merlin/targetgen/generate_prompt.py", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/movement.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/overlap.md"]
---

# Explicit DMA engines

Applies when data reaches local storage only through transfers the program issues (DMA commands or
load/store-to-local instructions with a descriptor). The schedule decides what moves, when, in what
shape, and how completion is observed.

## Model to keep in mind

- A transfer is described by source address, destination local address, and a shape: contiguous run,
  2-D rectangle (rows x row length with a stride on each side), or a gather of runs. The shapes a
  single command accepts, the maximum bytes or rows per command, and alignment rules are design facts.
- Local addresses are in the store's own unit (`Design.software.memories.*.address_unit`), not bytes.
  Convert explicitly; an off-by-unit address silently lands data in the wrong rows.
- Each DMA unit has an in-flight limit (`Machine.units[].in_flight`); several channels may exist
  and may or may not share a physical path (`Machine.units[].executes_on`).
- DMA latency is data-dependent; its completion is `polled` (a wait instruction or status read).
  Never wait a fixed number of cycles for a transfer.
- Completion may be tagged (wait for a specific transfer or for any one) or only available as a full
  drain. `Machine.syncs[]` lists what exists and what each one orders.

## What to measure first

- Requested bytes versus logical tensor bytes per operand. A ratio above one means re-fetch.
- Transfer count and mean bytes per transfer. Many small transfers mean per-transfer overhead
  dominates, not bandwidth.
- Time the compute unit idles waiting for a load, and time the DMA idles waiting for compute.
- Waits per tile and whether each is a tagged wait or a full drain.

## Levers

- **Coalesce small transfers.** Merge adjacent runs into one wider transfer, or rows with a fixed
  pitch into one 2-D transfer. Legal only when the merged request stays within the max-transfer and
  alignment limits and covers no bytes the original did not (or the extra bytes are provably unused
  and readable). Verify: requested versus actual transfer count and bytes; exact outputs.
- **Use the strided form.** Load a tile whose rows are contiguous in host memory with one strided
  command instead of one command per row. Requires the local stride and geometry the design declares.
- **Double or multi-buffer.** Split local storage into slots; load tile i+1 into one slot while
  compute reads tile i from another. Slot count is bounded by capacity divided by tile footprint and
  by the in-flight limit. Verify with a timeline, not with buffer count (see
  `communication/queues-and-fences`).
- **Wait on what you need.** Wait for the specific transfer feeding the next compute (tagged wait or
  partial drain to a known depth), not a full drain that also waits for unrelated prefetches.
- **Spread across channels.** Independent operands on independent channels when they do not share
  a physical path; measure, because shared ports serialize anyway.
- **Keep reused operands resident.** The cheapest transfer is the one not issued. See
  `mechanisms/storage` and `mechanisms/movement`.

## Correctness hazards

- Releasing or reusing a local slot when its load was issued rather than when the consumer that reads
  it completed.
- Overwriting a slot still being read by an in-flight compute (write-after-read on local storage).
- Tail tiles: a full-size transfer at the edge reads past the tensor or writes past the output.
  Shrink or mask the edge transfer; never pad by reading out of bounds.
- Misaligned addresses or sizes: some engines round, fault, or silently drop the request.
- Host caches: on non-coherent memory, clean before the device reads, invalidate before the host
  reads (see `communication/coherence`).

## Debugging tips

- After a load, inspect the destination region: all zeros means the load did not land where you
  think (wrong unit, wrong base, or a word that decodes to a different instruction).
- Decode the emitted commands back to fields and compare address, row pitch, element width and
  count with what the schedule intended, field by field.
- Check one stage at a time: load landed, compute wrote the accumulator, readout reached memory.

## Anti-patterns

- Two buffers with a full drain after each transfer: no overlap happens.
- Per-row transfers inside an inner loop when a strided command exists.
- Hardcoding the max transfer size, alignment or channel count.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
