---
id: memory/banked-sram
title: Banked on-chip memories
requires: ["banked"]
any: []
facts: ["Machine.memories[].banks", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].read_ports", "Machine.memories[].write_ports", "Machine.memories[].arbiter", "Machine.memories[].shared_by"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json"]
---

# Banked on-chip memories

Applies when an on-chip store is split into independently accessed banks with a limited number of
read/write ports each, and several clients (loads, compute reads, readout writes, host or DMA)
can touch it in the same cycle. Placement then decides throughput.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols

- `NB` = banks (`Machine.memories[].banks`), rows per bank `R / NB` (`rows` / `banks`).
- Ports per bank: `read_ports`, `write_ports`. Clients sharing the store: `shared_by`.
- Arbitration policy: `arbiter` (fixed priority, round-robin, or unknown).
- Bank mapping: contiguous (bank = `row / (R/NB)`) or interleaved (bank = `row mod NB`). Read it
  from the design; do not guess. If unknown, measure both hypotheses with a microbenchmark.

## What to measure first

- Cycles of the same schedule with operands placed in the same bank vs different banks: the
  difference is the conflict cost.
- Per-bank access counts per cycle window (if a trace exists), or per-client stall cycles.
- Achieved bytes/cycle of each client vs `row_bytes x ports` per bank.

## Levers

**Place concurrently accessed operands in different banks.** Two operands read in the same cycle
(A and B tiles, or a compute read and a load write into the next slot) go into disjoint banks.
- With contiguous mapping: put windows in different bank ranges. With interleaved mapping: offset
  base rows so concurrent accesses hit different `row mod NB`.
- Verify: per-client stall cycles fall; overall cycles fall.

**Bank-align windows.** Start a tile window on a bank boundary and size it in whole banks when
possible, so a window never straddles two banks unpredictably and double-buffer slots map to
distinct banks.
- Costs: alignment can waste rows; account for it in capacity planning.
- Verify: decoded base addresses are bank-aligned; capacity check still passes.

**Separate producers and consumers.** Loads writing slot `i+1` and compute reading slot `i` must be
in different banks, or the overlap you scheduled turns into port contention.
- Verify: overlap fraction does not drop when double-buffering is enabled.

**Respect port counts.** A bank with one read port serves one read per cycle; two compute streams
reading the same bank serialize. When `read_ports` is greater than one, two readers may share a
bank — measure before relying on it.

**Account for other clients.** The host, DMA and readout may share banks (`shared_by`); a
fixed-priority arbiter can starve the low-priority client. Keep readout writes away from banks the
compute path streams from, or schedule them in gaps.

**Stagger strided access.** A stride that is a multiple of `NB` (interleaved mapping) sends every
access to one bank. Pad row pitch or permute rows so successive accesses rotate banks.
- Verify: microbenchmark of the access pattern; cycles per access near one.

## Detecting conflicts from measurements

- Run an A/B: identical schedule, only base addresses changed to separate banks. A cycle drop
  means conflicts were present.
- Compare achieved per-client throughput with the per-bank peak; a client far below peak while its
  bank is shared by another active client indicates arbitration losses.
- Look for stall cycles that scale with the number of co-resident streams rather than with bytes.
- If no counters exist, report "conflict cost unknown" rather than assuming zero.

## Legality hazards

- Bank-separated placement must still keep windows disjoint and inside the store.
- Some designs bind certain roles to certain banks (e.g. accumulator banks only reachable by the
  readout path); placement must respect the declared bindings.
- Changing placement must not change data: verify outputs exactly after any address remap.

## Anti-patterns

- Placing all operand windows from row zero upward with no regard to banks.
- Double-buffer slots in the same bank as their consumer.
- Power-of-two pitches with interleaved banks.
- Claiming conflict-free placement without an A/B timing or counter evidence.
