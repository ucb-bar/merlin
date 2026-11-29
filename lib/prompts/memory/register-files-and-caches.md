---
id: memory/register-files-and-caches
title: Register files and caches
requires: []
any: ["register_file", "cache"]
facts: ["Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].banks", "Machine.units[].lanes", "Machine.latencies[]", "Machine.hierarchy.levels[].extent"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json"]
---

# Register files and caches

Applies when operands are staged in architectural registers (scalar or vector register files,
tile registers) and/or hardware-managed caches rather than a software-managed scratchpad. The
compiler controls reuse only through loop order, tile sizes, layout and prefetch.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols

- Register file: `NREG` registers of `RB` bytes (`rows`, `row_bytes` of the register-file
  memory); vector grouping divides usable registers.
- Cache level `i`: capacity `C_i`, line `Ln_i` bytes (`row_bytes`), associativity / sets if
  declared, banks; latencies from `Machine.latencies[]`.
- Working set of a tile loop: bytes of every operand tile live across one iteration of the loop
  being blocked.

## What to measure first

- Spill/reload instructions in hot loops (register blocking failure).
- Miss rate or miss count per level, and memory stall cycles, for the kernel's loop nest.
- Achieved bandwidth vs the level's peak; bytes per useful MAC from each level.
- Write traffic: bytes written back vs bytes the output actually needs.

## Levers

**Register-block the innermost tile.** Keep a block of outputs in registers for the whole
reduction; load each operand element once per use across the block. The block size is bounded
by `accumulators + operand registers + reserved <= NREG` (per grouping). Square-ish blocks maximize
reuse per load.
- Verify: zero spills in the K loop; loads per MAC match the block's predicted ratio.

**Tile for cache residency, level by level.** Choose the next tile so its working set fits a
fraction of `C_i` (leave room for the streamed operand and conflict misses):
- innermost: a B panel (K_c x N_r) stays in the closest cache across the M_r register tiles;
- next: an A block (M_c x K_c) stays in the next level across N panels;
- outermost: N_c sized to the last level.
- Derive `K_c, M_c, N_c` from `C_i` and element bytes; never fix them per shape.
- Verify: miss counts per level drop; cycles fall on shapes larger than each cache.

**Pack panels contiguously.** Copy the operand panel into a contiguous, line-aligned buffer so a
tile occupies `ceil(bytes / Ln)` lines with no conflict misses from large strides. Prepack constant
weights once.
- Costs: the packing pass; amortize over reuse count.
- Verify: conflict/miss counts; packing time reported separately.

**Avoid pathological strides.** Leading dimensions that are a multiple of `sets x Ln` map rows to
the same set; pad the leading dimension so consecutive rows spread across sets.
- Verify: miss rate on the padded vs unpadded layout.

**Prefetch.** Software prefetch the next panel one iteration ahead when hardware prefetch does not
catch the pattern (strided, gathered, or across panel boundaries). Distance = latency / time per
iteration.
- Verify: memory stall cycles fall; no increase in total traffic (prefetching too far evicts
  live data).

**Mind write-allocate.** On write-allocate caches, writing an output line first reads it. For
outputs written once and fully, use streaming / non-temporal stores or a cache-line zero
instruction if the design has one, or accumulate in registers and write whole lines.
- Verify: read traffic on output buffers drops; cycles fall.

**Keep accumulators in registers, not memory.** A running sum stored and reloaded per K step costs
two memory operations per MAC.

## Legality and numerics hazards

- Non-temporal stores and cache-line zeroing may need explicit fences before another agent reads
  the data; on noncoherent accelerators, flush/invalidate around device access.
- Register blocking does not change integer results; for floating results, changing the blocking of
  K changes summation order.
- Prefetches must not fault: stay within the buffer or use non-faulting prefetch hints.

## Anti-patterns

- A register block so large it spills inside the K loop.
- Cache tiles chosen by trial on one shape and hard-coded.
- Power-of-two leading dimensions on set-associative caches.
- Reading every output line before overwriting it.
- Judging cache tiling by miss rate alone; cycles decide.
