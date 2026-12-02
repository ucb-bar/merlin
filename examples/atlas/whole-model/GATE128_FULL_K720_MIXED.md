# Four pretrained gate output tiles on MXU0 and MXU1

`gate128_full_k720_mixed.mlir` uses the [same four-tile pretrained fixture](fixtures/gate128_full_k720/tile.npz)
as the all-MXU0 cache ablation. Its four 32-channel weight tiles are distinct.
For each of 23 K32 panels, it loads BF16 activation once, packs it to FP8 on
the VPU once, then uses that packed tile for two MXU0 accumulator slots and
two MXU1 accumulator slots. Each MXU has its own two immutable weight slots.
The first K panel overwrites each accumulator; the next 22 accumulate. Four
final pops are scaled and stored in VMEM. The source gate has no bias, and
there are no DMA, DRAM, or host intermediate operations.

| K panels | Useful MACs | Complete cycles | MXU0 busy | MXU1 busy | VPU busy | MXU0+MXU1 overlap | Useful MAC/cycle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 262,144 | 1,379 | 404 (29.30%) | 272 (19.72%) | 461 (33.43%) | 178 | 190.10 |
| 23 | 2,949,120 | 7,049 | 3,953 (56.08%) | 2,435 (34.54%) | 1,847 (26.20%) | 2,047 | 418.37 |

The full-K720 image is 2,824 B, with a 149,512 B staged VMEM window.
Engine busy fractions use the **complete program interval** and count
weight pushes and output pops as well as matmuls. MXU1 uses an anchored
integer accumulation tree, so its output is checked against a separate
[pure-Python integer oracle](independent_mxu1_ipt_oracle.py), while MXU0 uses
the independent ordered BF16-MAC oracle from the N32 verifier. The
[pinned model receipt](evidence/smolvla-gate128-full-k720-mixed-model-v1.json)
records two identical exact runs at K64 and K720, all four output hashes,
operation counts, engine counters, source/image hashes, and complete VMEM
and guard comparison.

| N128 route | Useful MAC/cycle | Result |
| --- | ---: | --- |
| MXU0-only FP8 cache | 281.27 | Single-bank VMEM cache traffic limits throughput. |
| MXU0+MXU1 direct reuse | **418.37** | Four hardware accumulators avoid cache spill/reload. |

The mixed route increases **aggregate useful throughput** by 48.7% over
the all-MXU0 N128 cache route, despite lower individual MXU0 busy duty.
This is a model-only tile result, not a board measurement or a complete
50×2048 gate projection. The VPU performs one pack per K panel and four
final scales, so the microbenchmark alone does not require it to stay busy
throughout the MXU work.
