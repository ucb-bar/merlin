# Two output tiles of the pretrained gate K720 projection

The [N64 fixture](fixtures/gate64_full_k720/tile.npz) extends the same pinned
pretrained SmolVLA gate capture to two **different** 32-output weight tiles.
Its first N32 tile matches the [single-tile fixture](fixtures/gate32_full_k720/tile.npz)
for every K panel, and the second tile has independent pretrained weights.
The source gate has no bias. The [source receipt](fixtures/gate64_full_k720/receipt.json)
binds both output tiles, all 23 K32 panels, the zero-padded K720 tail, the
checkpoint file hashes, and the parent N32 fixture hash.

`gate64_full_k720_tile.mlir` loads each BF16 activation panel once and packs
it to FP8 on the VPU. It loads both corresponding weight panels, pushes them
into the two MXU0 weight slots, then issues matmuls into **separate MXU0
accumulator slots**. Each slot independently overwrites on the first panel
and accumulates the other 22 panels. Only after K720 does the program pop,
scale, and store both BF16 output tiles. No intermediate value leaves Atlas;
there are no DMA or DRAM operations.

| K panels | Useful MACs | Complete cycles | MXU0 busy | VPU busy | Concurrent busy | Useful MAC/cycle | IMEM | VMEM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 131,072 | 855 | 392 (45.85%) | 329 (38.48%) | 72 | 153.30 | 296 B | 98,312 B |
| 23 | 1,474,560 | 4,845 | 3,815 (78.74%) | 1,715 (35.40%) | 1,017 | 304.35 | 1,808 B | 98,312 B |

These are **complete-interval engine busy fractions**, including initial
setup and final drain. MXU busy counts pushes, matmuls and pops, not just
useful systolic MACs. The N64 program has exactly 46 source-derived matmuls,
46 weight pushes, 23 activation packs, two pops, two output scales and four
stores. Reusing a pack across two N tiles raises useful MAC throughput and
MXU busy duty relative to the single-tile serial correctness baseline.
The VPU performs only one pack per K panel and two final scales; its 35.40%
busy duty is a real workload balance, not a scheduling failure. With the
measured 3,815 MXU busy cycles, the 1,715 required VPU busy cycles cannot
reach 70% of the same interval even if all idle time were eliminated. A
fused next operation would need meaningful VPU work to raise its duty.

The [model receipt](evidence/smolvla-gate64-full-k720-model-v1.json) records
two identical pinned `npu_model` runs at K64 and K720. It verifies both
output tiles against independent FP8 decoding and per-MAC BF16 rounding,
checks the final device pack against TorchAO, and compares the entire VMEM
window including untouched inputs, both weight banks and output guards.
The image uses 1,808 B of IMEM and the staged VMEM window is 98,312 B, below
their 64 KiB and 1 MiB limits. This is a **model-only N64 tile**, not the
whole 50×2048 gate layer or a board measurement.
