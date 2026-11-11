# Four pretrained gate output tiles through a device-packed cache

The [N128 fixture](fixtures/gate128_full_k720/tile.npz) contains four distinct
32-channel weight tiles and the same source-derived 32-token BF16 activation
from the pinned SmolVLA gate. The first N32 weight/activation tile matches the
committed K720 fixture for every K panel. All 23 K panels are distinct, with
the final 16 values padded by zero. The source gate has no bias.

MXU0 has two accumulator slots. `gate128_full_k720_cached.mlir` computes
N0/N1, stores each freshly VPU-packed activation panel to a VMEM FP8 cache,
then reloads those packed panels to compute N2/N3 with the same two slots.
The cache is produced on Atlas; it is never supplied as an FP8 host
intermediate. There are no DMA or DRAM commands.

| K panels | Useful MACs | Complete cycles | MXU0 busy | VPU busy | Useful MAC/cycle | IMEM | VMEM window |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 262,144 | 1,770 | 798 (45.08%) | 461 (26.05%) | 148.10 | 556 B | 173,064 B |
| 23 | 2,949,120 | 10,485 | 7,267 (69.30%) | 1,847 (17.62%) | 281.27 | 3,580 B | 173,064 B |

The [pinned model receipt](evidence/smolvla-gate128-full-k720-cached-model-v1.json)
records two identical runs at K64 and K720, independent exact oracles for
all four output tiles, the FP8 cache bytes, complete VMEM/guard comparison,
and operation counts. The K720 image issues 92 real MXU0 matmuls, 92
weight pushes, 23 BF16-to-FP8 packs, 23 packed-cache stores and reloads,
four final pops/scales, and eight output-register stores. Engine busy is
measured over the complete interval and includes non-MAC MXU commands.

This all-MXU0 N128 route is **slower per useful MAC** than the N64
two-accumulator route (281.27 versus 304.35 MAC/cycle). The pinned model
rejects overlap of a cache VSTORE and a subsequent VMEM VLOAD on the same
bank, so each panel requires cache-store time before the next load. This
is a model-only tile ablation; it is not a full gate layer or board result.
