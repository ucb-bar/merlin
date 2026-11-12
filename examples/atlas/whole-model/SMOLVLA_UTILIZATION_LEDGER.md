# SmolVLA gate-tile utilization ledger

Busy fractions below are **pinned `npu_model` unit busy cycles divided by its
complete device interval**. Unit counters are not exclusive, so fractions
may overlap. The board exposes cycle and retired-instruction counters, not
per-unit busy counters. All rows use a 32×32×32 pretrained expert gate tile;
the two-panel rows repeat that same tile to isolate scheduling.

| Program | Model cycles | MXU0 busy | MXU1 busy | VPU busy | DMA busy | MXU0+VPU concurrent | Board cycle / instret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native MXU0→VPU scale, DRAM | 4,929 | 98 (1.99%) | 0 | 66 (1.34%) | 4,567 (92.66%) | unmeasured | not run |
| VMEM BF16 pack→MXU0→VPU scale | 1,099 | 161 (14.65%) | 0 | 197 (17.93%) | 0 | unmeasured | **1,091 / 33, pass** |
| VMEM BF16 pack→MXU1→VPU scale | 1,099 | 0 | 101 (9.19%) | 197 (17.93%) | 0 | unmeasured | **1,091 / 33, pass** |
| VMEM two-panel serial, prepacked | 1,528 | 322 (21.07%) | 0 | 197 (12.89%) | 0 | 0 | not run |
| VMEM two-panel interleaved, prepacked | 1,401 | 322 (22.98%) | 0 | 197 (14.06%) | 0 | 66 (4.71%) | **1,393 / 46, pass** |
| VMEM eight-panel interleaved reuse, prepacked | 2,233 | 1,057 (47.34%) | 0 | 593 (26.56%) | 0 | 264 (11.82%) | not run |
| VMEM eight-panel MXU1 interleaved reuse, prepacked | 2,233 | 0 | 577 (25.84%) | 593 (26.56%) | 0 | not applicable | not run |
| VMEM mixed MXU0+MXU1 gate pair, prepacked | 914 | 161 (17.61%) | 101 (11.05%) | 197 (21.55%) | 0 | unmeasured | not run |
| Native resident VPU pack→MXU1→VPU scale, DRAM | 10,416 | 35 (0.34%) | 70 (0.67%) | 199 (1.91%) | 9,662 (92.76%) | unmeasured | not run |

The interleaved schedule reduces modeled cycles by **127/1,528 = 8.3%**
versus serial in the two-panel case. The board measured only that interleaved
program, whose cycle
and instruction bracket matches the pinned model. The VMEM board runners
verified exact output and restored every protected VMEM word. The MXU1 result
uses its independent cap448/BF16 oracle; it differs from the MXU0 ordered
result for this fixture and must not be checked against the MXU0 golden.
The eight-panel row repeats one prepacked pretrained panel and weight to
isolate scheduling; it does not represent eight distinct SmolVLA tiles or
exercise runtime BF16 activation packing. Its serial counterpart takes
2,485 modeled cycles, so interleaving saves 252 cycles (10.1%). This is
[model-only evidence](evidence/smolvla-gate32-reuse-sweep-model-v1.json).
The MXU1 eight-panel variant uses its independent cap448 BF16 oracle and has
128 modeled MXU1/VPU concurrent busy cycles; it is
[model-only evidence](evidence/smolvla-gate32-reuse-mxu1-sweep-model-v1.json).
The mixed two-output gate pair measures 35 concurrent MXU0/MXU1 busy cycles
in its 914-cycle model interval, but both units' complete-interval busy
fractions remain low. Its [exact model receipt](evidence/smolvla-gate32-mixed-mxu0-mxu1-model-v1.json)
does not establish high throughput or a board result.

The current utilization is modest even without DMA. Conservative explicit
delays and stores still occupy much of each interval; prepacked reuse gives
the VPU only an output scale per panel. The DRAM-backed native rows are
dominated by DMA in this model. The next bounded sweep adds runtime BF16
packing on each panel and targets at least 70% busy for one MXU and the VPU
over the same full interval. Mixed MXU0+MXU1 semantic compiler composition
remains a separate gap even though the hand-scheduled mixed probe passes.
A synthetic VMEM-only attention
tile now runs MXU0→VPU softmax/pack→MXU1 in the pinned model with exact output
and zero DMA, but its 3,243-cycle interval has only 161/101/534 busy cycles
for MXU0/MXU1/VPU (4.96%/3.11%/16.47%). Scalar probability relayout dominates;
this attention tile has not run on the board. See
[the attention receipt](evidence/attention32-vmem-model-v1.json).

The source-derived 32-key attention diagnostic stays in one VMEM-only image.
Its board-guarded version reports 3,510 model cycles with MXU0/MXU1/VPU busy
for 161/101/796 cycles (4.59%/2.88%/22.68%). It uses prepacked Q/K/V as
test inputs and has no board result or full-layer equivalence claim. Its
[guarded receipt](evidence/attention32-pretrained-guarded-vmem-model-v1.json)
is paired with an offline-tested reversible runner.

Receipts: [MXU0→VPU native](evidence/smolvla-gate32-device-model-v1.json),
[VMEM runtime pack](evidence/smolvla-gate32-runtime-pack-vmem-model-v1.json),
[VMEM runtime pack MXU1](evidence/smolvla-gate32-runtime-pack-mxu1-vmem-model-v1.json),
[two-panel comparison](evidence/smolvla-gate32-two-panel-overlap-model-v1.json),
[eight-panel reuse sweep](evidence/smolvla-gate32-reuse-sweep-model-v1.json),
[MXU1 reuse sweep](evidence/smolvla-gate32-reuse-mxu1-sweep-model-v1.json),
[mixed-unit probe](evidence/smolvla-gate32-mixed-mxu0-mxu1-model-v1.json),
[native MXU1](evidence/smolvla-gate32-native-mxu1-physical-model-v1.json),
and [SoC board results](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md).
