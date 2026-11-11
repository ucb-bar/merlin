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

The current utilization is modest even without DMA. Conservative explicit
delays, one or two small panels, and limited reuse account for much of each
interval. The DRAM-backed native rows are dominated by DMA in this model.
Next optimization experiments should vary safe schedule spacing and increase
panel reuse while checking exact outputs and unit overlap. Mixed MXU0+MXU1
composition remains a separate compiler gap. A synthetic VMEM-only attention
tile now runs MXU0→VPU softmax/pack→MXU1 in the pinned model with exact output
and zero DMA, but its 3,243-cycle interval has only 161/101/534 busy cycles
for MXU0/MXU1/VPU (4.96%/3.11%/16.47%). Scalar probability relayout dominates;
this attention tile has not run on the board. See
[the attention receipt](evidence/attention32-vmem-model-v1.json).

The source-derived 32-key attention diagnostic stays in one VMEM-only image
and reports 3,507 model cycles with MXU0/MXU1/VPU busy for 161/101/796 cycles
(4.59%/2.88%/22.70%). It uses prepacked Q/K/V as test inputs and has no
board result or full-layer equivalence claim. See
[its receipt](evidence/attention32-pretrained-vmem-model-v1.json).

Receipts: [MXU0→VPU native](evidence/smolvla-gate32-device-model-v1.json),
[VMEM runtime pack](evidence/smolvla-gate32-runtime-pack-vmem-model-v1.json),
[VMEM runtime pack MXU1](evidence/smolvla-gate32-runtime-pack-mxu1-vmem-model-v1.json),
[two-panel comparison](evidence/smolvla-gate32-two-panel-overlap-model-v1.json),
[eight-panel reuse sweep](evidence/smolvla-gate32-reuse-sweep-model-v1.json),
[native MXU1](evidence/smolvla-gate32-native-mxu1-physical-model-v1.json),
and [SoC board results](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md).
