# True-chain expert MLP: resident activation reuse

This is a **diagnostic connected source tile**, not a full SmolVLA layer or
action chunk. The source fixture is the first flow-step expert layer-0 gate,
up, SiLU×up, and first M32/N32 full-K2048 down tile captured after all 302
selected Linear sites were transformed by the pinned TorchAO policy. The
fixture SHA256 is
`d567373e2c787915b556a39f13d045c465af795579c7f76a56c047bada956a3f`;
its quantization ID is
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`.
The source activation/weight scale codes are `[121,115]`. The common source
fixture and original 65-phase compiled baseline are in
`fixtures/quantized_chain_mlp_layer0/`.

| Generator-planned, compiler-lowered schedule | Phases | Summed DBG1 cycles | Cycle reduction vs. original | Source-useful MAC/cycle | MXU0 useful / nominal peak | VPU PACK instructions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original BF16 pack in each producer | 65 | 476,370 | 0% | 202.5 | 19.78% | 6,016 |
| One on-device resident activation prepack | 66 | 275,610 | 42.14% | 350.0 | 34.18% | 174 |
| Prepack plus interleaved gate/up K panels | 66 | 251,098 | 47.29% | 384.2 | 37.52% | 174 |
| Interleave plus generator-chosen two MXU0 weight slots | 66 | 211,674 | 55.57% | 455.7 | 44.51% | 174 |
| Same interleaved source, compiler precise resident slots | 66 | 245,100 | 48.55% | 393.6 | 38.44% | 174 |
| Same interleaved source, compiler precise slots and next-weight prefetch | 66 | **206,572** | **56.64%** | **467.0** | **45.61%** | 174 |

The 96,468,992 source-useful MAC count includes the full gate and up M32×N2048×K720
work and the complete down M32×N32×K2048 work. The peak denominator is the
**structural nominal** 1,024 MAC/cycle for MXU0; no sustained peak was
calibrated. Both variants produce the same exact down-tile BF16 SHA256
`9f1054517ff6874203ee6d34bb42fcf6984b9d32e77aa755457bb2653ce53fc1`.
The independent ordered-FMA oracle and both randomized npu-model seeds
(317, 719) verified the entire 1 MiB VMEM after every immutable upload and
each program. Maximum program size is 6,196 bytes, below 64 KiB IMEM; all
programs have zero DMA instructions and require no DRAM. The TorchAO eager
down-tile FP32 mean absolute error remains 0.008668. All intermediate gate,
up, SiLU×up, and FP8 activation cache bytes are produced on Atlas and stay
in VMEM. The host only stages immutable pretrained weight panels between
halted, drained phases.

The original schedule packs the same 23,040 unique BF16 activation elements
twice in each of 64 gate/up producer images: 3,014,656 issued producer pack
elements including K padding. One 23,552-byte FP8 cache at VMEM `0xC0800`
reduces this to 23,552 prepack elements including padding. Its separate
phase takes 5,576 cycles. Producer time falls from 467,264 to 260,928
summed DBG1 cycles; the unchanged down tile takes 9,106. Interleaving each
gate/up K panel reuses one activation VLOAD across the two projections,
reducing producer VLOADs from 92 to 69 per image and summed producer cycles
again to 236,416. The compiler assigns two live MXU0 accumulator slots.
Prefetching the up weight into the second MXU0 weight slot before the gate
matmul then lowers producer time to 196,992 cycles. This reuses the same
69 VLOADs and 46 matmuls per producer, and introduces no accumulator spills.
The machine verifier and no-DRAM admission pass unchanged.

The phase partition and on-device prepack in every row are selected by the
source generator `generate_quantized_chain_mlp_phases.py`. It also selects
gate/up interleaving and two-weight-slot prefetch in the rows above the
compiler-pass ablations. Atlas-MLIR lowers, allocates,
schedules within each image, inserts timing delays, and verifies each image
through its registered pipeline. Therefore the 44.51% result measures a
**generator-assisted connected tile**, not a schedule inferred from the
captured quantized graph by the compiler. A reusable graph-level planner is
still needed to choose 1 MiB residency, immutable weight upload boundaries,
phase partitioning, activation reuse, and legal output tiles before the
single-image Atlas-MLIR pipeline runs. It must preserve the TorchAO scale
codes and source-site hashes and admit each 64 KiB image before execution.

The final two rows are a compiler-pass ablation on the **same byte-identical
interleaved virtual source**. Merlin's single `--atlas-bringup-no-dram` mode
now enables Atlas-MLIR's `precise-resident-slots` and
`prefetch-resident-weights` scheduling options within the registered pipeline.
The first option proves disjoint pinned VMEM spans and allows their restore
and save operations to move across unrelated work, while bounding live
resident restores. It reduces the prepack image from 5,576 to 3,290 DBG1
cycles and each producer from 3,694 to 3,636; the down image stays at 9,106.
The second option preloads the next pinned weight only when the next same-unit
contraction uses the exact same FP8 activation, the graph admits the order,
two hardware weight slots exist, and register pressure does not grow. It
reduces each producer again to 3,034 cycles and uses both MXU0 weight slots
for 23 pushes each. The complete 66-phase reduction from 251,098 to 206,572
cycles is **17.7325%**, or **1.21555×** speedup; it is **2.4103%** below the
generator-prefetch cycle count. These are model DBG1 intervals, excluding
host uploads and image changes.

Both pass ablations preserve the exact BF16 down-tile SHA above on model
initialization seeds 317 and 719 and compare all 1 MiB VMEM bytes after every
phase. The compiler-prefetch receipt reports 163,712 model compute-only MXU0
cycles and 169,095 all-operation busy cycles over the **program windows**;
neither count is a matched RTL DBG1 busy measurement or a productive-MAC
fraction. The directly source-useful 45.61% figure uses 96,468,992 MACs and
the structural nominal 1,024 MAC/cycle denominator. All 66 images remain at
most 6,196 bytes, require no DRAM, and contain no DMA. The evidence is in the
existing interleaved fixture as `compiler_precise_{manifest,model_receipt}.json`,
`compiler_prefetch_{manifest,model_receipt}.json`, and one profiled producer
binary/compile receipt. `compiler_schedule_ablation.json` binds the unchanged
source SHA, the three schedule-stage IR hashes and leading virtual operation
orders, full receipts, compiler revisions and cycle ablation. All other images
can be reproduced from the pinned
source ABI with `compile_quantized_chain_mlp_phases.py` and the current
single-flag adapter.

The model's all-operation MXU0 busy counts are 398,434, 224,519, 211,143,
and 169,927 cycles across these schedules. Its compute-only live-op counts
are 285,760, 220,992, 207,808, and 166,528 **over each full program
interval**. These
are provisional event definitions, not productive utilization or yet a
FireSim/RTL counter parity claim. VPU all-operation busy counts drop from
433,923 to 53,558 and 53,494 (both interleaved schedules) because repeated activation packing is gone;
this is expected and does not mean the VPU performs less source-required
work. The surviving 174 PACK instructions comprise the prepack and down
product quantization. MXU1 is unused in this schedule.

The remaining producer cost is 196,992 cycles across 64 hidden tiles. Each
tile still issues 46 ordered matmuls, 46 MXU weight pushes, and 69 VLOADs;
the model reports 2,508 compute-only MXU0 cycles per tile. The selected
machine timing requires at least 32 cycles between VLOADs on this path.
Thus this **one-hidden-tile-per-image decomposition** has a lower bound of
64 × 69 × 32 + 5,576 prepack + 9,106 down = **155,994** summed cycles,
even if all other work overlaps perfectly. That corresponds to at most
60.39% source-useful nominal MXU0 peak for this decomposition. Reaching
70–80% would require at most 134,584–117,760 summed cycles and therefore
needs stronger reuse across multiple hidden output tiles or a different
legal tiling. It is not supported by the present measurement.

All cycle figures omit program upload, the 94,208-byte initial activation and
weight upload, and the 3,033,088 bytes of immutable between-phase weight
uploads. Their physical UART/JTAG latency and board/FireSim counter parity
remain unqualified. This program-only tile cannot be extrapolated into a
whole-model latency without those costs and complete stage coverage.

Reproduction uses `generate_quantized_chain_mlp_phases.py` with
`--resident-activation-prepack`, optionally `--interleave-gate-up` and
`--prefetch-up-weight`, then
`compile_quantized_chain_mlp_phases.py` (Merlin
`--atlas-bringup-no-dram --bringup-profile-kernel-cycles`, full selected
Atlas-MLIR pipeline), then `profile_quantized_chain_mlp_tile.py`. The
`fixtures/quantized_chain_mlp_layer0_resident_prepack/` and
`fixtures/quantized_chain_mlp_layer0_resident_interleaved/` directories
and `fixtures/quantized_chain_mlp_layer0_weight_prefetch/` directory contain
the separate source ABI, per-phase source receipts, compiled binary and
compile receipts, and two-seed model receipt. The exact baseline
per-phase full-VMEM pre/post images are exported under the task-local
`.tmp/chain-mlp-baseline-full-state/` with a SHA-checked manifest for guarded
physical prefix runs.
