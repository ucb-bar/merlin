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

| Compiler-generated schedule | Phases | Summed DBG1 cycles | Cycle reduction vs. original | Source-useful MAC/cycle | MXU0 useful / nominal peak | VPU PACK instructions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original BF16 pack in each producer | 65 | 476,370 | 0% | 202.5 | 19.78% | 6,016 |
| One on-device resident activation prepack | 66 | 275,610 | 42.14% | 350.0 | 34.18% | 174 |
| Prepack plus interleaved gate/up K panels | 66 | 251,098 | 47.29% | 384.2 | 37.52% | 174 |
| Interleave plus two live MXU0 weight slots | 66 | **211,674** | **55.57%** | **455.7** | **44.51%** | 174 |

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
