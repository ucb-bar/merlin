# MXU0 repeated-panel saturation diagnostic

This bounded compiler-generated ablation answers whether the selected Atlas
MXU0 path can approach a nominal 70–80% useful-MAC fraction when resident
inputs are reused. It is **not** a SmolVLA operator or a predicted SmolVLA
layer utilization. The two activation tiles (32 valid rows and 18 valid
rows), one N32 weight tile, and their FP8 bytes come from the pinned, fully
TorchAO-quantized-chain first-flow-step gate fixture. The K32 panel is then
repeated R times in two accumulator streams, with the weight loaded once.
Repeated MACs are valid for this synthetic operator, but there is no source
model useful-MAC count for the ablation. Outputs use an independent ordered
BF16-FMA oracle.

`merlin-compile --atlas-bringup-no-dram --bringup-profile-kernel-cycles`
emits and compiles the semantic virtual IR through the full selected
Atlas-MLIR pipeline. No machine instructions are handwritten. Each program
is below the practical 64 KiB IMEM limit, uses resident VMEM only, has no
DMA instructions, and passed two seeded RTL-numeric pinned `npu_model`
replays with exact output and protected full-VMEM equality. The fixtures
record the program, prelaunch full-VMEM, and output hashes.

| Repeats R | DBG1/C11 target cycles | Instret | MXU0 busy cycles in full program | Synthetic valid MACs/cycle | Structural nominal peak fraction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 379 | 44 | 161 | 135.09 | 13.19% |
| 8 | 827 | 72 | 609 | 495.28 | 48.37% |
| 32 | 2,363 | 168 | 2,145 | 693.36 | 67.71% |
| 64 | 4,411 | 296 | 4,193 | 742.87 | **72.55%** |

The target cycles fit `315 + 64R` for all measured points. The nominal
denominator is 1,024 MXU0 MAC/cycle; the 50 valid output rows of a padded
M64 tile bound this synthetic shape to 78.125% as R grows. `peak_basis` is
`structural_nominal`, not a measured calibrated physical peak. MXU0 engine
busy duty at R64 is 4,193 / 4,418 full-program cycles = 94.91%; it is
distinct from the 72.55% valid-MAC fraction. The input state SHA256 for all
four cases is
`a043321b7dd9747ee14334c17ccf9cbec743b5ce0ed466bf7c3a16a0f2bc8385`.

This result isolates a launch/reuse ceiling. The real quantized-chain gate
slice still reaches only 11.185% nominal useful peak fraction per MXU in the
same model. It has K720 and N128, requires on-device BF16→FP8 packing, and
executes output scaling and staging. The host-prepacked K720 control reaches
24.406% per MXU but violates the desired entirely-Atlas quantization path.
The next compiler change must improve device-resident pack/reuse or schedule
larger source-equivalent tiles; repeating a K32 panel is not a substitute for
the source layer.

These cycles describe the pinned VMEM-only `npu_model` path. No board or
FireSim DDR3 performance is inferred from them. The R64 model receipt and
compiled image are under
`fixtures/chain_mxu0_repeat_r64_profiled/`; the R1, R8, and R32 cases are
beside it.
