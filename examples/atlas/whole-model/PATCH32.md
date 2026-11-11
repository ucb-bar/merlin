# Pretrained SmolVLA patch convolution: first partial matrix panel

The pinned `lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205`
vision patch embedding is Conv2d with weight `[768, 3, 16, 16]`, bias,
kernel and stride 16, input `[1, 3, 512, 512]`, and output
`[1, 768, 32, 32]`. Its flattened shape is **M1024 × N768 × K768**.

The committed fixture in `model2mlir/workloads/smolvla/fixtures/patch32_mxu0/`
contains the first 32 horizontal patches, first 32 filters, and first 32
flattened kernel elements. The latter are channel 0, kernel rows 0 and 1.
It also retains the exact 2×512 BF16 image strip from which these patch
elements were gathered and the first 32 bias values. The input is the
capture's seeded synthetic, model-ready image; weights and bias are from the
full pretrained checkpoint. The exporter asserts that reshaping the strip
reconstructs the logical BF16 panel exactly.

The weight uses the existing TorchAO `AtlasE8M0Linear` handler on the
Conv2d's *exact flattened pretrained weight*. Activation pack follows the
same Atlas FP8Pack expression, but runs on the modeled VPU in the tile.
The selected E8M0 codes are **120** for activation and **116** for weight;
the activation code was raised one from the overflow-only choice so every
full-tensor E4M3 code is in MXU0's admitted finite-normal domain. Both
panel operands agree byte for byte with an independent `ml_dtypes` E4M3
pack. Output restoration is the exact BF16 power of two **2^-18**.

`patch32_runtime_pack_vmem.mlir` is a hand-scheduled VMEM-only program.
It performs VPU BF16→E4M3 activation pack, one MXU0 K32 partial dot, and
VPU output scaling. It does **not** gather patches from the strip, execute
the remaining 23 K panels, accumulate them, or add bias. Bias belongs after
the complete K768 reduction. The fixture's host gather is only an offline
test input and is not a runtime host arithmetic proposal.

## Exact admission and model result

| Resource | This compiled tile | Limit / status |
| --- | ---: | --- |
| VMEM BF16 activation | 2,048 B at `0x1000..0x17ff` | |
| VMEM E4M3 weight | 1,024 B at `0x1800..0x1bff` | |
| VMEM BF16 output | 2,048 B at `0x1c00..0x23ff` | |
| VMEM packed activation | 1,024 B at `0x2400..0x27ff` | |
| **Total contiguous VMEM** | **6,144 B** at `0x1000..0x27ff` | 1,048,576 B assumed |
| IMEM image | **168 B**, 42 words | 65,536 B practical cap |
| DRAM DMA | **0 B** | no DRAM required |

The model checked four guard bytes on each side of the VMEM window and
all 6,144 bytes within it. Two runs under pinned `npu_model`
`74982e7c68bd28ba6505b4df37290f198102ccce` with RTL numerics matched
the packed activation and the independent ordered BF16 partial-sum output
exactly. Each run took **1,099 modeled cycles**, with 33 retired
instructions, 161 MXU0 busy cycles, 197 VPU busy cycles, and zero DMA busy
cycles. This is a correctness tile, not an optimized utilization result.
The complete model receipt is
`evidence/smolvla-patch32-mxu0-vmem-model-v1.json`.

One guarded SoC JTAG run of the same 168-byte image passed: all 512 BF16
output words and 256 packed activation words matched, with 1,091 sampled
cycles and 33 instructions. It restored and rechecked all 1,538 protected
VMEM words and resumed the host. The [board record](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md)
binds image and fixture hashes to the task-local OpenOCD log. This board
result still covers only one pre-gathered K32 partial panel.

The full BF16 input image is 1,572,864 B, already larger than assumed
1 MiB VMEM. A future full Conv2d must stream image strips and output rows.
One 3×16×512 BF16 strip is 49,152 B; all flattened E4M3 weights are
589,824 B; one 32×768 BF16 output row is 49,152 B; BF16 biases are
1,536 B. Their sum plus this tile's 6,144 B is 695,808 B, a **candidate**
storage budget before alignment and any extra accumulator or buffering.
It is not an admitted full-convolution allocation or schedule.

## Reproduce

Run `export_atlas_patch_panel.py` from the `model2mlir` worktree with the
pinned checkpoint in `HF_HOME`, `PYTHONPATH=.`, and `--out` set to a fresh
folder. To replay the committed fixture, run `profile_patch32_vmem.py`
from the Merlin worktree with the same arguments as `profile_gate32_vmem.py`,
adding `--runtime-pack` and pointing `--fixture-npz` and
`--fixture-receipt` to `patch32_mxu0/`. The runner validates the emitted
image with `atlas-opt`, decodes it with the selected RTL inventory, and
replays it twice in a clean pinned `npu_model` source tree.

At this first K32 checkpoint, device-resident strip→patch gather,
24-panel accumulation, final VPU bias, output streaming, and measured
MXU/VPU overlap remained open. The bounded follow-up below qualifies the
first two gathers and K64 accumulation. No host↔device numerical
intermediate should be introduced at these boundaries.

## Bounded device-resident gather and K64 continuation

The follow-up uses the same pretrained source and a second fixture at
`model2mlir/workloads/smolvla/fixtures/patch64_mxu0/`. The extra panel is
the **actual K32:64** slice: channel 0, kernel rows 2 and 3. Its two
BF16 scanlines and packed weights have independent E4M3 checks and source
hashes. The exporter still constructs a host im2col panel for **offline
qualification only**; the model program starts from the raw scanlines and
performs the gather in Atlas VMEM.

`profile_patch32_vmem.py --runtime-pack --with-gather` generates a machine
stream under the task-local `--generated-mlir` path. It copies the first
2×512 strip at `0x3000..0x37ff` to the first BF16 panel at
`0x1000..0x17ff`. For each horizontal patch it moves eight 32-bit words
from each scanline, interleaving the two 32-byte chunks. The selected ISA's
scalar LW/SW access VMEM; the 512 copies are exact and contain no DMA.
The program then performs the prior VPU pack, MXU0 K32 dot, and VPU scale.
The entire VMEM window, including untouched gaps and four-byte end guards,
matched the independent reference in two pinned RTL-numerics model runs.

`--with-second-panel` repeats the device gather for K32:64 at
`0x5000..0x57ff` → `0x4000..0x47ff`, packs that BF16 panel on VPU,
loads the second real weight panel, and executes `mxu_matmul` with
`accumulate=true` into the **same MXU0 accumulator slot**. It pops and
scales only after both K32 panels. Both gathered panels, both packed
activation panels, weights, output, gaps, and guards matched exactly in
two model runs. The final output matches an independent 64-update ordered
BF16 reference. The source panel construction remains offline test input;
the emitted program includes both gathers.

| Mode | VMEM allocated | VMEM address span | IMEM | Modeled cycles | Retired instructions | MXU0 busy | VPU busy | DMA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K32 with one strip gather | 8,192 B | `0x1000..0x37ff` (10,240 B including gap) | 6,320 B | 4,685 | 1,571 | 161 | 197 | 0 |
| K64 with two strip gathers and accumulation | 14,336 B | `0x1000..0x57ff` (18,432 B including gaps) | 12,552 B | 8,899 | 3,129 | 289 | 263 | 0 |

Both images fit the 1 MiB assumed VMEM and practical 64 KiB IMEM caps.
For K64, the MXU0 and VPU were busy for only 3.2% and 3.0% of modeled
cycles; LSU was busy for 5,472 cycles. Scalar gather and conservative
delays dominate this *serial* qualification schedule. These measurements
do not establish good utilization or pipeline overlap. Receipts are
`evidence/smolvla-patch32-gather-vmem-model-v1.json` and
`evidence/smolvla-patch64-gather-accum-vmem-model-v1.json`.

The full K768 reduction needs 24 panels per output tile. A candidate
single-filter-group allocation is 49,152 B for a 3×16×512 BF16 strip,
24,576 B for 32×768 E4M3 weights, 2,048 B gathered BF16 panel,
1,024 B packed panel, 2,048 B output, and 64 B BF16 bias: **78,912 B**
before alignment and any extra buffers. It is a planning bound, not an
admitted full-convolution program. Naively unrolling 24 copies of the
~6 KiB gather body would exceed 64 KiB IMEM. The smallest next
implementation is a counted VMEM gather loop with a channel/row pointer,
reuse of the two panel buffers, and `accumulate=true` for panels 1–23.
After the final pop and E8M0 restoration, a VPU bias add must be qualified
against the pretrained source. A vectorized or layout-aware gather is
needed for substantial MXU/VPU utilization; the scalar-copy schedule
cannot meet that goal as measured here. Output rows must be streamed,
since the full BF16 Conv2d output is 1,572,864 B.
