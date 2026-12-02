# Source-derived SmolVLA gate K720 tile

The [fixture](fixtures/gate32_full_k720/tile.npz) captures one 32-token by
32-output tile of `vlm_with_expert.lm_expert.layers.0.mlp.gate_proj` from
`lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205`.
The source gate has shape 50×2048×720 and **no bias**. The first K32 panel
matches the earlier pinned gate32 fixture byte for byte. All 23 K panels are
distinct; the final 16 K entries are zero padded to 736. The [source receipt](fixtures/gate32_full_k720/receipt.json)
binds the checkpoint file hashes, TorchAO FP8 operands, BF16 activation,
source output, and the captured fixture hash.

`gate32_full_k720_tile.mlir` loads each BF16 activation K32 panel from VMEM,
packs it to FP8 on the VPU with E8M0 code 122, loads and pushes the matching
pretrained FP8 weight panel with code 116, and issues one MXU0 matmul. The
first matmul overwrites the accumulator; the following 22 use accumulate mode.
One final BF16 pop is multiplied by 2^-16 on the VPU and stored in VMEM. All
quantized operations remain on Atlas; there are no host intermediate tensors,
DMA commands, or DRAM references.

| K panels | K values contributing | Complete model cycles | MXU0 busy | VPU busy | Useful MAC/cycle | IMEM | VMEM window |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 64 | 823 | 289 (35.1%) | 263 (32.0%) | 79.63 | 224 B | 72,712 B |
| 23 | 720 | 7,396 | 2,977 (40.3%) | 1,649 (22.3%) | 99.69 | 1,484 B | 72,712 B |

The full-K tile performs **737,280 useful MACs**. Engine busy fractions count
any in-flight command over the **complete program interval**, including setup
and final drain. The serial correctness schedule has zero MXU0/VPU busy
overlap and leaves considerable performance headroom. The quantized K720 tile
differs from the source float32 gate tile by mean absolute 0.02013 and maximum
absolute 0.16623; this measures only this tile, not full-model quality.

The [model receipt](evidence/smolvla-gate32-full-k720-model-v1.json) records
two identical pinned `npu_model` runs for K64 and K720, emitted operation
counts, cycle and instruction CSRs, image/source hashes, engine busy cycles,
and exact output hashes. The verifier uses an independent E4M3FN decoder and
rounds after each MAC to BF16. It checks the final result, every staged input
and weight byte, output surroundings, and the final device-packed activation.
The source tile occupies 72,712 VMEM bytes including four-byte guards and the
2 KiB output, under 1 MiB; the image is under the 64 KiB IMEM limit.

This is a **model-only tile**, not a full 50×2048 gate projection or a board
measurement. A whole-gate two-bank weight route would need additional
staging and scheduling: one 1024-output FP8 bank is 737,280 B, the padded
50×736 BF16 input is 73,600 B, and the full 50×2048 BF16 output is 204,800 B.
Those three allocations sum to 1,015,680 B, leaving 32,896 B of nominal 1 MiB
VMEM for scratch and guards. The route has not yet been executed or qualified.
