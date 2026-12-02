# Resident K prefix keys 32–63 connected to masked attention

This offline result extends the source-derived head-0 attention path by one complete-K960 VLM K projection tile. The pretrained source capture checks that applying the source RoPE at positions 32–63 to the layer-0 K projection exactly reproduces the corresponding 32×64 FP32 K operand in the pinned full-head fixture. TorchAO MXU0-capped quantization uses E8M0 code 121 for activation, weight, and packed K output. The source fixture and checkpoint hashes are pinned in `k_projection_prefix_next32_source_receipt.json`.

The new `k_projection_rope_prefix_next32_virtual.mlir` is a Merlin-generated `func.func` using `atlas.virtual_*` operations. Registered `--atlas-compile` emits a 6,148-byte VMEM-only image with 60 MXU0 matmuls and no DMA. It writes its FP8 result directly into the existing full-key attention slots `k1_0` and `k1_1` at bytes `0x87400` and `0x87800`. The previous K0 producer writes `k0_0` and `k0_1`. Each producer computes an independent ordered BF16 MXU0 accumulation, restores its scale, applies BF16 RoPE, then packs on Atlas. No computed K panel is uploaded by the host.

The five programs run sequentially on the same pinned npu_model Core: V for first32 prefix keys, Q for first32 expert queries, K for prefix keys0:32, K for prefix keys32:64, then all-163-key masked QK→softmax→PV for the first32 queries and all64 output columns. Immutable input, weight, and sine/cosine tiles are staged into reusable VMEM before each producer. Other K/V panels remain source-staged, so this is a **connected partial head**, not a full attention layer.

The Merlin one-flag no-DRAM adapter also compiles the new K virtual source to the exact pinned 6,148-byte image with zero DMA. This compatibility check used an adapter file whose hash is pinned in `kqv_projection_attention_k1_adapter_receipt.json`; the adapter task had unrelated dirty files. A clean primary adapter replay remains separate.

| Program | Image bytes | Cycles | Retired instructions | MXU0 busy | VPU busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| V projection with XLU transpose | 3,156 | 4,684 | 788 | 3,999 | 4,254 |
| Q projection with RoPE | 4,744 | 7,652 | 1,185 | 6,094 | 6,706 |
| K keys0:32 with RoPE | 6,148 | 9,865 | 1,536 | 7,998 | 8,835 |
| K keys32:64 with RoPE | 6,148 | 9,865 | 1,536 | 7,998 | 8,835 |
| Full-key masked attention, Q rows0:32 | 2,088 | 6,306 | 521 | 1,274 | 4,836 |

Total modeled execution is 38,372 cycles. Each K projection has MXU0 busy for 81.08% and VPU busy for 89.56% of its cycles. The attention image uses MXU1 for 849 of 6,306 cycles. Busy counts overlap across units and are not additive.

The profiler runs the five images twice with independent randomized initial model states (seeds 317 and 719). After **every** image, all 1 MiB of VMEM matches an independently constructed expected state, including guards and untouched bytes. The two K tiles match an ordered BF16 MXU0/RoPE/FP8 oracle byte-for-byte; the final probability pack and PV output satisfy the existing independent target checks. The final target SHA-256 is `41d811654e32cc69747819ef8342625e46125487ff0066cbce016f594a436341`. The final output differs from the quantized FP32 oracle by at most 0.00471118 and from source FP32 by at most 0.02272704. All six key blocks and the 163-key mask remain in the attention program. None of these images was run on the physical board.

Artifacts: `profile_kqv_projection_attention_k1_connected.py`, `kqv_projection_attention_k1_connected_receipt.json`, and `kqv_projection_attention_k1_connected_target.bin`.
