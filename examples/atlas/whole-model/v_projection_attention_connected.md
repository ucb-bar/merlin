# Prefix V projection feeding full-key attention

This offline proof connects one **complete-K** pretrained SmolVLA V projection
tile to the existing full-key, head-0 attention kernel. The pinned first flow
step has 113 prefix keys followed by 50 expert keys. The first 32 prefix V
keys come from the bias-free
`vlm_with_expert.vlm.model.text_model.layers.0.self_attn.v_proj` with a
`113×960` input and `320×960` weight. The captured `32×32×960` tile is
verified against the first 32 rows and 32 value columns of the independent
full-head attention fixture. The full checkpoint SHA-256 is
`7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb`.

`capture_v_projection_prefix32.py` records source BF16 activations, TorchAO
E4M3 weights and exact FP8 bytes. Its source and fixture are pinned by
[the capture receipt](v_projection_prefix32_source_receipt.json).
`build_v_projection_prefix32_virtual.py` emits a `func.func` with resident
Atlas virtual operations. It packs each of 30 BF16 activation panels using
E8M0 code 121, accumulates all K960 on MXU0 with weight code 118, restores
`2^-15`, and packs the BF16 output with code 121. A bounded scalar loop
transposes the 32×32 FP8 panel into the `v0_0` input layout required by the
existing attention program. The producer saves that panel directly at VMEM
byte `0x86c00`; the attention program consumes it on the **same model core**
with no host numerical intermediate.

Both programs compile through registered `--atlas-compile` and emit zero DMA
operations. They are 3,320 and 2,088 bytes, below the practical 64 KiB IMEM
limit. The producer's BF16 activation panels start at VMEM byte `0x93800`,
its FP8 weight panels at `0xa2800`, and its local output/transpose scratch
ends at `0xab000`. These allocations are disjoint from the attention slots,
and the complete 1 MiB VMEM image is compared after **each** program.

The [connected receipt](v_projection_attention_connected_receipt.json) and
[target](v_projection_attention_connected_target.bin) record two pinned RTL
model runs with different randomized initialization seeds. Both exactly match
an independent ordered BF16 MXU0 oracle, VPU pack/transpose bytes, the
baseline independently qualified masked P tiles, and an independent integer
MXU1 oracle for the changed PV output. All masked and padded probability
lanes remain zero. The V producer takes 27,353 C00 cycles and retires 23,338
C01 instructions; the attention image takes 6,306 cycles and retires 521.
MXU0 is busy 4,034 cycles in the producer (14.75%); its scalar transpose
accounts for much of the remaining time. In attention, MXU0/MXU1/VPU are
busy 1,274/849/4,836 cycles (20.20%/13.46%/76.69%). No board was used.

Quantized V differs from source V by at most 0.010801 before final FP8
packing; 713 of 1,024 packed bytes differ from directly quantizing the
floating source output. The connected attention output tile changes by at
most 0.000244 from the version with a source-packed V input, and differs
from source FP32 by at most 0.014300. This is a **bounded connection of one
V tile**: Q/K and the other V tiles are still source-captured inputs, the
remaining 18 query rows run separately, and RoPE is not lowered on Atlas.
The next compiler optimization candidate is a tile transpose lowering that
replaces the 1,024 scalar byte moves; it has not been qualified here.

To reproduce, regenerate the source capture with the pinned checkpoint and
the `attention_full_head0` Model2MLIR fixture, regenerate
`v_projection_prefix32_virtual.mlir`, then run
`profile_v_projection_attention_connected.py` with the source receipts,
Atlas compiler binaries and pinned npu_model. The profiler rejects changed
fixture hashes, generated IR, compiler/model source, selected RTL and target
bytes. It stages only immutable operands and sentinels before the two
programs; the projected V bytes are never uploaded between programs.
