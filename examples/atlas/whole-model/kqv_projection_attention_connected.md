# Prefix K projection connected to resident Q+V attention

This offline proof adds one complete-K960 **prefix K** tile to the earlier
[resident Q+V chain](qv_projection_attention_connected.md). In the pinned
first SmolVLA flow step, the VLM text layer-0 `k_proj` consumes a `113×960`
source activation and has a bias-free `320×960` weight. The
[capture](k_projection_prefix32_source_receipt.json) verifies that the source
projection followed by RoPE at positions `0..112` exactly reproduces the
first 113 keys of the independently captured head-0 QK operand. The selected
first 32 keys use all 960 reduction channels, both 32-channel head halves,
and E8M0 activation/weight/output codes **121/121/121**.

`build_k_projection_rope_prefix32_virtual.py` emits one resident virtual
program with 60 MXU0 matmuls, BF16 scale restoration by `2^-12`, and VPU
RoPE at positions `0..31`. It packs the rotated K halves on Atlas and saves
them directly to the full-key attention kernel's `k0_0`/`k0_1` FP8 slots at
VMEM bytes `0x85000`/`0x85400`. No host transpose is needed for this layout.
The source sine/cosine tiles are static positional constants. The
independent target oracle models ordered MXU0 BF16 FMA, BF16 multiply
rounding and the selected RTL's **truncating BF16 add/sub**. Both pre-RoPE
halves and both final FP8 K slots match that oracle byte for byte.

The [model receipt](kqv_projection_attention_connected_receipt.json) runs
four registered `--atlas-compile` images on the **same** pinned npu_model
core: V projection with XLU transpose, expert Q projection with RoPE,
prefix K projection with RoPE, and the first-query-block full-163-key
attention kernel. Each program is 3,156/4,744/6,148/2,088 bytes, below the
practical 64 KiB IMEM bound. The staging region ends below VMEM byte
`0xb3800`, within the 1 MiB budget. Immutable K activation, weights and
static sine/cosine constants are uploaded into reusable staging slots after
Q completes. **No computed Q, K or V bytes leave or reenter VMEM.** All
four images emit zero DMA instructions and require no DRAM.

Two model runs with different randomized initialization seeds exactly
match the full 1 MiB expected VMEM after **each** phase. The final
[40,960-byte target](kqv_projection_attention_connected_target.bin) freezes
the V, Q, K and attention outputs. Attention P packing is checked against an
independent E4M3 oracle; all masked and padded P lanes are zero. Both PV
output tiles match an independent integer MXU1 arithmetic oracle. The
masked P differs from an independent quantized FP32 softmax by at most
0.01072; the output differs from quantized FP32 by at most 0.00471 and
source FP32 by at most 0.02273. Source FP32 drift of the K BF16 result is
at most 0.20430. These are arithmetic diagnostics, not model-quality
claims.

| Phase | Cycles | Instret | MXU0 busy | MXU1 busy | VPU busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| V K960 + XLU | 4,684 | 788 | 3,999 | 0 | 4,254 |
| Q K720 + RoPE | 7,652 | 1,185 | 6,094 | 0 | 6,706 |
| K K960 + RoPE | 9,865 | 1,536 | 7,998 | 0 | 8,835 |
| Attention 163 keys | 6,306 | 521 | 1,274 | 849 | 4,836 |

Total model latency is **28,507 cycles**. In the K producer, MXU0 and VPU
are busy for 81.08% and 89.56% of its cycles. The
[adapter receipt](kqv_projection_attention_adapter_receipt.json) additionally
checks all four exact images against the explicit
`--atlas-bringup-no-dram` Merlin adapter: the adapter reports no DMA/DRAM,
enforces 64 KiB IMEM, and emits program hashes identical to the model
receipt. Its source file is byte-pinned; the sampled adapter task branch
had unrelated dirty files, so this is compatibility evidence rather than a
clean adapter-revision certificate.

The executable scope remains bounded. It produces Q for query rows `0..31`,
K for prefix key rows `0..31`, and V for prefix key rows `0..31`, all in
head 0. Other K/V key blocks are source-staged; query rows `32..49` run in
a separate attention invocation. This is not a complete attention layer or
full model. No physical board was used.
