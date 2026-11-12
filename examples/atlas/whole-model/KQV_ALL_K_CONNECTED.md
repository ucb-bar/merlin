# All 163 K keys connected to resident head-0 attention

This offline proof connects source-derived K projections for **every K row**
of the first pretrained SmolVLA attention flow to the existing full-key,
masked head-0 attention image. The K side has 113 VLM prefix keys with
complete K960 reduction and 50 expert keys with complete K720 reduction.
Source RoPE uses positions 0–112 and 113–162 respectively. The coherent
[all-K capture](fixtures/attention_all_k_remaining/source_receipt.json)
checks both projection outputs against the pinned full-head source operand;
before joining the old and new programs, the connected runner checks that
its first 64 K activation, FP8 weight, and trigonometric bytes reproduce
the earlier K0/K1 captures exactly. This prevents a capture-stack change
from silently combining different source runs.

Nine registered Atlas virtual compiler images run in order on **one**
pinned `npu_model` Core: V XLU, Q RoPE, K0, K1, K2, K3, K4, K5, then the
full-163-key attention kernel. The [remaining-K fixture](fixtures/attention_all_k_remaining/README.md)
documents the parameterized K2–K5 compiler source. K3 performs separate
prefix K960 and expert K720 projections into disjoint padded rows, merges
their BF16 pre-RoPE values on the VPU, then applies RoPE and packs FP8 on
Atlas. All K results remain in the attention kernel's resident VMEM input
slots. The host uploads only immutable source BF16 activations, TorchAO FP8
weights, and static sine/cosine constants while each image is halted; it
never uploads a computed Q, K, or V value. Each image is below the 64 KiB
bringup IMEM bound and emits zero DMA.

| Phase | Image bytes | Model cycles | MXU0 busy | VPU busy |
| --- | ---: | ---: | ---: | ---: |
| V K960 + XLU | 3,156 | 4,684 | 85.38% | 90.82% |
| Q K720 + RoPE | 4,744 | 7,652 | 79.64% | 87.64% |
| K0 K960 | 6,148 | 9,865 | 81.08% | 89.56% |
| K1 K960 | 6,148 | 9,865 | 81.08% | 89.56% |
| K2 K960 | 6,396 | 9,834 | 81.33% | 89.18% |
| K3 mixed prefix/expert | 11,160 | 16,882 | 83.47% | 90.52% |
| K4 K720 | 5,004 | 7,916 | 77.87% | 87.27% |
| K5 K720 tail | 5,004 | 7,916 | 77.87% | 87.27% |
| Attention QK→softmax→PV | 2,088 | 6,306 | 20.20% | 76.69% |

Total modeled compute is **80,920 cycles**. The [connected receipt](fixtures/attention_all_k_remaining/connected_receipt.json)
records two different randomized model seeds. After each image, the full
1 MiB VMEM hash is identical between seeds. Every byte outside the
compiler-private 2 KiB PACK scratch matches an independent expected memory
state. Earlier separate V/Q/K0/K1 and attention proofs also checked the
full-memory state. Each K panel matches an independent ordered BF16
MXU0, RTL BF16 RoPE, and FP8 pack oracle. The attention probability pack,
causal mask, zero tail, and integer MXU1 PV outputs pass the independent
checks in the runner. Final masked P differs from the quantized FP32 oracle
by at most 0.008907 and output by 0.004153; output differs from source FP32
by at most 0.028586. These are target arithmetic diagnostics, not a claim
about downstream model quality. The [55,296-byte target](fixtures/attention_all_k_remaining/connected_target.bin)
pins all produced numerical outputs.

The V producer currently covers **only prefix keys 0–31**; other V panels
are source-staged immutable inputs. Q production covers query rows 0–31;
the 18-row query tail uses a separate attention invocation and is not
connected here. This result is a source-coherent complete-K **first query
block of head 0**, not a full attention layer. Compute cycles exclude
immutable upload and IMEM replacement latency. No physical board was used.

To reproduce, run `profile_kqv_all_keys_connected.py` with the pinned
source fixtures, `atlas-opt`/`atlas-emit`, and `npu_model` revision
`74982e7c68bd28ba6505b4df37290f198102ccce`. It rebuilds every
virtual source, compiles through the registered 19-pass pipeline with
`program-size-limit-bytes=65536`, checks emitted program bytes and the
selected RTL, then runs both same-Core model seeds. The K2–K5 source files
also compile independently through Merlin's single
`--atlas-bringup-no-dram` target-mode flag with exact program hashes.
