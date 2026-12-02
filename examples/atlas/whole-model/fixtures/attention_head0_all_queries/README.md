# Complete first SmolVLA head-0 attention flow in retained VMEM

This offline proof executes all **50 expert query rows** against **all 163
source keys and values**, using the first pretrained SmolVLA attention flow.
The first Q image produces rows 0–31 with RoPE positions 113–144; the tail Q
image produces rows 32–49 with positions 145–162 and 14 padded rows. K uses
the 113 prefix K960 and 50 expert K720 source keys. V uses the corresponding
prefix and expert complete-K projections for both 32-column halves of head
0. Every producer is built from a pinned source capture and compiled by the
registered Atlas 19-pass virtual pipeline. The earlier standalone V0 image
is omitted; V0 is produced once by the six-block all-V series.

Seventeen images run on **one** pinned `npu_model` Core, in this order: Q0,
K0–K5, V0–V5, attention for Q0, a 124-byte resident output copy, Q-tail,
and attention for Q-tail. The output copy keeps the first 32×64 BF16 result
at VMEM byte addresses **901120** and **903168** while the second attention
call reuses the working output slots. The second 18×64 result remains in
the attention output slots. The host uploads only immutable source BF16
activations, TorchAO-admitted FP8 weights, static sine/cosine tiles, and the
tail causal mask while images are halted. No computed Q, K, V, probability,
or PV value is uploaded by the host. Every image is below **64 KiB**; the
largest is 11,160 bytes. No image uses DMA or DRAM, and all VMEM addresses
fit in **1 MiB**.

The [connected receipt](connected_receipt.json) records two randomized model
seeds. The full 1 MiB VMEM hash, cycle counter, and instruction counter
match between seeds after **every** image. After each image, the 1,046,528
bytes outside the compiler-private 2 KiB PACK scratch match an independent
expected state. Q and K match ordered MXU0/BF16 RoPE/FP8 oracles, V matches
ordered MXU0/FP8/XLU oracles, both attention PV blocks match the independent
integer MXU1 oracle, and the retained first output matches the first PV
oracle. The BF16 softmax values themselves lack a bit-exact independent
oracle: observed probabilities are checked for independent FP8 pack,
causal mask, padded-key zeros, and bounded FP32 drift.

| Component | Model cycles |
| --- | ---: |
| Q0 and Q-tail | 15,304 |
| Six K blocks | 62,278 |
| Six V blocks | 61,052 |
| Two attention calls | 12,612 |
| Resident first-output copy | 188 |
| **Total** | **151,434** |

The mixed V block has **84.44% MXU0** and **89.23% VPU** busy cycles;
the mixed K block has **83.47% MXU0** and **90.52% VPU**. Attention itself
has 20.20% MXU0, 13.46% MXU1, and 76.69% VPU busy cycles. These are
modeled compute cycles and exclude immutable upload and IMEM replacement
time. First/second attention output max absolute drift versus the
quantized FP32 oracle is **0.004794/0.006171** and versus source FP32 is
**0.026633/0.027746**. These are arithmetic diagnostics for head 0, not a
downstream model-quality claim.

The resident output-copy and attention images independently recompile
through Merlin's `--atlas-bringup-no-dram` flag with source-bound receipts;
their binary SHAs match the connected images. The Q-tail image also matches
its existing one-flag receipt, and all six V images match the separately
pinned one-flag receipts. The [target](connected_target.bin) contains both
attention output blocks as well as the producer results. No physical board
was used.

Reproduce with `bash examples/atlas/whole-model/run_head0_all_queries.sh`
from the Merlin checkout. The launcher uses the pinned compiler and model
checkouts; override `PRIMARY_TASK`, `MODEL_ROOT`, `PYTHON_BIN`, `ATLAS_BIN`,
`ATLAS_SOURCE`, or `OUT_DIR` when those locations differ. It recompiles
every image, verifies machine stream and timing, runs both seeded chains,
and checks the frozen target bytes.
