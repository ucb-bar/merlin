# VMEM-only 32×32 attention tile

`attention32_vmem.mlir` adapts the Atlas handoff attention machine stream into one
device program. It preloads three FP8 tiles in VMEM, computes QK on MXU0,
normalizes each row with the VPU, packs the BF16 probabilities to E4M3, relays
the two physical FP8 halves through VMEM, and computes PV on MXU1. It writes
two BF16 output halves to VMEM. No host computation occurs between QK and PV.

## Physical layout

| VMEM bytes | Content | Layout |
| --- | --- | --- |
| `0x0000:0x0400` | Q input | M×K, row-major FP8 |
| `0x0400:0x0800` | K weight input | N×K, output-major FP8 |
| `0x0800:0x0c00` | V weight input | N×K, output-major FP8 |
| `0x0c00:0x1400` | PV output | two 32×16 BF16 halves |
| `0x1400:0x1800` | packed probability halves | FP8, VPU physical layout |
| `0x1800:0x1c00` | relayed probability tile | 32×32 FP8 for MXU1 |

The maximum touched address is `0x1bff` (7,168 bytes). The profiler also
checks eight guard bytes. Both weight operands must be transposed from a
conventional K×N array before loading into VMEM. This is a byte layout change
at input staging, not an intermediate attention calculation on the host.

## Reproduce

Use a build of the task's Atlas source and the pinned npu_model revision
`74982e7c68bd28ba6505b4df37290f198102ccce`:

```sh
python examples/atlas/whole-model/profile_attention32_vmem.py \
  --atlas-bin /path/to/atlas-build/bin \
  --model-root /path/to/pinned/npu-model \
  --out /path/to/fresh/receipt.json
```

The profiler verifies the MLIR stream, emits and independently decodes the
400-byte image, requires no DMA instructions, runs twice with randomized
initial register state, and compares the full touched VMEM plus guards. Its
synthetic oracle uses Q rows with scores 16, 32, or 64, identical across each
row's 32 keys. The row maximum subtraction is zero, yielding exactly 1/32
per key. V has 16 output columns of ones and 16 of halves, giving exact BF16
outputs of 1 and 1/2. The oracle independently fixes the E4M3 `0x10`
probabilities and both BF16 output halves.

The checked receipt is in `evidence/attention32-vmem-model-v1.json`: 3,243
modeled cycles, 1,021 instruction counter ticks, MXU0/MXU1/VPU busy for
161/101/534 cycles respectively, and zero DMA busy cycles. The resulting busy
fractions are roughly 5.0%, 3.1%, and 16.5%. The scalar probability relayout
is the main serialized cost; this single-tile image does not demonstrate
high utilization or MXU/VPU overlap.

## Scope

This is a hand-scheduled Atlas machine diagnostic, not a Merlin native
lowering or a full SmolVLA layer. It uses an unmasked 32-key softmax and the
handoff's BF16 approximation `0x3e83` to `log2(e)/sqrt(32)`. The base image
does not include RoPE, causal masking, sequence tiling, quantization scales
for real model Q/K/V, or DRAM transfers. The pinned model result is not a
board run.

## Source-derived attention panel

`attention32_scaled_vmem.mlir` uses the same connected device path with the
selected pretrained head-0 panel from `model2mlir` fixture
`workloads/smolvla/fixtures/attention32_mxu0_domain/`. Its Q and K FP8 inputs
both have E8M0 code 121, so QK is scaled by `2^-12` on the VPU before the
row maximum. The VPU packs its own probabilities with E8M0 code 117
(`2^-10`). The V input has code 121 (`2^-6`), and the PV output is scaled by
`2^-16` on the VPU. Both K and V fixture arrays are transposed into Atlas's
output-major weight layout when the test preloads VMEM. QK, softmax, P pack,
and PV remain in one device program.

The real fixture's prepacked Q/K/V are **contraction qualification inputs**.
A connected model layer must pack Q/K/V on Atlas from the BF16 projection
outputs or reuse device-resident FP8. It must not request new host numerical
intermediates between attention contractions.

Run `profile_attention32_pretrained_vmem.py` with the pinned fixture NPZ and
receipt, the Atlas tool build, and pinned npu_model. It checks fixture hashes,
physical RHS transposes, emitted words, full input and guard preservation,
packed P relayout, and two deterministic model runs. The independent host
comparison is a 32-key FP32 reference for this partial tile; it does not
claim exact BF16/FP8 equality. The checked receipt is
`evidence/attention32-pretrained-vmem-model-v1.json`.

The scaled image is 432 bytes and touches 7,168 VMEM bytes. The model reports
3,507 cycles, 1,029 instruction counter ticks, MXU0/MXU1/VPU busy for
161/101/796 cycles (4.59%/2.88%/22.70%), and zero DMA busy cycles. The
largest absolute difference from the 32-key FP32 reference is 0.00437 for
probabilities and 0.000562 for PV output; PV differs by at most 0.000121
from an independent FP32 contraction using the *observed packed P*. The
packed probability row sums range from 0.9834 to 1.0093 after FP8 decode.

The source operation has a 64-wide QK reduction and 163 keys, with masking
and a different softmax result. This fixed 32×32×32 unmasked tile is a
representative contraction diagnostic, not a source-equivalent layer result.
Its scalar probability relayout occupies 1,557 modeled LoadStoreUnit cycles,
which limits MXU utilization. A vector or cross-lane relayout that preserves
the checked physical mapping is the next safe scheduling optimization to
qualify in the model before board use.

## Guarded address variant for later board review

`attention32_scaled_guarded_vmem.mlir` moves the same input, intermediate,
and output tiles up by `0x1000` bytes so the first Q byte is at VMEM
`0x1000`. It leaves a guard word at `0x0ffc` and another at `0x2c00`.
The source and emitted image therefore have new hashes; the 444-byte image
was re-qualified with two exact pinned-model runs. The full 7,176-byte
model snapshot can be frozen with `profile_attention32_pretrained_vmem.py
--guarded --snapshot-out <fresh-path> --out <fresh-receipt>` and is also
stored beside the prepared Atlas runner. Its SHA-256 is
`756dd68f0d1dfa4ae084c950c826d40f1394bafe4522a7b13df7ce8504469b5a`.

The guarded model reports 3,510 cycles and 1,032 instruction counter ticks;
MXU0/MXU1/VPU busy for 161/101/796 cycles. No hardware run is claimed.

The next offline producer boundary and full-head shape/memory accounting are
in [ATTENTION_HEAD_GAPS.md](ATTENTION_HEAD_GAPS.md). The added program packs
source-derived BF16 Q on Atlas before running the connected partial tile;
it remains separate from a full masked expert-attention head.
