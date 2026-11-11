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
handoff's BF16 approximation `0x3e83` to `log2(e)/sqrt(32)`; it does not
include RoPE, causal masking, sequence tiling, quantization scales for real
model Q/K/V, or DRAM transfers. The pinned model result is not a board run.
