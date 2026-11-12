# Complete expert layer 0: one resident 259-phase chain

This is a diagnostic result. The cycles are `npu_model` DBG1 sums for each
phase. They are not board latency and do not include upload or IMEM reload
time. No physical board was used.

## Scope

The scope is the complete `vlm_with_expert.lm_expert.layers.0` in the first
flow step: from the input RMSNorm through the MLP residual. The chain has
four parts:

| Part | Phases | Notes |
| --- | ---: | --- |
| [Attention half](../expert-attention-layer-board-20261112/README.md) | 80 | Unchanged |
| `post_attention_layernorm` glue | 2 | See below |
| [MLP](../expert-mlp-layer-board-20261112/) | 176 | Unchanged |
| MLP residual | 1 | Attention-half output + down output |

Each `post_attention_layernorm` glue phase does two things:

- It writes the device BF16 activation into the MLP's own activation slots.
- It keeps a copy of the attention-half output at 0x1C000, which the MLP
  never touches.

The final layer output is at 0x33000.

All 259 phases form one VMEM chain. The MLP consumes the device-computed
activation, so no numerical intermediate crosses the host. The only data
uploaded between phases are immutable FP8 weights (10,928,128 B) and the
cached prefix K/V rows (163,840 B).

### Provenance

The provenance chain is the attention fixture `043c8490…`, the MLP fixture
`d567373e…`, and the
[glue fixture](../../fixtures/quantized_chain_expert_layer0_glue/receipt.json)
`ada10511…`. The glue fixture was checked against the other two:

- The post-norm input equals the attention-half reference.
- The TorchAO post-norm output equals the MLP activation bit for bit.
- The MLP output equals the MLP fixture.
- The layer output, observed at the input of expert layer 1, equals the
  attention-half output plus the MLP output in FP32.

## Result

The [model receipt](model-receipt.json) records two seeds, 317 and 719. Each
phase ran on a fresh randomized Core from the oracle-chained pre-state. With
both seeds, the full 1 MiB VMEM matched the oracle after every phase.

| Group | Phases | DBG1 | C01 |
| --- | ---: | ---: | ---: |
| Attention half | 80 | 509,861 | 49,370 |
| Glue: post_attention_layernorm | 2 | 18,878 | 1,738 |
| MLP | 176 | 824,012 | 125,758 |
| Glue: MLP residual | 1 | 12,063 | 1,167 |
| **Layer** | **259** | **1,364,814** | **178,033** |

- **Same programs as the standalone receipts:** the attention and MLP phases
  use the same program images as the standalone attention and MLP
  receipts. Their per-phase DBG1 and C01 also match those receipts. The
  timing does not depend on the data.
- **Program size:** the largest program image is 6,200 B.
- **DRAM/DMA:** none.
- **Useful MACs:** 328,992,000 source MACs, or 241.1 per cycle.
- **Nominal fractions:** MXU0 22.98%, MXU1 0.56%.

## The device activation is not byte-equal to the TorchAO activation

TorchAO computes the attention half and the norm in FP32. The device uses
FP8 MXU arithmetic and the BF16 VPU, so its activation differs:

- 27,415 of the 36,000 BF16 activation words differ from the MLP fixture
  activation.
- 4,681 of the 36,000 FP8 activation bytes differ.

Exact equality is not reachable from device arithmetic. This chain therefore
runs the MLP on the device activation instead.

Error against the FP32 TorchAO reference:

| Tensor | MAE | Max abs |
| --- | ---: | ---: |
| Post-attention norm | 0.0050 | 0.059 |
| MLP down | 0.0090 | 0.083 |
| Layer output | 0.0101 | 0.090 |

For comparison, the standalone MLP fed the TorchAO activation reached a down
MAE of 0.0084.

## Package

The package is `.tmp/expert-layer-board-package-a1` (277 MB).

| File | SHA-256 |
| --- | --- |
| [Manifest](package-manifest.json) | `92b2b863…` |
| `run-001` | `ee73b004…` |
| `run-002` | `5c121501…` |
| `run-259` | `8758d915…` |

The byte-level stub passed the pass scenario for the first 1 phase, the
first 2 phases and all 259 phases. It also passed these failure-cleanup
scenarios:

- `wrong_misa`
- `timeout`
- `output_corrupt`
- `stage_partial`
- `vm_restore_failure`
- `im_restore_failure`
