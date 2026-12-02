# Expert layer-0 attention half: model receipt and board package

This is a **diagnostic** result. The cycle counts below come from the
pinned `npu_model` simulator (sum of per-phase DBG1 windows). They exclude
host upload and IMEM reload time, so they are not board latency. No
physical board was run.

## Scope

The scope is the first flow step of `vlm_with_expert.lm_expert.layers.0`,
from the pre-norm residual input through `o_proj` plus the residual add.
That is the input to `post_attention_layernorm`. The source is the
[true-chain fixture](../../fixtures/quantized_chain_expert_attention_layer0/receipt.json)
(quantization `d7d39a3e…`, fixture SHA `043c8490…`). The capture was checked
against the expert MLP fixture in three ways:

- The prefix cache matches SHA `7c72e571…`.
- The captured flow inputs match SHA `196789ad…`.
- The post-attention RMSNorm output equals the MLP fixture activation bit
  for bit.

The 80 phases are:

- 2 input RMSNorm and FP8 prepack phases.
- 15 Q head phases, with RoPE.
- 5 K head phases, with RoPE. Each also packs that KV head's 113 cached prefix keys.
- 5 V head phases. Each also packs the cached prefix values and transposes them on the XLU.
- 30 masked-softmax attention phases, one per (head, M32) pair. Each covers all 163 keys, with QK on MXU0 and PV on MXU1.
- 23 `o_proj` and residual output tiles.

Every intermediate stays in VMEM. The host uploads two kinds of data
between halted phases:

| Upload | Size | Category |
| --- | --- | --- |
| Packed FP8 q/k/v/o weight panels | 1,884,160 B | `weights_in` |
| Layer-0 prefix K/V cache rows, staged per KV head | 163,840 B | `activation_in` |

The initial image holds three source inputs:

- the BF16 residual input (94,208 B)
- the BF16 RoPE tables (8,192 B)
- the additive BF16 mask (24,576 B)

## Result

The model receipt is [model-receipt.json](model-receipt.json). Two
randomized-architectural-state seeds (317 and 719) each replayed every phase
on a fresh Core, starting from the oracle-chained pre-state. In both, the
full 1 MiB VMEM matched the oracle-predicted state after every phase.

| Metric | Value |
| --- | ---: |
| Phases | 80 |
| DBG1 sum | 509,861 |
| C01 (instret) sum | 49,370 |
| Max program image | 4,184 B (limit 65,536) |
| VMEM high-water mark | 0xC3000 (spill frame unused) |
| DRAM/DMA | 0 |
| Interphase upload bytes | 2,048,000 |
| Useful source MACs (q/k/v/o proj + QK + PV) | 107,808,000 |
| Useful MAC per cycle | 211.4 |
| Useful MXU0 nominal fraction | 19.15% |
| Useful MXU1 nominal fraction | 1.50% |

Model cycles by phase kind:

| Phase kind | Cycles |
| --- | ---: |
| norm | 24,159 |
| q | 119,985 |
| k | 50,720 |
| v | 48,245 |
| attention | 163,346 |
| o | 103,406 |

## Error versus the FP32 TorchAO reference

| Tensor | MAE | Max abs |
| --- | ---: | ---: |
| Input RMSNorm | 0.0040 | 0.051 |
| q after RoPE | 0.0203 | 0.305 |
| Probabilities | 0.00020 | 0.0196 |
| Attention output | 0.0013 | 0.032 |
| `o_proj` | 0.0023 | 0.024 |
| Attention-half output | 0.0031 | 0.032 |

## Oracle limits

- MXU0, MXU1, FP8 pack and transpose are checked by oracles independent of
  `npu_model`.
- The BF16 VPU steps use `npu_model` `RtlNumerics`. These steps are RMSNorm
  sum/sqrt/rcp, RoPE, softmax exp2/row reductions/reciprocal, and the
  residual add. `RtlNumerics` uses RTL-exhaustive unary tables, but it is
  not an oracle independent of the simulator's numerics library.
- The TorchAO reference keeps RMSNorm, RoPE, QK, softmax and PV in FP32. The
  Q/K/V/P FP8 codes are Atlas lowering choices that are not in the plan:
  122, 123, 121 and 119.
- The BF16 RMSNorm changes 1,960 of 36,000 attention-input FP8 bytes
  relative to TorchAO.

## Package

The package was written to `.tmp/expert-attention-layer-board-package-a1`
(85 MB). Its manifest is [package-manifest.json](package-manifest.json),
SHA `01597a7d…`.

| Tcl runner | SHA |
| --- | --- |
| `run-001` | `7d494bf2…` |
| `run-002` | `73e6f112…` |
| `run-080` | `964cbd6e…` |

The byte-level stub passed these scenarios:

- pass with prefix 1, prefix 2 and the full 80 phases
- `wrong_misa`
- `timeout`
- `output_corrupt`
- `stage_partial`
- `vm_restore_failure`
- `im_restore_failure`
