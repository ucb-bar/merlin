# SmolLM2 layer-0 attention half: model receipt and board package

This is a diagnostic result. The cycle counts come from the `npu_model`
simulator: they are the sum of each phase's DBG1 window. They leave out host
upload and IMEM reload time, so they are not board latency. Nothing has run
on the physical board.

## Scope

The layer is `vlm_with_expert.vlm.model.text_model.layers.0` in the prefix
program (`prefix_encode`). The phases run from the pre-norm residual input
through `o_proj` plus the residual add. Their output is the input to
`post_attention_layernorm`.

The source is the
[true-chain fixture](../../fixtures/quantized_chain_lm_attention_layer0/receipt.json):

- quantization `d7d39a3e…`
- fixture SHA `1e6e0969…`

The capture was checked four ways:

- The re-run prefix inputs equal the captured quantized session.
- The KV cache (`7c72e571…`) equals the captured quantized session.
- The attended layer-0 keys and values equal the cache's layer-0 rows.
- The post-attention RMSNorm output equals the
  [SmolLM2 MLP fixture](../../fixtures/quantized_chain_lm_mlp_layer0/receipt.json)
  activation bit for bit.

### Mask

The captured source mask is prefix-LM, not causal:

- Prefix rows 0–111 attend to each other bidirectionally. They do not see
  the final state token.
- The state token (row 112) attends to all 113 tokens.

The mask has 12,657 visible entries. The phases use exactly this mask.

### Plan scale codes

| Projection | Activation code | Weight code |
| --- | --- | --- |
| q | 121 | 121 |
| k | 121 | 121 |
| v | 121 | 117 |
| o | 117 | 120 |

### Phases

There are 119 phases:

| Phases | Count | Notes |
| --- | --- | --- |
| Input RMSNorm + BF16 norm weight + FP8 prepack | 4 | One per M32 block |
| Q heads | 15 | With RoPE at positions 0..112 |
| K heads | 5 | With RoPE |
| V heads | 5 | With XLU transpose |
| Attention | 60 | One per (head, M32) pair, over 113 keys; MXU0 QK, MXU1 PV |
| `o_proj` + residual | 30 | Output tiles |

The layer output overwrites the dead FP8-input and Q regions. VMEM ends at
0xC6000, and the spill frame is unused.

### Staged data

The initial image holds the source data:

| Data | Bytes |
| --- | ---: |
| BF16 residual | 245,760 |
| BF16 norm weight | 61,440 |
| RoPE tables | 16,384 |
| Mask | 32,768 |

Between halted phases only immutable FP8 weights are uploaded: 2,457,600 B
`weights_in`. No numerical intermediate leaves VMEM.

## Result

[model-receipt.json](model-receipt.json) records two seeds (317 and 719).
Each seed replays every phase on a fresh Core with a randomized
architectural state. The full 1 MiB VMEM equals the oracle-predicted state
after every phase.

| Metric | Value |
| --- | ---: |
| DBG1 sum | 1,052,195 |
| C01 sum | 104,754 |
| Max program image | 8,200 B |
| DRAM/DMA | 0 |
| Useful source MACs (dense q/k/v/o, QK, PV) | 302,225,280 |
| Useful MAC per cycle | 287.2 |
| Useful MXU0 nominal fraction | 26.91% |
| Useful MXU1 nominal fraction | 1.14% |

Cycles by phase kind:

| Phase kind | Cycles |
| --- | ---: |
| norm | 68,049 |
| q | 293,865 |
| k | 98,420 |
| v | 87,600 |
| attention | 235,312 |
| o | 268,949 |

## Error versus FP32 TorchAO

| Quantity | MAE | Max abs | Reference max |
| --- | ---: | ---: | ---: |
| Input RMSNorm | 0.00009 | — | — |
| Probabilities | 0.00041 | 0.169 | — |
| Attention output | 0.00035 | — | 0.31 |
| `o_proj` | 0.0016 | 0.144 | — |
| Attention-half output | 0.206 | 23.7 | 2,120 |

The attention-half output error is dominated by BF16 representation of the
residual stream, not by the attention arithmetic:

- 32% of residual entries exceed 64 in magnitude.
- At 2,120 one BF16 ulp is 16.
- Rounding the FP32 reference output to BF16 alone already gives MAE 0.084
  and max 7.8.
- The VPU add truncates instead of rounding, which adds the rest.

## Oracle limits

These are the same as for the expert attention half:

- MXU0, MXU1, FP8 pack and transpose use oracles independent of
  `npu_model`.
- The BF16 VPU steps (RMSNorm, RoPE, softmax, residual) use the RTL-table
  `RtlNumerics` from `npu_model`.
- The Q/K/V/P codes are Atlas lowering choices: 123/123/119/119.
- The plan's `o_proj` activation code 117 leaves 21 attention-output FP8
  bytes outside the conservative MXU0 code set. The board-exact true-chain
  MLP's plan-coded operands do the same.

## Package

The package is at `.tmp/lm-attention-layer-board-package-a1` (125 MB). Its
manifest is [package-manifest.json](package-manifest.json).

| File | SHA-256 |
| --- | --- |
| Package manifest | `41e710a4…` |
| `run-001` | `ee0a14f8…` |
| `run-002` | `bb2fdb1f…` |
| `run-119` | `c2e4fac4…` |

The byte-level stub passed these scenarios:

- pass with the first 1, 2 and all 119 phases
- `wrong_misa`
- `timeout`
- `output_corrupt`
- `stage_partial`
- `vm_restore_failure`
- `im_restore_failure`
