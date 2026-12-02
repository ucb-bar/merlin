# Complete SmolLM2 layer 0 as one resident 569-phase chain

This is a diagnostic result. The cycle counts are summed per-phase DBG1
values from `npu_model`. They are not board latency, and they exclude upload
and IMEM-reload time. Nothing ran on the physical board.

## Scope

The scope is `vlm_with_expert.vlm.model.text_model.layers.0` in the prefix
program, from the input RMSNorm through the MLP residual.

| Part | Phases | Notes |
| --- | ---: | --- |
| [Attention half](../lm-attention-layer-board-20261112/README.md) | 119 | Unchanged |
| `post_attention_layernorm` glue | 4 | BF16-exact weight, eps 1e-5 |
| MLP FP8 prepacks | 4 | Unchanged, from Merlin `2b6ff5a96` |
| Residual park | 1 | Moves the residual stream |
| MLP producers and down tiles | 440 | Unchanged, from Merlin `2b6ff5a96` |
| MLP residual | 1 | Attention-half output + down output |

All MLP phases come from the MLP sources at `2b6ff5a96`, the commit of its
two-seed receipt `d8a970d9b`.

## Residual-stream residency

The MLP layout spans 0x1000–0xE3000. No region that the whole MLP leaves
alone can hold the 245,760 B residual stream. Instead, the residual stream
moves through regions that are dead at each step:

1. The post-norm phases read the attention-half output. They write the BF16
   MLP activation into the MLP activation slots, and a copy of the residual
   stream into the MLP output slots. The output slots stay unused until the
   down tiles.
2. The MLP prepacks consume the activation slots.
3. The park phase moves the copy into the activation slots. These slots are
   dead after the prepacks, and no later MLP phase touches them.
4. The final residual phase writes the layer output over the product and
   down-weight regions, which are dead after the last down tile.

The post-norm weight sits at 0xE3000, above every MLP region.

No host staging of the residual stream was needed, and no numerical
intermediate crosses the host. Between phases the host uploads only
immutable FP8 weights, 31,948,800 B `weights_in`.

## Provenance

| Fixture | SHA |
| --- | --- |
| Attention fixture | `1e6e0969…` |
| MLP fixture | `2d16deb0…` |
| [Glue fixture](../../fixtures/quantized_chain_lm_layer0_glue/receipt.json) | `d84815d3…` |

The glue fixture was cross-checked against the attention and MLP fixtures:

- Its post-norm input equals the attention-half reference.
- The TorchAO post-norm output equals the MLP activation bit for bit.
- The MLP output equals the MLP fixture.
- The layer output, observed at the input of text layer 1, equals the
  attention-half output plus the MLP output in FP32.

## Result

The [model receipt](model-receipt.json) covers two seeds, 317 and 719. Each
phase ran on a fresh, randomized Core, starting from the oracle-chained
pre-state. After every phase, the full 1 MiB of VMEM matched the oracle.

| Group | Phases | DBG1 | C01 |
| --- | ---: | ---: | ---: |
| Attention half | 119 | 1,052,195 | 104,754 |
| Glue: post_attention_layernorm | 4 | 61,940 | 5,591 |
| MLP | 444 | 2,614,861 | 404,527 |
| Glue: residual park | 1 | 9,124 | 1,655 |
| Glue: MLP residual | 1 | 29,299 | 2,960 |
| **Layer** | **569** | **3,767,419** | **519,487** |

- **Program identity:** the attention and MLP phases keep the program images
  and per-phase DBG1/C01 of their standalone receipts.
- **Program size:** the largest program image is 11,844 B, the MLP residual
  phase.
- **DRAM/DMA:** zero.
- **Useful work:** 1,135,351,680 source MACs, or 301.4 per cycle.
- **Nominal utilization:** MXU0 29.11%, MXU1 0.32%.

## Device activation versus TorchAO

The MLP consumes the device post-norm output, not TorchAO's.

| Mismatch | Count |
| --- | ---: |
| BF16 words differing from the MLP fixture activation | 70,429 of 108,480 |
| FP8 bytes differing | 6,544 |

Error versus FP32 TorchAO:

| Tensor | MAE | Max abs |
| --- | ---: | ---: |
| Post-norm | 0.00033 | 0.025 |
| MLP down | 0.0589 | 4.97 |
| Layer output | 0.375 | 36.9 |

For comparison, the standalone MLP with the TorchAO activation has a down
MAE of 0.0556.

The layer output reaches magnitudes of up to 2,165. At those magnitudes the
BF16 representation alone has an MAE of 0.084 against FP32. Most of the
remaining layer-output error comes from the truncating BF16 residual adds
and the MLP down error. The latter is under separate investigation by the
SmolLM2 MLP work.

## Package

The package is `.tmp/lm-layer-board-package-a1`, 615 MB.

| File | SHA |
| --- | --- |
| [Manifest](package-manifest.json) | `07d51150…` |
| run-001 | `93a5e1cb…` |
| run-002 | `7317fd45…` |
| run-569 | `8889d250…` |

The byte-level stub passed every scenario:

- pass with prefix 1, prefix 2 and the full 569 phases
- wrong_misa
- timeout
- output_corrupt
- stage_partial
- vm_restore_failure
- im_restore_failure
