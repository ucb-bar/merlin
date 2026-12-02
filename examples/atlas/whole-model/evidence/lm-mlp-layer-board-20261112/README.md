# SmolLM2 (VLM text) layer-0 MLP: 444-phase no-DRAM board package

Source: `vlm_with_expert.vlm.model.text_model.layers.0.mlp`, prefix program,
M113 (4 M32 blocks), gate/up 960->2560, SiLU x up, down 2560->960, true
302-site TorchAO chain (quantization `d7d39a3e...`). Codes (activation,
weight): gate [120,121], up [120,120], down [122,120].

- `model-receipt.json`: two-seed (317/719) exact full-VMEM npu_model replay;
  2,614,861 summed DBG1 cycles, 404,527 C01, max IMEM 7,724 B,
  29,429,760 B interphase FP8 weight uploads, MXU0 nominal fraction 31.1%.
- `package-manifest.json`, `workload.json`: guarded board package
  (`.tmp/claude-lm-mlp/lm-mlp-layer-board-package-a1`, not committed).
- `down-error-decomposition-{lm,expert}.json`: output of
  `diagnose_quantized_chain_mlp_down_error.py` on this fixture and on the
  expert MLP fixture (`fixtures/quantized_chain_mlp_layer0`).

## Down-projection error vs TorchAO: inherent BF16 accumulation, no lowering bug

The receipt's down MAE (0.0556) is 6.6x the expert's (0.0084), but the LM
down output is 5.6x larger (mean |ref| 0.812 vs 0.145). Relative error is
the same: rel L2 6.17% (LM) vs 5.96% (expert). Device values below are
the ordered-FMA oracle + RtlNumerics, which the replay proved exact.

| step | LM rel L2 | LM MAE | expert rel L2 |
|---|---|---|---|
| (a) gate, BF16 ordered K960 accumulation | 3.82% | 0.0140 | 3.00% |
| (a) up | 3.80% | 0.0096 | 3.22% |
| (a) product (SiLU x up) | 4.94% | 0.0028 | 4.52% |
| (a) same, FP32 SiLU of device gate/up | 4.91% | 0.0028 | 4.52% |
| (d1) down, FP32 dot of device FP8 input (upstream only) | 3.62% | 0.0411 | 4.16% |
| (d2) down, BF16 ordered K2560 dot of TorchAO FP8 input (accumulation only) | 4.82% | 0.0339 | 4.27% |
| (d3) device end to end | 6.17% | 0.0556 | 5.96% |

- (b) Pack at code 122: no saturation (max |product| 11.75, scaled 376 <
  448; 0 values at 448; 0.005% scaled > 224). 2.06% of nonzero products
  flush to zero (TorchAO: 2.02%). The TorchAO calibration rule
  reproduces code 122 for this input, so the plan's code is right. The FP8
  quantization of the product itself costs 2.89% rel L2 (expert 2.62%).
- (c) TorchAO's `atlas_fp8pack_tensor` applied to the device BF16 product
  is byte-identical to the device RTL pack, and it reproduces the
  fixture's `down_input_fp8` from `product_fp32`. Pack semantics (code,
  rounding, saturation, flush) match. 57.6% of bytes still differ
  (expert: 54.2%) only because the BF16 products differ upstream.
- (d) The FP32 recomputation from the captured FP8 operands equals TorchAO
  exactly (MAE 0). The 2^-12 output scale is exact: the BF16 multiply
  equals FP32 scaling of the raw dot. The largest error (4.57 on a -39.3
  output; |ref| max 83.8) comes entirely from the BF16 ordered accumulation
  (d2). The unscaled down dot reaches about 3.4e5, where the BF16 spacing
  is 2048.

The dominant term is BF16 ordered accumulation in the MXU0 down dot
(4.8%), with a similar upstream term from the BF16-accumulated gate/up
(3.6%). Both are inherent target precision, at the same relative level
as the expert MLP. Nothing in the generator or profiler was changed.
