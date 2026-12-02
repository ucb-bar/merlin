# π₀.₅ expert layer 0: seven checkpoint-backed projection measurements

The seven generated GEMM regions for one π₀.₅ expert decoder layer have each
run at their full source shape on pinned `npu_model` `47b8599`, with
`numerics="rtl"` and the VCS-calibrated `CurveMemoryBackend` curve
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
Each region uses its public `pi05_base` checkpoint weight and the **source
PyTorch layer's** activation on one reproducible seeded hidden state,
condition, prefix KV, and mask. These are independent projection runs. Device
outputs are not fed into downstream projections, and no full layer executes.

| Projection | Generated region | M×N×K | Warm model cycles | Load A/W, MiB each | Store, KiB | Useful MXU0 peak | DRAM bound / cycles | Format-only RMS / source RMS | Device RMS / source RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q | 041 | 50×2048×1024 | 7,421,518 | 4 | 256 | 1.380% | 78.919% | 0.660% | 3.860% |
| K | 050 | 50×256×1024 | 927,758 | 0.5 | 32 | 1.380% | 78.911% | 1.060% | 3.154% |
| V | 059 | 50×256×1024 | 927,758 | 0.5 | 32 | 1.380% | 78.911% | 0.546% | 3.815% |
| O | 133 | 50×1024×2048 | 7,327,566 | 4 | 128 | 1.397% | 78.719% | 3.667% | 5.830% |
| gate | 160 | 50×4096×1024 | 14,842,958 | 8 | 512 | 1.380% | 78.919% | 3.099% | 4.606% |
| up | 167 | 50×4096×1024 | 14,842,958 | 8 | 512 | 1.380% | 78.919% | 3.472% | 4.943% |
| down | 174 | 50×1024×4096 | 14,561,102 | 8 | 128 | 1.406% | 78.618% | 1.491% | 4.571% |

Cycles and DMA bytes are from the actual decoded generated program running on
the device model, not a static launch estimate. `Useful MXU0 peak` is source
FLOPs divided by observed cycles and the model's MXU0 peak; it includes memory
and scheduling costs. The large physical DMA totals reflect tile reloading and
are not the logical checkpoint tensor sizes. The model marks DRAM as the
resource bound in all seven runs. The two runs for each projection produce
byte-identical output. K and V used two warm samples; the others used a cold
sample followed by a warm sample. The cold-to-warm difference is 27 model
cycles and all seven pass the receipt repeatability criterion.

The format-only comparison applies pinned RTL FP8 pack/unpack and then ideal
float matrix multiplication. The device comparison decodes every BF16 output
and applies the pinned E8M0 scale offline. Each independent verifier checks
the source, operand, program, output, memory, and cycle receipts and five
selected cells against the pinned RTL FMA arithmetic mirror. No RTL simulator
ran these seven programs. The per-projection errors do not predict the
composed layer's error because downstream operators still consume source
activations, not device outputs. This seeded input is not deployment
calibration.

The [seven-projection source fixture](evidence/pi05-expert-projection-source-v1.json)
pins each activation and source output. The [meeting package](README.md)
contains `pi05_expert_real_projections.csv`, figure
`25_pi05_expert_real_projections`, all seven operand manifests, measured
receipts, independent checks, exact packed input bytes, output bytes, and
generated program bytes. The original K/V/O/gate/up/down receipts had a
descriptive `operand_kind` label inherited from the Q profiler. Their raw
receipts are retained. The normalized copies change only that label, record
the raw receipt hash, and are independently reverified; measured fields and
binary outputs are unchanged. The profiler now emits the correct label.

The next source-equivalent gate is to run the generated attention and MLP
regions in graph order using each previous device output, qualify their
numeric boundaries, and compare the layer output with the pinned PyTorch
layer. Host dispatch, RTL timing, and board timing remain separate.
