# Staged π₀.₅ expert score-to-softmax result

This diagnostic passes **actual device-model output bytes** across three
selected programs from the one-expert-layer semantic application:

1. Region 113: eight separately run Q·Kᵀ GEMMs, each `M=50, N=1018, K=256`.
2. Region 116: one full `400 × 1018` BF16 score multiply by the source
   `1/16` constant.
3. Region 117: one full `400 × 1018` balanced BF16 masked softmax, after
   the generated C host admission and packing functions.

The score GEMMs use source Q/K projections with source RoPE and prefix K.
Their model BF16 outputs are assembled in source head order and widened
exactly to F32 for the generated region-116 input conversion. The scale
constant bytes come from `op180r0` in the emitted semantic request; every
cell is F32 `0.0625`. Region 116's generated C encodes and packs both inputs.
The full model output matches an independent BF16 multiplication of all
407,200 cells, and two cold runs agree in bytes and cycles. Region 117's
generated C then packs those measured scaled scores and the original source
mask. Its independently checked output scatter and two cold model runs agree.

These are **separate model invocations with values passed between them**. No
host ISA executes the chain, and the Q/K projection device results are not
propagated into region 113. The value product, output projection, and
residual path are absent. The result therefore has neither composed attention
timing nor complete-layer timing.

## Timing and memory

All runs use `npu_model` `47b8599`, `numerics="rtl"`, 64 MiB I/O, and the
VCS-calibrated `CurveMemoryBackend` curve SHA-256
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
Cycles are model cycles, not RTL or board cycles.

| Selected program | Measured extent | Repeated model cycles | DMA load / store |
| --- | --- | ---: | ---: |
| Q·Kᵀ region 113 | one query head | 998,249 / 998,222 | 1,048,576 / 131,072 bytes |
| Score scale region 116 | all eight heads | 1,954,419 / 1,954,419 | 1,703,936 / 851,968 bytes |
| Balanced softmax region 117 | all eight heads | 7,352,276 / 7,352,276 | 5,724,160 / 3,807,232 bytes |

Region 113's 27-cycle spread fails its strict `1e-5` relative repeatability
criterion; its output bytes are identical. The programs have different
extents and were run separately, so their cycle counts should not be summed
and presented as application latency. No RTL timing has been measured.

## Numerical effect

Region 116's measured scaled scores differ from the source F32 scores by
**0.120036 RMS**, with maximum absolute error **1.254673**. Running an F32
softmax directly on these scaled scores predicts **0.001327663 RMS**
probability error versus the original source. The measured balanced softmax
output has **0.001322124 RMS** and maximum **0.149200** probability error
versus the original source. On the same measured scores, the softmax program
itself differs from F32 softmax by **0.000100611 RMS**.

For comparison, the balanced softmax program given the **original source
scores** had **0.000148905 RMS** probability error. The staged score path's
error is about **8.9 times** that source-score baseline. The score GEMM input
quantization and ordered BF16 accumulation are therefore the larger observed
numerical issue in this diagnostic. The component RMS errors are correlated
and should not be added.

The worst probability cell is `[batch 0, head 5, query 8, key 899]`:
the source probability is `0.3429873`, and the measured staged output is
`0.4921875`. Its source scaled score is `10.564868`; the measured score is
`11.125`. The measured probability row sums range from `0.997770` to
`1.020885`, with none above `1.05`. Row normalization alone would not reveal
the larger source-distribution error.

The meeting package figure `30_pi05_staged_attention_score_softmax` and
`pi05_staged_attention_score_softmax.csv` show the per-head source probability
error and the three separately measured program costs. The embedded receipts
bind all operand, source constant, generated C, program, output, and verifier
bytes by SHA-256.

## Next critical step

Qualify a source-equivalent E8M0 scale policy for Q/K and propagate **device
projection outputs** into the score GEMM. Then execute the probability-times-V
product on the measured probabilities. Even that would leave the output
projection and residual/normalization path before a complete expert layer.
