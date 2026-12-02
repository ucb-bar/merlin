# Real π₀.₅ expert attention-score GEMMs

The selected one-expert-layer semantic application emits region 113 as one
`50 × 1018 × 256` Q·Kᵀ GEMM per GQA query head. Its eight heads share the same
prefix-extended K tensor and vary Q. This experiment runs **each score GEMM
alone**. The source attention layer, intervening score scale, softmax, value
product, and output projection are not composed in these model runs.

## Source and numeric contract

`prepare_pi05_attention_score_operands.py` rebuilds Q and K from the pinned
public π₀.₅ expert checkpoint source fixture, applies the source RoPE, and
extends K with the source prefix cache. Its FP32 `(Q·Kᵀ)/16` output matches all
407,200 captured source score cells byte for byte. It encodes Q and K with the
finite-normal E4M3 policy selected by region 113. E8M0 codes are **127 for both
operands**, a scale-one diagnostic rather than a calibrated model contract.
The generated region-113 C encoders were compiled and produced identical E4M3
bytes on all eight source Q/K operands. Every head's K bytes have the same
SHA-256 hash, consistent with grouped query attention.

The program is `c8b4335faa238cf58deef6f390a50974c64310e1663c3e588ae558c26ab45f9d`.
Its BF16 output is read back in the compiler's physical pair-half tile layout.
The independent verifier checks the full output bytes, source and format-only
error metrics, exact repeated output, all launch and DMA totals, and four RTL
FMA arithmetic mirrors per head. These checks establish a device-model score
GEMM result under this diagnostic quantization. They do not establish model
accuracy or a composed attention result.

## Measured model result

The runs use `npu_model` at `47b8599` with `numerics="rtl"`, a 64 MiB device I/O
window, and the VCS-calibrated `CurveMemoryBackend` curve SHA-256
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
Each head was run twice on its real source-derived operands. Both repetitions
produced identical BF16 output bytes. The first run took **998,249 model cycles**
and the second **998,222** for every head. The 27-cycle relative spread is
`2.705e-5`, so the profiler's strict `1e-5` repeatability criterion **fails**.
This small scheduling difference must remain visible in any latency claim.

Each head loads 1,048,576 DMA bytes and stores 131,072 DMA bytes. The selected
program achieves about **1.27% of the stated MXU0 useful-FLOP peak**. Its
resource-bound estimate is about **80% of measured cycles from DRAM**, under
the pinned curve. The logical E4M3 input bytes are 273,408, so the measured
load traffic is about 3.84 times the logical input size because the selected
schedule rereads tiles. Summing the first samples across eight *independent*
runs gives 7,985,992 model cycles; this is **not** a measured batched attention
or layer latency.

| Head | Source score RMS, before /16 | Device/source RMS error | E4M3-only/source RMS error | Device/source relative RMS |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 63.202 | 1.943 | 1.705 | 3.07% |
| 1 | 55.904 | 2.021 | 1.777 | 3.62% |
| 2 | 55.440 | 2.011 | 1.776 | 3.63% |
| 3 | 64.988 | 1.839 | 1.567 | 2.83% |
| 4 | 39.743 | 1.560 | 1.398 | 3.93% |
| 5 | 75.867 | 2.563 | 2.262 | 3.38% |
| 6 | 47.046 | 1.436 | 1.272 | 3.05% |
| 7 | 60.878 | 1.776 | 1.509 | 2.92% |

The eight-head mean relative RMS error is 3.30%. The format-only column
isolates E4M3 input quantization; the remaining difference includes the
model's ordered BF16 accumulation. Error components are correlated, so their
RMS values must not be added. The meeting package figure
`29_pi05_real_attention_score_heads` and
`pi05_real_attention_score_heads.csv` retain both cycle samples, utilization,
DMA bytes, and per-head errors. The package embeds the source-bound operand
bytes, program, generated C, raw model outputs, and independent verifications.

## Stagewise continuation

[The staged score-to-softmax diagnostic](STAGEWISE_ATTENTION_SCORE_SOFTMAX.md)
now passes these measured region-113 outputs through a measured full-shape
region-116 score scale and generated-C-prepared balanced region-117 softmax.
It exposes a larger probability error from the score input than from softmax
arithmetic alone. The value product, output projection, residual path, and
complete layer remain unmeasured. The E8M0 scale-one input contract still
needs a separately qualified scale policy before a source-equivalent model
claim.
