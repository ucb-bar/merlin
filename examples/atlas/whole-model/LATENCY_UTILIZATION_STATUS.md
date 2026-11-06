# Gemma and π₀.₅: all-layer latency and utilization status

The [ledger builder](build_latency_utilization_ledger.py) enumerates every
operation and operand edge in the pinned observed FX exports. It retains
π₀.₅'s concrete module path, so 27 vision, 18 language, and 18 action-expert
layers are individually identifiable; Gemma's 26 decoder layers are tracked
separately for prefill and decode. The workload is 128-token Gemma prefill,
32 decode steps, one π₀.₅ prefix, and 10 denoise steps.

| Graph | Named layers | FX calls | Input/output operand edges | Full-layer latency | Full-layer utilization |
| --- | ---: | ---: | ---: | --- | --- |
| Gemma prefill | 26 | 2,791 | 6,182 | Unmeasured | Unmeasured |
| Gemma decode | 26 | 3,032 | 6,876 | Unmeasured | Unmeasured |
| π₀.₅ prefix | 45 (27 vision + 18 language) | 3,498 | 9,105 | Unmeasured | Unmeasured |
| π₀.₅ denoise step | 18 expert | 1,926 | 4,798 | Unmeasured | Unmeasured |

The generated `ledger.json` has one row per FX call, with all source input
and output shapes, dtypes, logical tensor extents, geometry, phase and concrete
layer. `operands.csv` has one row per input/output edge, including a semantic
role where the export establishes one (`activation`, `weight`, `query`, `key`,
`value`, `image`, `bias`, and so on). Device dtype, E8M0 scale, actual DRAM
bytes, and residency remain blank until a source-equivalent Atlas run provides
them. `layers.md` rolls calls up by numbered layer. Source logical extents
double-count views and reused weights; they must never be read as device
traffic or chip utilization.

Five pinned `npu_model` measurements cover one streamed GEMM body each. Their
useful MXU0 peak fraction is `2×M×N×K / (body cycles × 2048 FLOP/cycle)`;
the denominator comes from one 32×32×32 MXU0 contraction per 32 model cycles
in the pinned default hardware configuration. The matching compiler binaries
were checked to use MXU0 only. The fraction includes the body's DMA and
control overhead and is **not** utilization of the full source operator or
layer.
All five were rerun with explicit receipts for `numerics="rtl"` and the
VCS-calibrated `CurveMemoryBackend`, SHA-256
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
The [model/RTL timing route](NPU_MODEL_RTL_ROUTE.md) describes that memory
calibration and the existing QEMU host bridge. The ledger builder rejects
body profiles without this pinned memory contract.

| Source shape M,N,K | Timed body M,N,K | npu_model cycles/body | Useful MXU0 peak fraction |
| --- | --- | ---: | ---: |
| Gemma prefill `(128,9216,2304)` | `(64,32,2304)` | 257,321 | 1.79% |
| Gemma decode `(1,9216,2304)` | `(1,64,2304)` | 257,295 | 0.06% |
| π₀.₅ expert `(50,4096,1024)` | `(50,160,1024)` | 579,907 | 1.38% |
| π₀.₅ vision `(256,1152,1152)` | `(128,64,1152)` | 520,515 | 1.77% |
| π₀.₅ action projection `(1,3072,1024)` | `(1,192,1024)` | 347,935 | 0.06% |

Two diagnostic projections have now been measured at their **complete source
shapes** on one persistent pinned `npu_model.Core` per shape. Each sample
executes every planned tile and device DMA transfer; these cycle totals are
observed, not a body-cycle extrapolation. The second sample follows the first
on the same Core. Both outputs, adjacent DRAM, launch order, DMA accounting,
and independent RTL fixture bytes pass the
[receipt verifier](verify_complete_projection_receipt.py). The operands are
admitted synthetic E4M3 values with effective scale one; quantization
accuracy on real model values is separate and unmeasured.

| Source projection M,N,K | Complete launches/sample | Model cycles: first / warm | Actual load + store bytes/sample | Useful MXU0 peak fraction (warm) | Resource-bound cycles / measured cycles (warm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Gemma decode gate](evidence/gemma-decode-complete-v4.json) `(1,9216,2304)` | 144 | 37,046,619 / **37,046,592** | 42,467,328 + 589,824 | 0.0560% | 29,148,768 / 37,046,592 = 78.68% |
| [π₀.₅ expert gate](evidence/pi05-expert-complete-v4.json) `(50,4096,1024)` | 26 | 15,076,907 / **15,076,880** | 17,039,360 + 532,480 | 1.3584% | 11,896,430 / 15,076,880 = 78.91% |

The [measured M/N/K sweep](MEASURED_SHAPE_SWEEP.md) adds seven one-axis
variants around the π₀.₅ anchor. The [attention-score probes](ATTENTION_SCORE_PROBES.md)
add two Q·Kᵀ-only bodies. Neither set fills a source-equivalent layer latency
or utilization field in the ledger.

The [seven π₀.₅ expert projection receipts](REAL_EXPERT_PROJECTIONS.md) now
measure Q/K/V/O and gate/up/down at complete source shapes with public
checkpoint weights and seeded source-layer activations. Warm cycles span
927,758–14,842,958; useful MXU0 peak fractions are 1.380–1.406%, with
physical DMA and numerical error retained per operand. The
[selected-scale projection report](evidence/pi05_selected_projections.md)
reruns those seven projections with the application's pinned E8M0 codes and
plots MXU0, MXU1, VPU, and DMA busy time separately from useful throughput.
The older receipts remain as the original scale baseline. The
[compiled real-value softmax region](REAL_EXPERT_SOFTMAX.md) takes 7,073,477
model cycles on 400 source-derived rows, with 5,724,160 B loaded and
3,407,872 B stored. Its output rows sum to 1.015–1.072 rather than the
source's approximately 1.0. The projections use source activations
independently and the softmax result has not propagated downstream. These
operator measurements do not fill any full-layer latency or utilization cell.

The resource bound sums the largest schedule-independent charge of each
serialized panel; DRAM is that charge on every panel. Its denominator is the
reported complete-shape model cycles. The
[complete-profile comparison](COMPLETE_PROJECTION_PROFILE.md) reports useful
FLOPs/cycle, actual DMA throughput, cold setup, warm execution, and exact
reproduction commands.

These are modeled cycles; they exclude host dispatch and are not RTL or board
measurements. The body may cover only part of M or N, so multiplying its cycles
by a launch count would invent a full-layer latency and ignore reuse,
transfers, and overlap. The compiler currently accepts diagnostic GEMM and
attention matrix bodies, but complete attention and π₀.₅ patch convolution
are not source-equivalent executable layers. All 122 layer/phase ledger rows
therefore retain null latency and utilization fields.

To populate them, run each composed layer with the exact operands and pinned
binary; record model and RTL cycles, resource activity and a speed-of-light
bound, actual bytes by operand, and host/transfer time. Define resource
utilization as `resource-bound cycles / measured cycles` and report MXU useful
FLOPs/peak separately. The [measurement plan](BRINGUP_MEASUREMENTS.md)
prioritizes model-weighted critical paths and shape/scale ablations.
