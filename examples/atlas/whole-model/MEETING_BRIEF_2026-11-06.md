# Atlas Gemma 2 2B and π₀.₅ bringup: meeting brief

## Meeting update: selected-scale measurements and current lowering

The latest π₀.₅ expert diagnostic has 201 retained semantic nodes that lower to
149 regions (101 host C, 12 MXU0, 36 VPU). Source preparation removes 21
identity gathers and folds 9 weight transposes; 96 byte-preserving host layout
regions remain. The [current region flow](evidence/pi05_selected_region_flow.png)
and [149-row lowering audit](evidence/pi05-selected-lowering-audit.csv) pin
these counts. Earlier 231-node/179-region figures below describe the prior
snapshot.

The [seven selected-scale projection measurements](evidence/pi05_selected_projections.md)
use real π₀.₅ checkpoint weights and source activations at full Q/K/V/O and
gate/up/down shapes. They record complete program cycles, physical DMA bytes,
MXU0/MXU1/VPU/DMA busy cycles, useful MXU0 throughput, and the modeled DRAM
lower bound. The [30-point shape sweep](../../../out/artifacts/presentation/atlas/v1/presentation_atlas_v1_20261106T172928Z_4d9453d/INDEX.md)
reports synthetic program cycles; 19 points also record useful MXU0 throughput,
but none records per-unit busy counters. No complete Gemma or π₀.₅ layer has
been timed.


Evidence snapshot prepared 2026-11-05 and updated 2026-11-06 Pacific time. The selected workload is
128-token Gemma prefill plus 32 decode steps, and one π₀.₅ prefix plus ten
denoise steps. The source contract is SHA-256
`2988fd3b394baeebefc36b630f464543043483561e7d3c15f6daf22dffcea53d`.
The [package generator](build_meeting_package.py) validates the contract and
writes PNG/SVG plots, `shape_demand.csv`, `layers.csv`, `operations.csv`,
`operands.csv`, a 43-row family/phase `coverage_matrix.csv`, measurement
tables, and a manifest of input and output hashes.

## What we can say in the meeting

- The chosen graphs have **11,247 observed FX calls**, **26,961 input/output
  operand edges**, and **122 layer/phase ledger rows**. The grouped shape
  demand contains 89 family/phase rows. These are structural counts for the
  specified workload, not measured Atlas work.
- Of those observed FX calls, **1,324/11,247 (11.8%)** have a compiled
  **diagnostic matrix body** recorded in the ledger: 1,148 GEMMs and 88 each
  of the score and value attention matmuls. The other 9,920 have no same-shape
  body verdict recorded, and three patch convolutions refuse. This is not a
  fraction of source operators, layers, or model FLOPs executed on Atlas.
- Those compiled body shapes account for **5.840/5.865 TFLOPs (99.56%)** of
  the selected workload's *known source arithmetic*, weighted by phase
  repetitions. The [phase table](build_meeting_package.py) emits the exact
  integers as `diagnostic_flop_coverage.csv`. This is geometric compiler
  coverage only: elementwise calls without a FLOP formula are excluded, and
  **0/122 source-equivalent layer/phase rows** have measured Atlas latency.
- All **29 source-derived GEMM geometries** and **10 observed Q·Kᵀ score
  geometries** compile as diagnostic matrix bodies. The 33 GEMM and 28
  attention-score one-axis ablation cases also compile. A score body omits
  softmax, masks, softcap, value product, quantization, and host dispatch.
- The staged π₀.₅ expert attention probe now passes measured Q·Kᵀ outputs
  through separately measured score scaling and balanced softmax, then into
  **eight measured P·V GEMMs**. Each P·V head takes 927,785 first-sample
  model cycles, loads 1,048,576 bytes, and stores 32,768 bytes. The mean
  per-head RMS error against source P·V is 0.06172. Source P·V reconstructs
  the captured output-projection input byte for byte. The path still uses
  source Q/K/V projections and Python staging between device runs, so it
  adds **zero complete attention or layer timings**.
- The selected scale-one E4M3 probability conversion leaves only **1.05%**
  of P codes nonzero on average. A hypothetical +8 probability shift reduces
  format-only P·V mean RMS error from **0.06171 to 0.04027**, while measured
  upstream probability error with F32 V is **0.03863**. The shifted contract
  has not been compiled or run on the device.
- The eight measured P·V outputs also feed a separately measured π₀.₅ O
  projection. Its selected `[50,1024,2048]` program takes **7,327,593** and
  **7,327,566** model cycles on repeated runs, with identical output bytes;
  staged output RMS error against the source O projection is **0.12088**.
  Source Q/K/V inputs and Python staging remain, so this is **not** a composed
  attention or layer latency. A format-only audit of all seven selected
  projection regions finds their scale-zero E4M3 errors **4.09–9.75×** the
  isolated scaled format errors on the same captured source tensors. A
  separate format-only sweep finds **+3/+11** is a plausible global pair for
  these seven projections on this input: the largest error is **3.81%** of
  source output RMS. A +3/+11 diagnostic application has now compiled all
  48 device segments, and its generated C input conversion matches the
  captured Q and down projection operands. The Q matrix body takes
  **7,421,545/7,421,518** model cycles with identical output bytes, and
  its actual source error is **0.11580 RMS** versus **0.03826 RMS**
  format-only. A separately hand-scheduled MXU1 Q program on the **same
  E4M3 bytes** yields **0.04093 RMS** source error and 7,410,048 model cycles;
  all 128 output tiles and 640 sampled arithmetic cells pass an independent
  check. The compiled down matrix body takes **14,561,129/14,561,102**
  model cycles and has **0.16060 RMS** source error versus **0.05737 RMS**
  format-only. Both MXU0 outputs repeat byte for byte. Semantic compilation
  has not selected MXU1 for Q, and no complete layer has run. The isolated
  RTL `FP8Pack` operands also contain **2,085 exponent-15 E4M3 codes** rejected
  by the selected application's finite-normal input policy; their model
  receipts are diagnostic for their own bytes, not interchangeable with the
  selected application. A consistent precision policy still needs device
  output for the remaining regions and representative-input qualification,
  including attention inputs.
- Propagating the **separately measured, explicitly scaled Q/K/V projection
  outputs** through source F32 rotary, mask, softmax, P·V, and O math gives
  **0.03364 O-output RMS error** on this seeded expert input (8.70% of source
  O RMS). The source reconstruction matches captured score, P·V, and O bytes.
  Q-only, K-only, and V-only substitutions yield O errors of 0.04423,
  0.01326, and 0.00318 respectively. Substituting the separately measured
  hand-scheduled **MXU1 Q** output on identical packed Q operands lowers the
  Q+K+V offline O error to **0.01767 RMS**; MXU1 Q takes **7,410,048** model
  cycles versus **7,421,545** for the native MXU0 Q program. This is an
  offline numerical factor analysis; downstream device programs have **not**
  run on those measured projection outputs, their scale contract differs
  from the selected application, and semantic compilation has not chosen
  MXU1 for Q.
- Two full-shape **diagnostic projections** ran on pinned `npu_model` with
  synthetic admitted E4M3 inputs: Gemma decode gate `(1,9216,2304)` takes
  **37,046,592 warm model cycles** across 144 launches; π₀.₅ expert gate
  `(50,4096,1024)` takes **15,076,880 warm model cycles** across 26 launches.
  Their respective useful MXU0 peak fractions are **0.0560%** and **1.3584%**;
  DRAM is the resource bound on every serialized panel. The resource-bound
  fractions are **78.68%** and **78.91%**. These values exclude host execution
  and are not RTL or board cycles.
- The Gemma projection's modeled DMA splits into **21,233,664 activation-load
  bytes**, **21,233,664 weight-load bytes**, and **589,824 output-store bytes**.
  The π₀.₅ projection splits into **8,519,680**, **8,519,680**, and **532,480**
  bytes in the same order. These include repeated panel transfers and are
  distinct from the source operand sizes in `operands.csv`.
- Separate **Q·Kᵀ score-body** probes passed at **78,035 model cycles** for
  Gemma decode `(1,160,256)` and **998,300 model cycles** for the π₀.₅
  expert `(50,1018,256)`. The latter transferred 1,048,576 load and 131,072
  store bytes. The [score-probe notes](ATTENTION_SCORE_PROBES.md) state what
  these omit; neither is a complete attention measurement.
- A measured Q·Kᵀ body shape sweep now checks M, N, and K near the Gemma
  decode and π₀.₅ expert anchors, plus K near a π₀.₅ vision anchor. The
  Gemma M=32→33 boundary doubles body cycles from **78,035 to 156,067**;
  its N=160→161 boundary raises them to **93,631**. The π₀.₅ expert
  M=50→65 boundary raises body cycles from **998,300 to 1,497,430**;
  N=1024→1025 raises them to **1,060,688**. These are synthetic score
  matrix bodies, not full attention or layer latency.
- The measured π₀.₅ expert-gate M sweep exposes a sharp fit boundary:
  **M=50 and 64 both take 15,076,880 cycles**, while **M=65 takes
  22,267,744 cycles**. The compiler's fitted N body falls from 160 to 128,
  increasing complete-shape launches from 26 to 32. The
  [M/N/K sweep](MEASURED_SHAPE_SWEEP.md) separates this plan change from
  source-layer performance. K=1024→1025 adds a physical reduction tile and
  raises cycles **3.05%** with the launch count still 26.
- π₀.₅'s three SigLIP patch convolutions have source geometry
  `(1,3,224,224) → (1,1152,16,16)` with 14×14 nonoverlapping patches.
  Flattening gives a `(256,1152,588)` matrix body; a seeded FP32
  `conv2d` versus `unfold → GEMM + bias` probe differs by at most
  **2.86×10⁻⁶** in absolute output. All **13** selected matrix-body factor
  cases compile. The source anchor plans **12 device launches**; a valid
  238-pixel image factor plans 16. This omits patch reordering, bias,
  quantization, and complete convolution timing.
- The complete `(256,1152,588)` patch **matrix body** also ran with admitted
  synthetic E4M3 operands: **10,088,028 `npu_model` cycles** over 12 launches,
  **11,206,656 load bytes**, and **589,824 store bytes**, with exact repeated
  samples and an independent scalar-output verifier. Its useful MXU0 peak
  fraction is **1.679%** and its DRAM resource lower-bound fraction is
  **79.17%**. These are not complete convolution or RTL cycles.
- Three valid one-axis patch matrix geometries also have complete synthetic
  model receipts and independent checks. M=289, N=1,280, and K=784 take
  **14,011,600**, **11,769,366**, and **13,140,504** model cycles,
  respectively, versus **10,088,028** at the source shape. M=289 increases
  launches from 12 to 16 and cycles by **38.89%**. The
  [matrix-body analysis](PATCH_CONV_MATRIX_DIAGNOSTIC.md) separates this
  tiling effect from a complete convolution result.
- One first `(128,192,588)` panel ran with real π₀.₅ checkpoint patch weights
  and a public camera image, using pinned E8M0 scale codes 119 and 117. Both
  model samples take **840,669 cycles**. After offline scale and bias, the
  output has **0.0873 RMS** and **1.456 maximum absolute error** against the
  source FP32 convolution on that panel. The ideal FP8 matrix layout matches
  format-only convolution to `2.4e-7`; sampled model output lanes match the
  pinned RTL fused MAC bit for bit. On 65 selected lanes, MXU0's scaled RMS
  error rises sharply with K, while simulated MXU1 anchor accumulation at
  K=588 gives **0.00821 RMS**. That selected-lane calculation has no timing
  receipt; no scale or unit selection is yet qualified for the full layer.
- The **complete real** flattened patch matrix body now covers all 12 panels
  for that one camera and checkpoint weight. Two runs each take
  **10,088,028 model cycles**, **11,206,656 load bytes**, and **589,824 store
  bytes**. Its full output has **0.05169 RMS** error versus source FP32
  convolution after offline scale and bias, against **0.01650 RMS** for ideal
  FP8 matrix arithmetic. Panel RMS ranges from **0.03091 to 0.08732**. An
  independent verifier checks the full output hashes, panel order, memory
  guards, and eight RTL MAC samples. It remains a matrix-body measurement:
  image-to-patch conversion, scale selection, bias execution, and the vision
  encoder are not in its device timing. The one-camera E8M0 one-step sweep
  raises first-panel RMS to **0.13247** when the activation scale code drops
  from 119 to 118; the other tested one-step changes remain near 0.08732.
- On the first **real 32×32 patch output tile**, a hand-scheduled MXU1
  continuation and a native MXU0 diagnostic consume identical physical E4M3
  bytes and each transfer 19,456 activation, 19,456 weight, and 2,048 output
  bytes. Repeated pinned-model runs take **35,018** and **35,063** cycles,
  respectively. RMS error versus source FP32 after offline scale and bias is
  **0.02098** on MXU1 versus **0.03726** on MXU0, a **43.69% reduction on this
  tile**. An independent verifier checks all 1,024 MXU1 BF16 output cells
  against the pinned RTL arithmetic mirror with zero mismatches. This is a
  one-tile diagnostic; the semantic compiler does not select MXU1 for the
  full patch body, and no RTL comparison was run. See the
  [paired analysis](PATCH_CONV_MATRIX_DIAGNOSTIC.md).
- A hand-scheduled MXU1 diagnostic now runs the **complete real patch matrix
  body**, 288 output tiles and 294,912 BF16 cells, for the same public image,
  checkpoint weight, E8M0 scales, and E4M3 bytes as the native MXU0 body.
  An independent audit verifies physical operand equality for all 288 tiles.
  After offline scale and bias, source-FP32 RMS error is **0.01727** versus
  **0.05169** for MXU0, a **66.59% reduction**; all 12 panels improve. MXU1's
  ideal-FP8 error is **0.00484 RMS**. Two runs each sum to **10,085,184
  model cycles**, with the same aggregate DMA as MXU0. MXU1 uses 288 fresh
  tile launches while the native MXU0 run uses 12 panels on a persistent
  core; the close cycle totals do not isolate a unit-speed difference. The
  [complete-body analysis](PATCH_CONV_MATRIX_DIAGNOSTIC.md) gives the replay
  and verification scope. This remains a matrix body, not a timed complete
  convolution or a selected semantic MXU1 lowering.
- The same pinned MXU1 program was then measured on the other two camera
  images from that public observation. All three use the same checkpoint
  weights and E8M0 codes **119/117**. Ideal FP8 RMS error versus source FP32
  is **0.01650/0.01681/0.01686** for high/left/right; measured MXU1
  matrix-body RMS is **0.01727/0.01759/0.01765**. Each camera has 288 tiles,
  two identical **10,085,184-cycle** runs, and an independent full-output
  check with 1,440 sampled cells matching the pinned RTL arithmetic mirror.
  This is one observation with three image operands, not representative
  calibration or a measured vision encoder. The package's
  `patch_camera_operand_variation.csv` records the exact operand and output
  hashes.
- A **checkpoint-backed π₀.₅ expert Q projection** now has a complete
  `(50,2048,1024)` device-model receipt. Its weight is from `pi05_base` and
  its activation is reconstructed from the pinned source layer's seeded
  hidden state and condition. Two runs take **7,421,545** and **7,421,518**
  model cycles and produce identical BF16 bytes. Each loads **4,194,304 B**
  of activation tiles and **4,194,304 B** of weight tiles, and stores
  **262,144 B**. Useful MXU0 peak fraction is **1.380%**; DRAM's resource
  bound is **78.918%** of the first run. Against the source FP32 Q output,
  E4M3 format-only RMS error is **0.01775** and the device-model RMS error
  after offline scale is **0.10378**. An independent checker verifies every
  output cell's decoded error and five selected RTL arithmetic MAC lanes.
  See the [receipt and plot analysis](REAL_EXPERT_Q_DIAGNOSTIC.md). This is
  one projection, not a complete layer, model accuracy or RTL timing.
- A hand-scheduled MXU1 diagnostic ran that **full real-weight Q projection**
  as 128 separate 32×32 tiles with the same physical E4M3 operands as native
  MXU0. Full source-output RMS error falls from **0.10378** to **0.02307**,
  a **77.77%** reduction, with **128/128 tiles** individually improving. The
  independent verifier checks the full output, all tile hashes, equal packed
  inputs, exact DMA totals, and **640 sampled RTL arithmetic cells**. Both
  routes load 4,194,304 B of activation tiles and 4,194,304 B of weight
  tiles and store 262,144 B. The MXU1 tile-cycle sum is **7,410,048** on
  each repeat; native MXU0 is **7,421,545** for one persistent program on
  its first run. The different launch schedules make those totals
  unsuitable as an isolated MXU unit-speed comparison. Merlin does not
  select this MXU1 path, and neither run is a complete layer or RTL timing.
- The same public checkpoint and seeded source-layer run now support **all
  seven expert-layer projection measurements**: Q/K/V/O and gate/up/down.
  Their generated programs ran at full source shapes on the pinned,
  calibrated device model. Warm model cycles span **927,758** for K/V through
  **14,842,958** for gate/up; useful MXU0 peak fractions span
  **1.380–1.406%**, and the model's DRAM resource bound accounts for
  **78.618–78.919%** of observed cycles. E4M3 format-only RMS error spans
  **0.546–3.667%** of source output RMS; measured device-output RMS error
  spans **3.154–5.830%**. Every projection has byte-identical repeated
  outputs and independent full-output, error, and hash checks plus five sampled
  RTL arithmetic cells. [The per-projection table](REAL_EXPERT_PROJECTIONS.md)
  and `pi05_expert_real_projections.csv` preserve dimensions, DMA, latency,
  utilization, and numerical error. These runs use source activations for
  every projection; they have not composed the seven device outputs into a
  layer and are not RTL cycle measurements.
- The generated `region_117` host softmax admission/packing functions accept
  all **407,200** source-derived score cells and the pinned finite mask,
  produce the expected BF16 score/keep bytes, and reject an invalid mask
  code, a fully excluded row, and a NaN score. The
  [receipt](evidence/pi05-expert-softmax-prepare-v3.json) binds the generated
  C and source fixtures. The compiled region then ran on the pinned device
  model with those source-derived bytes. Two cold runs match at **7,073,477**
  model cycles, **5,724,160 B** DMA load, **3,407,872 B** DMA store, and
  identical output. An [independent check](REAL_EXPERT_SOFTMAX.md) uses the
  generated C tile packers and scatter routine to verify all 407,200 output
  cells. Device probability rows sum to **1.015–1.072** versus about **1.0**
  in PyTorch; 47/400 exceed 1.05. This numerical drift is a critical
  source-equivalence issue. No composed layer or RTL timing was measured.
- **0/122 layer/phase rows** have a measured source-equivalent layer latency
  or utilization. Neither named model has an end-to-end Atlas latency or
  accuracy result. The observed π₀.₅ patch convolution is currently
  `unsupported_semantics`; the full Gemma application refuses an unqualified
  source-f32 attention `tanh` used in the soft-cap path; π₀.₅'s Meta export
  retains a floating `cumsum`/`func.call` admission issue.
- The package's `coverage_matrix.csv`
  separates planned workload calls and kernel-library status from diagnostic
  compiler bodies, measured synthetic bodies, source-equivalent operators,
  source-equivalent layers, and same-program RTL. All 43 demanded family/phase
  rows still have zero measured source-equivalent operators and layers.
- Focused composition probes now reach the target compiler with **one Gemma
  decoder layer** and **one π₀.₅ expert decoder layer**. The Gemma one-layer
  model emits Linalg with 181 importer-decomposed operations and zero opaque calls, then
  refuses `source_f32_tanh_unqualified` at operation `209r0_s0`, shape
  `[1,8,1,160]`. The isolated π₀.₅ expert layer emits Linalg with 163 prepared
  operations and zero opaque calls, then refuses
  `source_f32_reduce_max_unqualified` at `187r0`, shape `[1,8,50]` in its
  softmax path. Its importer reports 163 decomposed operations and zero opaque
  calls. These are **first refusal points**, not a list of every
  remaining issue. Both exports have Meta operands and random-init weights;
  neither produced an executable layer or numerical result.

The [blocker analysis](LAYER_COMPILATION_BLOCKERS.md) traces π₀.₅'s refusal
to a guarded **additive-mask softmax** pattern that the existing separate
masked and guarded recognizers do not admit together. It identifies the
Gemma soft-cap numerical contract that a tanh route must qualify.
The pinned π₀.₅ PyTorch mask uses finite `-2.3819763e38`, not `-inf`.
A [small source-pinned probe](evidence/pi05-mask-sentinel-probe-v1.json)
shows a fully excluded row producing uniform probabilities while the
negative-infinity guard stays false. This rules out silently substituting
Atlas's existing zero/negative-infinity masked-softmax policy.

## Why these measurements matter

The source-derived known arithmetic is approximately **0.673 TFLOPs** for
Gemma prefill, **0.168 TFLOPs** for all 32 Gemma decode steps, **4.635 TFLOPs**
for the π₀.₅ prefix, and **0.389 TFLOPs** for all ten denoise steps. This is
the arithmetic counted by the source plan; elementwise work without a FLOP
formula is absent. The π₀.₅ prefix is the dominant known-arithmetic phase of
this chosen workload. Its repeated 18-layer language MLP gate/up/down
projections at `M=968` are high-priority prefill measurements. Gemma decode
gate/up and π₀.₅ expert gate/up are high-frequency latency targets even though
their FLOP totals are smaller. Source logical tensor extents double-count
views and reused weights; they are **not** measured DRAM traffic.

The two projection receipts used `npu_model` revision `47b8599`,
`numerics="rtl"`, and the tuned `CurveMemoryBackend` whose
`ee290sim_vcs_probe.json` SHA-256 is
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
Output and surrounding memory bytes matched the independent receipt verifier.
The [verification summary](evidence/meeting-profile-verification-v1.json)
records ten independently checked complete-shape receipts and the separate
self-checked Gemma score body, with program hashes and receipt hashes.
The generated RTL fixture bytes have not been run through RTL. A real first
patch-panel fixture now pins the same program and model output bytes;
[its audit](evidence/pi05-patch-real-rtl-fixture-audit-v1.json) verifies the
95 input chunks and records the missing Verilator, Scala and submodule
dependencies. The current
operand-scale plots are format-only comparisons after E4M3 unpack: one seeded
action vector and one public camera image, with real π₀.₅ weights. They are
not a calibration set or model accuracy measurement.

| Timing source for these Gemma/π₀.₅ probes | Current status |
| --- | --- |
| `npu_model` device | Measured for the named diagnostic projections and score bodies with pinned memory and numeric mode |
| QEMU host + `npu_model` device | Actual RV64 host execution passed for the first diagnostic GEMM panel of each model; program words, staged input, output, DMA, and cold first-launch model cycles matched the direct profiles. No composed layer ran. |
| Spike host + Atlas delegate | No integrated delegate or measurement |
| Standalone RTL / FireSim / board | Fixtures prepared, **no Gemma/π₀.₅ timing result** |

## Figures

| Figure | What it answers | Evidence tier |
| --- | --- | --- |
| `01_workload_composition` | Where known arithmetic and repeated calls lie | Source-derived plan |
| `02_gemm_shape_distribution` | M/N and call-frequency spread; K in CSV | Source-derived plan |
| `03_attention_and_convolution_shapes` | Score lengths and the unsupported patch point | Source-derived plan |
| `04_gemm_ablation` | Launch-count discontinuities when M/N/K change | Diagnostic compiler |
| `05_attention_ablation` | Score-body launch boundaries | Diagnostic compiler |
| `06_operand_scale_sensitivity` | E8M0 exponent versus error and saturation | Format-only probe |
| `07_measured_projection_profiles` | Warm model cycles, actual DMA, bound and MXU fraction | Pinned `npu_model` |
| `08_operand_size_and_dtype` | Source operand edge distribution | Observed FX export |
| `09_compiler_and_layer_readiness` | Which evidence stages have been reached | Mixed; explicitly labeled |
| `10_gemm_axis_distribution` | Weighted source demand across GEMM M, N, and K | Source-derived plan |
| `11_attention_axis_distribution` | Query/key length, head depth, and KV groups | Source-derived plan |
| `12_measured_gemm_shape_sweep` | Warm model cycles, DMA, and MXU fraction across M/N/K variants | Pinned `npu_model`; synthetic projection |
| `13_measured_attention_score_shape_sweep` | Model cycles across measured score-body M/N/K variants | Pinned `npu_model`; synthetic Q·Kᵀ only |
| `14_patch_conv_matrix_factor_ablation` | Launch-plan changes across patch count, output channels, and flattened reduction | Diagnostic compiler; matrix body only |
| `15_patch_mac_precision_vs_k` | Accumulation error as real patch operand K grows; MXU1 arithmetic candidate | Pinned RTL arithmetic on selected lanes; only full-K MXU0 has compiled output |
| `16_patch_real_scale_sensitivity` | One-step E8M0 scale changes with real first-panel bytes | Pinned `npu_model`; one camera, one matrix panel |
| `17_measured_patch_matrix_shape_factors` | M/N/K sensitivity for complete flattened matrix bodies | Pinned `npu_model`; synthetic operands, no full convolution |
| `18_real_patch_panel_error` | Source and ideal-FP8 error across all 12 real patch matrix panels | Pinned `npu_model`; one camera and checkpoint weight |
| `19_real_patch_mxu_accumulation_comparison` | MXU0/MXU1 numerical error and model cycles on identical real input bytes | Pinned `npu_model`; one 32×32 output tile, no RTL run |
| `20_real_patch_mxu_full_matrix_error` | MXU0/MXU1 RMS error across every real patch matrix panel and the complete output | Pinned `npu_model`; same bytes, distinct launch schedules, no RTL run |
| `21_real_patch_camera_operand_variation` | Ideal FP8 and measured MXU1 matrix-body error for the three public camera inputs | Pinned `npu_model`; one observation, same patch weights and program, no RTL run |
| `22_pi05_expert_checkpoint_scale_sensitivity` | Relative RMS format error for each of seven real-weight expert projections across E8M0 activation/weight offsets | Pinned RTL FP8 pack/unpack; synthetic source activations and ideal float matrix multiplication, no Atlas run |
| `23_pi05_expert_q_real_device` | One real-checkpoint Q projection's measured model cycles, DMA, and numerical error | Pinned `npu_model`; source activation, no layer run |
| `24_pi05_expert_q_mxu1_tile_error` | Full Q source-error comparison across all 128 output tiles on equal packed inputs | Pinned `npu_model`; hand-scheduled MXU1 diagnostic |
| `25_pi05_expert_real_projections` | All seven real-weight projection model cycles, MXU0 useful fraction, and source error | Pinned `npu_model`; independent source activations, no layer run |
| `26_pi05_expert_real_softmax` | Source-derived expert softmax row sums and per-row source error | Pinned `npu_model`; generated host packing and device region, no layer run |
| `27_pi05_expert_softmax_denominator` | Exact denominator replay and reduction candidates | Model arithmetic replay; alternative reductions uncompiled |
| `28_pi05_balanced_softmax_device` | Two softmax policies on captured scores | Pinned `npu_model`; separate programs |
| `29_pi05_real_attention_score_heads` | Eight source-derived Q·Kᵀ head cycles and error | Pinned `npu_model`; separate heads |
| `30_pi05_staged_attention_score_softmax` | Error propagation through measured score, scale, and softmax | Pinned `npu_model`; Python staging, no composed attention |
| `31_pi05_staged_attention_value_product` | Measured P·V head timing, source error, and hypothetical probability-scale factor | Pinned `npu_model` selected scale; shifted scale format only |
| `32_pi05_application_projection_scales` | Scale-zero application versus isolated scaled format errors across seven expert projections | Generated C conversions and format-only matrix products; no device application run |
| `33_pi05_staged_attention_output_projection` | Measured O projection timing and staged source error | Pinned `npu_model`; source Q/K/V and Python staging, no composed attention |
| `34_pi05_measured_qkv_source_attention_propagation` | Q/K/V measured-output factor errors, including MXU1 Q, through source attention math | Pinned model projection outputs; downstream F32 PyTorch only |
| `35_pi05_global_projection_scale_candidates` | Global projection scale and isolated-code admission sweep | Six-pair E4M3 format-only sweep; +3/+11 separately compiled |
| `36_pi05_compiled_global_scale_model_error` | Captured Q/down +3/+11 format versus measured MXU0 error, with same-byte MXU1 Q | Two complete GEMM bodies and one hand-scheduled Q comparison; no full layer |

Each figure is generated as both SVG and PNG in the package's output directory;
its `INDEX.md` links to the files. The package also contains
`attention_score_probes.csv` for the Q·Kᵀ-only measurements and
`measured_shape_sweep.csv` with exact per-operand DMA and provenance, and
`measured_attention_score_sweep.csv` with the score-body variants, and
`patch_matrix_factor_sweep.csv` with the compiled convolution matrix-body
factors, and `patch_mac_prefix.csv` with the selected real-operand lanes. The
[full MXU comparison table](PATCH_CONV_MATRIX_DIAGNOSTIC.md) is emitted as
`patch_mxu_full_matrix.csv`, including launch counts, actual DMA, and
source/format error for each body. The
[host ISA diagnostic summary](evidence/host-isa-diagnostic-v1.json) records
the two QEMU first-panel runs.
The [π₀.₅ expert checkpoint source receipt](evidence/pi05-expert-checkpoint-source-v1.json)
records a pinned PyTorch layer-0 run with all 11 real public checkpoint
parameters, seven independent projection layout checks, and seeded synthetic
hidden state, conditioning, prefix KV, and mask. The output is finite and
hash-pinned. Atlas has not executed that composed layer, so this adds a source
reference without increasing the count of complete measured layers.
The same receipt includes a nine-choice E8M0 scale sweep for each Q/K/V/O and
gate/up/down projection. Baseline format-only RMS errors are 0.55%–3.67% of
their source projection RMS on seeded synthetic activations, and all seven
baseline choices have zero saturation candidates. The figure and CSV retain
every shifted scale, flush count, and error rather than treating this as
layer accuracy.
The compiler's [application C ABI](evidence/pi05-expert-application-c-v1.json)
matches an [18-input source fixture](evidence/pi05-expert-application-input-fixture-v1.json)
containing 96,792,288 bytes and a hashed source output. The fixture binaries
are task-local; no generated application or complete layer has run yet.
The [RV64 object probe](evidence/pi05-expert-rv64-object-v1.json) compiled the
generated C for LP64D; `cosf`, `sinf`, `memcpy`, and `memset` still need a
pinned link supply. There is no runnable host ELF for this layer yet.

## PR status and ownership

The [split PR merge audit](PR_MERGE_READINESS_2026-11-06.md) records local
commits and the gate evidence behind this summary.

GitHub PR metadata rechecked 2026-11-06 01:16 Pacific time:

| PR | State and target | Role |
| --- | --- | --- |
| [Merlin #55](https://github.com/ucb-bar/merlin/pull/55) | Merged into `feat/atlas-model-compilation` | Nicolas's captures, host graphs, and pinned kernel metadata |
| [Merlin #61](https://github.com/ucb-bar/merlin/pull/61) | Open, conflict-free, **failing CI**, targeting `feat/atlas-model-compilation` | Moves model-specific runtime, builders, fusion, tests, and runbooks out of atlas-mlir |
| [atlas-mlir #26](https://github.com/ucb-bar/atlas-mlir/pull/26) | Open, conflict-free, GitHub merge state **blocked**, targeting `handwritten-implementation` | Compiler, emitter, verifier, and generic host ABI; current diff is 34 files, +1,887/−94 lines |
| [atlas-kernels #1](https://github.com/ucb-bar/atlas-kernels/pull/1) | Open draft | Hand-scheduled kernel families and benchmark library |

The local model-decomposition and measurement work is on
`codex/atlas-full-model-integration`. It is not part of those PRs and has not
been pushed. Review #61 together with #26 because the new #26 description
points to #61 for the moved model code. A mergeable GitHub flag does not
establish full-model compiler readiness.

The published #61 head has three failing jobs: `ruff` reports unformatted files
under `examples/atlas/model_bringup/`; `docs-freshness` finds retired
`output/` write targets in `docs/host-iss.md`, `docs/model-handoff.md`, and
`docs/traffic-reuse.md` there; and `fast` also fails the doc-path gate.
Five **local commits on top of Nicolas's unchanged #61 commits** repair the
retired doc paths and the format gate while preserving 178 of 179 moved Python
files byte for byte. The one fixture path edit removes an author-specific
checkout path. A target-owned frozen relocation manifest keeps the shared
format gate free of an Atlas-specific path. Local format, docs, structure,
target-name, and semantic-coverage gates now pass; the last reports its
expected four unresolved generated targets. These commits have not been
pushed, so published CI remains failing. The subsequent wiring gate fails on
18 inherited findings that also occur on #61's base commit. Its ratchet
forbids adding debt entries, so this requires separate production wiring or
base maintenance. A later docs-freshness gate also reports **52 current docs**
as stale; none of those documents, their referenced code, or the ratchet
changed in #61, so this is inherited base debt. The CI-style fast test
environment also lacks torch for two inherited test modules. A diagnostic
run past collection, with those two excluded, was stopped at 17% after
3,677 passes and 59 failures; it is not a passing CI result. The local #26
head builds and passes all **152 CTest registrations**. No GitHub check runs were
reported for #26; its conflict-free `blocked` merge state still needs required
review or repository-policy resolution. We have not pushed or commented on
either PR.

## Ranked critical path after this snapshot

1. Make the split PRs reviewable: evaluate the five local #61 fix commits,
   resolve the inherited wiring-ratchet gate without growing its ledger, run
   the full PR checks, and obtain any required #26 review. Keep Nicolas's
   commits intact and put any accepted fixes on top.
2. Admit a **source-equivalent composed Gemma decoder layer** through the
   semantic compiler, beginning with the proven `source_f32_tanh_unqualified`
   refusal, then including RoPE, norms, masking,
   softmax, and residuals. Compare its outputs with the source layer using a
   justified Atlas precision policy and representative operands.
3. Admit a **source-equivalent π₀.₅ expert/denoise layer**. The conditional
   finite-mask route emits all isolated layer regions, and the checkpoint
   source run now supplies a reproducible reference. Stage its actual
   operands and FP8 scales, run the generated Atlas layer, and compare every
   intermediate and final output with the source. Resolve the full model's floating `cumsum`
   source operation separately. For the vision prefix, add patch extraction,
   bias, and a numerically qualified reduction route; the first real patch
   panel shows a substantial MXU0 accumulation error at K=588. Evaluate an
   actual compiled MXU1 continuation or another qualified accumulation policy
   before treating the matrix body as an accurate convolution.
4. Bind generated layer plans to the existing QEMU host-to-`npu_model` bridge.
   Record real DMA by operand, model cycles, host time, and output errors for
   each composed layer. Do not extrapolate body cycles by launch count.
5. Run the same program words and bytes on standalone RTL with its recorded
   memory configuration; then compare against FireSim or board timing when
   available. Keep the `npu_model` and RTL memory contracts explicit.
6. Choose E4M3/E8M0/BF16 scales from representative Gemma and robot inputs.
   Report saturation, underflow, layer output error, and end-to-end model
   quality before describing a quantization policy as qualified.

## Reproduce the package

From the managed task's `merlin/` worktree, after regenerating the pinned
evidence described in [whole-model README](README.md), create a versioned
product under `out/artifacts/presentation/atlas/`:

```sh
../.tmp/venv/bin/python examples/atlas/whole-model/verify_meeting_profiles.py \
  --evidence-root ../.tmp --out ../.tmp/meeting-profile-verification-v1.json
PYTHONPATH=src python3 examples/atlas/whole-model/build_meeting_package.py \
  --evidence-root ../.tmp
```

The generator requires Matplotlib and rejects mismatched source contracts or
projection memory backends. Its output manifest records the exact evidence
file hashes. See [latency and utilization status](LATENCY_UTILIZATION_STATUS.md),
[ablation results](ABLATION_RESULTS.md), and the [model/RTL route](NPU_MODEL_RTL_ROUTE.md)
for definitions and limitations.

To reproduce the focused first refusals, run
[`probe_full_frontend.py`](probe_full_frontend.py) with
`--model gemma-decode --gemma-layers 1` in the pinned Gemma export environment,
and [`probe_pi05_expert_layer.py`](probe_pi05_expert_layer.py) in the pinned
OpenPI environment. Pass each emitted `.mlir` to
[`probe_atlas_application.py`](probe_atlas_application.py) with the pinned
native snapshot and Atlas source. The exact first-refusal JSON files and their
hashes are inputs to the meeting package generator.

An additional [Gemma counterfactual receipt](evidence/gemma-one-layer-counterfactual-emit-v1.json)
extends the one-layer diagnostic beyond that refusal: provisional host `tanhf`,
a 64 MiB device I/O window, and an 8 GiB symbolic host arena let the compiler
emit 70 device and 162 host regions. The artifact manifest reproduced byte for
byte. The math supplier and source equivalence are unqualified; no model values,
QEMU, RTL, or physical platform memory were exercised. It adds **zero**
source-equivalent measured layers. The [blocker note](LAYER_COMPILATION_BLOCKERS.md)
records the intermediate memory refusals and the remaining gates.

The [π₀.₅ expert-layer finite-mask diagnostic](evidence/pi05-one-expert-layer-finite-mask-emit-v1.json)
now emits 48 device and 131 host regions. Its host mask packing accepts only
the pinned finite sentinel and zero, and rejects fully excluded rows before
device I/O. The artifact manifest and combined C source reproduced byte for
byte. This is conditional compiler reachability with synthetic scale exponents;
the isolated layer's external mask and real score values have not been staged.
It adds **zero** source-equivalent measured layers and no whole-model latency.
The [pinned denoise-mask construction check](evidence/pi05-denoise-mask-domain-v1.json)
proves that model-generated masks keep all 50 suffix columns in each row,
independent of prefix padding. Four source-function executions confirm the
finite mask codes and nonempty rows. The isolated layer's external mask remains
runtime checked; real score values and full-layer outputs are still missing.
