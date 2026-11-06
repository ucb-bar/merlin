# Atlas Gemma 2 2B and π₀.₅ bringup: meeting brief

Evidence snapshot prepared 2026-11-05 Pacific time. The selected workload is
128-token Gemma prefill plus 32 decode steps, and one π₀.₅ prefix plus ten
denoise steps. The source contract is SHA-256
`2988fd3b394baeebefc36b630f464543043483561e7d3c15f6daf22dffcea53d`.
The [package generator](build_meeting_package.py) validates the contract and
writes PNG/SVG plots, `shape_demand.csv`, `layers.csv`, `operands.csv`, and a
manifest of input and output hashes.

## What we can say in the meeting

- The chosen graphs have **11,247 observed FX calls**, **26,961 input/output
  operand edges**, and **122 layer/phase ledger rows**. The grouped shape
  demand contains 89 family/phase rows. These are structural counts for the
  specified workload, not measured Atlas work.
- All **29 source-derived GEMM geometries** and **10 observed Q·Kᵀ score
  geometries** compile as diagnostic matrix bodies. The 33 GEMM and 28
  attention-score one-axis ablation cases also compile. A score body omits
  softmax, masks, softcap, value product, quantization, and host dispatch.
- Two full-shape **diagnostic projections** ran on pinned `npu_model` with
  synthetic admitted E4M3 inputs: Gemma decode gate `(1,9216,2304)` takes
  **37,046,592 warm model cycles** across 144 launches; π₀.₅ expert gate
  `(50,4096,1024)` takes **15,076,880 warm model cycles** across 26 launches.
  Their respective useful MXU0 peak fractions are **0.0560%** and **1.3584%**;
  DRAM is the resource bound on every serialized panel. The resource-bound
  fractions are **78.68%** and **78.91%**. These values exclude host execution
  and are not RTL or board cycles.
- **0/122 layer/phase rows** have a measured source-equivalent layer latency
  or utilization. Neither named model has an end-to-end Atlas latency or
  accuracy result. The observed π₀.₅ patch convolution is currently
  `unsupported_semantics`; the full Gemma application refuses an unqualified
  source-f32 attention `tanh` used in the soft-cap path; π₀.₅'s Meta export
  retains a floating `cumsum`/`func.call` admission issue.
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
The generated RTL fixture bytes have not been run through RTL. The current
operand-scale plots are format-only comparisons after E4M3 unpack: one seeded
action vector and one public camera image, with real π₀.₅ weights. They are
not a calibration set or model accuracy measurement.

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

Each figure is generated as both SVG and PNG in the package's output directory;
its `INDEX.md` links to the files.

## PR status and ownership

GitHub state checked 2026-11-05 Pacific time:

| PR | State and target | Role |
| --- | --- | --- |
| [Merlin #55](https://github.com/ucb-bar/merlin/pull/55) | Merged into `feat/atlas-model-compilation` | Nicolas's captures, host graphs, and pinned kernel metadata |
| [Merlin #61](https://github.com/ucb-bar/merlin/pull/61) | Open and mergeable, targeting `feat/atlas-model-compilation` | Moves model-specific runtime, builders, fusion, tests, and runbooks out of atlas-mlir |
| [atlas-mlir #26](https://github.com/ucb-bar/atlas-mlir/pull/26) | Open and mergeable, targeting `handwritten-implementation` | Compiler, emitter, verifier, and generic host ABI |
| [atlas-kernels #1](https://github.com/ucb-bar/atlas-kernels/pull/1) | Open draft | Hand-scheduled kernel families and benchmark library |

The local model-decomposition and measurement work is on
`codex/atlas-full-model-integration`. It is not part of those PRs and has not
been pushed. Review #61 together with #26 because the new #26 description
points to #61 for the moved model code. A mergeable GitHub flag does not
establish full-model compiler readiness.

## Ranked critical path after this snapshot

1. Admit a **source-equivalent composed Gemma decoder layer** through the
   semantic compiler, beginning with the proven `source_f32_tanh_unqualified`
   refusal, then including RoPE, norms, masking,
   softmax, and residuals. Compare its outputs with the source layer using a
   justified Atlas precision policy and representative operands.
2. Admit a **source-equivalent π₀.₅ expert/denoise layer**, resolving the
   isolated expert layer's `source_f32_reduce_max_unqualified` softmax refusal
   and adding complete attention. Resolve the full model's floating `cumsum`
   source operation separately. Add a patch-convolution route for the vision
   prefix.
3. Bind generated layer plans to the existing QEMU host-to-`npu_model` bridge.
   Record real DMA by operand, model cycles, host time, and output errors for
   each composed layer. Do not extrapolate body cycles by launch count.
4. Run the same program words and bytes on standalone RTL with its recorded
   memory configuration; then compare against FireSim or board timing when
   available. Keep the `npu_model` and RTL memory contracts explicit.
5. Choose E4M3/E8M0/BF16 scales from representative Gemma and robot inputs.
   Report saturation, underflow, layer output error, and end-to-end model
   quality before describing a quantization policy as qualified.

## Reproduce the package

From the managed task's `merlin/` worktree, after regenerating the pinned
evidence described in [whole-model README](README.md), create a versioned
product under `out/artifacts/presentation/atlas/`:

```sh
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
