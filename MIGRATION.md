# Incremental migration

Start from the refactored interfaces and preserve the behavior established by the full-model development. Move one dependency-complete component at a time. Do not merge either source tree wholesale.

## Ownership

- model2MLIR owns capture and conversion from framework programs to standard MLIR.
- Merlin owns shared compiler interfaces, generic transformations, host lowering, dispatch, buffers, and runtime mechanisms.
- The backend repository owns target dialects, instruction encoding, storage constraints, target schedules, and ABI adaptation.
- Simulators and independent numerical references remain outside the compiler being evaluated.

New implementations must derive decisions from program semantics, shapes, layouts, numerical contracts, and hardware capabilities. Model names, expected outputs, and benchmark identifiers must not select an optimization.

## Suggested order

1. **Small compile path.** Introduce the minimum IR and backend contracts needed to compile one small matrix product through a separately installed backend. Specify accepted operations, shapes, types, and refusal behavior. Keep capture and model execution out of this first change.
2. **Frontend boundary.** Connect one model2MLIR conversion to that compile path. Preserve numerical meaning, tensor layout, and input/output identity. Test the newer capture source independently rather than assuming compatibility from its revision date.
3. **Shared optimization.** Migrate one transformation with its applicability checks and an example before and after the transformation. Preserve its original reference behavior and test a boundary or refusal case.
4. **Host and device integration.** Add linking, buffer ownership, dispatch, and output validation for a small composed program. Count host work and transfers in execution measurements.
5. **Complete-model paths.** Port the full-model optimizations individually, keeping numerical policy choices explicit. Compare generated artifacts and numerical outputs with the original implementation before comparing timing.
6. **Development tools.** Add feedback, kernel analysis, test generation, and agent orchestration only when the corresponding compiler path works independently of the agent.

The order can change when a concrete component is selected. Do not create empty packages or import unrelated workflows to satisfy an old directory layout.

## Completion criteria for each change

- Identify the donor commit and files, required dependencies, public entry point, and supported behavior in the change description.
- Include a small runnable example and behavior checks that do not depend on a machine-specific checkout or a historical run directory.
- Preserve numerical, storage, and synchronization checks, including explicit refusal when legality cannot be established.
- Keep accelerator implementations in the backend and shared mechanisms in Merlin. Avoid duplicate copies or runtime import-order overrides.
- Preserve required third-party notices alongside any migrated source.
- Keep generated builds, traces, runs, tensor data, and caches outside tracked source. Commit only the small fixtures needed by the example or check.
- Record unavailable execution checks explicitly. Source inspection or functional simulation does not establish hardware performance.

## Reference configurations

The Gemmini full-model release contains two measured configurations. Read `experiment/full-model-optimization/profiles.json` at the pinned `gemmini-full-model` revision and use its inventory and tuning files together. `full-v1` and `combined-v3` identify different source configurations. Neither is interchangeable with the branch tip or the refactored backend.

The original guides remain at `examples/gemmini/model-study/README.md` in `merlin-full-model` and `compiler/benchmarks/full_models/README.md` in `gemmini-full-model`. They distinguish complete Merlin model lowering from matched kernel-provider comparisons using an external controller. Keep that distinction when migrating their reproduction tools.

Original results remain attributed to their original compiler, frontend, simulator, hardware image, inputs, and timing boundary. A successful migration check does not transfer those results to this branch.

## Migrated components

### Frontend boundary (suggested step 2)

- **Entry points:** `merlin.api` (`load_bundle`, `prepare`, `verify`, `inspect`), `merlin.compiler.frontend`, `merlin.verification`, `merlin frontend inspect|prepare`, `merlin verify`; example `examples/compilation/frontend_fixture.py`.
- **Producer:** model2MLIR `model2mlir-frontend` in `sources.lock.json` (`m2m.bundle`, contract in that repository's `docs/bundle-contract.md`). Merlin does not import it.
- **Donors:** quantize lowering from `merlin-refactored` `src/merlin/compiler/quantization/linalg.py`; numpy reference from `merlin-full-model` `src/merlin/runtime/linalg_numpy.py` and `dispatch_runtime.py` (`_eval_view`); bundle and rule checks are new. Text repairs, opaque-call recovery, qinner lifting and the capture worker were not migrated: model2MLIR now emits IR that needs none of them, and Merlin refuses the forms they repaired.
- **Supported:** fp32 and static int8 programs in linalg-on-tensors with static shapes and f32/f64/i1/i8/i32/i64 tensors, one `@forward` per program, multi-program sessions with bindings. Anything else is refused with the rule that failed.
- **Quantization:** model2MLIR realizes Merlin's `quant_recipe` recipes itself, ported from `merlin-full-model` `targetgen` (recipe quantizer, integer epilogue, static per-head attention, placement and admission) with only what the protocol recipes `examples/gemmini/protocol/recipes/{resnet50,smolvla,tiny_llama}.json` run. Those recipes are byte-identical to the ones the previous full-model captures used; their later opt-in variants (native-speed, speed-first, shared-grid sums) are refused by field name.
- **Release workloads:** ResNet-50 (IMAGENET1K_V2), TinyLlama-1.1B-Chat (all 22 layers; prefill and decode) and SmolVLA (`lerobot/smolvla_base`; prefix_encode, flow_denoise, action_decode) are captured from their pinned checkpoints, read offline, with the previous captures' inputs, calibration corpora (260 ImageNet images; 128 token segments and 1024 teacher-forced decode steps; the SmolVLA observation), TinyLlama's float-equivalent range transforms (outlier split, SmoothQuant, gated-width padding) and ATen's `default` CPU kernels, single-threaded.
- **Comparison with the previous full-model backend:** for the six single forwards the previous backend executed on Spike with saved outputs (`model-study/20261117/*-linked-baseline-*`):
  - every user input and every argument tensor (weights, grouped scales, integer bias codes, per-head attention scales: 162, 533, 533, 842 and 446 tensors) is byte-identical to the previous capture's;
  - under one engine (Merlin's numpy reference), the new prepared program and the re-prepared previous capture agree bit for bit on every output and every intermediate;
  - evaluated by the previous backend's own reference engine (`merlin-full-model` `linalg_numpy` with its portable host math, the engine its Spike runs matched), the new programs reproduce the previous Spike outputs **bit for bit**: ResNet-50, TinyLlama prefill and decode, SmolVLA prefix_encode and flow_denoise, all outputs. SmolVLA action_decode is a slice; its input is now its declared binding (the flow output) where the previous capture used the noise, and on the previous input it reproduces the Spike output bit for bit;
  - op counts differ from the previous captures only by three later model2MLIR changes, each value-preserving: clamp and ReLU bounds emitted as f32 constants instead of `sitofp` of i64 constants (`d5ddb9f`), boolean-mask copies lowered to a static select instead of dynamic `scf` loops with assertions (`5d01129`, SmolVLA prefix_encode), and TinyLlama's per-layer cache length held as a `[1]` tensor instead of a reshaped scalar (22 `view`s).
  - Merlin's numpy reference uses numpy's `exp`/`sin`/`cos`, not the previous portable host math, so its outputs differ from the Spike outputs in the last bits where those functions feed later layers (SmolVLA flow_denoise up to 0.006, prefix_encode KV cache up to 1.6, TinyLlama KV caches up to 1e-6); the anchored check absorbs that against the capture's own goldens.
- **Source checks:** the full-depth fp32 and int8 bundles are admitted with no error findings. int8 structure equals the previous captures': ResNet-50 54 integer contractions, 50 quantizes, 32 requantizing and 22 accumulator exits; TinyLlama 155 integerized contractions and 3675 integer contractions per stage (44 static per-head attention sites); SmolVLA prefix_encode 187 / 3259 (56 sites) and flow_denoise 116 / 2036 (32 sites). Re-preparing the previous captures differs from the previous prepared programs only by the NaN guard (one cmpf, select and constant per quantize).
- **Numerical execution:** two independent engines. (1) The numpy reference: the quant_ext lowering is bit-exact on every program (outputs, every int8 conversion and every integer contraction); fp32 outputs meet the float policy against PyTorch. (2) Native execution on the host CPU, every prepared program compiled with upstream MLIR and LLVM only (`merlin.verification.native`) and run on the bundle's arguments. int8 programs are checked anchored: every recorded float -> int8 conversion (quantizes and the attention plane casts) replaced by its captured value; a computed conversion may differ only by one code at a rounding tie. Session bindings hold the producer's float outputs. Full depth, real weights: every fp32 and int8 program of ResNet-50, TinyLlama and SmolVLA passes on both engines, and every session binding holds. int8 anchored results (conversions; codes one off at a rounding tie, numpy / native): ResNet-50 50; 0 / 0. TinyLlama prefill 221; 14 / 6, decode 221; 1 / 1. SmolVLA prefix_encode 339; 3107 / 210, flow_denoise 212; 319 / 23 (largest tie distance 2e-4 of a code). With every conversion anchored, both engines give bit-exact ResNet-50 and TinyLlama logits and SmolVLA flow_denoise outputs, and caches within 2e-6 (SmolVLA prefix_encode KV cache within 1.1e-5). Unanchored int8 outputs drift from the goldens, as expected, because a single flipped code propagates. These comparisons are reported, not gated.
- **Performance:** wall time on this machine (x86-64, one thread), recorded per program in `bundle.json` (capture) and `performance.json` (frontend, verification, native). Capture (model2MLIR, int8 including calibration): ResNet-50 47 s, TinyLlama 19 min (decode calibration 1024 steps), SmolVLA 3.6 min; fp32 captures take 2 s to 1.6 min. Native execution, median of 3 runs (fp32 / int8): ResNet-50 2.0 / 2.4 s; TinyLlama prefill 99.5 / 45.4 s, decode 9.1 / 3.8 s; SmolVLA prefix_encode 218 / 95.0 s, flow_denoise 7.4 / 5.8 s. Native compilation of the anchored int8 programs (clang -O2 on the whole program) takes 1 min for ResNet-50 and 13-38 min for the TinyLlama and SmolVLA stages; the full int8 verification takes 1 h 40 min (TinyLlama) and 2 h (SmolVLA).
- **Next components:** accelerator backend lowering, device dispatch and execution on the Gemmini target follow in steps 3-6 above.

### Shared optimization: normalization, library passes and the scheduling core (suggested step 3)

- **Layout and rules:** `docs/library.md`. Numerics belong to model2MLIR. Exact cleanup is enforced on every prepared program (`merlin.compiler.normalize`). Performance choices are library passes an agent or backend selects (`lib/transformations`, imported as `merlin.compiler.global_opt` and `merlin.compiler.target`). Optimization guidance for agents is in `lib/prompts`, selected by the traits a design description implies (`merlin lib prompts SPEC`).
- **Normalization:** new code (identity reshapes, CSE through provenance, stored-weight transposes bound at build time, pointwise fusion, dead code), replacing the donors' `prov_cse`, `weight_prepack`/`transpose_fuse` and host elementwise fusion. Entry points are `merlin.api.normalize` and `merlin lib normalize BUNDLE --check`. On the ResNet-50 int8 and the TinyLlama and SmolVLA fp32 and int8 captures every output and every int8 conversion a result depends on is bit-identical under the numpy reference, and Gemmini's contraction discovery finds a region for every remaining contraction (SmolVLA int8 prefix_encode merges 125 duplicate contractions).
- **Donors:** merlin-refactored 2451b8134 and merlin-full-model e7df771e8. Each migrated file and test is recorded in `docs/library-sources.json`. Migrated so far: the kernel IR and block schedule (`src/merlin/compiler/schedule`), the systolic block and command-stream families, and activation layout (`global_opt.layout`). Every remaining donor global pass is classified in `docs/library.md`: producer, host or systolic target, or dropped, each with the site counts that decided it.
- **Not executed:** no schedule or normalized program was run on a simulator, FPGA or device, and no timing is claimed.

### Lowering to `merlin_iface`: placement and boundaries (suggested step 4, Merlin's side)

- **Entry points:** `merlin lower BUNDLE --design SPEC [--plan PLAN] --out DIR`, `merlin.api.lower`, `merlin.compiler.pipeline`; the agent tool `lower` (`lower_bundle`). Design and rules: `docs/lowering.md`.
- **What is fixed and what a plan chooses:**
  - Merlin fixes the phase order (intake, normalize, transform, cleanup, place, materialize, emit, check), normalization and cleanup, legality (shared discovery from the design descriptions), outlining, the interface rules and the bit-exact check.
  - A `merlin.plan` plan, written by an agent experiment or by hand, chooses which exact library transforms run, in what order and with what options. It also chooses each contraction site's placement among its legal alternatives (host, a unit, a fused variant), the unit preference order, and shared-operand dispatches. A choice outside the legal menu is refused by name.
- **`merlin_iface`:** one generic-MLIR module per program, so upstream `mlir-opt --allow-unregistered-dialect` and xDSL parse it. Host operations stay in the function, and each placed region is a `merlin_iface.dispatch` that names its unit, its sites and its residency intent. Its body uses `matmul` (with an optional preloaded bias) and `commit` (`relu`, `scale` epilogue). `merlin.verification.interface` implements the semantics independently.
- **Donors:** merlin-full-model e7df771e8 `perf/whole_model_build.py`, `llvmlower/whole_program.py`, `xdsl_dialects/lowering/compute_groups.py`, `targetgen/contract/interface_emit.py` and `merlin/contract/interface_grammar.md`. No code was ported. That pipeline had four placement deciders (`routing.route_plan`, `system.place`, `compute_groups.TargetOracle`, `group_offload.plan`), two exactness proofs and three emitters, and wrote one module per group in a custom syntax that was spliced back by role. `merlin_iface` keeps the ideas (explicit host fallback, resident weights, the commit epilogue) with one legality source, one emitter and a whole-program module.
- **Results:** On the full-depth real-weight int8 bundles with the Gemmini description and no plan, every integer contraction is placed on Gemmini and every program is bit-exact against its prepared program, including every int8 conversion its outputs read. The runs cover ResNet-50 (54 dispatches, 1879 host ops), TinyLlama prefill and decode (3675 dispatches each), and SmolVLA prefix_encode (3134), flow_denoise (2036) and action_decode (host only). Lowering takes 5-76 s per program after intake, and the check takes up to 12 min (SmolVLA prefix_encode). Upstream `mlir-opt` parses the emitted modules. On the frontend fixtures, plans that move sites to the host, prefer a second unit, or run both layout transforms (checked after each) stay bit-exact, and off-menu choices are refused (`tests/unit/compiler/pipeline`).
- **Not yet:**
  - the protocol recipes' epilogue (`f32` bias codes, one multiplier per 16 columns, behind a layout change for convolutions) is not matched by discovery, so dispatches hold bare contractions;
  - there are no non-contraction device regions;
  - `merlin oot` repositories can take `merlin_iface` and declare their plan, dispatch forms, quantization schemes and knobs (`docs/oot-repository-format.md`, hooks), but no repository yet lowers a whole interface program with its host operations;
  - nothing is executed on a unit.

### Atlas model2MLIR and OOT section compilation

The Atlas application, instruction, mapping and numerical declarations live in
`examples/designs/atlas/spec`. MXU1's anchored K32 reduction and MXU0's per-step
reduction have different contracts even though their tensor element types match.
The task's companion [Atlas OOT guide](../atlas-mlir/docs/merlin-oot.md) describes the
native compiler. Its [section runner](../atlas-mlir/tools/model_section.py) and
[replay instructions](../atlas-mlir/docs/merlin-model-sections.md) cover the workload path.

1. `app.py` binds a workload and phase to a model2MLIR capture. Merlin follows the
   live SSA edges of eligible rank-two FP32 products and distinguishes stored
   weights from runtime inputs. The section records the original operation, shapes,
   input provenance, window and reduction extent. Selection uses a recognized
   multiply-add, its indexing and its arguments. A convolution can supply this
   product after the frontend's im2col conversion.
2. The OOT selects the admitted `reference_hw` TorchAO profile. For a complete
   reduction the exporter observes each full parent operand, keeps its power-of-two
   exponent fixed over K, pads the tail with positive zero and emits one bound
   PyTorch call per instruction. The TorchAO export, interpreted model2MLIR and
   the upstream reference check the quantized operands. MLIR carries the exact
   FP8 and BF16 types and the SSA edge to each previous rounded partial.
3. `merlin oot lower` checks the recipe, mapping, design and hardware identity.
   The program receives a `merlin_iface.tile` for each explicitly bound call.
   Placement records source tile counts and eligible reuse of weights or a
   single-use BF16 partial. The OOT checks allocation and scheduling before
   choosing physical reuse. Its compiler emits functional, virtual, timed machine
   and LLVM IR, a machine image and an ISA word census. The instruction model
   runs the emitted image and checks all outputs and the surrounding memory.
4. After final readout the OOT restores the exponent sum. The upstream layer
   wrapper supplies the destination cast and any bias. Separate receipts compare
   these final values bitwise and report error against the unquantized source
   product. Application quality thresholds and end-to-end performance remain open.

The full FP32 phase interfaces are structural baselines with host placement. The
complete-K model sections exercise authorized precision changes on selected live
operands. Perplexity, action quality and end-to-end latency require a full-model run.

The current local OOT descends from Nicolás Reed's Atlas PR 53. Its history
includes the PR 48 timing rules and the runtime-alias fixes through `277df7b5`
from PR 44. The later PR 44 loop-cache scheduler targets a different compiler
interface. Merlin PR 65's complete-application cost comparison requires full host
and device timings and a link model. Merlin PR 66's prerequisite checks target
the historical source-proposal provider. Their pinned revisions remain available
for those consumers. See [sources.lock.json](sources.lock.json).


### Complete Atlas workload execution

Merlin executes Atlas OOT regions for all 22 TinyLlama layers in prefill and decode, the SmolVLA visual-language prefix and ten-step action trajectory, and the ResNet-50 classifier. All six phases use the OOT's `compile_mixed` and `load_mixed` entry points. The OOT returns compiled region bindings. Merlin assembles and executes the ordered host/device graph and carries SSA values between regions and phases. The examples supply inputs, define workload state updates and check the outputs against independent runs. [Runtime ownership and execution](docs/runtime.md)

The source can be a model2MLIR function or a captured PyTorch phase linked to its typed MLIR. Native phase imports retain tuple results, scalar quantization parameters and source identities. Host regions use the arithmetic of their source, including PyTorch's BF16 operations and inference batch normalization. Device contractions reach machine code through a model2MLIR tile bundle, Merlin placement and the Atlas compiler. The runtime obtains the tile dimensions and operand/result storage from the selected design and checks them against the native ISA and allocator before scheduling images.

The evidence checks complete outputs against independently executed source quantization, including the TinyLlama cache across phases and every SmolVLA denoising step. Results cover one input per workload. The compiled SmolVLA partition omits final-prefix computations beyond the KV boundary and verifies its 6,880 physical products against the eager run. Reproduction commands and artifact navigation live in the OOT. [Model examples](../atlas-mlir/examples/merlin_models/README.md) · [Local execution evidence](out/experiments/atlas/oot/out/merlin-full-model/README.md)

### Forwarding private partial sums

The Atlas traffic donor keeps private BF16 values on the device between consumers
(`ucb-bar/atlas-mlir@27e4ad6`). The shared schedule predicate
`can_forward_private_ports` checks ordered representation, addresses, sizes and
intervening writes at a physical boundary. Atlas supplies the private reduction
chain, synchronous execution order and target-specific image layout. See
`examples/schedule/shared_operands.py` for the transport check.

Merlin traffic commit `719dbbd04` supplied the repeated dense read proof in
`src/merlin/compile/layout_c.py`. Its current entry point accepts xDSL affine
maps and static extents in `merlin.compiler.schedule.dense_reads`. It checks
per-axis bounds before computing a dense element period. An outer group rank
lets a caller prove repeated matrices independently for each batch and KV head.
