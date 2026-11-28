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
- **Producer:** model2MLIR `model2mlir-frontend` in `sources.lock.json` (`m2m.bundle.v1`, contract in that repository's `docs/bundle-contract.md`). Merlin does not import it.
- **Donors:** quantize lowering from `merlin-refactored` `src/merlin/compiler/quantization/linalg.py`; numpy reference from `merlin-full-model` `src/merlin/runtime/linalg_numpy.py` and `dispatch_runtime.py` (`_eval_view`); bundle and rule checks are new. Text repairs, opaque-call recovery, qinner lifting and the capture worker were not migrated: model2MLIR now emits IR that needs none of them, and Merlin refuses the forms they repaired.
- **Supported:** fp32 and static int8 programs in linalg-on-tensors with static shapes and f32/f64/i1/i8/i32/i64 tensors, one `@forward` per program, multi-program sessions with bindings. Anything else is refused with the rule that failed.
- **Source checks:** ResNet-50, TinyLlama (forward and prefill/decode) and SmolVLA (denoise step and prefix/flow/action) in fp32 and int8 are admitted with no error findings. Contraction shapes are compared with the previous full-model `merlin_iface` modules, parsed by `compiler/frontend/interface_v01.py`. ResNet-50 int8 matches them exactly: 54 integer contractions, same shape set. Captured with the previous pipeline's own recipes (`--drop-extensions`, `activation_contraction` kept), SmolVLA prefix_encode and flow_denoise match exactly, attention included. TinyLlama prefill and decode match exactly when captured with `mlp_widths=[6096,5728]`: the previous run zero-padded its gated MLPs to those bucket widths (recorded in its capture `meta.json`), which is FP-equivalent, and the workload applies the same padding (outputs unchanged bit for bit). Re-preparing the previous captures of ResNet-50, SmolVLA flow_denoise and TinyLlama prefill differs from the previous prepared programs only by the NaN guard (one cmpf, select and constant per quantize).
- **Numerical execution:** two independent engines. (1) The numpy reference: the quant_ext lowering is bit-exact on every program (outputs, every quantize and every integer contraction); fp32 outputs agree with PyTorch at cosine at least 1 - 3e-12 and relative L2 at most 2.4e-6. (2) Native execution on the host CPU: every prepared program compiled with upstream MLIR and LLVM only (`merlin.verification.native`) and run on the bundle's arguments; all 23 programs of the 13 release bundles pass. In both engines, int8 logits equal PyTorch's bit for bit for ResNet-50 and TinyLlama, and programs with layer norms (SmolVLA, TinyLlama with integerized attention) pass the anchored check: with each quantize anchored to its captured value, at most 53 codes per program differ, each by one code within 1.4e-4 of a rounding tie, and the outputs then meet the float policy (SmolVLA's denoise step bit for bit). Session bindings hold their producers' exact outputs. The re-prepared previous captures produce bit-identical outputs to the previous prepared programs.
- **Performance:** wall time on this machine (x86-64, one thread), recorded per program in `bundle.json` (capture) and `performance.json` (frontend, verification, native). Native execution of the prepared programs on the host CPU, compiled with upstream bufferization, linalg-to-loops and `clang -O2`: ResNet-50 2.7 s (fp32) and 2.5 s (int8); TinyLlama forward 5.6 s (fp32) and 1.9 s (int8), session prefill 18.6 s / 6.9 s and decode step 1.9 s / 0.61 s; SmolVLA denoise step 37.0 s (fp32) and 14.2 s (int8), session prefix_encode 32.8 s / 13.6 s and flow_denoise step 1.06 s / 0.90 s. Native compilation takes 0.1-118 s per program, Merlin's frontend at most 7.1 s, the numpy verification at most 19 s, and capture at most 41 s per program with the default recipe (about 470 s per TinyLlama session program with Merlin's recipe and its 1024 calibration samples).
- **Next components:** accelerator backend lowering, device dispatch and execution on the Gemmini target follow in steps 3-6 above.
