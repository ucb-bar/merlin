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
