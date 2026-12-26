Build a Gemmini compiler from the generated `commands` and ISA dialects, the public tests in `public-tests/`, and the authored hardware spec at `$DESIGN`.

Compile `merlin.placed` modules, whose device calls identify private standard-MLIR tensor computations. Own the lowering from those computations through `commands`, which holds counted loops over loads, products and stores, to the ISA dialect and to LLVM. Use `context["dispatches"]` to read verified operand roles and numerical contracts. Return the emitted routine names from `device_symbols(context)` for Merlin to link. Preserve every observable result and tensor dependency. Implement general compiler passes for shapes, storage constraints and arithmetic.

A device call holds a matrix product or a whole convolution, with its bias, scale and activation. `accepts` and `dispatch_schedules` in `merlin-oot.json` list the forms you receive. Remove a form to leave that work on the host until you implement it.

The transformation library at `$TRANSFORMATIONS` plans schedules at the `commands` level, and `dialect/transforms/pipeline.json` can run its passes by name. Use `schedule_verify` to check a schedule. Use `development_choices` to inspect legal fusion, dispatch and residency alternatives, and `lower_bundle` to test the pass sequence and placement on the public capture. CCA can inspect code emitted by this compiler.
