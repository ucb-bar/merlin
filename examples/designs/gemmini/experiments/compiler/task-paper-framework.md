Build a Gemmini compiler from the generated ISA dialect, the public tests in `public-tests/`, and the authored hardware spec at `$DESIGN`.

Compile `merlin.placed` modules, whose device calls identify private standard-MLIR tensor computations. Own the lowering from those computations to the ISA dialect and to LLVM, and add dialect levels between them where they help. Use `context["dispatches"]` to read verified operand roles and numerical contracts. Return the emitted routine names from `device_symbols(context)` for Merlin to link. Preserve every observable result and tensor dependency. Implement general compiler passes for shapes, storage constraints and arithmetic.

A device call holds a matrix product or a whole convolution, with its bias, scale and activation. `accepts` and `dispatch_schedules` in `merlin-oot.json` list the forms you receive. Remove a form to leave that work on the host until you implement it.
