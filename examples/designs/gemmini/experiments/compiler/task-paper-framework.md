Build a Gemmini compiler from the generated tile and ISA dialects, the public tests in `public-tests/`, and the authored hardware spec at `$DESIGN`.

Compile `merlin.placed` modules, whose device calls identify private standard-MLIR tensor computations. Own the physical tile and ISA lowering and produce LLVM. Use `context["dispatches"]` to read verified operand roles and numerical contracts. Use the scaffold's `_host_abi.connect` to connect your emitted device routines to the shared host compiler. Preserve every observable result and tensor dependency. Implement general compiler passes for shapes, storage constraints and arithmetic.

When you implement direct convolution, register `direct_convolution` in `dispatch_schedules` in `merlin-oot.json`. Basic placement then admits the standard MLIR window body and the compiler receives the original tensors. Use the same driver's schedule on arbitrary admitted shapes.
