Read the target specification at $DESIGN and the published examples under `public-tests/`. Use the same compiler for all programs. Leave the public inputs unchanged.

If the workspace contains a generated compiler, implement its declared pipeline and preserve its driver and calling convention. If the workspace starts empty apart from public tests, provide an executable `./compile INPUT OUT`. The evaluator invokes it from the workspace with a prepared MLIR file and an output directory. Write a relocatable `OUT/forward.o` for the target host. Export the C symbol `void forward(...)` with one pointer per static row-major input in function argument order, then one pointer per caller-owned output in result order. Complete device writes before returning. The evaluator links the object and supplies the test data.

Resolve tool paths at compile time using the configured environment. For LLVM tools, check `LLVM_BIN`, then `MERLIN_MLIR_INSTALL/bin`, then `PATH`. Keep machine paths out of compiler sources. Use IR operations, operands and types for rewrites so changes in printed assembly cannot change the compiler's behavior.

Submit a working version early so grading can run while you continue development. Each turn should leave the workspace ready to compile.
