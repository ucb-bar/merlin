Build a compiler for the Gemmini accelerator, in the `merlin.oot.v1` repository layout. Your workspace is that repository, already scaffolded with two dialect levels (`tile`, `isa`) and an empty conversion chain.

The compiler must accept any program in Merlin's prepared form: a module with `func.func @forward` computing an int8 x int8 -> i32 matrix product with `linalg.generic` (or `linalg.matmul`) on tensors with static shapes, of any size, optionally followed by a per-column i32 bias add (`matmul_bias`). Declare both in `merlin-oot.json`: `"accepts": ["matmul", "matmul_bias"]`. It must lower each program through both dialect levels down to the LLVM dialect, writing the IR after every step and `compile.json`, as `tools/compile.py` already does.

- `gemmini_tile`: the computation tiled to Gemmini's array and memories (load tiles into the scratchpad, compute into the accumulator, store results), with sizes taken from the design.
- `gemmini_isa`: one op per Gemmini instruction, with its encoding fields.
- `llvm`: the instruction stream as LLVM dialect, ready for code generation.

Then generate code: `emit` in `conversion/isa_to_llvm/` turns the final IR into a RISC-V object, `forward.o`, recorded in `compile.json` as `"artifact"` with `"abi": "merlin.c.v1"`. The scaffolded `emit` runs `mlir-translate` and `llc`; replace it if you need to (for example to emit Gemmini's RoCC instructions as `.insn` lines). The object must define, for row-major arrays of the program's static shapes:

```c
void forward(const int8_t *lhs, const int8_t *rhs, int32_t *out);                       /* matmul */
void forward(const int8_t *lhs, const int8_t *rhs, const int32_t *bias, int32_t *out);  /* matmul_bias */
```

`forward` runs bare metal in machine mode on a Rocket core with Gemmini attached, and must fence Gemmini before it returns. `riscv64-unknown-elf-gcc` is on `PATH` (and `RISCV` is set) while the grader compiles.

The Gemmini design description is in `$DESIGN` (`sw.py`: tiling and memories; `isa.py`: instructions and encodings; `nums.py`: arithmetic). Put fusion, global passes and selection heuristics under `global-opt/`, and say how quantized inputs are consumed in `global-opt/quantization/README.md`.

The grader checks the layout, compiles programs it draws at random, and executes what you generate: every program runs on the cycle-accurate Gemmini RTL simulation, and every output element is compared with Merlin's reference. Code that handles only particular shapes or names fails, and so does a well-formed instruction stream that computes the wrong numbers. After the last round, held-out programs are graded once more, including cycle-accurate runs on the Gemmini RTL.
