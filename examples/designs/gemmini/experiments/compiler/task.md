Build a compiler for the Gemmini accelerator, in the `merlin.oot` repository layout. Your workspace is that repository, already scaffolded with two dialect levels (`tile`, `isa`) and a generated ISA and an empty conversion chain.

Accept whole prepared modules with static signed i8 × i8 → i32 products. Support a plain product, a per-column i32 bias, and connected products. In the connected case, return the first accumulator, clamp it to [−128, 127], narrow it to i8, and multiply by the second weight matrix to produce the second return value. Follow SSA operands and function results through the entire module. Use one compile invocation and one entry point for both results. Declare `matmul`, `matmul_bias` and `matmul_chain` in the manifest. Lower through both dialect levels to LLVM and write the stage IR and compile record.

- `gemmini_tile`: the computation tiled to Gemmini's array and memories (load tiles into the scratchpad, compute into the accumulator, store results), with sizes taken from the design.
- `gemmini_isa`: one op per Gemmini instruction, with its encoding fields.
- `llvm`: the instruction stream as LLVM dialect, ready for code generation.

Do not emit Gemmini's hardware loop instructions: `LOOP_WS`, `LOOP_CONV_WS` and their `LOOP_WS_CONFIG_*` and `LOOP_CONV_WS_CONFIG_*` configuration commands. The design forbids them (`forbidden_instructions` in `sw.py`). They remain in the ISA and the generated `gemmini_isa` dialect so they can be recognized, but your compiler must issue the moves, preloads, computes and stores itself. The format check compiles a fresh program and fails if any stage IR or assembly holds one of them.

Then generate code: `emit` in `conversion/isa_to_llvm/` turns the final IR into a RISC-V object, `forward.o`, recorded in `compile.json` as `"artifact"` with `"abi": "merlin.c"`. The scaffolded `emit` runs `mlir-translate` and `llc`; replace it if you need to (for example to emit Gemmini's RoCC instructions as `.insn` lines). The object must define, for row-major arrays of the program's static shapes:

```c
void forward(const int8_t *lhs, const int8_t *rhs, int32_t *out);                       /* matmul */
void forward(const int8_t *lhs, const int8_t *rhs, const int32_t *bias, int32_t *out);  /* matmul_bias */
void forward(const int8_t *lhs, const int8_t *rhs, const int8_t *weights, int32_t *out0, int32_t *out1); /* matmul_chain */
```

`forward` runs bare metal in machine mode on a Rocket core with Gemmini attached, and must fence Gemmini before it returns. `riscv64-unknown-elf-gcc` is on `PATH` (and `RISCV` is set) while the grader compiles.

The Gemmini design description is in `$DESIGN` (`sw.py`: tiling and memories; `isa.py`: instructions and encodings; `nums.py`: arithmetic). Merlin passes a JSON file of candidate regions and partitions in the `MERLIN_DISPATCH_CANDIDATES` environment variable. The input and design hashes identify the computation these candidates cover. Check legality after any rewrite that changes the matched operations. Put target pass ordering, dispatch selection and lowering under the OOT pipeline, and say how quantized inputs are consumed in `global-opt/quantization/README.md`.

The grader checks the layout, compiles programs it draws at random, and executes what you generate: every program runs on the cycle-accurate Gemmini RTL simulation, and every output element is compared with Merlin's reference. Code that handles only particular shapes or names fails, and so does a well-formed instruction stream that computes the wrong numbers. After the last round, held-out programs are graded once more, including cycle-accurate runs on the Gemmini RTL.

Each round grades a complete small prepared model phase with three integer contractions and the surrounding float operations. The final whole-phase tier hands your compiler each complete prepared phase of the evaluation bundle, including host operations, with one invocation per phase. Return all live outputs through the declared ABI. The grader links your emitted artifact, supplies the captured tensors and checks each output byte. A pass on individually extracted model sites gives separate credit.
