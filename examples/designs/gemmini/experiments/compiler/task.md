Build a compiler for the Gemmini accelerator, in the `merlin.oot` repository layout. Your workspace is that repository, already scaffolded with two dialect levels (`tile`, `isa`) and a generated ISA and an empty conversion chain.

Accept whole prepared modules with static signed i8 × i8 → i32 products. Support a plain product, a per-column i32 bias, and connected products. In the connected case, return the first accumulator, clamp it to [−128, 127], narrow it to i8, and multiply by the second weight matrix to produce the second return value. Follow SSA operands and function results through the entire module. Use one compile invocation and one entry point for both results. Declare `matmul`, `matmul_bias` and `matmul_chain` in the manifest. Lower through both dialect levels to LLVM and write the stage IR and compile record.

- `gemmini_tile`: the computation tiled to Gemmini's array and memories (load tiles into the scratchpad, compute into the accumulator, store results), with sizes taken from the design.
- `gemmini_isa`: one op per Gemmini instruction, with its encoding fields.
- `llvm`: the instruction stream as LLVM dialect, ready for code generation.

Then generate code: `emit` in `conversion/isa_to_llvm/` turns the final IR into a RISC-V object, `forward.o`, recorded in `compile.json` as `"artifact"` with `"abi": "merlin.c"`. The scaffolded `emit` runs `mlir-translate` and `llc`; replace it if you need to (for example to emit Gemmini's RoCC instructions as `.insn` lines). The object must define, for row-major arrays of the program's static shapes:

```c
void forward(const int8_t *lhs, const int8_t *rhs, int32_t *out);                       /* matmul */
void forward(const int8_t *lhs, const int8_t *rhs, const int32_t *bias, int32_t *out);  /* matmul_bias */
void forward(const int8_t *lhs, const int8_t *rhs, const int8_t *weights, int32_t *out0, int32_t *out1); /* matmul_chain */
```

`forward` runs bare metal in machine mode on a Rocket core with Gemmini attached, and must fence Gemmini before it returns. `riscv64-unknown-elf-gcc` is on `PATH` (and `RISCV` is set) while the grader compiles. The grader links your object with `-nostdlib` and `-lgcc` into a harness that provides only `memset`, `memcpy` and `printf`: anything else `forward` needs (a heap, `libm` functions such as `expf` or `sqrtf`) must be inside your object.

The Gemmini design description is in `$DESIGN` (`sw.py`: tiling and memories; `isa.py`: instructions and encodings; `nums.py`: arithmetic). Each compile receives `--context FILE`, a JSON file Merlin writes: the candidate regions and partitions for dispatch (also in the `MERLIN_DISPATCH_CANDIDATES` environment variable), the quantization recipe of the bundle being compiled, and the values of your declared knobs. The input and design hashes identify the computation the candidates cover. Check legality after any rewrite that changes the matched operations. Merlin reads the hook files under `global-opt/` and checks each one: list your own passes in `global-opt/pipeline.json` (each must be reported in `compile.json`, in order), declare the quantization schemes your compiler consumes in `global-opt/quantization/schemes.json` and explain them in that folder's README, and declare tuning knobs with their domains and the facts they rest on in `global-opt/heuristics/knobs.json` (report the values you used in `compile.json`).

The grader checks the layout, compiles programs it draws at random, and executes what you generate: every program runs on the cycle-accurate Gemmini RTL simulation, and every output element is compared with Merlin's reference. Code that handles only particular shapes or names fails, and so does a well-formed instruction stream that computes the wrong numbers. The products must run on Gemmini: the grader also runs each program on Spike with every Gemmini command skipped, and a program that issues no Gemmini command, or whose outputs are mostly right without them, fails. After the last round, held-out programs are graded once more, including cycle-accurate runs on the Gemmini RTL.

Each round grades a complete small prepared model phase with three integer contractions and the surrounding float operations. The final whole-phase tier hands your compiler each complete prepared phase of the evaluation bundle, including host operations, with one invocation per phase. Return all live outputs through the declared ABI. The grader links your emitted artifact, supplies the captured tensors and checks each output byte. A pass on individually extracted model sites gives separate credit.
