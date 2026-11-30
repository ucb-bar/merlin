Build a compiler for the Gemmini accelerator, in the `merlin.oot` repository layout. Your workspace is that repository, already scaffolded with two dialect levels (`tile`, `isa`) and a generated ISA and an empty conversion chain.

Accept whole prepared modules with static signed i8 × i8 → i32 products. Support a plain product, a per-column i32 bias, and connected products. In the connected case, return the first accumulator, clamp it to [−128, 127], narrow it to i8, and multiply by the second weight matrix to produce the second return value. Follow SSA operands and function results through the entire module. Use one compile invocation and one entry point for both results. Lower through both dialect levels to LLVM and write the stage IR and compile record.

Also accept the layers of a quantized convolutional network, in the same prepared form a real model reaches you: `conv` (one quantized convolution layer: the int8 input's padding and im2col slices, transposes and concat, the int8 product, a float epilogue of activation scale, per-channel scale and bias, ReLU, and int8 quantization), `residual` (a 1×1 convolution, its bias, a residual add of an `f32` shortcut or of a 1×1 projection of the block input, ReLU; it returns the `f32` sum and its int8 quantization), `pool` (a 3×3 stride-2 max pool or a global average pool on `f32`, quantized to int8), `fc` (quantize `f32` features, one int8 product, float epilogue, `f32` logits) and `block` (a whole bottleneck: three convolutions, the shortcut, the residual add and ReLU, `f32` in and out). Declare all eight in the manifest's `accepts`: `matmul`, `matmul_bias`, `matmul_chain`, `conv`, `residual`, `pool`, `fc` and `block`. The products belong on Gemmini; the float epilogues, pools and layout changes may run on the Rocket core.

- `gemmini_tile`: the computation tiled to Gemmini's array and memories (load tiles into the scratchpad, compute into the accumulator, store results), with sizes taken from the design.
- `gemmini_isa`: one op per Gemmini instruction, with its encoding fields.
- `llvm`: the instruction stream as LLVM dialect, ready for code generation.

Do not emit Gemmini's hardware loop instructions: `LOOP_WS`, `LOOP_CONV_WS` and their `LOOP_WS_CONFIG_*` and `LOOP_CONV_WS_CONFIG_*` configuration commands. The design forbids them (`compiler_use` on their rows in `isa.py`). They remain in the ISA and the generated `gemmini_isa` dialect so they can be recognized, but your compiler must issue the moves, preloads, computes and stores itself. The format check compiles a fresh program and fails if any stage IR or assembly holds one of them.

Then generate code: `emit` in `conversion/isa_to_llvm/` turns the final IR into a RISC-V object, `forward.o`, recorded in `compile.json` as `"artifact"` with `"abi": "merlin.c"`. The scaffolded `emit` runs `mlir-translate` and `llc`; replace it if you need to (for example to emit Gemmini's RoCC instructions as `.insn` lines). The object must define, for row-major arrays of the program's static shapes:

```c
void forward(const int8_t *lhs, const int8_t *rhs, int32_t *out);                       /* matmul */
void forward(const int8_t *lhs, const int8_t *rhs, const int32_t *bias, int32_t *out);  /* matmul_bias */
void forward(const int8_t *lhs, const int8_t *rhs, const int8_t *weights, int32_t *out0, int32_t *out1); /* matmul_chain */
```

The layer families take one pointer per argument of the program's `forward`, in order, then one per result, with `f32` as `float`; for example:

```c
void forward(const int8_t *input, const int8_t *weights, const float *scale, const float *bias, int8_t *out);  /* conv */
void forward(const int8_t *input, const int8_t *weights, const float *scale, const float *bias,
             const float *shortcut, float *out0, int8_t *out1);              /* residual, identity shortcut */
void forward(const float *input, int8_t *out);                                /* pool */
void forward(const float *features, const int8_t *weights, const float *scale, const float *bias, float *out); /* fc */
```

A `residual` with a projection shortcut takes the block input and the projection's weights, scale and bias in place of `shortcut`; a `block` takes its `f32` input and each convolution's weights, scale and bias in order. Integer outputs are compared exactly, `f32` outputs exactly or within Merlin's float policy.

`forward` runs bare metal in machine mode on a Rocket core with Gemmini attached, and must fence Gemmini before it returns. `riscv64-unknown-elf-gcc` is on `PATH` (and `RISCV` is set) while the grader compiles. The grader links your object with `-nostdlib` and `-lgcc` into a harness that provides only `memset`, `memcpy` and `printf`: anything else `forward` needs (a heap, `libm` functions such as `expf` or `sqrtf`) must be inside your object.

The Gemmini design description is in `$DESIGN` (`sw.py`: tiling and memories; `isa.py`: instructions and encodings; `nums.py`: arithmetic). Each compile receives `--context FILE`, a JSON file Merlin writes: the candidate regions and partitions for dispatch (also in the `MERLIN_DISPATCH_CANDIDATES` environment variable), the quantization recipe of the bundle being compiled, and the values of your declared knobs. The input and design hashes identify the computation the candidates cover. Check legality after any rewrite that changes the matched operations. Merlin reads the hook files under `global-opt/` and checks each one: list your own passes in `global-opt/pipeline.json` (each must be reported in `compile.json`, in order), declare the quantization schemes your compiler consumes in `global-opt/quantization/schemes.json` and explain them in that folder's README, and declare tuning knobs with their domains and the facts they rest on in `global-opt/heuristics/knobs.json` (report the values you used in `compile.json`).

The work comes in three stages; each round's brief says which one you are in, what it gates on and what it measures.

1. **Correct.** The grader checks the layout, compiles programs it draws at random, and executes what you generate on the cycle-accurate Gemmini RTL simulation, comparing every output element with Merlin's reference. Code that handles only particular shapes or names fails, and so does a well-formed instruction stream that computes the wrong numbers. The products must run on Gemmini: the grader also runs product programs on Spike with every Gemmini command skipped, and a program that issues no Gemmini command, or whose outputs are mostly right without them, fails. It reads the Gemmini command stream of a few programs too, and fails one that returns without fencing Gemmini or leaves an output element unstored. Each round also grades a complete small prepared model phase with three integer contractions and the surrounding float operations, on the RTL.
2. **Fast.** Everything above stays a gate. Your code is now scored by its speed against the compiler the stage started from, on the same programs, with estimated cycles from Annotated Spike (a timing model of Rocket and Gemmini, much faster than the RTL). A program it cannot time counts as correct but is left out of the score, and the brief names it; a program it cannot run is judged on the RTL instead. A faster version is confirmed once on the RTL before it is accepted.
3. **Whole model.** Everything above stays a gate, and every phase of a real model (ResNet-50 int8) must also compile whole, one invocation per phase, including host operations, returning all live outputs through the declared ABI. The score is the speed of the model's own contraction sites on the operands it feeds them; its sections (each distinct block run once on its captured operands) and an estimate of the whole model's cycles are reported to you as well.

After the last stage, held-out programs, model layers and model phases are graded once more, including cycle-accurate runs on the Gemmini RTL; they decide nothing you can see during the run.
