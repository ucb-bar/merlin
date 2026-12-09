Build a compiler for the Gemmini accelerator, in the `merlin.oot` repository layout. Your workspace is that repository, already scaffolded with two dialect levels (`tile`, `isa`) and a generated ISA and an empty conversion chain.

Accept whole `merlin_iface` modules with static signed i8 × i8 → i32 products. Support plain dispatches, bias dispatches that preload a per-column i32 bias, and connected dispatches. In the connected case the first accumulator is both returned and used by host clamp and narrow operations that feed the second product. Follow SSA operands and function results through the entire module. Use one compile invocation and one entry point for both results. Lower through both dialect levels to LLVM and write the stage IR and compile record.

The grader also draws `conv`, `residual`, `pool`, `fc`, and `block` programs. They exercise im2col and layout changes, quantized products, float epilogues, residual adds with identity or projection shortcuts, max and average pooling, and complete bottlenecks. Gemmini executes the placed products and Rocket executes the surrounding host operations. A host-only module such as pooling still returns through the same ABI. Declare dispatch forms in `merlin-oot.json` under `accepts`. The scaffold starts with `dispatch` and `dispatch_bias` plus the generated typed tile mappings. Add further forms when you implement their lowering.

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

The Gemmini design description is in `$DESIGN` (`sw.py` for tiling and memory, `isa.py` for instructions, and `nums.py` for arithmetic). The compile context supplies the upstream dispatch search, the bundle's quantization recipe, and the declared knob values. The search describes the graph before outlining and records the cover that produced the interface.

Use `global-opt/plan.json` to choose the shared passes, their order, and the fusion and dispatch policy. Merlin applies the plan and checks the emitted dispatch forms before calling the target compiler. Import the interface in `conversion/input_to_tile/`. Put target transformations in `dialect/transforms/passes/` and register them in `dialect/transforms/pipeline.json` with their input level in `after`. Record the executed passes, conversions, and knob values in `compile.json`. Declare admitted recipes in `global-opt/quantization/schemes.json` and knob domains and supporting facts in `global-opt/heuristics/knobs.json`.

The work comes in three stages; each round's brief says which one you are in, what it gates on and what it measures.

For fusion and dispatch tuning, start with the legal alternatives in the compile context. Catalogs under `experiment/dispatch/` link the exact inputs, device alternatives, and replayable plans when generated ahead of a run. The `device_first` queue prioritizes more operations on the accelerator, then fewer dispatches. Include transfers, packing and synchronization in paired timing. For a plan with measured choices, set `placement.automatic.unmatched` to `"default"` so the same compiler uses its general placement policy on new inputs. A rewrite that changes the graph requires a new candidate search.

1. **Correct.** The grader checks the layout, compiles randomly drawn programs, and executes them against an independent reference. It tests offload by rerunning products on Spike with Gemmini commands skipped. It also checks the command stream for a final fence and full output stores. Each round runs a small whole model phase with three integer contractions and surrounding float operations on the cycle-accurate Gemmini RTL simulator.
2. **Fast.** Everything above stays a gate. Your code is now scored by its speed against the compiler the stage started from, on the same programs, with estimated cycles from Annotated Spike (a timing model of Rocket and Gemmini, much faster than the RTL). A program it cannot time counts as correct but is left out of the score, and the brief names it; a program it cannot run is judged on the RTL instead. A faster version is confirmed once on the RTL before it is accepted.
3. **Whole model.** Everything above stays a gate, and every phase of a real model (ResNet-50 int8) must also compile whole, one invocation per phase, including host operations, returning all live outputs through the declared ABI. The score is the speed of the model's own contraction sites on the operands it feeds them; its sections (each distinct block run once on its captured operands) and an estimate of the whole model's cycles are reported to you as well.

After the last stage, held-out programs, model layers and model phases are graded once more, including cycle-accurate runs on the Gemmini RTL; they decide nothing you can see during the run.
