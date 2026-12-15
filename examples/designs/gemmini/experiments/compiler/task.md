Build a compiler for Gemmini. Start with the generated dialects and tests in your `merlin.oot` checkout. Read the active stage brief, the missing conversions in `merlin-oot.json`, and the target facts in `$DESIGN`. Implement the smallest general lowering that covers the failing program family, then check the executed outputs on fresh inputs.

Accept `merlin.placed` modules with static signed i8 × i8 → i32 products. Each device call targets a private function marked with `merlin.placement`. Support plain dispatches, bias dispatches that preload a per-column i32 bias, and connected dispatches. In the connected case the first accumulator is both returned and used by host clamp and narrow operations that feed the second product. Follow SSA operands and function results through the entire module. Use one compile invocation and one entry point for both results. Lower through both dialect levels to LLVM and write the stage IR and compile record.

The grader also draws `conv`, `residual`, `pool`, `fc`, and `block` programs. They exercise im2col and layout changes, quantized products, float epilogues, residual adds with identity or projection shortcuts, max and average pooling, and complete bottlenecks. Gemmini executes the placed products and Rocket executes the surrounding host operations. A host-only module such as pooling still returns through the same ABI. Declare dispatch forms in `merlin-oot.json` under `accepts`. The scaffold starts with `dispatch` and `dispatch_bias` plus the generated typed tile mappings. Add further forms when you implement their lowering.

- `gemmini_tile`: the computation tiled to Gemmini's array and memories (load tiles into the scratchpad, compute into the accumulator, store results), with sizes taken from the design.
- `gemmini_isa`: one op per Gemmini instruction, with its encoding fields. Use counted loops around repeated commands so large tensor extents do not expand into one IR operation per issued command.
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

Implement the host path alongside device lowering. Exercise a host-only entry and a mixed entry with a residual, reduction and more than one live result. Check scalar math such as reciprocal square root and erf, tensor indexing, and the order of argument and result pointers. Inspect undefined symbols before running the ELF. Use the generated operation signatures and data dependencies when choosing a lowering.

The Gemmini design description is in `$DESIGN` (`sw.py` for tiling and memory, `isa.py` for instructions, and `nums.py` for arithmetic). The compile context supplies the upstream dispatch search, the bundle's quantization recipe, and the declared knob values. The search describes the graph before outlining and records the cover that produced the interface.

Use `global-opt/plan.json` to choose the shared passes, their order, and the fusion and dispatch policy. Merlin applies the plan and checks the emitted dispatch forms before calling the target compiler. Import the interface in `conversion/input_to_tile/`. Put target transformations in `dialect/transforms/passes/` and register them in `dialect/transforms/pipeline.json` with their input level in `after`. Record the executed passes, conversions, and knob values in `compile.json`. Declare admitted recipes in `global-opt/quantization/schemes.json` and knob domains and supporting facts in `global-opt/heuristics/knobs.json`.

The work comes in three stages; each round's brief says which one you are in, what it gates on and what it measures.

For fusion and dispatch tuning, start with the legal alternatives in the compile context. Catalogs under `experiment/dispatch/` link the exact inputs, device alternatives, and replayable plans when generated ahead of a run. The `device_first` queue prioritizes more operations on the accelerator, then fewer dispatches. Include transfers, packing and synchronization in paired timing. For a plan with measured choices, set `placement.automatic.unmatched` to `"default"` so the same compiler uses its general placement policy on new inputs. A rewrite that changes the graph requires a new candidate search.

1. **Correct.** Run sampled programs, fixed PyTorch cases and a small whole phase on Spike. Offload probes skip Gemmini commands to check that the device computed the result. Command checks verify fences and output stores.
2. **Fast.** Preserve correctness and timing coverage while tuning the dense and convolution panels on Annotated Spike. Compare estimated cycles against the compiler that entered the stage. Use shape, layout, storage and dependence information to express each change as a compiler rule. For convolution, compare direct window transfers with blocked matrix lowering. Account for padding, stride, tails, accumulator residence, and the cost of packing or materializing windows. Check any fused bias, activation, requantization or pooling against each source operation's arithmetic and access rules.
3. **Whole model.** Compile and execute complete ResNet-50 int8 phases, including host operations and every live result. Use the brief's objective to tune representative work. The frozen compiler is evaluated on a separate model capture and the paper cases.

Final checks run after the compiler is frozen. They include fresh cases, the original paper inputs, held-out model phases and RTL. The separate FPGA configuration adds a final FireSim check.
