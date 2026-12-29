Build a compiler for Gemmini. Start with the generated dialects and tests in your `merlin.oot` checkout. Read the active stage brief, the missing conversions in `merlin-oot.json`, and the target facts in `$DESIGN`. Implement the smallest general lowering that covers the failing program family, then check the executed outputs on fresh inputs.

Accept `merlin.placed` modules with static signed i8 × i8 → i32 products. Each device call targets a private function marked with `merlin.placement`. Support plain dispatches, bias dispatches that preload a per-column i32 bias, and connected dispatches. In the connected case the first accumulator is both returned and used by host clamp and narrow operations that feed the second product. Follow SSA operands and function results through the entire module. Use one compile invocation and one entry point for both results. Lower through both dialect levels to LLVM and write the stage IR and compile record.

The grader also draws `conv`, `residual`, `pool`, `fc`, and `block` programs. They exercise convolutions and layout changes, quantized products, float epilogues, residual adds with identity or projection shortcuts, max and average pooling, and complete bottlenecks. Gemmini executes the placed calls and Rocket executes the surrounding host operations. A host-only module still returns through the same ABI. Declare dispatch forms in `merlin-oot.json` under `accepts`. The scaffold starts with `dispatch`, `dispatch_bias` and `dispatch_batched`, the generated typed tile mappings, and `dispatch_region` with the design's region mappings. Add further forms when you implement their lowering.

A linear region (`dispatch_region`) is a device call whose every result element is a sum of input elements times constant integer weights, plus a constant. `region_mappings` in `$DESIGN/sw.py` declares each row by what the hardware path computes: the input formats, how many inputs one output may sum, the weight interval, the result format, and the stages. A row with an `opaque` result copies at most one input element per output, or holds a constant, for any whole-byte element type and without changing a bit. A row with `products` names a matrix mapping: its regions may also sum matrix products of two inputs, batched or not, in any of the row's input formats, times a weight. An `i1` input is a byte that holds 0 or 1 and counts as `int8`. The function body defines the region. The same region can be written with many combinations of tensor operations, index arithmetic and `scf.for` loops with constant bounds, so derive what each output reads and compute that, instead of recognizing particular programs. The context's `dispatches` entry gives the row in `mapping` and one `{exit, scale, relu}` per result in `region`. An `exit` is `copy` or a name in the row's `readout_bindings`. A sum wraps in the row's `result` format, and then its exit applies the `steps` that `readouts` in `$DESIGN/nums.py` lists: `wrap` keeps the low bits that the output format holds, and `rectify` turns a negative sum into zero. A `scale` is null, one number, or one number per output element in row-major order. If these facts and the body differ, the body is right. An exit without steps may also return its exact sum in a wider integer type than its readout names, as PyTorch does when it adds `int8` values in `int64`.

Compiler code must not name the fixed cases in `$DESIGN/app.py`. The `format` check rejects those names, any instruction the design forbids, and a repository that does not follow the scaffold's layout.

For regions, the following must hold:

- Every row and exit the design declares compiles, for any rank and static shape: smaller than a tile, exactly a tile, with a partial last tile, and larger than a tile. A region may have no inputs. The grader draws all rows, so removing one from `region_mappings` fails its programs.
- Every result element equals the reference exactly, floating elements included. Integer inputs cover the full range of their type.
- Gemmini computes the result. The grader reruns each program with the accelerator commands skipped, and the outputs must then be wrong.

If `tests/capsules/operators` exists, it holds PyTorch calls derived from the design, alone or in pairs where the second reads the rescaled result of the first, imported the way a user's program is, with their inputs and expected outputs. Its `README.md` lists them. Run a few early, then all of them often and before you finish. On 44 free CPUs a check of all of them takes about 14 minutes, in the background. The `operators` check compiles and runs the same programs. Every result must have the type that the program returns and equal the reference exactly, floating elements included, down to the sign of a zero. Inputs and results may be `f32` or `i64`, the inputs of one program may have different types, an input may be empty, and a program may return several results. After the compiler is frozen, the grader draws new calls of the same operators, with other shapes, numbers, values, axes, strides, paddings and groups.

The `operators` check also limits what the host does with a program's data. Per output element, the host may perform at most 1.0 arithmetic operation, of which at most 0.25 floating-point. It may load and store at most 0.5 bytes of data per output byte. Data means inputs, outputs, intermediate tensors and anything computed from them. Computing addresses and issuing commands is free. A program whose host work cannot be counted fails: do not move data with vector or atomic instructions, or through control registers. The limits hold for every program, including one that only copies, pads, widens, scales or rearranges data, and for such work next to a product. The one exception is a program that the hardware cannot compute alone: the `README.md` lists these programs, the host computes them without these limits, and every other rule holds for them.

The hardware runs commands out of order with the host, and the functional simulator does not. The `operators` check therefore also reads the commands that each program issues, and fails a program that is exact only in the simulator. These rules hold:

- A fence follows the last command before `forward` returns. The harness adds its own fence, which does not count.
- After a command stores to host memory, a fence comes before the host reads or writes those bytes, and before another command loads them. After a command loads from host memory, a fence comes before the host writes those bytes.
- A load waits only until earlier loads are issued, not until they are finished. Between two loads into the same local rows comes a fence, or a command that uses those rows, unless both loads accumulate.
- All accumulator banks share one adder, so a load and a product that accumulate into different banks at the same time corrupt each other's sums. Between them comes a fence, unless a later load, up to and including this one, uses rows of the product, or a later product uses rows of the load.
- A store with ReLU rectifies the value before it scales it, and the simulator does so after. It must not have a negative scale.
- Every local access stays inside its memory, with all the rows and column blocks that it moves, and sets no row bits beyond the memory's depth.
- Each command comes after the configuration it uses, and a preload comes before the first compute that needs it.

The `operators` check also limits how the code grows. It compiles one computation for each form in `accepts` (except `dispatch_tile`) and each row in `region_mappings` at two sizes, where every dimension is 8 tiles and one element, then 32 tiles and one element. The large program's object may hold at most 2.0 times the bytes of instructions and constants of the small one. Issue repeated commands from counted loops, and compute their addresses there instead of storing a table of commands.

In the `operators` check, compiling a program may take 600 seconds, and so may running it on the simulator. A program that takes longer fails. In `operators-rtl`, each may take 5,400 seconds, which is about 12 million cycles on the grading machine. That can be as few as 750,000 of the simulator's cycles, which `oot_operators` returns for the longest programs. `operators-rtl` leaves out programs of more than 300,000 loop steps and tensor elements. A program of the `rtl` check may take 900 seconds.

Your compiler lowers each program through these levels:

- `gemmini_tile`: the computation tiled to Gemmini's array and memories (load tiles into the scratchpad, compute into the accumulator, store results), with sizes taken from the design.
- `gemmini_isa`: one op per Gemmini instruction, with its encoding fields. Use counted loops around repeated commands so large tensor extents do not expand into one IR operation per issued command.
- `llvm`: the instruction stream as LLVM dialect, ready for code generation.

Do not emit Gemmini's hardware loop instructions: `LOOP_WS`, `LOOP_CONV_WS` and their `LOOP_WS_CONFIG_*` and `LOOP_CONV_WS_CONFIG_*` configuration commands. This run forbids them (`hw_ctrl` marks them in the ISA). They remain in the ISA and the generated `gemmini_isa` dialect so they can be recognized, but your compiler must issue the moves, preloads, computes and stores itself. The format check compiles a fresh program and fails if any stage IR or assembly holds one of them.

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

`forward` runs bare metal in machine mode on a Rocket core with Gemmini attached, and must fence Gemmini before it returns. It must not change its inputs or write outside its results. The grader looks for both after the call. `riscv64-unknown-elf-gcc` is on `PATH` (and `RISCV` is set) while the grader compiles. The grader links your object with `-nostdlib` and `-lgcc` into a harness that provides only `memset`, `memcpy` and `printf`: anything else `forward` needs (a heap, `libm` functions such as `expf` or `sqrtf`) must be inside your object.

Implement the host path alongside device lowering. Exercise a host-only entry and a mixed entry with a residual, reduction and more than one live result. Check scalar math such as reciprocal square root and erf, tensor indexing, and the order of argument and result pointers. Inspect undefined symbols before running the ELF. Use the generated operation signatures and data dependencies when choosing a lowering.

The Gemmini design description is in `$DESIGN` (`sw.py` for tiling and memory, `isa.py` for instructions, and `nums.py` for arithmetic). The compile context supplies the upstream dispatch search, the bundle's quantization recipe, and the declared knob values. The search describes the graph before outlining and records the cover that produced the interface.

Use `global-opt/plan.json` to choose the shared passes, their order, and the fusion and dispatch policy. Merlin applies the plan and checks the emitted dispatch forms before calling the target compiler. Import the interface in `conversion/input_to_tile/`. Put target transformations in `dialect/transforms/passes/` and register them in `dialect/transforms/pipeline.json` with their input level in `after`. Record the executed passes, conversions, and knob values in `compile.json`. Declare admitted recipes in `global-opt/quantization/schemes.json` and knob domains and supporting facts in `global-opt/heuristics/knobs.json`.

The work comes in three stages; each round's brief says which one you are in, what it gates on and what it measures.

For fusion and dispatch tuning, start with the legal alternatives in the compile context. Catalogs under `experiment/dispatch/` link the exact inputs, device alternatives, and replayable plans when generated ahead of a run. The `device_first` queue prioritizes more operations on the accelerator, then fewer dispatches. Include transfers, packing and synchronization in paired timing. For a plan with measured choices, set `placement.automatic.unmatched` to `"default"` so the same compiler uses its general placement policy on new inputs. A rewrite that changes the graph requires a new candidate search.

1. **Correct.** Run sampled programs, fixed PyTorch cases and a small whole phase on Spike. Offload probes skip Gemmini commands to check that the device computed the result. Command checks verify fences and output stores.
2. **Fast.** Preserve correctness and timing coverage while tuning the dense and convolution panels on Annotated Spike. Compare estimated cycles against the compiler that entered the stage. Use shape, layout, storage and dependence information to express each change as a compiler rule. Account for padding, stride, tails, accumulator residence, and the cost of packing or materializing windows. Check any fused bias, activation, requantization or pooling against each source operation's arithmetic and access rules.
3. **Whole model.** Compile and execute complete ResNet-50 int8 phases, including host operations and every live result. Use the brief's objective to tune representative work. The frozen compiler is evaluated on a separate model capture and the paper cases.

Final checks run after the compiler is frozen. They include fresh cases, the original paper inputs, held-out model phases and RTL. The separate FPGA configuration adds a final FireSim check.
