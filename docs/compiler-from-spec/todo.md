# Open work for Gemmini, MX-Gemmini and Atlas

Numbers such as T43, B8 or R5 refer to the [list of problems](hiccups.md).

**How to read it.** *The author* is the AI agent that writes a compiler. *The user* is the person who directs the work. Commits without a repository are Merlin commits on this branch, except for those marked †, which exist only on development branches. Other branches without a link are development branches too. Those that hold a fix are merged into this one, unless the row says otherwise. Paths that start with `tools/`, `tmp/`, `compilers/`, `reference/`, `reports/`, `bin/`, `ext/` or `tinyllama/` are in the workspace of the experiments, not in this repository; `tools/_host_abi.py` and `tools/_placed_calls.py` are files of a generated compiler.

## 1. Remove repeated CSR writes in Merlin (user, 12-25; start after the running compiler runs)
**Goal.** A device keeps its configuration in CSRs until a command overwrites it. The compiler should know that state and use it. A Merlin pass looks at every command that writes a CSR and removes one that writes the values already there.

**Gain, measured.** Four back-to-back FP8 tiles on MX-Gemmini: 1,235 to 1,113 cycles on Spike's timing model, and 1,397 to 1,251 on the RTL with every bit right (one draw, before the RTL was dropped). Two tiles: 836 to 831. One tile: no change.

**Why it is not done today.** The task texts of the experiments forbid it: "each dispatch has to establish every CSR value that its operation reads, whatever ran before it". That sentence was ours, to keep each routine correct on its own. It is not a hardware rule. Delete it in the same change. The three files are on development branches; the instructions of `compiler-from-spec` no longer say it:
- `examples/designs/mx_gemmini/experiments/compiler-fp8/task.md:27`
- `examples/designs/mx_gemmini/experiments/compiler-formats/task.md:42`
- `examples/designs/gemmini/experiments/compiler-tiles/task.md:25`

**What Merlin already has.**
- `src/merlin/contracts/isa/csr.py`, `CsrFile`: which registers a command writes (`writes`), the known state after it (`after`), and unknown values as `None`.
- `src/merlin/contracts/isa/operations.py`, `lower`: emits only the CSR writes that a sequence of operations still needs. Only the ISA test generator uses it.

**What can slip through.** These are the cases to get right before any write is removed:
1. **Side effects are declared on operations, not on instructions.** An MX loop that loads its own scales changes `scale_memory_settings`, and one with codebooks changes `codebooks`. A Gemmini loop changes `load_settings` and `store_settings`. All of these are in `csr_writes` of the operation in `isa_operations.py`. A pass that reads only the writes of single instructions misses them. Either the pass recognizes operations (`operation_of`), or the side effects move to the launching instruction.
2. **A command that Merlin does not know must count as writing everything.** So does a value known only at run time.
3. **One command writes several fields**, and some writes depend on another field (`unless`). A command goes only if all fields it writes already hold their values.
4. **The loop's own arguments are not CSRs** (`LOOP_WS_CONFIG_*`: bounds, addresses, strides). Never remove those.
5. **Unknown state at the entry of `forward`**, and at a point where control flow joins, unless all paths agree.
6. **Spike and RTL differ** for the codebook flag after a loop with its own codebooks. The state there has to stay unknown.

**Where.** On the generated ISA dialect (`<design>_isa`), over the calls of `forward` in order. The fields are still visible there; after the lowering to LLVM they are only register values. Host code between two calls issues no commands, so it does not change the state.

**Done when** the pass runs for Gemmini, MX-Gemmini and Atlas from their design descriptions without naming a design; a test fails for each case above if its handling is removed; the output of the saved compilers is bit-exact with fewer or equal cycles in every program; the lowering time is measured.

## 2. Placement must use the computation table (user, 12-25: "that's the whole point of the table")
**Problem, measured.** The operation rows of the ISA and the table of `merlin design aten` are read only by the test generators. Placement (`compiler/discovery`, `compiler/placement`) reads two hand-written lists in `sw.py` instead: `mappings` and `elementwise_mappings`. On the generated module tests the table finds 111 device steps on MX-Gemmini and 203 on Atlas, and placement takes 0 of both. On Gemmini it takes the int8 products (25) and nothing else. Of twelve single BF16 vector operations it takes none on any design, also not `torch.relu` on Atlas, which has a ReLU mapping: the matcher wants Merlin's own integer form of ReLU.
Scripts: `tools/table-vs-placement/`.

**State 12-25 21:20.** Parts 1 to 3 and 6 are done on `feat/placement-from-isa`; part 4 is there as a WIP commit. On the first module set Atlas went from 0 to 347 device calls and MX-Gemmini from 0 to 276; Gemmini has 65, products, moves with scale and pooling included. Still to do:
- Scaled FP8 packing and unpacking on Atlas as ISA rows (I35). Then delete `elementwise_mappings` and everything that reads it.
- Measure the table against placement again; the scripts import from the old place.
- Count executed instructions for Sonnet's compilers with `tools/coverage.py`.

**Parts.**
1. Move the recognizer (`testgen/support/lowering.py`) and `scope` to where the compiler can import them. Placement asks the operation rows which operation does a step, in which formats and sizes. `elementwise_mappings` goes away.
2. Accept operations with a tolerance (`nums.py`, 2 %) next to bit-exact ones, with the meaning of the computation as the reference.
3. Rules for computations made of others: `div` = `mul` + `reciprocal`, `silu`, `rsqrt` on Atlas, a batch of one as `matmul`.
4. Whole FP8 products by meaning, not only through a tile contract attached to the capture.
5. The formats of `app.py` decide what runs in BF16; today a capture leaves everything but the products in FP32.
6. Compiler tasks accept `dispatch_elementwise`, and the graders use the generated tests. The generator needs programs for Penguin, so that Atlas operations run at all.

**Done when** the count of steps that placement takes equals the count of the table on the module tests of each design, the results stay within the tolerances, and no program gets slower.

## 3. Smaller items
- **Block-scaled MX products as whole products (user, 12-26: later, not a concern now).** FP8 with scales, FP4 and FP6 still reach a compiler as tiles that Merlin cuts. As whole products they need four operands, codes and scales of both matrices, about 150 lines; FP6 needs two more. Then the tile path can be deleted. Goes together with the work on MX scaling.
- **Upstream studies that capture one tile of a model.** `testgen/workload/{contraction_case,contraction_tiles,corpus_cases,study_*,tile_references}.py`, `testgen/quantization/floating.py`, `testgen/eqsat/rows.py` (about 1,700 lines, `merlin design contraction-case|corpus|study-*|eqsat`), `examples/designs/atlas/experiments` and the notebooks 01a, 02, 02b and 05. Merlin hands over whole products now, so a plain tile captured that way stays on the host. No compiler run and no grader uses them. Left alone in this round; remove or change them together with the tile path of the block-scaled formats. The pilot configurations of Atlas and MX-Gemmini (`run-pilot.json` with its `task.md`) and the notebooks 02, 02a, 02b and 03 also still name a tile level.
- **Merlin's low-level library for OOT compilers (user, 12-26: TODO, not part of the bugfix PRs).** An OOT compiler can import `merlin.compiler.target.*` only in a run with `compiler_profile: optimized`. The trial runs had no profile, so each author wrote its own scheduling. Open: whether this becomes an official interface, and what it gains (not measured). It has only a systolic family; Atlas does not qualify (no accumulator).
- **Placing ISA rows with named step inputs (user, 12-26: later, not a concern now).** Today such rows are described and tested, but not offered to a compiler. Placing them takes one optional attribute `inputs` on the placed function, about 110 lines. The patch is in `tmp/gaps/merlin-g-steps/placed-inputs.patch`.
- Transposes of program inputs: now part of 5.1.
- **More optional checks of a design description (user, 12-26: may be added).** `merlin design isa-tests` stays and is marked as optional: it verifies the description, not a compiler. Later passes for verification can join it.
- The performance stage of `compiler-formats` (all MX formats) still uses the RTL as a gate. Change it to Spike before it runs again.
- The host cutting and joining of matrices of several tiles dominates those programs. See I6 in the [list of problems](hiccups.md).

## 4. Plan: full operation coverage and speed (12-26)
Item 2 above is done except for what is listed here: the old list is deleted, scaled FP8 conversions are rows, and the table was measured against placement again.

**Where we are**, measured on `452c8664a`:

| | Atlas | MX-Gemmini | Gemmini |
|---|---|---|---|
| ATen operators the device can run (590 are linked to a computation, about 115 of them only move data) | 144 | 119 | 23 |
| Networks with no arithmetic left on the CPU, newest set | 40 of 46 | 33 of 41 | 17 of 25 |
| Steps on the CPU although the tables have them (single numbers stay there on purpose) | 19 | 5 | 2 |
| Steps on the CPU because no operation does them | 0 | 11 | 20 |
| Accelerator instructions in the code of Sonnet's compilers | 44 of 53 (round 0) | 15 of 38, all 14 vector functions | 8 of 24 |

**Step 1, a base to build on.**
- Done 12-26: the user decided that this branch replaces pull request 87 (S7); upstream `40d974445` is merged (S6); model2MLIR is pinned to its published main version (S8).
- Cut the branch into pull requests: ISA description, table, test generation, placement, graders, runtime fixes.

**Step 2, compilers that use what the branch offers.** Sonnet's MX-Gemmini and Atlas compilers still take products as tiles, and the Atlas one takes no scales.
- Merge the final branch into `exp/whole-products` and `exp/whole-products-mx`. MX still needs speed tiers and a check of the seed.
- Take the Atlas reference that moves only the used rows. Make new Atlas network sets with the two CNN networks (C21).
- Run Sonnet on both, then count the instructions again with `tools/coverage.py`, Atlas included.

**Step 3, more operations, cheapest first.**
1. Count reductions made of others (I44): 11 operators, no new hardware description.
2. `reduce_mean` and `reduce_variance` as a sum and a multiplication: 12 operators.
3. The steps that Atlas leaves on the CPU although it has them (I40).
4. Masks (I45): `select` is missing in 51 operators.
5. Moves (I31, I46): the transposer of Atlas, transposed factors on Gemmini. Count moves as host work first, so that the gain shows.
6. Convolutions (R8, I23): keep window and strides next to the product, then depthwise convolutions and the convolution loops of MX-Gemmini.
7. On the CPU for good: FFT, random numbers, `lgamma`, bit operations, and floating point functions on Gemmini.

**Step 4, speed, by measured gain.**
1. Whole products: 2.39x on MX-Gemmini, 1.38x on Atlas and 2.04x with used rows only (reference compilers).
2. Fewer trips to memory (R5): over 99 % of the cycles of `atlas-perf` were transfers.
3. One host loop for each conversion instead of six (I6): 97 to 32 instructions for each number.
4. Depthwise convolutions (I23): 40 % of the instructions of all 37 MX networks.
5. Repeated CSR writes (item 1): about 10 % on four tiles in a row.

**Step 5, check it on a real model.** Run the TinyLlama block again with the new compilers, now with vector operations on the device, and widen it from 256 to 2,048 channels.

**Later:** block scales, the requantizer and codebooks of MX-Gemmini; RTL runs (R15); NVDLA as a test of generality (R16).

**Done when** every step that the tables give to a device is placed or has a written reason, each instruction that a compiler may use occurs in a checked program, and no program needs more cycles than before.

## 5. After trial run 1 (user, 12-26)
The order is the proposed order of work.

### Next steps
1. **Transposes of weights and inputs before the model (Merlin).** On MX-Gemmini the host transposes the second factor of a product one number at a time inside the counted model, about 7 cycles per number. By estimate that is 60 % or more of the cycles in 12 of 37 networks. Preparation does not count (user, 12-25), so `runtime/pre_model.py` should take these transposes as it takes the conversions of formats. Transposes of computed values stay in the model. Gemmini has the same for inputs (`attention_scores`, `nearest_negative`). *Done when* no network transposes a weight or an input inside the counted part, all results are unchanged, and the networks of both Gemmini designs are measured again.
2. **Go on with the Atlas performance run.** It was stopped after one graded round (2.34x the reference) and has the most left to gain. *Done when* it stops by itself, and no network is slower than with the compiler of 12-25.
3. **New networks for each seed.** The seed changes only the random mixes, so 31 of 33 (Gemmini), 41 of 50 (MX-Gemmini) and 35 of 55 (Atlas) of the final networks are ones that the author has. Let the seed draw sizes, weights and inputs, too. *Done when* no graded network is byte for byte one of the author's.
4. **RTL runs of the three tuned compilers.** Spike runs one command after the other, so it cannot show a missing fence or a wrong order of overlapping commands. The performance stage added a lot of overlap. Waits for the user's go-ahead, since RTL is off for now.

### What limits speed
5. **Functions that stay on the host core of the Gemmini designs.** `gelu_layer` hardly gained because of `tanh`. MX-Gemmini could make `tanh` from its `exp` and `rcp`; check the accuracy first. It has nothing for `sin`, `cos` and `log2`, and Gemmini has no floating point at all.
6. **Conversion of computed values to FP8 on the host (MX-Gemmini).** In `relu_feed_forward` the second product reads the result of the first, and the core converts it. Find out whether the accelerator can store a result as FP8 itself.
7. **Small Atlas networks slower than on 12-25**, by 1.1 to 1.8 times: `max_pool`, `softmax`, `rms_norm`, `time_features`, `matmul_edges_32x32x32`, `mix_0`, `mix_1`, `mix_2`, `mix_6`, `mix_10`, `mix_11`. Building masks and turning vectors on the scalar core costs most there. Part of step 2.
8. **Atlas programs above 960 KiB** use the slow path through DRAM. The same path is taken without a message if the fast one raises an error; it should at least be reported.
9. **MX-Gemmini networks slower than on 12-25**, by 1.5 to 6 %: `max_pool`, `mix_6`, `rms_norm`, `matmul_edges_32x32x32`, `mix_4`. Gemmini: `matmul_edges_16x32x2`, `matmul_edges_15x31x1`, `nearest_negative` and `log_mel`, by at most 2 %.

### Benchmarks
10. **A real model. Done for one block of TinyLlama (12-26)**. Its scripts are in `examples/tinyllama-block`. Missing: a check of the answers of a whole model.
11. **Networks in the speed score of the Gemmini designs.** Their score has only single products and operations; the networks were timed by hand afterwards.
12. **An outside yardstick.** The score is relative to reference compilers written in this project. Add the share of the peak rate that each product reaches, and for Gemmini the hand-written library of upstream.

### From the TinyLlama block
13. **Loops in Gemmini's generated code.** One set of commands for each tile makes the real width too large to compile (T40). *Done when* the block at 2,048 channels compiles in minutes.
14. **Second matrix array of Atlas for computed factors** (T38). Remove negative zeros after the conversion to FP8. *Done when* both arrays work in the TinyLlama block and its image at 2,048 channels is within the tolerance.
15. **Conversion of BF16 to FP8 on MX-Gemmini** (T36, also item 6). The accelerator only converts with block scales, so the answer to item 6 is: not without them. Decide whether block scales come next, since this is 80 to 90 % of the block's cycles.
16. **Choice of the scales for plain FP8** (T35) as a step of the quantization, with the limit of each design, and test networks with weights of a real model.
17. **Scales of int8 weights before the model** (T41).

### After publishing the branch (12-26)
18. **Get the BF16 sum into model2MLIR's `main`** (T34). Published 12-26 as `0f98c6b` on [`feat/compiler-from-spec`](https://github.com/ucb-bar/model2MLIR/tree/feat/compiler-from-spec). The pinned version adds `mean` and `sum` of BF16 numbers in BF16, which is wrong for long tensors. Needs a pull request in model2MLIR, then a new pin in Merlin. *Done when* the TinyLlama block passes the import at 2,048 channels with the pinned version.
19. **Heap of programs without an accelerator** (T42, B8). It is fixed at 1 MB, and a full heap ends in a trap without a message. A larger one costs time on the RTL. Decide where the size belongs. No compiler run needs it.
20. **Report of `module-tests` lists too much as host work.** A convolution with channels last (`conv_2d_nhwc_hwcf`), a depthwise one and the ReLU after them are listed for Gemmini, and maximum pooling for MX-Gemmini and Atlas, although placement gives them to the device. By the report, `pointwise_conv` and `depthwise_conv` (Gemmini) and `max_pool` (MX-Gemmini, Atlas) have nothing on the device; in the compiled programs each has at least one device operation. Only the report is wrong.
21. **Two proofs with a limit of five seconds** (`test_compact_defined_witness.py`) do not finish in time on a busy machine, upstream included. Give them a longer limit or a smaller case.
22. **Pull requests.** Decide whether the branch goes in as one or in the parts of a split by layer. The four fixes of `fix/effects-receipts-and-runs` can go first in any case; one of them (P20) is only there.
23. **Large products on Atlas** (T43, T44). Put the memory strain programs back into the speed test, then let the performance run go on (item 2). *Done when* the tuned compiler is not slower than the reference on any product.
24. **`merlin agent doctor`** (T51): report all missing settings at once, check the seed compiler and `socat`, and name the CLI that is missing.
25. **Convolutions with a window and a scaled result in one dispatch** (T54). Today a compiler gets either the window, with bias and scale as a step of their own, or one product with bias, ReLU and scale over copied patches. Decide on the form, then measure both on a compiler that has a direct convolution.
26. **Hanging programs** (T65). Tell a hanging simulation of the graded compiler from one of the baseline, give the build step a limit below that of the tier, and stop the author's background jobs with everything they started. Also check that a malformed `compile.json` fails the round and does not crash the grader (seen by reading, not tried).
27. **model2MLIR: uint8 comparisons and constant pads** (T68, T64). A comparison of uint8 numbers has to be unsigned, and a pad with a value other than 0 has to be converted.
28. **Sharper checks of networks** (T70, T72). Hold the tolerance for each row and column of a tile as well, relative to its own numbers plus an average row, and check a tile at the edge on its own; first measure that rounding does not fail it. Use the tolerance for each tile in Merlin's own check after placement too, and draw mixes in which an operator that is 25 % off still shows. Give the final grading a seed of its own, also without a seed in the run (T71).
29. **Modules without any work for the device.** Every design gets every module of the library that can be captured, whatever its ISA has (user, 12-25). Today each graded program has at least one device operation on all three designs (checked in the compile records, 12-26). For a design where that is not so, leave out a module only if nothing in it reaches the device, and name it in the report. Planned by the user, 12-26.
