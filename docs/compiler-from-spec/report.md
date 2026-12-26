# Compilers from a design description: report on the branch

2026-12-26. What is on this branch, what came out, and what is open.

| | |
| --- | --- |
| Branch | [`feat/compiler-from-spec`](https://github.com/ucb-bar/merlin/tree/feat/compiler-from-spec); the last commit that changes Merlin itself is `6a41aac0c` |
| Base | `refactor/incremental-migration` at `40d974445`, merged in |
| Size | 300 files, +25,953 −2,870; 21,500 of the added lines are in 118 new files |
| model2MLIR | The branch pins its `main` version (`91bca35`). The fix for sums in BF16 is published on [`feat/compiler-from-spec`](https://github.com/ucb-bar/model2MLIR/tree/feat/compiler-from-spec) at `0f98c6b` |
| Methodology | [methodology.md](methodology.md): why it is built this way, and the open points |
| Problems found and fixed | [hiccups.md](hiccups.md), by who owns the fix; open work in [todo.md](todo.md) |
| Try it | [test-runs.md](test-runs.md), from a new checkout to a graded compiler |
| Re-create the results | [reproduce.md](reproduce.md), the commands for the numbers of section 2 |
| Start reading | [docs/compiler-from-spec.md](../compiler-from-spec.md) |

## 1. What it does

A design description lists what the instructions of an accelerator compute. From this one list Merlin now derives three things:

1. **Placement:** which steps of a PyTorch program go to the device.
2. **Tests:** random programs of the listed operations, and small PyTorch networks.
3. **A graded task:** an AI author gets the description and an empty repository, writes the compiler for the device, and gets graded on correct results first and on speed second.

Placement and test generation have no code for a single design. A fourth design needs its own `spec` folder, a simulator that Merlin can start, and an experiment folder with its tasks. If it takes whole device programs like Atlas, it also needs a checker for them.

## 2. Results

Claude Sonnet 5.6 (medium effort) wrote all three compilers from an empty repository.

| | Gemmini | MX-Gemmini | Atlas |
| --- | --- | --- | --- |
| Number formats used | int8, int32 | FP8, BF16 | FP8, BF16 |
| Operations in the description | 25 | 36 | 50 |
| Entries in the compiler's own list (single operations, pairs of them, whole products) | 16 | 22 | 28 |
| Final grading | 165 of 165 programs | 182 of 182 | 161 of 161 |
| Speed against the reference compiler, first version | 0.65x | products 1.46x, vector operations 0.84x | 0.49x |
| After the performance stage | **1.32x** | **products 1.67x, vector operations 1.43x** | **2.34x** |
| Simulator | Spike with timing model | Spike with timing model | Penguin |

Speed is the cycle count of a reference compiler divided by that of the generated one. It was measured on 23 single operations and products (Gemmini), 8 products and 48 vector operations (MX-Gemmini), and 55 networks (Atlas). The reference compilers were written in this project for this comparison, and the author never saw them. They are not published and are no measure of the best possible code. [Re-create the results](reproduce.md) has the commands, and running them once more gave the same speeds. The performance stage was stopped by hand: it had converged for Gemmini and nearly for MX-Gemmini, but Atlas had only one round.

**A real model.** One decoder block of TinyLlama runs on all three designs, also at its real width of 2,048 channels. PyTorch computed the same block in the same formats (int8 or FP8), so the last row compares the compilers and the arithmetic, not the quantization:

| At 2,048 channels | Gemmini | MX-Gemmini | Atlas |
| --- | --- | --- | --- |
| Matrix products on the device | 100 % | 100 % | 100 % |
| Vector steps on the device | 0 %, it has no floating point | 100 % | 100 % |
| Conversions between formats on the device | 0 % | 0 % | 100 % |
| Result against PyTorch | equal in every bit | 9.1 % off | 24 of 25 device programs right, one 13.4 % off (6.2 % allowed) |

The two deviations come from how the arrays round over thousands of additions, not from wrong code. Up to 256 channels MX-Gemmini is within 0.3 % and every Atlas program is right. The FP8 blocks need a fix of model2MLIR that the branch does not pin yet. It is published on [model2MLIR's `feat/compiler-from-spec`](https://github.com/ucb-bar/model2MLIR/tree/feat/compiler-from-spec) (see section 6). The scripts are in [`examples/tinyllama-block`](https://github.com/ucb-bar/merlin/tree/feat/compiler-from-spec/examples/tinyllama-block), and [the guide](reproduce.md#4-the-tinyllama-block) tells how to run them.

## 3. Look at it

This needs no simulator and no RISC-V toolchain. The install takes about 5 minutes, mostly for PyTorch.

```sh
git clone -b feat/compiler-from-spec https://github.com/ucb-bar/merlin && cd merlin
git submodule update --init third_party/model2MLIR
uv venv && uv pip install --python .venv/bin/python -e '.[test]' -e '.[float-reference]' -e 'third_party/model2MLIR[coverage]'
export PATH="$PWD/.venv/bin:$PATH"

merlin design inspect examples/designs/atlas/spec         # instructions, memories and limits as Merlin reads them
merlin design aten --out out/modules/aten.json            # 191 computations against PyTorch's operators, 2 to 6 minutes
merlin design module-tests examples/designs/atlas/spec --aten out/modules/aten.json --out out/modules/atlas-0
```

The last command makes the test networks of a design and lists for each what stays on the host.

| To see | Open |
| --- | --- |
| What an operation looks like in a description | [`atlas/spec/isa_operations.py`](https://github.com/ucb-bar/merlin/blob/feat/compiler-from-spec/examples/designs/atlas/spec/isa_operations.py) |
| How placement uses it | [`compiler/placement/operations.py`](https://github.com/ucb-bar/merlin/blob/feat/compiler-from-spec/src/merlin/compiler/placement/operations.py) |
| How tests are drawn from it | [`testgen/isa`](https://github.com/ucb-bar/merlin/tree/feat/compiler-from-spec/src/merlin/testgen/isa), [`testgen/modules`](https://github.com/ucb-bar/merlin/tree/feat/compiler-from-spec/src/merlin/testgen/modules) |
| What an author is told and how the result is graded | `examples/designs/*/experiments/compiler-from-spec`: [Gemmini](https://github.com/ucb-bar/merlin/tree/feat/compiler-from-spec/examples/designs/gemmini/experiments/compiler-from-spec), [MX-Gemmini](https://github.com/ucb-bar/merlin/tree/feat/compiler-from-spec/examples/designs/mx_gemmini/experiments/compiler-from-spec), [Atlas](https://github.com/ucb-bar/merlin/tree/feat/compiler-from-spec/examples/designs/atlas/experiments/compiler-from-spec) |

**To grade a compiler or start a run**, follow [Test runs](test-runs.md) and the README in one of these three folders. It needs the simulator of the design, Claude Code and the Codex CLI (both logged in: the first writes the compiler, the sandbox of the second runs it for grading), and `merlin agent doctor` without a complaint. Builds of Spike differ from machine to machine, so accept your own once with `merlin oot sims --repin ENGINE`.

The generated compilers and the reference compilers are not in the branch.

## 4. What was patched in upstream code

This work found and fixed 35 faults that upstream has today, apart from the new parts. These can stop a compiler run:

| Fault | Hits |
| --- | --- |
| Casts and arithmetic in FP8, FP4 and BF16 do not compile for the host | MX-Gemmini, Atlas |
| A host function that frees several buffers in one place does not compile | all |
| Files that `merlin oot new` generates import Merlin, which the sandbox hides | all |
| An empty repository claims int8 products for a design that has none | MX-Gemmini, Atlas |
| Loading a design while another thread imports a module fails now and then | all |
| A compiler and its baseline are measured on different programs | performance stage |
| Two tiers or two image panels of a round write into the same folder | all |
| The grader for networks refuses BF16 and FP8 tensors | MX-Gemmini, Atlas |
| A sandbox that does not start counts against the compiler | all |
| A huge constant in generated code crashes the grader | all |
| Grading a round again after an interruption stops | all |
| A compiler that hangs ends the whole run instead of failing its round, and its processes keep running | all |
| A list of hidden paths with one inside another stops every compile | all |
| The check of a lowered program refuses products that PyTorch computes in int32 | Gemmini |

The full list with commits is in the work log, section "Patched relative to upstream" ([hiccups.md](hiccups.md#patched-relative-to-upstream-12-26)). Some small fixes are also ready as a pull request of their own ([`fix/effects-receipts-and-runs`](https://github.com/ucb-bar/merlin/tree/fix/effects-receipts-and-runs)). One of them, a seed that a grader shows to the author, is not on this branch.

## 5. Checks before publishing

| Check | Result |
| --- | --- |
| New clone from GitHub at `6a41aac0c`, set up only by the README | The three example commands work, the lowered program gives bit-exact results, and all three designs load. In a second one at `2c29a4d52`, the install, the test sets of all three designs and Merlin's tests also worked by the guide for test runs: 3,611 tests passed. Seven failed: the same four proofs, and three for a setting that the guide now names |
| Merlin's test suite at `fe2d3cfe1`; compiler, verification and contract tests again at `6a41aac0c`, the last commit that changes Merlin itself | 3,708 passed, 4 failed; none failed in the second run. The four are proofs with time limits of a few seconds. On our machine they fail on the base branch, too |
| The three tuned compilers, graded again on the merged branch at `c632b5892` | all programs right: 138 for Gemmini, 168 for MX-Gemmini, 169 for Atlas, and no finding in the command streams. Speeds as at the end of the trial: 1.32x, 1.67x and 1.43x, 2.28x on the networks of the final grading. At `6a41aac0c` the networks of all three and the operations and products of Gemmini and MX-Gemmini were graded once more, with the same cycle counts |
| TinyLlama block captured with the published model2MLIR branch (`0f98c6b`), FP8, 64 and 2,048 channels | same program, weights and reference outputs as in the runs of section 2 |
| Final gradings, speeds and the TinyLlama block again by the [guide](reproduce.md), the block in a third new clone | 167, 182 and 161 programs, all right; the speeds of section 2; the same errors and cycles for the block. Only Gemmini at 2,048 channels was not run again, at 64 channels it is equal in every bit |
| Setup check (`merlin agent doctor`) at `4ff8d4fa2` | ready for all three designs, with the Spike builds of our machine accepted |
| Start of a run at `4ff8d4fa2` | works for the functional stage (Gemmini, stopped after 12 minutes, author writing and testing its first code) and the performance stage (Atlas, stopped after 15 minutes, starting compiler graded, author testing changes) |

Independent AI agents also checked the branch. None of them had written the part that it checked:

| Task | Result |
| --- | --- |
| Follow the guides word for word | 11 problems, 10 fixed and one in part (see below) |
| Check the merge with upstream | nothing lost or duplicated |
| Compare random int8 convolutions with PyTorch | programs that did not compile, and windows that were not found; fixed |
| Attack the rewriting of integer products with random programs | 9 faults, two of them reached by ordinary PyTorch programs; 7 fixed, 2 left that no known PyTorch program reaches |
| Review the code | 9 findings. The largest: a run could not go on after an interrupted Atlas grade, a hanging compiler ended the run, uint8 factors gave wrong numbers, and network tests passed with a missing tile. Fixed, except that a compiled program that hangs in the simulator still ends the run |
| Review the fixes that followed from these checks | no wrong numbers from the fixes themselves. Fixed: int8 sums in int16 or int64 had stopped reaching the device, a hang did not name its program, a killed background job left its compiler running, a malformed `compile.json` ended the grading. Following up one crash of a random program showed an older fault with wrong numbers (a ReLU lost next to a constant near 2^31), fixed as well |
| Check the numbers and links of this report and of the PR text | 21 statements corrected |

## 6. What is open

**Can give wrong results or a wrong picture**
- **No RTL runs.** Spike runs one command after the other, so it cannot show a missing fence. The tuned compilers overlap a lot of work.
- **Networks are compared with a tolerance** of 1/16 for each output and each tile on MX-Gemmini and Atlas. One wrong number can pass, and so can a missing row or column whose numbers are less than about half as large as the others. On Gemmini, integer results have to be equal. Random programs are compared element by element.
- **Graded networks are mostly known to the author.** Only the random mixes change with the seed. Drawn programs are new every time.
- **BF16 sums in captures.** The pinned model2MLIR adds up `mean` and `sum` in BF16, which stops growing after a few hundred terms. The fix is published on [model2MLIR's `feat/compiler-from-spec`](https://github.com/ucb-bar/model2MLIR/tree/feat/compiler-from-spec), one commit on top of `main`. It still has to go into `main`, and Merlin then has to pin it. Without it, the FP8 blocks of TinyLlama are wrong at 2,048 channels. The compiler runs do not need it.

**Costs speed**
- **MX-Gemmini:** the host transposes weights inside the measured part of the graded networks, and converts BF16 to FP8, since the accelerator does so only with block scales. The second takes 82 to 91 % of the TinyLlama block at 64 to 256 channels.
- **Gemmini:** the generated code has no loops, so the TinyLlama block at real width takes 45 minutes to compile.
- **Atlas, large matrix products:** the tuned compiler is slower than the reference on seven products (0.36x to 0.95x), six of them about as large as the device memory or larger. The 2.34x includes them. The speed test in the guide leaves out five of them, so a new run would not see this.
- **Atlas, real model:** transfers take 88 to 97 % of the TinyLlama block.

**Setup**
- `merlin agent doctor` reports missing settings one at a time, and does not notice a missing `socat` or a wrong path to a seed compiler.

**Not started**
- Block-scaled formats on MX-Gemmini (FP8 with scales, FP4, FP6) in a compiler run.
- Removing repeated writes of the same configuration in Merlin.

The ordered list of work is in [todo.md](todo.md).
