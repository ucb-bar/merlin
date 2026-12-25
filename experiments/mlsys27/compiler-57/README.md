# Gemmini compiler: 57/57 device ops proven

This folder holds two compilers:

- **`submission/`** is the compiler to use (package b316ceb0b2fb80d9). A 2-hour Claude Phase 1 run wrote it, and Claude
  workers then extended it.
- **`evidence/from-scratch-541e6e1c/package/`** is what one 2-hour Claude Phase 1 run wrote alone, without a seed, hints
  or later edits (package 541e6e1c076e2f98). It shows that Phase 1 reaches 57/57 from the specification, the hardware
  facts and the public tests.

"Proven" for a device op means both:

- its case in the 193-overload harness (`../h193/`) passes the FULL definition: it runs on the device with exact output
  and passes the numerical, host-work and trace checks;
- every graded capsule credited to the op passes the release grader.

## Results (2026-12-24)

| Check | `submission/` | From scratch |
|---|---|---|
| Official grade, 57 device ops | **57/57** | **57/57** |
| Official grade with the November library | 57/57 | **47/57** |
| Core capsules, Spike | 320 of 321 | 320 of 321 |
| Scalability capsules | 111 of 111 | 111 of 111 |
| Operation suite (`../operation-suite/`), 319 cases, Spike | 319 of 319 | **316 of 319, 3 refused** |
| Operation suite before a copy narrowed its source, 315 cases | 315 of 315 | 313 of 315, 2 refused |
| Operation suite before the generator told arguments apart, 309 cases | 309 of 309 | 307 of 309, 2 refused |
| Operation suite before int64 results, 306 cases | 306 of 306 | 306 of 306 |
| Fresh random draw, seed 20261224 | 309 of 309 | 308 of 309, 1 refused |
| Fresh random draw with int64 results, seed 20261225, Spike | 315 of 315 | 312 of 315, 3 refused |
| Fresh random draw with axis subsets and the 45 form cases, seed 20261225, Spike | 360 of 360 | 357 of 360, 3 refused |
| 466 integer cases, Spike and Verilator | 466 and 466 | 466 and 466 |
| Independent stress test (`../stress/`), exact | 1,782 of 1,788 | 1,720 of 1,788 |
| Independent stress test, wrong answers | 0 | 0 |

- The missing core capsule is `SY_micro_model`, the one whole-model capsule. It is `unavailable` for both and is credited
  to none of the 57 ops.
- **Why the November library gives 47/57.** It is the previous version of the grading code. For a compiler that names its
  outputs by position, it renames the output in one table but not in the plan, and it does not handle several outputs.
  That fails 33 capsules of the from-scratch compiler, which 10 ops depend on. Commit `3b46b4aef` fixed this before the
  run, and the author was given the fixed rule. The same package passes all 33 with the current library. Both results are
  kept: `regrade/` (current library) and `regrade-november-library/`.
- The capsule half of the grade ran again with the current library for both compilers. The 193-overload half is the same
  run for both libraries.
- **The rows were measured on two packages.** The core capsules and the 319 op cases ran on the current `submission/`. The
  other rows ran on 19b10c76 or on packages between the two. The current package emits the same code and command buffer
  as 19b10c76 for all 321 public programs and all 193 programs of `../h193/`, so the official grade still holds.
- **Five whole models are exact.** A CNN, an MLP, a causal decoder, its decode step and a multimodal policy give the exact
  output on Spike with either compiler. They are the small models that Merlin's Phase 0 captures.
- Each compiler had its own stress seed. No author had seen the test, a seed or a result before.
- `regrade/verdict.txt` starts with "NOT PROVEN" because the harness also counts 136 host-only overloads. They are
  outside this claim.

## The from-scratch run

Run p12-m27f-claude-full-20261224T125003Z: Claude Opus 5.6, high effort, up to 6 helpers, on an AWS c8a.12xlarge.

- **Inputs.** The software specification, hardware facts, public capsules, the operation suite as a grading service and
  a brief of rules (`run/author-brief.md`). The brief has no lowering recipe. Earlier compilers, their logs, the harness
  and the suite's files were not visible to the author.
- **Time.** 57/57 and 306 of 306 after 1 h 44 min. The author edited until the 2-hour limit, so all grades above are for
  the final package. Its `REPORT.md` still says 56/57, because it was written before the last fix.
- **Hardware simulation.** 302 of the 320 core capsules produce code, and the other 18 are intended refusals. In the
  run's own grade, 283 matched on Verilator and 19 did not finish: they waited too long for a simulator slot or reached
  the time limit. Run again without a limit, all 19 match Spike (`l3/unlimited.csv`).
- **Workflow score.** The run is recorded as "not conformant", and that stands. The author used regular expressions and
  skipped some offered tools. But its task text did not state most of the scored rules, and our interface document
  recommended a regex parser. Three of the failed checks were detector errors. Future task texts state every scored rule,
  and the detectors and the document are fixed. The access check is marked "not clean", but each hit is the author reading
  or writing its own workspace.
- **A leak in the specification.** The evidence notes that this author could read named operations that passed the
  official harness, and gave the constant of the harness's `div.Scalar` case (2.0). They did not say how to lower
  anything. The notes are now removed.
- **An earlier launch stopped during setup**, because the stage lacked an input folder. The author had not started.

## What changed in `submission/` since daae760e

`evidence/frozen-general-19b10c76/fix-commits.txt` lists the commits.

- **Any scalar.** Integer tensors multiply and divide by any literal, such as 0.1 and 3. Both of those were checked on
  all 2^32 int32 values.
- **Boolean inputs** convert to integers and f32.
- **Huge scales.** A scale past int64 made Spike return a wrong sign. The hardware was right. The compiler now keeps
  literal scales in range.
- **Faster small float operations.** The quantized `div.Scalar` takes 661 warm Verilator cycles at 6 elements instead of
  2,802, and 1,808 instead of 3,228 at 64. All arithmetic and data stay on the device. Above 128 elements the code is the
  old one. At 16 elements or fewer a CPU loop is still faster.

The generated code is unchanged for all 413 public capsules that produce code and for 56 of the 57 op programs
(`compare_code.py`), so the earlier Verilator results hold for them. The changed program, `div.Scalar`, was run again on
Verilator and matches Spike.

## Limits

- **`submission/` is not from scratch.** Its author had a brief with two items on float arithmetic
  (`evidence/frozen-claude-f48d8783/run/author-brief.md`, items 25 and 26), and workers extended it for known gaps.
- **Refused by `submission/`:** results that can be NaN, division with a rounding mode, a literal divided by an integer
  tensor, i1 to f16, joining two widened boolean tensors, and empty f32 tensors. Scales known only at run time are not
  bounded, so Spike can be wrong from about 2^32.
- **Refused by the from-scratch compiler:** also int8 `sum.dim_IntList` and `cumsum` with a 64-bit result (PyTorch's
  default type), an int32 `cumsum` that returns int8, and integer division by some large numbers. The suite its author was
  given had no such sums. The cases added since then show those refusals. Only the fresh draws show the division.
- **`select.int` on a rank-1 tensor** fails for both with the model2MLIR version used here. It drops the index of the
  element to read.
- **Whole models.** ResNet50, SmolVLA and TinyLlama are untested. The memory check does not cover inputs that a whole
  model streams in.
- **Phase 2 has not started** from either compiler. Its baseline has not been accepted yet.
- **Only Spike checked the newest cases.** The cases added after the 306-case suite did not run on Verilator.
- **Speed is not judged.** Most integer scalar operations with a rounded scale are slow: a warm ×0.1 takes
  29,213 cycles on 6 int32 values and 297,749 on 1,024.

## Earlier packages

- daae760e: the previous `submission/`; evidence in `evidence/frozen-fixed-daae760e/`.
- f48d8783: the unedited run it came from; evidence in `evidence/frozen-claude-f48d8783/`.
- 5cb502c: a 10-hour Codex run plus fixes; evidence in `evidence/frozen-int-5cb502c/`.

## Reproduce

- Official grade: point `tooling/eval/eval_candidate.sh` (lorenshung/aws) at a package with MODE=full. Step 2 runs
  `../h193/run_193.sh` with FULL=1.
- Package bytes: `cd submission && sha256sum -c ../submission.MANIFEST.sha256`.
