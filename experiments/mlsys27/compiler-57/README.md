# Gemmini compiler: 57 device ops

This folder holds two compilers:

- **`submission/`** is the compiler to use (package b316ceb0b2fb80d9). A 2-hour Claude Phase 1 run wrote it, and Claude
  workers then extended it.
- **`evidence/from-scratch-541e6e1c/package/`** is what one 2-hour Claude Phase 1 run wrote alone, without a seed, hints
  or later edits (package 541e6e1c076e2f98).

Both are proven on 57 of 57 device ops by the official grade. "Proven" for a device op means both:

- its case in the 193-overload harness (`../h193/`) passes the FULL definition: it runs on the device with exact output
  and passes the numerical, host-work and trace checks;
- every graded capsule credited to the op passes the release grader.

On the current operation suite (`../operation-suite/`, 319 cases, Spike), `submission/` passes 319. The from-scratch
compiler passes 316 and refuses 3.

## Limits

- **`submission/` is not from scratch.** Its author had a brief with two items on float arithmetic, and workers extended
  it for known gaps.
- **Refused by `submission/`:** results that can be NaN, division with a rounding mode, a literal divided by an integer
  tensor, i1 to f16, joining two widened boolean tensors, and empty f32 tensors. Scales known only at run time are not
  bounded, so Spike can be wrong from about 2^32.
- **Refused by the from-scratch compiler:** also int8 `sum.dim_IntList` and `cumsum` with a 64-bit result (PyTorch's
  default type), an int32 `cumsum` that returns int8, and integer division by some large numbers.
- **`select.int` on a rank-1 tensor** fails for both with the model2MLIR version used here. It drops the index of the
  element to read.
- **Whole models.** ResNet50, SmolVLA and TinyLlama are untested. The memory check does not cover inputs that a whole
  model streams in.
- **Speed is not judged.** Phase 2 has not started from either compiler.
- **Only Spike checked the newest cases.** The cases added after the 306-case suite did not run on Verilator.

## Reproduce

- Official grade: point `tooling/eval/eval_candidate.sh` (lorenshung/aws) at a package with MODE=full. Step 2 runs
  `../h193/run_193.sh` with FULL=1.
- Package bytes: `cd submission && sha256sum -c ../submission.MANIFEST.sha256`.
- Earlier grades, logs and packages are in the history of `mlsys27/test-generation-coverage`, up to commit e235bcbfc.
