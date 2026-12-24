# Gemmini compiler: 57/57 device ops proven (frozen)

`submission/` is the frozen Gemmini OOT compiler package (grader package-id f48d8783a8871878). One 2-hour Claude
Phase 1 run wrote it, with no seed compiler and no edits afterwards. Under the release grader and the frozen
193-overload harness (`../h193/`), it proves all 57 device core-ATen ops.

It replaces the 5cb502c package (a 10-hour Codex run, 56/57, plus 16 fixer commits), which stays in git at e0dc08f14
(squashed branch: 1455ae73b). Its evidence is in `evidence/frozen-int-5cb502c/`.

## Verdict (stage m27b, evaluated 2026-12-23)

Evidence paths are under `evidence/frozen-claude-f48d8783/`.

| gate | result | evidence |
|---|---|---|
| Native regrade (Spike L0-L2) + 193 FULL | device **57/57 proven** (weak 57, full definition 57, corpus-clean 57); core 320/321, scalability 111/111 | `regrade/`, `h193/` |
| 57 device ops on Verilator (GemminiRocketConfig) | 57/57 exact outputs; 0.317x the cycles of 5cb502c (geometric mean), fewer on 56 of 57 | `cycles/` |
| Core capsules on Verilator (L3) | **incomplete**: 238 of 320 pass, 0 wrong results, 82 without a verdict | `run/l3-end-of-turn.csv` |
| 10k spec-validation, int8/int32 device lane | **not run on this package** (5cb502c passes 466/466) | |

"Proven" for a device op means both:
- the 193-overload harness case passes the FULL definition: it lowers on the device with RoCC instructions retired and
  exact output, and passes the numerical, host_compute (grader census and audit) and trace checks;
- every graded corpus capsule credited to the op passes the release grader.

`regrade/verdict.txt` starts with "NOT PROVEN" because the harness also counts 136 host-only overloads. They are outside
this claim: 7 pass, 121 are declined and 8 fail (5 wrong values, 1 wrong output count, 2 that used the accelerator).

## Limits

- **The author had guidance.** Items 25 and 26 of `run/author-brief.md` explain how to lower floating-point arithmetic,
  including division by a constant. The earlier unseeded run declined div.Scalar. During the run the author could also
  test against 115 public cases of the same 57 ops. No case file matches a harness program, also after removing names,
  comments and spacing. A run without either kind of help has not been completed.
- **L3 is incomplete.** Of the 82 capsules without a verdict, 12 ran out of time, 52 were not reached because the run's
  final grade crashed, and 18 passed the grade with no L3 status.
- **Whole models are untested.** `SY_micro_model`, the one whole-model capsule, is `unavailable` in the regrade. Grading
  it needs host build inputs chosen by an operator. It is credited to none of the 57 ops.
- **Cycle counts are one cold call per op**, not a performance study.

## Provenance

- Run p12-m27c-claude-full-20261223T234507Z: Claude Opus 5.6, high effort, `--seed none --fresh-backend`, 7200 s limit,
  on an AWS c8a.12xlarge (48 cores).
- The author's own checks first reached 57/57 device ops after 32 minutes.
- The run used the grading changes committed just before this package: lean in-run grading, RTL simulation deferred to
  the end of the turn, and a public operation suite in the author loop.
- The run ended with an error in its final grade. The compiler was already complete, and the verdict above comes from a
  separate regrade with the unmodified release grader. The error is fixed in "reuse one verified compiler sandbox across
  a grade"; repeating the same grade on this package then finished with 320 of 321 capsules passing.
- `submission.MANIFEST.sha256` pins the package bytes.

## Reproduce

- Regrade + 193: point `tooling/eval/eval_candidate.sh` (lorenshung/aws) at `submission/` with the fin6w2-m27b corpus
  template and MODE=full. Step 2 runs `../h193/run_193.sh` with FULL=1.
- Package bytes: `cd submission && sha256sum -c ../submission.MANIFEST.sha256`.
