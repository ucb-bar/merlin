# Gemmini compiler: 57/57 device ops proven (frozen)

`submission/` is the frozen Gemmini OOT compiler package (grader package-id daae760e8e29ae69). One 2-hour Claude
Phase 1 run wrote it with no seed compiler (package f48d8783a8871878). Two Claude workers then fixed the cases it
missed. Under the release grader and the frozen 193-overload harness (`../h193/`), it proves all 57 device core-ATen
ops. It also passes all 466 int8/int32 spec-validation cases, as the 5cb502c package did.

Earlier packages stay in git:
- f48d8783, the unedited run: 57/57, but 395 of the 466 spec cases on Spike and 388 on Verilator. Commit 1f8ccfacd
  (squashed branch: 2d20d9197); evidence in `evidence/frozen-claude-f48d8783/`.
- 5cb502c, a 10-hour Codex run (56/57) plus 16 fixer commits. Commit e0dc08f14 (squashed branch: 1455ae73b); evidence
  in `evidence/frozen-int-5cb502c/`.

## Verdict (stage m27b, evaluated 2026-12-23)

Evidence paths are under `evidence/frozen-fixed-daae760e/` unless they name another folder.

| gate | result | evidence |
|---|---|---|
| Native regrade (Spike L0-L2) + 193 FULL | device **57/57 proven** (weak 57, full definition 57, corpus-clean 57); core 320/321, scalability 111/111 | `regrade/`, `h193/` |
| 10k spec-validation, int8/int32 device lane | **466/466** on Spike, **466/466** on Verilator | `10k/` |
| 57 device ops on Verilator (GemminiRocketConfig) | 57/57 exact outputs; 0.317x the cycles of 5cb502c (geometric mean), fewer on 56 of 57 | `evidence/frozen-claude-f48d8783/cycles/` |
| Core capsules on Verilator (L3) | 300 of 320 pass, 18 decline as the capsule requires, 2 exceed the grader's 10M-cycle cap; 0 wrong results | `l3/` |

The cycle counts and L3 results were measured on f48d8783. They hold for this package because the fixes leave the
generated code (`kernel.ll`) byte-identical for all 57 op programs and all 413 public capsules that produce code
(`compare_code.py`).

"Proven" for a device op means both:
- the 193-overload harness case passes the FULL definition: it lowers on the device with RoCC instructions retired and
  exact output, and passes the numerical, host_compute (grader census and audit) and trace checks;
- every graded corpus capsule credited to the op passes the release grader.

`regrade/verdict.txt` starts with "NOT PROVEN" because the harness also counts 136 host-only overloads. They are outside
this claim: 7 pass, 121 are declined and 8 fail (5 wrong values, 1 wrong output count, 2 that used the accelerator).

## What the fixes changed

`fix-commits.txt` lists the commits.

- **An illegal load.** An int32 accumulator load of more than 16 columns moves more than 64 bytes per row. Spike
  accepts it, but the RTL load controller asserts. Seven spec cases hit this. The compiler now splits such loads and
  refuses to emit a program that contains one.
- **Integer tensor with a float scalar.** `add`, `sub`, `mul` and `div.Scalar` with an f32 result now run on the
  device (53 cases).
- **Integer shapes.** Broadcasts over a unit axis, rank 0, empty tensors and more `sum` forms now compile (18 cases,
  one of which crashed the compiler). `max(x, 0)` on wide integers now runs on the device.

## Limits

- **The author had guidance.** Items 25 and 26 of `evidence/frozen-claude-f48d8783/run/author-brief.md` explain how to
  lower floating-point arithmetic, including division by a constant. The earlier unseeded run declined div.Scalar.
  During the run the author could also test against 115 public cases of the same 57 ops. No case file matches a
  harness program, also after removing names, comments and spacing. A run without either kind of help has not been
  completed.
- **The fixes targeted the spec cases.** The workers could read and run the 466 cases and read the 5cb502c source. The
  rules depend on program semantics, not on case names or shapes. The workers were told not to open the 193-overload
  harness.
- **The 466 cases are small and repetitive.** They hold 236 distinct programs, no dimension is larger than 5, and 226
  cases use only zeros as input. The other 2,285 device-lane cases, mostly floating-point, have not been run on this
  package.
- **Two capsules exceed the L3 cycle cap**, as they did for 5cb502c
  (`evidence/frozen-int-5cb502c/rtl-fullgrade/L3-CAP.md`). Without the cap, `SY_multi_block_beyond` finishes and
  matches Spike exactly (`l3/uncapped/`). `SY_conv_operand_capacity_boundary` had passed the cap and was still
  printing its output at the time of this commit; the part printed so far matched Spike.
- **43 core capsules carry a structural note** (`composition_evidence`). They pass; the grader is asking for a record
  that it supplies itself.
- **Whole models are untested.** `SY_micro_model`, the one whole-model capsule, is `unavailable` in the regrade.
  Grading it needs host build inputs chosen by an operator. It is credited to none of the 57 ops.
- **Cycle counts are one cold call per op**, not a performance study.

## Provenance

- Base package: run p12-m27c-claude-full-20261223T234507Z: Claude Opus 5.6, high effort, `--seed none
  --fresh-backend`, 7200 s limit, on an AWS c8a.12xlarge (48 cores).
- The author's own checks first reached 57/57 device ops after 32 minutes.
- The run used the grading changes committed just before this package: lean in-run grading, RTL simulation deferred to
  the end of the turn, and a public operation suite in the author loop.
- The run ended with an error in its final grade. The compiler was already complete, and was graded separately with
  the unmodified release grader. The error is fixed in "reuse one verified compiler sandbox across a grade"; repeating
  the same grade on f48d8783 then finished with 320 of 321 capsules passing.
- Fixes: two Claude Opus 5.6 workers, high effort, on separate branches that were merged and then graded as one
  package.
- `submission.MANIFEST.sha256` pins the package bytes.

## Reproduce

- Regrade + 193: point `tooling/eval/eval_candidate.sh` (lorenshung/aws) at `submission/` with the fin6w2-m27b corpus
  template and MODE=full. Step 2 runs `../h193/run_193.sh` with FULL=1.
- Package bytes: `cd submission && sha256sum -c ../submission.MANIFEST.sha256`.
