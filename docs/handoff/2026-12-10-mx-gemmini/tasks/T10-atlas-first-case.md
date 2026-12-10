# T10: Atlas first case (Jeremy's track)

**Goal:** the same first-example set for Atlas: a basic case per mapping, a tail tile, a numerical boundary, and fusions to accept and to reject. Also fusion and dispatch candidates, capsules, RTL facts, and a dialect generated from the spec. This brief records what the first session left for Atlas.

**Start from:** [ucb-bar/merlin `wip/atlas-first-case`](https://github.com/ucb-bar/merlin/tree/wip/atlas-first-case), commit `a64eafee8`, based on `33f223214`. The code applies at `c15f18b4c`.

## What exists

- `examples/designs/atlas/experiments/test_first_cases.py`: the MXU0 first-example matrix, checked against an independent exact-fraction oracle.
- `first_case_flow.py`: a headless version of the notebook 02/04 flow.
- A fix to the stale `test_row_packing.py`.
- `src/merlin/oot/repository/scaffold.py`: adds `PRODUCES` to the xDSL conversion stubs, which removes the `oot check` conversion-hook warning on every target. Test in `tests/unit/oot/test_oot_format.py`.
- Results: the matrix alone gives 14 pass and 1 expected failure (MXU1 has no executable arithmetic). With `test_row_packing.py` and `test_oot_format.py` it gives 34 pass, 3 skipped and 1 expected failure (rerun 2026-12-10).
- Capsules: 2 programs and 5 certificates; Z3 returned `unsat`; replay gave 11 pass.
- RTL facts: 99 of 99 instructions decoded and 4 of 4 tests pass. This used a substitute SoC config, `AtlasPlainRocketConfig`, because `bringup-chipyard` is private; the Atlas core's own parameters are the same in every config.
- The working tree also had edits to notebooks 02 and 05. They were accidental (a VS Code kernel error saved into the output), so they are **not** on the branch.

## Gaps

- Placement keeps every Atlas site on the host:
    - discovery examines only i8 contractions with `readout_bindings`, and Atlas declares none (S1);
    - its exact conditional float candidates never reach placement (S2). See T4.
- MXU1 has no tile op, recipe or golden.
- The declared workload (K=128 chain) can't be expressed as tiles yet.
- `sw.py` lacks `retained_inputs`.
- The Atlas golden via `design generate` is refused: there is no FP8/BF16 resolver for Atlas. T1's resolver is MX-only; Atlas needs a second one.
- MXU0 exponent 15 (P6, T8): the authored spec contradicts itself, and the default RTL accepts it.
    - Bytes `0x78`–`0x7E` multiply as 256–448 and `0x7F`/`0xFF` as ±480.
    - `[1, 14]` is hard-coded in three Merlin checks.
