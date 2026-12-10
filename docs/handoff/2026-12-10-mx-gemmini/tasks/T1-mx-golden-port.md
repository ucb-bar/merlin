# T1: Port the MX block-scaled golden to current upstream

**Goal:** `merlin design generate <exported MX spec> --case query_projection` writes a bit-exact BF16 golden on current Merlin `refactor/incremental-migration`, from code that is independent of the compiler and of the dialect's own semantics. This is the lead's "one block-scaled projection passing against a BF16 reference".

**Start from:** [ucb-bar/merlin `wip/float-reference`](https://github.com/ucb-bar/merlin/tree/wip/float-reference), commit `1d6fa7d32`, based on `33f223214`. Port it onto the current tip (`c15f18b4c` at the time of writing).

## What exists

- `src/merlin/verification/block_scaled.py` (260 lines): an exact evaluator of the MX rules the design declares.
    - It reads the rule text as a closed vocabulary and refuses text it doesn't recognize (`_require`, line ~71).
    - It rounds each lane sum at its own lane: `s = lane(s + r, lane_rules[lane_index])`, around line 254.
- `src/merlin/testgen/matmul/block_scaled.py` (345 lines): seeded operand drawing and E8M0 encoding (`draw_operands`, line 61), plus the first-example suite.
- Routing in `src/merlin/testgen/matmul/generate.py`. `src/merlin/verification/reference.py` learns to store `f8E8M0FNU`.
- Tests:
    - `tests/unit/verification/test_block_scaled_golden.py` (10 tests);
    - `tests/integration/verification/check_mx_hardware_model.py`, which compares against npu-exploration's hardware model and needs that repo checked out;
    - updates to `tests/unit/contracts/test_design.py`.

## Results at its base (`33f223214`)

- `design generate --case query_projection` gives a 64×512 BF16 golden in about 15 s.
- All 32,768 outputs are bit-identical to:
    - an independent float64/ml_dtypes evaluator;
    - both paths of npu-exploration's hardware model (`rtl_exact/mxmesh/fp8.py`, the hardware team's `fp8_matmul_model.py` copied verbatim).
- 34 tests pass (rerun 2026-12-10).
- First examples covered:
    - a basic case;
    - E4M3 extremes and E8M0 extremes;
    - the K=48 tail, refused because the spec says `k_multiple=32`;
    - NaN codes, scale code 255, lane overflow and BF16 overflow, all refused.
- Lane-sum rounding matters: rounding each sum at its own lane (as the RTL does) and keeping it exact until the next lane differ on 22,903 of 32,768 outputs. The golden follows the RTL. See `first-session/DECISIONS-20261209.md` §1 and finding P1.

## Why it fails at the tip

The code edits apply, `docs/design-format.md` and `examples/designs/mx_gemmini/README.md` conflict, and the tests give 22 pass, 10 fail, 2 errors.

1. **`KeyError: 'operand_scale'`** at `testgen/matmul/block_scaled.py:63`. Upstream `4eccd533a` replaced the old `reductions.mx_fp8` record.
    - The old record held structured `operand_scale` fields: `elements`, `bias`, `nonfinite_code`, `minimum_absmax`, `exponent_shift`.
    - The new record is a structured `policy` with string fields: `activation: e4m3_codes_with_final_e8m0_column`, `weight: e4m3_codes_with_final_e8m0_row`, `product`, `input_domain`, `scale_domain`, `output_domain`.
    - `SCALE_BLOCK = 32` and `MESH_DIM = 16` live in `spec/public/config.py`.
    - Find where the scale encoding now lives (`policy.selected_projection` / `PROJECTION` in `spec/public/nums.py`) before mapping the fields.
2. **`NotImplementedError: only the unpacked encoded-float projection is implemented (FP4/FP6 packing and codebooks are not)`** at `verification/block_scaled.py:73`.
    - The design now declares three mappings: `projection` (reduction `mx_fp8`, tile 16×16×16), `matmul_fp4` (`mx_fp4`) and `matmul_fp6_lut` (`mx_fp6_lut`, both tile 32×32×32).
    - The resolver refuses the whole design because of the packed ones. Restrict it to the mapping being generated.

## Steps

1. Rebase or cherry-pick `1d6fa7d32` onto the tip. Resolve the two doc conflicts.
2. Make the resolver work per mapping, starting with `projection`, and read the renamed spec fields. Keep refusing unknown rule text.
3. Check the product rule against the RTL decision in T7.
    - The tip's FP8 policy says `..._saturate_at_448`, and MxGen `0fe52bc6` now keeps products in [256, 448] finite (MxGen #4). These probably agree now.
    - The golden's random operands stay below magnitude 2, so this range is unreachable for `query_projection`. A boundary test should still pin it.
4. Re-run the 34 tests and the bit-exact comparison against an independent evaluator.
    - The npu-exploration comparison needs that repo.
    - Note: npu-exploration's `fp8.py` has no 2^-16 product floor (finding R10), so pick inputs above the floor or account for it.
5. Cross-check the golden against upstream's generated tile-op semantics (`contracts/numerics/mx_block.py`, used by `contracts/dialects/virtual.py:279-281`). `first-session/mx-tile-vs-golden-cross.py` is the earlier version of that check.
    - Don't import `mx_block` into the golden: a golden built from the same code as the dialect checks nothing.
6. Follow-on, a separate PR: extend the golden to `matmul_fp4` and `matmul_fp6_lut` (packed codes, E8M0 scales, FP6 codebooks; `layout: codes_then_e8m0_then_codebook`).

## Done when

- At the current tip, `design generate --case query_projection` succeeds.
- Its output is bit-identical to an independent evaluator.
- The first-example tests pass.
- The PR text states which lane-sum and product rules the golden implements, and why.

## Watch out for

- `merlin.verification` must not import `merlin.compiler`.
- Upstream's own MX golden route (`design contraction-case`, notebooks 02a/02b) needs `mx_gemmini_support` modules that are not public (README §6). Don't block on it.
