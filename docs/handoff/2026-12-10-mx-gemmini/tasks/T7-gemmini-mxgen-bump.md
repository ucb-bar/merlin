# T7: Land the MxGen fixes in gemmini, then recheck Merlin's product rules

**Goal:** gemmini pins an MxGen that has both product fixes, and Merlin's MX product rules match that RTL.

## State (checked 2026-12-10)

- [MxGen #3](https://github.com/ucb-bar/MxGen/pull/3) merged at 08:07 UTC. It makes products of magnitude 2^16 or more saturate instead of wrapping to 2^-32 of their value (finding R1, a real bug).
- [MxGen #4](https://github.com/ucb-bar/MxGen/pull/4) merged at the same time. It keeps products in [256, 448] finite instead of turning them into 448 (R2).
- MxGen `main` is `0fe52bc6`. Its tree equals fork commit `4a47327`.
- gemmini `master` (`27e74cd9`) still pins MxGen `51d37b79`, so the hardware has both bugs until the pin moves. `gemmini-mx-cleanup` (`28009625`) also pins `51d37b79`.
- Two gemmini branches already exist on the fork, but neither is opened as a PR:
    - [grammy117/gemmini `mxgen-product-exponent-wrap`](https://github.com/grammy117/gemmini/tree/mxgen-product-exponent-wrap) (`446eda3`) and `mxgen-product-top-binade` (`a74a9f4`, stacked on it);
    - they point `.gitmodules` at `grammy117/MxGen` and the gitlink at fork commits `f9fc0e9` and `4a47327`.
    - Now that MxGen has merged, both are out of date.
- PR bodies: `../gemmini-prs/`, with the opening order in its `README.md`. They predate the merges.

## Steps (opening a PR needs Graham's approval)

1. Make one gemmini change against `master`: keep the `mxgen` URL at `https://github.com/ucb-bar/MxGen.git` and move the gitlink to `0fe52bc6`.
    - One PR is simpler now that both fixes are merged; two stacked PRs are no longer needed.
    - Confirm `0fe52bc6` contains nothing else that changes behaviour (`git log 51d37b79..0fe52bc6` in MxGen).
2. Rewrite the PR body from `../gemmini-prs/gemmini-pr1-*.md` and `gemmini-pr2-*.md`. It should cite MxGen #3 and #4 and say which shipped configs change. The `gemmini-pr2` body has a table of which mesh rows change per Chipyard config:
    - 8×8 configs make every row BF16;
    - bf16Arith configs use an (8,8) product format and are unaffected;
    - MxFp4Only is unaffected, because FP4×FP4 ≤ 36.
3. Note in the PR that gemmini CI builds only `GemminiRocketConfig`, which has no MX mesh, so CI says nothing about this change.
4. Then, in Merlin (with T3 and T8):
    - **FP8:** `contracts/numerics/mx_block.py:121` saturates FP8 products at 448, and the spec's FP8 policy says `..._saturate_at_448`. With #4 the RTL keeps [256, 448] finite, so these probably now agree.
    - **FP6-LUT:** the FP6-LUT entry (`mx_block.py:137`, and the policy string `..._saturate_to_448_at_magnitude_256`) probably now disagrees. #4 passes the top-binade flag on every `MxPEOutToRaw` output path, LUT or not.
    - Confirm by simulation before changing anything. The earlier sweep harness is in `../first-session/rtl-numerics/product-wrap/`: chiseltest on Verilator ≤ 5.022, with `make -j` capped.
    - **Large products:** above 2^16, both the reference and the fixed RTL saturate.
5. Re-pin Merlin's MX spec hardware to a gemmini commit that includes the fix (P3, T8). Then re-extract RTL facts (T6).

## Background

`../first-session/BUG-mxgen-product-exponent-wrap.md` traces 256 × 256 through `MxExp.scala:69` and `MxFPMul.scala:389`, with simulated counts:
- 396 E4M3 code pairs wrap, in every row;
- 1,948 E4M3 and 72 E3M2 pairs differ from Spike in [256, 448] on the BF16 row.
