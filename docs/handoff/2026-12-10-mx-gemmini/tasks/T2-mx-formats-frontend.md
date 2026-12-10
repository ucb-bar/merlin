# T2: Every MX format survives capture and conversion (model2MLIR + Merlin intake)

**Goal:** every element format the MX spec declares survives model2MLIR capture and conversion into a bundle, and Merlin accepts that bundle. FP4 and FP6 come first.

The tip's `examples/designs/mx_gemmini/spec/public/nums.py` declares these formats:
- E4M3 operands, with E5M2 as the alternate;
- FP6 E3M2, with E2M3 as the alternate;
- FP4 E2M1;
- E8M0 block scales;
- BF16 results and lane storage;
- FP32 at the application boundary.

**Start from:** [grammy117/model2MLIR `wip/mx-formats`](https://github.com/grammy117/model2MLIR/tree/wip/mx-formats), commit `d3df99a`, based on ucb-bar/model2MLIR `cbf13a4`. Merlin's current pin is model2MLIR `76246dc`.

## What exists

- New `m2m/formats.py` and `m2m/ir/types/elements.py`, plus edits to `m2m/api.py`, `m2m/bundle.py`, `m2m/ir/decompositions.py`, `m2m/ir/import_fx.py`, `m2m/ir/types/__init__.py` and `m2m/ir/types/float8.py`, and `docs/bundle-contract.md`.
- FP4 E2M1, FP6 E3M2 and E2M3 (direct and codebook-indexed), E5M2 and E8M0 keep their MLIR element types through `convert()` and through bundle write and validate. E4M3 and BF16 were already supported.
- Every argument and golden round-trips bit-exact.
- `tests/test_mx_formats.py`: 28 pass (rerun 2026-12-10). At its base, the full suite was 813 pass, with 10 `mlir-translate` failures that predate the branch.
- **Merlin intake patch:** `../model2mlir-mx-formats/merlin-minimal.diff` (~110 lines), applied with `git apply -p0` from inside Merlin's `src/`.
    - It changes `compiler/frontend/bundle.py`, `verification/numerical.py` and `verification/reference.py`.
    - It lets Merlin's Python API accept these bundles.
    - It was tested on a copy of Merlin at `33f223214`, and it applies at `c15f18b4c` with line offsets only.

## Gaps

1. **Rebase onto `76246dc`.** Two conflicts:
    - `m2m/ir/types/float8.py`: upstream dropped an xDSL version from a docstring (commit `93875ca`), one line;
    - `docs/bundle-contract.md`.
2. **No end-to-end `m2m capture` has run** with these formats. Deterministic mode cannot allocate `float4_e2m1fn_x2` results, so find a capture path that produces packed FP4.
3. **Merlin's CLI still refuses these bundles.** `merlin frontend inspect` fails its checks C06 and C08 for them, and also for the FP8/BF16 bundles that were already supported.
    - The intake patch fixes only the Python API.
    - Find where C06 and C08 are raised (the old trail pointed at `frontend/bundle.py:32`, which has no F8_E8M0, and `prepare.py:48`).
4. **Merlin's model2MLIR pin:** after the model2MLIR change lands, Merlin needs a pin bump, as `493676429` did.
5. **Consumers:** Merlin now declares `matmul_fp4` and `matmul_fp6_lut`, so test a captured FP4/FP6 bundle against those mappings once T1's follow-on golden exists.

## Done when

For every declared format: a captured model's tensors keep their element type through capture, conversion and bundle; Merlin's `frontend inspect` accepts the bundle; and a round-trip test is bit-exact. Do FP4 and FP6 first.

## Watch out for

- The earlier probe scripts in `../model2mlir-mx-formats/probes/` import a helper (`mkbundle`) from a scratch directory that no longer exists. Read them for intent only.
- Don't hand-edit Merlin's generated spec views (`spec/public/`).
- model2MLIR's `AGENTS.md`: `type(scope): summary` commits, no PRs or pushes without approval.
