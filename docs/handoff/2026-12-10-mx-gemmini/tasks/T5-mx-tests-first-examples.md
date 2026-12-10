# T5: MX tests, independent goldens and the first-example set

**Goal:** the lead's first-example set for MX-Gemmini, as generated, passing tests with independent goldens:
- a basic case for each mapping (`projection`, `matmul_fp4`, `matmul_fp6_lut`);
- a tail tile;
- a numerical boundary;
- one fusion to accept and one to reject.

Do this before generating "all" capsules.

## Reference: the Gemmini set

Gemmini already has all five kinds, as generated, passing cases. See `../first-session/WRITEUP-testgen-discovery.md` §2:
- notebook 04 plus capsule operator cases 008, 000, 011 and 012;
- the tail tile is `partial_tiles`, 17×33×19;
- the rejected fusion is notebook 04's floor mutation.

Atlas MXU0 has all five in `examples/designs/atlas/experiments/test_first_cases.py` on `wip/atlas-first-case` (T10).

## What MX has

- On `wip/float-reference` (T1; must be ported first):
    - basic case; E4M3 extremes; E8M0 extremes;
    - K=48 tail refused, because the spec requires K to be a multiple of 32;
    - NaN codes, scale 255, lane overflow and BF16 overflow refused. The tip's spec now excludes these by declared domains.
- **Capsules:** `merlin design capsules ... --program <golden>/program.mlir` gave 1 program and 1 certificate; replay gave 2 pass and 8 skip.
    - MX derives no obligations of its own; Gemmini derives 29 programs and 26 certificates.
    - The MX `program.mlir` computes in f32, so the reference interpreter agrees with `test.json` only within the derived bound, not bit-exactly.
- **No fusion cases:** nothing reaches the device (T4).

## Upstream's own route, blocked

`4eccd533a` added a workload corpus (`src/merlin/testgen/workload/`), `merlin design contraction-case`, and notebooks 02a/02b. Their MX path imports `mx_gemmini_support.tile_reference`, `merlin_operands`, `mxquant_source` and `prep_oot` from a sibling `../mx-gemmini-mlir` checkout (resolved by `src/merlin/oot/designs.py:backend_source`). None of the public mx-gemmini-mlir branches has those modules. Ask the lead (README §6) before investing here.

## Steps

1. After T1: list which first-example kinds exist for `projection`, and add the missing ones.
    - For the tail tile: K must be a multiple of 32, so check whether the spec allows M or N tails (`shape.m_and_n_multiple` in the old record). Make a tail case if it does, or record the refusal as the tail example if it doesn't.
2. Find why `design capsules` derives no MX obligations (compare its code path for Gemmini and MX). Make it derive the cases from the spec instead of only replaying the supplied program.
3. Numerical boundaries worth pinning:
    - products at the 2^-16 floor;
    - products in [256, 448], whose RTL behaviour changed with MxGen #4 (see T7);
    - E8M0 scales at the edges of `paired_exponent_in_normal_range`;
    - BF16 results at the normal/subnormal edge (`normal_or_zero_bf16`).
4. Fusion accept/reject: after T4 S1, write the reject case (a site refused with a code) first. An accept case needs either an Atlas-style exact candidate or the lead's float-dispatch policy.

## Done when

MX has the five kinds as passing tests with an independent golden. Each refusal case asserts its refusal code.
