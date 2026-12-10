# T3: Verify upstream's generated MX dialect against the spec, the handwritten dialect and the golden

**Goal:** confirm that the dialect Merlin generates from the MX spec is complete and correct. The lead's ask is "generate the dialect from the spec's declared semantics", and upstream now does the generation itself, so this task checks it rather than writes it.

**Background:** the first session generated its own FP8 tile op, on branch [`wip/mx-gemmini-first-case`](https://github.com/ucb-bar/merlin/tree/wip/mx-gemmini-first-case) at `40b45ee42`. **It is superseded; don't port it.**
- Upstream `4eccd533a` generates MX tile ops from `contracts/numerics/mx_block.py`:
    - `mx_fp8_block_product` and `mx_packed_block_product`, selected at `contracts/dialects/virtual.py:279-281`;
    - driven by the structured policy in `spec/public/nums.py:30-61`.
- Our branch also hand-edited a `LANE_MODEL` into the generated public view. That made its provenance hash stale (the design hash changed from `17aeabea…` to `f323c74d…`). Upstream's structured policy replaces it.

## Steps

1. At the current tip, export the MX spec and generate the OOT repository and dialect:

    ```
    merlin design export examples/designs/mx_gemmini/spec/public --out <spec>
    merlin oot new --design <spec> --levels tile,isa ...
    merlin oot check ...
    ```

    Use `--help` for the exact arguments. This has **not** been run at the tip. At `33f223214` it passed only with our branch.
2. List the generated tile ops for `projection`, `matmul_fp4` and `matmul_fp6_lut`, and the ISA ops.
3. Compare them with the handwritten `include/MxGemmini/MxOps.td` in [ucb-bar/mx-gemmini-mlir `handwritten-implementation`](https://github.com/ucb-bar/mx-gemmini-mlir/tree/handwritten-implementation) (`7c3ab1d1`). Report each op as present in both, only generated, or only handwritten, with a reason for every difference.
4. Cross-check the tile-op semantics (`mx_block.py`) against T1's independent golden, element by element, on realistic Gaussian inputs as well as small integers.
    - Earlier, our own tile op agreed on all 1,559 elements where both gave a result, but refused every element of realistic inputs. Check that upstream's does not.
    - `../first-session/mx-tile-vs-golden-cross.py` is the earlier script.
5. Product saturation (finding S5; depends on T7). `mx_block.py` saturates FP8 products at 448 (`:121`) and FP6-LUT products at 256 (`:137`).
    - MxGen `0fe52bc6` (#4) passes a top-binade flag into `MxPEOutToRaw` on every output path, LUT or not, and keeps products in [256, 448] finite.
    - So the FP8 entry now likely matches the fixed RTL, and the FP6-LUT entry likely does not. This was read from source, not simulated for FP6-LUT.
    - Settle it by simulation or a careful read before changing either threshold.

## Done when

- `oot check` passes at the tip for MX.
- A table compares generated and handwritten ops, with a reason for every difference.
- The tile op agrees bit for bit with the golden wherever both give a result, and realistic inputs are not mostly refused.
- Any threshold change is backed by RTL evidence.
