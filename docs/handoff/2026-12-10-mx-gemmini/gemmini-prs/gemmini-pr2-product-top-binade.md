**Title:** [Proposal] mxgen: keep MX products in [256, 448] on BF16 mesh rows

**Base:** `ucb-bar/gemmini:master` ← **Head:** `grammy117/gemmini:mxgen-product-top-binade`. Open as a **draft**.

---

> **Stacked on the gemmini PR for the exponent wrap (#⟨gemmini PR 1⟩).** This branch's own commit moves `mxgen` from `f9fc0e98` to `4a47327c`, the head of **ucb-bar/MxGen#⟨PR 2⟩**. That MxGen PR holds the RTL change, its tests and the full explanation. It is a proposal: the maintainers choose between it and option C below.

## What goes wrong in gemmini

On gemmini's BF16 mesh rows, every MX product between 256 and 448 comes out as 448. For example, 256 × 1.0 = 16 × 16 = 448. gemmini's Spike model ([`mx_product_saturate`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/spike/mx_fp_math.h#L41-L55)) and Python golden ([`fp8_matmul_model.py`](https://github.com/ucb-bar/gemmini-rocc-tests/blob/a8e1f335b223085c8438c61d2f5b7351068df7c2/mx/golden/fp8_matmul_model.py#L299-L318)) keep these products.

The cause is one step inside MxGen's PE. Before a product is added to the running sum, it is truncated to a small float with 4 exponent bits and 3 fraction bits, the same layout as E4M3. The top exponent of that layout covers [256, 512), and there are two standard ways to read it:
- the RTL follows hardfloat, which reserves it for inf/NaN, so it turns every product there into 448;
- Spike and the golden follow OCP E4M3, the FP8 format MX uses, where it holds the ordinary numbers 256, 288, …, 448.

Everything else matches. On a BF16 row the two sides disagree on 1,948 of the 2,020 E4M3 × E4M3 pairs with |a·b| in [256, 448], and on 72 of the 80 E3M2 × E3M2 pairs.

## Which builds change

The MX mesh is weight-stationary: each row adds one term of the dot product and keeps the running sum in its own format, fixed when the hardware is generated ([`ConfigsMx.scala:17-23`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/ConfigsMx.scala#L17-L23)). On rows whose sum format has only 4 exponent bits, a product of 256 or more becomes ±inf in the RTL and in the models alike. So only the BF16 rows change:

| chipyard config | Mesh | Rows that change |
|---|---|---|
| `MxGemminiRocketConfig` and the other 16 × 16 `Mx*GemminiRocketConfig`s, including `MxYamlGemminiRocketConfig` | 16 × 16 | row 15, which adds the 16th term of every 16-element slice of k |
| `MxDim32AllGemminiRocketConfig` | 32 × 32 | rows 15–31 |
| `MxDim8AllAsymGemminiRocketConfig` | 8 × 8 | every row |
| `MxDualA8W4Dim8GemminiBoomConfig` | 16 × 16 and 8 × 8 | row 15 of the 16 × 16 tile, every row of the 8 × 8 tile |
| `*LutBf16*` and `MxPwr*` configs | – | none: `bf16Arith` truncates their products to BF16, which this change doesn't touch |

`MxFp4OnlyGemminiRocketConfig` doesn't change either, because an FP4 × FP4 product is at most 36.

## Two ways to resolve it

- **This PR (option B):** change the RTL to match the models, so MxGen keeps products up to 448.
  - With this change, the RTL matches `mx_fp_math.h` on every non-NaN E4M3 pair and every E3M2 pair (lane 0), on a BF16 row and on a narrow row.
  - Rows 8–14, whose narrow formats have 5 or 6 fraction bits, still give ±inf.
  - No gemmini, libgemmini or gemmini-rocc-tests change is needed.
- **Option C (not implemented):** keep the hardware and change the models.
  - Keep only the exponent-wrap fix. Make libgemmini's and gemmini-rocc-tests' `mx_product_saturate` turn a product of 256 or more into ±448 when the product format is the E4M3-shaped one.
  - The golden's own docstring ([`fp8_matmul_model.py:300-305`](https://github.com/ucb-bar/gemmini-rocc-tests/blob/a8e1f335b223085c8438c61d2f5b7351068df7c2/mx/golden/fp8_matmul_model.py#L300-L305)) already describes the hardware behaviour, but its code clamps only above 448.

## What this PR changes

- `mxgen`: `f9fc0e98` → `4a47327c`. The `.gitmodules` URL is as in the gemmini PR for the exponent wrap.

There are no gemmini source changes.

## Not tested at the gemmini level

- **No SoC simulation** of an MX config with this MxGen.
- **gemmini CI** covers only `WithNoDebug_GemminiRocketConfig`, which has no MX mesh.
- **Modes that compute two products per cycle** (modes 2, 5, 6, 7, 12 and 13) were not simulated with this change; see the MxGen PR. `MxAllAsym`, `MxDim8AllAsym`, `MxNoLut` and both tiles of the dual A8W4 config use them.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
