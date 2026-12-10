**Title:** mxgen: fix product exponent wrap in MxPEOutToRaw (|a·b| ≥ 2^16)

**Base:** `ucb-bar/gemmini:master` (`27e74cd9`) ← **Head:** `grammy117/gemmini:mxgen-product-exponent-wrap`. Open as a **draft** until the MxGen PR is merged.

---

> The RTL change and its tests are in **ucb-bar/MxGen#3**. This PR only moves the `mxgen` submodule to that branch's head (`f9fc0e98`). While the MxGen PR is open, `.gitmodules` points `mxgen` at `grammy117/MxGen`. Once it is merged, the URL goes back to `ucb-bar/MxGen` and the pointer moves to the merged commit.

## What goes wrong in gemmini

In `MxGemminiRocketConfig`, every MX mesh row truncates each product to a small float with 4 exponent bits and 3 fraction bits before adding it to the running sum. MxGen calls this product format `(4,4)`, because it counts the hidden leading 1. Every row also uses MxGen's default add chain:
- [`ConfigsMx.scala:17-23`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/ConfigsMx.scala#L17-L23);
- `mac_mx` in [`Arithmetic.scala:605-616`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/Arithmetic.scala#L605-L616).

In that path, `MxPEOutToRaw` rebiases a product exponent that `AddBit` has already cut to 5 bits. So any product with |a·b| ≥ 2^16 wraps and comes out 2^32 times too small, with no flag raised.

Each mesh row adds one term of the dot product and keeps the running sum in its own format. Row 15 uses BF16, and rows 0–14 use narrow formats with 4 exponent bits:

| Mesh row (format of the sum) | E4M3 `0x78 × 0x78` = 256 × 256 | Spike / Python golden |
|---|---|---|
| 15 (BF16) | **2^-16** (`0x3780`) | 448 (`0x43E0`) |
| 0–14 (narrow) | **+0** | +inf |

- **E4M3:** 396 of the 64,516 non-NaN pairs are affected; the smallest is 160 × 416.
- **E5M2** (the `MxAllAsym…` configs, PE `MxConfig.allAsym`): every product from 2^16 to 2^31 is affected, with results up to 0.75.
- **Unaffected:** the `bf16Arith` configs truncate products to BF16 instead, and were not simulated. Their 9-bit product exponent covers every E4M3 product.

The gemmini references already give the correct answer. libgemmini's Spike model ([`mx_product_saturate`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/spike/mx_fp_math.h#L41-L55)) and the gemmini-rocc-tests golden ([`fp8_matmul_model.py:299-318`](https://github.com/ucb-bar/gemmini-rocc-tests/blob/a8e1f335b223085c8438c61d2f5b7351068df7c2/mx/golden/fp8_matmul_model.py#L299-L318)) clamp these products to ±448 and don't wrap. So no software change is needed.

The shipped `gemmini-rocc-tests` MX generator never produces such operands, because `randn` elements stay below about 5. Data quantized so a block's maximum sits near the top of the E4M3 range does produce them.

## Evidence

Root cause, RTL citations, the fix and every test result are in the MxGen PR. In short:
- **New spec:** `MxProductOverflowSpec` fails on MxGen `51d37b79`, the commit gemmini master pins, and passes with the fix.
- **Every code pair:** the RTL was simulated on every E4M3 code pair and every E3M2 pair (lane 0) at gemmini's mesh configuration and compared against `mx_fp_math.h`. The fix changes exactly the 792 outputs with |p| ≥ 2^16, on rows 15 and 0, to match Spike. Every other output is bit-identical.

## What this PR changes

- `.gitmodules`: the `mxgen` URL is temporary while the MxGen PR is open.
- `mxgen`: `51d37b79` → `f9fc0e98`.

There are no gemmini source changes. `MxPEOutToRaw` is called only inside MxGen.

## Not tested at the gemmini level

- **No SoC simulation** of an MX config with this MxGen.
- **gemmini CI** builds and tests only `WithNoDebug_GemminiRocketConfig`, which has no MX mesh. Its result says nothing either way about this change.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
