**Title:** Saturate products whose exponent wraps in MxPEOutToRaw (|a·b| ≥ 2^16)

**Base:** `ucb-bar/MxGen:main` (`51d37b79`) ← **Head:** `grammy117/MxGen:fix/product-exponent-wrap`

---

## Summary

On the default add chain (`useMxPEAddRecFN = false`) at product format (4,4), a product with |a·b| ≥ 2^16 comes out **2^32 times too small**. The sign is kept and no flag is raised.

- **Example:** E4M3 `0x78 × 0x78` (256 × 256).
  - On the BF16 mesh row (accFormat (8,8)) it gives **2^-16** (`0x3780`) instead of 448.
  - On an E4 row (accFormat (4,5)) it gives **+0** instead of +inf, so a detectable overflow becomes a silent near-zero.
- **E4M3:** 396 of the 64,516 non-NaN pairs are affected. The smallest is `0x72 × 0x7D` = 160 × 416.
- **E5M2** (`MxConfig.allAsym`): every product from 2^16 to 2^31 is affected, giving results as large as 0.75. For example, 57344 × 57344 → 0.75.

This is the configuration gemmini builds: `mac_mx` uses product format (4,4) on every mesh row of `MxGemminiRocketConfig` (details below). gemmini's Spike model and its Python golden both clamp these products to ±448.

This PR has two commits:
1. **`test:`** adds `MxProductOverflowSpec`, which **fails on `main`**.
2. **`fix:`** saturates the wrapped exponent, which makes the spec pass.

## Root cause

1. `AddBit` cuts the biased product exponent to `productFormat.exp + 1` = 5 bits ([`MxExp.scala:69`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/src/main/scala/mxgen/MxExp.scala#L69)). The untruncated value survives only in `io.signedExp` ([`:72`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/src/main/scala/mxgen/MxExp.scala#L72)), which only `isUnderflow` reads.
2. `MxPEOutToRaw` rebiases with `adjustedExp = expIn + (2^(expWidth-1) + 1)`, a 5-bit `+` ([`MxFPMul.scala:389-390`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/src/main/scala/mxgen/MxFPMul.scala#L389-L390)). This follows hardfloat's `rawFloatFromFN`, where the input exponent is at most 2^expWidth − 1 = 15. Here an E4M3×E4M3 product exponent reaches 24, and E5M2 reaches 38.
3. For |p| ≥ 2^16 the biased exponent is ≥ 23, so `adjustedExp = 23 + 9 = 32` wraps to 0. Its top bits are not `11`, so `isSpecial` misses it, and the raw float is 1.f × 2^(e_p − 32).

The low end had the mirror-image problem, which `FLUSH_FLOOR` / `isUnderflow` already fixes ([`MxFPMul.scala:44-65`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/src/main/scala/mxgen/MxFPMul.scala#L44-L65)). The comment there describes the same wrap ("Below that the exponent field wraps…"). Nothing checks the top end.

<details><summary>Walkthrough: <code>0x78 × 0x78</code> on row 15</summary>

| # | Where (`51d37b79`) | What happens | Value |
|---|---|---|---|
| 1 | `MxFpMulCore.scala:76-85` | Decode `0x78`: finite 256; slot exponent `adjExp = (15 -% 7) -% 1` | 7 each |
| 2 | `MxPE` | significand product `1000b × 1000b` | 1.0 |
| 3 | `MxExp.scala:66-68` | `result = (7 + 7) + (2 + bias 7)` | 23 (2^16) |
| 4 | `MxExp.scala:69` | `io.y = result(4,0)` | 23, field range 0..31 |
| 5 | `MxFPMul.scala:134-143` | normalize: `leftShift = 1`, `expAdj = 0`, fraction `000` | |
| 6 | `MxFPMul.scala:245-252` | `isUnderflow`: `23 < FLUSH_FLOOR (-9)` is false; no top-end check | `exp = 23` |
| 7 | `MxFPMul.scala:389` | `adjustedExp = 23 + 9` in 5 bits | **0** |
| 8 | `MxFPMul.scala:390` | `isSpecial = adjustedExp(4,3) === 3` | false |
| 9 | `MxFPMul.scala:402-403` | raw float `sExp = 0`, value 1.0 × 2^(0 − 16) | **2^-16** |
| 10 | `resize` → (8,8), zero-gating bypass | exact | `0x3780` |

Over the whole range, with e_p = ⌊log2|p|⌋:

| e_p | biased exp | `adjustedExp` | output |
|---|---|---|---|
| −16 … 7 | −9 … 14 | 0 … 23 | correct |
| 8 … 15 | 15 … 22 | 24 … 31 (`isSpecial`) | 448 |
| 16, 17 (\|p\| ≥ 2^16) | 23, 24 | 32 → 0, 33 → 1 | **1.f × 2^(e_p − 32)** |
| 18 … 31 (E5M2) | 25 … 38 | 2 … 15 | **1.f × 2^(e_p − 32)**, up to 0.75 |

</details>

## The fix

This mirrors `isUnderflow` at the top end:

```scala
val SAT_EXP = (1 << productFmt.exp) - 1
def isOverflow(expSigned: SInt, nExp: UInt, nDir: Bool): Bool = {
  val trueExp = Mux(!nDir, expSigned - nExp.zext, expSigned + nExp.zext)
  trueExp >= SAT_EXP.S
}
// MxPEOutToRaw(..., overflow: Bool)
val saturate = (isSpecial || (overflow && !inputZero)) && !inputNaN
```

- `isOverflow` reads the untruncated `expSignedRaw`, the same input `isUnderflow` uses, after the normalization shift. It is true at or above the binade that `MxPEOutToRaw` already saturates: biased exponent 15 for (4,4).
- All three call sites pass it in: the 4-, 2- and 1-output paths.
- `MxPEOutToRaw` has no caller outside `MxFPMul.scala`, in MxGen or in gemmini.

Changing `+` to `+&` in `MxPEOutToRaw` would **not** be enough, because the exponent was already cut to 5 bits in `AddBit`.

With this fix, every product ≥ 256 comes out as 448 on the BF16 row, and the E4 rows overflow to ±inf again.
- Above 448 this matches Spike.
- Products in [256, 448] are a separate question: they also come out as 448, where Spike keeps them. That is the follow-up PR, which is a proposal.

## Tests

### New: `MxProductOverflowSpec` (treadle, no Verilator)

```
./mill test.testOnly mxgen.MxProductOverflowSpec
```

- **Configuration:** `MxFpMulHarnessBf16Out_NewIO` at gemmini's configuration, with c = 0: `MxConfig.mxGemmini.copy(productFormat = (4,4), accFormat = (8,8) | (4,5))`.
- **Expected values:** computed by `SpikeMxRef`, a port of the product step in gemmini's Spike model ([`mx_fp_math.h:41-69`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/spike/mx_fp_math.h#L41-L69)).
- **E4M3 coverage:** every pair in (448, 512), every pair ≥ 2^15 (including all 396 wrapping pairs), and every 17th pair in between. That is 1,863 of the 10,152 finite pairs with |p| > 448, run on each of the two rows.
- **E5M2:** two vectors at `MxConfig.allAsym`, on each row.
- **Runtime:** about 5 minutes.

| Check (lanes differing from Spike) | `test:` commit (bug present) | `fix:` commit |
|---|---|---|
| E4M3 \|p\| > 448, BF16 row (8,8) | **396** / 1,863 | 0 / 1,863 |
| E4M3 \|p\| > 448, E4 row (4,5) | **396** / 1,863 | 0 / 1,863 |
| E5M2 ≥ 2^16, BF16 row | **5** / 8 | 0 / 8 |
| E5M2 ≥ 2^16, E4 row | **5** / 8 | 0 / 8 |

The unsampled version, with all 10,152 pairs on each row, was also run once (24 min on treadle): 396 / 10,152 failures before the fix and 0 after, on both rows.

### Every code pair against the C++ Spike model

The harness below ran every E4M3×E4M3 pair (mode 8) and every E3M2×E3M2 pair (lane 0 of mode 4), on row 15 (8,8) and row 0 (4,5), with c = 0, on Verilator 5.022. `spike_compare.cc` then recomputed each pair with gemmini's unmodified `mx_fp_math.h`.

Cells are mismatches / pairs, bucketed by |p|; 2,040 NaN-code pairs were skipped.

| Format, row | p = 0 | < 2^-16 | [2^-16, 256) | [256, 448] | (448, 2^16) | ≥ 2^16 |
|---|---|---|---|---|---|---|
| E4M3 row 15, `main` | 0/1012 | 0/20 | 0/51312 | 1948/2020 ¹ | 0/9756 | **396/396** |
| E4M3 row 15, this PR | 0/1012 | 0/20 | 0/51312 | 1948/2020 ¹ | 0/9756 | **0/396** |
| E4M3 row 0, `main` | 0/1012 | 0/20 | 0/51312 | 0/2020 | 0/9756 | **396/396** |
| E4M3 row 0, this PR | 0/1012 | 0/20 | 0/51312 | 0/2020 | 0/9756 | **0/396** |
| E3M2 row 15, `main` / this PR | 0/252 | – | 0/3732 | 72/80 ¹ | 0/32 | – |
| E3M2 row 0, `main` / this PR | 0/252 | – | 0/3732 | 0/80 | 0/32 | – |

¹ This is the separate [256, 448] → 448 saturation, unchanged here.

The fix changes exactly 792 of the 139,264 dumped outputs: the |p| ≥ 2^16 pairs on both rows. Every other output is bit-identical to `main`.

<details><summary>Harness used for the every-pair run (not part of this PR; needs Verilator ≤ 5.022 for chiseltest 6.0.0)</summary>

`test/src/mxgen/MxFpMulProductDump.scala`:

```scala
package mxgen
import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class MxFpMulProductDump extends AnyFlatSpec with ChiselScalatestTester with Matchers {
  def dump(acc: MxFormat, row: String): Unit = {
    val cfg = MxConfig.mxGemmini.copy(productFormat = MxFormat(4, 4), accFormat = acc)
    test(new MxFpMulHarnessBf16Out_NewIO(cfg, lut = false, latency = 0))
      .withAnnotations(Seq(VerilatorBackendAnnotation)) { h =>
      val aW = h.io.in_activation.getWidth; val wW = h.io.in_weights.getWidth
      def types(e: Int, s: Int): Unit = {
        h.io.type_a.exp.poke(e.U); h.io.type_a.sig.poke(s.U)
        h.io.type_w.exp.poke(e.U); h.io.type_w.sig.poke(s.U)
      }
      val sb = new StringBuilder
      def lane0(): Int = (h.io.out_bf16.peek().litValue & 0xFFFF).toInt
      h.io.enable.poke(true.B)
      h.io.c_raw.poke(0.U(16.W))
      types(4, 4)
      for (a <- 0 until 256; w <- 0 until 256) {
        h.io.in_activation.poke(BigInt(a).U(aW.W)); h.io.in_weights.poke(BigInt(w).U(wW.W))
        h.clock.step(1)
        sb.append(f"[DUMP] e4m3 $row $a%02X $w%02X ${lane0()}%04X\n")
      }
      types(3, 3)
      for (a <- 0 until 64; w <- 0 until 64) {
        h.io.in_activation.poke(BigInt(a).U(aW.W)); h.io.in_weights.poke(BigInt(w).U(wW.W))
        h.clock.step(1)
        sb.append(f"[DUMP] e3m2 $row $a%02X $w%02X ${lane0()}%04X\n")
      }
      print(sb)
    }
  }
  behavior of "exhaustive (4,4) product dump"
  it should "dump the BF16 row" in { dump(MxFormat(8, 8), "15") }
  it should "dump an E4 row" in { dump(MxFormat(4, 5), "0") }
}
```

`spike_compare.cc`, built with `g++ -O1 -std=c++17 -I<gemmini>/software/libgemmini/spike` and run as `grep -o '\[DUMP\].*' mill.log | ./spike_compare`:

```cpp
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include "mx_fp_math.h"
using namespace mx;

static uint16_t bits16(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }

static const char* bucket(float ap) {
  if (ap == 0.0f) return "a) p = 0";
  if (ap < ldexpf(1.0f, -16)) return "b) 0 < |p| < 2^-16";
  if (ap < 256.0f) return "c) 2^-16 <= |p| < 256";
  if (ap <= 448.0f) return "d) 256 <= |p| <= 448";
  if (ap < 65536.0f) return "e) 448 < |p| < 2^16";
  return "f) |p| >= 2^16";
}

struct Stat { long total = 0, mism = 0; std::vector<std::string> ex; };

int main() {
  char fmt[8], row[4]; unsigned a, w, rtl;
  std::map<std::string, Stat> st;
  long nan_pairs = 0, lines = 0;
  while (std::scanf(" [DUMP] %7s %3s %x %x %x", fmt, row, &a, &w, &rtl) == 5) {
    lines++;
    const bool e4 = std::strcmp(fmt, "e4m3") == 0;
    const bool r15 = std::strcmp(row, "15") == 0;
    const int ae = r15 ? 8 : 4, am = r15 ? 7 : 4;   // acc e8m7 (row 15) / e4m4 (rows 0-7)
    const float av = e4 ? fp8_e4m3_decode((uint8_t)a) : fp6_e3m2_decode((uint8_t)a);
    const float wv = e4 ? fp8_e4m3_decode((uint8_t)w) : fp6_e3m2_decode((uint8_t)w);
    if (std::isnan(av) || std::isnan(wv)) { nan_pairs++; continue; }
    const float p = av * wv;  // exact: <= 8 significant bits
    const float q = mx_product_quantize_trunc(p, 4, 3);
    const float out = fp_add_exact(fp_quantize_rne(0.0f, ae, am), fp_quantize_rne(q, ae, am), ae, am);
    const uint16_t exp_bits = bits16(out);
    Stat& s = st[std::string(fmt) + " row " + row + "  " + bucket(std::fabs(p))];
    s.total++;
    if (exp_bits != (uint16_t)rtl) {
      s.mism++;
      if (s.ex.size() < 4) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "a=0x%02X b=0x%02X p=%g  RTL=0x%04X  Spike=0x%04X (%g)", a, w, p, rtl, exp_bits, out);
        s.ex.push_back(buf);
      }
    }
  }
  std::printf("lines=%ld  nan-input pairs skipped=%ld\n", lines, nan_pairs);
  std::printf("%-40s %8s %10s\n", "format / row / exact product bucket", "pairs", "mismatch");
  for (auto& kv : st) {
    std::printf("%-40s %8ld %10ld\n", kv.first.c_str(), kv.second.total, kv.second.mism);
    for (auto& e : kv.second.ex) std::printf("      e.g. %s\n", e.c_str());
  }
  return 0;
}
```

</details>

### Existing specs

- **`MxFp8WrapSweep`** (the low end): prints the same output with and without the fix.
- **`MxFpMul_DefaultPath_MxGemmini_Prod44_Acc88_Spec`:** passes.
- **The full simulation runs** were done on treadle and on Verilator 5.022, with mill 1.x and chiseltest 6.0.0.

### Not tested

- **`ZeroGatingEquivSpec`, `LaneGatingEquivSpec` and the other long randomized specs:** about 180k vectors, hours on treadle.
- **The 2-output call site:** `mxGemmini` (modes 0, 4, 8) doesn't elaborate it. `allAsym` does, but no 2-output mode (2, 5, 6, 7, 12, 13) was driven.
- **Lanes 1–3 of the 4-output path:** covered only by the E5M2 vectors. The every-pair run drives lane 0.
- **Quad/LUT modes and mixed-format pairs.**
- **A gemmini SoC simulation** with this MxGen. gemmini CI builds only `GemminiRocketConfig`, which has no MX mesh.

## Why the existing specs don't catch it

- **`MxFp8WrapSweep`** covers only 2^0 … 2^-18.
- **The randomized E4M3 specs** run at `productFormat = (8,8)`, not (4,4). Examples: [`MxGemminiPETest.scala:5-7`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/test/src/mxgen/MxGemminiPETest.scala#L5-L7), [`FP8E4M3OnlyPETest.scala:6`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/test/src/mxgen/FP8E4M3OnlyPETest.scala#L6).
- **The only (4,4) spec,** [`MxFpMulLegacyAddPathTest.scala:8-16`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/test/src/mxgen/MxFpMulLegacyAddPathTest.scala#L8-L16), draws FP4 operands only, whose largest product is 36.
- **`genSmall`** ([`MxPETestBase.scala:100-105`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/test/src/mxgen/MxPETestBase.scala#L100-L105)) never produces E4M3 `0x78`–`0x7E`.

## How gemmini reaches this path

All links are at gemmini `27e74cd9`, which pins MxGen `51d37b79`:

- **The default MX config:** `MxGemminiRocketConfig` ([`chipyard/GemminiConfigs.scala:80`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/chipyard/GemminiConfigs.scala#L80)) → `mxDefault` ([`ConfigsMx.scala:157`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/ConfigsMx.scala#L157)). Its operands are `MxFloat(3,3,2)`, so `peConfig` picks `MxConfig.mxGemmini` ([`Arithmetic.scala:33-37`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/Arithmetic.scala#L33-L37)).
- **The PE copy:** `mac_mx` ([`Arithmetic.scala:605-616`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/Arithmetic.scala#L605-L616)) copies that config with the row's product and accumulator formats and `useMxPEAddRecFN = false`.
- **Per-row precisions** ([`ConfigsMx.scala:17-23`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/ConfigsMx.scala#L17-L23)):
  - the product format is (4,4) on every row;
  - the accumulator is (4,5) on rows 0–7, (4,6) on rows 8–9, (4,7) on rows 10–14, and (8,8) on row 15.
- **Spike's table agrees:** [`params/mx_d16_fp4_e3m2_e4m3_asym_vpu.yaml:9-13`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/params/mx_d16_fp4_e3m2_e4m3_asym_vpu.yaml#L9-L13).
- **The references:**
  - Spike: [`mx_product_saturate`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/spike/mx_fp_math.h#L41-L55), applied per product in the tile loop ([`gemmini.cc:2061`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/spike/gemmini.cc#L2061));
  - the Python golden: [`fp8_matmul_model.py:299-318`](https://github.com/ucb-bar/gemmini-rocc-tests/blob/a8e1f335b223085c8438c61d2f5b7351068df7c2/mx/golden/fp8_matmul_model.py#L299-L318).
  - Both clamp |p| > 448 to ±448, and neither wraps.

## Reachability

The operands are legal, finite E4M3 values. Since `7868b9f`, `0x79`–`0x7E` are finite, and only S.1111.111 is NaN.

The shipped generators don't produce them: `gen_plain.py` draws `randn` elements, which stay below about 5. Data quantized so the block maximum sits near the top of the E4M3 range does produce them.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
