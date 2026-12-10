# MxGen bug: `MxPEOutToRaw` wraps the product exponent for |a·b| ≥ 2^16 and saturates [256, 448] to 448

| | |
|---|---|
| Repository | [ucb-bar/MxGen](https://github.com/ucb-bar/MxGen) at `51d37b79a2e49a93c171bb6788847610448107bb` ("fix single fp6 handling"). On 2026-12-09 this is still the tip of `main`. The repo's other branches, `adder-tree` and `third-party-accum`, are ancestors of `main`, so no upstream branch has a fix |
| Consumer | [ucb-bar/gemmini](https://github.com/ucb-bar/gemmini) **`master`** at `27e74cd9b676e24a904fd876fd841a81a9c9f429` (merge of PR #433, `gemmini-mx-cleanup`). It pins that MxGen commit as submodule `mxgen` |
| Earlier consumer | This report was first written against branch `gemmini-mx-cleanup` at `28009625`. Master differs from that commit only in `.gitignore` and gemmini's standalone `build.sbt`. The following are byte-identical: `src/`, `chipyard/`, and the submodule pins (mxgen `51d37b79`, libgemmini `0b6b8300`, gemmini-rocc-tests `a8e1f335`) |
| Where | `src/main/scala/mxgen/MxFPMul.scala:380-406` (`MxPEOutToRaw`). The exponent is first cut to 5 bits at `src/main/scala/mxgen/MxExp.scala:69` |
| Path | The default add chain (`useMxPEAddRecFN = false`, `useFpnewAdder = false`) at `productFormat = (4,4)`. All 16 rows of the default MX mesh use it (`MxGemminiRocketConfig`, PE `MxConfig.mxGemmini`). So do the `MxAllAsym…` configs (PE `MxConfig.allAsym`, which adds E5M2). The `bf16Arith` configs use product format (8,8), whose 9-bit product exponent covers every E4M3 product; they were not simulated |
| How established | Simulated with MxGen's own mill + chiseltest harness (`MxFpMulHarnessBf16Out_NewIO`), on treadle and on Verilator 5.022. Every E4M3×E4M3 and E3M2×E3M2 code pair was run on the BF16 row and on an E4 row, and compared against gemmini's Spike MX model (`mx_fp_math.h`). Re-run on 2026-12-09 from gemmini master's own `mxgen` checkout, with byte-identical results (see [Status at gemmini master](#status-at-gemmini-master-2026-12-09)) |
| Tests and fixes | Pushed 2026-12-09 to the user's forks, as two stacked PR branches on top of `51d37b79`:<br>• [grammy117/MxGen `fix/product-exponent-wrap`](https://github.com/grammy117/MxGen/tree/fix/product-exponent-wrap): `2adf08e` adds `MxProductOverflowSpec` (red), `f9fc0e9` fix A (green);<br>• [grammy117/MxGen `fix/product-top-binade`](https://github.com/grammy117/MxGen/tree/fix/product-top-binade): `b51b450` adds `MxProductTopBinadeSpec` (red), `4a47327` fix B (green).<br>The matching gemmini branches only move the `mxgen` pointer: [grammy117/gemmini `mxgen-product-exponent-wrap`](https://github.com/grammy117/gemmini/tree/mxgen-product-exponent-wrap) and [`mxgen-product-top-binade`](https://github.com/grammy117/gemmini/tree/mxgen-product-top-binade).<br>PR bodies are in `rtl-numerics/product-wrap/master-27e74cd9/prs/`; the PRs are not opened yet. The tree at `4a47327` is byte-identical to the earlier local `fix/product-top-binade` (`1a08da7`), so every result below still applies. The `src/` tree at `f9fc0e9` matches fix A |

## Summary

The product path has two defects, both in `MxPEOutToRaw`.

1. **The exponent wraps (bug).** A product with |a·b| ≥ 2^16 comes out 2^32 times too small. Its sign is kept and no flag is raised. For example, 256 × 256 gives 2^-16. This hits 396 of the 64,516 non-NaN E4M3 pairs, in every row.
   - In the BF16 mesh row the result is 2^-16, where Spike gives 448.
   - In the E4 rows the result is +0, where Spike gives +inf. An overflow you could detect becomes a value you can't.
   - For E4M3, the smallest wrapping product is `0x72 × 0x7D` = 160 × 416 = 66560. The exhaustive count is below.
   - E5M2 (at `allAsym`) wraps over 2^16 … 2^31, so the wrong value can be as large as 0.75. For example, 57344 × 57344 gives 0.75, where Spike gives 448 (row 15) or +inf (E4 rows).
2. **Products from 256 to 448 saturate to 448.** Spike disagrees, and it isn't clear whether this is intended. In the BF16 row, any product in [256, 448] comes out as 448, so 1,948 E4M3 pairs and 72 E3M2 pairs differ from Spike. That includes `0x78` (256) × 1.0, so x·1 ≠ x. Spike keeps these products, truncated to 3 fraction bits. Both E4M3 and E3M2 operands reach this case.

**Mismatch with the references.** Two references disagree with the RTL:
- gemmini's Spike model, `software/libgemmini/spike/mx_fp_math.h:41-69`;
- its Python golden, `software/gemmini-rocc-tests/mx/golden/fp8_matmul_model.py:299-318`.

Both clamp only products above 448, and neither wraps. The comment at `MxFPMul.scala:57-59` says this path "stays bit-exact against the Spike reference".

**Origin.** The comment at `MxFPMul.scala:50-59` already describes the same wrap at the low end ("Below that the exponent field wraps and MxPEOutToRaw reads it as OVERFLOW -> saturates to a huge value (~448)"). The `FLUSH_FLOOR` / `isUnderflow` check fixed that end. Issue 1 is the mirror image at the high end, and nothing checks for it.

## Status at gemmini master (2026-12-09)

Gemmini master still has both defects. Everything was re-run from fresh clones of gemmini master `27e74cd9`, its `mxgen` submodule, and MxGen `main`:

| Run | Result against the earlier run (gemmini-mx-cleanup `28009625`) |
|---|---|
| `MxFp8TopWrapSweep` and upstream `MxFp8WrapSweep` on treadle | All 40 printed lines identical |
| `MxFpMulProductDump` on Verilator 5.022: every E4M3×E4M3 pair in mode8 and every E3M2×E3M2 pair on lane 0 of mode4, at row 15 and row 0 | All 139,264 lines byte-identical |
| `spike_ref` and `spike_compare`, rebuilt against master's `software/libgemmini` (`mx_fp_math.h` byte-identical) | Same output; same mismatch table |
| The new self-checking specs (below) at `51d37b79` | Both fail, on exactly the pairs the C++ comparison flags |

Every `path:line` cited in this report was rechecked against master's tree and its submodule checkouts. Note that `GemminiConfigs.scala` lives at the gemmini repo root, in `chipyard/GemminiConfigs.scala`.

## How gemmini reaches this path

Line numbers are for gemmini master `27e74cd9`.

- `MxGemminiRocketConfig` (`chipyard/GemminiConfigs.scala:80`) builds `MxRocket(mx.mxDefault)`.
- `mxDefault = vpu(standaloneMxFPConfig)` (`src/main/scala/gemmini/ConfigsMx.scala:157`). Its operand type is `MxFloat(3,3,2, pad=false)`, a 12-bit bus with no `meshConfig`.
- So `MxFloat.peConfig` picks `MxConfig.mxGemmini` (`Arithmetic.scala:33-37`): the exponent width is under 5 and the significand width under 4.
- `mac_mx` (`Arithmetic.scala:605-616`) copies that config with:
  - `productFormat` = the row's product precision;
  - `accFormat` = the row's accumulator precision;
  - `useMxPEAddRecFN = false`, which selects the default chain at `MxFPMul.scala:117`.
- Per-row precisions (`ConfigsMx.scala:17-23`):
  - `prodPrecision` is `(4,4)` on every row.
  - `accPrecision(16)` is `(4,5)` on rows 0–7, `(4,6)` on rows 8–9, `(4,7)` on rows 10–14, and `(8,8)` (BF16) on row 15.
  - In the weight-stationary mesh, row r takes K index r, so row 15 handles the K indices with k mod 16 = 15.
- Spike's per-row table agrees. `software/libgemmini/params/mx_d16_fp4_e3m2_e4m3_asym_vpu.yaml:9-13` gives product `e4m3` on every row and accumulator `e8m7` on row 15.

The specs and sweeps below use MxGen's own test harness with `MxConfig.mxGemmini.copy(productFormat = (4,4), accFormat = …)`. That is the same setup as the existing `MxFp8WrapSweep`. Its bus width (12) matches gemmini's operand width, and the harness picks the PE mode with the same `requiredPEMode` as gemmini.

## Reproduction

### Self-checking specs: fork branches `fix/product-exponent-wrap` and `fix/product-top-binade`

`test/src/mxgen/MxProductRangeSpec.scala` adds two specs. They run on treadle and need no Verilator and no `forkEnv`. Mill runs the two specs in parallel JVMs, so they take about 5 minutes wall-clock (5 min 17 s here, including compilation).

```
git checkout 2adf08e   # spec for issue 1 only; then f9fc0e9 (fix A), b51b450 (+ spec for issue 2), 4a47327 (fix B)
./mill test.testOnly mxgen.MxProductOverflowSpec mxgen.MxProductTopBinadeSpec
```

- **Expected values** come from `SpikeMxRef`, a Scala port of the product step in `mx_fp_math.h`:
  - `fp8_e4m3_decode`, `fp6_e3m2_decode` and `fp8_e5m2_decode`;
  - `mx_product_quantize_trunc` / `mx_product_saturate` at product format e4m3;
  - the accumulator conversion for c = 0 (BF16 on row 15, e4m4 on row 0).
- **The port agrees with the C++ model on every vector.** With fix B, the RTL matches the C++ model on all 137,224 compared pairs (2,040 NaN-code pairs skipped), and matches `SpikeMxRef` on every spec vector.
- **`MxProductOverflowSpec` (issue 1)** checks E4M3 × E4M3 products with |p| > 448 on rows 15 and 0, plus E5M2 × E5M2 at `MxConfig.allAsym` up to 2^31.
  - It keeps every pair in (448, 512) and every pair ≥ 2^15, which includes all 396 wrapping pairs.
  - In between, it keeps every 17th code pair. That reaches each binade from 2^9 to 2^14 with every mantissa and sign: 1,863 of the 10,152 pairs.
  - The full 10,152-pair version (24 min on treadle) was run once on each branch, with the results in the second table below.
- **`MxProductTopBinadeSpec` (issue 2)** checks every E4M3 and E3M2 pair with |p| in [256, 448] on row 15, plus E5M2 16 × 16 at `allAsym`.
  - E3M2 is in dual mode, with each pair on each of the four lanes.
  - An E4 row control checks that these products still overflow to ±inf there.

**Committed (sampled) specs**: each cell is lanes differing from Spike / lanes checked.

| Check | `51d37b79` + specs (`2adf08e` / `b51b450`) | + fix A (`f9fc0e9` / `b51b450`) | + fix B (`4a47327`) |
|---|---|---|---|
| E4M3 \|p\| > 448, row 15 (8,8) | **396** / 1,863 | 0 / 1,863 | 0 / 1,863 |
| E4M3 \|p\| > 448, row 0 (4,5) | **396** / 1,863 | 0 / 1,863 | 0 / 1,863 |
| E5M2 ≥ 2^16, row 15 (2 vectors × 4 lanes) | **5** / 8 | 0 / 8 | 0 / 8 |
| E5M2 ≥ 2^16, row 0 | **5** / 8 | 0 / 8 | 0 / 8 |
| E4M3 [256, 448], row 15 | **1,948** / 2,020 | **1,948** / 2,020 | 0 / 2,020 |
| E3M2 [256, 448], row 15, all 4 lanes | **288** / 1,280 | **288** / 1,280 | 0 / 1,280 |
| E5M2 16 × 16 = 256, row 15 | **1** / 4 | **1** / 4 | 0 / 4 |
| E4M3 [256, 448], row 0 (control) | 0 / 2,020 | 0 / 2,020 | 0 / 2,020 |

**Full \|p\| > 448 bucket**, run once per branch:

| Check | `51d37b79` | + fix A | + fix B |
|---|---|---|---|
| E4M3 \|p\| > 448, row 15 | **396** / 10,152 | 0 / 10,152 | 0 / 10,152 |
| E4M3 \|p\| > 448, row 0 | **396** / 10,152 | 0 / 10,152 | 0 / 10,152 |

### Printed sweep and every-pair dump

The earlier, print-only harnesses are not part of the fork. They live in `out/scratch/rtl-numerics/product-wrap/`.

1. Add `MxFp8TopWrapSweep.scala` to `test/src/mxgen/` and run `./mill test.testOnly mxgen.MxFp8TopWrapSweep`. This uses treadle and takes about 20 s.
2. For the check over every code pair, also add `MxFpMulProductDump.scala` and run it the same way. It needs Verilator on the forked test JVM's PATH:
   - Mill 1.x doesn't pass PATH through, so set it with `forkEnv` (see `test-package.mill.yaml`).
   - It needs Verilator ≤ 5.022. chiseltest 6.0.0's harness uses `WData`, which Verilator 5.054 no longer provides.
   - It takes about 5 minutes.

The RTL values below come from `rtl_sweep.log`. The Spike values were computed by gemmini's own `mx_fp_math.h`, through `spike_ref.cc` (output in `spike_ref.log`), using the same per-product steps as the Spike tile loop (`gemmini.cc:2061-2064`). All cases have c = 0 unless noted.

**E4M3 × E4M3 (single mode, mode8):**

| Row (acc) | A × W | Exact a·b | RTL | Spike | |
|---|---|---|---|---|---|
| 15 (8,8) | `0x38 × 0x38` | 1 | `0x3F80` 1 | `0x3F80` 1 | control |
| 15 (8,8) | `0x57 × 0x57` | 225 | `0x4360` 224 | `0x4360` 224 | control (truncation to 3 fraction bits) |
| 15 (8,8) | `0x58 × 0x58` | 256 | `0x43E0` **448** | `0x4380` 256 | issue 2 |
| 15 (8,8) | `0x78 × 0x38` | 256 × 1.0 | `0x43E0` **448** | `0x4380` 256 | issue 2 |
| 15 (8,8) | `0x7E × 0x38` | 448 | `0x43E0` 448 | `0x43E0` 448 | agree |
| 15 (8,8) | `0x78 × 0x40` | 512 | `0x43E0` 448 | `0x43E0` 448 | agree |
| 15 (8,8) | `0x77 × 0x77` | 57600 | `0x43E0` 448 | `0x43E0` 448 | agree |
| 15 (8,8) | `0x78 × 0x78` | 65536 | `0x3780` **2^-16** | `0x43E0` 448 | issue 1 |
| 15 (8,8) | `0x7E × 0x7E` | 200704 | `0x3840` **1.5·2^-15** | `0x43E0` 448 | issue 1 |
| 15 (8,8) | `0xF8 × 0x78` | −65536 | `0xB780` **−2^-16** | `0xC3E0` −448 | issue 1 |
| 15 (8,8) | `0x78 × 0x78`, c = 1.0 | 65537 | `0x3F80` **1.0** | `0x43E0` 448 | issue 1: the product vanishes |
| 0 (4,5) | `0x58 × 0x58` | 256 | `0x7F80` +inf | `0x7F80` +inf | agree |
| 0 (4,5) | `0x78 × 0x78` | 65536 | `0x0000` **+0** | `0x7F80` +inf | issue 1 |
| 0 (4,5) | `0x78 × 0x78`, c = 1.0 | 65537 | `0x3F80` **1.0** | `0x7F80` +inf | issue 1: the overflow is hidden |

With fix B applied, all of these rows match Spike (`logs/rtl_sweep-fixB.log`). With fix A only, the issue-1 rows match Spike and the issue-2 rows are unchanged.

**E3M2 × E3M2 (dual mode, mode4), row 15.** Lanes are a0w0, a0w1, a1w0, a1w1.

| A = (a0, a1), W = (w0, w1) | Exact products | RTL lanes | Spike lanes |
|---|---|---|---|
| (16, 1) × (16, 1) | 256, 16, 16, 1 | **448**, 16, 16, 1 | 256, 16, 16, 1 |
| (20, 28) × (16, 28) | 320, 560, 448, 784 | **448**, 448, 448, 448 | 320, 448, 448, 448 |

**E5M2 × E5M2 (dual mode, mode4) at `MxConfig.allAsym`**, i.e. the `MxAllAsym` PE. Lanes are a0w0, a0w1, a1w0, a1w1.

| Row (acc) | A = W | Exact products | RTL lanes | Spike lanes |
|---|---|---|---|---|
| 15 (8,8) | (1, 16) | 1, 16, 16, 256 | 1, 16, 16, **448** | 1, 16, 16, 256 |
| 15 (8,8) | (256, 4096) | 2^16, 2^20, 2^20, 2^24 | **2^-16, 2^-12, 2^-12, 2^-8** | 448, 448, 448, 448 |
| 15 (8,8) | (57344, 1) | ≈ 1.53·2^31, 57344, 57344, 1 | **0.75**, 448, 448, 1 | 448, 448, 448, 1 |
| 0 (4,5) | (256, 4096) | 2^16, 2^20, 2^20, 2^24 | **0, 0, 0, 2^-8** | +inf × 4 |
| 0 (4,5) | (57344, 1) | ≈ 1.53·2^31, 57344, 57344, 1 | **0.75**, +inf, +inf, 1 | +inf, +inf, +inf, 1 |

## Walkthrough: `0x78 × 0x78` (256 × 256) on row 15

| # | Where | What happens | Value |
|---|---|---|---|
| 1 | `MxFpMulCore.scala:76-85` | Decode `0x78`: `rawExp = 15`, `rawSig = 000`. `isNaN = rawExp.andR && rawSig.andR` is false, so the operand is finite, 256. The slot exponent is `adjExp = (15 -% 7) -% 1` | 7 for each operand |
| 2 | `MxPE` | The 4-bit significand product `1000b × 1000b` (6 fraction bits) | `0100_0000b` = 1.0 |
| 3 | `MxExp.scala:66-68` (`AddBit`, lane 0, `elemW = 4`) | `partial1 = 7 +& 7`. Then `result = partial1 +& (2 + bias)`, with `bias = 7` for the (4,4) product format | `result = 23`, the biased product exponent (2^(23-7) = 2^16) |
| 4 | `MxExp.scala:69` | `io.y` keeps `result(4,0)`, i.e. productFmt.exp + 1 = 5 bits. That still holds 23, but the field's range is now only 0..31 | `peExp = 23` |
| 5 | `MxExp.scala:72` | `io.signedExp` keeps the full value in a 7-bit SInt. Only `isUnderflow` reads it | `expSignedRaw = 23` |
| 6 | `MxFPMul.scala:134-143` (`normalize`, 8 → 3 bits) | The MSB is 0 and the next bit is 1, so `leftShift = 1`, `expAdj = 0`, fraction `000` | |
| 7 | `MxFPMul.scala:245-252` (`out1_toRec`) | `exp = peExp -% 0`. `isUnderflow`: `23 < FLUSH_FLOOR (-9)` is false. Nothing on this path tests the top end | `exp = 23` |
| 8 | `MxFPMul.scala:389` | `adjustedExp = expIn + 9`. Chisel `+` keeps the wider operand's width, 5 bits, so 23 + 9 = 32 wraps | **`adjustedExp = 0`** |
| 9 | `MxFPMul.scala:390` | `isSpecial = adjustedExp(4,3) === 3` is false, because the top bits of 0 are `00` | no saturation |
| 10 | `MxFPMul.scala:402-403` | `sExp = 0`, `sig = 0 ## 1 ## 000`. In hardfloat's RawFloat convention the value is 1.0 × 2^(sExp − 2^expWidth) | 2^(0−16) = **2^-16** |
| 11 | `MxFPMul.scala:160-168, 279-283` (`resize` to (8,8)) | Exact | BF16 `0x3780` |
| 12 | `MxFPMul.scala:301-316` (zero gating, c = 0) | `byC` returns the rounded product | output **`0x3780`** instead of 65536 (`0x4780`) or Spike's 448 (`0x43E0`) |

`MxPEOutToRaw` follows hardfloat's `rawFloatFromFN`: the same rebias by 2^(expWidth−1) + 1, and the same `isSpecial` test on the top two bits. In `rawFloatFromFN` the input exponent is at most 2^expWidth − 1 = 15, so `expIn + 9` never exceeds 24 and the (expWidth+1)-bit `+` is safe. Here the input exponent of an E4M3×E4M3 product reaches 24 (448 × 448 ≈ 2^17.6, biased by 7), so the sum wraps.

Over the full range, let e_p = ⌊log2|a·b|⌋, so `expIn` = e_p + 7. E4M3 products reach e_p = 17 and E5M2 products reach 31. `expIn` is taken mod 32 at `MxExp.scala:69`.

| e_p | expIn | `adjustedExp` (5-bit) | Output of `MxPEOutToRaw` |
|---|---|---|---|
| −16 … 7 | −9 … 14 | 0 … 23 | correct; products below 2^-16 are flushed by `isUnderflow` |
| 8 … 15 (\|p\| in [256, 2^16)) | 15 … 22 | 24 … 31, so `isSpecial` | 448 (issue 2 for \|p\| ≤ 448) |
| 16, 17 (\|p\| ≥ 2^16) | 23, 24 | 32 → 0, 33 → 1 | 1.f × 2^(e_p − 32) (issue 1) |
| 18 … 31 (E5M2 only) | 25 … 38 | 2 … 15 | 1.f × 2^(e_p − 32), up to 0.75 (issue 1) |

The same arithmetic explains issue 2. For `0x58 × 0x58` (16 × 16), step 3 gives `result = 3 + 3 + 9 = 15`, so `adjustedExp = 24 = 11000b` and `isSpecial` fires. `MxFPMul.scala:392-403` then substitutes `satExp = 24` and `satFrac = 110b`, which is 1.75 × 2^8 = 448, for the true 256.

The (4,4) product format follows hardfloat, which reserves the top binade (biased exponent 15) for inf/NaN, so it has no finite encoding for [256, 512). OCP E4M3 does use that binade, for values up to 448, and Spike keeps them.

The raw float that `MxPEOutToRaw` emits can carry the binade, though. Its 6-bit `sExp` holds 24 (2^8) as an ordinary finite exponent, which is how the saturated 448 already travels through `RoundAnyRawFNToRecFN`. That is why fix B needs no wider format.

## Every code pair against Spike

`MxFpMulProductDump.scala` runs, at row 15 (8,8) and row 0 (4,5) with c = 0:
- every E4M3×E4M3 code pair in mode8;
- every E3M2×E3M2 pair on lane 0 of mode4.

`spike_compare.cc` recomputes each pair with `mx_fp_math.h` and buckets the mismatches by the exact product magnitude. Pairs with an E4M3 NaN code (`0x7F`, `0xFF`) are skipped.

Each cell is mismatches / pairs, bucketed by the exact product |p| = |a·b|. The bold counts are from unpatched MxGen `51d37b79`. This table was recreated byte-for-byte at gemmini master.

Scope: this covers E4M3 (mode8) and E3M2 (mode4, lane 0) at `MxConfig.mxGemmini`. E5M2 was checked only with the sweep and the specs, not exhaustively.

| Format, row (acc) | p = 0 | 0 < \|p\| < 2^-16 | 2^-16 ≤ \|p\| < 256 | 256 ≤ \|p\| ≤ 448 | 448 < \|p\| < 2^16 | \|p\| ≥ 2^16 |
|---|---|---|---|---|---|---|
| E4M3, row 15 (8,8) | 0 / 1012 | 0 / 20 | 0 / 51312 | **1948** / 2020 | 0 / 9756 | **396** / 396 |
| E4M3, row 0 (4,5) | 0 / 1012 | 0 / 20 | 0 / 51312 | 0 / 2020 | 0 / 9756 | **396** / 396 |
| E3M2, row 15 (8,8) | 0 / 252 | – | 0 / 3732 | **72** / 80 | 0 / 32 | – |
| E3M2, row 0 (4,5) | 0 / 252 | – | 0 / 3732 | 0 / 80 | 0 / 32 | – |

With the fixes:
- **Fix A:** the |p| ≥ 2^16 column goes to 0 / 396 on both rows, and nothing else changes.
- **Fix B:** every cell is 0.

The table shows the following (each point checked against the dump; 2,040 NaN-code pairs skipped):

- **Outside the two defects, the RTL matches Spike on every pair.** That covers:
  - the low-end flush (2^-16 floor);
  - truncation to 3 fraction bits;
  - signed zero;
  - saturation of (448, 2^16) to 448 on row 15, or overflow to inf on row 0.
- **Issue 1.** All 396 E4M3 pairs with |p| ≥ 2^16 mismatch, on both rows.
  - That is 99 magnitude pairs × 4 sign combinations. The smallest operands are `0x72` (160) × `0x7D`/`0x7E` (416/448).
  - Every row-15 output equals ±1.f × 2^(e_p − 32), where f is the 3-bit-truncated fraction. So the result is the true product scaled down by exactly 2^32.
  - Row 0 gives +0 for every one of these pairs, including the negative products, where Spike gives ±inf.
- **Issue 2.** On row 15, every one of the 2,100 pairs with |p| in [256, 448] outputs exactly ±448 (`0x43E0` / `0xC3E0`).
  - Only the 72 E4M3 and 8 E3M2 pairs with |p| = 448 agree with Spike.
  - On row 0 this bucket agrees, because both models overflow to inf.
- **Two simulators agree.** The dump ran on Verilator 5.022 and the sweep on treadle. They give the same output on all 12 cases they share.

## Why the existing tests don't catch it

- `MxFp8WrapSweep` (`test/src/mxgen/MxFp8WrapSweep.scala`) sweeps only 2^0 down to 2^-18, the low end that `FLUSH_FLOOR` fixed.
- The self-checking randomized specs for E4M3 run at `productFormat = (8,8)`, not the (4,4) that gemmini builds. Examples: `MxGemminiPETest.scala:5-7`, `FP8E4M3OnlyPETest.scala:6`, `FullPETest.scala:133`.
- The only randomized spec at (4,4)/(8,8) is `MxFpMul_DefaultPath_MxGemmini_Prod44_Acc88_Spec` (`MxFpMulLegacyAddPathTest.scala:8-16`). It draws only FP4 operands, whose largest product is 36.
- `genSmall` (`MxPETestBase.scala:100-105`) draws E4M3 exponent fields 1..14, so it never produces `0x78`–`0x7E`.
- The gemmini-rocc-tests MX generator (`software/gemmini-rocc-tests/mx/golden/gen_plain.py:163-177`) draws elements as `randn` rounded to the element format, with scales chosen independently of the data. Elements stay below about 5, far from 16 or 160.

## Reachability

- The operands involved are legal, finite E4M3 values.
  - `0x78` (256) was already finite at MxGen `646707e`.
  - MxGen `7868b9f` (2026-11-21, "fix some nan handling e4m3") made `0x79`–`0x7E` finite too; only S.1111.111 is NaN.
- **Issue 1** needs |a|·|b| ≥ 2^16, in any row.
  - For E4M3 that needs both operands ≥ 160; the smallest wrapping product is 160 × 416 = 66560. Not every such pair wraps: 256 × 160 doesn't.
  - For E5M2 it is any product of 2^16 or more, for example 256 × 256 or 2^12 × 2^12.
  - In rows 0–14 the correct result is an overflow to inf, both in Spike and in the RTL's own E4 lanes. The wrap replaces that inf with a near-zero value, so the overflow disappears silently.
- **Issue 2** needs |a·b| in [256, 448] on row 15. For example, one operand in `0x78`–`0x7E` and the other 1.0, or 16 × 16.
- The shipped test generators don't produce such elements. Data quantized with a scale that puts the block maximum near the top of the E4M3 range does.

## Fixes

### Fix A, for issue 1: branch `fix/product-exponent-wrap` (`f9fc0e9`)

Fix A mirrors `isUnderflow` at the top end. It is the same patch as `mxgen-product-overflow.patch`; the patched `MxFPMul.scala` is byte-identical.
- From the untruncated `expSignedRaw`, it computes `isOverflow`: true when the biased product exponent is ≥ 2^productFmt.exp − 1 = 15.
- `MxPEOutToRaw` saturates when that is set and the product isn't zero.
- All three call sites (4-, 2- and 1-output) pass it in.

Changing `+` to `+&` at `MxFPMul.scala:389` would **not** be enough. The exponent has already been reduced to 5 bits at `MxExp.scala:69`, before `MxPEOutToRaw` sees it.

Results (2026-12-09, rebuilt on top of master's MxGen pin):
- **Issue 1 is fixed.** `MxProductOverflowSpec` passes, on the full 10,152-pair bucket and on the committed sample, on both rows and for E5M2.
  - The exhaustive dump changes exactly the 792 |p| ≥ 2^16 lines.
  - It is byte-identical to the dump of the earlier simulation of this patch.
- **Issue 2 is unchanged.** `MxProductTopBinadeSpec` still fails with the same counts as at `51d37b79`.
- **Upstream checks pass:**
  - `MxFp8WrapSweep` prints the same 18 lines as unpatched;
  - `MxFpMul_DefaultPath_MxGemmini_Prod44_Acc88_Spec` passes.

With fix A, every product ≥ 256 comes out as 448 on the (4,4) path. Above 448 this matches Spike; [256, 448] is issue 2. The E4 rows overflow to inf again.

### Fix B, for issue 2 (optional): branch `fix/product-top-binade` (`4a47327`)

Fix B is one commit on top of fix A. It makes the RTL follow Spike and the Python golden.
- `MxFpMul` adds `isTopBinade` (untruncated product exponent = 15) and passes it to `MxPEOutToRaw` at all three call sites.
- For the (4,4) product format, `MxPEOutToRaw` then keeps a top-binade product whose fraction is not all ones, instead of saturating it.
  - That is `keepTop = topBinade && expIn === 15 && !fractIn.andR && !inputZero`.
  - Such a product is 256, 288, …, 448 after truncation.
  - Its `adjustedExp` (24) already encodes 2^8 in the raw float, the same way `satExp` does for 448. So the resize gives the exact value on the BF16 row and ±inf on the E4 rows, with no wider format.
- Fraction `111b` (|p| ≥ 480, truncated) and everything above still saturate to 448, as Spike's `mx_product_saturate` does.
- `keepTop` also requires the 5-bit `expIn` to be 15, so if the two exponent sources ever disagree it falls back to today's saturation.
- Other product formats are unchanged.

Results:
- **All checks pass.** `MxProductOverflowSpec` and `MxProductTopBinadeSpec` pass (exit 0).
- **The exhaustive dump matches Spike on all 137,224 compared pairs:** every non-NaN E4M3 pair and every E3M2 pair on lane 0, on both rows (2,040 NaN-code pairs skipped). There are 0 mismatches in every bucket.
- **Fix B changes only the issue-2 cases.** Relative to fix A, it changes exactly 2,020 dump lines: the 1,948 E4M3 and 72 E3M2 row-15 pairs with |p| in [256, 440]. Nothing else moves.
- **The printed sweep now matches Spike on every case:**
  - 256 × 1 = 256;
  - (20, 28) × (16, 28) gives 320, 448, 448, 448;
  - E5M2 (1, 16)² gives 1, 16, 16, 256 on row 15;
  - row 0 is still +inf for 256.
- **Upstream checks pass:** `MxFp8WrapSweep` prints the same 18 lines as unpatched, and `…Prod44_Acc88_Spec` passes.
- **Rows 8–14 still overflow.** Fix B is the only change that alters what those rows receive: finite 256–440 instead of a saturated 448. A one-off, uncommitted check confirms they are unaffected. It drove 3,915 E4M3 pairs with |p| ≥ 256 (all of [256, 512] and ≥ 2^15, plus every 17th pair in between) at accFormat (4,6) (rows 8–9) and (4,7) (rows 10–14). Both overflow every product to ±inf, 0 differing from Spike (`logs/rows8to14-fixB.clean.log`).

### Option C, for issue 2: change the models instead (not built)

Keep fix A in the RTL and change both models so that products in [256, 448] saturate to 448:
- the e4m3 branch of `mx_product_saturate` in Spike (`software/libgemmini/spike/mx_fp_math.h:41-55`);
- `mx_product_saturate` in the Python golden (`software/gemmini-rocc-tests/mx/golden/fp8_matmul_model.py:299-318`).

The change: for product format e4m3, clamp |p| ≥ 256 to ±448 instead of only |p| > 448. These live in ucb-bar/libgemmini and ucb-bar/gemmini-rocc-tests, not MxGen.

Rows 0–14 are unaffected, since they overflow to inf at 256 either way. The specs here would then need `saturateE4M3` in `SpikeMxRef` changed to match.

### Not exercised with either fix

Check these before merging:
- **Other upstream specs**, including `ZeroGatingEquivSpec` and `LaneGatingEquivSpec`. On treadle they would take hours here (about 180k vectors).
- **The 2-output call site.** `mxGemmini` (modes 0, 4 and 8) doesn't elaborate it. `allAsym` does, but no 2-output mode (2, 5, 6, 7, 12, 13) was driven.
  - Fix B's `expIn === 15` guard exists because that site reads `trueExp` from `expSignedW(esIdx)` and `expIn` from `peExpW(ln)`, and these differ in act-single modes.
- **Lanes 1–3 of the 4-output path.** The every-pair dump drives lane 0 only. The specs cover lanes 1–3 only for the [256, 448] E3M2 pairs and the E5M2 vectors.
- **The quad/LUT modes and mixed-format pairs.**
- **A gemmini-level simulation** (an `MxGemminiRocketConfig` SoC with a fixed MxGen). Neither fix has been run inside gemmini.

`MxPEOutToRaw` has no caller outside `MxFPMul.scala`, in MxGen or in gemmini, so the new arguments break nothing else.

## Issue 2: a decision for the maintainers

Either behaviour may be intended. Under the hardfloat convention, the (4,4) product format cannot hold [256, 448], and the RTL's choice is internally consistent: everything in the reserved binade becomes 448. The models are written as if those products were kept.

The Python golden shows the same tension. Its docstring (`fp8_matmul_model.py:300-305`) describes the hardware saturating the special binade, but its code clamps only `ax > max_normal` = 448.

Whichever behaviour is chosen, either the RTL or both models must change:
- **Keep the models: fix B.** A one-commit RTL change that matches Spike on every code pair.
- **Keep the hardware: option C.** Fix A only in the RTL, plus the clamp change in Spike and in the Python golden. Document the [256, 448] → 448 saturation.

## Attached evidence

The original evidence is in `out/scratch/rtl-numerics/product-wrap/`:

- **Harnesses and drivers:**
  - `MxFp8TopWrapSweep.scala`: the printed sweep above.
  - `MxFpMulProductDump.scala`: the dump of every code pair (Verilator backend).
  - `spike_ref.cc`, `spike_compare.cc`: Spike-model drivers; they include gemmini's `mx_fp_math.h` unchanged.
- **Build setup:**
  - `test-package.mill.yaml`: MxGen's `test/package.mill.yaml` plus a `forkEnv` PATH.
  - `bin/make`: caps chiseltest's `make -j <nproc>` at `-j4` on a shared host.
  - `run-sweep.sh`: runs MxGen's mill build with every cache on `/scratch`.
- **Patch:** `mxgen-product-overflow.patch`, which is fix A.
- **Logs from the first run (gemmini-mx-cleanup `28009625`):**
  - `logs/rtl_sweep.log`, `logs/spike_ref.log`: the tables above.
  - `logs/compare-pristine.txt`, `logs/compare-patched.txt`: the comparison of every code pair.
  - `logs/changed-pairs-buckets.txt`: the pairs whose output fix A changed, all with |p| ≥ 2^16.
  - `logs/dump-*.txt.gz`: raw RTL output for every pair.
  - `logs/rtl_sweep_patched.log`: the sweep with fix A applied.
  - `logs/mill-sweep-e5m2.log`, `logs/mill-sweep-patched-e5m2.log`: the sweep including E5M2, unpatched and with fix A. `logs/mill-sweep.log` also has upstream's `MxFp8WrapSweep` output.
  - `logs/mill-*.log`: full mill output. It contains local `/scratch` paths.

The 2026-12-09 re-run at gemmini master and the fork are in `out/scratch/rtl-numerics/product-wrap/master-27e74cd9/`:

- **Recreation at master:**
  - `logs/dump-master.txt.gz`, `logs/compare-master.txt`: identical to `dump-pristine` / `compare-pristine`.
  - `logs/dump-fixA.txt.gz`, `logs/dump-fixB.txt.gz`: the every-pair dumps with each fix.
  - `logs/sweep-master.sorted`: the 40 sweep lines.
- **Fix runs:**
  - `logs/compare-fixA.txt`, `logs/compare-fixB.txt`: the every-pair comparison with each fix.
  - `logs/changed-fixA-to-fixB.txt`: the 2,020 pairs that fix B changes.
  - `logs/rtl_sweep-fixA.log`, `logs/rtl_sweep-fixB.log`: the printed sweep with each fix.
- **Spec runs:**
  - `logs/spec-unpatched.clean.log`, `logs/mill-fix{A,B}.clean.log`: the full-bucket spec runs, plus the dumps, sweeps and upstream checks.
  - `logs/spec-{repro,fixA,fixB}-sampled.clean.log`: the committed specs on each branch.
- **Fork patches:** `fork-patches/`, made with `git format-patch 51d37b79..fix/product-top-binade`. They hold all three fork commits, so the fork can be rebuilt from MxGen `51d37b79` without the local clone.
- **Scripts:** `run-mill.sh`, the runner used for all of the above.
