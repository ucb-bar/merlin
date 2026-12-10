**Title:** [Proposal] MxPEOutToRaw: keep products in [256, 448] instead of saturating them to 448

**Base:** `ucb-bar/MxGen:main` ← **Head:** `grammy117/MxGen:fix/product-top-binade`. Open as a **draft**.

---

> **Depends on #3** (saturate products whose exponent wraps). This branch is stacked on it, so against `main` the diff also shows #3's two commits. **Review the last two commits:** `test: MxProductTopBinadeSpec …` and `fix: keep OCP E4M3 top-binade products …`.

## Summary

On gemmini's BF16 mesh rows, every product between 256 and 448 comes out as 448. For example, E4M3 `0x78 × 0x38` (256 × 1.0) gives 448, so x·1 ≠ x for the E4M3 codes `0x78`–`0x7D` (256 to 416). gemmini's Spike model and its Python golden give 256.

**The hardware and the models disagree, and either could be the intended behaviour.** This PR (option B) changes the RTL to match the models. Option C, at the end, changes the models instead. One of the two has to change; this PR is a proposal for the maintainers to choose from.

## What goes wrong

Before a product a·w is added to the running sum, MxGen truncates it to a small float, the *product format*. In gemmini that format has 4 exponent bits and 3 fraction bits, the same layout as E4M3. (MxGen writes it as `(4,4)`, because it counts the hidden leading 1. Spike writes `(4,3)`.)

The top exponent value of that layout, 15, stands for 2^8 and covers the range [256, 512). There are two standard ways to read it:
- **hardfloat** reserves it for inf/NaN, so the largest finite value is 240;
- **OCP E4M3**, the FP8 format MX uses, treats it as ordinary numbers: 256, 288, …, 448.

The RTL reads it the hardfloat way and replaces every product in [256, 512) with 448. Spike and the Python golden read it the OCP way: they keep 256 to 448 and clamp only values above 448. The two sides decode the inputs the same way and add into the sum the same way. This range is the only difference.

On a BF16 row, the results differ for 1,948 of the 2,020 E4M3 × E4M3 pairs with |a·w| in [256, 448], and for 72 of the 80 E3M2 × E3M2 pairs. The other pairs truncate to exactly 448, where both sides agree.

Nothing at runtime changes this:
- The product format is fixed when the hardware is generated. The runtime format setting only picks the input format.
- E4M3, E3M2 and E5M2 inputs all go through the same product format. That is why E5M2 16 × 16 = 256 also gives 448.
- `MxFpMul` never sees the block scales, so only the raw element product matters.

## Which mesh rows show it

gemmini's MX mesh is weight-stationary: each row adds one term of the dot product to a sum that flows down the column ([`Mesh.scala:106-121`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/Mesh.scala#L106-L121)). So a "row" is a position along k, not an output row.

Each row also has its own format for that sum, fixed when the hardware is generated ([`Mesh.scala:54`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/Mesh.scala#L54), [`ConfigsMx.scala:17-23`](https://github.com/ucb-bar/gemmini/blob/27e74cd9b676e24a904fd876fd841a81a9c9f429/src/main/scala/gemmini/ConfigsMx.scala#L17-L23); Spike's [`default_mesh_precision`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/config/gemmini_params.h#L85-L91) matches):
- on a 16 × 16 mesh, rows 0–14 use narrow formats with 4 exponent bits (largest values 248 to 254), and row 15 uses BF16;
- on a 32 × 32 mesh, rows 15–31 use BF16;
- on an 8 × 8 mesh, every row uses BF16.

A narrow row turns any product of 256 or more into ±inf, in the RTL and in the models alike. So only BF16 rows show the difference. On a 16 × 16 mesh, that means the 16th term of every 16-element slice of k, and only when the sum arriving from rows 0–14 is still finite.

## Why the RTL gives 448

`MxPEOutToRaw` ([`MxFPMul.scala:389-403`](https://github.com/ucb-bar/MxGen/blob/51d37b79a2e49a93c171bb6788847610448107bb/src/main/scala/mxgen/MxFPMul.scala#L389-L403)) marks a product as special (`isSpecial`) when its 5-bit exponent field is 15 or more, and replaces it with 1.110b × 2^8 = 448 (`satExp`/`satFrac`). #3 extends this to the very large products whose exponent used to wrap. Together, every product of 256 or more becomes 448. That is the hardfloat reading. 448 itself is OCP E4M3's largest value; in the hardfloat reading the largest finite value is 240.

Example, `0x78 × 0x38` = 256 × 1.0:
- 256 = 2^8, so the exponent field is 8 + 7 = 15 (7 is the bias), and `isSpecial` fires.
- On `main`, the BF16 row outputs `0x43E0` (448). With this PR, it outputs `0x4380` (256).

## Why the models keep them

Spike's [`mx_product_saturate`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/spike/mx_fp_math.h#L41-L55) and the Python golden's [`mx_product_saturate`](https://github.com/ucb-bar/gemmini-rocc-tests/blob/a8e1f335b223085c8438c61d2f5b7351068df7c2/mx/golden/fp8_matmul_model.py#L299-L318) treat the product format as OCP E4M3 (`is_mx_fp8`). They keep values up to 448 and clamp only above it.

The golden also contradicts itself. Its docstring ([`fp8_matmul_model.py:300-305`](https://github.com/ucb-bar/gemmini-rocc-tests/blob/a8e1f335b223085c8438c61d2f5b7351068df7c2/mx/golden/fp8_matmul_model.py#L300-L305)) says the hardware saturates this whole range, but its code clamps only above 448.

## The change (option B)

```scala
// MxFpMul: the product sits in the top binade itself ([256, 512) for (4,4))
def isTopBinade(expSigned: SInt, nExp: UInt, nDir: Bool): Bool = {
  val trueExp = Mux(!nDir, expSigned - nExp.zext, expSigned + nExp.zext)
  trueExp === SAT_EXP.S
}
// MxPEOutToRaw(..., overflow: Bool, topBinade: Bool)
val ocpTop  = expWidth == 4 && sigWidth == 4
val keepTop = if (ocpTop) topBinade && expIn === ((BigInt(1) << expWidth) - 1).U && !fractIn.andR && !inputZero
              else false.B
val saturate = (isSpecial || (overflow && !inputZero)) && !keepTop && !inputNaN
```

- **What is kept.** When the product format is the E4M3-shaped one (`ocpTop`), a product in [256, 512) whose fraction is not `111` is kept: 256, 288, …, 448. Fraction `111` (480) and anything larger still become 448, as in Spike.
- **No wider datapath is needed.** The internal raw float already carries 2^8; that is how 448 gets through today. So a BF16 row gets the exact value, and a narrow row still gets ±inf.
- **A safety check.** `keepTop` also requires the 5-bit exponent field to be 15. In the modes that compute two products per cycle, the two exponent signals come from different lanes. If they ever disagree, the code falls back to today's behaviour.
- **Other product formats are unchanged.** `ocpTop` is decided when the hardware is generated, so nothing new becomes configurable at runtime.

## Tests

### New: `MxProductTopBinadeSpec` (treadle, no Verilator)

```
./mill test.testOnly mxgen.MxProductOverflowSpec mxgen.MxProductTopBinadeSpec
```

Each check drives one PE (`MxFpMul`) set up like a gemmini mesh row, with a zero incoming sum. It compares the PE's output with `SpikeMxRef`, the port of Spike's product step added in #3. A PE produces up to four products per cycle, one per output *lane*.

The checks are:
- every E4M3 × E4M3 pair with |a·w| in [256, 448], one product per cycle, on a BF16 row;
- every E3M2 × E3M2 pair in that range, four products per cycle, with the pair placed on each lane in turn, on a BF16 row;
- E5M2 16 × 16, with the `MxConfig.allAsym` PE, on a BF16 row;
- a control: the same E4M3 pairs on a narrow row, where both sides give ±inf.

Both specs run in parallel in about 5 minutes. In the spec's output, the BF16 row is printed as `Custom(E8M7)` and the narrow row as `Custom(E4M4)`.

| Check (lanes differing from Spike) | `main` | + #3 | `test:` commit | `fix:` commit |
|---|---|---|---|---|
| E4M3 [256, 448], BF16 row | **1,948** / 2,020 | **1,948** / 2,020 | **1,948** / 2,020 | 0 / 2,020 |
| E3M2 [256, 448], BF16 row, all 4 lanes | **288** / 1,280 | **288** / 1,280 | **288** / 1,280 | 0 / 1,280 |
| E5M2 16 × 16 = 256, BF16 row | **1** / 4 | **1** / 4 | **1** / 4 | 0 / 4 |
| E4M3 [256, 448], narrow row (control) | 0 / 2,020 | 0 / 2,020 | 0 / 2,020 | 0 / 2,020 |
| `MxProductOverflowSpec` (#3) | fails | passes | passes | passes |

The E3M2 line counts lanes: 80 pairs, each placed on 4 lanes, with 4 lanes checked per placement, gives 1,280. The 72 differing pairs show up as 288.

### Every input pair against the C++ Spike model

The every-pair run from #3 was repeated with this change. It covered every E4M3 pair and every E3M2 pair (on lane 0), on a BF16 row and on a narrow row. It was simulated with Verilator 5.022 and compared with gemmini's unmodified `mx_fp_math.h`.

**All 137,224 compared pairs match Spike, on both rows.** The 2,040 pairs with an E4M3 NaN input were skipped. Compared with #3, the only outputs that change are the 1,948 E4M3 and 72 E3M2 BF16-row pairs with |a·w| in [256, 440]. Every other output is bit-identical.

### Rows 8–14

The control above uses the format of rows 0–7. Rows 8–14 have slightly wider narrow formats (MxGen's `(4,6)` and `(4,7)`: 5 and 6 fraction bits), so the change was also driven with those. The inputs were 3,915 E4M3 pairs with |a·w| ≥ 256: all of [256, 512] and ≥ 2^15, plus every 17th pair in between. Every product gives ±inf, matching Spike.

### Existing specs

`MxFp8WrapSweep` prints the same output as on `main`, and `MxFpMul_DefaultPath_MxGemmini_Prod44_Acc88_Spec` passes.

### Not tested

- **`ZeroGatingEquivSpec`, `LaneGatingEquivSpec` and the other long randomized specs.** These take hours on treadle.
- **Modes that compute two products per cycle** (modes 2, 5, 6, 7, 12 and 13), which go through a separate call site. gemmini builds them:
  - `MxConfig.allAsym` (`mxAllAsym`, `mxDim8AllAsym`) has all six;
  - the dual-Gemmini tile's `a8w4Mx` has mode 6 (E4M3 × FP4);
  - `mxNoLut` has modes 2 and 6.

  Modes 2, 5, 6 and 7 can produce values in [256, 448], for example 64 × 4 or 16 × 16. From the code, `main` gives 448 there too and this PR keeps the value, but neither has been simulated. The `keepTop` safety check above is there for this path.
- **LUT modes and mixed-format pairs.**
- **Product formats other than the E4M3-shaped one.** These are unchanged by construction, but they were not simulated.
- **A gemmini SoC simulation.**

## Option C: keep the hardware, change the models (not implemented)

Keep #3 only. Change Spike and the golden so that, for the E4M3-shaped product format, a product of 256 or more becomes ±448:
- Spike: libgemmini [`spike/mx_fp_math.h`, `mx_product_saturate`](https://github.com/ucb-bar/libgemmini/blob/0b6b830027c71491e5b357c5fcf578801f75b9db/spike/mx_fp_math.h#L41-L55);
- the golden: gemmini-rocc-tests [`mx/golden/fp8_matmul_model.py`, `mx_product_saturate`](https://github.com/ucb-bar/gemmini-rocc-tests/blob/a8e1f335b223085c8438c61d2f5b7351068df7c2/mx/golden/fp8_matmul_model.py#L299-L318).

Narrow rows don't change, since they give ±inf at 256 either way. On BF16 rows, which include every row of an 8 × 8 mesh, the models would then also say 256 × 1.0 = 448. This PR's spec would then expect 448 for that range (`SpikeMxRef.saturateE4M3`), and `MxPEOutToRaw` should document that it reads the top exponent the hardfloat way.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
