# MX-Gemmini RTL findings

| | |
|---|---|
| RTL | [ucb-bar/gemmini](https://github.com/ucb-bar/gemmini/tree/gemmini-mx-cleanup) `gemmini-mx-cleanup` at `28009625` with submodules: [MxGen](https://github.com/ucb-bar/MxGen) `51d37b79`, libgemmini `0b6b8300`, gemmini-rocc-tests `a8e1f335` |
| Older RTL compared | `573c801c` with MxGen `646707ec`: the commits Merlin's MX spec pins (`gemmini-mx-cleanup-mixed-prec`) |
| Elaboration | Chipyard 1.14.0 (`0acc1e1d`) + firtool 1.75.0; facts under `merlin-incremental-migration/out/tools/circt/gemmini-mx` (with VPU) and `rtl-facts/facts/gemmini-mx-novpu` |
| Companions | [Merlin structural findings](MERLIN-structural.md), [Merlin spec/ISA findings](MERLIN-spec-isa.md), [product-wrap bug report](../BUG-mxgen-product-exponent-wrap.md) |

Every finding gives its evidence level:
- **Simulated:** MxGen's chiseltest harness, compared against gemmini's Spike model.
- **Extracted:** a CIRCT facts extraction of the elaborated design.
- **Source-read:** traced through the Chisel, not executed.

Paths are relative to the gemmini checkout; `mxgen/` is the submodule.

## Summary

| ID | Finding | Kind | Status at `28009625` | Evidence |
|---|---|---|---|---|
| R1 | Product exponent wraps for \|a·b\| ≥ 2^16 | Bug | Open | Simulated |
| R2 | Products in [256, 448] become 448 | Disagrees with Spike; intent unclear | Open | Simulated |
| R3 | `VPU_EXEC` is accepted on builds without a VPU and never issues | Bug | Open; affects every `has_vpu = false` build, including the `MxGemminiRocketConfig` at `573c801c` | Extracted + source-read |
| R4 | E8M0 scale code 255 combines as 2^128, not NaN | Deviates from OCP MX | Open | Source-read |
| R5 | E4M3 `0x79`–`0x7E` decoded as NaN | Bug | Fixed in MxGen `7868b9f` | Source-read (diff) |
| R6 | Block-scale application clamped the exponent and kept the mantissa | Bug | Fixed by `28009625` | Source-read (diff) |
| R7 | The MX generator doesn't build from the README or `CHIPYARD.hash` | Packaging | Open | Source-read; Merlin hit the same |
| R8 | `MxGemminiRocketConfig` gained two VPUs between `573c801c` and `28009625` | Config change, not a bug | n/a | Extracted |
| R9 | Lane sums round at their own lane; 2^-16 product floor; signed-zero rules | Established behaviour, not an error | n/a | Mixed, see R9 |
| R10 | Reference models that disagree with the RTL | Model errors | Open | Source-read / simulated |

---

## R1, R2: product saturation and exponent wrap

Both are covered in full, with every code pair simulated and a tested fix for R1, in [BUG-mxgen-product-exponent-wrap.md](../BUG-mxgen-product-exponent-wrap.md). In short:
- **R1.** `MxPEOutToRaw` (`mxgen/src/main/scala/mxgen/MxFPMul.scala:380-406`) receives an exponent already cut to 5 bits (`mxgen/.../MxExp.scala:69`). A product of 2^16 or more therefore comes out 2^32 times too small, in every row, with no flag. 256 × 256 gives 2^-16, and E5M2 57344² gives 0.75.
- **R2.** Every product in [256, 448] becomes 448 (the RTL handles [256, 2^16) the same way). That is visible on the BF16 row; the E4 rows overflow either way. Spike keeps these products.

R1 and R2 share one path for E4M3, E3M2 and E5M2 products: the single, dual and quad output paths all end in `MxPEOutToRaw`.

---

## R3: `VPU_EXEC` is decoded on builds without a VPU and never issues

**Kind:** bug, missing illegal-command handling. **Evidence:** extracted decode; the stall is source-read, not simulated (it needs a full-SoC simulation).

**What happens:**
1. **The decoder accepts funct 33 either way.** Extraction at `28009625` gives the same 41 accepted functs, including 33 = `VPU_EXEC`, for `MxGemminiRocketConfig` (with VPU) and `MxNoVpuGemminiRocketConfig`. The no-VPU build has one compute fact (the mesh) where the VPU build has three. See `evidence/compute-facts-vpu-vs-novpu.txt`.
2. **The command goes to the vector queue.** `is_vec_funct` (`src/main/scala/gemmini/Controller.scala:1219`) routes it to the reservation station's 4th queue (`ReservationStation.scala:48`).
3. **No unit can ever take it.** Without a VPU, `Scratchpad.io.vpu_cmd` is `Option.when(has_vpu)(…)` (`Scratchpad.scala:437`), i.e. `None`. So:
   - `vpu_cmd_ready(i)` is `getOrElse(false.B)` (`Controller.scala:1553`);
   - `vpu_free` is all false (`:1580`);
   - `vec_issue.ready := Mux(vec_is_sr, …, vpu_free.asUInt.orR)` (`:1593`) stays false for a `VPU_EXEC`.
4. **The entry stays in the reservation station.** Everything ordered after it waits, including a fence.

**At the pin.** The same logic is present at `573c801c` (`Controller.scala:1269`, `:1615`, `:1646`, `:1659`). There, `MxGemminiRocketConfig` = `GemminiMxFPStandaloneConfig` (`chipyard/GemminiConfigs.scala:56-61`), and its `standaloneMxFPConfig` sets no `has_vpu` (`ConfigsFP.scala:396-408` at that commit).

**Suggested fix:** reject funct 33 at decode when `!has_vpu`, or retire it as an error or no-op.

---

## R4: E8M0 scale code 255 is combined as 2^128

**Kind:** deviation from the OCP MX format, where E8M0 `0xFF` is NaN. **Evidence:** source-read.
- `multiplyScalesE8M0` returns `act +& weight` as 9 bits, with no case for 255 (`src/main/scala/gemmini/ScaleFactorMem.scala:244-247`).
- `applyE9M0Scale` adds `a + b − 254` to the BF16 exponent (`AccumulatorMem.scala:176-191`):
  - inf/NaN inputs pass through;
  - zero, subnormal inputs and new exponents ≤ 0 become ±0;
  - new exponents ≥ 255 become ±inf.
- So a NaN scale paired with a small partner gives a finite, wrong result. For example, 255 with 0 multiplies the sum by 2.
- Spike instead clamps the combined code to [0, 254] (`software/libgemmini/spike/gemmini.cc:2074`), which differs from the RTL whenever a + b − 127 falls outside [0, 254].

Merlin's MX policy excludes code 255 and non-normal combined scales (`input_domain`, `scale_domain`), so Merlin never relies on this.

**Suggested fix:** propagate NaN when either code is 255, or document 255 as unsupported.

---

## R5: E4M3 `0x79`-`0x7E` decoded as NaN at MxGen `646707ec` (fixed)

**Evidence:** source-read, from the diff `646707ec..51d37b79`.
- `MxFpMulCore.scala:81` at `646707ec` used `isNaN = rawExp.andR && nz`. That made every exponent-15 code with a nonzero mantissa NaN: `0x79`–`0x7F` and `0xF9`–`0xFF`.
- MxGen `7868b9f` (2026-11-21, "fix some nan handling e4m3") changed it to `rawExp.andR && rawSig.andR`. Only S.1111.111 is now NaN, and `0x78`–`0x7E` are finite up to 448 (`MxFpMulCore.scala:81-83` at `51d37b79`).
- Spike decoded only `0x7F`/`0xFF` as NaN at both commits (`mx_fp_math.h:227-229`), so the RTL and Spike disagreed at the old pin.

Consequence for Merlin: see [spec/ISA P3](MERLIN-spec-isa.md#p3-the-hardware-pin-is-stale-and-merlins-own-reference-models-the-tip).

---

## R6: block-scale application clamped the exponent and kept the mantissa (fixed)

**Evidence:** source-read, from the diff `573c801c..28009625`.
- At `573c801c`, `applyE9M0Scale` (`AccumulatorMem.scala:157-200` there) clamped the new exponent to [0, 255] and kept the mantissa. The results:
  - underflow gave a wrongly scaled subnormal;
  - overflow gave NaN, or inf when the mantissa was 0;
  - an inf/NaN input with a negative offset became finite.
- At `28009625` it flushes to ±0, saturates to ±inf, and passes inf/NaN through (`:176-191`).
- `MxScaleFmt.applyBf16` (flex scales) got the same fix.

Evidence: `rtl-numerics/pin_diff_evidence.txt`.

---

## R7: the MX generator doesn't build from the README or `CHIPYARD.hash`

**Kind:** packaging. **Evidence:** source-read; not separately reproduced as a compile error at `e0207441`.

**Why it can't compile as documented:**
- **Gemmini needs package `mxgen`.** `Arithmetic.scala:10`, `Mesh.scala:7` and `ConfigsMx.scala:11` all import it. It lives in the submodule at `mxgen/src/main/scala`.
- **Nothing adds that directory to the build:**
  - Gemmini's own `build.sbt:9-26` only excludes stale mxgen files.
  - There is no symlink under `src/main/scala`.
  - `CHIPYARD.hash` `e0207441` (2025-02-12) defines `gemmini = freshProject("gemmini", file("generators/gemmini"))` with no extra sources (Chipyard `build.sbt:246-249`). Chipyard 1.14.0 is the same.
- **The README doesn't choose a commit.** Its install steps (`README.md:75-85`) say to "checkout the correct Chipyard and Spike commits as shown below", but the commands that follow never check out a commit.

**What it took here:**
- Our facts elaboration needed a local sbt change (`rtl-facts/logs/chipyard-mx-build.sbt.diff`).
- Merlin's MX simulator README says the same independently: "chipyard does not contain the MX generator" (`merlin-incremental-migration/examples/designs/mx_gemmini/sims/README.md:21`). It builds through a separate sbt project.

**Suggested fix:** add `mxgen/src/main/scala` in gemmini's `build.sbt`, and either pin a Chipyard commit in the README or drop the sentence that promises one.

---

## R8: `MxGemminiRocketConfig` gained two VPUs (config change, not a bug)

- At `573c801c`: `GemminiMxFPStandaloneConfig`, with no VPU.
- At `28009625`: `MxRocket(mx.mxDefault)`, where `mxDefault = vpu(standaloneMxFPConfig)` (`ConfigsMx.scala:47-50`, `:157`). That adds 2 VPUs × 8 lanes.
- Extraction finds three compute arrays instead of one: the mesh, `MulFullRawFN` [2, 8] and `Vpu` [2].

Anything that keys on the config name now gets different hardware. That is how Merlin's facts check broke ([structural S6](MERLIN-structural.md#s6-the-hardware-facts-check-never-compares-the-mx-mesh-and-blames-the-vpu-when-one-exists)), and it is why R3 applies to the spec's pinned config.

---

## R9: established behaviour the spec should state (not errors)

- **Lane sums round at their own lane.** Source-read; Spike and Merlin's reference agree.
  - Each PE's adder is `MxMulAddRecFN(cType)` (`mxgen/.../MxFPMul.scala:285`), and its output port is `accFormat.recoded` bits wide (`:24`). The running sum therefore leaves every row already rounded to that row's format.
  - The next row re-rounds its input to its own format (`src/main/scala/gemmini/Mesh.scala:112`).
  - Row formats: `ConfigsMx.scala:17-23`, via `Arithmetic.scala:612-613`.
  - Spike's tile loop does the same (`gemmini.cc:2061-2064`, with `fp_add_exact` rounding the sum, `mx_fp_math.h:175-186`), and so does Merlin's `mx_block.py:157-158`.
  - The spec text disagrees: see [spec/ISA P1](MERLIN-spec-isa.md#p1-the-mx-reduction-text-says-add-exactly-but-everything-else-rounds-the-sum).
- **2^-16 product floor.** Simulated over every pair. `FLUSH_FLOOR` (`MxFPMul.scala:49-65`) flushes products below 2^-16 on the BF16 row and matches Spike. Merlin's spec now declares it.
- **Signed zero.** Source-read.
  - zero + zero takes the AND of the signs (zero gating, `MxFPMul.scala:296-316`);
  - rounding underflow keeps the sign (`mxgen/.../hardfloat/RoundAnyRawFNToRecFN.scala:250`);
  - the scale flush keeps the sign (`AccumulatorMem.scala:187-190`).
  - Merlin's MX output domain (`normal_or_zero_bf16`) compares zeros without their sign.

---

## R10: reference models that disagree with the RTL

| Model | Where | Disagreement | Evidence |
|---|---|---|---|
| gemmini Spike | `software/libgemmini/spike/mx_fp_math.h:41-69` | Keeps products in [256, 448]; clamps above 448 instead of wrapping (R1, R2) | Simulated |
| gemmini Python golden | `software/gemmini-rocc-tests/mx/golden/fp8_matmul_model.py:299-318` | Same as Spike. Its docstring describes saturating the whole special binade, but its code clamps only above 448 | Source-read |
| gemmini Spike | `gemmini.cc:2074` | Clamps the combined scale code to [0, 254]; the RTL flushes or saturates (R4) | Source-read |
| npu-exploration `83cb8de` | `compiler/wire.py:30-39` | Decodes E4M3 `0x7F` as 480. It has no NaN check, although the Spike line its docstring cites returns NaN | Source-read |
| npu-exploration `83cb8de` | `rtl_exact/mxmesh/fp8.py:239-275`, used by `matmul_outer_quantized_hwlike` (`:690-727`) | No 2^-16 product floor; saturates only above 448. (`rtl_exact/rtl_datapath.py:138-145` does have the floor) | Source-read |
| npu-exploration `83cb8de` | `rtl_exact/mxmesh/fp8.py:732-738` | Re-quantizes the product of the two decoded scales to E8M0 ("nearest") instead of adding exponents with the RTL's flush/inf edges | Source-read |
