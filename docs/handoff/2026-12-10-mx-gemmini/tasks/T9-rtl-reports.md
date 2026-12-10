# T9: Report the remaining gemmini-mx RTL and model findings upstream

**Goal:** file the open RTL and reference-model findings with their owners. Full text and evidence: `../first-session/findings/RTL-mx-gemmini.md`, at gemmini `gemmini-mx-cleanup` `28009625` with MxGen `51d37b79`. **Filing anything needs Graham's approval:** draft first.

| ID | Finding | Evidence | Suggested fix |
|---|---|---|---|
| R3 | `VPU_EXEC` (funct 33) is decoded on builds without a VPU and then waits forever in the reservation station. Everything after it, including a fence, waits too. Path: `is_vec_funct` (`Controller.scala:1219`) → queue 4 (`ReservationStation.scala:48`) → `vpu_cmd` is `None` without a VPU (`Scratchpad.scala:437`) → `vec_issue.ready` stays false (`Controller.scala:1553`, `:1580`, `:1593`). Present at `573c801c` too. | Decode extracted for both configs; stall source-read only (would need a full-SoC sim) | Reject funct 33 at decode when `!has_vpu`, or retire it as an error or no-op |
| R4 | E8M0 scale code 255 (NaN in OCP MX) combines as 2^128. `multiplyScalesE8M0` has no case for 255 (`ScaleFactorMem.scala:244-247`); `applyE9M0Scale` adds `a + b − 254` (`AccumulatorMem.scala:176-191`). So 255 with 0 multiplies by 2. Spike instead clamps to [0, 254] (`gemmini.cc:2074`). | Source-read | Propagate NaN when either code is 255, or document 255 as unsupported |
| R7 | The MX generator doesn't build from the README or `CHIPYARD.hash`. gemmini imports package `mxgen` from the submodule, but no build file adds `mxgen/src/main/scala`. The README promises a Chipyard commit it never checks out. | Source-read; the first session needed a local sbt change | Add the source dir in gemmini's `build.sbt`; pin or drop the Chipyard commit sentence |
| R10 | Reference models disagree with the RTL. | Mixed; see the table in the findings file | Per model |

R10 in detail:
- gemmini Spike `mx_fp_math.h:41-69` and the Python golden `fp8_matmul_model.py:299-318`. They kept [256, 448] and clamped above 448, which is now what MxGen does after #3/#4, so recheck before reporting.
- Spike `gemmini.cc:2074`: scale-code clamp (R4).
- npu-exploration `83cb8de`:
    - `compiler/wire.py:30-39` decodes E4M3 `0x7F` as 480 with no NaN check;
    - `rtl_exact/mxmesh/fp8.py:239-275` has no 2^-16 product floor (`rtl_exact/rtl_datapath.py:138-145` does);
    - `fp8.py:732-738` re-quantizes the product of two decoded scales to E8M0 instead of adding exponents.

R5 and R6 were fixed between the spec's pin and `28009625`. R8 (the default MX config gained two VPUs) and R9 (own-lane rounding, the 2^-16 floor, signed-zero rules) describe behaviour, not bugs. R1 and R2 are fixed in MxGen (T7).

## Done when

Each of R3, R4, R7 and the still-valid R10 items has an approved issue or PR text, written with each term explained inline. Graham decides whether to file it.
