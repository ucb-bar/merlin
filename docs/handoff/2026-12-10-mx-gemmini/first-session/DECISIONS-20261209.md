# Open decisions: MX-Gemmini and Atlas numerics, spec layering, float dispatch

Written for: Graham and the lab lead, deciding spec and policy questions before generating at scale.

> **Update (later 2026-12-09):** upstream moved to `4eccd533a` and resolved part of this (MX product floor and domains,
> a structured MX policy). The current, re-verified list is in `findings/`: `RTL-mx-gemmini.md`,
> `MERLIN-structural.md`, `MERLIN-spec-isa.md`. Where they disagree with this file, they win.
Every claim cites code; "unsettled" is stated where no source settles it.

Paths below are relative to the Merlin checkout `merlin-incremental-migration` (refactor/incremental-migration 33f2232146)
unless prefixed. Worktrees: `merlin-im-floatref` (MX golden), `merlin-im-mx` (MX tile op), `merlin-im-atlas`.
RTL: `/scratch/grammy/blast/gemmini-mx` (ucb-bar/gemmini `gemmini-mx-cleanup` 28009625, mxgen 51d37b79).

---

## 1. MX lane-sum rounding  <!-- RTL verdict: see §1.3 -->

### 1.1 What the spec says
Authored `examples/designs/mx_gemmini/spec/nums.py:217` (copied verbatim to `spec/public/nums.py` by the binding
`src/merlin/contracts/specir/mx_gemmini.py:31-33`):

> `reduction="round both inputs to lane precision (nearest even), then add exactly"`

with the 16-lane schedule `lane_precision(16)` = 8×E4M4, 2×E4M5, 5×E4M6, 1×E8M7 (`spec/nums.py:180-186`).

Two readings of "add exactly" for the running sum `s` entering lane `i` with product `p_i`:
- **Own-lane (R1):** `s_{i+1} = round_i(round_i(s_i) + round_i(p_i))`, so the exact sum is rounded at lane `i` before lane `i+1` reads it.
- **Next-lane (R2):** `s_{i+1} = round_i(s_i) + round_i(p_i)` kept exact; the only rounding is at the next lane's input.

### 1.2 Measured impact
On `query_projection` (64×512×512): R1 and R2 differ on **22,903 / 32,768** BF16 outputs (floatref agent).
The golden implements R1. The MX tile op (`merlin-im-mx/src/merlin/contracts/dialects/virtual.py:141-185`) computes
both and **refuses** any element where they differ. Measured consequence: 100% refusal on the golden's Gaussian
inputs (4 seeds, 16×64×16); agreement 1,559/1,559 where both define a result (`out/scratch/mx-tile-vs-golden-cross.py`).

### 1.3 What the hardware does: R1 (source-read, Chisel at gemmini 28009625 / mxgen 51d37b79)
- Row `r` of the mesh is built with `meshAccPrecisionList(r)` (`src/main/scala/gemmini/Mesh.scala:53-56`). Its incoming
  partial sum is resized to row `r`'s precision (`Mesh.scala:110-112`, `withWidthOf(meshAccPrecisionList(r_idx))`).
- `mac_mx` sets the accumulator format to that row's precision (`Arithmetic.scala:602-610`). The product is rounded
  from the product format to `cType` (`mxgen MxFPMul.scala:158-168,279-283`). `MxMulAddRecFN(cType)` then rounds
  **the sum to cType**, i.e. the same row's precision (`MxFPMul.scala:285-308`, `hardfloat/fp8ToE5M3.scala:110-117`).
- So `c_r = RNE_r(RNE_r(c_{r-1}) + RNE_r(p_r))`, which is R1. The lane schedule in RTL
  (`ConfigsMx.scala:17-23`: E4M4×8, E4M5×2, E4M6×5, BF16×(dim−15)) equals the spec's.
- Gemmini forces `useMxPEAddRecFN = false` (`Arithmetic.scala:609`), so the shipped datapath is MxFpMul's default add
  chain. Not executed: the only PE test bearing on it (`mxgen/test/.../MxFp8AccChainReplay.scala`) prints without
  asserting, and mxgen tests need mill.
- The npu-exploration model agrees (`rtl_exact/mxmesh/fp8.py` around `:700-725`). The literal spec reading is the
  odd one out.

### 1.4 Recommendation
**Adopt R1 in the spec.** Reword `reduction` to say the sum is rounded to the current lane (e.g. "round the
incoming sum and the product to this lane's precision (nearest even), add, round the sum to this lane's precision").
- The floatref golden already implements R1 (`block_scaled.py:254`, `s = lane(s + r, lane_rules[lane_index])`), so it needs no change.
- Once the spec says R1, the tile op's ambiguity refusal can go. That removes the 100% refusal on realistic inputs.
- One caveat to encode: the RTL also re-rounds the *incoming* sum into the current lane (`Mesh.scala:112`). The golden
  doesn't, which is harmless only because the schedule never narrows (each lane format contains the previous). A YAML
  `mesh_precision` that narrowed would break the golden. The golden's `resolve()` already refuses non-monotone
  schedules (`block_scaled.py:110`), so this is guarded today.

---

## 2. Other behaviour the MX spec leaves undefined

All source-read from Chisel unless marked. "Golden" means floatref's `verification/block_scaled.py`. "Reachable" means
`draw_operands` (`testgen/matmul/block_scaled.py:61`) can produce it; its elements stay below 2 in magnitude.

| Item | Spec says | RTL does (file:line) | Golden does | Reachable? | Decision |
|---|---|---|---|---|---|
| Lane format | (e, m) pairs only (`public/nums.py:74-123`) | Hardfloat: bias 2^(e−1)−1, all-ones exponent = inf/NaN, gradual subnormals, RNE, overflow → inf (`RoundAnyRawFNToRecFN.scala:86,155,193,247`) | Same convention; **refuses** lane overflow instead of inf (`block_scaled.py:233`) | Overflow no; subnormals yes | Declare the IEEE-style convention. Keep the overflow refusal as a domain restriction, or declare overflow → inf |
| Product saturation | "truncate to three fraction bits **without exponent clamping**" (`public/nums.py:73`) | `MxPEOutToRaw` (`MxFPMul.scala:385-404`): `adjustedExp = expIn + 9` with width-preserving `+` (`:389`) wraps; `isSpecial` fires for product exponents 8–15, so **every product in [256, 2^16) saturates to 448**; |p| ≥ 2^16 wraps (0x78×0x78 = 65536 reads as 2^-16 on row 15, +0 on E4 rows). **Simulated** with MxGen's chiseltest harness (every code pair; `BUG-mxgen-product-exponent-wrap.md`); the earlier hand trace matched on every value | Keeps the exact truncated product | No (products ≤ 4) | **Spec text is wrong** ("no clamping"). In E4 lanes anything in [256, 2^16) is already inf (golden refuses), but |p| ≥ 2^16 wraps to +0 instead of inf in every row. In the BF16 lane (k%16 = 15) golden 0x4380 vs RTL 0x43e0 for 16×16, and 0x4780 vs 0x3780 for 256×256 (`rtl-numerics/probe_q3_q4_golden.log`). Either declare saturate-to-448 and refuse ≥ 2^16 (the wrap is an RTL bug: report drafted at `BUG-mxgen-product-exponent-wrap.md`, with a simulated fix), or declare products < 256 as the domain |
| Product floor | not stated | `FLUSH_FLOOR = max(ACC_FLOOR−1, PROD_FLOOR)` (`MxFPMul.scala:49-65`): BF16 lanes flush products < 2^-16 to signed zero; in E4 lanes the flush equals RNE anyway. **Simulated**: every E4M3 pair below 2^-16 matches Spike's floor on rows 15 and 0 (`BUG-mxgen-product-exponent-wrap.md`) | Keeps them (lane 15: 2^-17 gives 0x3700 vs RTL 0x0000) | **Yes**: subnormal × subnormal E4M3 | Declare the 2^-16 floor for BF16 lanes and add it to the golden. `rtl_datapath.py:138-145` matches the RTL; `fp8.matmul_outer_quantized_hwlike` does not, so that model path is the outlier |
| Signed zero | not stated | Keeps sign on underflow (`RoundAnyRawFNToRecFN.scala:250`); zero+zero gives AND of signs (`MxFPMul.scala:296-316`); scale flush keeps sign (`AccumulatorMem.scala:187-190`) | Emits +0 | No: on-grid sums can't underflow; −0 only from flushing a negative scaled sum | Declare IEEE sign rules; compare ±0 equal until then (the golden already does) |
| E8M0 code 255 / scale combine | decode for 0–254; 255 nonfinite (`public/nums.py:62-70`) | Combined scale `e9 = a + b`, exact 9-bit add, **no special case for 255** (acts as 2^128) (`ScaleFactorMem.scala:244-247`); applied as an exponent add to the BF16 sum; result exponent ≤ 0 → signed zero, ≥ 255 → inf (`AccumulatorMem.scala:178-191`) | Exact product, BF16 round, refuses 255 | Normal range yes; flush region only at extreme scales | Golden matches in range. To be exact everywhere, add the flush of BF16-subnormal scaled sums. Keep refusing 255 (RTL output is meaningless there). npu-exploration's qtorch re-encode (`fp8.py:732-737`) disagrees with the RTL when \|a+b−254\| > 127 |
| Tile accumulation | "scale tile sum, round to BF16, accumulate tiles in BF16" | `AccPipeShared` → MulAddRecFN(8,8), RNE with subnormals (`AccumulatorMem.scala:100-118`, `Arithmetic.scala:657-708`) | Same | Yes | Matches. **Unverified:** the issue order of K windows (LoopMatmul). The golden assumes ascending K |

**Net change to the golden to match RTL exactly within the drawable domain:** add the 2^-16 product floor in BF16
lanes, and flush BF16-subnormal scaled sums. The other differences are outside the domain the golden admits.

**The pin is stale.** Between the spec's pin (gemmini 573c801c, mxgen 646707ec) and the `gemmini-mx-cleanup` tip
(28009625, mxgen 51d37b79):
- The E4M3 NaN decode changed (§3).
- The E9M0 scale edge cases changed (`applyE9M0Scale`, `MxScaleFmt.applyBf16`). At the pin, the exponent was clamped to
  [0,255] keeping the mantissa: garbage on under/overflow, and inf/NaN turned finite.
- E3M2 without a native mode is now widened to E4M3 (FP6 only).
- `MX_READ_SMEM` and `ConfigMxQuantRs1` were dropped from `GemminiISA.scala`.
- All four pinned host-ABI headers (`gemmini-rocc-tests include/gemmini_params_*.h`) are deleted at HEAD (parameters
  moved to YAML). Functs 36–39 (`KMIX`, `KMASK`, `MX_SCALE_FMT`, `KMIX_A`) were added; no existing funct number changed.
- Unchanged: lane schedule, product path, Mesh/PE MX path. Evidence: `rtl-numerics/pin_diff_evidence.txt`.

**Recommendation:** re-pin `provenance/sources.json` to 28009625 / 51d37b79 when the spec author next regenerates.

---

## 3. E4M3 codes 0x7F / 0xFF: NaN or ±480?

**MX-Gemmini: NaN at the tip, so `f8E4M3FN` is correct.**
- mxgen 51d37b79: "OCP E4M3: only S.1111.111 is NaN (exp 15 with mantissa 1-6 is finite, up to 448)"
  (`mxgen/src/main/scala/mxgen/MxFpMulCore.scala:81-83`). The NaN flag drives a NaN raw product (`:331`,
  `MxFPMul.scala:398-403`).
- **At the spec's pinned mxgen 646707ec** the rule was `rawExp.andR && nz` (`MxFpMulCore.scala:81` at that commit), so
  **0x79–0x7F and 0xF9–0xFF were all NaN.** Against the pin, `f8E4M3FN` is wrong for 0x79–0x7E (finite in MLIR, NaN in
  RTL). mxgen 7868b9f (2026-11-21) fixed it. One more reason to re-pin.
- Spike decodes 0x7F as NaN at HEAD (`libgemmini spike/mx_fp_math.h:227-229`).
- The "±480" claim came from `npu-exploration/compiler/wire.py:30-39`, a stale transcription with no NaN check. It is
  not the MX RTL.

**Atlas is different: ±480, no NaN** (see §6), so `f8E4M3FN` is wrong for Atlas 0x7F/0xFF if they are ever admitted.

---

## 4. Where a structured lane model belongs (`LANE_MODEL`)

### 4.1 What was done
The MX pipeline agent added `LANE_MODEL` to **`spec/public/nums.py`** as `NUMERICS['policy']['model']`
(`merlin-im-mx`, +20 lines) so `virtual.py` could gate tile-op generation on structured fields, not prose.

### 4.2 Why that layer is wrong
- **The public view is generated, not authored.** `provenance/sources.json` `files[]` records each public file with its
  authored `source_path` and both hashes (`spec/public/nums.py` sha `86170ad0…`, source `spec/nums.py`). The policy
  strings are copied from the authored `numerical_spec(...)` by the compiler binding
  `src/merlin/contracts/specir/mx_gemmini.py:31-33`. A hand edit to the view is lost the next time the view is generated,
  and it leaves the recorded hash stale.
- **It changes the design identity.** `merlin design inspect` gives MX `design_sha256` `17aeabea…` without it and
  `f323c74d…` with it. Every artifact binds to that hash: OOT `machine.json` `design_sha256`, the capsule
  `index.json`, and golden `test.json`. So the edit silently rebinds everything generated from the spec.
- **No check would catch a divergence.** `configuration_agreement.checked.numerical_policy` is `false` in
  `sources.json`. The agreement check compares constants, parameters and instructions but not numerics
  (`provenance/specir.py:check_views` compares only `fp4_rounding`, `fp6_lut_assignment` and the scale directions).

### 4.3 Precedent and the right layer
- Atlas already ships a structured public policy: `examples/designs/atlas/spec/public/nums.py:9-33`. It has
  `'model': {'engine': 'finite_binary_reference'}` plus explicit `rounding`, `reduction_order`, `internal_arithmetic`
  (operand exponent range, addend domain, `output_overflow`) and `input_domain`/`output_domain`. MX's public policy has
  only prose. A structured MX policy is consistent with the Atlas precedent.
- The MX authored spec already has executable-semantics machinery: `@functional` callables (`quantize_lane`
  `spec/nums.py:128`, `clamped_exp` `:149`, the VPU lane equations `:205`). The reduction is the only part of the
  datapath left as prose.

### 4.4 Options
| Option | What changes | Independence (AGENTS.md) | Cost |
|---|---|---|---|
| A. Structured fields in the **authored** `numerical_spec(...)` (e.g. `lane_sum_rounding="own_lane"`, `lane_format=...`, `product_saturation=...`), copied by the binding at `mx_gemmini.py:31-33`; regenerate the public view and `sources.json` | Spec author (private SpecIR) + 1 binding line | Golden (`verification/block_scaled.py`) and tile op (`contracts/dialects/virtual.py`) both read the same declared fields, but implement them separately. This is the Atlas pattern. | One authored-spec change and a regenerated view; `design_sha256` changes once, deliberately |
| B. A `@functional` lane reduction in the authored spec | Spec author | The spec becomes executable. Merlin then needs an independent check against it, or the spec function is the golden and it is unclear what checks it. | Larger; needs the private `spec`/`lib.numerics` runtime to execute |
| C. Keep prose; two independent readers | Nothing in the spec | Floatref's `resolve()` already reads the prose as a closed vocabulary and refuses unknown text (`verification/block_scaled.py:97-101`). The tile op would need its own reader. | Zero spec churn, but the ambiguity stays and both readers must pick an interpretation without spec backing |

**Recommendation: A.** Drop the public-view edit from `merlin-im-mx`, change `virtual.py` to read the authored fields
through the binding, and ask the spec author to add the fields with values settled by §1–§3. Until then the floatref
golden needs no spec edit (its output is byte-identical with or without `LANE_MODEL`, verified). The tile op stays
gated, which is correct while the semantics are undeclared.

---

## 5. Float dispatch policy (Atlas and MX are host-only today)

### 5.1 Why every float site stays on the host
- Placement counts float sites (`src/merlin/compiler/placement/__init__.py:125-127`, `ir.float_contraction`), but
  it gets alternatives only from `discover(...)["regions"]` (`:134-141`).
- `dispatch_candidates` drops every non-integer contraction at `contraction.py:223-225`
  (`ir.integer_contraction_derivation` is None → `continue`). **No refusal record is written**, so the placement report
  says only "no unit has a legal region for it" (`placement/__init__.py:166-168`).
- Regions also require `software.readout_bindings` (`contraction.py:237-238`). Atlas and MX have none.
- Atlas's float machinery exists but does not feed placement. `finite_dot_candidates` (`finite_dot.py:107-141`)
  emits `"status": "conditional"` candidates with explicit hypotheses (`requirements`: finite f32 arguments, admissible
  FP8 bytes, and an ordered binary32/BF16 step that agrees with the declared accumulator), and `finite_dot_graph` (`:144`) wraps
  them in an `equivalence.class` with a `merlin.requires` attribute. Placement never reads `conditional_candidates`;
  only capsules (`testgen/capsules/generate.py:29`, `proofs.py:85`) and the host-phase census do.

### 5.2 What Gemmini's integer path guarantees
`signed_dot_derivation` (`contracts/numerics/arithmetic.py:178-200`) certifies the scalar recurrence and that no
reduction prefix wraps (`panel_bound < 2^(partial-1)`, `full_bound < 2^(acc-1)`). Under that certificate the source
`linalg` (i8×i8→i32) and the systolic array compute **the same function**, and the readout chain is
proved equivalent separately (`readout_chain.py`). So dispatch is a pure rewrite: bit-exact with no runtime
assumption.

### 5.3 Why floats are different
- **Atlas MXU0:** the device order and rounding *can* be spelled in source. The TorchAO 32-step recurrence
  `c[i+1]=RNE_BF16(f32(c[i]) + f32(a)·f32(w))` is recognized exactly (`finite_dot.py:69-104`). Equality then holds
  only under value hypotheses (finite inputs, admissible FP8 bytes) that the source types do not guarantee. Hence
  "conditional".
- **MX:** the device arithmetic **cannot be spelled** in a source program. The lane formats E4M4/E4M5/E4M6 have no
  MLIR builtin types, and products are truncated, not rounded. A captured MX program (FP8 codes + E8M0 scales +
  dequantize + f32 matmul, the form model2MLIR now carries) computes a different function from the device. Replacing it
  is a **numerical substitution**, not a rewrite: the same class of decision as choosing an int8 recipe.

### 5.4 Options
| Option | Applies to | Certificate kept | What it gives up | Work |
|---|---|---|---|---|
| **0. Record refusals for float sites** | all | n/a | nothing | Small: emit `{"code": "float_contraction_unsupported", "root", "mapping", ...}` instead of `continue` at `contraction.py:223-225`. Do it regardless of the rest. |
| **1. Discharge conditional candidates** | Atlas MXU0 (and any design whose arithmetic is spellable) | Exact equality, conditional on the listed hypotheses | Needs a discharge mechanism for each hypothesis. "Admissible FP8 bytes" is provable when the bytes come from a recognized quantizer (`finite_operand_witness`). "Finite f32 arguments" needs either a frontend guarantee or a runtime guard region. | Medium: placement reads `conditional_candidates` whose `requirements` are all discharged. Unknown hypotheses refuse with a reason. |
| **2. Contract-level substitution** | MX (and Atlas MXU1, whose instruction model is not spellable) | Kernel level: exact BF16 bits against the design's independent golden (`kernel_comparison`, `spec/nums.py:219`). Model level: `screening` metrics plus `quality_bound` (still `Unresolved`, `:222`). | Source-level equivalence. The program's numerics change by design, so acceptance becomes empirical at model level. | Larger: an explicit plan opt-in (a numerical recipe naming the format per site), golden generation per region (floatref provides it), and acceptance records. The policy choice is who may opt in and which bound applies. |
| 3. Spell the device arithmetic in source | MX | Exact | Needs custom lane types or integer bit emulation in the frontend. No capture produces this, and AGENTS.md keeps target arithmetic out of model2MLIR. | Not recommended |

**Recommendation:** do 0 now (small, no policy needed). Do 1 for Atlas MXU0 next, since the machinery exists and the
guarantee stays exact. Treat 2 as the MX policy decision for the lead: it needs (a) the opt-in owner (plan vs recipe),
(b) a value for `quality_bound`, and (c) the §1–§3 semantics settled, because the kernel golden is the acceptance oracle.

---

## 6. Atlas MXU0 exponent-15 inputs

**Settled by source reading: the authored spec is right; the public view is too strict.**
- MXU0 (default `PEArchitecture.CustomFMA`, `atlas-npu SystolicArrayParams.scala:75`) and MXU1
  (`AnchorAccumulationTree.scala:57-62`) both use sp26-fp-units `E4M3Mul` at 9a0cc09c, the commit atlas-npu
  eee27e21 pins.
- `E4M3Mul.scala:40-67` has **no exponent-15 case**:
  - 0x78–0x7E multiply exactly as 256–448;
  - 0x7F/0xFF multiply as ±480 (the header, `:10`, says NaN "silently produce[s] garbage");
  - any exponent-0 input, including subnormals, becomes signed zero (`aZero || bZero`).
- The product exponent reaches at most 30 and fits. `E4M3ProdAddBF16.scala:101-104` clamps overflow to the largest
  finite BF16, which matches the public `output_overflow: finite_bf16_clamp`.
- The public MXU0 `operand_domain.exponent_range: [1, 14]` (`atlas/spec/public/nums.py:14`) is the hardfloat E4 view.
  That holds only for the non-default `HardFloatFMA`/`FP32Addition` PE architectures (`SystolicArrayParams.scala:34-55`).
- The authored `mxu0_domain` (`atlas/spec/nums.py:110-117`) matches the default RTL.
- MXU1's admitted codes [8,126] ∪ [136,254] are consistent with the RTL. Excluding 0x7F is a domain choice, since the RTL
  computes 480.
- The FP8-push path (`FPUtils.e4m3ToBf16`, `FPUtils.scala:114-138`) flushes 0x7F and subnormals to zero, so it differs
  from the MXU multiply.

**Recommendation:**
- Regenerate the public view so MXU0's `exponent_range` is [1, 15] with 0x7F/0xFF excluded. That admits exponent-15
  bytes exactly where the RTL computes them finitely.
- Correction (`4eccd533a`): they do **not** all widen automatically. `virtual.py:252` and `finite_operand.py:58,133`
  hard-code `[1, 14]` as an exact match; only `recipes.py:141` reads the policy. See `findings/MERLIN-spec-isa.md` P6.
- Never type Atlas operands that may hold 0x7F/0xFF as `f8E4M3FN`.

Evidence: `rtl-numerics/atlas_exp15_evidence.txt`; clones at `/scratch/grammy/blast/atlas-rtl/`.

---

## 7. MX-Gemmini `gemmini-mx-cleanup` checkout and configs

**Checkout:** `/scratch/grammy/blast/gemmini-mx` (read-only clone of ucb-bar/gemmini).
- Branch `gemmini-mx-cleanup` at **28009625** (2026-12-08, "fix flags, add last commit to readme").
- Submodules: `mxgen` 51d37b79, `software/libgemmini` 0b6b8300, `software/gemmini-rocc-tests` a8e1f335 (dev).
- `onnxruntime-riscv` not initialized.
- The spec's pin 573c801c is an ancestor, 13 commits back.

Config sources: `chipyard/GemminiConfigs.scala:57-130`, `src/main/scala/gemmini/ConfigsMx.scala`, `mxconfigs/*.yaml`.
Full inventory: `rtl-numerics/config_inventory.txt`.

**Sensible default for Merlin: `MxGemminiRocketConfig`** (`GemminiConfigs.scala:80`, `MxRocket(mx.mxDefault)`). It
matches Merlin's public `config.py`/`sw.py` exactly:
- mesh 16×16;
- scratchpad 256 KiB / 4 banks;
- accumulator 64 KiB with `acc_banks 2` = 2 × 256 rows × 128 B, what the facts tests expect (`ConfigsMx.scala:72-81,145`);
- QuantLut on; VPU 8 lanes;
- modes 0/4/8 (FP4, E3M2-LUT, E4M3-single);
- the mixed E4M4/E4M5/E4M6/BF16 lane schedule;
- Rocket core, 512-bit system bus.

Other notable configs:
| Config | Why it's useful | Caveat |
|---|---|---|
| `MxAllGemminiRocketConfig` (`:92`) | 16×16, all five formats (modes 0/4/8/9), same lane schedule | 128-bit sbus |
| `MxAllAsymGemminiRocketConfig` (`:93`) / `MxYamlGemminiRocketConfig` (`:122`, `mxconfigs/mx_d16_allfmtx2_asym_lut_vpu_bus128.yaml`) | All 12 modes incl. E5M2/E2M3 alternates that Merlin's public `nums.py` declares but `mxDefault` lacks. The YAML one is the README's reference mechanism | 128-bit sbus |
| `MxE4M3OnlyGemminiRocketConfig` (`:89`) | Leanest 16×16 FP8 build: the fastest RTL for the selected FP8 projection | Modes 8/9 only |
| `MxDim8AllAsymGemminiRocketConfig` (`:95`) | Small and fast to simulate, every format | **All lanes BF16** at dim ≤ 8 and `acc_banks 1`: Merlin's 16-lane schedule doesn't apply |
| `MxDim32AllGemminiRocketConfig` (`:94`), `mx_d32_*.yaml` | dim 32 (E4Mx×15 + BF16×17), matches `lane_precision_by_mesh['32']` | `acc_banks 1`, 256 B rows |
| `BF16Dim16GemminiRocketConfig` (`:125`, `mxconfigs/bf16_d16.yaml`) | Plain BF16 Gemmini baseline (non-MX) for comparisons | Not MX |

**Avoid for Merlin numerics:** every BOOM / IF128 / `MxPwr*` config. They use `bf16Arith`, which makes the product
and all lanes BF16 (`ConfigsMx.scala:52-54,193-194`), so Merlin's product rule and lane schedule don't hold. They're
meant for evaluation, power and FireSim.

---

## 8. RTL facts: now extracted for all three designs (new decision: MX VPU)

Tooling (installed 2026-12-08, approved):
- CIRCT firtool-1.75.0 (`circt-full-static`, sha256 checked) at `/scratch/grammy/tools/circt-1.75.0/bin`. This is the
  version both Chipyard 1.14.0 `conda-reqs/circt.json` and Merlin's docs name.
- Conda env `chipyard-elab` (openjdk 20.0.2, sbt 1.12.12). Env file `/scratch/grammy/blast/rtl-facts/elab-env.sh`.
- Fresh Chipyard trees under `/scratch/grammy/blast/rtl-facts/`. The original `/scratch/grammy/blast/chipyard` is untouched.
- Facts under `out/tools/circt/{gemmini,gemmini-mx,atlas}`; root and design `.env` files point at them.
- Rerun the integration tests with `/scratch/grammy/blast/rtl-facts/run-facts-tests.sh`. The tests read only the
  process environment, and the script exports what they need.

| Design | Source | Elaborated config | `design inspect --facts` | Integration tests |
|---|---|---|---|---|
| Gemmini | Chipyard 0acc1e1d (= 1.14.0), gemmini 8c3f9923 (pins match) | `GemminiRocketConfig` | ok, 27/27 decoded, no unknowns | 5/5 |
| MX-Gemmini | Chipyard 1.14.0 + gemmini **28009625** (tip, not the spec pin 573c801c) + mxgen 51d37b79; local sbt glue adds mxgen (`rtl-facts/logs/chipyard-mx-build.sbt.diff`) | `MxGemminiRocketConfig` | ok, 41/42 decoded (only `MX_READ_SMEM`, expected), no unknowns | 3/4 (see below) |
| Atlas | Chipyard 1.14.0 + atlas-npu eee27e21 (fpex ab0cf6f5, sp26-fp-units 9a0cc09c) + local `EE290BaseConfig` stub | `AtlasPlainRocketConfig` (substitute: `bringup-chipyard`'s `EE290SimConfig` is private) | ok, 99/99 decoded, no unknowns | 4/4 |

Pin deviations to know about:
- **MX:** `CHIPYARD.hash` e0207441 cannot build `MxGemminiRocketConfig`: its `build.sbt` compiles neither
  `generators/gemmini/chipyard/` nor mxgen. 1.14.0 is what Merlin's MX `cca.json` records.
- **Atlas:** the SoC differs from `EE290SimConfig`. `AtlasCore` parameters come from `WithAtlasTile()`'s
  `AtlasParams()` defaults in every config, so only TileLink port widths depend on the SoC. The closest match,
  `AtlasShuttleVectorConfig`, ran out of JVM heap at 16 GB outside `AtlasCore`.

**Decision: which MX config Merlin's facts describe.** At the tip, `MxGemminiRocketConfig` = `MxRocket(mx.mxDefault)`
with `mxDefault = vpu(standaloneMxFPConfig)` (`ConfigsMx.scala:157`), so it now builds 2 VPUs × 8 lanes. At the pin it
was `GemminiMxFPStandaloneConfig` with `has_vpu = false`.
- Consequences of the VPU:
  - `tests/integration/tools/circt/test_designs.py:102` expects exactly one compute array and fails (3 found: mesh,
    `MulFullRawFN` 2×8 and `Vpu` ×2 under `Gemmini/spad/vpus`).
  - `hardware_facts.load` raises `FactDisagreement: mappings/projection/tile: ... 16x16 ... but the RTL compute arrays are
    [(2, 8)] (compute.MulFullRawFN.Gemmini.spad)`, so it takes the VPU's multiplier for the mesh.
- Control: the tip's `MxNoVpuGemminiRocketConfig` (same composition as the old config) passes 4/4, and the unit facts
  tests 19/19 (`/scratch/grammy/blast/rtl-facts/facts/gemmini-mx-novpu`).
- Options:
  - (a) Point `MERLIN_GEMMINI_MX_FACTS` at the no-VPU facts: zero code change, but the VPU commands are then unbacked
    by RTL facts.
  - (b) **Recommended:** keep the VPU config, which matches the spec's `VPU_EXEC` and the README's VPU lanes. Teach the
    facts mapping to select the mesh array by mapping (stationary block 16×16) instead of assuming one compute array
    (`contracts/hardware/facts.py`, plus the test's single-array unpack). That is a Merlin-core change, so it stays
    backend-agnostic.

Next blocker after facts: notebook 02 now runs through facts, export, starter, golden and capsules (148 passed) and
stops at §4, `merlin oot sims --check`:
- the local Spike's sha256 differs from the pin;
- the Chipyard used is f7d281f3, not 0acc1e1d;
- `MERLIN_EXT_SPIKE_TIMING`, gsim and a Verilator simulator are unset.
Simulator setup is a separate step and was not started.
