# Merlin spec and ISA findings: MX-Gemmini and Atlas design views

| | |
|---|---|
| Merlin | `refactor/incremental-migration` at `4eccd533a` (2026-12-09); designs under `examples/designs/{mx_gemmini,atlas}` |
| MX pins (`provenance/sources.json`) | hardware gemmini `gemmini-mx-cleanup-mixed-prec` `573c801c`, MxGen `646707ec`; host ABI gemmini-rocc-tests `8fd7183c` |
| RTL compared | gemmini `gemmini-mx-cleanup` `28009625`, MxGen `51d37b79`; Atlas: atlas-npu `eee27e2`, sp26-fp-units `9a0cc09` |
| Companions | [MX-Gemmini RTL findings](RTL-mx-gemmini.md), [Merlin structural findings](MERLIN-structural.md) |

"Authored" means the spec source (`spec/*.py`). "Public view" means the generated `spec/public/*.py`, which compiler code reads.

## Summary

| ID | Finding | Kind | Evidence |
|---|---|---|---|
| P1 | The MX reduction text says "add exactly"; the RTL, Spike and Merlin's own reference round the sum at its lane | Wrong spec text | Source-read; impact measured earlier |
| P2 | The MX FP8 product rule ("saturate at magnitude 448") disagrees with the RTL and with the spec's own FP6 entry | Wrong spec text | Simulated RTL |
| P3 | The hardware pin is stale, and Merlin's own reference models the tip, not the pin | Stale pin | Source-read |
| P4 | The host-ABI pin lacks the four functs the ISA declares, and its headers no longer exist | ISA provenance | Source-read |
| P5 | `VPU_EXEC` is declared available, but the pinned config has no VPU | ISA availability | Extracted + source-read |
| P6 | Atlas: the authored spec contradicts itself on MXU0 exponent 15; the default RTL accepts it | Self-inconsistent spec | Source-read |
| P7 | MX `quality_bound` is still unresolved | Missing declaration | Source-read |

**Resolved upstream since the earlier list (at `4eccd533a`):**
- "without exponent clamping" is gone: the product now states a 2^-16 floor and a saturation rule.
- MX has a structured reduction policy with declared domains: `input_domain` finite codes, `scale_domain` paired exponent in the normal range, `output_domain` normal-or-zero BF16 (public `nums.py:30-61`). That covers the earlier E8M0-255, scale-edge, lane-overflow and signed-zero questions, as domain restrictions.
- The `LANE_MODEL` placement question is settled by that structured policy.

---

## P1: the MX reduction text says "add exactly", but everything else rounds the sum

- **The text** says `reduction="round both inputs to lane precision (nearest even), then add exactly"`:
  - authored `examples/designs/mx_gemmini/spec/nums.py:217`;
  - public `spec/public/nums.py:158`.
- **Everything else** rounds the sum to the current lane's format before the next lane reads it:
  - the RTL ([RTL R9](RTL-mx-gemmini.md#r9-established-behaviour-the-spec-should-state-not-errors));
  - Spike's tile loop (`fp_add_exact` rounds, gemmini `mx_fp_math.h:175-186`);
  - Merlin's own reference (`src/merlin/contracts/numerics/mx_block.py:157-158`: `_add_rne(_rne(partial), _rne(term), exp_bits, frac_bits)`).
- **Impact** (measured earlier on `query_projection`, 64×512×512): the literal reading, where the sum is kept exact and rounded only at the next lane's input, differs from round-at-own-lane on 22,903 of 32,768 BF16 outputs.

**Fix:** "round the incoming sum and the product to this lane's precision (nearest even), add, and round the sum to this lane's precision". Optionally add a structured field (e.g. `lane_sum_rounding: own_lane`) to the public policy.

---

## P2: the MX FP8 product rule disagrees with the RTL and with the FP6 entry

- **The text:**
  - prose, authored `spec/nums.py:215` / public `nums.py:107`: "truncate to three fraction bits, flush below 2^-16 and saturate at magnitude 448";
  - structured string, public `nums.py:34`: `truncate_to_3_fraction_bits_flush_below_2pow_minus16_saturate_at_448`.
- **The RTL** sends every product of the 4,4 product format through one function, `MxPEOutToRaw`:
  - it saturates every product in [256, 2^16) to 448 (simulated: 1,948 E4M3 pairs and 72 E3M2 pairs at the BF16 row differ from a ≥ 448 rule);
  - it wraps products of 2^16 or more (a bug).
  - See the [bug report](../BUG-mxgen-product-exponent-wrap.md).
- **The spec's own FP6 LUT entry** already says `…_saturate_to_448_at_magnitude_256` (public `nums.py:56`). So the same multiplier has two different rules in the same file.

**Fix:**
- State saturation at magnitude 256 for FP8 too, together with Merlin's reference ([structural S5](MERLIN-structural.md#s5-merlins-mx-fp8-reference-saturates-products-at-448-the-rtl-saturates-at-256)).
- Until MxGen fixes the wrap, also either exclude products ≥ 2^16 from `input_domain` or note the wrap.
- FP4's `truncate_to_3_fraction_bits` (`:44`) is fine: FP4 products never exceed 36.

---

## P3: the hardware pin is stale, and Merlin's own reference models the tip

The MX spec pins gemmini `573c801c` / MxGen `646707ec`. Two numerical behaviours changed between that pin and `28009625` / `51d37b79`:

1. **E4M3 `0x79`–`0x7E`** are NaN at the pin and finite at the tip ([RTL R5](RTL-mx-gemmini.md#r5-e4m3-0x79-0x7e-decoded-as-nan-at-mxgen-646707ec-fixed)).
   - Merlin's reference treats them as finite: `_e4m3` rejects only exponent 15 with fraction 7 (`mx_block.py:11-17`).
   - So does the `f8E4M3FN` element typing.
   - Merlin therefore models the tip, not the RTL it pins.
2. **Block-scale application at the extremes** ([RTL R6](RTL-mx-gemmini.md#r6-block-scale-application-clamped-the-exponent-and-kept-the-mantissa-fixed)).
   - Inside the declared `scale_domain` both versions agree.

Merlin's own MX simulator is built from the pin (`examples/designs/mx_gemmini/sims/cycle-accurate.json`: gemmini `573c801c`, MxGen `646707ec`). A test admitting a `0x79`–`0x7E` operand would therefore disagree between the reference and that simulator.

**Fix:**
- Re-pin hardware to `28009625` / `51d37b79` (libgemmini `0b6b8300`, gemmini-rocc-tests `a8e1f335`).
- Rebuild the simulator.
- Note that re-pinning brings the VPU into `MxGemminiRocketConfig` ([P5](#p5-vpu_exec-is-declared-available-but-the-pinned-config-has-no-vpu), [structural S6](MERLIN-structural.md#s6-the-hardware-facts-check-never-compares-the-mx-mesh-and-blames-the-vpu-when-one-exists)).

---

## P4: the host-ABI pin lacks the functs the ISA declares

- **The ISA declares four functs from the hardware pin.** `LOOP_WS_CONFIG_KMIX` (36), `LOOP_WS_CONFIG_KMASK` (37), `MX_SCALE_FMT` (38) and `LOOP_WS_CONFIG_KMIX_A` (39) come from `GemminiISA.scala` at `573c801c`, where all four exist (`:53-56`).
  - Authored: `spec/isa.py` (e.g. `:84` for 39).
  - Public: `spec/public/isa.py:1025-1090`.
- **The host-ABI pin doesn't define them.** gemmini-rocc-tests `8fd7183c` `include/gemmini.h` has none of the four `k_` macros. They appear only later, at `a8e1f335` (`gemmini.h:69-72`).
- **The pinned header files are gone.** All four pinned `include/gemmini_params_*.h` were deleted by `a8e1f335`; the parameters moved to libgemmini's YAML (`software/libgemmini/params/*.yaml`).
- **Small text error.** `MX_READ_SMEM`'s requirement says "GemminiISA.scala names it" (public `isa.py:941`). That is true at `573c801c` and false at `28009625`, which removes it. The availability itself (`disabled`) is right at both.

Otherwise the ISA matches the tip RTL. The extraction decodes 41 of 42 declared functs, all except the disabled funct 28, and upstream's `test_gemmini_mx_funct_catalog` passes on the `28009625` elaboration.

**Fix:** re-pin `host_abi` to gemmini-rocc-tests `a8e1f335`, take parameters from the libgemmini YAML, and reword the `MX_READ_SMEM` requirement.

---

## P5: `VPU_EXEC` is declared available, but the pinned config has no VPU

- **The spec:** `VPU_EXEC` (funct 33) has `requirement: None` and effect "Operate on BF16 scratchpad rows" (authored `spec/isa.py:93`; public `isa.py:1116-1128`).
- **The pinned RTL:** `MxGemminiRocketConfig` at `573c801c` has no VPU, but its decoder still accepts funct 33. A `VPU_EXEC` then waits in the reservation station forever ([RTL R3](RTL-mx-gemmini.md#r3-vpu_exec-is-decoded-on-builds-without-a-vpu-and-never-issues)).
- **Impact is limited.** No Merlin code emits `VPU_EXEC`: the only reference is the authored ISA. Only a hand-written program would hang.

**Fix:** mark `VPU_EXEC` as requiring a VPU build (`has_vpu`), or disable it at the current pin. Re-pinning to `28009625`, whose default config has the VPU, makes the declaration true.

---

## P6: Atlas: the authored spec contradicts itself on MXU0 exponent 15

**The spec says two different things:**
- `MXU0_RAW_OPERAND_EXPONENT_RANGE = (1, 14)` (`examples/designs/atlas/spec/nums.py:25`, added in `2feb2fea4`) is bound into the public policy (`src/merlin/contracts/specir/atlas.py:22-26`; public `nums.py:14`).
- In the same file, `mxu0_domain` admits `0x08 ≤ a < 0x7F` (`spec/nums.py:113-120`), i.e. exponent fields 1–15 except `0x7F`.

**The default RTL agrees with `mxu0_domain`:**
- MXU0's default PE is `CustomFMA` (atlas-npu `SystolicArrayParams.scala:75`), which uses sp26-fp-units `E4M3Mul`.
- `E4M3Mul.scala:40-67` has no exponent-15 case. The output exponent `aExp + bExp − 1 + needShift` is at most 30 and fits its 5 bits.
- So `0x78`–`0x7E` multiply exactly as 256–448, and `0x7F`/`0xFF` as ±480 (the header, `:10`, says NaN gives garbage).
- `[1, 14]` describes only the non-default `HardFloatFMA` and `FP32Addition` PEs (`SystolicArrayParams.scala:34`, `:46`).
- `MXU0_FLUSH_SUBNORMAL_OPERANDS = True` does match the RTL: any exponent-0 input becomes zero.

**`[1, 14]` is also hard-coded in Merlin code** as an exact match:
- `src/merlin/contracts/dialects/virtual.py:252`;
- `src/merlin/compiler/discovery/finite_operand.py:58`, `:133`.

Widening the spec alone would make those paths refuse instead of widen. (`contracts/numerics/recipes.py:141` reads the policy and would follow.)

**Fix:**
- Decide whether the spec describes the default `CustomFMA` PE or a HardFloat one, and make the two authored statements agree.
- For the default RTL that means `(1, 15)` with `0x7F`/`0xFF` excluded, and the three hard-coded checks reading the policy.
- In any case, never type Atlas operands that may hold `0x7F`/`0xFF` as `f8E4M3FN`: the RTL computes ±480 for them.

---

## P7: MX `quality_bound` is still unresolved

- `quality_bound=Unresolved("perplexity_ratio", "Supply the checkpoint, corpus, token policy and acceptance bound.")` (`spec/nums.py:222`).
- Contract-level substitution for MX float sites cannot be accepted without it: the source program's numerics change by design, so acceptance has to be judged at model level (the "option 2" of the earlier decisions doc).
- This is a missing declaration rather than a wrong one. It needs an owner and a value.
