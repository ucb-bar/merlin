# Merlin structural findings: discovery, placement, provenance checks, MX reference, hardware facts

| | |
|---|---|
| Merlin | `refactor/incremental-migration` at `4eccd533a` (2026-12-09; upstream moved 9 commits since `33f2232146`, which the earlier notes used) |
| RTL compared | gemmini `gemmini-mx-cleanup` `28009625`, MxGen `51d37b79` (see [RTL findings](RTL-mx-gemmini.md)) |
| Companions | [MX-Gemmini RTL findings](RTL-mx-gemmini.md), [Merlin spec/ISA findings](MERLIN-spec-isa.md) |
| Probe evidence | `evidence/`: the probe program, `merlin design candidates` and `inspect` output, the facts test log at `4eccd533a` |

Paths are relative to the Merlin checkout. Each finding gives its evidence level: **measured** (a command run at `4eccd533a`) or **source-read**.

## Summary

| ID | Finding | Effect | Evidence |
|---|---|---|---|
| S1 | Discovery drops contraction sites it can't serve without recording why, yet reports itself complete | MX and Atlas silently lose every site, float and integer alike; placement reports no reason | Measured |
| S2 | Atlas's conditional float candidates never reach placement | The one exact float route that exists is dead code for dispatch | Source-read |
| S3 | MX's recorded configuration agreement is stale, and nothing reads it | It names design `17aeabea…`; the live design is `9fb4f18a…` | Measured |
| S4 | The spec-to-view check never compares the numerical policy | The product and reduction rules can drift from the authored spec unnoticed (they have: spec/ISA P1, P2) | Source-read |
| S5 | Merlin's MX FP8 reference saturates products at 448; the RTL saturates at 256 | It disagrees with the RTL on the BF16 lane for products in [256, 448) | Source-read + simulated RTL |
| S6 | The hardware-facts check never compares the MX mesh, and blames the VPU when one exists | Vacuous at the pinned config; fails at the gemmini tip | Measured |

**Resolved upstream since the earlier list (now in `4eccd533a`):**
- MX has a structured public reduction policy (`examples/designs/mx_gemmini/spec/public/nums.py:30-61`), regenerated with matching provenance hashes. This replaces the hand-edited `LANE_MODEL` in our `merlin-im-mx` worktree, which should be dropped.
- The product floor is declared, and the scale-255, non-normal scale, overflow and signed-zero cases are excluded by declared domains.

---

## S1: discovery drops contraction sites without recording why

**Evidence:** measured with `merlin design candidates <views> evidence/float_and_int_matmul.mlir`. The program has one f32 `linalg.matmul` (op 3) and one i8×i8→i32 `linalg.generic` (op 7).

| Design | Regions | Refusals | `complete_for_rules` |
|---|---|---|---|
| Gemmini (control) | 1 (op 7) | 1 (op 7's consumer, `unsupported_consumer`) | true |
| MX-Gemmini | **0** | **0** | true |
| Atlas | **0** | **0** | true |

**Why:**
- `dispatch_candidates` skips any op without an integer derivation with a bare `continue` (`src/merlin/compiler/discovery/contraction.py:223-225`). Float sites leave no trace, even on Gemmini.
- Regions come only from `design.software["readout_bindings"]` (`:237-238`). Neither MX nor Atlas declares any (`examples/designs/{mx_gemmini,atlas}/spec/public/sw.py`), so their integer site vanishes too.
- Placement takes alternatives only from `found["regions"]` (`src/merlin/compiler/placement/__init__.py:142-145`). For a site with no region it says only "no unit has a legal region for it" (`:176`).

**Suggested fix:**
- Append a refusal instead of `continue`, for example `{"code": "float_contraction_unsupported", "root": …}`.
- Append another, for example `"no_readout_binding"`, when a design has no binding for a mapping.
- Don't report `complete_for_rules: true` while sites are unaccounted for.

---

## S2: Atlas's conditional float candidates never reach placement

**Evidence:** source-read at `4eccd533a`.
- `finite_dot_candidates` emits `"status": "conditional"` candidates with explicit hypotheses (`src/merlin/compiler/discovery/finite_dot.py`), and `discover` attaches them as `report["conditional_candidates"]` (`discovery/__init__.py:30`).
- Only capsule generation, proofs and the host-phase census read them:
  - `testgen/capsules/generate.py:29`, `proofs.py:85`;
  - `capsule_replay.py:28`;
  - `runtime/host_phase.py:124`.
- Placement reads only `regions` (S1).

Atlas MXU0's float recurrence is recognised exactly, under value hypotheses. It still always stays on the host.

**Suggested fix:** let placement accept a conditional candidate once every one of its `requirements` is discharged, and refuse with the open hypothesis otherwise. This is the "option 1" of the earlier decisions doc.

---

## S3: MX's configuration agreement is stale, and nothing reads it

**Evidence:** measured.

| Design | `provenance/sources.json` `configuration_agreement.design_sha256` | `merlin design inspect` `design_sha256` at `4eccd533a` |
|---|---|---|
| Gemmini | `42b66787…` | `42b66787…` |
| Atlas | `9fdd1188…` | `9fdd1188…` |
| MX-Gemmini | **`17aeabea…`** | **`9fb4f18a…`** |

- Commit `2feb2fea4` regenerated MX's public views and their per-file hashes, which all match. It did not regenerate the agreement block.
- `inspect` gives no warning.
- `configuration_agreement` occurs only inside the three `sources.json` files; no code or test reads it.

**Suggested fix:** check the recorded agreement hash against the live design in `design inspect` or a unit test, and regenerate the MX agreement.

---

## S4: the spec-to-view check never compares the numerical policy

**Evidence:** source-read.
- `sources.json` records `"numerical_policy": false` under `configuration_agreement.checked` for all three designs.
- MX's `check_views` compares only `fp4_rounding`, `fp6_lut_assignment`, `input_scale_direction` and `output_scale_direction` (`examples/designs/mx_gemmini/provenance/specir.py:101-103`).
- The binding copies `product`, `reduction`, `tile_accumulation`, `kernel_comparison` and `quality_metric` from the authored spec (`src/merlin/contracts/specir/mx_gemmini.py:31-33`), but nothing compares them with the structured policy or with Merlin's reference.

That is how the prose and the reference ended up disagreeing ([spec/ISA P1, P2](MERLIN-spec-isa.md)).

**Suggested fix:** include the numerical policy in `check_views`, at least for the fields that a structured policy entry also states.

---

## S5: Merlin's MX FP8 reference saturates products at 448; the RTL saturates at 256

**Evidence:** source-read Merlin code, against RTL behaviour simulated on every code pair ([bug report](../BUG-mxgen-product-exponent-wrap.md)).
- `src/merlin/contracts/numerics/mx_block.py` (added in `2feb2fea4`) is the semantics behind the virtual MX tile op (`src/merlin/contracts/dialects/virtual.py:279-281`).
- Its `_mx_product` saturates when the product reaches `saturate_at` (`:68-81`):
  - the FP8 entry passes 448 (`:121`);
  - the FP6 LUT entry passes 256 (`:137`), with the comment: "The selected FP6 multiplier marks product exponent 15 (unbiased 8) special and recodes its fraction to the finite saturation value in MxPEOutToRaw" (`:135-136`).
- E4M3 products go through the same `MxPEOutToRaw`. On the BF16 row the RTL gives 448 for all 1,948 E4M3 code pairs whose product is in [256, 448), where this reference keeps the truncated product.
- On the E4 lanes both give no finite result: the reference raises an overflow error (`:63-64`) and the RTL gives inf.
- The structured policy string `…_saturate_at_448` (`virtual.py:108`, public `nums.py:34`) states the same rule.

**Reachability:**
- It needs a product ≥ 256 at lane k mod 16 = 15, for example 16 × 16 or any `0x78`–`0x7E` element times 1.0.
- Upstream's corpus tiles are encoded by `mx_gemmini_support.merlin_operands.encode_fp8` (`src/merlin/testgen/workload/contraction_case.py:84`). That package is not in this checkout, so whether the corpus reaches it is **unverified**.

**Suggested fix:**
- Pass 256 for FP8 at `mx_block.py:121`, so both formats use the single threshold `MxPEOutToRaw` has. Update the policy string with it ([spec/ISA P2](MERLIN-spec-isa.md#p2-the-mx-fp8-product-rule-disagrees-with-the-rtl-and-with-the-fp6-entry)).
- Separately, products of 2^16 or more: the reference saturates them (matching Spike, and the RTL once the MxGen fix lands), while the RTL at `51d37b79` wraps them (RTL R1).

---

## S6: the hardware-facts check never compares the MX mesh, and blames the VPU when one exists

**Evidence:** measured; run at `4eccd533a` with `rtl-facts/run-facts-tests.sh … -k gemmini_mx`; log in `evidence/pytest-gemmini-mx-4eccd533.log`.
- `_arrays` keeps only compute facts with a **2-D** shape (`src/merlin/contracts/hardware/facts.py:308-310`).
- MX's mesh is extracted as a 4-D fact: `compute.Multiplier2x2.Gemmini.ex_controller.mesh.mesh` [16, 16, 2, 2] (`evidence/compute-facts-vpu-vs-novpu.txt`).
- `_mappings` compares the stationary block only `if arrays` (`facts.py:349`):

| MX config | 2-D compute facts | Mapping tile vs RTL |
|---|---|---|
| No VPU (as at the spec's pin `573c801c`) | none | **Never compared.** The check passes without checking anything |
| VPU (`MxGemminiRocketConfig` at `28009625`) | `MulFullRawFN` [2, 8] only | `FactDisagreement: … stationary block is 16x16 … but the RTL compute arrays are [(2, 8)]` |

- At `4eccd533a`, 2 of the 6 MX facts tests fail on the VPU build:
  - `test_designs.py:104` unpacks exactly one compute fact, `(mesh,) = …`;
  - the inventory test in `test_machine_facts.py` hits the `FactDisagreement` above.
- The same suite passes on upstream's pinned config, which hides the vacuous check.

**Suggested fix:**
- Choose the mapping's array by role. For example, take the compute fact on the execute controller's mesh path, or the one whose leading two dimensions equal the stationary block.
- Accept a mesh fact whose shape is rows × columns × the PE's internal multiplier shape.
- Make the test select the mesh fact by id rather than by count.
