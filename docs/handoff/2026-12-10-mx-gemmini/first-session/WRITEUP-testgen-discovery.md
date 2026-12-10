# Merlin: design spec → dialect → discovery → testgen, plus a first set of examples to study

This is an orientation for the lead's two asks: (1) generate the dialect from the spec's declared semantics, and (2) for each workload, get every legal fusion and dispatch choice, with tests and independent goldens. Gemmini already works end to end, so it is the reference. Atlas and MX-Gemmini are compared against it.

- **Checkout:** `merlin-incremental-migration` at `33f223214` (2026-12-08). Paths are relative to it unless absolute.
- **Line numbers** are from that commit.
- **What I ran:** everything listed under "Run" in §2 and §3. Commands write only under `out/scratch/writeup-testgen/` and `tmp/writeup`.
- **Reused:** the earlier smoke artifacts in `out/scratch/{gemmini,atlas,mx_gemmini}-prep-smoke/` and notebook 04's output in `out/tutorials/fusion-and-dispatches/20261208T114345.594459Z/`.

## 0. Summary

- **Pipeline.** The five spec views are loaded as data into a `Design`, which has one sha256. Three things come from it:
  - `oot new --design` generates the ISA dialect (`Machine.td`, `machine.py`, `machine.json`) from `isa.py`, and the tile dialect (`Tile.td`, `tile.py`) from `sw.mappings` plus `nums` semantics.
  - `discover()` matches contractions, readout chains and shared operands against `sw.readout_bindings` and `nums.readouts`. It returns regions, partitions, refusals and proof obligations.
  - `design capsules` turns obligations and witnesses into replayable tests and Lean/SMT certificates.
- **Goldens are independent of the compiler, not of the spec.** `merlin.verification` never imports `merlin.compiler`. Integer goldens come from interpreting the spec's declared scalar equations, and are cross-checked against the plain mathematical product.
- **Gemmini already has all five first-example categories** as generated, passing cases (§2). The recommended first set is notebook 04 plus capsule operator cases 008, 000, 011 and 012, together with two unit tests.
- **Atlas.** MXU0 has a small working FP8→BF16 path. This run generated 2 capsule programs and 5 certificates, Z3 returned `unsat`, and replay gave 11 passed. Atlas has no readout bindings, so it has no fusion candidates at all, and MXU1 has no Merlin-side golden.
- **MX-Gemmini.** The spec's numerics are prose plus a lane-precision table, with no executable semantics. As a result there are no tile ops, no discovery and no golden, and `design capsules` produces 0 programs.
  - The ground truth already exists outside Merlin: the hardware team's `fp8_matmul_model.py`, extracted verbatim into `npu-exploration/rtl_exact/mxmesh/fp8.py`.
  - Its accumulator schedule matches the spec's `lane_precision_by_mesh` exactly for meshes 4, 8, 16 and 32 (checked).

---

## 1. Pipeline map

### 1.1 Spec files → `Design`

| View (decl.) | Gemmini source | What the compiler reads from it |
|---|---|---|
| `config.py` (`CONFIG`) | `examples/designs/gemmini/spec/config.py` | Mesh dim, scratchpad and accumulator geometry, parameter domains. `isa.configuration_sha256` pins it (`spec/__init__.py:29-31`). |
| `isa.py` (`ISA`) | `isa.py` + `isa_encoding.py` | 27 ordered instructions with payload forms (register fields with offset, width and constraints). The loop instructions carry `compiler_use: forbidden` (`spec/__init__.py:7-14,32-35`). |
| `nums.py` (`NUMERICS`) | `nums.py:92-132` | `formats` (i8, partial i20, acc i32, result i32), `functions` (`mac`, `add` and `readout` as captured scalar expressions, `nums.py:26-32`), `reductions.raw_i8`, `policy`, and `readouts` (`raw`, `scaled`, `shift_rne`, `requant_half_up`, `nums.py:121-128`). |
| `sw.py` (`SOFTWARE`) | `sw.py:119-185` | `memories`, plus `mappings.matmul`: tile 16×16×16, reduction `raw_i8`, `retained_inputs: ['rhs']`, stages. `readout_bindings.matmul` binds each exit to ISA fields (`sw.py:162-170`). |
| `app.py` (`APPLICATION`) | `app.py:242-261` | `matmuls` cases `three_panels` 16×48×16, `partial_tiles` 17×33×19 and `declared_workload` 64×128×64 (`app.py:248-253`). `acceptance: exact_integer` (`:258`). Also `workloads` (ResNet-50, TinyLlama, SmolVLA, attention). |

How each design is loaded:
- **Gemmini** is authored Python. `contracts/authored.py:_load_gemmini` (`:34-58`) executes the bundled package's `build()` (`spec/__init__.py:17-47`). It does this only for the bundled path (`bundled_gemmini`, `:25-28`).
- **Atlas and MX-Gemmini** are read from `spec/public/*.py` as data by `contracts/io.py:load_design` (`:24-…`). This is an AST interpreter: it accepts only assignments, literals and bounded integer arithmetic, and runs no code.
- `--specir-source` instead loads the authored SpecIR package in a child process (`authored.py:61-81`).

**`design export` (the "compiler views").** `contracts/cli.py:_export` (`:380-387`) calls `io.write_design` (`io.py:191-204`). It writes each resolved view as a `pprint`ed literal (`config.py`, `isa.py`, `nums.py`, `sw.py`, `app.py`), plus a `sources.json` holding `design_sha256` and the source file hashes.
- The export is the same `Design`, frozen as plain data. Gemmini's executable `GemminiNumerics` methods are gone; only the captured scalar records remain.
- Everything downstream (the OOT `machine.json`, capsule `index.json`, `candidates.json`) records `design_sha256` and refuses on mismatch, for example `testgen/capsules/generate.py:202-204`.

### 1.2 `oot new --design` → dialects

The entry point is `oot/repository/scaffold.py:create` (`:91-186`). With `--design` it calls `load_for_generation`, then `contracts/dialects/machine.py:machine_files` (`:110-333`), then `oot/repository/scheme_contracts.py:design_schemes` (`:29`). It requires the `xdsl` flavor and an `isa` level (`scaffold.py:126-127`).

| Generated file | Generated from | Code |
|---|---|---|
| `dialect/isa/Machine.td`, `machine.py` (xDSL), `machine-opt.cpp`, `CMakeLists.txt` | `isa.instructions`: one op per instruction × payload form (Gemmini: 27 instructions → 30 ops). One attribute per field, with `[min, max, step, group, field, offset]`. Selectors are fixed. `shadow` lists earlier decoders that overlap. Forbidden ops say so in their summary. | `machine.py:operations` (`:40-88`) |
| `dialect/isa/machine.json` | The same op descriptors plus `design_sha256`, `isa_sha256` (`machine.py:24-31`) and `compiler_use` | `machine_files` |
| `tests/machine/all.mlir`, `stream.mlir`, `test_machine.py` | Accepted and rejected field boundaries per op | `contracts/dialects/machine_check.py` |
| `dialect/tile/Tile.td`, `tile.py`, `tests/tile/*`, `tools/run_tile.py` | **Only for mappings that pass `virtual_tile_signatures`** (`contracts/dialects/virtual.py:89-121`), via one of two branches below | `virtual.py:virtual_files` (`:124-…`); it returns `{}` when no mapping qualifies (`:126-127`) |
| `global-opt/quantization/schemes.json` | The numerical schemes the design admits | `scheme_contracts.design_schemes` |
| `conversion/{input_to_tile,tile_to_isa,isa_to_llvm}/__init__.py` | Placeholders. `convert()` raises `NotImplementedError`. | `scaffold.py:_xdsl` (`:484-…`) |

The two branches that let a mapping get tile ops:
- **Integer.** `policy.model == {"engine": "integer_reference"}`, readout i32, and `bounded_signed_dot` holds at `tile_k`. The op is i8×i8→i32 with semantics `integer_tile_product`.
- **Finite FP8.** `policy.model == finite_binary_reference` with exactly the FP8 E4M3 → BF16 per-step policy (`virtual.py:94-104,112-117`). The op is f8E4M3FN→bf16 with semantics `tile_product`.

Measured results for this step:

| Design | Mapping | Signature | Result |
|---|---|---|---|
| Gemmini | `matmul` | (16,16,16) i8→i32 | tile ops generated |
| Atlas | `mxu0_matmul` | (32,32,32) f8E4M3FN→bf16, transposed | tile ops generated |
| Atlas | `mxu1_matmul` | none (policy `anchored_integer_dot`) | excluded |
| MX-Gemmini | `projection` | none | the `tile` level is the empty placeholder, so `oot check` fails at `oot/repository/layout.py:196` ("declares no ops") |

"The dialect given the semantics" is therefore already mechanical for the ISA level. For the tile level it is a closed list of two semantics in `virtual.py`.

### 1.3 Discovery (`compiler/discovery/__init__.py:discover`, `:14-36`)

This is one pass over the entry function of verified, prepared linalg-on-tensors IR:

1. **`contraction.dispatch_candidates`** (`contraction.py:218-366`). For every integer contraction (`frontend/ir.py:118 integer_contraction_derivation`) with matching rank-2 or rank-3 shapes, and for each mapping in `sw.readout_bindings`:
   1. **Arithmetic guard.** `signed_dot_derivation(design, mapping, K)` (`contracts/numerics/arithmetic.py:178-202`) proves that the declared `mac`, `add` and `readout` equal `c+a·b`, `l+r` and the identity (`_dot_equations`, `:205-223`). It also proves `min(K,tile_k)·128² < 2^(partial−1)` and `K·128² < 2^31`. If the guard fails, the refusal is `unproved_bounded_signed_dot` (`contraction.py:243-246`).
   2. **Start points.** One start is the bare product. A second, `bias_preload`, is added when the binding has one and the single consumer is an `addi` of an i32 column vector argument (`:247-268`, `_accumulator_consumer` at `:168-215`).
   3. **Exits.** Only exits whose `nums.readouts[exit].steps` is `[]` (bits 32) or `SCALED` (bits 8) are considered (`:270-275`).
      - **`raw`** is the bare region.
      - **`scaled`** is matched by `_scaled_exit` (`:92-161`). It follows single-use consumers through identity-indexed `linalg.generic` bodies and composes a scalar term. The chain must normalize to `fptosi_i8(clamp(roundeven(sitofp(acc)·c), −128, 127))`, with the stages in an order that `readout_eqsat.reachable_orders` proves equivalent (`:153-156`).
      - **ReLU** before the scaled exit needs `relu_after_narrow` in the binding and a nonnegative scale (`:280-304`).
   4. **Output.** Each match becomes a region `{mapping, exit, ops, fields, parameters, derivation, tile_storage}` (`:309-328`). Each failure becomes a **refusal** `{root, exit, code, at, operation, body}` (`:290-296`).
2. **`residency.shared_operand_regions`** (`residency.py:8-76`). Offers two-product dispatches that retain an operand. The role must be in `retained_inputs`, the operand must be the same SSA value, intervening ops must be inert, and capacity must suffice.
3. **Partitions.** The cartesian product of per-site choices, either host or one region, plus substitutions of the shared pairs. The limit is 256, and `complete_for_rules` is false if it truncates (`contraction.py:337-366`).
4. **`grouped_product_regions`** (`row_stack`, `batch_products`), **`rewrite_candidates`** (`padded_dot.py:159`, `tile_rows.py`) and **`conditional_candidates`** (`finite_dot.py:107-141`, the FP8 ordered recurrence).
5. **`proof_obligations`**:
   - `dispatch_proof.dispatch_evidence` (`:8-86`) gives the laws (`prefix_bounds`, `panel_accumulation`, `capacity`, `bias_preload`, `relu_after_narrow`, `immutable_read`, `row_stack`, `batch_products`), their facts and their assumptions.
   - `readout_chain.readout_witness` (`:49-97`) encodes the matched scale literal into `CONFIG.store.rs2.accumulator_scale_bits`. It requires `decode(encode(...))` to round-trip (`:39-43`).

**Exit kinds.** An exit is a named `nums.readouts` path. Its arithmetic is in `contracts/numerics/readout.py` (`SCALED` at `:8`, `evaluate` at `:115-156`). An exit can be used only if `sw.readout_bindings[mapping]` binds it to ISA fields (validated at `readout.py:41-112`).

| Gemmini exit | Bound? | Arithmetic |
|---|---|---|
| `raw` | yes: control `MVOUT.source_read_full=1`, optional `bias_preload` `MVIN.destination_is_accumulator=1` | identity, i32 |
| `scaled` | yes: control `MVOUT.source_read_full=0`, `scale` field `CONFIG.store.rs2.accumulator_scale_bits`, `relu_after_narrow` `CONFIG.store.rs1.activation=1` | f32 convert, multiply, RNE, saturate to i8 |
| `shift_rne`, `requant_half_up` | **no** | Declared but unusable. The operator suite reports them as "Numerical exits without a hardware binding". |

**Where Lean and SMT come in.** `discover` only emits obligations. `testgen/capsules/proofs.py:program_proofs` (`:31-106`) turns them into three kinds of output:
- **Certificate source.** A `projected_certificate` concatenates `discovery/proofs/{MerlinEqSat,ReadoutChain,Dispatch,TileRows,FiniteDot,FiniteOperand}.lean` with specialized terms such as `ExactPrefix K 128 bits` (`dispatch_proof.py:95-98`) or `ReadoutChain.chainTotal <scale units> [...]` (`readout_chain.py:100-123`).
- **E-graph.** An xDSL `equivalence.graph` per program (`dispatch.mlir`, `readout-N.mlir`). For example, case-011's `readout-1.mlir` puts the source exit and the exit, with the scale read out of the encoded register word, in one `equivalence.class`.
- **SMT query.** `FiniteStep.smt2` covers floating designs.

`ProofStore` stores each certificate under its sha256 (`proofs.py:10-28`). Without `--lean-project` the status is `emitted`. With it, `certificate.check_certificate` runs `lake env lean` at lean-mlir `b8c4a771` (`certificate.py:11,80-104`) and admits only the `propext`, `Classical.choice` and `Quot.sound` axioms. **On this host every certificate is `emitted`.** Gemmini has 26 of 26 emitted. A bounded search (`find /scratch/grammy/blast -maxdepth 4 -type d -name LeanMLIR`) found no lean-mlir checkout, so kernel checking is unverified here. I did not try to build one.

### 1.4 Placement and dispatch search

- **`compiler/placement/__init__.py:place`** (`:115-211`). Runs `discover(..., regions_only=True)` per unit. Each site's menu is `host` plus that unit's regions rooted at the site.
  - The plan picks `prefer: largest|smallest`, per-site `{unit, variant}` and `shared_operands`. An off-menu choice raises `PlacementError`.
  - Only `regions` enter the menu. `conditional_candidates` (the Atlas FP8 tiles) are not placeable.
- **`compiler/pipeline/__init__.py:lower`** (`:231`) runs the fixed phases (intake, normalize, transform, cleanup, place, materialize, emit, check). `write` (`:358`) emits `interface.mlir`, `placement.json`, `lowering.json`, `plan.json` and `selected-plan.json`.
  - Materialize: `interface/materialize.py:outline` (`:153`). The commit epilogue is built at `:69`.
  - Check: an independent bit-exact interpreter, `verification/interface.py`.
- **Automatic dispatch search** (`placement.automatic` in the plan) runs these stages:
  1. `automatic.select` (`automatic.py:4-…`).
  2. `families.build_alternatives`, which builds **alternatives**: one row per legal cover of some sites.
  3. `selection.comparisons` (`selection.py:90-107`), which splits sites into **components**. A component is a set of sites coupled by overlapping alternatives. Its **options** are the exact covers, and `complete_for_candidates` records whether enumeration finished.
  4. `experiment.compare_choices` (`experiment.py:14-…`), which groups components into **representatives**. A representative has the same class digest.
  - Without a runner, `status = "awaiting_measurements"` (`experiment.py:38`), or `only_legal_cover` if there is nothing to compare. A pinned `selections` entry replays as `replayed` (`automatic.py:96-99`).
- **Notebook 04's int8 fixture.** 3 sites, giving 3 components with 2 options each (host or Gemmini `raw`). No fused variant exists because the fixture's epilogue form is not matched (see `docs/lowering.md:159`).

### 1.5 Testgen

| Entry | What it produces | Golden and independence |
|---|---|---|
| `merlin design generate SPEC --case NAME` (`cli.py:_generate` `:362-371`) → `testgen/matmul/generate.py:generate_matmul` (`:11-89`) | `program.mlir` (i8 `linalg.generic` with `extsi`, `muli`, `addi`) and `test.json` (inputs, expected, checks, `minimum_tile_storage`, source hashes) | `verification/design_reference.py:matmul` (`:8-33`) interprets the declared `mac`, `add` and `readout` records per `tile_k` panel (`ScalarEvaluator`, with no Python `eval`). `generate.py:56-60` refuses unless that equals the plain mathematical product. Bounds are checked first (`:37-38`). Inputs come from SHAKE256 (`:92-96`) or `random.Random(seed)`. |
| `testgen/matmul/cases.py:draw_cases` | Seeded hidden cases for graders. Each dimension is in {1, panel−1, panel+1, uniform}, and bound extremes are included. Public digests are excluded. | Same reference |
| `merlin design support` → `testgen/support/generate.py` | Registry screen of ATen binary schemas (`registry.py`), then **obligations** `(form, exit, expect_match, geometry)` (`_obligations`, `:174-212`), each probed through eager PyTorch, model2MLIR, `verification.reference` and `discover` (`_probe`) | The expected values are `design_reference.matmul` plus `readout.evaluate`, or NumPy for `floor` (`_expected`, `:52-77`). `expect_match` comes only from design facts (bindings, `retained_inputs`, capacity) and never from the observed candidates (docstring at `:175`). |
| `merlin design capsules SPEC --oot OOT` (`cli.py:_capsules` `:270-279`) → `testgen/capsules/generate.py:write_capsules` (`:189-225`) and `_build` (`:101-186`) | `OOT/tests/capsules/` (layout in the next table) | Every program folder is re-discovered at replay. `MERLIN_DESIGN_SPEC` enables the `discover()==candidates.json` assertion (`capsule_replay.py:39-45`). |

The capsule layout:
- **`index.json`.** Schema `merlin.oot.capsules.v1`. Fields: `design_sha256`, `programs[]` (`directory`, `origin.kind`, `program_sha256`, `proof_links`), `proofs{sha → file,status}`, `quantization_proof` and `finite_step`.
- **`quantization.json`.**
- **One folder per program**, holding `program.mlir`, `candidates.json`, `proof-index.json` (links of section, index, definition, proof sha and graph sha), graphs, and tensors or `program.pt2`.
- **`proofs/<sha>.lean`** and `FiniteStep.smt2`.
- **`test_capsules.py`**, a copy of `capsule_replay.py`.

The program kinds:
- `pytorch` operator obligations under `operators/tests/case-NNN`.
- `virtual_tile` under `tiles/<mapping>`, the row-packing experiment.
- `pytorch_convolution` (padded dot).
- `torchao` and `calibrated_exit` under `calibration/`.
- `torchao_float` under `floating/<mapping>` (Atlas).
- `supplied_ir` (`--program`), `workload` and `workload_section`.

Gemmini (smoke run) has 29 programs and 26 certificates.

**Independence of goldens, precisely.** The goldens are independent of the compiler: `merlin.verification` never imports `merlin.compiler` (`verification/__init__.py:3`). They are **not** independent of the spec. The integer golden *is* the declared scalar equations, cross-checked against exact math only on the concrete bounded inputs. The link from spec to hardware is the RTL facts cross-check (`design inspect --facts`), which is blocked on this host (no CIRCT/FIRRTL).

### 1.6 Notebook cell → code map

| NB | Cell | Action | Code path |
|---|---|---|---|
| 02 | 3 | `circt extract` (only if FIRRTL, `firtool` and `circt-opt` exist), else `MERLIN_GEMMINI_FACTS`. Then `design inspect --facts`. | `src/merlin/tools/circt`; `contracts/cli.py:_inspect` (`:337-359`) → `compiler/schedule/derive.py:from_design` (`:182`). **Blocked on a26.** |
| 02 | 6 | `design export`, then `design inspect` of the export | `cli.py:_export` → `authored.load_for_generation` (`:61`) → `io.write_design` (`:191`) |
| 02 | 8 | `oot new --design … --levels tile,isa --input merlin.prepared`; `oot check` | `scaffold.create` (`:91-186`) → `machine.machine_files`, `virtual.virtual_files`, `design_schemes`; `oot/repository/layout.py:check` (`:81`) |
| 02 | 11 | `design generate --case declared_workload`; NumPy `lhs@rhs`; pytest of generated `tests/machine` and `tests/tile` | `generate_matmul` → `design_reference.matmul`; `machine_check.check`; `tools/run_tile.py` (`contracts/dialects/tile_runner.py`) |
| 02 | 13 | `design capsules --oot starter --program reference/program.mlir` (frontend venv); pytest `tests/capsules` | `write_capsules` → `_build` → `support.generate_support`, `_tile_case`, `padding.capture_padded`, `_calibrated_programs`, `_program` → `discover` + `program_proofs`; replay: `capsule_replay.py` |
| 02 | 15 | `design family-profile` (if a ResNet bundle exists), `oot sims --check`, `agent study --plan`, `agent doctor`, disk check | `testgen/workload/families.py`; `oot/cli.py` sims (`:698`); `agent/study.py:load_study` (`:139`); `agent/doctor.py` |
| 04 | 4-5 | Write `readout-body.mlir`; splice it after `generate_matmul(design,"three_panels")` | `testgen/matmul/generate.py:11` |
| 04 | 6 | `discover` on the source and on a floor mutation; `place(prefer=smallest\|largest)`; `outline`+`stamp`; `verify_interface`; `reference.evaluate` vs NumPy | `discovery/__init__.py:14` → `contraction.py:218,92`, `readout_chain.py:49`; `placement/__init__.py:115`; `interface/materialize.py:153,208`; `interface/__init__.py:143`; `verification/reference.py:1033` |
| 04 | 9 | `lower(bundle, plan={automatic:{}}, check_level="each")`, `write`, replay from `selected-plan.json` | `pipeline/__init__.py:231,358`; `automatic.py:4`; `selection.py:90`; `experiment.py:14,38`; replay `automatic.py:96-99` |
| 04 | 12 | Optional paired measurement (`MERLIN_DISPATCH_OOT`) | `placement/experiment.py:DispatchRunner` (`:107`); `tests/fixtures/oot/measure_dispatch.py`. Skipped (no OOT). |

---

## 2. The first-example set on Gemmini

Gemmini has one mapping (`matmul`), so "a basic case per mapping" is one case. All five categories already exist as generated, passing instances. The spine is the operator obligation table in `gemmini-oot/tests/capsules/operators/support.json` (mirrored in `operators/README.md`). Its "expect region" column is the accept/reject predicate.

| # | Category | Instance (recommended first) | Command | Result (this run) |
|---|---|---|---|---|
| 1 | Basic, mapping `matmul` | App case `three_panels` (16×48×16: three full K panels); capsule `operators/tests/case-008` (tile 16×16×16, `aten._int_mm`, raw) | `merlin design generate examples/designs/gemmini/spec --case three_panels --out out/scratch/writeup-testgen/gen-three_panels` | `expected == lhs@rhs` (NumPy). `discover`: 1 region `raw` ops [3]; partitions `[[],[0]]`; panel bound 262144 < 2^19, sum bound 786432 < 2^31. case-008 replay passed. |
| 2 | Tail tile | App case `partial_tiles` (17×33×19: M tail 1, K tail 1, N tail 3); capsule `case-000` (tail 17×18×19), `case-005` (batched tail 2×17×18×19) | `merlin design generate … --case partial_tiles --out …/gen-partial_tiles`; `pytest tests/unit/contracts/test_derived.py::test_legal_partitions` | NumPy equal; region `raw`; partitions `[[],[0]]`; `sum_abs_bound` 540672. case-005 gives `raw` with `{batch: 2}`. Passed. |
| 3 | Numerical boundary | (a) Scaled-readout ties and saturation: `test_derived.py::test_readouts` (`:33-37`); scale 0.5 on {−259,−3,−1,1,3,255} → {−128,−2,0,0,2,127}. (b) K overflow edge: `test_equivalence.py:52-53` (`signed_dot_derivation` K=131071 ok, 131072 None). (c) Capsule `test_integer_quantizer_boundary[matmul-W8A8 …]` (`capsule_replay.py:76-91`): last safe K vs first overflowing K, for 49 grids. | `.venv/bin/python -m pytest -q -n 4 tests/unit/contracts/test_derived.py tests/unit/contracts/test_equivalence.py`; capsule replay (below) | 15 passed. Adding `test_quant_formats.py` and `test_quant_proof.py` gives 21 passed and 1 skipped (that test needs `MERLIN_LEAN`). The 49 grid-boundary capsule tests passed. |
| 4 | Fusion accepted | Notebook 04 cell 6: the uniform scale 0.5, RNE, saturate-to-i8 readout fused into `commit {epilogue=["scale"]}`. Capsule `case-011` (form `scaled`); also `case-020` (`relu_scaled`), `case-010` (bias preload), `case-022` (shared RHS, `retain: rhs`). | Notebook 04 (headless run already done); `pytest tests/unit/contracts/test_derived.py::test_fused_readout` | `readout-candidates.json`: regions `raw [3]`, `scaled [3,5] {scale: 0.5}`; partitions `[[],[0],[1]]`. Both covers give 256 exact i8 outputs vs NumPy `rint`. case-011: `scaled` ops [2,4,8,10,12,14]. Passed. |
| 5 | Fusion rejected | Notebook 04 cell 6 floor mutation (`readout-floor-refusal.json`). Capsule `case-012` (form `floor`, expect False). Also `case-013` (`live_raw`) and `case-021` (`shared_lhs`). | Same notebook and test; the script below | `case-012` refusal `{exit: scaled, code: unsupported_consumer, at: 10, body: [math.floor, linalg.yield]}`; only `raw` is offered. `case-013`: `observable_fanout`. `case-021`: no `retain` region and **no refusal record**. Obligations satisfied. |

Replay commands (all run, `-n 4`, from the checkout root; the model2MLIR path is the one set in the repo `.env`):

```sh
C=out/scratch/gemmini-prep-smoke/gemmini-oot/tests/capsules
ENV="PYTHONPATH=$PWD/src:/scratch/grammy/blast/model2MLIR-incremental-migration ATEN_CPU_CAPABILITY=default MERLIN_DESIGN_SPEC=$PWD/out/scratch/gemmini-prep-smoke/exported-spec"
env $ENV .venv/frontend/bin/python -m pytest -q -n 4 $C/test_capsules.py \
  -k "case-008 or case-000 or case-011 or case-012 or case-013 or case-021 or integer_quantizer_boundary"   # 55 passed
env $ENV .venv/frontend/bin/python -m pytest -q -n 4 $C/operators/tests/test_support.py                  # 39 passed (22 exports, 17 obligations)
.venv/bin/python out/scratch/writeup-testgen/replay_cases.py $C out/scratch/gemmini-prep-smoke/exported-spec \
  case-008 case-000 case-005 case-010 case-011 case-020 case-022 case-012 case-013 case-021             # discover()==candidates.json for all 10
```

`replay_cases.py` prints each case's regions, groups and refusal codes. Its output is the source of the codes quoted above.

### Why the accepted fusion (notebook 04, roundeven) is legal

Each condition below is checked by code. The derivation recorded in `readout-candidates.json` (`regions[1].derivation`) shows the values.

1. **Integer dot.** `signed_dot_derivation(matmul, K=48)` holds (`arithmetic.py:178-202`):
   - The declared `mac` (`previous + a*b`, wrapped to 20 bits), `add` (32 bits) and `readout` (identity) are proven equal to the canonical recurrence (`_dot_equations`, `:205-223`).
   - The panel bound is 16·128² = 262144 < 2^19, and the full bound is 48·128² = 786432 < 2^31 (`:191-196`). So the 20-bit wrap never fires.
2. **Binding exists.** `sw.readout_bindings.matmul.scaled` exists, its `nums.readouts.scaled.steps == SCALED`, and the output is 8 bits (`contraction.py:270-275`).
3. **Readout chain matched.** `_scaled_exit` (`contraction.py:92-161`) checks these in turn:
   - every intermediate tensor has exactly one use (`:100-102`);
   - each body uses only {`sitofp`, `roundeven`, `fptosi`, `mulf`, `maximumf`, `minimumf`, `maxsi`} with no `roundingmode` or `fastmath` (`:44-45,59-62`);
   - the chain ends in `fptosi … i8` (`:109`);
   - an RNE stage is present (`:137-138`);
   - the clamp interval normalizes to (−128, 127) (`:139-140`);
   - the multiplicand is `sitofp(acc)` times an f32 constant (`:141-145`);
   - the scale is finite, with |s|·2^31 < f32 max (`:147-148`);
   - the stage order is in `reachable_orders(−128,127)` (`:153-156`). All 6 orders of {round, lower, upper} are reachable. Capsules case-014..019 each test one order.
4. **Encoding round-trips.** `readout_witness` encodes 0.5 as the binary32 bits `0x3F000000` into `CONFIG.store.rs2.accumulator_scale_bits`, sets `MVOUT.source_read_full=0`, and requires decode∘encode to be the identity (`readout_chain.py:26-46`). The Lean term `ReadoutChain.chainTotal` covers all i32 inputs at that scale; it is emitted here, not kernel-checked.
5. **Interface semantics match.** `merlin_iface.commit` with `scale` is defined as `fptosi(min(max(roundeven(f32(acc)*scale),-128),127))` (`docs/lowering.md:84`; implemented independently in `verification/interface.py:30-40`). Gemmini's hardware readout is half-even: `policy.readout.acc_scale_rounding: half_even` (`nums.py:113`), and the bit-level `GemminiNumerics.narrow_readout` uses RNE (`nums.py:61-85`).

### Which predicate rejects the rejected one

- **Notebook 04 floor mutation and `case-012`.**
  - Mechanism: `math.floor` is not in the allowed unary set (`contraction.py:44`), so `_elementwise_term` returns `None` (`:80-81`). `_scaled_exit` then raises `_CutRefused("unsupported_consumer", consumer)` (`:104-106`), and `dispatch_candidates` records it with the generic's body ops (`:290-296`).
  - Outcome: the raw region is still offered, and the floor generic stays on the host as `host_under_current_rules` (`test_derived.py:115-120`). The code is `unsupported_consumer`, not `rounding_mismatch`. `rounding_mismatch` (`:125,138`) applies only when allowed ops form a non-RNE chain.
  - Semantic reason: the only scaled exit Gemmini binds is RNE, and floor ≠ RNE on ties. The golden for this case is `np.floor` (`support/generate.py:72-73`), which differs from the device exit on the seeded ties.
- **`case-013 live_raw`.** The i32 accumulator is also returned. `_scaled_exit` sees 2 uses and refuses with `observable_fanout` (`contraction.py:100-102`). Fusing would hide a live value.
- **`case-021 shared_lhs`.** `sw.mappings.matmul.retained_inputs == ['rhs']` (`sw.py:154`). `residency.shared_operand_regions` skips the `lhs` role without recording anything (`residency.py:55-59`). The rejection is silent: only the obligation's `expect_match=False` (`support/generate.py:204-210`) documents it. Discovery still offers a `batch_products` group for the same pair.
- **Other refusal codes** worth one look each:
  - explicit `roundingmode` on `sitofp`: no scaled region (`contraction.py:59-60`; `test_derived.py:106-110`);
  - `undeclared_relu` (`:284-287`);
  - `negative_scale_crosses_relu` (`:298-301`);
  - `unproved_bounded_signed_dot` (`:243-246`).
- **Discovery has no tail-specific rule.** Tail correctness lives in two places:
  - the reference's short final panel (`design_reference.py:26-30`);
  - the `ExactPrefix` bounds for K and min(K, tile_k) (`dispatch_proof.py:95-98`).
  
  M and N tails are not represented in discovery. Physical tiling is the OOT's job.

---

## 3. Atlas and MX-Gemmini

### 3.1 What the specs declare

| | Atlas (`examples/designs/atlas/spec/public`) | MX-Gemmini (`examples/designs/mx_gemmini/spec/public`) |
|---|---|---|
| Mappings | `mxu0_matmul` (reduction `fp8_bf16_systolic`) and `mxu1_matmul` (`anchored_dot`). Tile 32×32×32, `transpose_weights`, VMEM, 2 weight slots (`sw.py:24-45`). | `projection` (reduction `mx_fp8`). Tile 16×16×16; scratchpad `packed_byte`; accumulator BF16 with 64 results per row; stages are the native `LOOP_WS*` sequence (`sw.py:29-63`). |
| Element formats | Operand `fp8.e4m3.raw`; partial, acc and result `bf16.raw` (`nums.py:6-7`) | Operand `fp8.e4m3.raw`; also `e3m2` (fp6), `e2m1` (fp4), `bf16`, `fp32`; storage `packed_byte`, `scale_byte`; `lane_storage` u16 (`nums.py:7-13`) |
| Declared numerics | MXU0 `POLICY` (`nums.py:9-33`): `finite_binary_reference`, E4M3 exponent range [1,14], subnormal flush, product rounded to the accumulator format, RNE, index-sequential, per step, nonfinite forbidden. MXU1 `ANCHORED` (`nums.py:35-54`): model 47 per-K32 truncating alignment into a wrapping i32, BF16 RNE readout, previous BF16 as seed, power-of-two scales restored after the last readout, tail positive zero. | `policy` (`nums.py:28-163`) is mostly prose. It has `projection_formats` (fp8/fp6/fp4 codes), E8M0 scale per 32, `product: truncate to three fraction bits without exponent clamping`, `reduction: round both inputs to lane precision (RNE), then add exactly`, `tile_accumulation: scale tile sum, round to BF16, accumulate tiles in BF16`, and `lane_precision_by_mesh` (4, 8, 16, 32). There is no `model` key and no `functions`. |
| `unsupported` | MXU0: "FP8/BF16 matrix arithmetic is not implemented by the public integer reference" (`nums.py:58`). MXU1: "Uses the anchored instruction oracle supplied by the backend" (`:62`). | "MX block-scaled floating-point arithmetic and mixed lane precision are not implemented by the public integer reference" (`nums.py:26-27`) |
| `readout_bindings` | none | none |
| App cases | `declared_workload` mxu0 64×128×64, `input_bound: None` (`app.py:5-11`). `acceptance.kind: unresolved` (`:69`). Workloads: ResNet-50, TinyLlama, SmolVLA, attention, and `dot_relu_add_fanout` (qualification). | `query_projection` 64×512×512, `input_bound: None` (`app.py:10-15`). `acceptance: unresolved` (`:210`). Workloads: 4+ decoder LLMs. |

### 3.2 What runs today

All of these were measured.

| Step | Atlas | MX-Gemmini |
|---|---|---|
| `design export` / `oot new` / `oot check` | ok / ok (39 files) / ok, with only conversion warnings | ok / ok (32 files) / **error** `layout.py:196`. Cause: `virtual_tile_signatures(mx)` = `{}` because `reduction_policy('projection')` has no `model` (`virtual.py:94-104`), so `virtual_files` returns `{}` (`:126-127`). |
| Tile dialect | `mxu0_matmul` (32,32,32) f8E4M3FN→bf16 generated. `mxu1` excluded (`anchored_integer_dot`). | none |
| `design generate` (golden) | Refused at `testgen/matmul/generate.py:18-19` (`unsupported`). It would also be refused at `:20-21` (acceptance not `exact_integer`) and `:33-34` (`input_bound None`). | Refused at `generate.py:18-19`, with the same subsequent refusals. |
| `discover` | No regions, because there are no `readout_bindings` and the `dispatch_candidates` loop is over bindings (`contraction.py:237-239`). Even with bindings, `signed_dot_derivation` requires signed i8/i32/i32 (`arithmetic.py:185-188`), and readout validation requires signed-integer formats (`readout.py:47-51`). FP8 tiles appear only as `conditional_candidates` (`finite_dot.py:107-141`), which `place` ignores. | No regions and no conditional candidates (`floating_recipe` is None) |
| `design capsules` (this run; frontend venv, `--z3 /usr/bin/z3`, 12 s) | `out/scratch/writeup-testgen/atlas-oot/tests/capsules`: **2 programs, 5 certificates**. `tiles/mxu0_matmul` is the virtual-tile row packing (`tile-rows`). `floating/mxu0_matmul` is a 32×32×32 TorchAO FP8 capture with a conditional candidate carrying 3 requirements, a captured-words certificate, and `FiniteStep.smt2` **unsat** (Z3 4.8.12). Replay: 11 passed, 6 skipped (empty parameter sets). | `out/scratch/writeup-testgen/mx-oot/tests/capsules`: **0 programs, 0 certificates**, with exit 0 and no error. The quantization evidence has no grids and no floating recipe. |

### 3.3 Proposed five-case sets and what blocks each

**Atlas (start with MXU0; MXU1 needs an independent anchored reference first).**

| Category | Proposal | Exists? | Blocker (file:line) |
|---|---|---|---|
| Basic, MXU0 | `floating/mxu0_matmul` (one 32×32×32 E4M3→BF16 tile). The stored golden `result_bf16` comes from the TorchAO eager export. `floating.replay` (`testgen/quantization/floating.py:65-93`) requires four things to agree with it bit for bit: the interpreted model2MLIR program; the operand bytes re-derived independently with `ml_dtypes` (`:55-62`); and the generated virtual tile (`virtual.tile_product`, integer units of 2⁻¹⁸ with per-step RNE to 8 significant bits, `virtual.py:24-71`) run on those bytes. The fourth is a Lean certificate that recomputes every BF16 word (`discovery/finite_certificate.py:6-24`); it is emitted here, not kernel-checked. | **yes**, run, passes | none for generation. Machine execution is "unmeasured" (`report.json`). |
| Basic, MXU1 | One K32 anchored instruction, 32×32×32 with a BF16 seed | no | No Merlin-side executable for `ANCHORED` (`nums.py:62`). The oracle is backend-supplied (atlas-mlir). An independent reference would implement `nums.py:35-41` (cited source: npu-model b97b2f5 `rtl_math.ipt_row`). |
| Tail | 32×32×K with K ∉ {32}, or M or N < 32 | no | `finite_dot._match` unrolls exactly `recipe["tile_mnk"]` (`finite_dot.py:70,80-84`), so a non-tile shape is never matched. The floating capture builds exactly one tile (`floating.py:41`). MXU1 declares `tail: positive_zero` (`nums.py:53`); MXU0 declares no tail rule. |
| Numerical boundary | **Exists inside the floating capsule.** Inputs include ±0, the flush threshold and both neighbours, and saturation values 300 and −320 > 240 (`floating.py:38-52`). `FiniteStep.smt2` (Z3 unsat) covers every admissible E4M3 pair and finite BF16 accumulator, including signed zero. | yes | Lean certificates are only emitted here. |
| Fusion accept / reject | Accept: none possible today. Candidate pair: the declared `dot_relu_add_fanout` qualification workload (`app.py:48-68`). Its ReLU readout would be one region; its fanout to `sum` should refuse, analogous to Gemmini's `observable_fanout`. | no | There are no `readout_bindings`, and nothing matches float exits. `dot_relu_add_fanout` has no consumer in `src/` (grep). A float exit rule would need a new branch next to `contraction.py:270-275` and float-valued readouts in `contracts/numerics/readout.py:41-55`, which today accepts only `signed_integer`. |

**MX-Gemmini (FP8 projection first; fp6/fp4 later).**

| Category | Proposal | Exists in Merlin? | Ground truth available | Blocker |
|---|---|---|---|---|
| Basic | 16×32×16 FP8 E4M3 with unit E8M0 scales: one scale group, two 16-deep PE windows | no | `npu-exploration/rtl_exact/mxmesh/fp8.py:tiled_matmul_hwlike` (`:757-823`). I ran the per-tile `matmul_outer_quantized_hwlike` with the RTL `acc_schedule` on 16×16×16; it executes. The full `tiled_matmul_hwlike` also needs `qtorch` for scale quantization (`fp8.py:584`), which is not installed in the frontend venv. The main venv has no torch. | No executable semantics in `nums.py`. The tile dialect needs a third branch in `virtual_tile_signatures` (`virtual.py:89-121`). The golden is refused at `generate.py:18-19`. |
| Tail | K = 48 (a scale-group tail of 16) or M/N = 17 | no | In the extracted model a short K tile equals zero-padding to 16, **bitwise** (`float32` viewed as `int32`): 0 differing elements over 100 random tiles (K ∈ {1,5,9,12,15}; no −0 results occurred). This is sampled evidence, not a proof. It is consistent with the lane schedule being non-decreasing in precision. | npu-exploration **refuses** tails: K % 32, M % 16 and N % 16 (`kernels/spec.py:233-239`; backend `mxgemm_emit.py:459-470`). The lead has to decide whether Merlin's MX contract admits tails at all. |
| Numerical boundary | (a) Lane-precision change points: lanes 0-7 are (e4,m4), lanes 8-9 are (4,5), lanes 10-14 are (4,6) and lane 15 is (8,7). Make a K=16 tile whose partial sums cross a lane-8 rounding tie. (b) E8M0 scale codes 0, 254 and 255 (`nums.py:62-70`). (c) Product truncation without exponent clamp. | no | Rules (b) and (c) match `rtl_exact/mxgemmini_rtl.json` `semantics` (product truncate; quantize both addends RNE then exact add; BF16 across tiles). | Same as above |
| Fusion accept | Two chained projections whose intermediate stays on device through the requantizer (FP8 codes plus E8M0 per 32 columns) | no | npu `is_chain` (`kernels/spec.py:141-147`); mx-gemmini-mlir `connected_fp8_model.py:model_c2`, which uses the SHA-pinned `fp8_matmul_model.py` (`:15-31,54`) | There is no requant exit in `nums.readouts` and no `readout_bindings`, so discovery has nothing to match. |
| Fusion reject | (i) Bias or activation folded into the commit. (ii) A chain whose intermediate N % 32 ≠ 0. | no | npu refuses (i) by name: "bias needs a COMMIT epilogue, unsupported on this datapath" (`kernels/spec.py:266-273`). It refuses (ii) at `:243-245` and `mxgemm_emit.py:477-479`. | Same |

**Mechanical parts (the lead's "last 2").**
- **RTL facts.** `merlin circt extract` needs elaborated FIRRTL and CIRCT. Neither is on a26, and the cached facts use a pre-refactor schema.
- **OOT template.** For Atlas it is already mechanical. For MX it is mechanical for the ISA level only. Run: `oot new --target mx_gemmini --flavor xdsl --levels isa --design <exported-spec>` writes 30 files (42 instructions → 45 ops), `oot check` says `ok` (with warnings about the single level and the conversion stub), and the generated `tests/machine` gives 1 passed (`out/scratch/writeup-testgen/mx-oot-isa`). A tile level needs a new semantic branch, which is not mechanical until `nums.py` carries an executable MX reduction.

---

## 4. npu-exploration (ucb-bar/npu-exploration `83cb8de`, read-only)

**What it is.** A design-space-exploration flow for MxGemmini (README: "actively on development using MxGemmini"). `npu.py --hw <hardware json> --model file.py:Module` runs four steps:
- quantize (`models/mxquant`, the bit-exact model on `mxq`);
- compile (`kernels/trace.py` → `compiler/lower.py` → C emitters → bare-metal ELF);
- evaluate (Spike, bit-for-bit against quantize; `grade/pipeline.py`);
- cost (PPA and perf models, needing the MxGemmini-workspace).

**Relation to Merlin and mx-gemmini-mlir.**
- **Merlin.** `merlin/` is an uninitialized submodule (`ccafdb52`). `compile.md:56` says "`npu.py` does not load merlin". `lower.py` reproduces the command buffers Merlin's parser produced (`tests/oracle/command_buffers.json`). Its backend is also a Merlin OOT target (`mx_gemmini_rocket`) under the *old* OOT interface.
- **mx-gemmini-mlir** (handwritten-implementation) uses npu-exploration as an external checkout for its source-kernel regressions (`NICOLAS_NPU_ROOT`, README `:82-87`). For its FP8 oracle it loads `fp8_matmul_model.py` pinned by SHA (`mx_gemmini_support/connected_fp8_model.py:15-31`).

**Parts useful as hardware ground truth for independent MX goldens.**

| Part | What it gives | Evidence level |
|---|---|---|
| `rtl_exact/mxmesh/fp8.py`, `fp4.py` | The hardware team's mesh model: `tiled_matmul_hwlike`, `mx_product_quantize_trunc`, `fp_quantize_rne`, `fp_add_exact` and `matrix_mx_requantize`. Extracted verbatim by `rtl_exact/extract_model.py` and kept in step by `tests/selftest_extracted.py`, which needs the upstream gemmini tree. Only `torch` is needed for tiles; `qtorch` is needed for scales. | `mxgemmini_rtl.json` `verified.against`: Spike libgemmini on a TinyLlama MLP, 65536/65536 identical. **Not an RTL run.** `sim/README.md:14`: "The compiler path (`npu.py`) has **not** run on RTL". Hand-written kernels and ISA tests run on VCS. |
| `rtl_exact/mxgemmini_rtl{,_dim4,_dim8,_dim32}.json` | Per-lane accumulator `[exp, man]` schedule, product format, block 32, and the three rules (truncate product; quantize both addends RNE then exact add; BF16 cross-tile) | **Checked:** each `acc_schedule` equals Merlin's MX `nums.policy.lane_precision_by_mesh[dim]` for dims 4, 8, 16 and 32. The spec's prose `product`, `reduction` and `tile_accumulation` say the same three rules. |
| `kernels/spec.py:validate` and `is_chain`; `mxgemm_emit.py:_validate` | The legality the working MX compiler path enforces: tile multiples, K % 32, a chain needs N % 32, BF16 output needs N % `BF16_PER_WORD`, and the scratchpad bound | Source-level legality; these are the MX accept/reject predicates in §3.3 |
| `tests/oracle/*` (`mxquant_bits.json`, `fixture_llama_mlp.npz`, `block_fixture.npz`) | Frozen bit fixtures | Fixtures for npu's own self-tests; not re-run here |

**What it answers for the lead's questions.**
- **MX semantics.** A concrete, executable reference already exists. It is consistent with Merlin's MX spec (checked above).
- **Tails.** Today's working compiler path refuses them.
- **Fusion.** The accepted form is the requant chain. Bias and activation epilogues are refused.

Things I could not settle by reading or running:
- Whether `rtl_exact/mxmesh/fp8.py` is byte-identical to the `fp8_matmul_model.py` that mx-gemmini-mlir pins (sha `0750e78e…`). The upstream file is not on this host.
- Whether the MX RTL honours `loop_ws`'s `ex_accumulate` bit. `sim/README.md` flags this as unverified.

---

## 5. Glossary

| Term | Meaning (one line) | Defined in |
|---|---|---|
| design / `design_sha256` | The five views as one validated record. The sha covers all resolved views and config; every artifact pins it. | `contracts/model.py` (`Design`), `contracts/io.py` |
| compiler views / export | The flat, data-only snapshot of a design (`config/isa/nums/sw/app.py` + `sources.json`) | `contracts/io.py:write_design`, `cli.py:_export` |
| mapping | A named way to run one operation on the unit: tile, reduction, storage, stages, retained inputs | `sw.mappings` (Gemmini `sw.py:149-161`) |
| reduction | The arithmetic contract of a mapping: formats, `mac`/`add`/`readout` functions, `unsupported`, optional `policy` | `nums.reductions`; `contracts/numerics/arithmetic.py` |
| readout / exit | A named accumulator→output path (`raw`, `scaled`, …) with typed steps. A region's `exit` names the one it uses. | `nums.readouts`; `contracts/numerics/readout.py` |
| readout binding | The ISA fields that select or configure an exit on the hardware (`control`, `scale`, `bias_preload`, `relu_after_narrow`) | `sw.readout_bindings`; validated at `readout.py:56-112` |
| compiler_use | Per-instruction `forbidden`/`allowed` policy for compilers; carried into `machine.json` | `contracts/isa/policy.py`, `docs/design-format.md:13` |
| virtual tile | A tile-dialect op with executable semantics derived from the numerics (i8→i32 or FP8→BF16) | `contracts/dialects/virtual.py` |
| region | A directly dispatchable set of source ops on one mapping and exit, with parameters and derivation | `compiler/discovery/contraction.py:309-328` |
| partition | A set of disjoint regions run on device together. `[]` means all host. | `contraction.py:337-366` |
| refusal | A recorded reason a candidate exit was not matched (`code`, `at`, `body`) | `contraction.py:243-301` |
| grouped products | `row_stack` (same RHS, concatenated LHS) and `batch_products` (independent equal-shape products) | `discovery/residency.py:79-…` |
| residency | `resident` (bundle-stored operands, invariant across calls), `resident_results`, and retained-operand pairs (`retain: rhs`) | `docs/lowering.md:82`; `discovery/residency.py` |
| rewrite / conditional candidate | Guarded rewrites (`padded-dot`, `tile-rows`); `ordered-finite-dot` FP8 tiles valid under listed requirements | `padded_dot.py`, `tile_rows.py`, `finite_dot.py` |
| finite operand / finite dot | Recognition of the bounded E4M3FN conversion of each operand / of the per-step FP8→BF16 recurrence | `discovery/finite_operand.py`, `discovery/finite_dot.py` |
| proof obligation | The laws, facts and assumptions per region and partition, plus readout witnesses, emitted by `discover` | `discovery/dispatch_proof.py:8-86`, `readout_chain.py:49-97` |
| certificate | Content-addressed Lean (or SMT) source for an obligation; status `emitted` or `kernel_checked` | `discovery/certificate.py`, `testgen/capsules/proofs.py` |
| capsule | A replayable test program folder in an OOT's `tests/capsules/` (IR, candidates, proof links, tensors), indexed by `index.json` | `testgen/capsules/generate.py`, `capsule_replay.py` |
| obligation (support) | `(form, exit, expect_match, geometry)`; expected outcome derived from design facts, then probed through PyTorch → MLIR → discover | `testgen/support/generate.py:174-212,330-339` |
| grid (WxAy) | A logical integer quantizer grid admitted by operand, partial and accumulator widths; carries `max_reduction_k` | `contracts/numerics/formats.py:_grids` |
| panel | (1) A reduction panel: a `tile_k` chunk accumulated in the partial-sum width, then added at 32 bits. (2) A workload panel: a bounded FP product cut from a captured phase's live operands. | (1) `verification/design_reference.py:26-30`; (2) `testgen/workload/panel.py` |
| family profile | Counts of test-template geometries (conv, fc, pool, residual, block) witnessed in app workload captures | `testgen/workload/families.py` |
| merlin_iface | Generic-MLIR, whole-program interface: `dispatch`, `matmul`, `commit`, `yield`; host ops inline | `docs/lowering.md:58-87`; `compiler/interface/__init__.py:143` |
| commit / epilogue | `merlin_iface.commit`: the accumulator leaving the unit. `epilogue` ⊂ [`relu`, `scale`] in order; `scale` = RNE, saturate to i8. | `docs/lowering.md:84`; `interface/materialize.py:69`; `verification/interface.py:30` |
| plan (`merlin.plan`) | Data choosing transforms and choices among legal placements; off-menu choices are refused | `compiler/pipeline/__init__.py:102`; `placement/__init__.py:_validate` |
| cover / component / representative | A cover is a set of alternatives covering a component's sites exactly. A component is a set of sites coupled by alternatives. A representative is one occurrence per class, chosen to measure. | `placement/selection.py`, `placement/experiment.py:14-45` |
| awaiting_measurements | Dispatch-search status when comparisons exist but no runner measured them | `placement/experiment.py:38` |
| OOT | An out-of-tree target compiler repository in the `merlin.oot` layout (`merlin-oot.json`, dialects, conversions, global-opt, tests) | `oot/repository/manifest.py`, `scaffold.py` |
| study | Many agent runs of one task differing only in the grant (arms × repeats) | `agent/study.py` |
| doctor | A preflight that runs the real mechanisms (sandbox, broker, graders, tool inputs) before spending tokens | `agent/doctor.py` |
| RTL facts | CIRCT-extracted decode tables, fields, memories and arrays, with source citations; cross-checked by `design inspect --facts` | `src/merlin/tools/circt`; `compiler/schedule/derive.py:182` |

### Read first

1. `src/merlin/compiler/discovery/contraction.py` (all of it; ~390 lines), then `arithmetic.py:178-223` and `readout.py`.
2. `examples/designs/gemmini/spec/{nums,sw,app}.py`.
3. `src/merlin/testgen/support/generate.py:25-77,174-339`, together with `out/scratch/gemmini-prep-smoke/gemmini-oot/tests/capsules/operators/README.md`.
4. `src/merlin/testgen/capsules/{generate,proofs,capsule_replay}.py` and `docs/derivation-capsules.md`.
5. `src/merlin/contracts/dialects/virtual.py:89-121`, which is the extension point for MX tile semantics.
6. `npu-exploration/rtl_exact/mxgemmini_rtl.json` and `rtl_exact/mxmesh/fp8.py:690-823`.
