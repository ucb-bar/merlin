# T6: Merlin consistency checks: RTL facts (S6), configuration agreement (S3), spec-to-view numerics (S4)

**Goal:** fix three Merlin-core checks that pass without checking anything, or blame the wrong thing. All three are in `../first-session/findings/MERLIN-structural.md`. Line numbers are from `4eccd533a`.

## S6: the hardware-facts check never compares the MX mesh, and blames the VPU when one exists (measured)

- `_arrays` keeps only compute facts with a **2-D** shape (`src/merlin/contracts/hardware/facts.py:308-310`).
- MX's mesh is extracted as a 4-D fact: `compute.Multiplier2x2.Gemmini.ex_controller.mesh.mesh`, shape [16, 16, 2, 2]. See `../first-session/findings/evidence/compute-facts-vpu-vs-novpu.txt`.
- `_mappings` compares the stationary block only `if arrays` (`facts.py:349`). Two outcomes:
    - **No-VPU build** (the spec's pinned config): no 2-D arrays, so nothing is compared and the check passes vacuously.
    - **VPU build** (`MxGemminiRocketConfig` at gemmini `28009625`): the only 2-D fact is `MulFullRawFN` [2, 8]. The check raises `FactDisagreement: … stationary block is 16x16 … but the RTL compute arrays are [(2, 8)]`.
- At `4eccd533a`, 2 of 6 MX facts tests fail on the VPU build:
    - `test_designs.py:104` unpacks exactly one compute fact;
    - the inventory test in `test_machine_facts.py` hits the disagreement.
    - Log: `../first-session/findings/evidence/pytest-gemmini-mx-4eccd533.log`.
- Fix:
    - choose the mapping's array by role: the fact on the execute controller's mesh path, or the one whose leading two dimensions equal the stationary block;
    - accept rows × columns × the PE's internal multiplier shape;
    - make the test select the mesh fact by id.
    - Keep it backend-agnostic: no MX-specific branch in core code.
- Testing without hardware: build a unit-test fixture from the fact shapes in the evidence file. Regenerating real facts needs:
    - Chipyard 1.14.0 and CIRCT firtool 1.75.0;
    - an sbt change, because the MX generator doesn't build as documented (R7; the first session's build diff was `rtl-facts/logs/chipyard-mx-build.sbt.diff` on the lab VM);
    - the configs `MxGemminiRocketConfig` (with VPU) and `MxNoVpuGemminiRocketConfig`.

## S3: MX's configuration agreement is stale, and nothing reads it (measured)

| Design | `provenance/sources.json` `configuration_agreement.design_sha256` | `merlin design inspect` `design_sha256` at `4eccd533a` |
|---|---|---|
| Gemmini | `42b66787…` | `42b66787…` |
| Atlas | `9fdd1188…` | `9fdd1188…` |
| MX-Gemmini | `17aeabea…` | `9fb4f18a…` |

`2feb2fea4` regenerated MX's public views but not this block. No code or test reads `configuration_agreement`. Fix: check the recorded hash against the live design in `design inspect` or a unit test, then regenerate MX's agreement.

## S4: the spec-to-view check never compares the numerical policy (source-read)

- `sources.json` records `"numerical_policy": false` under `configuration_agreement.checked` for all three designs.
- MX's `check_views` compares only `fp4_rounding`, `fp6_lut_assignment`, `input_scale_direction` and `output_scale_direction` (`examples/designs/mx_gemmini/provenance/specir.py:101-103`).
- The binding copies `product`, `reduction`, `tile_accumulation`, `kernel_comparison` and `quality_metric` from the authored spec (`src/merlin/contracts/specir/mx_gemmini.py:31-33`). Nothing compares them with the structured policy or with Merlin's reference. That is how the prose and the reference came to disagree (P1, P2).
- Fix: include the numerical policy in `check_views`, at least for fields a structured policy entry also states.

## Done when

- The MX facts tests pass on both the VPU and the no-VPU fixtures, and the mesh is actually compared on both.
- A test fails when a recorded configuration agreement doesn't match the live design.
- `check_views` compares the numerical policy.
