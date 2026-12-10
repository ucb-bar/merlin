# T4: Fusion and dispatch candidates for MX (and Atlas)

**Goal:** for each workload, Merlin lists every legal fusion and dispatch choice on MX-Gemmini and Atlas, and says why each site it doesn't offload stays on the host. Today discovery keeps every MX and Atlas site on the host and records no reason.

## Findings to fix (from `../first-session/findings/MERLIN-structural.md`)

**S1 (measured at `4eccd533a`): discovery drops contraction sites without recording why, and still reports itself complete.**
- Evidence: `merlin design candidates <views> ../first-session/findings/evidence/float_and_int_matmul.mlir`. The program has one f32 `linalg.matmul` and one i8×i8→i32 `linalg.generic`.

| Design | Regions | Refusals | `complete_for_rules` |
|---|---|---|---|
| Gemmini (control) | 1 | 1 (`unsupported_consumer`) | true |
| MX-Gemmini | 0 | 0 | true |
| Atlas | 0 | 0 | true |

- Causes:
    - `dispatch_candidates` skips any op without an integer derivation with a bare `continue` (`src/merlin/compiler/discovery/contraction.py:223-225`).
    - Regions come only from `design.software["readout_bindings"]` (`:237-238`), and neither MX nor Atlas declares any.
    - Placement takes alternatives only from `found["regions"]` (`compiler/placement/__init__.py:142-145`).
- Fix:
    - record a refusal (for example `float_contraction_unsupported`, and `no_readout_binding` when a mapping has no binding);
    - don't report `complete_for_rules: true` while sites are unaccounted for.
    - This needs no policy decision; it is a good first PR.

**S2 (source-read): Atlas's conditional float candidates never reach placement.**
- `finite_dot_candidates` emits `"status": "conditional"` candidates with explicit hypotheses, and `discover` attaches them as `report["conditional_candidates"]` (`discovery/__init__.py:30`).
- Only capsules, proofs, replay and the host-phase census read them; placement does not.
- Fix: let placement accept a conditional candidate once every one of its requirements is discharged, and refuse with the open hypothesis otherwise.

## The policy question (lead)

MX device arithmetic (block-scaled FP8/FP6/FP4 with lane rounding) cannot be written as the source program. Putting an f32 matmul on the device therefore means accepting different numbers by design. `../first-session/DECISIONS-20261209.md` §5 lays out three options:
1. Record refusal reasons (S1). Small; no policy needed.
2. Exact conditional candidates (S2, Atlas), accepted once their stated conditions are proved. Keeps exact equality with the source.
3. Contract-level substitution for MX: an explicit opt-in naming the format per site, a golden per region (from T1), and acceptance at model level against `quality_bound`. That bound is still `Unresolved` in the spec (P7).

Do 1 and 2. Don't implement 3 until the lead answers (README §6).

## Also look at

- Line numbers above are from `4eccd533a`. `c15f18b4c` changed `dispatch_proof.py` by 2 lines, so recheck before editing.
- Merlin has `merlin design dispatch`, `merlin design candidates` and `merlin design eqsat` ("derive and check equivalent readout or tile programs"). `eqsat` already existed at `33f223214`.
    - None has been tried on MX.
    - The lead suggested looking at e-graphs. Report what `eqsat` can derive for an MX projection plus its readout before proposing anything new.
- The lead wants one fusion to accept and one to reject per target. On Gemmini, the rejected example is notebook 04's floor mutation, refused because `math.floor` is not in the allowed set (`contraction.py:44` at `33f223214`). MX has no such pair while nothing reaches the device.

## Done when

- S1: MX and Atlas report a refusal with a code for each site they skip; the Gemmini control is unchanged; a unit test uses `float_and_int_matmul.mlir`.
- S2: an Atlas MXU0 conditional candidate reaches placement when its hypotheses are discharged, with a test.
- A short note says what `design eqsat` derives on an MX program.
