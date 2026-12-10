# T8: MX and Atlas spec text and pins (P1–P7)

**Goal:** the design specs say what the hardware does, and pin the hardware Merlin's own references model. Full findings: `../first-session/findings/MERLIN-spec-isa.md`. Line numbers are from `4eccd533a`.

**Who decides:** most of these need the spec author. The authored spec is `examples/designs/<target>/spec/*.py`, and the public views in `spec/public/` are generated from it (`merlin design export --specir-source` takes the trusted SpecIR checkout). **Never hand-edit `spec/public/`:** it changes the design hash every generated artifact binds to. An agent can draft the authored-spec change, regenerate the views, and show the diff for approval.

| ID | Finding | Proposed fix | Depends on |
|---|---|---|---|
| P1 | MX reduction text says "round both inputs to lane precision (nearest even), then add exactly" (authored `spec/nums.py:217`). The RTL, Spike and Merlin's `mx_block.py:157-158` all round the sum at its own lane. The two readings differ on 22,903 of 32,768 `query_projection` outputs. | "round the incoming sum and the product to this lane's precision (nearest even), add, and round the sum to this lane's precision"; optionally a structured `lane_sum_rounding: own_lane` | none |
| P2 | FP8 product rule: "saturate at magnitude 448". The FP6 entry in the same file says "saturate to 448 at magnitude 256". | Decide after T7's recheck against MxGen `0fe52bc6`. With #4 merged, the FP8 text may now be right and the FP6 text wrong | T7 |
| P3 | Hardware pin is gemmini `573c801c` / MxGen `646707ec`. Merlin's reference models the tip (E4M3 `0x79`–`0x7E` finite; block-scale edges). Merlin's MX simulator (`sims/cycle-accurate.json`) is built from the pin. | Re-pin to a gemmini commit with the MxGen fix (T7), rebuild the simulator. Re-pinning brings the VPU into `MxGemminiRocketConfig` (S6, P5) | T7 |
| P4 | ISA declares functs 36–39 (`LOOP_WS_CONFIG_KMIX`, `KMASK`, `MX_SCALE_FMT`, `KMIX_A`). The host-ABI pin gemmini-rocc-tests `8fd7183c` lacks them; its `gemmini_params_*.h` headers were later deleted. | Re-pin `host_abi` to `a8e1f335`, take parameters from libgemmini's YAML, and reword `MX_READ_SMEM`'s requirement (public `isa.py:941`) | none |
| P5 | `VPU_EXEC` (funct 33) declared available, but the pinned config has no VPU. On such builds the command hangs (R3). No Merlin code emits it. | Mark it as requiring `has_vpu`, or disable it at the current pin | P3 |
| P6 | Atlas MXU0 exponent 15: `MXU0_RAW_OPERAND_EXPONENT_RANGE = (1, 14)` (`atlas/spec/nums.py:25`), but `mxu0_domain` in the same file admits exponent 15 except `0x7F`. The default RTL PE (`CustomFMA`/`E4M3Mul`) multiplies `0x78`–`0x7E` as 256–448 and `0x7F` as ±480. `[1, 14]` is also hard-coded in `contracts/dialects/virtual.py:252` and `compiler/discovery/finite_operand.py:58`, `:133`. | Decide which PE the spec describes. For the default, use `(1, 15)` minus `0x7F`/`0xFF`, and make the three checks read the policy. Never type operands that may hold `0x7F` as `f8E4M3FN` | Atlas spec author (T10) |
| P7 | MX `quality_bound` is `Unresolved("perplexity_ratio", …)` (`spec/nums.py:222`). | Needs an owner and a value: checkpoint, corpus, token policy, acceptance bound | Lead; blocks T4 option 3 |

Resolved upstream in `4eccd533a`, for reference:
- The product now states a 2^-16 floor.
- `input_domain`, `scale_domain` and `output_domain` exclude E8M0 255, non-normal combined scales, lane overflow and signed-zero questions.
- The structured policy replaces the earlier `LANE_MODEL` idea.

## Done when

Each P item has either a merged authored-spec change with regenerated views and hashes, or a recorded decision not to change it.
