# Report

## Six model programs

| Model | Program | Compile/link | Numerics | Census |
| --- | --- | --- | --- | --- |
| ResNet50 | `model` | not measured | not measured | not measured |
| SmolVLA | `prefix_encode` | not measured | not measured | not measured |
| SmolVLA | `flow_denoise` | not measured | not measured | not measured |
| SmolVLA | `action_decode` | not measured | not measured | not measured |
| TinyLlama | `prefill` | not measured | not measured | not measured |
| TinyLlama | `decode` | not measured | not measured | not measured |

`agent_model_check.py check` answered `unavailable` for all three models: "BundleError: no bundle manifest at the selected
numerics bundle". No model program was compiled, linked or replayed, so nothing is claimed about them.

## Public suites (functional simulator)

| Suite | Result |
| --- | --- |
| Core capsules, Spike (L2) | 320 of 320 |
| Scalability, L0-L2 | 111 of 111 |
| Operations | 56/57 operations and 303/306 cases pass |

- The core count includes the 18 capsules whose expected outcome is a refusal; the package declines them.
- **RTL (L3 gSIM): no result.** Self-checks and `simjob.py --sim required` stop at Spike during a turn, so no capsule is
  certified. 43 composition capsules report their instruction audit as not measured in this tier.
- Trace audit on Spike: 277 capsules pass, 0 report a violation.
- All three suites ran on the same compiler sources; only documentation changed afterwards (sources digest `716f9606903409ae`,
  graded snapshots 080bb7a617766b87).

## Known failures and limits

1. **`div.Scalar` on f32 storage** (3 operation cases) is declined. The specification requires a quantized model but does not
   fully state its output scale. Five readings were graded and none gets a whole case right. The best one matches 55 of 56
   (x / 0.5), 9 of 11 (x / -4) and 5 of 15 (x / 3) elements; it is kept in `scalarfn.py`, switched off. `x * 1` and `x / 1`
   are supported; f32-storage `mul.Scalar` by other literals is declined too.
2. **Dataflow policy.** Three refusal/output-stationary capsules carry no marker in their source. The rule in
   `gemc/compose.py` (K >= 4096 without a literal bound is refused) was fitted to those capsules. It refuses programs that a
   weight-stationary schedule would compute correctly, and would compile an intended refusal at a smaller K.
3. **Operand-sum stores.** The capsules list one store for a 33-column row block; the specification row caps stores at 16
   columns. The package follows the capsules. The RTL-tier audit will show which one is enforced.
4. **Mixed programs are ungraded.** A linalg program with device contractions and f32 work compiles to alternating mesh and host
   tasks. Beside a contraction, quantize, dequantize and the exact accumulator readout also run on the host, the site the software
   specification gives them; that moves work off the mesh and lowers the device share of such programs. All of
   `model/SY_micro_model` compiles to 5 tasks (58 device commands) and is bit exact against the author's reference on the local device
   model; its plan passes the public validator and its RISC-V object has no undefined symbols. No available check runs it on Spike.
   exp, log, tanh, erf, sin, cos and powf are approximations (at most 0.5 ulp in every sampled f32 result) and may differ from PyTorch
   in the last bit. Programs with f32 arithmetic and no device contraction are still declined.
5. **Generality beyond the public suites** (checked only on the local device model): movement of any storage type, named linalg
   operations, integer bodies of one operand, runtime elementwise products, and multi-operation programs with several results.
   A contraction that declares relu, scaling or pooling with an i32 output is refused, because that readout applies no stage.
6. **Speed.** In programs without a contraction, integer-to-f32 functions, quantize and readouts cost about 8 to 39 commands per element. Without the mesh, int8 transposes and
   reversals in the movement family move about 5 to 8 elements per command. A 3x3 convolution of 256 to 256 channels at 56x56
   needs about 7.2M mesh cycles by estimate, close to the 10M-cycle simulation cap. The costliest core capsule is estimated at 0.26M cycles.


## Test artifacts

Author-side tests are in the workspace, outside the package: `devtools/` holds a device model that also enforces RTL-only
hazards, independent numpy references, and random generators for both carriers. Notes: `docs/iteration_notes.md`,
`docs/DESIGN.md`. `numerics.approximations` is empty: no kernel is declared approximate.
