# Lowering: from a model2MLIR bundle to `merlin_iface`

`merlin lower` takes a captured bundle and the design descriptions of the units a target has. It produces, per program, the placed and target-agnostic program a target compiler receives: `merlin_iface`. Everything up to that point belongs to Merlin. What happens after it belongs to the out-of-tree repository (`docs/oot-repository-format.md`).

```sh
merlin lower BUNDLE --design examples/designs/gemmini/spec [--design OTHER] [--plan plan.json] --out DIR \
             [--check final|each|none] [--stages]
```

In Python: `merlin.api.lower(bundle, [load_design(spec)], plan)`, or `merlin.compiler.pipeline.lower` and `write`.

## Phases, and who decides what

The phases always run, in this order. A plan cannot add a phase, skip one, or reorder them.

| Phase | Does | Decided by | Code |
| --- | --- | --- | --- |
| intake | admit and prepare the bundle (rules C01-C19, quant_ext lowering) | Merlin | `compiler/frontend` |
| normalize | exact cleanup every program receives | Merlin | `compiler/normalize` |
| transform | exact library passes | **plan**: which ones, in what order, with what options | `compiler/pipeline.TRANSFORMS` |
| cleanup | unread values and duplicate work the transforms left behind | Merlin | `compiler/normalize` |
| place | legal alternatives for each contraction site, on each unit | Merlin decides legality; **the plan** chooses among the legal alternatives | `compiler/placement` |
| materialize | each placed region becomes a `dispatch`; residency intent is recorded | Merlin | `compiler/interface/materialize.py` |
| emit | the interface rules | Merlin | `compiler/interface.verify` |
| check | the independent interpreter must match the prepared program bit for bit | Merlin | `compiler/pipeline.check`, `verification/interface.py` |

The split follows one rule. **Anything that decides what the program computes, or what a unit can run exactly, is fixed. Choices that only trade cost among exact alternatives are open to a plan.**

- **Numerics** (quantization scope, scales, integer approximations) are decided by model2MLIR from a recipe. Merlin admits or refuses them.
- **Normalization and cleanup** change no value, and no target would decline them, so they always run.
- **Legality** of a region on a unit comes from the unit's design description, through shared discovery (`merlin.compiler.discovery.discover`): its mappings, numerics and readout bindings. An agent that could declare a region legal could make the program compute something else.
- **Boundaries** are mechanical once placement is fixed. Their correctness is the outlining rules below, not a choice.
- **Selectable:** which exact transforms run, and their order and options; which legal alternative each site takes (host, a unit, which fused variant); the unit preference order; and whether two products that share an operand become one dispatch. These depend on a target's costs, which an agent experiment measures. The host is always legal.

Fusion lives in two places. Fusion that never changes a value and that every target wants (pointwise chains, CSE through provenance) is normalization. A unit's fusion candidates (absorbing a bias preload, a rectifier and a scaled exit into the contraction's readout, or two products sharing a retained operand) are the alternatives legality offers at each site. The plan picks among them.

## The plan (`merlin.plan`)

A plan is data that an agent experiment or a person writes:

```json
{"schema": "merlin.plan",
 "transforms": [{"pass": "layout.propagate", "options": {"pointwise_only": true}},
                {"pass": "layout.islands"}],
 "placement": {"units": ["gemmini"], "prefer": "largest", "shared_operands": false,
               "sites": {"matmul_7": "host", "matmul_9": {"unit": "gemmini", "variant": 0}}},
 "why": "free text, recorded"}
```

- `transforms` lists passes in execution order. Both `layout.propagate` and `layout.islands` accept a positive integer `maximum_added_operations`. Merlin validates the plan before lowering and verifies the module after each transform. With `--check each`, it also compares each result with the prepared program.
- `placement.units`: the preference order among the given designs. An empty list keeps everything on the host.
- `placement.prefer`: `largest` (the default) absorbs as many operations as a legal region allows; `smallest` takes the bare contraction.
- `placement.shared_operands`: replaces two bare products that retain one operand with one dispatch.
- `placement.sites`: per-site overrides, either `"host"` or `{unit, variant}`. A variant indexes that site's legal alternatives on that unit, as `placement.json` lists them.

Anything else is refused by name: an unknown pass, an option of the wrong type, an unknown site, a unit that was not given, or a variant outside the legal menu. Without a plan, no transforms run and every site takes its largest legal region on the first unit.

## `merlin_iface`

There is one module per program, in **generic MLIR**. Upstream `mlir-opt --allow-unregistered-dialect` and xDSL parse it without a dialect definition. The function is the whole program, so host work and device work are in one place and nothing is spliced back by role:

```mlir
"builtin.module"() ({
  "func.func"() <{function_type = (...) -> ..., sym_name = "forward"}> ({
  ^bb0(%x: tensor<24x64xi8>, %w: tensor<64x64xi8>, ...):
    ... host operations: linalg, arith, math, tensor ...
    %y = "merlin_iface.dispatch"(%x, %w) ({
    ^bb0(%a: tensor<24x64xi8>, %b: tensor<64x64xi8>):
      %acc = "merlin_iface.matmul"(%a, %b) : (tensor<24x64xi8>, tensor<64x64xi8>) -> tensor<24x64xi32>
      %out = "merlin_iface.commit"(%acc) {epilogue = []} : (tensor<24x64xi32>) -> tensor<24x64xi32>
      "merlin_iface.yield"(%out) : (tensor<24x64xi32>) -> ()
    }) {unit = "gemmini", mapping = "matmul", sites = ["matmul_0"], resident = array<i64: 1>,
        resident_results = array<i64>, prov.original_sites = ["_int_mm"]} : (...) -> tensor<24x64xi32>
    ... host operations ...
  }) : () -> ()
}) {merlin_iface.program = "forward",
    merlin_iface.units = {gemmini = "<design sha256>"}} : () -> ()
```

| Operation | Meaning |
| --- | --- |
| `merlin_iface.dispatch(operands...)` | Runs its body on one unit. The body reads only its block arguments. Attributes: `unit` (a key of `merlin_iface.units`), `mapping` (the unit's mapping the region matched), `sites` (the contractions' `prov.region_id`), `resident` (operands stored in the bundle, so invariant across calls: pack once, keep on the unit), `resident_results` (results read only by later dispatches on the same unit) |
| `merlin_iface.matmul(lhs, rhs[, bias])` | `i8 x i8 -> i32`, rank 2 or 3 with equal batch dimensions, computed as an exact sum. `bias` is `i32`, one per column, preloaded into the accumulator, and wraps in two's complement |
| `merlin_iface.commit(acc) {epilogue, scale}` | The accumulator leaving the unit. `epilogue` is an ordered subset of `["relu", "scale"]`. `relu` is `max(acc, 0)` in `i32`. `scale` is `fptosi(min(max(roundeven(f32(acc) * scale), -128), 127))` to `i8`. It may carry `prov.int8_conversion` |
| `merlin_iface.yield(values...)` | The body's results |

Everything outside a dispatch runs on the host. The signature is the normalized program's: stored weights are in their bound layouts, and `lowering.json` records the layouts (`normalized.weight_layouts`). Residency is intent; where a value physically lives is the target compiler's decision. `merlin.compiler.interface.verify` enforces these rules on every emitted module.

### Compared with the full-model interface

The previous full-model pipeline (merlin-full-model e7df771e8) emitted one interface module per compute group, using logical tensor names (`W`, `A0`, `Y0`), in a custom assembly that only its own parser read. Command buffers were spliced back into the program by role. Its partition came from four placement deciders that did not always agree (`routing.route_plan`, `system.place`, `compute_groups.TargetOracle`, `group_offload.plan`). It had two exactness proofs and three emitters. `merlin lower` changes this:

- one placement, made from one legality source;
- one emitter, which writes the whole program in one module;
- generic MLIR syntax;
- semantics written down once and implemented independently by the verifier.

## Outlining rules (materialize)

A placed region is replaced at the position of its last operation by one dispatch:

- **Operands:** the values the region reads (activation, stored weight, bias).
- **Results:** the values the rest of the program reads.
- **Body:** built from the matched parameters, not copied from the captured operations.

Outlining is refused, before anything changes, if an intermediate value of the region is read outside it, or if a result is read before the region's last operation. Operations that become unread afterwards (scale splats, empty initializers) are removed.

## Artifacts

`DIR/<program>/`:

- `interface.mlir`: `merlin_iface`.
- `placement.json` (`merlin.placement`): for every contraction site, its kind, shape, full menu of legal alternatives (unit, variant, mapping, exit, absorbed operations, parameters), the choice and why. Float contractions are listed, with the reason they stay on the host.
- `lowering.json` (`merlin.lowering`): the phases, the plan digest, unit design digests, normalization rewrites and weight layouts, transforms with rewrite counts, the interface census (dispatches and contractions per unit, host operations), the check, and the time per phase.
- With `--stages`, inspect `normalized.mlir`, each `transform-NN-PASS.mlir` before cleanup, and
  `transformed.mlir` after cleanup when the plan requests transforms. Each transform record links
  to its snapshot. A declined transform records the input it left in place. This follows the
  per-pass inspection in the refactored Merlin tutorial at the `merlin-refactored` source pin.

`DIR/plan.json` holds the resolved plan and `DIR/lowering.json` the summary.

## Check

The final check runs two programs under the independent numpy interpreter (`merlin.verification`, which never imports the compiler):

- the prepared program, on the bundle's arguments;
- the interface program, on the same arguments bound through the weight layouts.

Dispatches run through `verification/interface.py`, which implements the semantics above from the definition. Every output must agree bit for bit. So must every recorded int8 conversion an output depends on, including those committed inside a dispatch. `--check each` also compares after every transform. `--check none` skips the comparison, for exploration loops that grade elsewhere.

## Results on the release bundles

These runs use full depth, real weights, and the Gemmini description, with no plan. Times are on one thread of this machine.

| Program | Sites on Gemmini / host | Dispatches | Host ops | Int8 conversions compared | Check | Lower (normalize to emit) | Check time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 forward | 54 / 0 | 54 | 1879 | 50 | bit-exact | 4.6 s | 22 s |
| TinyLlama prefill | 3675 / 0 | 3675 | 16992 | 221 | bit-exact | 71 s | 274 s |
| TinyLlama decode | 3675 / 0 | 3675 | 17218 | 221 | bit-exact | 76 s | 77 s |
| SmolVLA prefix_encode | 3134 / 0 | 3134 | 16057 | 328 | bit-exact | 68 s | 736 s |
| SmolVLA flow_denoise | 2036 / 0 | 2036 | 9746 | 212 | bit-exact | 44 s | 66 s |
| SmolVLA action_decode | 0 / 0 | 0 | 0 | 0 | bit-exact | 0 s | 0.3 s |

Intake (admitting and preparing every program of the bundle) takes 3 s for ResNet-50, 110 s for TinyLlama and 99 s for SmolVLA. A whole TinyLlama run with its check takes 10 min and needs 4 GB of memory. SmolVLA prefix_encode has 3134 sites rather than its 3259 captured contractions because normalization merges 125 duplicate contractions.

Every dispatch is a bare contraction. The protocol recipes' integer epilogue reaches the contraction's output path as follows:

- a cast;
- two unit-scale multiplies;
- for convolutions, a reshape and a transpose;
- an `f32` bias code added per channel;
- one multiplier per 16 columns.

Gemmini's description already declares a matching readout:
- `readout_bindings.matmul.scaled` with `scale_columns = 16`;
- an `i32` bias preload;
- `relu_after_narrow`.

The protocol recipes are derived from it. Discovery (`merlin.compiler.discovery.contraction`) only recognizes a uniform scalar scale and an `i32` bias argument, so it offers no fused variant for this IR form.

Matching the form is the next legality rule, and it brings back the previous backend's absorbed epilogues (`bias_add`, `acc_scale_by_column`, `relu`). The rule needs three things:
- matching through the layout change;
- a bound, from the stored bias codes and the reduction length, showing that the `f32` bias add equals the unit's `i32` preload;
- a per-column scale operand on `commit`.

## Not covered yet

- Device regions other than contractions (pooling, residual sums, window means). No design description declares one.
- Repository side: `merlin oot` repositories accept `merlin_iface` (`"input": "merlin_iface"`). Each one declares its plan (`global-opt/plan.json`), its dispatch forms (`accepts`), its quantization schemes and its knobs; `merlin oot lower` lowers a bundle on those terms ([oot-repository-format.md](oot-repository-format.md#hooks-what-a-repository-declares-and-what-merlin-does-with-it)). No repository yet lowers a whole interface program; the probe and `qualify` hand it single dispatches.
- Nothing here executes on a unit. The check is the reference interpreter.

[Automatic dispatch selection](dispatch-selection.md) describes representative comparisons, numerical checks, bounded cost search, OOT timing and replay through `merlin lower --auto-dispatch`.
