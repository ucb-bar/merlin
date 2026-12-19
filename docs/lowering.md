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
- **Selectable:** the exact transforms and their order, each site's legal implementation, unit preference, and shared-operand dispatches. Ordinary contractions can run on the host. A recipe-bound tile has the route verified against its captured arithmetic contract.

Fusion lives in two places. Fusion that never changes a value and that every target wants (pointwise chains, CSE through provenance) is normalization. A unit's fusion candidates (absorbing a bias preload, a rectifier and a scaled exit into the contraction's readout, or two products sharing a retained operand) are the alternatives legality offers at each site. The plan picks among them.

## The plan (`merlin.plan`)

A plan is data that an agent experiment or a person writes:

```json
{"schema": "merlin.plan",
 "transforms": [{"pass": "layout.propagate", "options": {"pointwise_only": true}}],
 "placement": {"units": ["gemmini"], "prefer": "largest", "shared_operands": false,
               "sites": {"matmul_7": "host", "matmul_9": {"unit": "gemmini", "variant": 0}}},
 "why": "free text, recorded"}
```

- `transforms` lists passes in execution order. The one pass is `layout.propagate`; it accepts a positive integer `maximum_added_operations`. It carries a transpose through pointwise operations, slices and reductions and keeps the rewrite only where a permutation disappears: it cancels against another one, merges with it, becomes a view, or ends on a stored weight and is bound at load. A transpose that would only move, or whose move would copy an operation another reader still needs, stays where it was. The transform is recorded as `unchanged` when it keeps nothing. Merlin validates the plan before lowering and verifies the module after each transform. With `--check each`, it also compares each result with the prepared program.
- A transform keeps every contraction recognizable. A permutation beside a contraction stays its own operation and is not folded into the contraction's indexing maps. Transforms do not see the target. A unit may read the operand permuted, a transpose or vector unit may run the permutation, or the host may run it, and discovery and placement choose among these from the design description. A folded permutation would hide the contraction from every unit. The rule rests on a cost heuristic: a permutation moves each element of one tensor once, which is less work than the M×N×K multiply-adds of the contraction it would cost. If a transform leaves fewer contractions than it found, Merlin declines it and records the reason. See `merlin.compiler.normalize.fusion.contraction`.
- `placement.units`: the preference order among the given designs. An empty list keeps everything on the host.
- `placement.prefer`: `largest` (the default) absorbs as many operations as a legal region allows; `smallest` takes the bare contraction.
- `placement.shared_operands`: replaces two bare products that retain one operand with one dispatch.
- `placement.sites`: per-site overrides, either `"host"` or `{unit, variant}`. A variant indexes that site's legal alternatives on that unit, as `placement.json` lists them.

Anything else is refused by name: an unknown pass, an option of the wrong type, an unknown site, a unit that was not given, or a variant outside the legal menu. A plan that names no transforms runs `layout.propagate`, which cannot make a program worse; `"transforms": []` runs none. Without a plan, that default applies and every site takes its largest legal region on the first unit.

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
| `merlin_iface.tile` | Bound tile calculation with a design and mapping contract, including its typed inputs and results |
| `merlin_iface.yield(values...)` | The body's results |

Everything outside a dispatch runs on the host. The signature is the normalized program's: stored weights are in their bound layouts, and `lowering.json` records the layouts (`normalized.weight_layouts`). A transform can leave a permutation on a stored weight that nothing else reads; after the transforms the pipeline binds it too, and records one layout per argument that continues the normalized one. A layout is a `permutation` of the stored tensor or, when its path also regroups axes, a list of `steps` (`transpose` permutations and row-major `reshape` shapes) applied in order; `merlin.compiler.normalize.weights.WeightLayout` reads and applies both. Residency is intent; where a value physically lives is the target compiler's decision. `merlin.compiler.interface.verify` enforces these rules on every emitted module.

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
  to its snapshot. A declined transform records its reason.

`DIR/plan.json` holds the resolved plan and `DIR/lowering.json` the summary.

## Check

The final check runs two programs under the independent numpy interpreter (`merlin.verification`, which never imports the compiler):

- the prepared program, on the bundle's arguments;
- the interface program, on the same arguments bound through the weight layouts.

Dispatches run through `verification/interface.py`, which implements the semantics above from the definition. Every output must agree bit for bit. So must every recorded int8 conversion an output depends on, including those committed inside a dispatch. `--check each` also compares after every transform. `--check none` skips the comparison, for exploration loops that grade elsewhere.

See [the PyTorch-to-interface notebook](../examples/tutorials/01-pytorch-to-merlin-iface.ipynb) for executed artifacts and [the OOT format](oot-repository-format.md) for target compilation.
