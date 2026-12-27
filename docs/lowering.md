# Lowering from model2MLIR to placed MLIR

`merlin lower` takes a captured bundle and the design descriptions of the units a target has. It produces, per program, a placed MLIR program for the target compiler. Everything up to that point belongs to Merlin. What happens after it belongs to the out-of-tree repository (`docs/oot-repository-format.md`).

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
| emit | verify placed MLIR and derive the host/device program schedule | Merlin | `compiler/placement/outlined.py`, `compiler/schedule/program.py` |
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

- `transforms` lists passes in execution order. `layout.propagate` accepts a positive integer `maximum_added_operations`. Merlin validates the plan before lowering and verifies the module after each transform. With `--check each`, it also compares each result with the prepared program.
- Cleanup is not a transform. After the plan's transforms, every program is canonicalized, loses duplicate and unused operations, and has its loop-invariant scalar integer operations hoisted. `lowering.json` records the count of each rewrite and a witness per scalar operation under `cleanup`. A plan that names `scalar.cse` or `scalar.licm` is refused with that explanation.
- A transform keeps every contraction recognizable. A permutation beside a contraction stays its own operation and is not folded into the contraction's indexing maps. Transforms do not see the target. A unit may read the operand permuted, a transpose or vector unit may run the permutation, or the host may run it, and discovery and placement choose among these from the design description. A folded permutation would hide the contraction from every unit. The rule rests on a cost heuristic: a permutation moves each element of one tensor once, which is less work than the M×N×K multiply-adds of the contraction it would cost. If a transform leaves fewer contractions than it found, Merlin declines it and records the reason. See `merlin.compiler.normalize.fusion.contraction`.
- `placement.units`: the preference order among the given designs. An empty list keeps everything on the host.
- `placement.prefer`: `largest` (the default) absorbs as many operations as a legal region allows; `smallest` takes the bare contraction.
- `placement.shared_operands`: replaces two bare products that retain one operand with one dispatch.
- `placement.sites`: per-site overrides, either `"host"` or `{unit, variant}`. A variant indexes that site's legal alternatives on that unit, as `placement.json` lists them.
- `placement.shared_tiles`: gives equal bound tiles of straight code one definition with a call for each. The default keeps one definition for each tile.
- `placement.trace_origins`: an operation that fusion or common-subexpression elimination makes from several names every source site that came into it in `prov.original_sites`, and the copy of a shared setup operation inside a dispatch names none. The default keeps the sites of the operation that survives.

Anything else is refused by name: an unknown pass, an option of the wrong type, an unknown site, a unit that was not given, or a variant outside the legal menu. Without a plan, no transforms run and every site takes its largest legal region on the first unit.

## Placed MLIR

A placed program uses a host entry and private computation functions. The host calls each placed function by symbol, and its typed results rejoin the host SSA graph. The compilation metadata lives in attributes on ordinary MLIR operations.

| Location | What Merlin records |
| --- | --- |
| Module `merlin.units` | Design names and their content digests |
| Function `merlin.placement` | Unit, mapping, source sites, and any verified window or numerical contract |
| Function signature and call site | Operand order, tensor types, and all live results |
| Function body | Standard MLIR for the selected computation |
| Residency metadata | Values the target may retain and any selected reuse edges |

The direct convolution body reduces over kernel rows, kernel columns, and input channels. The affine indices reference the source image with stride, dilation, and spatial padding. A scaled projection retains the signed multiply–accumulate, rounding, and saturation in standard operations. A bound floating-point tile implements the selected arithmetic, including Atlas anchored accumulation or MX block scaling, in the body.

The OOT manifest uses `"input": "merlin.placed"`. The backend lowers these functions to its target dialect and returns the host graph with the selected calls replaced by synchronous device calls. [Fusion and dispatch notebook](../examples/tutorials/04-fusion-and-dispatches.ipynb)

For archived compiler revisions, `merlin lower --legacy-dispatches` reproduces the earlier interface. `--structured-dispatches` reproduces the intermediate pilot.

## Outlining rules (materialize)

A placed region is replaced at the position of its last operation by one dispatch:

- **Operands:** the values the region reads (activation, stored weight, bias).
- **Results:** the values the rest of the program reads.
- **Body:** built from the matched window geometry or contraction parameters, or cloned from checked SSA operations for a structured projection.

Outlining is refused, before anything changes, if an intermediate value of the region is read outside it, or if a result is read before the region's last operation. Operations that become unread afterwards (scale splats, empty initializers) are removed.

## Artifacts

`DIR/<program>/`:

- `interface.mlir` contains the placed MLIR program.
- `placement.json` (`merlin.placement`): for every contraction site, its kind, shape, full menu of legal alternatives (unit, variant, mapping, exit, absorbed operations, parameters), the choice and why. Float contractions are listed, with the reason they stay on the host.
- `lowering.json` (`merlin.lowering`): the phases, the plan digest, unit design digests, normalization rewrites and weight layouts, transforms with rewrite counts, the interface census (dispatches and contractions per unit, host operations), the check, and the time per phase.
- With `--stages`, inspect `normalized.mlir`, each `transform-NN-PASS.mlir` before cleanup, and
  `transformed.mlir` after cleanup when the plan requests transforms. Each transform record links
  to its snapshot. A declined transform records its reason.

`DIR/plan.json` holds the resolved plan and `DIR/lowering.json` the summary.

## Program schedule

Each placed program has a `program-schedule.mlir` alongside its
`interface.mlir`. A `schedule.program` binds the entry symbol and the digest of
the placed payload. Host steps preserve operation order, effects, and captured
SSA values. A device step has a checked unit, mapping, and ordered argument and
result ports. Every outlined device function has one lexical call site. With
`placement.shared_tiles`, equal bound tiles share one definition instead. Each
call of a shared definition is directly in the entry block, never inside
`scf.if` or `scf.for`. Placement shares definitions only when the entry has no
such operation and no tile is placed on the host.

Opt-in structured placement admits checked operations inside `scf.if` and
eligible `scf.for` loops. New schedule artifacts use the same upstream SCF
operations and `scf.yield`. Lexical SSA captures and native loop arguments
carry the values. Schedule attributes record the source operation index, the
capture order in the graph report, and any owned tensor carry. The reader
rederives these from the placed program and verifies saved schedules in either
encoding against that payload. Later program replays can observe zero or many
dynamic invocations of the same lexical site. Ineligible control flow stays with
the original host operations. [Structured scheduling checks](compiler-optimization.md#inspect-a-reusable-strategy)

Device calls complete with their results in host storage. An optional ordered `placement.automatic.residency` list chooses legal bound-tile requests such as `retain_weight` or `retain_rounded_partial`. The OOT compiler receives the checked schedule and can keep the original host-materialized route. A backend that realizes a request on the device must show where the requested state stays live.

## Check

The final check runs two programs under the independent numpy interpreter (`merlin.verification`, which never imports the compiler):

- the prepared program, on the bundle's arguments;
- the interface program, on the same arguments bound through the weight layouts.

Dispatches run through `verification/interface.py`, which implements the semantics above from the definition. Every output must agree bit for bit. So must every recorded int8 conversion an output depends on, including those committed inside a dispatch. `--check each` also compares after every transform. `--check none` skips the comparison, for exploration loops that grade elsewhere.

See [the PyTorch-to-interface notebook](../examples/tutorials/01-pytorch-to-merlin-iface.ipynb) for executed artifacts and [the OOT format](oot-repository-format.md) for target compilation.

## Mixed-format captures

The pinned model2MLIR frontend supports `--format policy`. Merlin checks the
recorded recipe digest and each site's operand and result format names against
its choice. It checks the integer contraction count against the capture census
before and after preparation. The native CPU verifier uses the same LLVM
installation's `libmlir_apfloat_wrappers.so` for reduced-precision operations.
This checks the captured computation on the host. Accelerator placement still
requires a compatible mapping and numerical contract.

```sh
m2m capture "$workload" --format policy --recipe "$recipe" --out "$work/bundle"
merlin frontend inspect "$work/bundle" --verify --native --out "$work/inspection"
```
