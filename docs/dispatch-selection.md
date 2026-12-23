# Automatic dispatch selection

A placement starts from a prepared model2MLIR program and one or more accelerator designs. Merlin discovers the regions, groups repeated choices, and writes an experiment queue. The existing deterministic placement is the incumbent. A target runner can measure substitutions in the complete program and confirm a new incumbent. No additional operator, workload or fusion list is required in the four design files.

## Run it

From the Merlin checkout, this example uses a bundled small PyTorch capture. It verifies the emitted interface against the prepared program.

```sh
merlin lower tests/fixtures/frontend/int8 --design examples/designs/gemmini/spec \
  --auto-dispatch --out out/dispatch-example
merlin lower tests/fixtures/frontend/int8 --design examples/designs/gemmini/spec \
  --plan out/dispatch-example/selected-plan.json --out out/dispatch-replay
```

Open `forward/dispatch-search.json`. Each **alternative** records the covered operations, site names, boundary tensor IDs, types, implementation parameters and design identity. Each **component** contains a baseline and compatible covers of the same sites. Each **representative** identifies a class and one occurrence to measure. `complete_for_candidates` says whether the local search exhausted that component's menu. The selected plan pins the input bundle, transformed IR, design, baseline and alternatives. Replay rechecks legality. A manually edited selection is a requested experiment.

## What the compiler proves

- The contraction matcher checks signed operand types, index maps, reduction, initial value, partial-sum bounds and the declared readout. It follows observable SSA uses to match column-bias preload, the rectifier and a uniform scaled, rounded, saturated exit. Rank-two and rank-three identity-indexed epilogues are supported. Failed readout matches identify the operation and failed guard.
- A retained-operand dispatch requires the same SSA value on a retained side, sufficient target storage and a legal position for the dispatch. A previously computed tensor can qualify if it dominates the products.
- A row-stacked dispatch groups rank-two raw products with identical RHS. Concatenating the left operands gives one larger matrix product, and slices restore every original output in order. Left operands can have different row counts. A second rule batches independent equal-shape products, including products with different weights. It packs both inputs into rank three, emits one batched contraction and splits the result. Packing and unpacking are visible in the interface and part of the timed forward. Both rules offer adjacent pairs and maximal compatible runs. Early consumers and intervening effects restrict the span.
- A cost comparison groups alternatives by typed scalar operations, indexing, host producers and consumers, SSA aliasing, design, exit, storage and parameters. Repeated components share a trial only when they also have the same baseline and set of available covers. Different costs can leave different covers under a limit. The `representative` index in each trial identifies which group was measured. Applying a decision at several sites still requires a fresh timing of the combined program.

Merlin derives the legal alternatives in [core discovery](../src/merlin/compiler/discovery/). The [global transformation library](../lib/transformations/global-opt/) can materialize guarded rewrites selected by an agent. The placement and comparison logic lives in `src/merlin/compiler/placement/`. The OOT compiler implements the physical schedule and the ABI.

## Ordered fusion

For a single ordered or virtual chain, [placement](../src/merlin/compiler/placement/ordered_eqsat.py) builds an xDSL e-graph from the legal device alternatives left after pinning. Each class represents one source result. Separate and fused operations can produce that result only if they preserve the typed operands and stage order. Multi-output groups, conflicting mappings and dependencies outside the chain stay on the ordinary search path.

With room for two or more covers, Merlin reserves the baseline and offers the extracted path before filling the remaining slots. By default the graph minimizes logical dispatch count. `egraph_proposal` records the proposal, `selected` records the actual choice, and `complete_for_candidates` still reports truncation. Set `placement.automatic.priority` to `device_first` to try greater device coverage and then fewer dispatches first. The default is `round_robin`.

For a small test, [`ordered_covers`](../src/merlin/testgen/support/virtual_dispatch.py) takes every combination of device covers across independent components. It raises if a component search is incomplete or the product exceeds the limit (64 by default). This describes the discovered dispatch sites. Host views, widening, and unsupported operations can still surround them. Each combination goes through ordinary plan replay and interface verification.

An optional `{"pass": "tile.pack_rows"}` in `transforms` uses the existing [row equality](equality-saturation.md) before placement. It needs two independent, unseeded contract tiles sharing one weight. Two single-use, full-width row slices must fill one output tile. Merlin packs the matching input rows, preserves the reduction order and derives a new program key. Replay requires the plan for the transformed program.

## Replay a virtual dispatch on a generated capsule

For an ordered FP8 product, `merlin design capsules` also writes a
`dispatch-search.json` and a `selected-plan.json` beside the captured MLIR.
The plan uses `placement.execution = "virtual"`. Its program key binds the
SSA, design, operand types, shapes and bytes. The golden is used only to check
the result after selection. With the exported Atlas spec and generated OOT
from tutorial 02, replay the single-tile matmul → bias → ReLU case:

```sh
capsules="$oot/tests/capsules"
case_dir=$(jq -r '.programs[] | select(.origin.form == "ordered_bias_relu" and .origin.geometry == "tile") | .directory' "$capsules/index.json")
case_dir="$capsules/$case_dir"
merlin design candidates "$spec" "$case_dir/program.mlir" \
  --virtual-inputs "$case_dir/tensors.npz" --plan "$case_dir/selected-plan.json" \
  > "$TMPDIR/atlas-dispatch-replay.json"
jq '{checked_values, golden_exact, regions: .search.virtual_regions_executed, status: .search.status}' \
  "$TMPDIR/atlas-dispatch-replay.json"
```

Omit `--plan` to select the deterministic baseline. As in tutorial 04, each
entry in `components[].options` lists the alternative IDs of one cover.
To replay a different cover, substitute its IDs under the matching key in
`placement.automatic.selections`. For this capsule the three sites are the
completed product, column bias and ReLU. The baseline materializes the two
BF16 intermediates. Fused regions run their stages together on the virtual
tile. The reference interpreter executes operations assigned to the host.

Select `ordered_scale` or `ordered_subtract` with geometry `two_panels` in the
same index to replay a binary BF16 exit. Each offers a fused cover and a
materialized product followed by a column operation. Both apply the exit
after the final reduction panel. The scale rounds to nearest-even BF16.
Subtraction retains the high half of the binary32 difference.

The virtual matrix path checks the finite operand domain, accumulator slots,
staging capacity and vector register bindings. Composed vector replay currently
requires one full output tile and supports multiple K panels. Physical
dispatch additionally needs an executable interface contract and evidence for
register allocation, banks, synchronization and DMA. The ordinary device
candidate report retains those conditions.

For ordered matrix products, `operand_requests` describes the dense planner's
matrix operand traffic for each output block. Logical bytes exclude padding and the epilogue operand.
The tile counts expose weight and activation reuse. The storage check for two
panel sets reserves result staging first. Actual bus transfers and overlap
depend on the physical layouts, memory ports and completion of the emitted
program.

## Run measurements

The [fusion and dispatches notebook](../examples/tutorials/04-fusion-and-dispatches.ipynb) checks fusion legality and plan replay. Its optional measurement cell prepares the [integration test adapter](../tests/fixtures/oot/measure_dispatch.py) for a paired run. To use your own timing adapter, point the CLI at its executable.

```sh
export MERLIN_DISPATCH_OOT=/path/to/compiler
export MERLIN_DISPATCH_ENGINE=gsim
merlin lower BUNDLE --design SPEC --dispatch-runner /path/to/timing-runner \
  --dispatch-budget 16 --dispatch-repeats 3 --out out/dispatch-study
```

The budget counts representative comparisons **per program**. Each comparison runs both arms for each repeat, alternating their order. The runner measures a complete forward, including host, packing, device, transfer and synchronization work. The provided adapter uses the existing OOT compile, link, simulator and whole-phase byte-comparison harness. It binds normalized weight layouts and times the emitted RV64 program. A receipt names the ELF, engine fidelity and execution context. The simulator's fidelity determines what its cycle counter establishes.

Merlin first checks each distinct interface against the independent reference interpreter. It compares paired cycle ratios and provisionally transfers winning options to comparable sites. It measures the composed plan against the incumbent in fresh trials. A tie, a regression, or a refused confirmation keeps the incumbent. The report retains the samples, refusals and search limits. Representative search can miss combinations that only help together.

A prepared-input driver receives `MERLIN_DISPATCH_CANDIDATES` during normal OOT compilation, including a `dispatch_search` member for that exact input. During a measured trial it also receives `MERLIN_DISPATCH_SELECTION`. Apply the selected regions to the identified input and include its `trial_sha256` in `compile.json` as `dispatch_trial_sha256`. The adapter requires this acknowledgement and checks the actual outputs. An interface-input driver receives the outlined program directly. The OOT's `global-opt/pipeline.json` continues to describe its own pass order.

A custom timing executable accepts a path to a `merlin.dispatch_trial.v1` request. It identifies the bundle, program, normalized bindings, original normalized IR, outlined interface, legal selection and their digests. The executable prints one JSON object with schema `merlin.dispatch_measurement.v1`, the request's `trial_sha256`, a stable `context_sha256` identifying compiler, hardware and timing protocol, a positive integer `cycles`, and `exact: true` after checking execution. Incompatible receipts fail validation. Unavailable or numerically incorrect implementations are recorded as refusals.

## Include transition costs in the search

An OOT with evidence for a serial cycle model may supply `placement.automatic.cost_models[program_key]` in its plan. A model uses schema `merlin.dispatch_serial_costs.v1`, an `evidence_sha256`, optional `max_states` and one or both of the following fields.

- `region_cycles` maps legal alternative IDs to nonnegative integer costs. A complete device table lets the ordered e-graph minimize serial cycles before the cover limit applies. Missing device costs disable that proposal. If the model also supplies explicit `terms`, Merlin keeps the original menu so the priced options remain available and applies both costs during ranking. A cover with unpriced work, including host work, has an unknown upper bound.
- `terms` accounts for additional work. Each term has an ordered list of component indices and entries of the form `{"options": ["<option-id>"], "cycles": [lower, upper]}`. Use a scope of two or more components for a transition or coupled schedule, a single component for local work, and an empty scope for a fixed cost. Count each cost once.

Branch-and-bound prunes partial placements whose lower bound reaches the incumbent upper bound. Missing entries contribute an unknown interval with zero lower bound. The report gives explored states, pruned branches, bounds, and the remaining model gap over the enumerated covers. Physical cycles have independent evidence requirements. A model proposal also goes through whole-program measurement before promotion. With no supplied model, the representative queue and measured confirmation operate directly.

Only a trusted runner can skip repeat trials. The [Atlas experiment](dispatch-egraph-plan.md) uses a complete single component, deterministic qualification receipts, strict dominance and fresh confirmation. A plan-supplied model cannot suppress measurements.

The design draws on the full-model source pinned in `sources.lock.json`. Its `xdsl_dialects/lowering/output_fusion.py` records exact fusion cuts and refusals, and `perf/global_planner.py` defines evidence-backed whole-program bounds. This implementation operates on the clean branch's legal `merlin_iface` alternatives. Its serial cost adapter is applicable when the target can justify that accounting.
