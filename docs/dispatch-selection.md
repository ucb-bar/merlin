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

A recipe-bound tile or row reduction is a placement site with one verified route. Its candidate carries the numerical contract digest. Additional routes require a verified implementation of the same typed arithmetic, including its operand encodings and rounding rules.

`selected_edges` records direct SSA connections between selected alternatives. A value ID such as `op:12:1` identifies operation 12's second result. The edge also records the consuming operation and operand index. This records dataflow for backend composition. Physical residency and single-image execution require separate backend checks.

`placement.automatic.priority` controls the order of representative trials in the report. Set it to `"device_first"` to try covers with the largest increase in device operations first, with fewer device dispatches as the tie-breaker. Each `trial_queue` row records both changes from the incumbent. The default `"round_robin"` gives each representative class a first trial before its later choices. Both methods keep the incumbent until the measurement gates pass.

An exported replay plan requires an exact program match. For a plan used across a study, set `placement.automatic.unmatched` to `"default"` to use the general placement policy for new programs while still applying pinned selections to matching programs.

## Use an OOT catalog

`merlin oot dispatch` uses the same catalog files as Notebook 02. Publish for a known bundle and selected design ahead of tuning. The catalog records the candidate regions, bounded covers and baseline under `REPO/experiment/dispatch/NAME`. Listing returns program-specific choice IDs. Replay emits the selected interface and checks it. Tuning first checks that the bundle, design, OOT manifest and regenerated baseline still agree with the catalog, then runs the paired measurement protocol.

```sh
merlin oot dispatch REPO NAME --design SPEC --publish BUNDLE
merlin oot dispatch REPO NAME --design SPEC --program forward
merlin oot dispatch REPO NAME --design SPEC --admission
merlin oot dispatch REPO NAME --design SPEC --program forward --choice ID_A --choice ID_B --out out/replay
merlin oot dispatch REPO NAME --design SPEC --runner RUNNER --budget 4 --repeats 3 --out out/tuning
merlin oot dispatch REPO NAME --design SPEC --rv64-runner --engine ENGINE \
  --policy REPO/global-opt/plan.json --out out/policy-qualification
```

The list includes individual regions that can replace part of the baseline directly, even when the bounded search leaves their cover out of the trial queue. Repeat `--choice` to combine disjoint substitutions and compatible residency edges. Merlin checks the composed interface against the saved CPU golden and writes a replayable plan. A change to the program or its numerical policy requires a fresh catalog.

The agent inspects the visible model's choices with `development_choices(site="matmul_0")`. Use exact choice IDs for trials. Publish production transforms and `placement.automatic.fusion` rules in `global-opt/plan.json`. The rules choose from the legal regions of each new input. `--policy` compares every changed program with the pinned baseline and exports `compiler-plan.json` when the policy qualifies. When a Gemmini policy claims shared weight residency, qualification also requires the compiled command trace to show fewer weight loads. Normal compiler promotion checks fresh functional and performance inputs and rejects input-bound overrides.

`--admission` writes ATen lineage and conditional precision reports beside a saved catalog. It verifies the selected spec and the catalog's input hashes.

The SmolVLA example in Notebook 02 pads a captured K113 attention reduction to four K32 instructions. It lists the three BF16 partial-residency edges, replays them together, and checks that the paired timing study promotes the same interface. The MX-Gemmini version of the tile uses four scale blocks in a single hardware loop. Its FP6 LUT encoding reserves an exact zero for the padded indices.

For a source tile bound to an executable numerical contract, the report also lists `tile_reuse_candidates`. A plan can select candidate IDs with `placement.automatic.tile_reuse[program_key]`. Merlin rechecks the SSA dependencies and writes the requests as a `merlin_iface.tile_reuse` module attribute. Each tile retains its ordered arithmetic and output. A backend still decides the physical schedule and must verify lifetimes, including packed weights and their scales. The selected interface is checked bit for bit against the saved CPU golden before timing. With a runner, the remaining comparison budget after cover trials measures retention edges against separate tiles. Results appear under `tile_reuse_search`, with a fresh confirmation of the combined requests. The adapter requires a driver acknowledgement for measured reuse.

## What the compiler proves

- The contraction matcher checks signed operand types, index maps, reduction, initial value, partial-sum bounds and the declared readout. It follows observable SSA uses to match column-bias preload, the rectifier and a uniform scaled, rounded, saturated exit. Rank-two and rank-three identity-indexed epilogues are supported. Failed readout matches identify the operation and failed guard.
- A retained-operand dispatch requires the same SSA value on a retained side, sufficient target storage and a legal position for the dispatch. Scaled projections with a common RHS can group when their shapes and exact readouts agree. Each projection keeps its own commit and result.
- Direct convolution is an alternative schedule for a verified raw dot over image windows. Discovery checks padding, stride, dilation, and tap order against the index maps, then the backend reads the image windows directly. An interface backend declares this capability in `merlin-oot.json` under `dispatch_schedules`.
- A row-stacked dispatch groups rank-two raw products with identical RHS. Concatenating the left operands gives one larger matrix product, and slices restore every original output in order. Left operands can have different row counts. A second rule batches independent equal-shape products, including products with different weights. It packs both inputs into rank three, emits one batched contraction and splits the result. Packing and unpacking are visible in the interface and part of the timed forward. Both rules offer every contiguous subrun of two or more compatible products. Early consumers and intervening effects restrict the span.
- Column stacking joins weights for independent products sharing one SSA input, then splits output columns at each original width. A batched row stack combines adjacent equal-sized groups of products and uses one RHS per group. Static reshapes, slices, broadcasts and pure pointwise operations can establish equal RHS values by tracing their coordinates. When calibrated head scales repeat exactly, model2MLIR can store the shorter vector and broadcast it explicitly in the IR, so the compiler can prove equality after quantization. Independent per-head scale reads retain their original treatment.
- A cost comparison groups alternatives by typed scalar operations, indexing, host producers and consumers, SSA aliasing, design, exit, storage and parameters. The group ID identifies a candidate for an experiment. Moving a decision to another site still requires a fresh timing of the combined program.

Merlin derives the legal alternatives in [core discovery](../src/merlin/compiler/discovery/). The [global transformation library](../lib/transformations/global-opt/) can materialize guarded rewrites selected by an agent. The placement and comparison logic lives in `src/merlin/compiler/placement/`. The OOT compiler implements the physical schedule and the ABI.

## Run measurements

The [fusion and dispatches notebook](../examples/tutorials/04-fusion-and-dispatches.ipynb) compiles two exact PyTorch captures with and without a reusable policy. It checks the CPU goldens on Annotated Spike and counts weight loads in a separate Spike trace. The [OOT RV64 measurement runner](../src/merlin/oot/grading/dispatch_measurement.py) uses the declared compiler and simulator with the same captured inputs and checked CPU goldens. To use another timing adapter, point the CLI at its executable.

```sh
merlin lower BUNDLE --design SPEC --dispatch-rv64 --dispatch-oot OOT --dispatch-engine gsim \
  --dispatch-budget 16 --dispatch-repeats 3 --out out/dispatch-study
```

The budget counts representative comparisons **per program**. Each comparison runs both arms for each repeat, alternating their order. The runner measures a complete forward, including host, packing, device, transfer and synchronization work. The provided adapter uses the existing OOT compile, link, simulator and whole-phase byte-comparison harness. It binds normalized weight layouts and times the emitted RV64 program. A receipt names the ELF, engine fidelity and execution context. The simulator's fidelity determines what its cycle counter establishes.

Use `merlin oot check-interfaces OOT BUNDLE --program PROGRAM --variant NAME FILE --mode rv64 --engine verilator --out DIR` to validate saved candidate interfaces on one captured case. Repeat `--variant` for additional candidates. `--mode tile --design SPEC` checks the generated virtual tile. `--mode image --design SPEC` validates the binary and its typed MLIR call, then invokes the OOT's independent device-image checker. Timing selection and numerical checks have separate receipts.

Merlin first checks each distinct interface against the independent reference interpreter. It compares paired cycle ratios and provisionally transfers winning options to comparable sites. It measures the composed plan against the incumbent in fresh trials. A tie, a regression, or a refused confirmation keeps the incumbent. The report retains the samples, refusals and search limits. Representative search can miss combinations that only help together.

Notebook 02b checks physical shared-RHS choices on Gemmini, Atlas and MX-Gemmini. It also measures Atlas MXU1 retaining the rounded BF16 partial across complete K64 reductions for ResNet-50 and SmolVLA output tiles. The Atlas backend's Arc adapter measures a standalone Atlas interface against its stored BF16 outputs and includes device DMA in the core timing. Set `MERLIN_ATLAS_MEASURE_SPEC`, `ATLAS_MODELIR_ROOT`, `ATLAS_ARC_MODEL` and `ATLAS_ARC_STATE`, then use the backend's `tools/measure_dispatch.py` as `--dispatch-runner`. The Gemmini and MX-Gemmini examples use the RV64 adapter with the generated native backend and `--dispatch-engine verilator` or `--dispatch-engine verilator-mx`. The MX-Gemmini cases also run FP4 and FP6 LUT over a complete K64 TinyLlama attention tile. Both mappings read one E8M0 scale per row or column per K32 group and keep the ordered BF16 accumulator in the device across all four mesh windows.

A prepared-input driver receives `MERLIN_DISPATCH_CANDIDATES` during normal OOT compilation, including a `dispatch_search` member for that exact input. During a measured trial it also receives `MERLIN_DISPATCH_SELECTION`. Apply the selected regions to the identified input and include its `trial_sha256` in `compile.json` as `dispatch_trial_sha256`. The adapter requires this acknowledgement and checks the actual outputs. An interface-input driver receives the outlined program directly. `dialect/transforms/pipeline.json` controls the target passes that run after each dialect conversion.

A custom timing executable accepts a path to a `merlin.dispatch_trial.v1` request. It identifies the bundle, program, normalized bindings, original normalized IR, outlined interface, legal selection and their digests. The executable prints one JSON object with schema `merlin.dispatch_measurement.v1`, the request's `trial_sha256`, a stable `context_sha256` identifying compiler, hardware and timing protocol, a positive integer `cycles`, and `exact: true` after checking execution. Incompatible receipts fail validation. Unavailable or numerically incorrect implementations are recorded as refusals.

## Include transition costs in the search

An OOT with evidence for a serial cycle model may supply `placement.automatic.cost_models[program_key]` in its plan. A model uses schema `merlin.dispatch_serial_costs.v1`, an `evidence_sha256`, optional `max_states`, and `terms`. Each term has an ordered list of component indices and entries of the form `{"options": ["<option-id>"], "cycles": [lower, upper]}`. Use a scope of two or more components to price a transition or coupled schedule, a single component for local work, and an empty scope for a fixed cost. The model provider owns the decomposition, including whether work serializes and which costs overlap.

Branch-and-bound prunes partial placements whose lower bound reaches the incumbent upper bound. Missing entries contribute an unknown interval with zero lower bound. The report gives explored states, pruned branches, bounds, and the remaining model gap over the enumerated covers. Physical cycles have independent evidence requirements. A model proposal also goes through whole-program measurement before promotion. With no supplied model, the representative queue and measured confirmation operate directly.

The design draws on the full-model source pinned in `sources.lock.json`. Its `xdsl_dialects/lowering/output_fusion.py` records exact fusion cuts and refusals, and `perf/global_planner.py` defines evidence-backed whole-program bounds. This implementation operates on the clean branch's legal `merlin_iface` alternatives. Its serial cost adapter is applicable when the target can justify that accounting.

## Window selection

A backend can pass verified single-exit groups to `apply_patterns`, which checks that intermediate results stay inside each group and preserves the original exit indices. Add `window` to `placement.automatic.fusion.prefer` to prefer declared window groups over separate operations.

## Connected bound tiles

A design can describe legal chains in `sw.tile_chains`. The `starts` and `exits` lists name mappings, and `next` maps each predecessor to its allowed successors. The compiler must advertise `dispatch_tile`, include `chain` in `dispatch_schedules`, and list raw members in `tile_mappings`. A backend that has authenticated an authored program can instead admit the design's `tile_operations`. The optional `program_only` list in `sw.tile_chains` restricts named starting mappings to chains spanning the entire program body before the return.

Each chain alternative covers consecutive bound sites of one unit. Every intermediate result has exactly one use in the next tile. A declared exit requires every result of the last tile to be used and yields all of them in order. The plan can prefer this schedule with `placement.automatic.fusion.prefer = ["chain"]`. The alternative's `members` are the ordered singleton IDs used by `selected_edges`, so two results of one producer remain distinguishable. The usual cover and selection replay checks apply.

A selected chain becomes one `merlin_iface.dispatch` with `schedule = "chain"`. Its body contains the ordered `merlin_iface.tile` operations and a yield. Reuse analysis follows the original SSA values through arguments and yields, keeping tile ordinals and candidate IDs stable for the same program. The compiler must acknowledge physical retention separately.
