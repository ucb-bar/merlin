# Automatic dispatch selection

A matmul and its bias can run separately or in one dispatch. Either version may be faster once the host work, copies and waits count. Merlin derives the legal choices from the computation and design, then keeps the baseline until a whole-program measurement confirms a better plan.

## Run it

```sh
bundle=tests/fixtures/frontend/int8
spec=examples/designs/gemmini/spec
merlin lower "$bundle" --design "$spec" --auto-dispatch --out out/dispatch-example
merlin lower "$bundle" --design "$spec" \
  --plan out/dispatch-example/selected-plan.json --out out/dispatch-replay
```

Inspect `out/dispatch-example/forward/dispatch-search.json`. With the bundled capture, the baseline places three calls. The first run reports `awaiting_measurements`. Replaying the choice checks the same computation again.

```text
matmul_0    3 alternatives ─┐
matmul_1    2 alternatives ─┼─→ 3 baseline dispatches
matmul_2    2 alternatives ─┘   4 comparisons queued, 0 measured
```

A **component** contains compatible ways to cover the same sites. `complete_for_candidates` indicates whether local enumeration finished. Each **alternative** lists operations, sites, typed boundaries, parameters and design identity. A **representative** stands for occurrences with matching arithmetic, indexing, adjacent host work, aliasing, storage, design and exit.

Read the catalog counts at three levels. A site is a placement decision. A region can absorb several operations at one site, such as a dot with bias and rounding. A multi-site region groups several decisions and may contain independent products. A producer-consumer chain also needs a dataflow edge and a proof that the consuming dispatch can read the result.

```text
packed window × filter → INT32 sum → bias → scale and narrow
                              │        │              │
possible device exits       raw     biased         scaled
```

A packed convolution with positions on rows and filters on columns can expose the same verified exits on a direct window. Each exit leaves later operations on the original graph. The compiler still checks the readout, output layout and backend form. A transposed output needs its own layout proof.

`source_connections` records potential edges before backend filtering. For each input, inspect the producer exits, layout changes, other uses and the admission of each route. Several inputs can describe the same pair of sites. For instance, a residual add may consume both the main path and a skip connection. Compare with `backend_capability` refusals and `backend_blocked_sites` in whole-phase placement evidence to find missing lowerings.

`selected_edges` links result ports to operand indices in the chosen plan. For example, `op:12:1` identifies the second result of operation 12. A use establishes dataflow. Retaining that result on a device requires a storage and completion proof.

Check `host_reductions` even when every site has a device alternative. It lists top-level Linalg reductions outside the selected regions, including reductions that never became placement sites. Each entry gives the input types, axes, scalar operations and reason.

For a dequantize → spatial mean → quantize chain, the optional `mean.to_dot` pass can form a signed dot with a column of ones. With input zero point −128, the centered sum is `sum(x) + 128 × window`. The pass checks whether FP32 accumulation and the proposed readout round to the same signed byte for every possible sum. It keeps the original code on an ambiguous rounding boundary. Placement still checks the dot, bias and scaling contracts. Compare whole-program time because a one-column result may leave most of the array idle.

| `placement.automatic` option | Effect |
|---|---|
| `priority: "round_robin"` | Give each representative class one trial before trying later choices. |
| `priority: "device_first"` | Prefer the greatest gain in device operations. At equal coverage, try distinct fusion strategies before repeated variants, favoring fewer dispatches within each group. |
| `unmatched: "default"` | During a study, apply the general policy to programs without a matching pinned selection. |

The bounded search keeps the baseline, samples each available strategy, then halves group widths to compare splits. A single large batch can require packing repeated inputs. Several smaller dispatches can retain them. Check `fusion_modes`, the two device deltas and `concat_bytes` in `trial_queue`. The last field counts logical input bytes before bufferization. Use `max_concat_bytes` in the fusion policy to limit packing per group. Verify emitted copies and measure the whole program.

For contiguous candidates whose conflicts are fully described by their shared sites, Merlin counts exact covers without listing them. Give the empty suffix one cover. At site `i`, sum the counts of the suffixes immediately after each alternative starting at `i`. The count includes host choices. A capped component with other conflicts reports an unknown total. Even complete enumeration covers only the rules and backend forms admitted for this graph.

Replay pins the bundle, transformed IR, design, baseline and options. Editing the selection requests a new trial. A recipe-bound tile may have both a device and verified host route with identical rounding and encodings. The catalog keeps the alternate route even when the queue fills. Use `placement.bound_tiles` for a reusable preference.

## Use an OOT catalog

Publish the candidate list once per capture under `REPO/experiment/dispatch/NAME`. Substitute paths and IDs from the listing.

```sh
merlin oot dispatch REPO NAME --design SPEC --publish BUNDLE
merlin oot dispatch REPO NAME --design SPEC --program forward
merlin oot dispatch REPO NAME --design SPEC --admission
merlin oot dispatch REPO NAME --design SPEC --program forward \
  --choice ID_A --choice ID_B --out out/replay
merlin oot dispatch REPO NAME --design SPEC --runner RUNNER --budget 4 --repeats 3 --out out/tuning
merlin oot dispatch REPO NAME --design SPEC --rv64-runner --engine ENGINE \
  --policy REPO/global-opt/plan.json --out out/policy-qualification
```

- `--admission` checks the spec and input hashes, then writes ATen lineage and conditional precision reports.
- `--choice` combines disjoint replacements or compatible reuse edges, including direct substitutions outside the bounded queue. Replay checks the CPU golden and writes a plan. Regenerate the catalog after changing the program or its numerical policy.
- `development_choices(site="matmul_0")` shows public choices to an authorized agent. IDs belong to trials. Promote reusable transforms and `placement.automatic.fusion` rules. `--policy` checks changed programs against the pinned baseline and exports `compiler-plan.json` on success. A Gemmini shared-weight claim also needs fewer traced weight loads.
- `placement.automatic.tile_reuse[program_key]` selects IDs from `tile_reuse_candidates`. Merlin rechecks dependencies, preserves arithmetic and outputs, and records `merlin.tile_reuse`. The backend must verify packed-weight and scale lifetimes. Remaining trials compare retention against separate tiles. `tile_reuse_search` records confirmation of the combined requests.

## What the compiler proves

| Candidate | Required evidence |
|---|---|
| Bias, ReLU or scaled exit | Signed operands, index maps, initial value, partial-sum range, observable uses and exact rounded saturation. Rank-two and rank-three identity-indexed epilogues qualify. |
| Retained operand | Same operand, legal insertion point and sufficient storage. Scaled products sharing a right operand need matching shapes and readouts. Each keeps its own commit and result. |
| Direct convolution | A raw dot over the verified image window, including stride, dilation, padding and tap order. The OOT declares `direct_convolution` in `dispatch_schedules`. |
| Row or column stack | Shared weights allow concatenated input rows. A shared input allows concatenated weight columns. Split outputs at the original boundaries. |
| Batch | Equal shapes permit independent weights. A batched row stack uses one weight per equal-size group. Time packing and unpacking too. |

For raw products, search compatible subranges of at least two products. A group normally executes at the last product. If a consumer needs a result earlier, Merlin can place the group at the first product when every input is ready and all intervening operations are free of effects. Each result keeps its own consumers. An unresolved effect or a late input rules out this motion. Batched stacks can use a subrange with uniform group sizes even if the outer run is uneven.

[Discovery](../src/merlin/compiler/discovery/) · [Guarded rewrites](../lib/transformations/global-opt/) · [Placement](../src/merlin/compiler/placement/)

## Run measurements

```sh
merlin lower BUNDLE --design SPEC --dispatch-rv64 --dispatch-oot OOT --dispatch-engine gsim \
  --dispatch-budget 16 --dispatch-repeats 3 --out out/dispatch-study
```

The budget counts comparisons per program. Each repeat alternates order. The [RV64 runner](../src/merlin/oot/grading/dispatch_measurement.py) times a full forward, including packing, host work, transfers, synchronization and device execution. The host LLVM path and OOT use the same normalized inputs and byte checks. Keep the executor, ELF, timing context and engine fidelity with the result.

Merlin checks each distinct interface with the reference interpreter. It provisionally transfers winning options to equivalent sites, then measures the combined program again. A tie, regression or refused confirmation preserves the incumbent. The report retains samples, refusals and limits. This search can miss options that only improve together.

<details>
<summary>Validate a saved interface or write a runner</summary>

```sh
merlin oot check-interfaces OOT BUNDLE --program PROGRAM --variant NAME FILE \
  --mode rv64 --engine verilator --out DIR
```

Repeat `--variant` to compare candidates. Use `--mode tile --design SPEC` for a virtual tile or `--mode image --design SPEC` for a typed image call and independent image check.

A prepared-input driver reads `MERLIN_DISPATCH_CANDIDATES` and, during a trial, `MERLIN_DISPATCH_SELECTION`. Apply the selection and copy `trial_sha256` into `compile.json` as `dispatch_trial_sha256`. The adapter checks acknowledgement and outputs. An interface driver gets the outlined program directly. `dialect/transforms/pipeline.json` orders passes after each conversion.

A custom runner takes the path to a `merlin.dispatch_trial.v1` request with bundle, program, bindings, normalized IR, interface, selection and digests. Print one `merlin.dispatch_measurement.v1` object with matching `trial_sha256`, stable `context_sha256` for compiler, hardware and protocol, positive integer `cycles` and `exact: true` after checking. Record unsupported or incorrect implementations as refusals.

</details>

<details>
<summary>Compare physical implementations</summary>

[Notebook 04](../examples/tutorials/04-fusion-and-dispatches.ipynb) compares two PyTorch captures against CPU goldens on Annotated Spike and traces weight loads separately. [Notebook 02b](../examples/tutorials/02b-dispatch-and-native-validation.ipynb) covers shared weights and rounded BF16 partials. A K113 reduction padded to four K32 steps has three possible partial-retention edges. An FP6 lookup table needs a zero code for padding.

The Atlas MXU1 examples retain BF16 partials over K64 reductions. The Arc adapter includes DMA in core timing. Set `MERLIN_ATLAS_MEASURE_SPEC`, `ATLAS_MODELIR_ROOT`, `ATLAS_ARC_MODEL` and `ATLAS_ARC_STATE` and use the backend's `tools/measure_dispatch.py` as `--dispatch-runner`. The RV64 examples select `verilator` or `verilator-mx`. MX-Gemmini's K64 FP4 and FP6 lookup examples read one E8M0 scale per row or column per K32 group and preserve ordered BF16 accumulation across four mesh windows.

</details>

## Include transition costs in the search

Use `placement.automatic.cost_models[program_key]` only with evidence that a serial decomposition applies. A `merlin.dispatch_serial_costs.v1` model carries `evidence_sha256`, optional `max_states` and ordered `terms`. Scope a term to zero components for fixed work, one for local cost or several for interactions. Each entry gives `options` and `cycles: [lower, upper]`. Account for overlap in the decomposition.

Branch-and-bound prunes once a partial lower bound reaches the incumbent upper bound. Missing entries have lower bound zero and unknown upper bound. The report gives explored states, pruning and remaining gap over enumerated covers. Promotion still requires whole-program execution. Without a model Merlin measures the representative queue directly.

The [source lock](../sources.lock.json) pins the full-model work on fusion cuts (`output_fusion.py`) and whole-program bounds (`global_planner.py`).
