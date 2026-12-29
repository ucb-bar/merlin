# Check a compiler optimization

Start with the same source, inputs, arithmetic, ABI and timing engine. For a shared weight, look for three things in order. Did both outputs survive? Did the executable load the weight fewer times? Did the whole program finish sooner?

```text
load W → A × W → Y           ┌→ A × W → Y
                         load W
load W → B × W → Z           └→ B × W → Z
```

A compiler can save loads and still lose cycles by fencing after every partial sum. Count both. The [dispatch example](dispatch-selection.md) separates choosing a legal region from measuring it.

## Review the compiler

Use the [bundled INT8 capture](lowering.md) to generate the first three files below. The remaining records come from a native backend using Merlin's call ABI.

| File | Check |
|---|---|
| `interface.mlir` | Find the host entry, each outlined call and all consumers of each result. |
| `program-schedule.mlir` | Match the ordered SSA edges, host effects and device ports to the placed program. |
| `lowering.json` | Verify pass order, options, implementation digests and before/after IR. |
| `program-schedule-lowering.json` | Match the ordered host calls to the original graph and the device code identity. Re-establish the payload after any change to host arithmetic. |
| `assembly.json` | Follow phase objects and their proofs into a linked session. |

```sh
merlin schedule program PLACED --schedule SCHEDULE --out DIR
```

Rebuilding the graph catches reordered opaque effects and substitutions of same-shaped results. A numerical replay checks the computation on the supplied inputs. Both checks matter.

## Schedule a device region and check what ran

```text
placed program ─┬─→ host graph ────────────────────────────────┐
                └─→ device region + hardware facts             │
                             ↓                                 │
                       schedule.plan                           │
                             ↓                                 │
                    counted commands → SCF → target object ────┤
                                                               ↓
                                                  link → run → trace
```

`schedule.plan` sets geometry, storage bases and issue order. [Counted commands](../src/merlin/compiler/schedule/commands/ir.py) bind operands, loops, storage and completion to the machine model. [SCF lowering](../lib/transformations/target/common/loops/scf_commands.py) emits `commands.mlir` with Arith indices and Func calls. The saved `command-plan.txt` supports replay.

In an xDSL OOT with `commands,isa` levels, `dialect/transforms/pipeline.json` orders target passes. Library and custom passes must preserve load-to-consumer dependencies, every K contribution, output stores and the host's typed buffer bindings.

Use the compiler’s commands-level MLIR on either side of a pass.

```bash
merlin schedule products after.mlir --before before.mlir --design examples/designs/gemmini/spec
```

For each verified routine, compare `tensor_payloads` with `before.tensor_payloads`. Each transfer contributes its logical payload, including repeated reads. A wider load can reduce transfer count while moving the same bytes. Retaining an input can also reduce bytes. Cache traffic and elapsed cycles need separate measurements.

With scheduling and ablation enabled, `oot_compare(without="pass_name")` also checks the final commands after all later passes. Each changed tensor reports `[without, with]` pairs of transfers and bytes per invocation. A load count of `[4, 2]` with `[960, 960]` bytes means fewer issues for the same payload. Use the paired cycles and exact outputs to decide whether to keep the pass. A changed product or missing receipt leaves this comparison unavailable.

`schedule verify` checks the decision grammar and optional placed source. Lowering rechecks storage, arithmetic and command counts. A completion wait must cover the actual producer, its operands and its channel. A partial drain leaves an outstanding transfer’s rows protected. Host visibility needs a separate guarantee.

The maintained Gemmini mixed path admits static rank-two signed INT8 products with raw INT32 outputs and an addressable accumulator. Other regions can take dedicated convolution, readout or host paths. The generated command planner below supports additional forms.

[Notebook 05](../examples/tutorials/05-scheduling-dialect.ipynb) follows a placed contraction through native execution. On a traced invocation, match the declared encodings, arguments, offsets, loads, products, stores and fences. Evaluate branches and loops on those same inputs to derive the expected call sequence. A functional trace checks the issued instructions. Annotated Spike reports modeled cycles only for a complete counter window.

## Development and release gates

Use visible inputs to develop a compiler rule. Verify the combined revision, freeze it, then open held-out inputs. A fresh compiler study starts with no target lowering. A focused comparison starts both authors from the same qualified compiler.

### Verify a CCA citation

Expert analysis is optional. Scheduling works from the placed graph and hardware contracts. When `cca_analyze` suggests a strategy, keep the citation with the policy source location and emitted evidence.

```sh
merlin cca verify-citation "$ANALYSIS_JSON" --broker-log "$AUTHOR_LOG" --citation "$CITATION"
```

This binds the lift, expert source, catalog origin and hint to the evaluator's `broker/author.jsonl`. It establishes what the author received. The new program still needs its own legality and timing checks.

<details>
<summary>Unknown branches and transfer between designs</summary>

`merlin cca explore` bounds replay count, assumptions per path and steps. Repeated comparisons reuse constraints, register copies keep their identity and loads create new values. Unknown indirect targets stop the walk. A trace identifies the path actually taken.

`merlin cca analyze --transfer --destination-spec SPEC --destination-program PREPARED_MLIR` compares different design digests. A source lift suggests a movement pattern. Destination discovery matches its own program and spec. The citation binds both. An empty candidate list is a valid outcome.

</details>

### Check the algebra behind a candidate

For a shared immutable weight, `concat(AW, BW) = concat(A, B)W` row by row. [Lean](../src/merlin/compiler/discovery/proofs/Dispatch.lean) can establish the ordered arithmetic. [Guarded rewrites](equality-saturation.md) enumerate equivalent forms. [Translation validation](oot-repository-format.md) and command replay must still establish input pointers, result addresses and store completion.

### Inspect a reusable strategy

```sh
merlin lib transforms examples/designs/gemmini/spec --strategies systolic
merlin schedule program PLACED --group-candidates
merlin schedule program PLACED --group 0 --group 1 --group-ports
```

| Pattern | What must hold |
|---|---|
| [Shared weight panels](library.md#scheduling-and-pass-selection) | Fit a complete reduction per column panel. Check the counted body and remainder. |
| [Joined rows](../lib/transformations/target/systolic/shared_operands/row_join.py) | Fit live rows into one M tile with full K. Preserve independent pointers, partial-row transfers and completion. The Gemmini backend can fall back to streaming. |
| [Connected group](../src/merlin/compiler/schedule/program.py) | Keep adjacent dispatches in one nonrepeated block. Preserve exported results in producer and result order. A host step closes the group. |

Independent projections sharing a weight need the first two strategies. A connected group needs a producer/consumer path, which can include parallel producers joined by a later operation. The bounded menu uses lexical dispatch indices. Inspect exported and private ports before requesting physical residency.

<details>
<summary>Control flow, tensor ownership and separate result lifetimes</summary>

| Placement option | Checked scope |
|---|---|
| `conditional` | Consider contraction, elementwise and declared region mappings inside `scf.if`. Keep the `scf.if` predicate, captures and ordered yields. Use separate static outputs in the owning branch. A yielded value remains exported even if a group member also reads it. |
| `loops` | Bind original `scf.for` bounds, scalar carries and yields. A raw rank-two product may borrow invariant entry matrices and reuse a scratch output after all local scalar reads. The host owns conditional execution. |
| `tensor_loops` | Copy one entry matrix into an owned carry. Stage a pure elementwise input. Write the product separately, then update the carry after synchronous completion. A conditional may also keep the old carry. |

Replay the exact harness inputs. One lexical call can execute zero or many times. Check every dynamic call and the selected branch's local SSA ports. Automatic timing search and tile residency use unconditional schedules. Unsupported nested loops, extra carries and live local allocations stay on the host. With proven ownership, host lowering may also write the original contraction to the separate output. Otherwise it keeps the original recurrence.

An Atlas [BF16 quantizer](../examples/tutorials/01a-nums-to-torchao.ipynb) produces E4M3 bytes and a signed exponent. Its Linalg body reduces finite magnitudes, computes the exponent and broadcasts the bounded pack shift. Check both host results against PyTorch. The paired-result matcher compares typed edges after removing provenance and interning constants. The isolated image check covers both outputs and the zero-padded exponent DMA prefix. A connected image must preserve both lifetimes, deliver both values to the same MXU consumer and restore scale after the last reduction.

</details>

## Schedule a transfer region

```sh
merlin schedule dma INPUT --pipeline --external-buffers-disjoint --out DIR
```

Assert external disjointness only when known. `--pipeline` applies the upstream Affine pipeline. Merlin lowers to SCF and MemRef and checks bounded byte ranges, dependencies and matching DMA tags. Alternatively, `--overlap` tries up to 16 candidate moves in lexical order after Affine lowering. It may move an independent load before an earlier wait. The [rewrite](../src/merlin/compiler/schedule/dma_pipeline.py) records refusals and preserves order if none qualify. `--host` executes eligible copies synchronously.

| Realization | Scope |
|---|---|
| Atlas OOT | Allocate aligned VMEM, bind live tags to channels, verify the image against ISA and CIRCT effects. For matrix/vector chains, match the complete BF16 sign and E4M3 pack body, preserve observed intermediates and check the pack scale register. |
| Gemmini OOT | A separate path handles contiguous aligned INT8 rows through scratchpad. Each wait becomes a full fence. Replay checks native operands and gsim checks the linked program. Scratchpad readout can lack Annotated Spike timing. Arbitrary DMA and cross-dispatch async completion remain outside this path. |

### Convolutions, biases and scaled output in the shared command pipeline

Try the generated reference compiler with a configured cycle model. Manifest generation probes whether the design supports each family.

```sh
merlin oot new out/commands --target gemmini --flavor xdsl \
  --levels commands,isa --input merlin.placed --design examples/designs/gemmini/spec
merlin oot run out/commands --families dispatch_scale,dispatch_bias_relu_scale \
  --count 6 --seed 117 --max-dim 45 --fidelity cycle-approx \
  --design examples/designs/gemmini --keep --out out/checks
```

The [window planner](../lib/transformations/target/systolic/dense/windows.py) treats a matrix product as a one-tap convolution. A 3 × 3 window has nine taps.

```text
for each block of output positions and filters
    initialize sums with bias or zero
    for each channel tile
        load the required pixels
        for each tap and filter tile
            hold the weights and accumulate each valid pixel
    store with the selected readout
```

Skip zero padding. One store can combine columns only when their scale agrees. Check each pixel's contribution exactly once and preserve bias, scaling and ReLU. The planner declines missing accumulator access, an impossible block size or an output with neither a pixel nor an initial bias.

<details>
<summary>Overlap, cost estimates and the limits of a measured choice</summary>

A shared operand can load once before the blocks. `dense.overlap_loads` advances independent loads by one step. Alternating halves of the accumulator and, when appropriate, image rows lets the device store part of block 1 and load part of block 3 during block 2. A one-tap plan can combine adjacent filter tiles in a wide store.

The planner estimates overlapped work using the longer of compute and transfers plus one quarter of transfer cost. This is a heuristic. In the earlier FPGA comparison, moving the same bytes in 64-wide rows instead of 16 saved 31% of load cycles and 42% of store cycles. Across 53 plans for 14 ResNet-50 layers and two large products, estimated cycles were within 16% of the timing model. The selected plans for those layers were within 5% of the fastest measured choice. The 196 × 2304 × 256 product was 18% slower than its best choice. The estimate omitted contention between loads and products on the same bank. Recheck each new design and geometry.

</details>

<details>
<summary>Residual addition and pooling</summary>

[Residual addition](../lib/transformations/target/systolic/elementwise/sums.py) needs loads that add into partial sums. Initialize rows with the first widened input, or an offset followed by that input. Fence if loads may complete out of order. Add the second input and saturate to bytes. A `saturating_sum` mapping admits `dispatch_elementwise`. Check each byte contributes once.

[Maximum pooling](../lib/transformations/target/systolic/elementwise/pools.py) uses `max_pool` stores over bounded row windows. Fill padding with the minimum byte, alternate banks, and check the exact pixel set of each window.

</details>

## Relationship to other scheduling systems

| Reuse | Merlin or backend obligation |
|---|---|
| [Affine](https://mlir.llvm.org/docs/Dialects/Affine/) access maps and DMA | Derive rows, prove overlap and bind physical addresses. |
| [Transform](https://mlir.llvm.org/docs/Dialects/Transform/) handles and rewrites | Recheck the resulting placement against the ABI. |
| SCF control flow and MemRef tags | Preserve captures, ordered effects and device completion. |
| Bufferization views | Verify address space, ranges and ownership. |
| Async tokens | Bind hardware readiness, visibility, last use and queue depth. |
| Shard partitioning and collectives | Supply transport and placement. The [walkthrough](../examples/tutorials/05-scheduling-dialect.ipynb) exercises CPU Async and a separate two-process MPI all-reduce. |
| [Exo 2](https://arxiv.org/abs/2411.07211) cursors and primitives | Check strategy conditions on the placed region. A lifted expert binary can suggest a strategy. |

For rolling convolution, stage the difference between successive affine row sets. Never overwrite a slot with outstanding readers.

```sh
merlin schedule rolling PLACED ROLLING_MLIR --compile-record MIXED_JSON --dispatch INDEX
```

The verifier checks source digest, call, geometry, row stages and ordering. The [Gemmini backend](https://github.com/ucb-bar/gemmini-mlir) checks the physical premises for one unconditional convolution with `compiler.trace_commands --rolling`. Compare image, bias and weight addresses, rows, extents, readout and fences. The synchronous RoCC test covers grouped and ungrouped staging and rejects a one-byte image address change.

## Run a focused comparison

| Question | Study |
|---|---|
| Does checked schedule access help? | [Dense products](../examples/experiments/pilots/scheduling-multi-shape.yaml) |
| Do reusable passes help with scheduling already available? | [Transformation library](../examples/experiments/pilots/transformation-library.yaml) |
| Does expert analysis help a frozen compiler? | [CCA access](../examples/experiments/pilots/cca-on-vs-off.yaml) |

Follow the [experiment setup](../examples/experiments/README.md). Match CPU budgets, public captures, timing baselines, compiler seed and engine pin. For CMake builds expose `MLIR_DIR` or `MERLIN_MLIR_INSTALL` to the author. The grader opens only the selected case in scratch space.

For a frozen continuation, use the prepared receipt and a qualified commit. Generated pilots supply their own seed and omit `--continue-from`.

```sh
merlin agent study "$study" --design gemmini --out "$results" --prepared-inputs "$prep" \
  --continue-from "$functional_run" "$commit" --plan
merlin agent study "$study" --design gemmini --out "$results" --prepared-inputs "$prep" \
  --continue-from "$functional_run" "$commit"
merlin agent study "$study" --design gemmini --out "$results" --prepared-inputs "$prep" --evaluate-frozen
```

`qualify_seed_before_authoring` measures selection tiers before opening the authoring clock. Record that time separately. A qualification error leaves the budget unopened. Resume preserves the original deadline.

Read `results.json`, `stages.json`, broker calls and per-case receipts together. Report time to first verified improvement, accepted revisions, paired cycles and completed coverage. A numerically correct snapshot that misses a speed floor can still inform review. Promotion requires every floor. Keep timeouts visible.

<details>
<summary>Check the runner before interpreting results</summary>

- For saved PyTorch outputs, run `merlin verify "$bundle" --require-unanchored --json "$receipt"`. Anchors help isolate rounding differences. The unanchored comparison checks natural outputs against tolerance.
- With a development grant, exercise `development_witness`, `development_replay` and `development_result` on one public case. Verify ABI, exact results, a matching engine pin, complete timing and command trace. Keep transcripts outside the author workspace.
- For shared projections, compare a three-tile reduction with a tail and a case crossing accumulator capacity. Match traced loads to the actual weight buffer. For convolution, shrink spatial extent while preserving reduction length, then cross the storage boundary for filters after reserving one activation tile.
- `merlin oot sections grade` measures connected blocks with their own initial state. Cutting a block may remove a fusion edge. Use the full linked session for an end-to-end result.

</details>

## Acceptance cases

| Scope | Minimum evidence |
|---|---|
| Expert lift | Provenance, traced operands and effects, unresolved paths, a finding tied to a rule. |
| Region | Exact outputs, shapes around storage and transfer boundaries, executed operands and completion, paired cycles. |
| Connected block | Every live result and host effect, new shapes, transfers and complete block time. |
| Full model | One frozen policy, complete linked execution, host/device attribution, recipe quality reported separately. |
| Transfer to a new design | Recheck arithmetic, layout, resource and completion facts. Record refusals. |

Bind executable, engine pin, input and counter window to the same result. A bounded trace can explain a refusal. Only completed timing gives modeled cycles. RTL or FPGA results qualify their own measured scope.

[Whole model](../examples/tutorials/09-full-model-compilation.ipynb) · [Runtime](../examples/tutorials/10-runtime-and-execution.ipynb)

## Reuse evidence and measured schedule preferences

Lifting and command checks share strided byte footprints and local tile extents. The scheduler resolves the binding from the ISA and RTL facts. A channel wait needs a qualified producer on that encodable channel. Unknown completion scope blocks proof.

A [frozen preference](../src/merlin/compiler/placement/timing_policy.py) needs at least two distinct training coordinates, paired trials and fresh confirmation under the same implementation and runner. Each pair of sample sequences needs at least two measurements per side. Record the input, selected object and engine. Retain a rule only when independent captures beat the required margin. Apply it by shape and resource regime, then recheck legality on every compile.

For the maintained Gemmini backend, `--tune-convolution INPUTS_NPZ GOLDENS_NPZ` produces trial receipts. Freeze them with `python -m conversion.input_to_matrix.convolution_policy`. Compare `--convolution direct_overlap --convolution-policy POLICY.json` with `--convolution direct`. A single raw INT8 dispatch can use `--dense-panel-policy POLICY.json`. Both paths report the realized schedule and keep their baseline when checks fail.

[Paired measurement](../src/merlin/compiler/placement/experiment.py) · [Transformation walkthrough](../examples/tutorials/06-transformations-lib.ipynb) · [CCA walkthrough](../examples/tutorials/07-cca.ipynb)
