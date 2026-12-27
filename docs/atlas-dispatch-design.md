# Atlas dispatch selection for a generated backend

The [SmolVLA generation and performance report](atlas-smolvla-performance.md) covers the subsequent MXU1 workload, AtlasCore checks and measured comparison with handwritten Atlas.

## Automatic placement and host timing

**Goal.** Start from a PyTorch graph, select a legal placement without a supplied plan, and reduce elapsed Shuttle and Atlas cycles for the same outputs. Keep the generated compiler (`8253346457d2`) unchanged throughout this experiment. Use a separate run to test what a newly generated compiler learns.

**Status.** The [phase evaluator](../examples/designs/atlas/experiments/compiler/README.md#host-and-device-timing-for-placed-programs) can outline a live quantized region, place its tiles and feed device results back to PyTorch. [Measured coverage and limits](atlas-test-coverage.md#live-graph-replay) distinguish automatic placement inside one image from the evaluator's explicit choices about grouping. A successful replay alone does not select a winning grouping or measure the host.

The [matched RTL measurements](atlas-test-coverage.md#matched-shuttle-and-atlas-calls) give us a hypothesis. Grouping three pairs of projections by hand cut seven launches to four with the same 630 logical dispatches. Staging live inputs once saved 746,906 of the 827,198 cycles. Staging still took 62% of the grouped time. Those samples cover just 0.0124% of captured SmolVLA product MACs. The first question is whether Merlin can find the same reuse in a real graph. The second is how much time it saves including the work between calls.

### 1. Reproduce the first refusal

Use the [synthetic performance kit](../examples/designs/atlas/experiments/compiler/README.md#synthetic-performance-checks) with `--recipe tile_vpu`. Set `kit` to the prepared directory and `MERLIN_LOOP_WORKSPACE` to the frozen compiler. Keep the existing kit for diagnosis. Prepare a fresh kit after changing the spec, CCA description, frontend or placement code. Check that a second preparation reuses the inputs and that the public compiler command can import xDSL inside the grading sandbox. Recompile and grade on every trial.

```sh
head="$kit/grader/development/performance/attention"
trial=$(mktemp -d "$TMPDIR/atlas-placement.XXXXXXXX")
merlin oot lower "$MERLIN_LOOP_WORKSPACE" --design "$kit/spec" --bundle "$head/bundle" \
  --selected-plan "$head/placed/selected-plan.json" --out "$trial/replay"
cmp "$head/placed/attention/interface.mlir" "$trial/replay/attention/interface.mlir"
merlin oot lower "$MERLIN_LOOP_WORKSPACE" --design "$kit/spec" --bundle "$head/bundle" \
  --out "$trial/automatic"
```

Before the intake change, the single-query replay passed with eight matrix tiles and four scale dispatches. The last command failed with `C06`. Now compare the automatic interface with the saved one. The two-query development case has 16 matrix tiles and eight scale dispatches.

```sh
cmp "$head/placed/attention/interface.mlir" "$trial/automatic/attention/interface.mlir"
```

The following observations describe the original baseline.

| Input | Plan | Observation on the 50 × 163 head |
| --- | --- | --- |
| Logical or packed | Repository default | Mixed FP8 and BF16 rejected before placement |
| Logical quantized graph | Ordered | 48 tiles, no placed scales. The generated softmax matcher rejects the graph. |
| Packed graph | Ordered | 48 tiles and 16 placed scales compile. No partial reuse requested. |
| Packed graph | Saved selection | Same 64 dispatches, 32 retained partials, one verified image |

### 2. Make the quantized graph sufficient

1. Start in the [OOT hooks](../src/merlin/oot/repository/hooks.py) and [pipeline](../src/merlin/compiler/pipeline/__init__.py). Derive ordered intake from the admitted recipe and the compiler's declared `dispatch_ordered` mappings. Respect explicit selections. Keep unsupported types and targets closed. Test the packed input first to isolate this change.
2. Trace `source.pt2` through the generated TorchAO hook, `pytorch/program.pt2`, model2MLIR, and the selected SSA. Compare with [`capture_head` and `_place`](../examples/designs/atlas/experiments/compiler/performance.py). Move only the necessary packing and scale handling into the normal conversion path. The experiment should consume that path. Preserve the full reduction, rounding points, masks, padding, scale restoration and live outputs.
3. Match an eligible QK → softmax → PV region using [dataflow](../src/merlin/compiler/quantization/dataflow.py) and its [numerical recipe](../examples/designs/atlas/spec/nums.py). Scope provenance to that region. A module tag alone cannot authorize VPU softmax. Test an unrelated softmax, an extra consumer, a fully masked row and an unsupported scale. Keep a legal host boundary or report a refusal. Leave FP32 softmax recipes unchanged.

**Pass when** the public head and a head surrounded by other operations lower without a hand-built capsule or a pinned selection. Replaying the automatic selection must reproduce its interface. Check independent BF16 words, guard bytes, issued MXU and VPU work, and absence of an intermediate host round trip. Measure drift from FP32 separately.

### 3. Choose launch boundaries independently of fusion

Follow [tutorial 04](../examples/tutorials/04-fusion-and-dispatches.ipynb). Keep the existing [cover search](dispatch-egraph-plan.md) for logical fusion. First hold that cover and the arithmetic fixed. Use the public `shared_lhs` case to compare two calls with a single image reading the same live activation. Use product, bias and ReLU with `--single-image` to check that changing cuts alone can leave the machine code unchanged.

- Review upstream [group discovery](https://github.com/ucb-bar/merlin/blob/40d974445fc58a4268729a68b64911760206c431/src/merlin/compiler/schedule/program.py) and [binding](https://github.com/ucb-bar/merlin/blob/40d974445fc58a4268729a68b64911760206c431/src/merlin/oot/placement.py). They use outlined calls. Discovery requires producer-consumer connectivity and binding rejects bound tiles. Reuse the ordering, lifetime and port checks for this branch's `merlin_iface`. Add only the missing case of neighboring pure computations sharing an identical live SSA operand.
- Try the largest legal group first and retain a split fallback. Preserve external results, tails, aliases and residency requests. Reject a host barrier, conflicting layout, changed scale domain or overlapping writes. Compile the whole candidate to check ports, storage, registers, instruction memory and timing. Record refusals. The OOT owns physical allocation, DMA and static scheduling.
- Use [`compare_choices`](../src/merlin/compiler/placement/experiment.py) for paired trials and fresh confirmation on the composed result. Verify the selected interface, actual launches and transferred bytes. Avoid summing isolated region costs when a shared image can eliminate traffic. Keep the incumbent on ties, failed verification or regression.

**Pass when** the same input produces both legal alternatives automatically, the winning choice replays, and a case that cannot share an image still executes correctly. Also test an already resident operand. Grouping may save device reads without saving a single host copy.

### 4. Measure a live block before a full model

Use [tutorial 08](../examples/tutorials/08-host-device-ensamble.ipynb), the [graph runtime](../src/merlin/runtime/graph.py), [image receipts](../src/merlin/runtime/device_image.py) and [static driver](../src/merlin/runtime/static.py). Link a projection, attention and a real consumer in one RV64 invocation. Feed each actual output to the next operation. Change the live inputs on the next call to catch stale reuse. Count host work from the linked execution and accelerator work from issued commands. Generic operations in the interface can be absorbed by the backend.

| Comparison | Hold fixed | Measure |
| --- | --- | --- |
| Placement | Frozen compiler, live graph, recipe, residency and memory model | Split, automatic and explicitly grouped control |
| Backend | Identical placements, input and output bytes, host driver and simulator | Generated compiler and handwritten Atlas wherever both accept the contract |
| Transfer | Frozen winner, unseen inputs | SmolVLA block first, then a full phase. Check TinyLlama and ResNet-50 separately. |

Use the [SoC timing contract](../examples/designs/atlas/experiments/compiler/README.md#host-and-device-timing-for-placed-programs). Report setup plus first call and warm time separately. Count packing, intervening host operations, staging, upload, launch through completion, readback and unpacking once. Atlas execution, including DMA stalls, overlaps host polling. Report activity as a diagnostic. Rank by elapsed cycles for equal useful work.

For paper results resolve the [EE290 simulator pin](../examples/designs/atlas/sims/cycle-accurate.json) first. Local build `9c915f250915` is diagnostic. Keep workload timings out of the author loop as in the [Gemmini study](https://github.com/ucb-bar/merlin/blob/40d974445fc58a4268729a68b64911760206c431/examples/designs/gemmini/experiments/compiler/paper-comparison.md). Require independent exact graded outputs and the existing performance promotion gates for a new compiler. Report model quality, coverage and end-to-end latency only at the scope actually evaluated.

## Original MXU0 pilot on `feat/atlas-target`

[Prepare, generate and replay](../examples/designs/atlas/experiments/compiler/README.md#generate-a-compiler-for-selected-atlas-dispatches) with the placed Atlas experiment. It uses the branch's `encoded_isa` path, the existing bundle pipeline and Gemmini's `compare_choices`. The original proposal below refers to migration-only CLI commands and an LLVM stage. Neither is required for this pilot. The selected changes from `refactor/incremental-migration` at `c85824473` cover typed tile recipes, reuse decisions, measurement and replay, the bound-tile interpreter, image linking, grading and sandbox path handling. The Atlas experiment adds register-pair, weight slot, guarded memory and static issue checks.

A clean xDSL starter produced backend `5705152a4f8a` in one accepted author round. Tag `version-1` (`b573515f413f`) adds the Merlin report and reproduction metadata. The generated conversions own tiling for a single physical tile, register and weight-slot assignment, DMA and scheduling. They have no handwritten compiler dependency. The original manually optimized backend was excluded. A prior trial using an incorrect two-instruction check per vector operation was discarded. Each BF16 vector instruction operates on a register pair.

The fresh run passed six development and six qualification checks. Replaying the frozen backend with new model2MLIR bundles and new site IDs reproduced all ten image binaries. The standard pipeline keeps the unrolled recurrence and rounded casts visible for ordered placement. It verifies each selected program against the CPU golden. Exchanging reuse images or replaying plans on the wrong capture failed as expected.

| Selection | Logical regions or tiles | Device launches | Retired instructions | Penguin device cycles |
| --- | ---: | ---: | ---: | ---: |
| Product │ bias │ ReLU | 3 | 3 | 100 | 10,892 |
| Product │ bias + ReLU | 2 | 2 | 74 | 7,806 |
| Product + bias │ ReLU | 2 | 2 | 78 | 7,804 |
| **Product + bias + ReLU** | **1** | **1** | **52** | **4,718** |
| Two products, separate weight pushes | 2 | 1 | 60 | 5,221 |
| **Two products, one retained push** | **2** | **1** | **59** | **5,194** |

Of 13 legal groupings including host execution, the four all-device groupings have comparable device-only timings. Three alternating pairs per alternative and three fresh confirmation pairs selected full fusion (2.31× versus split) and retention (27 cycles saved). Both decisions repeated on held-out data. The handwritten control below ran in 5,090 cycles on the same paired inputs, about 2% faster than the generated retained case. Handwritten fusion parity remains unmeasured.

The pilot measured a 32×32×32 MXU0 product in strict Penguin. The host packed weights, linked images and widened the final result. K=64 and 33×34×35 tails had CPU placement and reference coverage only. The subsequent [MXU1 study](atlas-smolvla-performance.md) exercised larger reductions and live inputs from a full policy trajectory.

## Original proposal

Use Merlin's existing search to choose a legal grouping of operations (a *cover*). Give the compiler one verified `merlin_iface` program per trial. Require the generated compiler to implement that choice, then measure it. A smaller number of dispatches is a reason to try a plan. Correctness and measured execution determine whether to keep it.

The first experiment needs **one existing capture, two selections, and one additional grading assertion**. It exercises weight reuse. The first fusion experiment uses the existing ordered matmul → column bias → ReLU capture. It needs a small extension to the dispatch interface.

## Ownership

| Component | Decision or output |
| --- | --- |
| model2MLIR and test generation | Capture source operations, types, operand identity and ordered outputs. Save independent CPU goldens. |
| Merlin | Discover legal regions, compare compatible covers, select reuse, outline the chosen operations and connect live values across boundaries. |
| Generated OOT | Lower the given operations into target instructions. Choose physical tiling, weight slots, registers, spills, transfers, overlap, waits and static issue times. Emit the image, typed buffer ABI and compilation receipt. |
| Trusted evaluator | Check the selected interface against execution, compare every output and guard, and measure the same workload on each candidate. Handwritten Atlas provides a private performance reference. |

The search runs outside the generated compiler. A compiler revision is fixed during a comparison. The agent can improve that compiler between rounds. Each new revision must qualify again. [Gemmini walkthrough](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/examples/tutorials/04-fusion-and-dispatches.ipynb) · [Previous baseline audit](atlas-dispatch-interface-audit.md)

## 1. Prove the generated compiler follows a selection

Use the Atlas pilot from `refactor/incremental-migration` at `c85824473`. Its xDSL scaffold uses `input=merlin_iface` and `author_lowering=true`. The spec supplies tile and ISA definitions. The author implements the conversions and scheduling. Keep the existing provider restriction, private evaluator inputs and independent qualification captures. [Pilot configuration](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/examples/designs/atlas/experiments/compiler/run-pilot.json) · [Compiler driver](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/src/merlin/oot/repository/driver.py#L24)

1. Publish one `shared_rhs` bundle with `merlin oot dispatch --publish`. It contains two different 32×32 FP8 activations, one shared weight argument and two ordered BF16 results. Use the catalog's baseline interface and replay the advertised `retain_weight` choice with `--choice`. Derive the ID from this catalog each time. [Existing test generator](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/src/merlin/testgen/workload/corpus_cases.py#L24)
2. Give `prepare-image-panel` two named entries pointing at the same bundle and program, each with its own interface. Both contain two `merlin_iface.tile` operations reading the same SSA weight. Only the second requests `merlin_iface.tile_reuse` from tile 0 to tile 1. Use different input bytes for the held-out pair. [Catalog replay](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/src/merlin/oot/repository/dispatch_catalog.py#L218)
3. Compile each interface through the candidate's declared entry point. Keep the declared input → tile → ISA → LLVM conversion chain. Use the existing finalization hook to return `program.bin`, `abi.json` and `compile.json` with the input, design, ISA, image and ABI hashes and stage records. Require `emit_image_call` and `load_image` to validate the binding. A compiler's declaration of reuse is insufficient evidence. [Image linking](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/src/merlin/runtime/device_image.py#L97)

### The missing Atlas assertion

Pass the verified interface to the evaluator-owned image checker alongside the signature. Today `grade-images` supplies the signature, which is identical for both selections. Derive the expected edge from the interface. Use the experiment’s pinned RTL facts and the existing Atlas command analysis to follow issued instructions through halt and check DMA retirement.

Track the last weight push to each slot by **execution sequence**, since a loop can execute a program counter multiple times. Associate each MXU0 product with the push it actually consumes. Reject an incomplete path, missing producer or overwritten retained weight. [Image grader](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/src/merlin/oot/grading/image_panel.py#L199) · [Issued events](../examples/designs/atlas/experiments/compiler/grader/grade.py#L101) · [Atlas slot check](https://github.com/ucb-bar/atlas-mlir/blob/9aa17af235aeb3bce4bea1f409fb608cc9b1e025/tools/compile.py#L83)

| Request in this paired test | Required physical behavior |
| --- | --- |
| Separate pushes | Two products consume two distinct push events. Reusing a slot after a fresh push is legal. |
| Retain weight | Two products consume the same push in the same slot. |

Check both result buffers in order, unchanged inputs, poisoned outputs, memory guards, completion and strict scheduling in Penguin. Reject the trial before scoring if any check fails. Keep the existing negative SSA test for two distinct weight arguments. The push-count requirement belongs to this controlled experiment. A weight push is an on-chip operation and has a different cost from a DRAM load.

### Control experiment

Publishing the application-backed `shared_rhs` capture yielded two device sites, one residency choice and zero alternative covers. Both interfaces passed the CPU check. I compiled the selected interfaces with the migration frontend and the full `ae8581f8` handwritten scheduling pipeline. Merlin’s command analysis agreed with Penguin’s trace. [Handwritten pipeline](https://github.com/ucb-bar/atlas-mlir/blob/ae8581f850a7d6170f4187b8fc056ca119c5808b/docs/native-merlin-binding.md) · [Penguin revision](https://github.com/ucb-ee194-tapeout/penguin-perfmodel/tree/2bfb6b41e91940bfbea4ce596a665b2ccf669636)

| Handwritten image | Weight pushes | DRAM loads / stores | Retired instructions | Launches | Device cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate | 2 | 3 / 2 | 72 | 1 | 5,090 |
| Retained | 1 | 3 / 2 | 70 | 1 | 5,090 |

I ran the opposite image against each request’s inputs and golden. Both passed the output and memory checks. The handwritten slot verifier rejected both mismatches. Repeat this substitution inside the trusted checker test so a receipt hash failure cannot mask a broken physical check.

## 2. Let Merlin measure a fixed candidate

Use `merlin oot dispatch --runner` with the existing `DispatchRunner` protocol. Factor the single-case compile and evaluation out of `image_panel.grade` so grading and the runner call the same sandboxed `probe.compile` path. The runner supplies the selected repository, verified interface and capture. Only the interface and compile context reach the compiler. The current Atlas adapter calls the handwritten compiler directly and measures Arc. Keep that reference separate. [Measurement adapter](https://github.com/ucb-bar/atlas-mlir/blob/9aa17af235aeb3bce4bea1f409fb608cc9b1e025/tools/measure_dispatch.py#L20) · [Paired search](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/src/merlin/compiler/placement/experiment.py#L46)

- Validate the trial's capture, interface and design hashes, selected edges and normalized argument layouts. Return the existing measurement receipt with the trial hash, exactness, device cycles and a stable context hash covering compiler revision, settings, hardware, checker and runner. An unsupported or incorrect selection fails its required grading case and cannot win a timing comparison.
- Use `compare_residency` for tile reuse and `compare_choices` for covers. Alternate baseline and candidate runs, compare median paired cycle ratios, then confirm the combined winner on fresh runs. Keep the incumbent on a tie. I passed the two fixed handwritten images through `compare_residency` with three alternating Penguin pairs. All six runs took 5,090 cycles and Merlin returned `baseline_retained`. Replay `selected-plan.json` against the same program. Rediscover options for a changed graph.
- Compare the qualified compiler with handwritten Atlas on the same panel, ABI, runner and timing scope. Regenerate reference receipts with `--full-pipeline` at `ae8581f8` in place of the pilot's `8ee175c8` pin. Report per-case cycles and speedup on held-out inputs. This comparison measures the device image. A full-model claim also requires host execution, transfers, launches and final graph outputs.

## 3. Make a real floating-point cover executable

Start with the 32×32×32 `ordered_bias_relu` witness. Merlin already finds four all-device groupings in virtual replay. Vertical bars below mark values crossing a logical region boundary. The same input and golden serve all four choices.

| Grouping | Logical regions | Intermediate BF16 values crossing regions |
| --- | ---: | --- |
| Product │ bias │ ReLU | 3 | Product, biased result |
| Product │ bias + ReLU | 2 | Product |
| Product + bias │ ReLU | 2 | Biased result |
| Product + bias + ReLU | 1 | None |

First grade the two endpoints. Check all four at the interface level. Expose a choice to timing only once the compiler can execute every region it requires. [Existing cover test](../tests/integration/contracts/test_finite_dot.py#L489)

### Minimal interface extension

Use the existing `merlin_iface.dispatch`, `matmul`, `commit` and `yield` operations. Add one opt-in form, proposed as `dispatch_ordered`, to distinguish this arithmetic from the integer forms. Require a declared mapping and verify its contract digest against the selected design. Limit the first form to one rank-two product with an optional exit, or the corresponding vector-only suffix. The current form classifier would mistake a BF16 exit for an integer commit. Gate both discovery and import on this capability. Keep the existing `dispatch_tile` path for bound calls. The following is abbreviated proposed IR for the fully fused choice.

```mlir
%y = merlin_iface.dispatch(%A, %W, %bias) {
  ^bb0(%a, %w, %b):
    %p = merlin_iface.matmul(%a, %w)
    %r = merlin_iface.commit(%p, %b) {epilogue = ["bias", "relu"]}
    merlin_iface.yield %r
} {unit = "atlas", mapping = "mxu0_matmul", contract_sha256 = "..."}
```

For a split, use an empty commit to export the product. A following region takes that BF16 result as a block argument and commits only its selected stages. A vector-only region uses the parent mapping's verified vector bindings and issues no matrix product. Emit the optional bias operand exactly where bias executes. Preserve the final source widening to FP32 outside the BF16 region.

For the first physical comparison Merlin outlines each selected region as a typed function, passes it through the same OOT entry point, and links live outputs to the next call. This makes the selected boundaries observable without trusting the compiler to report them. Verify that the split program passes the actual BF16 intermediate to its consumer and the fused program computes the exit in the selected region. A dispatch can contain multiple instructions or require multiple starts. Record each invocation from the runner.

| Existing code | Smallest required change |
| --- | --- |
| [Capture](../src/merlin/testgen/support/generate.py) and [packaging](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/src/merlin/testgen/workload/pytorch_corpus.py) | Package the existing export, typed operands and independent golden as a bundle. Restore FP8/BF16 views from stored words and preserve the existing bitcast decomposition on conversion. |
| [Discovery](../src/merlin/compiler/discovery/virtual.py) and [placement](../src/merlin/compiler/placement/__init__.py) | Share the stage matcher between virtual replay and device placement. Enter the completed product, bias and activation roots into the existing site menu. Use covered operations for overlap checks. Admit a device alternative only after proving the ordered recurrence, input domain and vector bindings. Keep input-dependent evidence scoped to checked bytes. A reusable lowering requires an admitted recipe or a runtime guard with fallback. Keep unsupported operations on the host or refuse a forced choice. Collapse alternatives differing only in physical block size. |
| [Outliner](../src/merlin/compiler/interface/materialize.py), [verifier](../src/merlin/compiler/interface/__init__.py) and [forms](../src/merlin/oot/repository/forms.py) | Carry selected sites, typed block arguments, result order and the exact epilogue. Filter the catalog by compiler support and recheck the emitted form. Preserve every external use or decline fusion. Enforce the existing integer rules for integer dispatches. |
| [Independent interpreter](../src/merlin/verification/interface.py) | Evaluate the typed body with the existing [ordered product and vector references](../src/merlin/verification/design_reference.py). Compare stored bits with both source and capture. |
| [Runtime](../src/merlin/runtime/graph.py) and [Atlas ABI checker](https://github.com/ucb-bar/atlas-mlir/blob/9aa17af235aeb3bce4bea1f409fb608cc9b1e025/tools/check_compiled_tile.py#L178) | Bind each selected region through the existing typed image call and graph executor. Admit the BF16 column vector and split BF16 inputs by role. Check intermediate bytes at materialized boundaries and execute the final widening. Count actual device starts independently of logical regions. |

**Atlas arithmetic.** Use physical `A[M,K]` and `W[N,K]`. Start at positive zero, consume K in order and round each accumulated sum to BF16 nearest-even. Add the BF16 column bias once after the final K term, round the sum in FP32 and keep bits 31–16. ReLU clears negative values including negative zero. The existing integer bias preload would change this arithmetic. For K=64, continue the live MXU0 accumulator with the declared next-product operation. MXU0 has no arbitrary BF16 seed load. For tails, pad with positive zero and crop to the logical extents. [Atlas mappings](../examples/designs/atlas/spec/sw.py) · [Vector rules](../src/merlin/contracts/numerics/recipes.py#L181)

## Integration order and acceptance

1. **Use migration as the common implementation.** Prepare the paired run at `c85824473` with its existing pilot. Bring its bound-tile placement and reuse, dispatch catalog, image linking, grading and study configuration forward together. A dry merge into `feat/atlas-target` at `daa4fc3f4` found 26 conflicting paths. Keep this branch’s ordered recognition, virtual replay and vector arithmetic when reconciling those files. The historical prepared-input experiment stays a reference.
2. **Reconcile the spec before regenerating artifacts.** Migration rejected the branch's `public/vector.py` import and the exported `vector_bindings` field. Preserve the branch's [loader](../src/merlin/contracts/io.py) and [vector validation](../src/merlin/contracts/model.py) alongside upstream storage resources and MXU0 domain declarations. The two design hashes differ even though their MXU0 tile contract hashes match. Regenerate the scaffold, recipes, captures, catalog, panels and reference receipts from one selected design.
3. **Qualify a fresh compiler.** Require both reuse variants, the swapped-image rejection, strict Penguin execution and independent held-out outputs. Then exercise the four covers, K=64, the 33×34×35 M/K/N tail and the live-intermediate rejection using existing witnesses. Run the existing Gemmini integer and MX-Gemmini bound-tile regressions. Qualify the agent’s own output at a recorded revision.

The first run establishes selection compliance on MXU0. Performance parity requires measured results against the pinned handwritten reference. Extend to MXU1 and complete applications after the ordered MXU0 and vector boundary passes these checks.
