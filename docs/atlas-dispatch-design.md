# Atlas dispatch selection for a generated backend

The [SmolVLA generation and performance report](atlas-smolvla-performance.md) covers the subsequent MXU1 workload, AtlasCore checks and measured comparison with handwritten Atlas.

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

**Atlas arithmetic.** Use physical `A[M,K]` and `W[N,K]`. Start at positive zero, consume K in order and round each accumulated sum to BF16 nearest-even. Add the BF16 column bias once after the final K term, round the sum in FP32 and keep bits 31–16. ReLU clears negative values including negative zero. The existing integer bias preload would change this arithmetic. For K=64, continue the live MXU0 accumulator with the declared next-product operation. MXU0 has no arbitrary BF16 seed load. For tails, pad with positive zero and crop to the logical extents. [Atlas mappings](../examples/designs/atlas/spec/public/sw.py) · [Vector rules](../src/merlin/contracts/numerics/recipes.py#L181)

## Integration order and acceptance

1. **Use migration as the common implementation.** Prepare the paired run at `c85824473` with its existing pilot. Bring its bound-tile placement and reuse, dispatch catalog, image linking, grading and study configuration forward together. A dry merge into `feat/atlas-target` at `daa4fc3f4` found 26 conflicting paths. Keep this branch’s ordered recognition, virtual replay and vector arithmetic when reconciling those files. The historical prepared-input experiment stays a reference.
2. **Reconcile the spec before regenerating artifacts.** Migration rejected the branch's `public/vector.py` import and the exported `vector_bindings` field. Preserve the branch's [loader](../src/merlin/contracts/io.py) and [vector validation](../src/merlin/contracts/model.py) alongside upstream storage resources and MXU0 domain declarations. The two design hashes differ even though their MXU0 tile contract hashes match. Regenerate the scaffold, recipes, captures, catalog, panels and reference receipts from one selected design.
3. **Qualify a fresh compiler.** Require both reuse variants, the swapped-image rejection, strict Penguin execution and independent held-out outputs. Then exercise the four covers, K=64, the 33×34×35 M/K/N tail and the live-intermediate rejection using existing witnesses. Run the existing Gemmini integer and MX-Gemmini bound-tile regressions. Qualify the agent’s own output at a recorded revision.

The first run establishes selection compliance on MXU0. Performance parity requires measured results against the pinned handwritten reference. Extend to MXU1 and complete applications after the ordered MXU0 and vector boundary passes these checks.
