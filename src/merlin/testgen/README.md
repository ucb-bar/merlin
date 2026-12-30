# Test generation

Start with the evidence you want to produce. Each entry point takes a loaded Merlin design or a captured program. The design CLI writes portable artifacts so an agent, a developer, and CI can replay the same case.

Follow [fusion and dispatch discovery, numerical recipe selection, and OOT capture](../../../docs/fusion-dispatch-quantization.md) from a PyTorch test through workload placement.

| Input and question | Python entry point | CLI and output |
| --- | --- | --- |
| Which shared PyTorch modules survive capture, numerical checks and placement? | [Module suite](modules/suite.py) | `merlin design module-tests` reports unsupported recipes, refusals and checked dispatches separately. |
| What values should a declared exact-integer matrix case produce? | [matmul.generate_matmul](matmul/generate.py), [seeded case drawing](matmul/cases.py) | `merlin design generate` writes operands, expected results and MLIR. |
| Which installed PyTorch overloads match one of the design's mappings? | [support.generate_support](support/generate.py), [registry screen](support/registry.py) | `merlin design support` writes the registry inventory, PyTorch exports, model2MLIR programs, candidate reports and replay tests. |
| Does every core ATen operation run, on the device or on the CPU? | [support.core.generate_core](support/core.py), [grading.operators.check_operators](../oot/grading/operators.py) | `merlin design core` writes a program for each core overload with PyTorch's result. `merlin oot check-operators` runs them and prints one row for each operation. |
| Which regions of a supplied program can dispatch, and which have execution witnesses? | [support.dispatch](support/dispatch.py), [support.coverage](support/coverage.py) | `merlin design dispatch` and `merlin design coverage` enumerate placement choices and join observed executions to regions. |
| What should be sampled from an application? | [workload capture](../compiler/quantization/workload.py), [site selection](workload/sections.py), [family profiles](workload/families.py) | `merlin design workload` creates a frontend input. `capture` captures an app-defined workload. `family-profile` counts witnessed geometries in supplied captures. |
| How do I prepare the same operator and workload corpus for a study? | [Corpus builder](workload/corpus.py) | `merlin design corpus` takes a trusted workload selection manifest, a development capture, and any additional declared captures. It writes verified PyTorch bundles, section coverage, and checked interfaces. |
| How do I check selected panels of a real contraction? | [Contraction-case builder](workload/contraction_case.py) | `merlin design contraction-case` takes a capture, source site, mapping, and panel offsets. It writes the encoded tensors, independent CPU goldens, and the lowered interface. |
| How does quantization affect the captured program? | [quantization.dataflow](quantization/dataflow.py), [quantization.search](quantization/search.py), [calibrated exits](quantization/calibrated_exit.py) | `merlin design quant-dataflow` reads a captured graph. `quant-search` checks candidate observer profiles and records their results. |
| Which equivalent tile or readout programs can we exhibit? | [eqsat.generate](eqsat/experiment.py), [row-packing experiment](eqsat/rows.py) | `merlin design eqsat` writes the e-graph, alternatives, and proof artifacts for the chosen rule. |
| How do I publish the applicable tests together? | [capsules.write_capsules](capsules/generate.py), [proof writer](capsules/proofs.py) | `merlin design capsules` writes the suite under the OOT repository's `tests/capsules/`. |

## Sweep a frozen compiler

Keep the compiler fixed and use a separate seed after selection. For example, with reviewed RTL facts and a pinned image runner, run

```sh
MERLIN_EVAL_SEED=379 merlin design study-panel examples/designs/atlas/spec \
  --facts "$MERLIN_RTL_FACTS" --image-runner "$MERLIN_IMAGE_RUNNER" \
  --out out/scratch/study.json --emit-dense-sweep out/scratch/sweep
merlin oot grade-images "$COMPILER" --design examples/designs/atlas/spec \
  --panel out/scratch/sweep/image-panel.json --out out/scratch/sweep-result
```

Each curve changes one dimension about a single tile. The K curve crosses the capacity for both operand strips.
`sweep.json` records useful and padded MACs, storage, and omitted points. Storage estimates describe residency.
Measure traffic from execution. Some shapes recur in development, so report these curves separately from unseen grids.

For the small development set use `--emit-timing-witnesses` in place of `--emit-dense-sweep`.
Where a matrix readout feeds an exact BF16 rectifier, the probe returns the rectified tile.
If the design also supports the return path and a BF16 seed, the same probe adds a second
product with different activations and the same weight. It uses the rectified tile as its
accumulator seed and returns both values. This tests a dependency across three dispatches.
It does not establish that a feed-forward layer, with its scaling and bias, stays on device.

## Run a small test

From the repository root, generate inputs and an exact integer reference in `test.json`.

```sh
merlin design generate examples/designs/gemmini/spec --case three_panels --out out/scratch/merlin-matrix-case
```

With PyTorch and [model2MLIR](../../../README.md#install-and-try-it) installed, check a module through capture, numerical comparison and dispatch placement. This stops before device compilation and execution.

```sh
merlin design module-tests examples/designs/gemmini/spec \
  --module matmul_edges --seed 11 --require-dispatch --out out/scratch/matmul-edges
```

The suite has no list of operations for a design. The matmul mappings give the sizes and formats, and placement compares every computation of a module with the names and formats in `sw.py` and `nums.py`. An operation that is added to the design is found in the same modules without a change here. Every matmul mapping that is not excluded gets its own run of `matmul_edges`, in which placement cannot choose another one. Under `operations`, `report.json` has a status for every mapping:

| Status | Meaning |
| --- | --- |
| `placed` | A checked program uses it. |
| `offered` | It fits a checked program, but placement chose another mapping. |
| `untested` | No checked program has its operation in a form and format that placement finds. |
| `excluded` | The suite cannot build a product for it. `unavailable` has the reason. |

A device rounds in other places than PyTorch. The suite computes every placed float product and vector operation again with the formulas of the design, and a program fails if an error exceeds the limit that `app.py` declares for the mapping. A mapping without a limit has to give equal numbers. The errors are under `device_arithmetic` in `programs.json`. No simulator runs.

Use `--recipe` to bind floating products to a single mapping and quantify the error against the original PyTorch module. Without a recipe, the source uses the formats of the selected product directly.

Module tests that use a calibrated product keep the exported weights and draw calibration inputs with a separate seed. The report records that seed and the whole-output and local errors against the original FP32 module. These metrics describe quantization loss. Bound products still require exact agreement with the quantized program.

For recipes declaring attention scales, the two products on either side of a last-axis softmax use live query, key and value scales per head. The probability exponent can be fixed or computed from the head. Inspect the `qk` and `pv` roles in `sources/<program>/annotations.json`. Softmax and masking retain their PyTorch semantics.

For a complete module on a device-image target, use an evaluator-owned image checker, runner and RTL facts directory. The runner pins the panel at preparation time. This example uses an outlined compiler.

```sh
merlin design module-tests examples/designs/atlas/spec --module relu_feed_forward \
  --mapping mxu1_matmul --recipe tile_dynamic --image-runner "$MERLIN_IMAGE_RUNNER" \
  --out out/scratch/feed-forward
merlin oot grade-images "$COMPILER" --design examples/designs/atlas/spec \
  --panel out/scratch/feed-forward/image-panel.json --out out/scratch/feed-forward-result
```

Set `MERLIN_RTL_FACTS` before both commands and `MERLIN_IMAGE_CHECKER` before grading. Every program must have an exact checked interface and a dispatch. The grader groups adjacent calls, checks every device image against the reference at its output boundary, and checks the final result against the quantized PyTorch capture. It interprets host spans. The reported cycles cover device images only. Compare source accuracy separately in `report.json`.

For plain ATen probes, reuse one capture and placement across image compilers.
Use the same evaluator settings and set `MERLIN_IMAGE_RUNNER_SHA256` to the pinned runner digest.
If the design declares register holds, set `MERLIN_RTL_FACTS` for both preparation and grading.
Rebuild any image panel prepared without a facts digest. The grader rejects missing or changed pins.

```sh
python -m merlin.testgen.qualification.probes "$SPEC" --connected --seed 7 --out "$OUT/probes"
python -m merlin.testgen.qualification.device "$SPEC" "$COMPILER" \
  --probes "$OUT/probes" --out "$OUT/execution"
```

`coverage.json` counts every requested program, including host fallbacks. Only programs with every
requested dispatch placed and executed exactly receive credit. An incomplete run exits nonzero.
Inspect `qualification/report.json` under the capture for placement decisions and
`execution/verification.json` under the grading directory for simulator results.

To keep the placed probes in the development loop, add their image panel when preparing the timing witnesses.
Use the same spec, runner and facts for both. Regrade the paired baseline on this combined panel.

```sh
merlin design study-panel "$SPEC" --facts "$MERLIN_RTL_FACTS" --image-runner "$MERLIN_IMAGE_RUNNER" \
  --out "$OUT/study.json" --emit-timing-witnesses "$OUT/development" \
  --check-panel "$OUT/execution/image-panel.json"
```

Every included program must pass. Only the timing witnesses count toward speedup and its per-case floor.
The same option accepts an image panel from `module-tests`. Keep qualification captures separate.
The original coverage report still counts unplaced requests.

The operator screen exercises a bounded domain. A support report records its shapes, dtypes, positive and negative obligations, and accepted registry calls. Capsule production combines those witnesses with the applicable numerical checks and supplied application phases. The discovery and proof rules live in [the compiler](../compiler/discovery/). Downstream graders use the published cases and workload frequencies. Historical OOT suites can use their original Python import paths through the static re-exports in [_compat](_compat). See the [capsule and replay walkthrough](../../../docs/derivation-capsules.md) for the full frontend and proof-tool setup.

### Check every core ATen operation

Three commands generate the programs and check them. No case file is stored. Run them in the PyTorch frontend environment, with the simulator that the design's `sims/` declares.

```sh
merlin design support examples/designs/gemmini/spec --out "$TMPDIR/derived"
merlin design core --overload aten._fft_c2r.default --out "$TMPDIR/core"
merlin oot check-operators COMPILER_REPO --design examples/designs/gemmini \
  --derived "$TMPDIR/derived" --core "$TMPDIR/core" --out "$TMPDIR/operators" --sandbox
```

`design core` takes the overloads that the installed PyTorch tags `core`, and the ones that `--overload` adds. The calls come from PyTorch's OpInfo samples and their gradients, then from the operator schema. `core.json` holds the call that was chosen for each overload, and the reason for each call that the importer refused. The command exits 1 if an overload has no program.

`check-operators` puts an operation on the device if the derived suite covers it, or if `--device FILE` names it. With that file, every other operation runs on the CPU, and a named one that the suite does not cover fails. A device operation passes only if all its derived programs do, with exact results and within the limit on CPU work. Merlin compiles every other operation without the author's compiler, and the program runs without the accelerator. Integers must be exact. A CPU float may differ by 1e-5 plus 1e-4 of the reference. An uninitialized result (`empty`) is compared by type and shape.

An operation without a program is a failure and keeps its row. On each side the command also corrupts the reference of one passing program, which must then fail because a value differs, not because of a crash or a time limit. It exits 0 only if every operation passes, both corrupted references fail and the compiler passes the code growth check. `operators.json` holds the rows. `--sandbox` hides both suites from the compiler. Add `--unpinned` if your simulator build differs from the design's pinned one.

Use [package_cases](workload/pytorch_corpus.py) to save a PyTorch case, a checked CPU golden, and its lowered `merlin_iface` together. A case supplies its export directory, concrete inputs, and independently computed expected arrays. To capture and replay a whole phase's live section boundaries, run `python -m merlin.testgen.workload.section_replay phase BUNDLE --design SPEC --program PHASE --out DIR` in the PyTorch frontend environment. The command checks both the PyTorch section graph and the connected interfaces. [Experiment prep](../../../examples/tutorials/02-experiment-prep.ipynb) shows how to supply example cases.

To build the CPU section witnesses once and lower them for several targets, run
`python -m merlin.testgen.workload.applications BUNDLE --target SPEC_A OUT_A --target SPEC_B OUT_B` in the same frontend environment. Capture with `m2m capture --keep-exports` or supply an existing export with `--export PROGRAM FILE`. Use `--element bf16` when a capture declares BF16. Each target gets the verified PyTorch witnesses, its own lowering, and an index of the live section signatures. The [Python API](workload/applications.py) also accepts an in-memory PyTorch application and concrete inputs.

Use [captured_contraction](workload/contraction_tiles.py) when a test starts at a contraction inside a saved phase. Select it by FQN, region, or prepared operation index. Then select the source intervals for the tile and pass a backend encoder and an independent CPU golden to `capture_contraction_case`. For shared weights, Merlin checks the encoded bytes before binding the calls to one RHS argument. The Atlas MXU1 example uses its OOT provider to export the sequence of seeded tile calls across K. [Application-derived tile examples](../../../examples/tutorials/02b-dispatch-and-native-validation.ipynb#2-application-derived-tiles)

### Does a broken operator change the answer?

Two checks answer this.

* [Connected probes](qualification/probes.py) zero each computation separately in FX and require a change in the final tensor under exact comparison. Each probe draws from its own seed and fails after 16 unsuccessful draws. This checks sensitivity to zeroing, not arbitrary faults.
* [Local output error](qualification/panel.py) supplements the whole-output tolerance in pre-OOT source qualification. For a design with product tiles, use the minimum declared height and width across mappings. The last window overlaps its neighbor at a short edge. The report saves the largest local error so cached captures can be rescored. Bound recipes still require exact results.

Run `python -m pytest -q tests/unit/test_testgen_qualification.py` with PyTorch and model2MLIR installed.
