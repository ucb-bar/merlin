# Test generation

This package derives tests from a design: operands with exact expected results, PyTorch modules that are captured and placed, and proof capsules for an OOT compiler. Each entry point takes a loaded design or a captured program and writes files that a person, an agent and CI can replay.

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

From the repository root, write the operands and the exact integer result of one declared case to `test.json`:

```sh
merlin design generate examples/designs/gemmini/spec --case three_panels --out out/scratch/merlin-matrix-case
```

With PyTorch and [model2MLIR](../../../README.md#install-and-try-it) installed, take one module through capture, numerical comparison and placement. This stops before the device compiler:

```sh
merlin design module-tests examples/designs/gemmini/spec \
  --module matmul_edges --seed 11 --require-dispatch --out out/scratch/matmul-edges
```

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
  --check-panel "$OUT/execution/image-panel.json" \
  --emit-performance "$OUT/qualification" \
  --qualification-check-panel "$OUT/held-out-execution/image-panel.json"
```

Every included program must pass. Only the timing witnesses count toward speedup and its per-case floor.
Prepare the held-out execution panel with a different input seed in a separate directory.
Both options also accept panels from `module-tests`. Preflight rejects shared captures or identical inputs.
The original coverage report still counts unplaced requests.

For a declared BF16 to E4M3 lane with a byte scale, check the unit-scale conversion separately.

```sh
python -m merlin.testgen.qualification.probes "$SPEC" --packing --seed 11 --out "$OUT/pack"
```

Pass `$OUT/pack/image-panel.json` as another `--check-panel`. Use a fresh seed and directory for qualification.
The exported TorchAO conversion must match the declared lane witness byte for byte, including rounding
ties, saturation and lane order. This checks an explicit device interface. It adds no automatic ATen placement credit.

The operator screen exercises a bounded domain. A support report records its shapes, dtypes, positive and negative obligations, and accepted registry calls. Capsule production combines those witnesses with the applicable numerical checks and supplied application phases. The discovery and proof rules live in [the compiler](../compiler/discovery/). Downstream graders use the published cases and workload frequencies. Historical OOT suites can use their original Python import paths through the static re-exports in [_compat](_compat). See the [capsule and replay walkthrough](../../../docs/derivation-capsules.md) for the full frontend and proof-tool setup.

Publish all tests that apply to a design in an OOT repository, under `tests/capsules/` ([Generate tests with proofs](../../../docs/04-derive-tests-and-proofs/generate-tests-with-proofs.md)):

```sh
merlin design capsules --help
```

## Commands and their code

Each row is a `merlin design` command. `--help` lists its options.

| Command | Question it answers | Code |
|---|---|---|
| `module-tests` | Which PyTorch modules survive capture, numerical checks and placement? | [modules/suite.py](modules/suite.py) |
| `generate` | What should a declared integer matrix case produce? | [matmul/generate.py](matmul/generate.py), [matmul/cases.py](matmul/cases.py) |
| `support` | Which PyTorch overloads meet the obligations of the design? | [support/generate.py](support/generate.py), [support/registry.py](support/registry.py) |
| `dispatch`, `coverage` | Which regions of a program can become dispatches, and which were seen to execute? | [support/dispatch.py](support/dispatch.py), [support/coverage.py](support/coverage.py) |
| `workload`, `capture`, `family-profile` | What should be sampled from an application? | [workload capture](../compiler/quantization/workload.py), [workload/sections.py](workload/sections.py), [workload/families.py](workload/families.py) |
| `corpus` | How do I prepare one set of operators and workloads for a study? | [workload/corpus.py](workload/corpus.py) |
| `contraction-case` | How do I check chosen panels of a product from a real model? | [workload/contraction_case.py](workload/contraction_case.py) |
| `quant-dataflow`, `quant-search` | How does quantization change the captured program? | [quantization/dataflow.py](quantization/dataflow.py), [quantization/search.py](quantization/search.py), [quantization/calibrated_exit.py](quantization/calibrated_exit.py) |
| `eqsat` | Which equivalent tile or readout programs exist? | [eqsat/experiment.py](eqsat/experiment.py), [eqsat/rows.py](eqsat/rows.py) |
| `capsules` | How do I publish the tests together? | [capsules/generate.py](capsules/generate.py), [capsules/proofs.py](capsules/proofs.py) |

The rules that find and prove regions live in [the compiler](../compiler/discovery/). [Package tests from an application](../../../docs/04-derive-tests-and-proofs/package-tests-from-an-application.md) covers tests cut out of a captured model, and [Quantization and its effect on fusion](../../../docs/05-lower-a-program/quantization-and-its-effect-on-fusion.md) follows a PyTorch test from capture to placement.

## Does a broken operator change the answer?

A test that passes although an operator is broken checks nothing. Two checks in [qualification/](qualification/) guard against that:

- [Connected probes](qualification/probes.py) zero each computation of a module separately and require that the final tensor changes under exact comparison. Each probe draws its inputs from its own seed and fails after 16 draws without a change. This shows sensitivity to zeroing, not to arbitrary faults.
- [Local output error](qualification/panel.py) adds a per-tile error to the tolerance on the whole output. For a design with product tiles, the tile is the smallest declared height and width over all mappings. The last tile overlaps the one before it, so a short edge cannot dominate. The report keeps the largest local error, so a saved capture can be scored again. Recipes with a declared bound must still match exactly.

```sh
python -m pytest -q tests/unit/testgen/test_testgen_qualification.py
```

The tests need PyTorch and model2MLIR.
