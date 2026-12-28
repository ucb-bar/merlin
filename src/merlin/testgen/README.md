# Test generation

Start with the evidence you want to produce. Each entry point takes a loaded Merlin design or a captured program. The design CLI writes portable artifacts so an agent, a developer, and CI can replay the same case.

Follow [fusion and dispatch discovery, numerical recipe selection, and OOT capture](../../../docs/fusion-dispatch-quantization.md) from a PyTorch test through workload placement.

| Input and question | Python entry point | CLI and output |
| --- | --- | --- |
| Which shared PyTorch modules survive capture, numerical checks and placement? | [Module suite](modules/suite.py) | `merlin design module-tests` reports unsupported recipes, refusals and checked dispatches separately. |
| What values should a declared exact-integer matrix case produce? | [matmul.generate_matmul](matmul/generate.py), [seeded case drawing](matmul/cases.py) | `merlin design generate` writes operands, expected results and MLIR. |
| Which installed PyTorch overloads satisfy the design's contraction and readout obligations? | [support.generate_support](support/generate.py), [registry screen](support/registry.py) | `merlin design support` writes the registry inventory, PyTorch exports, model2MLIR programs, candidate reports and replay tests. |
| Which regions of a supplied program can dispatch, and which have execution witnesses? | [support.dispatch](support/dispatch.py), [support.coverage](support/coverage.py) | `merlin design dispatch` and `merlin design coverage` enumerate placement choices and join observed executions to regions. |
| What should be sampled from an application? | [workload capture](../compiler/quantization/workload.py), [site selection](workload/sections.py), [family profiles](workload/families.py) | `merlin design workload` creates a frontend input. `capture` captures an app-defined workload. `family-profile` counts witnessed geometries in supplied captures. |
| How do I prepare the same operator and workload corpus for a study? | [Corpus builder](workload/corpus.py) | `merlin design corpus` takes a trusted workload selection manifest, a development capture, and any additional declared captures. It writes verified PyTorch bundles, section coverage, and checked interfaces. |
| How do I check selected panels of a real contraction? | [Contraction-case builder](workload/contraction_case.py) | `merlin design contraction-case` takes a capture, source site, mapping, and panel offsets. It writes the encoded tensors, independent CPU goldens, and the lowered interface. |
| How does quantization affect the captured program? | [quantization.dataflow](quantization/dataflow.py), [quantization.search](quantization/search.py), [calibrated exits](quantization/calibrated_exit.py) | `merlin design quant-dataflow` reads a captured graph. `quant-search` checks candidate observer profiles and records their results. |
| Which equivalent tile or readout programs can we exhibit? | [eqsat.generate](eqsat/experiment.py), [row-packing experiment](eqsat/rows.py) | `merlin design eqsat` writes the e-graph, alternatives, and proof artifacts for the chosen rule. |
| How do I publish the applicable tests together? | [capsules.write_capsules](capsules/generate.py), [proof writer](capsules/proofs.py) | `merlin design capsules` writes the suite under the OOT repository's `tests/capsules/`. |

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

Without `--module`, the design selects the modules. [`scope.py`](modules/scope.py) reads the mappings and the instruction effects of the specification, and runs the modules that call for one of those operations. Under `operations`, `report.json` has a status for every declared mapping:

| Status | Meaning |
| --- | --- |
| `placed` | A checked program uses it. `instructions` and `placed_in` say what and where. |
| `offered` | It fits a checked program, but placement chose another mapping. |
| `failed` | It only fits programs that did not pass. |
| `unmatched` | Modules call for the operation, but not with the arithmetic and shape of the device. |
| `untested` | No module calls for the operation. |
| `excluded` | The suite cannot test it, for the given `reason`. |

`unmapped_instructions` lists instructions that compute something no mapping offers to the compiler. `undescribed_instructions` lists those whose effect the specification leaves open.

A module with vector operations runs a second time at the size of their tile, for example as `rms_norm_32x8`. The compiler tiles matrix products only, so larger vector operations stay on the host.

A device rounds in other places than PyTorch. The suite computes each `dispatch_device_float` again with the arithmetic of the device, and a program fails if the error exceeds the limit that `app.py` declares for the mapping. The result is in `device_arithmetic` of `programs.json`. This evaluates the specification and runs no simulator. The limit of Atlas's `mxu0_matmul` is provisional: the array counts subnormal FP8 numbers as zero, which costs `log_mel` up to 34 % because most of its weights are below 2**-6.

The operator screen exercises a bounded domain. A support report records its shapes, dtypes, positive and negative obligations, and accepted registry calls. Capsule production combines those witnesses with the applicable numerical checks and supplied application phases. The discovery and proof rules live in [the compiler](../compiler/discovery/). Downstream graders use the published cases and workload frequencies. Historical OOT suites can use their original Python import paths through the static re-exports in [_compat](_compat). See the [capsule and replay walkthrough](../../../docs/derivation-capsules.md) for the full frontend and proof-tool setup.

Use [package_cases](workload/pytorch_corpus.py) to save a PyTorch case, a checked CPU golden, and its lowered `merlin_iface` together. A case supplies its export directory, concrete inputs, and independently computed expected arrays. To capture and replay a whole phase's live section boundaries, run `python -m merlin.testgen.workload.section_replay phase BUNDLE --design SPEC --program PHASE --out DIR` in the PyTorch frontend environment. The command checks both the PyTorch section graph and the connected interfaces. [Experiment prep](../../../examples/tutorials/02-experiment-prep.ipynb) shows how to supply example cases.

To build the CPU section witnesses once and lower them for several targets, run
`python -m merlin.testgen.workload.applications BUNDLE --target SPEC_A OUT_A --target SPEC_B OUT_B` in the same frontend environment. Capture with `m2m capture --keep-exports` or supply an existing export with `--export PROGRAM FILE`. Use `--element bf16` when a capture declares BF16. Each target gets the verified PyTorch witnesses, its own lowering, and an index of the live section signatures. The [Python API](workload/applications.py) also accepts an in-memory PyTorch application and concrete inputs.

Use [captured_contraction](workload/contraction_tiles.py) when a test starts at a contraction inside a saved phase. Select it by FQN, region, or prepared operation index. Then select the source intervals for the tile and pass a backend encoder and an independent CPU golden to `capture_contraction_case`. For shared weights, Merlin checks the encoded bytes before binding the calls to one RHS argument. The Atlas MXU1 example uses its OOT provider to export the sequence of seeded tile calls across K. [Application-derived tile examples](../../../examples/tutorials/02b-dispatch-and-native-validation.ipynb#2-application-derived-tiles)

### Does a broken operator change the answer?

Two checks build on [Graham Anderson’s module tests](https://github.com/ucb-bar/merlin/tree/14cb00f0ffd083767647e1cb046378f805a85137).

* [Connected probes](https://github.com/ucb-bar/merlin/commit/c632b589237bd80f78a3983ba1dc2529284af31b) zero each computation separately in FX and require a change in the final tensor under exact comparison. Each probe draws from its own seed and fails after 16 unsuccessful draws. This checks sensitivity to zeroing, not arbitrary faults.
* [Local output error](https://github.com/ucb-bar/merlin/commit/7bd429faba77cd0b8ee582b750da973beae73d42) supplements the whole-output tolerance in pre-OOT source qualification. For a design with product tiles, use the minimum declared height and width across mappings. The last window overlaps its neighbor at a short edge. The report saves the largest local error so cached captures can be rescored. Bound recipes still require exact results.

Run `python -m pytest -q tests/unit/test_testgen_qualification.py` with PyTorch and model2MLIR installed.
