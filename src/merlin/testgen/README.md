# Test generation

Start with the evidence you want to produce. Each entry point takes a loaded Merlin design or a captured program. The design CLI writes portable artifacts so an agent, a developer, and CI can replay the same case.

Follow [fusion and dispatch discovery, numerical recipe selection, and OOT capture](../../../docs/fusion-dispatch-quantization.md) from a PyTorch test through workload placement.

| Input and question | Python entry point | CLI and output |
| --- | --- | --- |
| What values should a declared exact-integer matrix case produce? | [matmul.generate_matmul](matmul/generate.py), [seeded case drawing](matmul/cases.py) | `merlin design generate` writes operands, expected results and MLIR. |
| Which ATen operators equal or contain each computation an accelerator may do? | [support.aten](support/aten.py), [support.parts](support/parts.py), [the computations](../contracts/isa/computations.py) | `merlin design aten` compares every functional ATen operator with the NumPy meaning of every computation. It also lowers the operators and lists the computations inside. Needs `model2mlir[coverage]`. |
| Does a device compute what its ISA view says, for every format, size and register setting? | [isa.run_suite](isa/suite.py), [the steps](isa/__init__.py) | `merlin design isa-tests` writes the cases of every operation and their programs. `--run` compares what the functional simulator writes with `nums.py`, and `--aten TABLE` compares it with PyTorch too. |
| Which installed PyTorch overloads satisfy the design's contraction and readout obligations? | [support.generate_support](support/generate.py), [registry screen](support/registry.py) | `merlin design support` writes the registry inventory, PyTorch exports, model2MLIR programs, candidate reports and replay tests. |
| Which regions of a supplied program can dispatch, and which have execution witnesses? | [support.dispatch](support/dispatch.py), [support.coverage](support/coverage.py) | `merlin design dispatch` and `merlin design coverage` enumerate placement choices and join observed executions to regions. |
| What should be sampled from an application? | [workload capture](../compiler/quantization/workload.py), [site selection](workload/sections.py), [family profiles](workload/families.py) | `merlin design workload` creates a frontend input. `capture` captures an app-defined workload. `family-profile` counts witnessed geometries in supplied captures. |
| How do I prepare the same operator and workload corpus for a study? | [Corpus builder](workload/corpus.py) | `merlin design corpus` takes a trusted workload selection manifest, a development capture, and any additional declared captures. It writes verified PyTorch bundles, section coverage, and checked interfaces. |
| How do I check selected panels of a real contraction? | [Contraction-case builder](workload/contraction_case.py) | `merlin design contraction-case` takes a capture, source site, mapping, and panel offsets. It writes the encoded tensors, independent CPU goldens, and the lowered interface. |
| How does quantization affect the captured program? | [quantization.dataflow](quantization/dataflow.py), [quantization.search](quantization/search.py), [calibrated exits](quantization/calibrated_exit.py) | `merlin design quant-dataflow` reads a captured graph. `quant-search` checks candidate observer profiles and records their results. |
| Which equivalent tile or readout programs can we exhibit? | [eqsat.generate](eqsat/experiment.py), [row-packing experiment](eqsat/rows.py) | `merlin design eqsat` writes the e-graph, alternatives, and proof artifacts for the chosen rule. |
| How do I publish the applicable tests together? | [capsules.write_capsules](capsules/generate.py), [proof writer](capsules/proofs.py) | `merlin design capsules` writes the suite under the OOT repository's `tests/capsules/`. |

Run a small case from the repository root with Merlin installed. The command derives the arithmetic from the four design views and writes the expected integer outputs to `test.json`.

```sh
merlin design generate examples/designs/gemmini/spec --case three_panels --out "$TMPDIR/merlin-matrix-case"
```

The operator screen exercises a bounded domain. A support report records its shapes, dtypes, positive and negative obligations, and accepted registry calls. Capsule production combines those witnesses with the applicable numerical checks and supplied application phases. The discovery and proof rules live in [the compiler](../compiler/discovery/). Downstream graders use the published cases and workload frequencies. Historical OOT suites can use their original Python import paths through the static re-exports in [_compat](_compat). See the [capsule and replay walkthrough](../../../docs/derivation-capsules.md) for the full frontend and proof-tool setup.

Use [package_cases](workload/pytorch_corpus.py) to save a PyTorch case, a checked CPU golden, and its lowered `merlin_iface` together. A case supplies its export directory, concrete inputs, and independently computed expected arrays. To capture and replay a whole phase's live section boundaries, run `python -m merlin.testgen.workload.section_replay phase BUNDLE --design SPEC --program PHASE --out DIR` in the PyTorch frontend environment. The command checks both the PyTorch section graph and the connected interfaces. [Experiment prep](../../../examples/tutorials/02-experiment-prep.ipynb) shows how to supply example cases.

To build the CPU section witnesses once and lower them for several targets, run
`python -m merlin.testgen.workload.applications BUNDLE --target SPEC_A OUT_A --target SPEC_B OUT_B` in the same frontend environment. Capture with `m2m capture --keep-exports` or supply an existing export with `--export PROGRAM FILE`. Use `--element bf16` when a capture declares BF16. Each target gets the verified PyTorch witnesses, its own lowering, and an index of the live section signatures. The [Python API](workload/applications.py) also accepts an in-memory PyTorch application and concrete inputs.

Use [captured_contraction](workload/contraction_tiles.py) when a test starts at a contraction inside a saved phase. Select it by FQN, region, or prepared operation index. Then select the source intervals for the tile and pass a backend encoder and an independent CPU golden to `capture_contraction_case`. For shared weights, Merlin checks the encoded bytes before binding the calls to one RHS argument. The Atlas MXU1 example uses its OOT provider to export the sequence of seeded tile calls across K. [Application-derived tile examples](../../../examples/tutorials/02b-dispatch-and-native-validation.ipynb#2-application-derived-tiles)
