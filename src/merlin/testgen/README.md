# Test generation

Start with the evidence you want to produce. Each entry point takes a loaded Merlin design or a captured program. The design CLI writes portable artifacts so an agent, a developer, and CI can replay the same case.

Follow [fusion and dispatch discovery, numerical recipe selection, and OOT capture](../../../docs/fusion-dispatch-quantization.md) from a PyTorch test through workload placement.

| Input and question | Python entry point | CLI and output |
| --- | --- | --- |
| What values should a declared exact-integer matrix case produce? | [matmul.generate_matmul](matmul/generate.py), [seeded case drawing](matmul/cases.py) | `merlin design generate` writes operands, expected results and MLIR. |
| What values should a finite FP8 matrix case produce under ordered BF16 accumulation? | [Declared matrix generator](matmul/floating.py) | `merlin design generate` checks the exported source and imported MLIR against the independent FP32 readout. |
| Does a target's quantization capture reproduce its section on the original logical inputs? | [Provider section replay](quantization/section.py) | `merlin design capsules --provider-section OOT MAPPING INPUTS` freezes the operands and compares the regenerated program and tensors. |
| Which installed PyTorch overloads satisfy the design's contraction and readout obligations? | [support.generate_support](support/generate.py), [registry screen](support/registry.py) | `merlin design support` writes the registry inventory, PyTorch exports, model2MLIR programs, candidate reports and replay tests. |
| Which regions of a supplied program can dispatch, and which have execution witnesses? | [support.dispatch](support/dispatch.py), [support.coverage](support/coverage.py) | `merlin design dispatch` and `merlin design coverage` enumerate placement choices and join observed executions to regions. |
| What should be sampled from an application? | [workload capture](../compiler/quantization/workload.py), [site selection](workload/sections.py), [family profiles](workload/families.py) | `merlin design workload` creates a frontend input. `capture` captures an app-defined workload. `family-profile` counts witnessed geometries in supplied captures. |
| How does quantization affect the captured program? | [quantization.dataflow](quantization/dataflow.py), [quantization.search](quantization/search.py), [calibrated exits](quantization/calibrated_exit.py) | `merlin design quant-dataflow` reads a captured graph. `quant-search` checks candidate observer profiles and records their results. |
| Which equivalent tile or readout programs can we exhibit? | [eqsat.generate](eqsat/experiment.py), [row-packing experiment](eqsat/rows.py) | `merlin design eqsat` writes the e-graph, alternatives, and proof artifacts for the chosen rule. |
| How do I publish the applicable tests together? | [capsules.write_capsules](capsules/generate.py), [proof writer](capsules/proofs.py) | `merlin design capsules` writes the suite under the OOT repository's `tests/capsules/`. |

Run a small case from the repository root with Merlin installed. The command derives the arithmetic from the four design views and writes the expected integer outputs to `test.json`.

```sh
merlin design generate examples/designs/gemmini/spec --case three_panels --out "$TMPDIR/merlin-matrix-case"
```

The operator screen exercises a bounded domain. A support report records its shapes, dtypes, positive and negative obligations, and accepted registry calls. Capsule production combines those witnesses with the applicable numerical checks and supplied application phases. The discovery and proof rules live in [the compiler](../compiler/discovery/). Downstream graders use the published cases and workload frequencies. Historical OOT suites can use their original Python import paths through the static re-exports in [_compat](_compat). See the [capsule and replay walkthrough](../../../docs/derivation-capsules.md) for the full frontend and proof-tool setup.
