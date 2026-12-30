# Test generation

This package derives tests from a design: operands with exact expected results, PyTorch modules that are captured and placed, and proof capsules for an OOT compiler. Each entry point takes a loaded design or a captured program and writes files that a person, an agent and CI can replay.

## Entry points

From the repository root, write the operands and the exact integer result of one declared case to `test.json`:

```sh
merlin design generate examples/designs/gemmini/spec --case three_panels --out out/scratch/merlin-matrix-case
```

With PyTorch and [model2MLIR](../../../README.md#install-and-try-it) installed, take one module through capture, numerical comparison and placement. This stops before the device compiler:

```sh
merlin design module-tests examples/designs/gemmini/spec \
  --module matmul_edges --seed 11 --require-dispatch --out out/scratch/matmul-edges
```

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
