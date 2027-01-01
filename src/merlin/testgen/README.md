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

### Check every core ATen operation

Three commands generate the programs and check them. No case file is stored. `design support` prints each operation whose result differs from PyTorch, and `support.json` lists the calls under `different_results`. The command exits 1 if Merlin read a call wrongly, and not if only model2MLIR's program differs. Run them in the PyTorch frontend environment, with the simulator that the design's `sims/` declares.

```sh
merlin design support examples/designs/gemmini/spec --out "$TMPDIR/derived"
merlin design core --overload aten._fft_c2r.default --out "$TMPDIR/core"
merlin oot check-operators COMPILER_REPO --design examples/designs/gemmini \
  --derived "$TMPDIR/derived" --core "$TMPDIR/core" --out "$TMPDIR/operators" --sandbox
```

`design core` takes the overloads that the installed PyTorch tags `core`, and the ones that `--overload` adds. The calls come from PyTorch's OpInfo samples and their gradients, then from the operator schema. `core.json` holds the call that was chosen for each overload, and the reason for each call that the importer refused. The command exits 1 if an overload has no program.

`check-operators` puts an operation on the device if the derived suite covers it, or if `--device FILE` names it. With that file, every other operation runs on the CPU, and a named one that the suite does not cover fails. A device operation passes only if all its derived programs do, with exact results and within the limit on CPU work. Merlin compiles every other operation without the author's compiler, and the program runs without the accelerator. Integers must be exact. A CPU float may differ by 1e-5 plus 1e-4 of the reference. An uninitialized result (`empty`) is compared by type and shape.

An operation without a program is a failure and keeps its row. On each side the command also corrupts the reference of one passing program, which must then fail because a value differs, not because of a crash or a time limit. It exits 0 only if every operation passes, both corrupted references fail and the compiler passes the code growth check. `operators.json` holds the rows. `--sandbox` hides both suites from the compiler. Add `--unpinned` if your simulator build differs from the design's pinned one.

## Commands and their code

Each row is a `merlin design` command. `--help` lists its options.

| Command | Question it answers | Code |
|---|---|---|
| `module-tests` | Which PyTorch modules survive capture, numerical checks and placement? | [modules/suite.py](modules/suite.py) |
| `generate` | What should a declared integer matrix case produce? | [matmul/generate.py](matmul/generate.py), [matmul/cases.py](matmul/cases.py) |
| `support` | Which PyTorch overloads meet the obligations of the design? | [support/generate.py](support/generate.py), [support/registry.py](support/registry.py) |
| `core` | Does every core ATen operation run, on the device or on the CPU? | [support/core.py](support/core.py), [grading/operators.py](../oot/grading/operators.py) |
| `dispatch`, `coverage` | Which regions of a program can become dispatches, and which were seen to execute? | [support/dispatch.py](support/dispatch.py), [support/coverage.py](support/coverage.py) |
| `workload`, `capture`, `family-profile` | What should be sampled from an application? | [workload capture](../compiler/quantization/workload.py), [workload/sections.py](workload/sections.py), [workload/families.py](workload/families.py) |
| `corpus` | How do I prepare one set of operators and workloads for a study? | [workload/corpus.py](workload/corpus.py) |
| `contraction-case` | How do I check chosen panels of a product from a real model? | [workload/contraction_case.py](workload/contraction_case.py) |
| `quant-dataflow`, `quant-search` | How does quantization change the captured program? | [quantization/dataflow.py](quantization/dataflow.py), [quantization/search.py](quantization/search.py), [quantization/calibrated_exit.py](quantization/calibrated_exit.py) |
| `eqsat` | Which equivalent tile or readout programs exist? | [eqsat/experiment.py](eqsat/experiment.py), [eqsat/rows.py](eqsat/rows.py) |
| `capsules` | How do I publish the tests together? | [capsules/generate.py](capsules/generate.py), [capsules/proofs.py](capsules/proofs.py) |

The rules that find and prove regions live in [the compiler](../compiler/discovery/). [Package tests from an application](../../../docs/04-derive-tests-and-proofs/package-tests-from-an-application.md) covers tests cut out of a captured model, and [Quantization and its effect on fusion](../../../docs/05-lower-a-program/quantization-and-its-effect-on-fusion.md) follows a PyTorch test from capture to placement.

## Which mappings did the modules reach?

The matmul mappings of the design give the sizes and formats of the modules, and each of them gets its own run of `matmul_edges`, unless `--mapping` selects one. Under `operations`, `report.json` has a status and a reason for every matmul, elementwise, move and region mapping:

| Status | Meaning |
|---|---|
| `placed` | A checked program uses it. |
| `offered` | It fits a checked program, but placement chose another mapping. |
| `untested` | No checked program has its operation in a form that placement finds, the compiler repository does not accept that form, or every program that uses it failed its check. For a matmul mapping, the reason comes from its own run. That run refuses the other mappings itself, so the reason can also name `backend_capability`. Without `--compiler`, no region is formed. |
| `excluded` | The suite cannot build a product for it, or the compiler policy forbids it. |

A device may round a float operation more than PyTorch does. So [panel.py](qualification/panel.py) computes each placed float matmul and vector operation again with the arithmetic in `nums.py`, on the operands that the program has there, and takes the largest relative error of a tile. `device_errors` in `app.py` sets the limit for each mapping, and a mapping without a limit has to be exact. A program above a limit fails, and its entry under `failures` names the mapping and the error. This check uses the spec, not a simulator, and placement does not read the limits.

## Does a broken operator change the answer?

A test that passes although an operator is broken checks nothing. Two checks in [qualification/](qualification/) guard against that:

- [Connected probes](qualification/probes.py) zero each computation of a module separately and require that the final tensor changes under exact comparison. Each probe draws its inputs from its own seed and fails after 16 draws without a change. This shows sensitivity to zeroing, not to arbitrary faults.
- [Local output error](qualification/panel.py) adds a per-tile error to the tolerance on the whole output. For a design with product tiles, the tile is the smallest declared height and width over all mappings. The last tile overlaps the one before it, so a short edge cannot dominate. The report keeps the largest local error, so a saved capture can be scored again. Recipes with a declared bound must still match exactly.

```sh
python -m pytest -q tests/unit/testgen/test_testgen_qualification.py
```

The tests need PyTorch and model2MLIR.
