# Tutorials

Sixteen notebooks walk through Merlin in order, from a PyTorch model to a program on a simulator. Run them from a checkout. They write under `out/tutorials/`, and each one lists what its examples need.

1. [PyTorch to placed MLIR](01-pytorch-to-placed-mlir.ipynb) · [Numerical specs to TorchAO](01a-nums-to-torchao.ipynb)
2. [Experiment preparation](02-experiment-prep.ipynb) · [RTL and numerical validation](02a-rtl-and-numerical-validation.ipynb) · [Dispatch and native validation](02b-dispatch-and-native-validation.ipynb) · [Coverage and study handoff](02c-coverage-and-study-handoff.ipynb) · [Operand shapes](02d-operand-shapes.ipynb)
3. [Agentic loop experiment](03-agentic-loop-experiment.ipynb)
4. [Fusion and dispatches](04-fusion-and-dispatches.ipynb)
5. [Scheduling dialect](05-scheduling-dialect.ipynb) · [Scheduling experiment](05a-scheduling-experiment.ipynb)
6. [Transformations library](06-transformations-lib.ipynb)
7. [Common compute abstraction (CCA)](07-cca.ipynb)
8. [Host and device assembly](08-host-device-assembly.ipynb)
9. [Full-model compilation](09-full-model-compilation.ipynb)
10. [Runtime and execution](10-runtime-and-execution.ipynb)

## Install the kernels

Install the notebook dependencies in the Merlin environment, from the repository root:

```sh
uv pip install --python .venv/bin/python jupyterlab ipykernel ml_dtypes pygments
.venv/bin/python -m ipykernel install --prefix .venv --name python3 --display-name 'Python (Merlin tutorials)'
.venv/bin/jupyter-lab
```

Notebooks 01a, 04 and 05a select a second kernel named `merlin-frontend`. Register it with the Python of an environment that can import PyTorch and model2MLIR. Notebook 01a needs TorchAO too. When that is the Merlin environment:

```sh
.venv/bin/python -m ipykernel install --prefix .venv --name merlin-frontend --display-name 'Python (Merlin frontend)'
```

## Get the backend compilers

Several notebooks call a finished compiler for a design. Clone [gemmini-mlir](https://github.com/ucb-bar/gemmini-mlir), [mx-gemmini-mlir](https://github.com/ucb-bar/mx-gemmini-mlir) and [atlas-mlir](https://github.com/ucb-bar/atlas-mlir) beside the Merlin checkout. To keep them elsewhere, set `MERLIN_GEMMINI_OOT_SOURCE`, `MERLIN_MX_GEMMINI_OOT_SOURCE` and `MERLIN_ATLAS_OOT_SOURCE` as in [.env.example](../../.env.example). The frontend is [model2MLIR](https://github.com/ucb-bar/model2MLIR).

## Stored outputs

Most notebooks keep the outputs of one run so that a reader sees the tables without a simulator. Notebooks 02d, 03 and 05a keep none: they read the results of studies you run yourself. A cell without its result prints one line or nothing, and 02d stops at its first cell with a message that names the missing study.

The [support files](support/README.md) hold the display helpers the notebooks share.
