# Tutorial notebooks

## Run in Google Colab

Start with a **CPU runtime**. Choose **Runtime → Run all**. The first code cell fetches the public Merlin checkout and installs dependencies in the runtime. Neither exercise requires accelerator hardware, model weights or an agent account.

| Exercise | Run | Source |
| --- | --- | --- |
| **00 · Placement** — Move a convolution to the host. Verify that the output bits stay the same as the dispatch count changes. | [Open 00 in Colab](https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/00-placement.ipynb) | [Notebook 00](00-placement.ipynb) |
| **06 · Transformations** — Rewrite a tensor program and detect a deliberately incorrect channel mapping. | [Open 06 in Colab](https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/06-transformations-lib.ipynb) | [Notebook 06](06-transformations-lib.ipynb) |

In 06, later cells display measurements only when you supply saved runs. A missing measurement does not prevent the CPU checks from running. Use the Files panel to inspect generated files. Download any results you want to keep before the runtime ends.

Prefer your own machine? [Install Merlin](../../docs/get-started.md#install-merlin) and [set up Jupyter](#install-the-kernels). On a local kernel, the first cell skips the Colab installation.

## Choose a local tutorial

The remaining notebooks use additional software or saved inputs. Each title opens the notebook on GitHub. Follow the linked prerequisites before running it locally. See [notebook variables](../../docs/13-environment-variables/variables-of-the-tutorial-notebooks.md) for paths and overrides.

### Capture and quantize a model

| Notebook | What you need |
| --- | --- |
| 01 · [PyTorch to placed MLIR](01-pytorch-to-placed-mlir.ipynb) | PyTorch, TorchAO and model2MLIR in the frontend environment |
| 01a · [Numerical specs to TorchAO](01a-nums-to-torchao.ipynb) | Frontend kernel, TorchAO and the Atlas and MX-Gemmini backends |
| 04 · [Fusion and dispatches](04-fusion-and-dispatches.ipynb) | Frontend kernel, Gemmini backend and Spike for replay |

### Prepare a study

| Notebook | What you need |
| --- | --- |
| 02 · [Experiment preparation](02-experiment-prep.ipynb) | Frontend environment, backend checkouts and RTL inputs |
| 02a · [RTL and numerical validation](02a-rtl-and-numerical-validation.ipynb) | Run 02 first. Uses FIRRTL, CIRCT and the PyTorch corpus |
| 02b · [Dispatch and native validation](02b-dispatch-and-native-validation.ipynb) | Runs 02 and 02a, native LLVM tools and the target toolchains |
| 02c · [Coverage and study handoff](02c-coverage-and-study-handoff.ipynb) | Run 02b first. Full qualification also needs timing baselines and evaluation data |
| 02d · [Operand shapes](02d-operand-shapes.ipynb) | A completed operand study. Set `MERLIN_OPERAND_STUDY` |

### Develop and evaluate a compiler

| Notebook | What you need |
| --- | --- |
| 03 · [Agentic loop experiment](03-agentic-loop-experiment.ipynb) | Your compiler study results for the grading and optimization steps |
| 05 · [Scheduling dialect](05-scheduling-dialect.ipynb) | Gemmini backend, LLVM and simulators for the executable checks |
| 05a · [Scheduling experiment](05a-scheduling-experiment.ipynb) | Frontend kernel, prepared studies, compiler builds and timing results |
| 07 · [Common compute abstraction (CCA)](07-cca.ipynb) | Binaries and simulator traces, plus the corresponding backend and RTL inputs |

### Assemble and run programs

| Notebook | What you need |
| --- | --- |
| 08 · [Host and device assembly](08-host-device-assembly.ipynb) | An Atlas image from 02b, backend checkouts and a simulator |
| 09 · [Full-model compilation](09-full-model-compilation.ipynb) | A full INT8 ResNet-50 capture, a finished compiler and a simulator |
| 10 · [Runtime and execution](10-runtime-and-execution.ipynb) | LLVM, a RISC-V toolchain and local simulators for the native steps |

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

Most notebooks keep the outputs of one run so that a reader sees the tables without a simulator. Notebook 00 starts with empty outputs. Notebooks 02d, 03 and 05a read the results of studies you run yourself. A cell without its result prints one line or nothing, and 02d stops at its first cell with a message that names the missing study.

The [support files](support/README.md) hold the display helpers the notebooks share.
