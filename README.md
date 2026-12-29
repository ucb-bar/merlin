# Merlin

Merlin builds and evaluates accelerator compilers. It imports model2MLIR captures, applies shared transformations, and outlines legal regions as standard MLIR functions with placement metadata. An out-of-tree compiler lowers those calls into its target dialects and executable code. Merlin also extracts RTL facts, lifts compiled kernels, and checks compiler output against independently generated numerical references.

The repository includes design examples for [Gemmini](examples/designs/gemmini/), [Atlas](examples/designs/atlas/), and [MX-Gemmini](examples/designs/mx_gemmini/).

## Install and try it

Use Python 3.11 or newer. From the repository root:

```sh
uv venv .venv
uv pip install --python .venv/bin/python -e '.[test]'
export PATH="$PWD/.venv/bin:$PATH"

merlin design inspect examples/designs/gemmini/spec
merlin design generate examples/designs/gemmini/spec \
  --case three_panels --out out/scratch/gemmini-three-panels
merlin lower tests/fixtures/frontend/int8 --design examples/designs/gemmini/spec \
  --out out/scratch/gemmini-interface
```

The first command validates the design. The second writes MLIR, inputs, and an exact reference result for a Gemmini matrix product. The third lowers a checked-in capture and writes the interface, placement, and numerical comparison. These examples run on the CPU.

To capture new models, initialize the pinned [model2MLIR submodule](https://github.com/lorenshung/model2MLIR) with `git submodule update --init third_party/model2MLIR`. Set `MERLIN_M2M_DIR` to use a separate checkout. Native compilation and simulator replay use the toolchains declared by the target. See [lowering](docs/lowering.md), [runtime](docs/runtime.md), and [example configuration](.env.example). `merlin setup` can reuse an already configured checkout.

For native verification, build the pinned LLVM with CMake 3.31 or newer and Ninja. Use the same install for host-phase compilation and put its `bin` directory first on `PATH` for `merlin verify --native` and native tests. Update any `MERLIN_MLIR_OPT`, `MERLIN_MLIR_TRANSLATE`, or `MERLIN_CLANG` overrides to point to this install.

```sh
export MERLIN_MLIR_INSTALL="$PWD/out/toolchains/llvm"
third_party/build-llvm.sh "$MERLIN_MLIR_INSTALL"
export PATH="$MERLIN_MLIR_INSTALL/bin:$PATH"
```

## Explore the compiler

[All guides](docs/README.md) · [Experiment levels and comparisons](docs/experiments.md)

| Task | Where to start |
| --- | --- |
| Check compiler contracts and authoring rules | [Test guide](tests/README.md) |
| Describe an accelerator and compare its spec with RTL | [Design format](docs/design-format.md) |
| Generate dialects, numerical tests, and proof capsules | [Artifact derivation](docs/design-derivation.md) · [Proof capsules](docs/derivation-capsules.md) |
| Choose shared transformations, fusion, and dispatches | [Transformation library](docs/library.md) · [Dispatch selection](docs/dispatch-selection.md) |
| Review optimization evidence and run matched pilots | [Compiler optimization](docs/compiler-optimization.md) |
| Build a target compiler and run its graders | [OOT format](docs/oot-repository-format.md) · [Gemmini study](examples/experiments/) |
| Inspect where artifacts are written | [Output layout](docs/out-layout.md) |

## Notebooks

Install the notebook dependencies in the Merlin environment:

```sh
uv pip install --python .venv/bin/python jupyterlab ipykernel ml_dtypes pygments
.venv/bin/python -m ipykernel install --prefix .venv --name python3 --display-name 'Python (Merlin tutorials)'
.venv/bin/jupyter-lab
```

Run the notebooks from a checkout to regenerate the artifacts linked in their outputs under `out/tutorials/`. The notebooks list the requirements for each example. Backend sources default to sibling checkouts named `gemmini-mlir`, `mx-gemmini-mlir` and `atlas-mlir`. Use the corresponding `MERLIN_*_OOT_SOURCE` settings in [.env.example](.env.example) to choose another location. The [example support](examples/tutorials/support/README.md) explains the shared fixtures and run directories.

1. [PyTorch to placed MLIR](examples/tutorials/01-pytorch-to-merlin-iface.ipynb) · [Numerical specs to TorchAO](examples/tutorials/01a-nums-to-torchao.ipynb)
2. [Experiment preparation](examples/tutorials/02-experiment-prep.ipynb) · [RTL and numerical checks](examples/tutorials/02a-rtl-and-numerical-validation.ipynb) · [Dispatch and native checks](examples/tutorials/02b-dispatch-and-native-validation.ipynb) · [Coverage and handoff](examples/tutorials/02c-coverage-and-study-handoff.ipynb) · [Operand shapes](examples/tutorials/02d-operand-shapes.ipynb)
3. [Agentic loop](examples/tutorials/03-agentic-loop-experiment.ipynb)
4. [Fusion and dispatches](examples/tutorials/04-fusion-and-dispatches.ipynb)
5. [Scheduling dialect](examples/tutorials/05-scheduling-dialect.ipynb) · [Scheduling experiment and artifact evaluation](examples/tutorials/05-experiment-scheduling-dialect.ipynb)
6. [Transformation library](examples/tutorials/06-transformations-lib.ipynb)
7. [Kernel lifting with CCA](examples/tutorials/07-cca.ipynb)
8. [Host and device assembly](examples/tutorials/08-host-device-ensamble.ipynb)
9. [Full-model compilation](examples/tutorials/09-full-model-compilation.ipynb)
10. [Runtime and execution](examples/tutorials/10-runtime-and-execution.ipynb)

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for terms and source attribution.
