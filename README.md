# Merlin

Merlin builds and evaluates accelerator compilers. It imports model2MLIR captures, applies shared transformations, and outlines legal regions as standard MLIR functions with placement metadata. An out-of-tree compiler lowers those calls into its target dialects and executable code. Merlin also extracts RTL facts, lifts compiled kernels, and checks compiler output against independently generated numerical references.

The repository describes eleven accelerators under [examples/designs](examples/designs/README.md). [Gemmini](examples/designs/gemmini/README.md), [Atlas](examples/designs/atlas/README.md) and [MX-Gemmini](examples/designs/mx_gemmini/README.md) also declare simulators and kernel collections.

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

To capture new models, initialize the pinned [model2MLIR submodule](https://github.com/ucb-bar/model2MLIR) with `git submodule update --init third_party/model2MLIR`. Set `MERLIN_M2M_DIR` to use a separate checkout. Native compilation and simulator replay use the toolchains declared by the target. See [lowering](docs/05-lower-a-program/README.md), [runtime](docs/10-run-programs/README.md), and [example configuration](.env.example). `merlin setup` can reuse an already configured checkout.

For native verification, build the pinned LLVM with CMake 3.31 or newer and Ninja. Use the same install for host-phase compilation and put its `bin` directory first on `PATH` for `merlin verify --native` and native tests. Update any `MERLIN_MLIR_OPT`, `MERLIN_MLIR_TRANSLATE`, or `MERLIN_CLANG` overrides to point to this install.

```sh
export MERLIN_MLIR_INSTALL="$PWD/out/toolchains/llvm"
third_party/build-llvm.sh "$MERLIN_MLIR_INSTALL"
export PATH="$MERLIN_MLIR_INSTALL/bin:$PATH"
```

## Explore the compiler

[All guides](docs/README.md) · [Experiment levels and comparisons](docs/11-run-experiments/README.md)

Merlin can also run an AI coding agent as the author of a target compiler and grade each revision the agent produces. The experiments compare authors at four experiment levels, EL1 to EL4. A level is the set of Merlin tools an author receives. Authoring needs the Codex CLI and an account for it. Previewing a study needs neither:

```sh
merlin agent levels
merlin agent describe examples/experiments/pilots/compiler-smoke.yaml --design gemmini
```

The first command lists the tools of each level. The second prints the resolved settings of a study without launching an agent. See the [experiment guide](docs/11-run-experiments/README.md), the [study files](examples/experiments/README.md) and the [agent reference](src/merlin/agent/README.md).

| Task | Where to start |
| --- | --- |
| Check compiler contracts and authoring rules | [Test guide](tests/README.md) |
| Describe an accelerator and compare the description with RTL | [Design guide](docs/01-describe-a-design/README.md) · [Declarations](docs/01-describe-a-design/design-declarations-by-hardware-fact.md) · [Hardware checks](docs/03-check-a-design-against-hardware/README.md) |
| Generate dialects, numerical tests, and proof capsules | [Artifact derivation](docs/04-derive-tests-and-proofs/README.md) · [Proof capsules](docs/04-derive-tests-and-proofs/generate-tests-with-proofs.md) |
| Choose shared transformations, fusion, and dispatches | [Transformation library](docs/08-compiler-optimizations/library-of-reusable-compiler-parts.md) · [Dispatch selection](docs/06-select-dispatches/README.md) |
| Optimize the commands of a dispatch and measure the change | [Compiler optimizations](docs/08-compiler-optimizations/README.md) |
| Build a target compiler and run its graders | [Out-of-tree compilers](docs/07-out-of-tree-compilers/README.md) · [Study files](examples/experiments/README.md) |
| Inspect where artifacts are written | [Output layout](docs/12-output-directories-and-cache/README.md) |

## Notebooks

Sixteen notebooks under [examples/tutorials](examples/tutorials/README.md) walk through the compiler in order, from a PyTorch model to a program on a simulator. That page lists them and says how to install the kernels and the backend compilers they call.

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for terms and source attribution.
