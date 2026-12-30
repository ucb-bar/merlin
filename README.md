<p align="center">
  <img src="docs/assets/merlin_transparent.png" width="340" alt="Merlin (MLIR-in) — ML Compiler Infrastructure for UCB-BAR">
</p>

<p align="center">
  <a href="https://ucb-bar.github.io/merlin/"><strong>Documentation</strong></a> ·
  <a href="docs/get-started.md">Quickstart</a> ·
  <a href="docs/README.md">All guides</a> ·
  <a href="https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/00-placement.ipynb">Try in Colab</a> ·
  <a href="docs/commands.md">Commands</a> ·
  <a href="examples/tutorials/README.md">Notebooks</a>
</p>

# Merlin

Merlin helps you build and evaluate compilers for machine learning accelerators. Give it a **hardware description** and a captured model. Merlin finds the parts the accelerator can compute, outlines them as MLIR functions, and checks the results against **independent numerical references**. A separate compiler for each target turns those functions into device code. You can also [compare a design with RTL](docs/03-check-a-design-against-hardware/compare-a-design-with-elaborated-rtl.md) and [compare compiled kernels with expert code](docs/09-common-compute-abstraction/compare-a-binary-with-expert-code.md).

The repository describes eleven accelerators and systems under [examples/designs](examples/designs/README.md). [Gemmini](examples/designs/gemmini/README.md), [Atlas](examples/designs/atlas/README.md) and [MX-Gemmini](examples/designs/mx_gemmini/README.md) also declare simulators and kernel collections.

## Try Merlin on the CPU

[Run in Google Colab](https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/00-placement.ipynb) with **Runtime → Run all**, or run this from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv run examples/quickstart.py
```

Move a **convolution** from Gemmini to the **host CPU** and check that both placements match the original model bit for bit. The model and hardware description ship with Merlin. You need no accelerator, simulator or PyTorch installation.

The [quickstart](docs/get-started.md) covers Linux, macOS, Windows through WSL, and installation with pip. [Install the CLI](docs/get-started.md#install-merlin) before following the command examples below.

## Explore a hardware design

```sh
merlin design inspect examples/designs/gemmini/spec
merlin design generate examples/designs/gemmini/spec \
  --case three_panels --out out/scratch/gemmini-three-panels
merlin lower tests/fixtures/frontend/int8 --design examples/designs/gemmini/spec \
  --out out/scratch/gemmini-interface
```

The first command validates the design. The second writes MLIR, inputs, and an exact reference result for a Gemmini matrix product. The third lowers a checked-in capture and writes the interface, placement, and numerical comparison. These examples run on the CPU. The [quickstart](docs/get-started.md) shows how to check the output and trace the first placement decision.

## Optional toolchains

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

Try [placement](https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/00-placement.ipynb) or [compiler transformations](https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/06-transformations-lib.ipynb) in Google Colab on a CPU. The [notebook guide](examples/tutorials/README.md) lists all 17 notebooks, including the toolchains and inputs needed for local runs.

## Documentation

[Build the site locally](docs/site/README.md) or [browse the guides on GitHub](docs/README.md).

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for terms and source attribution.
