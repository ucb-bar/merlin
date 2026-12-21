# Merlin

[Review the current compiler changes, generated tests and whole-model runs from this checkout.](REVIEW.md)

This branch is a minimal starting point for rebuilding Merlin one component at a time. Compiler implementations, experiment data, model weights, generated artifacts, and toolchains stay in their existing repositories and releases.

The standalone Atlas and Gemmini packages under `examples/designs/<target>/spec/` supply the ISA, numerical rules, mappings and workloads directly to Merlin. MX-Gemmini ships portable compiler views. Gemmini's bounded integer matrix tests include independently checked expected outputs and standard MLIR. [Design format and generation examples](docs/design-format.md)

Merlin executes complete TinyLlama, SmolVLA and ResNet-50 graphs with compiled regions from the sibling Atlas OOT and its functional instruction model. The local experiments include the source graphs, typed MLIR, physical images and full numerical results. [Explore the runs](out/experiments/atlas/oot/out/merlin-full-model/README.md) · [Replay instructions](../atlas-mlir/examples/merlin_models/README.md)

[Merlin’s runtime](docs/runtime.md) assembles returned OOT code, executes the complete host/device graph and connects live state between phases.

See the [SmolVLA Atlas integration](docs/smolvla-atlas-integration.md) for the consolidated experiment sources and the capabilities available on this migration branch.

Follow [fusion and dispatch discovery, numerical recipe selection, and OOT capture](docs/fusion-dispatch-quantization.md) from a PyTorch test through workload placement.

Generate and replay mathematical certificates, PyTorch operator tests, and application sections with `merlin design capsules`. [Proofs, OOT artifacts and replay commands](docs/derivation-capsules.md)

`sources.lock.json` records the source revisions selected on 2026-11-28:

| Source | Revision | Purpose |
| --- | --- | --- |
| Merlin `refactor/repository-layout` | `2451b8134` | Shared compiler interfaces and source organization |
| Merlin `mlsys27/full-model-optimization` | `e7df771e8` | Complete-model lowering and reproduction reference |
| Gemmini `mlsys27/full-model-optimization` | `9179a715` | Optimized backend and measured configurations |
| Gemmini `refactor/architecture` | `9c6dfe8d` | Backend integration with the refactored Merlin interface |
| model2MLIR `fix/smolvla-capture` | `3b7c110` | Latest published capture development |
| model2MLIR `main` | `7859da0` | Frontend revision pinned by the full-model release |
| model2MLIR `refactor/incremental-migration` | `3cbecd4` | Capture producer for Merlin's frontend (local branch, not published) |

These sources are references for migration, not a combined or tested installation. In particular, the refactored backend uses a different interface from the measured backend. The newer model2MLIR capture branch has not been qualified here against either compiler pair. Full commit and tree identities are recorded in the lock file so moving branch tips cannot change the selected source.

## Set up a checkout

Run `merlin setup` inside a new checkout or worktree to make it ready to use. It reuses what the host already has, so nothing is rebuilt or downloaded again. Running it twice is safe. It never creates worktrees or clones.

```sh
merlin setup --dry-run                               # print the plan; change nothing
merlin setup                                         # then use .venv/bin/merlin
PYTHONPATH=src python3 -m merlin.common.checkout     # the same, before any Python has Merlin's dependencies
```

- **`.env` files.** The root `.env` and each `examples/designs/<design>/.env` are copied from a checkout that is already configured. That is `$MERLIN_ENV_FROM` or `--from DIR` if set. Otherwise it is the nearest checkout around this one (the task checkout a worktree sits in, or the `main/` checkout), and then one under `$MERLIN_EXT_SEARCH`. `$MERLIN_ENV_CEILING` (`:`-separated directories, like `GIT_CEILING_DIRECTORIES`) stops the walk up at the first of them it reaches. Each copy starts with a comment naming where it came from. Paths into the source checkout point here when this checkout has the file. Files that only the source has built stay at the source. Runs (`MERLIN_OUT_ROOT`) stay local unless you pass `--share-runs`. If there is no source, the `.env.example` templates are copied and the empty variables are listed. An existing `.env` is kept unless you pass `--force`.
- **Cache.** A block at the end of the root `.env` points `MERLIN_CACHE` at the source checkout's cache, and the uv, pip, model and ccache caches under it ([docs/cache.md](docs/cache.md)). The worktree has no cache of its own.
- **Python.** The environment goes in `.venv`, which git ignores. If `MERLIN_VENV` names a shared venv, `.venv` is a small overlay on it and nothing is installed. Otherwise, `uv venv` and `uv pip install -e '.[test]'` run with the shared uv cache and hard links. `uv pip` does not write a `uv.lock`, and the repository keeps none.
- **Simulators.** `merlin oot sims --check` runs for each design, and setup prints the engine each fidelity level would use on this host. A missing simulator is only a warning.

## Where output goes

Everything Merlin generates lives under `out/` (or `$MERLIN_OUT_ROOT`) in fixed places: `models/` for
captured models, `tools/` for RTL facts and CCA lifts, `experiments/<design>/<name>/runs/<run id>/`
for each launch of an experiment, `scratch/` for throwaway output, and `archive/` for packed cold
experiments. `merlin out ls`, `du`, `index`, `archive`, `restore` and `gc` show it and keep it small.
See [docs/out-layout.md](docs/out-layout.md).

Before you remove a worktree, run `merlin setup --teardown`. Add `--dry-run` first to see what it would free. It deletes `out/`, `.venv`, `tmp/` and other generated directories, and drops the worktree's cache leases, pins and registered entries. If `out/` holds files that are not in the shared cache, it refuses unless you pass `--force`. It never runs git.

## Third-party sources

Two repositories are submodules under `third_party/`, pinned by commit. Neither is cloned by default; initialize the one you need.

- **`third_party/model2MLIR`** ([ucb-bar/model2MLIR](https://github.com/ucb-bar/model2MLIR), branch `refactor/incremental-migration`) is the frontend that captures `m2m.bundle` programs. Merlin reads existing bundles independently. Capture, test generation and the [generated TorchAO hook](docs/fusion-dispatch-quantization.md#generate-a-torchao-hook-before-capture) use model2MLIR in the frontend environment. `git submodule update --init third_party/model2MLIR` checks it out. `MERLIN_M2M_DIR` names a different checkout and takes precedence.
- **`third_party/llvm-project`** (upstream LLVM) is the MLIR and clang that native verification (`mlir-opt`, `mlir-translate`, `clang`) and C++ repositories (`MLIR_DIR`) build against. `tools/build-llvm.sh [PREFIX]` fetches it shallowly, builds MLIR and clang for X86 and RISC-V with assertions, and installs to `PREFIX` (default `out/toolchains/llvm`). Set `MERLIN_MLIR_INSTALL=PREFIX` in the root `.env`; `MERLIN_<TOOL>` still selects an individual binary.

## Inspect a source

`tools/sources.py` reads the lock file and existing Git repositories. It uses the pinned commit rather than files in a potentially modified checkout. Python 3.10+ and Git are sufficient. It does not install packages, fetch code, change checkouts, or run experiments.

```sh
python tools/sources.py list
python tools/sources.py check merlin-refactored --repo /path/to/merlin
python tools/sources.py show merlin-refactored \
  src/merlin/compiler/backend/interface.py --repo /path/to/merlin
python tools/sources.py show gemmini-full-model \
  experiment/full-model-optimization/profiles.json --repo /path/to/gemmini-mlir
```

Use an existing repository or a task-managed editable checkout. Fetch the named source branch explicitly if its pinned commit is missing. The tool never reads local environment files, model inputs, or generated results.

## RTL facts

`merlin circt` (`src/merlin/tools/circt`) lowers elaborated FIRRTL with CIRCT and extracts hardware facts: command decode tables, operand fields, memories, compute arrays and the instance hierarchy. Every fact cites the CIRCT operations that establish it and the Chisel source lines they came from. `report.html` shows them side by side, and `merlin circt show` prints them in a terminal. The design READMEs under `examples/designs/` give the commands for Gemmini and Atlas.

## Kernel lifting (CCA)

`merlin cca` (`src/merlin/tools/cca`) recovers accelerator commands and their operands from machine code. A program runs on an exact RISC-V scalar emulator. Every other word is classified using the command catalog extracted from the RTL. Each command is reported with its operand values, the instructions that produced them, its fields linked to the RTL slices reading them, its role, and its loops. `merlin cca compare` lists the differences between two implementations. For two lifts of one design, it also matches each difference to the hardware's capabilities: commands the RTL decodes for a role that one implementation uses and the other does not, and the RTL readers of each field they set differently. `merlin cca check` lifts a program and reports, with pc and command class, every command its design forbids a compiler to emit (`compiler_use` in the design's `isa.py`), including ones the lift did not reach; it exits 1 when there are any. Each design's `cca.json` names its `spec/` description, which gives the register operands, payload fields and fixed opcode bits, and declares what neither the RTL nor the description holds: roles and machine conventions.

```sh
pip install -e '.[test]'
pytest tests/unit
```

`tests/integration` runs both tools on the real Gemmini and Atlas inputs when their paths are set. The test files list the variables. Every `MERLIN_<DESIGN>_FACTS` (`MERLIN_GEMMINI_FACTS`, `MERLIN_ATLAS_FACTS`, `MERLIN_GEMMINI_MX_FACTS`) names a `merlin circt extract --out` directory, and `MERLIN_CIRCT_FACTS` names the directory holding them as `gemmini/`, `atlas/` and `gemmini-mx/`. The one file is `MERLIN_GEMMINI_DONOR_FACTS`, the donor introspection `facts.json` that `tests/unit/contracts/test_hardware_facts.py` compares the extracted values against.

## Frontend: model2MLIR bundles

model2MLIR captures PyTorch and TorchAO programs, including FP32, static INT8
and explicitly bound FP8/BF16 tiles. Each `m2m.bundle` contains generic-form
linalg-on-tensors MLIR, argument tensors, inputs, golden outputs and, for
sessions, the bindings between programs. `src/merlin/compiler/frontend`
consumes these bundles without importing model2MLIR or torch.

- `bundle`: admits the manifest, file hashes, argument/result binding and session bindings;
- `ir`, `quant`, `prepare`: parse the received text as stored, check it against rules
  C01-C19 (opaque calls, dialects, static shapes, element types, canonical
  `i8 x i8 -> i32` contractions and their count, quantization form, provenance, unread
  arguments), lower `quant_ext.quantize_per_tensor` to `linalg`, and check again;
  any error-severity finding refuses the program;
- `src/merlin/verification`: an independent numpy interpreter and numerical checks
  (bit-exact rewrite equivalence, agreement with the capture's goldens, int8 checks
  anchored to every recorded int8 conversion, and session binding consistency); it never
  imports `merlin.compiler`. `merlin.verification.native` compiles each prepared program
  for the host CPU with upstream MLIR/LLVM only, runs it on the bundle's arguments, checks
  it against the goldens (anchored for int8) and times it.

```sh
m2m capture tiny_llama --format int8 --recipe merlin_tiny_llama.json --out B   # model2MLIR
merlin frontend inspect B --verify          # out/models/tiny_llama/int8/inspect/REPORT.md
merlin frontend prepare B -o prepared/      # prepared MLIR per program
merlin verify B [--native]                  # numerical checks; --native also runs each program on the host CPU
```

The same steps are `merlin.api.load_bundle`, `prepare`, `verify` and `inspect` in Python.

`merlin frontend inspect [--verify] [--native]` writes `out/models/<workload>/<format>/inspect/`: the received,
validated and prepared stages of every program, censuses, contraction shapes, rule
findings, a snippet per op family, an optional diff against a previous MLIR file
(`--baseline PROGRAM=FILE`), numerical results, capture and frontend wall time (`performance.json`), and `REPORT.md`; `out/models/INDEX.md`
lists every inspected bundle. Capture bundles into `out/models/<workload>/<format>/bundle/` so
experiments can reuse them ([docs/out-layout.md](docs/out-layout.md)). `tests/integration/compiler` checks the release bundles
listed in `MERLIN_TEST_BUNDLES`.

## Lowering to `merlin_iface`

`merlin lower BUNDLE --design SPEC [--plan plan.json] --out DIR` runs the fixed phases from
an admitted bundle to the placed, target-agnostic program a target compiler receives:
intake, normalization, the library transforms a plan selects, cleanup, placement of every
contraction site on a unit or the host, dispatch materialization, the `merlin_iface`
rules, and a bit-exact check against the prepared program by the independent interpreter.
Legality comes from the design descriptions; a `merlin.plan` plan (written by an agent
experiment or by hand) chooses only among legal alternatives. Per program it writes
`interface.mlir`, `placement.json` (every site's legal alternatives, the choice and why) and
`lowering.json`. See [docs/lowering.md](docs/lowering.md).

## Development notebooks

Launch `./.venv/bin/jupyter-lab` from the repository root and open [examples/tutorials](examples/tutorials/) with the **Python (Merlin tutorials)** kernel. Run the cells in order. Each run writes its own directory under `out/tutorials/`. Follow **Open run artifact index** in a cell’s output to browse that run’s IR, diffs, reports, and available runtime evidence.

Cells headed by `%%writefile` contain editable source. Running one writes its body to the displayed artifact path. The following cells invoke the relevant frontend, compiler, or simulator on that file.

To reproduce the kernel in a fresh checkout, run the following from the repository root. Notebook 01 shows how to set up the separate TorchAO and model2MLIR frontend environment.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test]' jupyterlab ipykernel ml_dtypes
.venv/bin/python -m ipykernel install --prefix .venv --name python3 --display-name 'Python (Merlin tutorials)'
```

1. [PyTorch to `merlin_iface`](examples/tutorials/01-pytorch-to-merlin-iface.ipynb)
2. [Experiment prep](examples/tutorials/02-experiment-prep.ipynb)
3. [Agentic-loop experiment](examples/tutorials/03-agentic-loop-experiment.ipynb)
4. [Fusion and dispatches](examples/tutorials/04-fusion-and-dispatches.ipynb)
5. [Scheduling dialect](examples/tutorials/05-scheduling-dialect.ipynb)
6. [Transformation library](examples/tutorials/06-transformations-lib.ipynb)
7. [CCA](examples/tutorials/07-cca.ipynb)
8. [Host/device assembly](examples/tutorials/08-host-device-ensamble.ipynb)
9. [Full-model compilation](examples/tutorials/09-full-model-compilation.ipynb)
10. [Runtime and execution](examples/tutorials/10-runtime-and-execution.ipynb)

## Migrate a component

Follow [MIGRATION.md](MIGRATION.md). Each change should bring one usable component, its required dependencies, a small example, and its behavior checks. Until that component passes its checks, its source remains a reference rather than an implemented capability of this branch.

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE). Referenced repositories retain their own licenses. Their code and data are not included by a source pin.
