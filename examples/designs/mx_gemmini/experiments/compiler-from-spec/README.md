# MX-Gemmini compiler from the design description

An author writes a compiler from placed MLIR to MX-Gemmini commands, for products of plain FP8 numbers, all operations of the vector unit, and movements. It reads the design description only. Merlin hands over whole products and operations, and the compiler does the tiling. `run-functional.json` starts from an empty scaffold and is about correct results. `run-performance.json` starts from the compiler of the first stage and is about cycles. Everything runs on Spike.

| Tier | Programs | Stage |
| --- | --- | --- |
| `format` | the repository layout | both |
| `operations` | 48 drawn programs of the operations in `run-functional.json`, with movements, values that go from one call to another, and a few long ones | both |
| `products` | 16 drawn FP8 products of up to 96 rows, columns and terms | both |
| `large-products` | 4 products of up to 2048 | both |
| `modules` | captured PyTorch modules | both |
| `commands` | the command stream of 24 programs: fences, configuration, addresses and sizes | both |
| `offload` | 24 programs with every accelerator command skipped, which then have to give wrong results | both |
| `speed` | estimated cycles of 8 products of 128 to 512 against those of another compiler | performance |
| `speed-operations` | the same for 48 small products, vector operations and movements | performance |

The tiers with `-final` in their names run once after the last round, with more or larger programs, other seeds and another set of modules. A round takes about twelve minutes for a finished compiler on six cores.

## What to set

Put the first group into `.env` of the design or of the checkout, see the [template](../../.env.example).

| Variable | Content |
| --- | --- |
| `MERLIN_MLIR_INSTALL` | the LLVM/MLIR toolchain |
| `MERLIN_EXT_CHIPYARD` | chipyard, for the RISC-V tools and Spike |
| `MERLIN_EXT_MX_GEMMINI` | the pinned Gemmini checkout with its submodules |
| `MERLIN_EXT_MX_GEMMINI_SPIKE` | the Spike extension built from it |
| `MERLIN_RTL_FACTS` | the output of `merlin circt extract` for this design, for `commands` |
| `MERLIN_MODULES_PUBLIC`, `MERLIN_MODULES`, `MERLIN_MODULES_FINAL` | three bundles of modules: for the author, for each round, for the end |
| `MERLIN_SEED_COMPILER` | the run or the compiler that the performance stage starts from |
| `MERLIN_REFERENCE_COMPILER` | the compiler that the performance stage compares with, for example the result of the functional stage |
| `MERLIN_AGENT_DENY` | folders outside of the checkout that the author must not read, separated by colons: other compilers, earlier runs, the simulators' sources |

`merlin oot sims --design examples/designs/mx_gemmini` says whether the simulators are the pinned ones. The declarations pin the binaries of one host. For your own build of the same sources, `--repin ENGINE` changes the pin. The runner is the Claude Code CLI in the version that `run-functional.json` pins, logged in. The graded compiler runs in the sandbox of the Codex CLI.

The bundles come from the design, each from another seed. This needs PyTorch and model2MLIR:

```sh
merlin design aten examples/designs/mx_gemmini/spec --out aten.json
merlin design module-tests examples/designs/mx_gemmini/spec --aten aten.json --seed 1 --out modules-1    # the bundle is modules-1/bundle
```

## Run

```sh
E=examples/designs/mx_gemmini/experiments/compiler-from-spec
merlin agent doctor $E/run-functional.json
merlin agent run $E/run-functional.json --run-dir OUT
MERLIN_SEED_COMPILER=OUT merlin agent run $E/run-performance.json --run-dir OUT2
```

`merlin agent run --resume` continues a run that stopped.
