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

The tiers with `-final` in their names run once after the last round, with other seeds, more or larger products and operations, and another set of modules. A round takes about twelve minutes for a finished compiler on six cores.

## Prepare

All commands run from the root of the checkout.

1. Install Merlin as in the [README](../../../../../README.md). The module sets also need PyTorch, and the reference results of short floats need `ml-dtypes`:

   ```sh
   git submodule update --init third_party/model2MLIR
   uv pip install --python .venv/bin/python -e '.[float-reference]' -e 'third_party/model2MLIR[coverage]'
   ```

2. Install the Claude Code CLI in the version that `run-functional.json` pins and log in. Its sandbox needs `bwrap` and `socat`. The graded compiler runs in the sandbox of the Codex CLI, so `codex` has to be installed and logged in, too.

3. Tell Merlin where the tools and simulators are. The first two paths belong into `.env` at the root ([template](../../../../../.env.example)), the others into `examples/designs/mx_gemmini/.env` ([template](../../.env.example)). A comment needs a line of its own there.

   | Setting | What it names |
   | --- | --- |
   | `MERLIN_MLIR_INSTALL` | LLVM/MLIR, built by [build-llvm.sh](../../../../../tools/build-llvm.sh) |
   | `MERLIN_EXT_CHIPYARD` | a built Chipyard, for the RISC-V tools and Spike |
   | `MERLIN_EXT_MX_GEMMINI` | [Gemmini](https://github.com/grammy117/gemmini) at `6ef699ba` with its submodules |
   | `MERLIN_EXT_MX_GEMMINI_SPIKE` | the folder of `libgemmini.so`, the Spike extension built from its `software/libgemmini` |
   | `MERLIN_RTL_FACTS` | the output of `merlin circt extract`, made as [for Gemmini](../../../gemmini/README.md#extract-rtl-facts) with `--design examples/designs/mx_gemmini`. It needs the elaborated FIRRTL of the design and CIRCT's `firtool` (`MERLIN_FIRTOOL`) |

   `merlin oot sims --design examples/designs/mx_gemmini` shows whether `functional` and `cycle-approx` match their pins. A pin is the digest of a binary built on one host. For your own build of the same sources, `--repin ENGINE` changes it.

4. Make three sets of modules: seed 0 for the author, 1 for every round, 2 for the end.

   ```sh
   merlin design aten --out out/modules/aten.json
   for seed in 0 1 2; do
     merlin design module-tests examples/designs/mx_gemmini/spec --aten out/modules/aten.json --seed $seed --out out/modules/mx_gemmini-$seed
   done
   ```

5. Name the sets, and hide what would answer the task. `MERLIN_AGENT_DENY` belongs into the environment, not into `.env`. Merlin hides its own source, the graded modules and the run itself. Add everything else on the machine that shows a compiler for MX-Gemmini, a grader or the hardware: other checkouts and backends, earlier runs with their logs, the RTL, and the sources of the simulators.

   ```sh
   E=examples/designs/mx_gemmini/experiments/compiler-from-spec
   export MERLIN_MODULES_PUBLIC=$PWD/out/modules/mx_gemmini-0/bundle MERLIN_MODULES=$PWD/out/modules/mx_gemmini-1/bundle
   export MERLIN_MODULES_FINAL=$PWD/out/modules/mx_gemmini-2/bundle
   export MERLIN_AGENT_DENY=$PWD/.git:$PWD/tests:$PWD/third_party:$PWD/$E:$PWD/out/modules:CHIPYARD/generators
   ```

6. Check the machine. `doctor` also starts two short sessions of the author's CLI. Then grade a finished compiler, or an empty scaffold if you have none: its programs fail, but a tier that cannot grade says what is missing, before an author has worked for a round.

   ```sh
   merlin agent doctor $E/run-functional.json
   merlin oot new out/scratch/mx_gemmini-empty --target mx_gemmini --flavor xdsl --levels auto --design examples/designs/mx_gemmini/spec --input merlin.placed
   merlin agent grade $E/run-functional.json out/scratch/mx_gemmini-empty --out out/scratch/grade
   ```

## Run

```sh
merlin agent run $E/run-functional.json --run-dir FUNCTIONAL
git clone -b version-1 FUNCTIONAL/oot.git COMPILER
export MERLIN_SEED_COMPILER=FUNCTIONAL MERLIN_REFERENCE_COMPILER=COMPILER
merlin agent run $E/run-performance.json --run-dir PERFORMANCE
```

`--resume` with the same `--run-dir` continues a run that stopped, for example at a usage limit. The performance stage starts from the best compiler of `FUNCTIONAL` and measures its speed against `COMPILER`. That can be any finished compiler. The clone above is the best version of the functional stage. A run tags it in its `oot.git` when it ends, as `version-2` if it was continued once, and so on. `MERLIN_CPUS` limits the cores of a run.
