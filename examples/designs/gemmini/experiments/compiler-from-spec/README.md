# Gemmini compiler from the design description

An author writes a compiler from placed MLIR to Gemmini commands. It reads the design description only. Merlin hands over whole products, operations and movements, and the compiler does the tiling. `run-functional.json` starts from an empty scaffold and is about correct results. `run-performance.json` starts from the compiler of the first stage and is about cycles. Everything runs on Spike.

| Tier | Programs | Stage |
| --- | --- | --- |
| `format` | the repository layout | both |
| `operations` | 40 drawn programs of the operations in `run-functional.json`, with movements, values that go from one call to another, and a few long ones | both |
| `products` | 24 drawn int8 products of up to 96 rows, columns and terms, with batches, bias, ReLU and scale | both |
| `large-products` | 4 products of up to 384 | both |
| `modules` | captured PyTorch modules | both |
| `commands` | the command stream of 36 programs: fences, configuration, addresses and sizes | both |
| `offload`, `offload-products` | 24 programs of operations and 12 of products with every accelerator command skipped, which then have to give wrong results | both |
| `speed` | estimated cycles of 28 products, sums and scaled stores against those of another compiler | performance |

The tiers with `-final` in their names run once after the last round, with other seeds, more or larger products and operations, and another set of modules. A round takes about six minutes for a finished compiler on six cores.

## Prepare

All commands run from the root of the checkout.

1. Install Merlin as in the [README](../../../../../README.md). The module sets also need PyTorch, and the reference results of short floats need `ml-dtypes`:

   ```sh
   git submodule update --init third_party/model2MLIR
   uv pip install --python .venv/bin/python -e '.[float-reference]' -e 'third_party/model2MLIR[coverage]'
   ```

2. Install the Claude Code CLI in the version that `run-functional.json` pins and log in. Its sandbox needs `bwrap` and `socat`. The graded compiler runs in the sandbox of the Codex CLI, so `codex` has to be installed, too.

3. Write the tools and simulators into `.env`. The [template](../../.env.example) names the versions.

   ```sh
   MERLIN_MLIR_INSTALL=      # LLVM/MLIR, see tools/build-llvm.sh
   MERLIN_EXT_CHIPYARD=      # RISC-V tools and Spike
   MERLIN_EXT_SPIKE_TIMING=  # Annotated Spike with its timing model
   MERLIN_RTL_FACTS=         # output of merlin circt extract, see the README of the design
   ```

   `merlin oot sims --design examples/designs/gemmini` shows whether `functional` and `cycle-approx` match their pins. A pin is the digest of a binary built on one host. For your own build of the same sources, `--repin ENGINE` changes it.

4. Make three sets of modules: seed 0 for the author, 1 for every round, 2 for the end.

   ```sh
   merlin design aten --out out/modules/aten.json
   for seed in 0 1 2; do
     merlin design module-tests examples/designs/gemmini/spec --aten out/modules/aten.json --seed $seed --out out/modules/gemmini-$seed
   done
   ```

5. Name the sets, and hide what would answer the task. `MERLIN_AGENT_DENY` belongs into the environment, not into `.env`. Merlin hides its own source, the graded modules and the run itself. Add everything else on the machine that shows a compiler for Gemmini, a grader or the hardware: other checkouts and backends, earlier runs with their logs, the RTL, and the sources of the simulators.

   ```sh
   E=examples/designs/gemmini/experiments/compiler-from-spec
   export MERLIN_MODULES_PUBLIC=$PWD/out/modules/gemmini-0/bundle MERLIN_MODULES=$PWD/out/modules/gemmini-1/bundle
   export MERLIN_MODULES_FINAL=$PWD/out/modules/gemmini-2/bundle
   export MERLIN_AGENT_DENY=$PWD/.git:$PWD/tests:$PWD/third_party:$PWD/$E:$PWD/out/modules:CHIPYARD/generators
   ```

6. Check the machine, and grade a finished compiler if you have one. A tier that cannot grade then shows up before an author has worked for a round.

   ```sh
   merlin agent doctor $E/run-functional.json
   merlin agent grade $E/run-functional.json COMPILER --out out/scratch/grade
   ```

## Run

```sh
merlin agent run $E/run-functional.json --run-dir FUNCTIONAL
export MERLIN_SEED_COMPILER=FUNCTIONAL MERLIN_REFERENCE_COMPILER=COMPILER
merlin agent run $E/run-performance.json --run-dir PERFORMANCE
```

`--resume` with the same `--run-dir` continues a run that stopped, for example at a usage limit. The performance stage starts from the best compiler of `FUNCTIONAL` and measures its speed against `COMPILER`. Without another compiler, take a copy of the functional result. `MERLIN_CPUS` limits the cores of a run.
