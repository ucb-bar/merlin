# Atlas compiler from the design description

An author writes a compiler from placed MLIR to Atlas device images. It reads the design description, the image interface (`image.md`) and example programs, and measures the latencies on the Penguin performance model. Merlin hands over whole operations, and the compiler does the tiling. `run-functional.json` starts from an empty scaffold and is about correct results. `run-performance.json` starts from the compiler of the first stage and is about cycles.

| Tier | Programs | Stage |
| --- | --- | --- |
| `format` | the repository layout | both |
| `operations` | 60 drawn programs of the operations in `run-functional.json` | both |
| `products` | 4 drawn matrix products of up to 2048 rows, columns and terms | both |
| `modules` | captured PyTorch modules | both |
| `speed` | the cycles of the modules against those of another compiler | performance |

The tiers with `-final` in their names run once after the last round, with other seeds and another panel. With a finished compiler a round takes three to six minutes of grading on six cores.

## Prepare

All commands run from the root of the checkout.

1. Install Merlin as in the [README](../../../../../README.md). The modules also need PyTorch, and the reference results of short floats need `ml-dtypes`:

   ```sh
   git submodule update --init third_party/model2MLIR
   uv pip install --python .venv/bin/python -e '.[float-reference]' -e 'third_party/model2MLIR[coverage]'
   ```

2. Install the Claude Code CLI in the version that `run-functional.json` pins and log in. Its sandbox needs `bwrap` and `socat`. The graded compiler runs in the sandbox of the Codex CLI, so `codex` has to be installed and logged in, too.

3. Set `MERLIN_MLIR_INSTALL` in `.env` to LLVM/MLIR, see [build-llvm.sh](../../../../../tools/build-llvm.sh).

4. Build Penguin from [`2bfb6b41`](https://github.com/ucb-ee194-tapeout/penguin-perfmodel/tree/2bfb6b41e91940bfbea4ce596a665b2ccf669636) with `cargo build --release --features rtl-numerics`. The author gets a copy, together with the libraries of PyTorch that it is linked with (`ldd` shows where they are):

   ```sh
   export MERLIN_IMAGE_RUNNER=PENGUIN/target/release/npu-model-rs
   A=ATLAS E=examples/designs/atlas/experiments/compiler-from-spec
   mkdir -p $A/examples/penguin
   cp $E/image.md $A
   cp $MERLIN_IMAGE_RUNNER $(ldd $MERLIN_IMAGE_RUNNER | awk '/libtorch/ {print $3}') $A/examples/penguin
   ```

   `ATLAS` is a new folder outside of the checkout. The author can read it, except for what `MERLIN_AGENT_DENY` hides.

5. Make three sets of modules: seed 0 for the author, 1 for every round, 2 for the end.

   ```sh
   merlin design aten --out out/modules/aten.json
   for seed in 0 1 2; do
     merlin design module-tests examples/designs/atlas/spec --aten out/modules/aten.json --seed $seed --out out/modules/atlas-$seed
   done
   ```

6. Make a panel from each set. An empty repository tells which operations to place. `--without` leaves out modules that the author should not see before the end. A set takes about three minutes.

   ```sh
   merlin oot new --target atlas --flavor xdsl --levels auto --design examples/designs/atlas/spec --input merlin.placed --output device_image out/panels/empty
   panel() { python $E/evaluator/make_panel.py --design examples/designs/atlas/spec --runner $MERLIN_IMAGE_RUNNER --compiler out/panels/empty "$@"; }
   panel --modules out/modules/atlas-0/bundle --out $A/examples/modules --without 'memory_strain_*'
   panel --modules out/modules/atlas-1/bundle --out out/panels/atlas-graded --without 'memory_strain_[!e]*'
   panel --modules out/modules/atlas-2/bundle --out out/panels/atlas-final
   ```

   A panel belongs to one design description and one Penguin binary. After a change of either, or of placement, make the panels again.

7. Name the files, and hide what would answer the task. `MERLIN_AGENT_DENY` belongs into the environment, not into `.env`. Merlin hides its own source, the graded panels and the run itself. Add everything else on the machine that shows a compiler for Atlas, a grader or the hardware: other checkouts and backends, earlier runs with their logs, the RTL, and the sources of Penguin.

   ```sh
   export MERLIN_IMAGE_INTERFACE=$A/image.md MERLIN_ATLAS_EXAMPLES=$A/examples
   export MERLIN_IMAGE_CHECKER=$PWD/$E/evaluator/image_checker.py
   export MERLIN_IMAGE_PANEL=$PWD/out/panels/atlas-graded/panel.json
   export MERLIN_IMAGE_QUALIFICATION_PANEL=$PWD/out/panels/atlas-final/panel.json
   export MERLIN_AGENT_DENY=$PWD/.git:$PWD/tests:$PWD/third_party:$PWD/$E:$PWD/out/modules:$PWD/out/panels:PENGUIN
   ```

8. Check the machine. `doctor` also starts two short sessions of the author's CLI. Then grade a finished compiler, or the empty repository if you have none: its programs fail, but a tier that cannot grade says what is missing, before an author has worked for a round.

   ```sh
   merlin agent doctor $E/run-functional.json
   merlin agent grade $E/run-functional.json out/panels/empty --out out/scratch/grade
   ```

## Run

```sh
merlin agent run $E/run-functional.json --run-dir FUNCTIONAL
```

The performance stage starts from the best compiler of `FUNCTIONAL` and measures its speed against another finished compiler, `COMPILER`. The clone below is the best version of the functional stage. A run tags it in its `oot.git` when it ends, as `version-2` if it was continued once, and so on. First time `COMPILER` on both panels:

```sh
git clone -b version-1 FUNCTIONAL/oot.git COMPILER
for panel in graded final; do
  merlin oot grade-images COMPILER --design examples/designs/atlas/spec --checker $E/evaluator/image_checker.py \
    --runner $MERLIN_IMAGE_RUNNER --panel out/panels/atlas-$panel/panel.json --timeout 600 --verdict > out/panels/atlas-$panel.json
done
export MERLIN_IMAGE_BASELINE=$PWD/out/panels/atlas-graded.json MERLIN_IMAGE_QUALIFICATION_BASELINE=$PWD/out/panels/atlas-final.json
export MERLIN_SEED_COMPILER=FUNCTIONAL MERLIN_REFERENCE_COMPILER=COMPILER
merlin agent run $E/run-performance.json --run-dir PERFORMANCE
```

`--resume` with the same `--run-dir` continues a run that stopped, for example at a usage limit. `MERLIN_CPUS` limits the cores of a run.
