# Atlas compiler from the design description

An author writes a compiler from placed MLIR to Atlas device images. It reads the design description, the image interface (`image.md`) and example programs, and measures the latencies on the Penguin performance model. Merlin hands over whole operations, and the compiler does the tiling.

| Tier | Programs | Stage |
| --- | --- | --- |
| `format` | the repository layout | both |
| `operations` | 60 drawn programs of the operations in `run-functional.json` | both |
| `products` | 4 drawn matrix products of up to 2048 rows, columns and terms | both |
| `modules` | captured PyTorch modules | both |
| `speed` | the cycles of the modules against those of another compiler | performance |

The tiers with `-final` in their names run once after the last round, with other seeds and another panel.

## Setup

1. Install Merlin in `.venv`, and [model2MLIR](https://github.com/ucb-bar/model2MLIR) with its `coverage` extra and PyTorch in an environment for captures.
2. Build Penguin from [`2bfb6b41`](https://github.com/ucb-ee194-tapeout/penguin-perfmodel/tree/2bfb6b41e91940bfbea4ce596a665b2ccf669636) with `cargo build --release --features rtl-numerics`.
3. Install the Claude Code CLI that `run-functional.json` pins, and the Codex CLI, whose sandbox holds the graded compilers.
4. Capture three sets of modules: for the examples, the graded tier and the final tier. `ATEN` is the table of `merlin design aten`.

   ```sh
   for seed in 0 1 2; do merlin design module-tests ../../spec --aten ATEN --seed $seed --out SETS/$seed; done
   ```

5. Make a panel from each set. `COMPILER` is any compiler that accepts the operations of the run, and an empty repository is enough. `--without` leaves out what the author should not see before the final grading, such as `"memory_strain_*"`.

   ```sh
   merlin oot new --target atlas --flavor xdsl --levels auto --design ../../spec --input merlin.placed --output device_image COMPILER
   python evaluator/make_panel.py --design ../../spec --runner $MERLIN_IMAGE_RUNNER --compiler COMPILER --modules SETS/0/bundle --out PANEL
   ```

6. Set the variables:

| Variable | Content |
| --- | --- |
| `MERLIN_IMAGE_INTERFACE` | a copy of `image.md` outside of this folder, which the author cannot read |
| `MERLIN_ATLAS_EXAMPLES` | a folder with `modules/panel.json` and `penguin/npu-model-rs` with its libraries |
| `MERLIN_IMAGE_CHECKER`, `MERLIN_IMAGE_RUNNER` | `evaluator/image_checker.py` and the Penguin binary |
| `MERLIN_IMAGE_PANEL`, `MERLIN_IMAGE_QUALIFICATION_PANEL` | the `panel.json` of the graded and of the final panel |
| `MERLIN_IMAGE_BASELINE`, `MERLIN_IMAGE_QUALIFICATION_BASELINE` | performance stage: the output of `merlin oot grade-images --panel PANEL` for the compiler to compare with, one for each panel |
| `MERLIN_REFERENCE_COMPILER` | performance stage: that compiler, which stays hidden from the author |
| `MERLIN_SEED_COMPILER` | performance stage: the run or the compiler that it starts from |
| `MERLIN_AGENT_DENY` | what else the author must not read, separated by `:`, such as other compilers, their runs and the RTL |

A panel belongs to one design description and one Penguin binary. After a change of either, or of placement, make the panels and the baselines again.

## Run

```sh
merlin agent doctor run-functional.json
merlin agent run run-functional.json --run-dir OUT
MERLIN_SEED_COMPILER=OUT merlin agent run run-performance.json --run-dir OUT2
```

`merlin agent run --resume` continues a run that stopped. With a finished compiler a round takes three to six minutes of grading on six cores.
