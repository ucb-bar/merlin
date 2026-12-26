# NVDLA compiler from the design description

An author writes a compiler from placed MLIR to device images for NVDLA `nv_small`. It reads the design description and the image interface (`image.md`). Merlin hands over whole operations, and the compiler cuts them into hardware layers. The images run on NVIDIA's C model, which gives results and no timing, so there is only a functional stage.

| Tier | Programs |
| --- | --- |
| `format` | the repository layout |
| `operations` | 60 drawn programs of the operations in `run-functional.json` |
| `large` | 16 drawn products and convolutions, large in one direction |
| `modules` | captured PyTorch modules in INT8 |

The tiers with `-final` in their names run once after the last round, with more programs, other seeds and another panel.

PyTorch scales with FP32 numbers and rounds halves to even, which NVDLA cannot do exactly. So an image is compared with the scale and the rounding of its placed operations. The program around the images is compared with PyTorch, with the rounding that PyTorch has.

## Setup

1. Install Merlin in `.venv`, and [model2MLIR](https://github.com/ucb-bar/model2MLIR) with its `coverage` extra and PyTorch in an environment for captures.
2. Build the C model with [`sims/build.sh`](../../sims/build.sh), as the [design's README](../../README.md) describes.
3. Install the Claude Code CLI that `run-functional.json` pins, and the Codex CLI, whose sandbox holds the graded compilers.
4. Capture three sets of modules: for the examples, the graded tier and the final tier. `ATEN` is the table of `merlin design aten`.

   ```sh
   for seed in 0 1 2; do merlin design module-tests ../../spec --aten ATEN --seed $seed --out SETS/$seed; done
   ```

5. Make a panel from each set. `COMPILER` is any compiler that accepts the operations of the run, and an empty repository is enough. Modules without a single device call are left out.

   ```sh
   merlin oot new --target nvdla --flavor xdsl --levels auto --design ../../spec --input merlin.placed --output device_image COMPILER
   python evaluator/make_panel.py --design ../../spec --runner $MERLIN_IMAGE_RUNNER --compiler COMPILER --modules SETS/0/bundle --out PANEL
   ```

6. Set the variables:

| Variable | Content |
| --- | --- |
| `MERLIN_IMAGE_INTERFACE` | a copy of `image.md` outside of this folder, which the author cannot read |
| `MERLIN_NVDLA_EXAMPLES` | a folder with `modules/panel.json` for the author |
| `MERLIN_IMAGE_CHECKER`, `MERLIN_IMAGE_RUNNER` | `evaluator/image_checker.py` and the binary `nvdla-cmod` |
| `MERLIN_IMAGE_PANEL`, `MERLIN_IMAGE_QUALIFICATION_PANEL` | the `panel.json` of the graded and of the final panel |
| `MERLIN_REFERENCE_COMPILER` | a finished compiler, if there is one, which stays hidden from the author |
| `MERLIN_SEED_COMPILER` | only for `run-modules.json`: the run or the compiler that it starts from |
| `MERLIN_AGENT_DENY` | what else the author must not read, separated by `:`, such as NVIDIA's sources, the build of the C model and other compilers |

A panel belongs to one design description and one build of the C model. After a change of either, or of placement, make the panels again.

## Run

```sh
merlin agent doctor run-functional.json
merlin agent run run-functional.json --run-dir OUT
MERLIN_SEED_COMPILER=OUT merlin agent run run-modules.json --run-dir OUT2
```

`run-modules.json` has the same tiers and starts from the finished compiler of an earlier run. `merlin agent run --resume` continues a run that stopped.
