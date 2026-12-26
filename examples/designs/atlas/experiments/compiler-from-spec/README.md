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

## Inputs

| Variable | Content |
| --- | --- |
| `MERLIN_IMAGE_INTERFACE` | a copy of `image.md` outside of this folder, which the author cannot read |
| `MERLIN_ATLAS_EXAMPLES` | folder with `modules/panel.json` and `penguin/npu-model-rs` |
| `MERLIN_IMAGE_CHECKER`, `MERLIN_IMAGE_RUNNER` | `evaluator/image_checker.py` and the Penguin binary |
| `MERLIN_IMAGE_PANEL`, `MERLIN_IMAGE_QUALIFICATION_PANEL` | the graded and the final panel |
| `MERLIN_IMAGE_BASELINE`, `MERLIN_IMAGE_QUALIFICATION_BASELINE` | the output of `merlin oot grade-images --panel` for the compiler to compare with, one for each panel |
| `MERLIN_SEED_COMPILER` | the run or the compiler that the performance stage starts from |

A panel comes from the bundle of `merlin design module-tests`:

```sh
python evaluator/make_panel.py --design ../../spec --runner $MERLIN_IMAGE_RUNNER --compiler COMPILER --modules BUNDLE --out FOLDER
```

It belongs to one design description and one Penguin binary. After a change of either, or of placement, make the panels again.

## Run

```sh
merlin agent doctor run-functional.json
merlin agent run run-functional.json --run-dir OUT
```
