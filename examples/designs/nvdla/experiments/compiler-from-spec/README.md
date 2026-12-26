# NVDLA compiler from the design description

An author writes a compiler from placed MLIR to device images for NVDLA `nv_small`. It reads the design description and the image interface (`image.md`). Merlin hands over whole operations, and the compiler cuts them into hardware layers. The images run on NVIDIA's C model, which gives results and no timing, so there is only a functional stage.

| Tier | Programs |
| --- | --- |
| `format` | the repository layout |
| `operations` | 60 drawn programs of the operations in `run-functional.json` |
| `large` | 16 drawn products and convolutions, large in one direction |

The tiers with `-final` in their names run once after the last round, with more programs and other seeds. There are no PyTorch modules yet: their scales are FP32 with halves to even, which NVDLA cannot compute exactly.

## Setup

1. Install Merlin in `.venv`.
2. Build the C model with [`sims/build.sh`](../../sims/build.sh), as the [design's README](../../README.md) describes.
3. Install the Claude Code CLI that `run-functional.json` pins, and the Codex CLI, whose sandbox holds the graded compilers.
4. Set the variables:

| Variable | Content |
| --- | --- |
| `MERLIN_IMAGE_INTERFACE` | a copy of `image.md` outside of this folder, which the author cannot read |
| `MERLIN_IMAGE_CHECKER`, `MERLIN_IMAGE_RUNNER` | `evaluator/image_checker.py` and the binary `nvdla-cmod` |
| `MERLIN_REFERENCE_COMPILER` | a finished compiler, if there is one, which stays hidden from the author |
| `MERLIN_AGENT_DENY` | what else the author must not read, separated by `:`, such as NVIDIA's sources, the build of the C model and other compilers |

## Run

```sh
merlin agent doctor run-functional.json
merlin agent run run-functional.json --run-dir OUT
```

`merlin agent run --resume` continues a run that stopped.
