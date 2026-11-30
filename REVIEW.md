# Review the Atlas compiler from Merlin

Open [the compiler changes](out/review/changes.html) in a browser to filter by file path and expand individual diffs. To review the patches directly in your editor, open [Merlin](out/review/merlin.patch), [Atlas](out/review/atlas-mlir.patch) or [model2MLIR](out/review/model2mlir.patch). All four files live under this Merlin checkout.

In VS Code, open this Merlin folder and use **File → Add Folder to Workspace** for the sibling `atlas-mlir` and `model2mlir` worktrees. Save your local workspace as `merlin-review.code-workspace` to reopen the three repositories together. All three use `refactor/incremental-migration`.

## Implementation

Open the [design contracts](src/merlin/contracts/README.md) to follow spec loading, numerical rules and ISA-derived dialects. The [test generation guide](src/merlin/testgen/README.md) maps each CLI command to its source and the files it writes in an OOT repository. Agent-run instructions live in [agent/prompts](src/merlin/agent/prompts/). The [optimization prompt library](lib/prompts/README.md) explains how Merlin selects compiler guidance from hardware traits.

| Change | Source | Evidence |
|---|---|---|
| One compiler interface for whole phases | [Mixed-program compiler and loader](out/experiments/atlas/oot/python/atlas_mlir_native/mixed.py) · [Minimal matrix product example](out/experiments/atlas/oot/examples/merlin_models/mixed_example.py) | [Host-only and mixed programs from the same input](out/experiments/atlas/oot/out/merlin-full-model/anonymous/) |
| Tile dimensions, storage and continuation limits | [Atlas spec](examples/designs/atlas/spec/) · [OOT ABI validation](out/experiments/atlas/oot/python/atlas_mlir_native/tile_abi.py) | [Runtime and variable-capacity tests](out/experiments/atlas/oot/tests/test_model_executor.py) |
| Platform-owned CCA object placement | [Gemmini platform](examples/designs/gemmini/cca.json) · [ELF loader](src/merlin/tools/cca/objects.py) | [Linked and relocatable RISC-V tests](tests/integration/tools/cca/test_objects.py) |
| Workload-derived test frequencies | [Workload declarations](examples/designs/atlas/spec/app.py) · [Profile extraction](src/merlin/testgen/workload/families.py) · [Grader sampling](src/merlin/oot/grading/families.py) | [Source witnesses and counts](out/experiments/atlas/oot/out/merlin-full-model/resnet50_v1_5/capsules/family-profile.json) · [Generated test suite](out/experiments/atlas/oot/out/merlin-full-model/resnet50_v1_5/capsules/README.md) |

## Executed programs

The latest whole-graph replays use the [Merlin runtime](docs/runtime.md). Each check below compares returned tensors against the independent reference for the captured input. The Atlas results also identify the images and instruction model used. [TinyLlama](out/experiments/atlas/merlin-runtime/tiny_llama/check.json) · [SmolVLA](out/experiments/atlas/merlin-runtime/smolvla/check.json) · [ResNet-50](out/experiments/atlas/merlin-runtime/resnet50/check.json)

The [native recurrent session](out/experiments/gemmini/merlin-runtime/session/session.json) records the two OOT phases, final host slice, and live input bindings in one RV64 ELF.

| Workload | Open the compiled host/device partitions | Open the numerical check |
|---|---|---|
| TinyLlama | [Prefill](out/experiments/atlas/oot/out/merlin-full-model/tiny_llama/execution/mixed/prefill/program.json) · [Decode](out/experiments/atlas/oot/out/merlin-full-model/tiny_llama/execution/mixed/decode/program.json) | [Logits and KV cache](out/experiments/atlas/oot/out/merlin-full-model/tiny_llama/execution/run.json) |
| ResNet-50 | [Forward](out/experiments/atlas/oot/out/merlin-full-model/resnet50_v1_5/mlir_program/mixed/program.json) | [All 54 contractions and 1,000 logits](out/experiments/atlas/oot/out/merlin-full-model/resnet50_v1_5/mlir_program/check.json) |
| SmolVLA | [Prefix](out/experiments/atlas/oot/out/merlin-full-model/smolvla/compiled_phases/mixed/prefix/program.json) · [Denoiser](out/experiments/atlas/oot/out/merlin-full-model/smolvla/compiled_phases/mixed/denoise/program.json) · [Action decoder](out/experiments/atlas/oot/out/merlin-full-model/smolvla/compiled_phases/mixed/action_decode/program.json) | [Action trajectory and independent comparison](out/experiments/atlas/oot/out/merlin-full-model/smolvla/comparison.json) |

The [experiment index](out/experiments/atlas/oot/out/merlin-full-model/index.json) records executed region counts, program hashes, tile geometry and simulator instruction counts. The [complete OOT tree](out/experiments/atlas/oot/) links to the live Atlas worktree, including its dialect definitions, transformations, machine images and tests. The [reproduction guide](out/experiments/atlas/oot/examples/merlin_models/README.md) describes the host operations and simulator environment.

## Refresh the diffs

Run this from Merlin to show committed changes through each checkout's current HEAD. The three base commits precede the whole-model integration and subsequent cleanup. VS Code Source Control shows any uncommitted edits separately.

```sh
python3 tools/review_changes.py --out out/review \
  --repo . 6c8312651 --repo ../atlas-mlir 75bc5774 --repo ../model2mlir aeba8f5
```
