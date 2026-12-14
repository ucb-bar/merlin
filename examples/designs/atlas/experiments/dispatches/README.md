# Atlas dispatch experiments

The generated Atlas OOT can lower a selected region to one device image, keep a shared weight on MXU0, and emit a counted loop that computes several output tiles per launch. The dispatch changes were written by hand after the functional generation run. The backend branch contains both the functional baseline and the changes, so the two versions can be compared directly. [Backend source](https://github.com/ucb-bar/merlin/tree/d1de6dcb82536c194ec22a09ed936427a0019613) · [Backend changes](https://github.com/ucb-bar/merlin/compare/64da62fa1bbb344c3100a531b69fe49cc4c939cd...d1de6dcb82536c194ec22a09ed936427a0019613)

## Measurements

Penguin counted cycles and retired instructions from launch to halt. The totals exclude host execution, host packing and simulator startup. Both capsule comparisons used the archived public inputs and two additional seeds. Every live output matched its independent golden. The checks also verified the encoded images, traced DMA addresses, and checked memory outside the allowed writes after each launch.

| Workload | Launches | Device cycles | Retired instructions |
| --- | ---: | ---: | ---: |
| Matmul, bias and ReLU in separate launches | 3 | 16,477 | 112 |
| One launch with intermediates in local vector memory | 1 | 10,506 | 83 |
| One launch with intermediates in registers | 1 | 9,465 | 66 |
| Two shared-weight matmuls in separate launches | 2 | 9,126 | 64 |
| Both matmuls in one launch | 1 | 7,926 | 53 |
| TinyLlama fixture, one output tile per launch | 656 | 113,278,080 | 962,224 |
| TinyLlama fixture, one launch per matrix product | 9 | 80,033,350 | 658,904 |
| Prior handwritten atlas-mlir on the same fixture | 656 | 74,111,184 | 1,652,448 |

For the two-panel matmul with bias and ReLU, keeping both intermediates in registers reduced VLOAD/VSTORE counts from 10/6 to 6/2. For the two 16×4 by 4×16 products, the grouped image issued two matmuls and loaded and pushed the shared weight once. The two separate images loaded and pushed it twice.

The 32-token TinyLlama fixture used hidden width 2,048 and MLP width 5,632. The same host partition and half-scaled synthetic gate weights were used for both arms. The runner selected the grouping and executed the remaining layer operations on the host. Every one of the 656 device tiles matched an ordered BF16 reference, and the three final tensors matched the handwritten baseline bit-for-bit. Automatic grouping of the full graph by a fresh backend is still open.

## Replay

Run from the Merlin root with the Atlas frontend dependencies installed. Use the generated 21-program Atlas corpus, a prepared kit containing `cca.json` and `facts/facts.json`, and the Rust Penguin binary built with RTL numerics. The original run used Merlin `fea467ab0`, Penguin source `bb2d5cdfb085a46ea533e5635ebd7a55ce44b532` and executable SHA-256 `fc22137deac9a72f8b9a8d74a85af27b574ff7575746a41b31480b0d9eefb240`. [Generate the corpus](../../../../../docs/derivation-capsules.md) · [Prepare the Atlas kit](../compiler/README.md)

```sh
export ATLAS_CAPSULE_CORPUS=/path/to/corpus
export ATLAS_EXPERIMENT_KIT=/path/to/prepared-kit
export MERLIN_PENGUIN_MODEL=/path/to/npu-model-rs
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
work=$(mktemp -d)
scripts=examples/designs/atlas/experiments/dispatches
git clone --branch experiment/atlas-dispatches https://github.com/ucb-bar/merlin.git "$work/oot"
git -C "$work/oot" checkout --detach d1de6dcb82536c194ec22a09ed936427a0019613
python -m pytest -q "$work/oot/tests"
python "$scripts/dispatch_bench.py" "$work"
python "$scripts/driver_check.py" "$work"
```

The capsule runner executes the recorded split and fused choices in Penguin and writes a result JSON per arm. The driver check recompiles all 21 original sources, compares each image with the functional baseline digest, and checks selected single-region images through the normal OOT command. Multi-image selections use the experiment’s launch-list runner.

Layer replay additionally needs the compiled fixture directory containing `full-v3-optimized/manifest.json`, `full-v3-optimized/model.so` and `capture-full/inputs.npz`; the handwritten run’s three reference outputs in an NPZ file; and the fixture’s host ABI loader. [Fixture preparation](https://github.com/ucb-bar/atlas-mlir/blob/794b8706b8e3319a8f409cb1f84921e030034f61/docs/generalized-tinyllama-layer.md) · [Host ABI loader](https://github.com/ucb-bar/merlin/blob/43eb62138f548ffed1f325bdbc5fdafc3cc57665/src/merlin/llvmlower/abi.py)

```sh
for mode in single grouped; do
    python "$scripts/projection_bench.py" "$work" "$fixture" "$reference_outputs" "$host_abi" "$mode"
done
```
