# Lower a program

`merlin lower` turns a captured model into a placed program: standard MLIR in which the work for an accelerator sits in separate functions. After this page you can run it and read what it decided.

## Run it

The bundle [tests/fixtures/frontend/int8](../../tests/fixtures/frontend/int8/bundle.json) holds one program, `forward`: a **convolution** followed by two matrix products, quantized to INT8.

From the repository root, after [installing Merlin](../get-started.md#install-merlin), run the following commands. You can also [try the placement notebook](../../examples/tutorials/README.md#run-in-google-colab).

```sh
spec=examples/designs/gemmini/spec
merlin lower tests/fixtures/frontend/int8 --design "$spec" \
  --check each --stages --out out/placed
```

**`--design`** selects the hardware description that determines which placements are legal. **`--check each`** asks Merlin to compare intermediate programs and the final placement with the original on the supplied inputs. Look for `bit-exact` in the summary.

A **site** is an operation where Merlin decides who computes it. Here the convolution and both matrix products each become a separate Gemmini dispatch. The host runs the surrounding operations.

## Read the placed program

`out/placed/forward/interface.mlir` is the placed program. Its entry function calls one private function per dispatch:

```mlir
%161 = "func.call"(%160, %9) <{callee = @__merlin_dispatch_2}>
         : (tensor<16x4xi8>, tensor<4x4xi8>) -> tensor<16x4xi32>
"func.func"() <{sym_name = "__merlin_dispatch_2", sym_visibility = "private", ...}> ({
    ... linalg.generic: extend both i8 operands to i32, multiply, add ...
}) {merlin.placement = {unit = "gemmini", mapping = "matmul", sites = ["matmul_1"], ...}}
```

The body is the exact computation the unit must perform ([how a region becomes a dispatch](conversion-of-regions-into-dispatches.md)). The attribute names the unit and the mapping of the [design](../01-describe-a-design/README.md). An [OOT compiler](../07-out-of-tree-compilers/oot-compiler-inputs-and-outputs.md) replaces each call with device code.

## Read why

`placement.json` records, per site, the legal alternatives, the one chosen and the reason:

```json
{"site": "matmul_0", "shape": [16, 27, 27, 4], "placed": "gemmini", "variant": 1,
 "why": "default: largest legal region on the first preferred unit",
 "alternatives": [
   {"unit": "host", "variant": null},
   {"unit": "gemmini", "variant": 0, "mapping": "matmul", "exit": "raw", "absorbs": 0},
   {"unit": "gemmini", "variant": 1, "mapping": "matmul", "exit": "raw",
    "parameters": {"direct_convolution": {"kernel": [3, 3], "filters": 4, ...}}}]}
```

The first site had three choices: stay on the host, run as a plain product, or run as a whole convolution. Merlin took the largest.

## Pages in reading order

1. [Steer lowering with a plan](steer-lowering-with-a-plan.md)
2. [Conversion of regions into dispatches](conversion-of-regions-into-dispatches.md)
3. [Check a placed program](check-a-placed-program.md)
4. [Quantization and its effect on fusion](quantization-and-its-effect-on-fusion.md)

Next: [Steer lowering with a plan](steer-lowering-with-a-plan.md)
