# Inspect a schedule before code generation

With [CCA](README.md) you can look at a schedule before any binary exists, while a wrong plan is still cheap to change.

## From a placed program

This runs on the placed program of the [lowering example](../05-lower-a-program/README.md) and needs no **RTL** facts:

```sh
merlin cca program --placed out/placed/forward/interface.mlir \
  --target examples/designs/gemmini/spec --out out/cca-program
```

`schedule.json` lists each dispatch with the contract its implementation must meet. The first one, shortened:

```json
{"operation": "conv2d", "route": "direct_convolution", "sites": ["matmul_0"],
 "unit": "gemmini", "mapping": "matmul", "tile": [16, 16, 16],
 "contract": {"tensors": [{"name": "image", "access": "read", "dtype": "i8", "shape": [1, 6, 6, 3]},
                          {"name": "weights", "access": "read", "dtype": "i8", "shape": [3, 3, 3, 4]},
                          {"name": "output", "access": "write", "dtype": "i32", "shape": [1, 4, 4, 4]}]}}
```

The dispatch is a whole convolution on 16 × 16 tiles. `opportunities.json` beside it carries `"timing": "unmeasured"`: no cycle count exists before execution. A [calibrated estimate](decide-when-to-measure-a-rewrite.md) can still say which rewrites deserve a timed trial.

## From the commands of a compiler

When an OOT compiler has a `commands` level, stop the compilation after that level and look at what it planned:

```sh
merlin oot compile REPO PLACED --out OUT --design SPEC --facts FACTS --through cca
```

Without a `commands` level, `--through cca` writes the program view above. For commands you saved earlier, use `merlin cca schedule --commands COMMANDS --entry ENTRY`.

Positions in these views count commands of the schedule, not instructions of a binary, and no address or latency is invented.

## Audit an emission

Once the compiler has emitted a binary, [lift](compare-a-binary-with-expert-code.md) it and pass `--emitted LIFT` to `merlin cca schedule`, which fails if the lift does not cover the planned path.

Next: [Compare a binary with expert code](compare-a-binary-with-expert-code.md)
