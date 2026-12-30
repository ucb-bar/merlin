# Count the transfers of a dispatch

The second question about an [optimization](README.md) is whether the program does less of the targeted work. After this page you can count what each dispatch **loads and stores**, before and after the passes.

## Compile to commands

The example compiles the [lowering example](../05-lower-a-program/README.md) with a generated reference compiler. It needs `mlir-opt` on `PATH`.

```sh
spec=examples/designs/gemmini/spec
merlin lower tests/fixtures/frontend/int8 --design "$spec" --out out/placed
merlin oot new out/commands --target gemmini --flavor xdsl \
  --levels commands,isa --input merlin.placed --design "$spec"
merlin oot compile out/commands out/placed/forward/interface.mlir --out out/build
```

The generated compiler runs four library passes on the `commands` level and writes the module before and after each pass under `out/build/ir/`.

## Count

`merlin schedule products` replays the commands of each routine against the design and prints the transfers per tensor:

```console
$ merlin schedule products out/build/ir/5-commands.mlir --before out/build/ir/2-before.mlir --design "$spec"
"gemmini_device_0": {"commands": 34, "tensor_payloads": {
    "lhs": {"direction": "load", "transfers": 6, "bytes": 216},
    "rhs": {"direction": "load", "transfers": 3, "bytes": 108},
    "output": {"direction": "store", "transfers": 1, "bytes": 256}},
  "before": { ... the same counts ... }}
```

In this **convolution** the image `lhs` holds 108 bytes and 216 are loaded: every byte is read twice. A pass that widens loads shows fewer `transfers` for the same `bytes`. A pass that keeps an input on the device shows fewer `bytes`. Neither count is a time, so finish with a [timed run](../10-run-programs/run-one-binary-on-several-simulators.md).

A region that only copies data, written with DMA operations, has a checker of its own. `merlin schedule dma INPUT --out DIR` resolves every transfer to byte ranges, follows the tags and writes the proof as `dma-proof.json` beside the checked `dma.mlir`. It refuses, for example, a read of the destination before the wait. With `--overlap` it tries up to 16 ways to start an independent transfer before an earlier wait and keeps the first valid one ([test_dma.py](../../tests/unit/compiler/schedule/test_dma.py)).

## When nothing changes

In the example the counts before and after are equal: two of the four passes rewrote commands, but none removed a transfer. `out/build/compile.json` says what each pass left alone and why:

```json
"unchanged": {"reuse-operands": {
    "gemmini_device_0": ["found nothing to change", ...],
    "gemmini_device_1": ["found nothing to change",
                         "resident compute axes are not independent original source coordinates"]},
  "widen-loads": {"gemmini_device_0": ["found nothing to change"], ...}}
```

Read this list before you conclude that a pass is broken. A refused rewrite is reported here too.

Next: [Optimize across dispatches](optimize-across-dispatches.md)
