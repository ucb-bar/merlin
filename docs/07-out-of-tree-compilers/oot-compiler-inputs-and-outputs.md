# OOT compiler inputs and outputs

Merlin talks to an [OOT compiler](README.md) through one command and a few files. After this page you know what your compiler is handed and what it writes back.

## The command

The manifest gives the command under `compiler.compile`. The starter's is:

```json
"compiler": {"build": [],
             "compile": ["{python}", "tools/compile.py", "{input}", "--out", "{out}", "--context", "{context}"]}
```

Merlin fills in the placeholders. `{input}` is the [placed program](../05-lower-a-program/README.md). `{context}` is a file Merlin writes for every compile with the **quantization** recipe, the knob values and the available dispatches.

`accepts` in the manifest lists the dispatch forms your compiler lowers, such as `dispatch` for a bare product or `dispatch_bias_relu_scale` for one that absorbs the whole quantized epilogue. Merlin hands the compiler no other form ([forms.py](../../src/merlin/oot/repository/forms.py)).

A `dispatch` of a design with FP8 products widens both factors to FP32, multiplies them and rounds the sums to the format of the result. If the mapping loads the weight by its other axis, the dispatch takes it as it is stored and transposes it inside. A `dispatch_elementwise` applies one operation, such as an addition or a ReLU, to each element of tensors of **any** rank and size. The compiler splits both into the tiles of the unit.

## The receipt

The compiler writes the IR of each level and a receipt, **`compile.json`**. This one comes from the [transfer example](../08-compiler-optimizations/count-the-transfers-of-a-dispatch.md), shortened:

```json
{"schema": "merlin.oot.compile",
 "stages": [{"level": "commands", "ir": "ir/5-commands.mlir"},
            {"level": "isa", "ir": "ir/6-isa.mlir"},
            {"level": "llvm", "ir": "ir/7-llvm.mlir"}],
 "passes": ["convert-input-to-merlin-commands", "reuse-operands", "reuse-array", "widen-loads",
            "overlap-loads", "lower-merlin-commands-to-gemmini-isa", "convert-gemmini-isa-to-llvm"],
 "abi": "merlin.c"}
```

`stages` names one file per declared level and `passes` every conversion and pass that ran. A level you skip is an error. Print custom operations in generic MLIR syntax, so that Merlin can read the files without importing your compiler.

## The calling convention

With `"abi": "merlin.c"`, the entry `forward` takes pointers to the inputs in argument order, followed by pointers to caller-owned results. Device writes must be complete before it returns.

With `"host_compilation": "merlin"`, as in the starter, your compiler defines only the device functions and Merlin compiles the host code. A compiler created with `--output device_image` returns an image, which the runtime [calls from MLIR](../10-run-programs/compile-and-link-host-code.md#call-a-device-image).

## Grouped calls and published commands

A compiler with its own calling convention, or one that lowers several dispatches into one routine, implements `host_graph_with_context(source, device_llvm, context)` in place of `host_graph` and lists the routines under `dispatch_groups` in the receipt. Merlin checks them against the placed program, so grouping needs `merlin.placed` input.

A compiler with a `commands` level can publish the exact commands it handed to its emitter. The receipt entry `command_scf` points to `command-scf-lowering.json`, which binds each dispatch to its routine and to the digests of `command-plan.txt` and `commands.mlir`. Inspect the dependencies with:

```sh
merlin schedule commands OUT/command-scf-lowering.json --receipt --effects
```

The command verifies the digests before it reads the commands.

Next: [Add an OOT compiler pass](add-an-oot-compiler-pass.md)
