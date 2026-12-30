# Out-of-tree (OOT) compilers

An **out-of-tree (OOT) repository** holds the compiler for one design: its dialects, the conversions between them, its passes and a manifest that tells Merlin how to call it. After this page you can create one and find your way around.

## Create a starter

Run from the Merlin root with a fresh destination. The example uses the Gemmini example design.

```console
$ SPEC=examples/designs/gemmini/spec
$ OOT=out/scratch/gemmini-compiler
$ merlin oot new "$OOT" --target gemmini --flavor xdsl --levels auto \
    --design "$SPEC" --input merlin.placed --author-lowering --split-pipeline
wrote 42 files to out/scratch/gemmini-compiler
$ merlin oot check "$OOT" --design "$SPEC" --input merlin.placed
warning conversion  conversion/input_to_tile never mentions the dialect it produces (gemmini_tile)
warning conversion  conversion/tile_to_isa never mentions the dialect it produces (gemmini_isa)
...
ok
```

The warnings tell you what is left to write. `--levels auto` uses the levels Merlin can generate from the design, here `tile` and `isa`, and `--author-lowering` leaves every conversion to you. Without it, and with `--levels commands,isa`, the starter is a working reference compiler.

## Find your way around

The manifest `merlin-oot.json` declares the chain of levels from the input down to LLVM:

```json
{"schema": "merlin.oot", "target": "gemmini", "flavor": "xdsl", "input": "merlin.placed",
 "dialects": [{"level": "tile", "name": "gemmini_tile", "path": "dialect/tile", ...},
              {"level": "isa", "name": "gemmini_isa", "path": "dialect/isa", ...}],
 "conversions": [{"from": "input", "to": "tile", "path": "conversion/input_to_tile", ...},
                 {"from": "tile", "to": "isa", "path": "conversion/tile_to_isa", ...},
                 {"from": "isa", "to": "llvm", "path": "conversion/isa_to_llvm", ...}],
 "accepts": ["dispatch", "dispatch_tile"], "host_compilation": "merlin"}
```

The chain may not skip a level. Each `path` is a directory you fill in. Your [passes](add-an-oot-compiler-pass.md) go in `dialect/transforms/` and policies that apply before placement in `global-opt/`. `runtime/` holds the [host options](../10-run-programs/configure-the-host-code-build.md) or the adapter of a device image, and `experiment/` the observations of a study, never passes. The docstrings of [manifest.py](../../src/merlin/oot/repository/manifest.py) and [hooks.py](../../src/merlin/oot/repository/hooks.py) define every key and file.

## Compiler input and receipt

Merlin runs one command of the manifest on a [placed program](../05-lower-a-program/README.md), and your compiler answers with the IR of each level and a receipt ([details](oot-compiler-inputs-and-outputs.md)).

## Prepared artifacts

Before a study, Merlin adds the evidence an author may use: the design and **RTL** facts, legal dispatch candidates under `experiment/dispatch/`, and tests with reference outputs under `tests/`. `PREPARED.md` is the index of all of it. Keep any existing compiler for the same design outside the preparation, authoring and grading of a fresh experiment. [Notebook 02](../../examples/tutorials/02-experiment-prep.ipynb) runs the preparation.

## Pages in reading order

1. [OOT compiler inputs and outputs](oot-compiler-inputs-and-outputs.md)
2. [Add an OOT compiler pass](add-an-oot-compiler-pass.md)
3. [Extend another OOT compiler](extend-another-oot-compiler.md)
4. [Check and run an OOT compiler](check-and-run-an-oot-compiler.md)

Next: [OOT compiler inputs and outputs](oot-compiler-inputs-and-outputs.md)
