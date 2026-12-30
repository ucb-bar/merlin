# Add an OOT compiler pass

A target pass is a rewrite your [OOT compiler](README.md) applies at one of its levels. After this page you can add one and confirm that it ran.

## Add an entry

Passes are listed in `dialect/transforms/pipeline.json`. A pass runs after the conversion that produces its `after` level, **in list order**. The reference compiler of the [transfer example](../08-compiler-optimizations/count-the-transfers-of-a-dispatch.md) has four entries, among them:

```json
{"name": "widen-loads", "after": "commands", "library": "dense.widen_loads"}
```

This entry runs a pass of the [library catalog](../08-compiler-optimizations/library-of-reusable-compiler-parts.md#the-catalog). An entry names one of three implementations: `library`, the id of a catalog pass; `module`, a Python file under `dialect/transforms/passes/` that exposes `run(text)`; or `transform`, a file with an MLIR transform sequence.

## Check that it ran

Compile a program and look at the receipt, `compile.json`. In the same example:

```json
"passes": ["convert-input-to-merlin-commands", "reuse-operands", "reuse-array", "widen-loads", ...],
"unchanged": {"widen-loads": {"gemmini_device_0": ["found nothing to change"], ...}}
```

A pass listed under `unchanged` ran but changed nothing in that routine, or Merlin refused its rewrite. `merlin oot rtl-checks REPO --gate pass_results` goes further: it builds the compiler once per pass and compares the results of neighbouring versions.

## Edit a library pass

You can copy a library pass into your repository as a `module` and change it. Declare `derived_from` in the entry with the catalog `entry`, its `module`, `sha256` and `checker`. `pass-provenance.json` beside the receipt then records the `origin` of each pass: `library`, `byte_identical` for an unchanged copy, or `declared_derivative` for an edited one. A digest in this record identifies source bytes only, so verify the executable separately.

Next: [Extend another OOT compiler](extend-another-oot-compiler.md)
