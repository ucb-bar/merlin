# Extend another OOT compiler

When a system adds a **hardware unit** to a design that already has a compiler, its compiler can extend that one. After this page you can create such an extension.

## Create the extension

The base must be a Git checkout of the same flavor, or you pass its commit with `--base-commit`. The extension needs a level name the base does not use.

```console
$ merlin oot new "$SYSTEM" --target system --flavor xdsl --levels matrix \
    --unit matrix_unit --extends "$BASE"
$ merlin oot check "$SYSTEM"
error   dialect     dialect level matrix (dialect/matrix) declares no ops: add an @irdl_op_definition op
chain: input -> matrix -> tile -> isa -> llvm
  system.matmul_i8                     system
```

Merlin copied the base to `base/gemmini-mlir` and put the added level in front of the base's chain. The check exits with status 1 until `dialect/matrix/` defines an operation.

## Claim operations

The manifest of the extension pins the base and claims operations on the added unit:

```json
"extends": {"target": "gemmini", "path": "base/gemmini-mlir", "commit": "...", "tree_sha256": "..."},
"units": [{"name": "matrix_unit", "summary": "..."}],
"operations": [{"name": "system.matmul_i8", "action": "add", "unit": "matrix_unit", "summary": "..."}]
```

Each claim has one of four actions. `add` introduces an operation the base does not have, `replace` takes over a base operation, `alternative` offers a second implementation, and `disable` removes one. Operations you do not claim stay with the base. Merlin verifies the commit and tree digest of the base, so the vendored copy cannot drift.

## How a compile runs

The conversions of the extension run first and claim its operations. The chain of the base then lowers what is left. After you define the operations and the conversions, `merlin oot probe "$SYSTEM"` checks the combined chain. The [composition test](../../tests/unit/oot/test_oot_composition.py) exercises each action.

## Extend during a study

An author can write the extension in a [study](../11-run-experiments/write-and-launch-a-study.md). Set `extends` under `oot` in the run configuration to an earlier run or a Git repository:

```yaml
oot:
  extends: {from: out/base-run, ref: version-2}
```

`ref` is optional and defaults to the latest version tag of the base, or to its `HEAD`. The run records the identity of the base in `experiment/reproduce.json` of the compiler, and `merlin oot export RUN DEST` exports the history of its versions.

Next: [Check and run an OOT compiler](check-and-run-an-oot-compiler.md)
