# Extend an out-of-tree compiler

Use `extends` when a system adds a hardware unit to a working base compiler. Pin the base, declare which operations change owners and implement the new conversions in the extension.

## How the repositories are organized

```text
system-mlir/
├── merlin-oot.json       units, operation claims and base pin
├── base/core-mlir/       unmodified base compiler
├── dialect/matrix/       new dialect
└── conversion/
    ├── input_to_matrix/  claim supported operations
    └── matrix_to_llvm/   lower them after the base runs
```

In the [composition test](../tests/unit/oot/test_oot_composition.py), the base has two levels. The extension handles its own operations first and finishes code generation for the combined program.

```text
input ──► matrix ──► tile ──► isa ──► llvm
           │          └─ base ─┘      ▲
           └──── extension ───────────┘
```

| Action | Manifest field | Ownership after composition |
| --- | --- | --- |
| `add` | `name`, `unit` | The extension owns a new operation |
| `replace` | `replaces` | The extension takes over an existing operation |
| `alternative` | `alongside` | Both implementations remain available |
| `disable` | `disables`, `reason` | The operation becomes unavailable |

Unclaimed operations stay with the base. The [resolver](../src/merlin/oot/repository/composition.py) checks each unit, rejects duplicate dialect levels and verifies the base commit and tree digest. A base can itself extend another compiler. A standalone device-image compiler cannot serve as the base.

## Building an SoC compiler on a base

Set `BASE` to a versioned compiler with declared `units`, `operations` and `accepts`. Use a new destination and a level name distinct from the base's levels.

```sh
SYSTEM=out/scratch/system-mlir
merlin oot new "$SYSTEM" --target system --flavor xdsl --levels matrix \
  --unit matrix_unit --extends "$BASE"
merlin oot check "$SYSTEM"
```

Inspect the generated claims in `merlin-oot.json`. Implement the conversion hooks before running `merlin oot probe "$SYSTEM"`. The probe checks the combined stage chain. Use `merlin oot run` with the system's simulator for a numerical check.

For an agent-authored extension, set `oot.extends` in its run configuration to a base run or Git repository and a pinned ref.

```json
{"from": "out/base-run", "ref": "version-2"}
```

The run records the base identity in `experiment/reproduce.json`. Use `merlin oot export RUN DEST` to export the version history. See the [repository contract](oot-repository-format.md) and [live C++ integration test](../tests/integration/oot/test_oot_live.py).
