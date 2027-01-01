# Lint and inspect a design

If you changed a **store instruction**, how can you tell whether Merlin sees the write? Start in the repository root with the [Gemmini example](../../examples/designs/gemmini/spec/).

```sh
python -m pip install -e '.[spec]'
SPEC=examples/designs/gemmini/spec
merlin design lint "$SPEC"
```

Plain `lint` reads the source without running it. It catches layout errors such as a missing instruction class. `--python` runs Ruff and mypy. Both `--effects` and `inspect` execute the bundled design, so use them only with code you trust.

```sh
merlin design lint "$SPEC" --python --effects
merlin design inspect "$SPEC" --architecture --control |
    jq '.architecture.effects.MVOUT'
```

For Gemmini’s store, the report includes the following fields.

```json
{
  "local": "declared",
  "read_footprint": false,
  "write_footprint": true
}
```

Here the footprints describe **host memory**. `MVOUT` reads local rows and writes host memory, so only the write footprint is present. To find the local read, follow `source` in [the instruction body](declare-instructions.md#a-command). To find out when the host can read the result, look at [completion and timing](declare-storage-transfers-and-timing.md#completion-and-timing).

## What changed?

| Change | A useful comparison |
| --- | --- |
| Instruction or encoding | Check which operands a legal word selects. Try a field value just beyond the limit and check that the encoder rejects it. |
| Mesh size or field width | Repeat the boundary case on another supported build. Compare the limits with that build’s RTL. |
| Refactor | Compare the [exported views and command binding](load-and-export-a-design.md#export-a-snapshot) before and after. Source hashes change even when the behavior stays the same. |
| System or parent component | Run [`merlin design system`](describe-a-system.md) on the affected profiles. The [inventory](../03-check-a-design-against-hardware/inventory-the-bundled-designs.md) separates inherited files from each system’s own files. |

For changes shared across designs, run the full set of declarations and contract tests.

```sh
merlin design lint examples/designs --all --python --effects
python -m pytest -q tests/unit/contracts tests/unit/test_no_target_names.py
```

A passing check establishes what Merlin can derive from the declarations. [Checking a design against hardware](../03-check-a-design-against-hardware/README.md) takes independent observations. Report numerical agreement, device execution and performance separately.

For field completion in VS Code, `merlin design editor "$SPEC" DIR` creates a workspace with a lint task.

Next → [Design declarations by hardware fact](design-declarations-by-hardware-fact.md)
