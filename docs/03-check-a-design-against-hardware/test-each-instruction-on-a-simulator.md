# Test each instruction on a simulator

After this page you can run each command of a design on a simulator and tell a confirmed effect from a lucky one.

A probe is a short generated program that exercises one command and reads back what it changed. The suite builds one per instruction form and predicts every output byte from the design.

```sh
python -m merlin.testgen.qualification.suite "$SPEC" --facts "$OUT/facts" \
  --commands --engine "$ENGINE" --check-omissions --out "$OUT/probes"
```

Without `--engine` the suite only predicts. It lists open obligations in `obligations.json` and exits nonzero while any remain. Where a form uses registers the design does not bind, the entry names them under `missing_register_bindings`, with the RTL facts to look for under `missing_storage_facts`.

## What counts as observed

A probe earns credit only when every byte it reads back was predicted, and leaving out the tested command would change a known byte. A load that adds zeros to existing data proves nothing. `--check-omissions` runs that second program for real, after the full one matched. The second program leaves out the command together with its own settings, so the check covers them as a group.

The same option tests [partial setting writes](../01-describe-a-design/declare-instructions.md#a-write-that-changes-part-of-a-setting) with three programs: set a stride directly, set another value and update it, and omit the update. The first two must agree on every byte and the third must differ.

Reserved bits are checked in the encoding: flipping one must make the decoder refuse. Ignored bits need the simulator. `--probe-unused` of `python -m merlin.testgen.qualification.streams` reruns a passing program with them inverted.

## Replay captured commands

To check a sequencer, compare what it really issued with what the design predicts.

```sh
python -m merlin.testgen.qualification.replay "$SPEC" --facts "$OUT/facts" \
  --out "$OUT/replay" "$CAPTURES"/*.json
```

Each capture holds a `commands` array of `word`, optional `pc`, and `rs1`/`rs2` or a `scalar` map. Replay recomputes state and memory effects from the design alone. Check `source_matches` before you attribute a result to the design in front of you. The [MX-Gemmini sequencer notes](../../examples/designs/mx_gemmini/controller-effects.md) list the assumptions such a replay rests on.
## Machines without interlocks

For a machine that software must schedule, `streams --images` also writes `serial.bin`, padded with the declared delays, to run with automatic interlocks off. A command whose delay the design does not bound is listed under `unmodeled_timing`. The padding is a test input. Do not read performance from it.

Next: [Inventory the bundled designs](inventory-the-bundled-designs.md)
