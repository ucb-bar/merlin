# Compare a binary with expert code

A lift recovers the **accelerator commands** of a compiled program with their operands. After this page you can lift a build and compare it with an expert program.

## Lift, then analyze

You need a graded case kept with its artifacts (`case_dir`), an expert catalog (`bank`) and one of its ids (`expert`). `target` and `facts` are the [design and its RTL facts](README.md#the-design-boundary). The buffers are those of a 16 × 2048 by 2048 × 2048 INT8 product.

```sh
merlin cca lift --elf "$case_dir/forward.elf" --entry gemmini_device_0 \
  --target "$target" --facts "$facts" --compile-dir "$case_dir/compile" \
  --buffer a0=lhs:32768 --buffer a1=rhs:4194304 --buffer a2=output:131072 --out "$work/lift"
merlin cca analyze "$work/lift" --expert-catalog "$bank" --expert-id "$expert" \
  --out "$work/comparison"
```

Each **`--buffer`** names the tensor behind an argument register and its size in bytes. CCA matches two programs by ranges of named buffers, not by addresses.

A streaming writer can retain its position between calls. CCA leaves its range unknown until it sees a cursor reset. Use `--write-cursors-at-origin` only if every writer starts at its origin, for example after a verified device reset. The lift records that input. A possible advance consumes it, even when the write count is unknown.

## Read the result

Start with `analysis.json`. Each finding has a witness, a list of event ids that you follow into `lifted.json`. `opportunities.json` links each finding to the library passes that could close it ([next page](close-a-gap-to-expert-code.md)).

Every kind of observation has a limit. `local_dependencies` says a device write reaches a read, unless an unknown effect lies in between. `replicated_bodies` finds repeating groups of instructions in a loop, a pattern several source transformations produce. `alternating_buffers` finds A/B/A/B transfers, and only timing shows whether they overlap.

Three more describe storage. `lifetimes` spans each version of a row from its first write to its last resolved read, though the device may reserve the row for longer. `load_windows` gives the storage bands that loads visit, with transitions and run lengths, and says nothing about stalls. `block_scaled.witnesses` shows that codes and scales each reach their consumers.

## Confirm the lift

A lift is a static reading of the binary. `merlin cca oracle` checks it against the commit trace of a real execution. Branches the run did not visit stay unverified.

## Unknown branches

A lift stops at a branch whose direction it cannot decide. `merlin cca explore` replays the program once per assumed direction:

```sh
merlin cca explore --elf "$case_dir/forward.elf" --entry gemmini_device_0 \
  --target "$target" --facts "$facts" --max-runs 7 --max-assumptions 3 --out "$work/explore"
```

The values shown are the defaults: at most seven replays and three assumptions on one path. A register copy keeps the identity of its value, so a repeated comparison reuses the earlier answer, while every load creates a fresh value. An indirect jump to an unknown address ends the walk. Only a trace tells you which path a run took.

Next: [Inspect the commands of a sequencer](inspect-the-commands-of-a-sequencer.md)
