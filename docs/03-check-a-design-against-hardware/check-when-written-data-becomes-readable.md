# Check when written data becomes readable

A command can return when a bank accepts the last row. A reader can still
see the old value while that row waits to leave the queue. In a system
with one non-bypassing FIFO per contiguous bank, declare the queue alongside
the **shared store** in [sys.py](../../examples/designs/radiance/spec/sys.py).

```python
shared_store="scratchpad",
posted_writes=PostedRows(depth=2),
```

`merlin design system examples/designs/radiance/spec --qualify` generates
a synthetic queue trace from this geometry. It checks an early consumer
and a consumer at the first sample where every row is visible.

## Check a supplied trace

The following example uses two archived packets and invented times for
one 16-row load. Run it with a fresh output directory in the task.

```sh
out=$(mktemp -d "$TMPDIR/rows.XXXXXXXX")
spec=examples/designs/radiance/spec
printf '%s\n' '[[2142331,1048833,256],[69251195,4296015872,4503668346847232]]' > "$out/packets.json"
merlin design system "$spec" --gateway-packets "$out/packets.json" --out "$out/scope.json"

for use in 20 28; do
  jq --argjson use "$use" '{
    batch_sha256: .gateway.visibility.batch_sha256,
    idle: 20, use: $use,
    writes: [range(0;16) as $r | (if $r == 15 then 8 else 0 end) as $stall |
      {command: 1, row: $r, enqueue: ($r+1), issue: ($r+2+$stall), visible: ($r+5+$stall)}]
  }' "$out/scope.json" > "$out/trace-$use.json"
  merlin design system "$spec" --gateway-packets "$out/packets.json" \
    --gateway-writes "$out/trace-$use.json" | jq '.gateway.visibility'
done
```

| First use | Rows pending at idle | Rows pending at use | Result |
|---:|---:|---:|---|
| 20 | 1 | 1 | `early_use` |
| 28 | 1 | 0 | `visible_at_use` |

A cycle denotes the sample immediately **before** its rising edge.
`enqueue` and `issue` name the edges that accept a row and send it onward.
`visible` is the first sample where the entire updated row is available
to the reader. Obtain this event independently at the destination.
`idle` denotes a successful status poll following the final enqueue.

The checker binds the packet order, system and receiver to the trace.
It requires a write-only batch of disjoint full rows. Each row must
have exactly one matching observation. A full queue cannot accept a row
on its dequeue edge. Banks can proceed independently. The checker
does not infer data values, execution, cache visibility on another
core or safety of later overwrites. A trace supplied by the caller
can establish consistency only. The scope still needs an independent
source for its observations.

## What the pinned hardware shows

The [test fixture](../../tests/integration/contracts/test_mailbox_completion.py)
extracts the command tracker, bank queue, busy and status equations, store
transaction mask and registered SRAM write from digest-checked sources.
Use the [mailbox build environment](check-commands-against-a-system.md#row-guards-on-isolated-rtl)
and run `pytest -q tests/integration/contracts/test_mailbox_completion.py`.

The receiver revision starts with `266c593`. Its `Scratchpad.scala`
lines 278–289 enqueue external writes. Lines 726 and 735 signal a returned
transfer. The busy expression at 761–762 omits the bank queue.
`Controller.scala` lines 209–219 accept the corresponding write responses
without tracking them. The separate store writer tracks outstanding
sources in `DMA.scala` lines 397–408. On the cluster side, revision
`ff85626`, `GemminiTile.scala` lines 334–361 expose busy at offset
`0x20` and a running loop count at `0x28`. The latter counts valid loop
callbacks and unroll pulses. A zero there can coexist with a pending store.

The probe supplies grants, response timing, final row markers and loop
pulses. It uses a single elastic stage in place of the routed interconnect
and the live load tracker in place of a reservation station with no other
users. The SRAM write enable comes from `RadianceSharedMem.scala` line 285.
These cuts allow controlled tests without an integrated chip simulation.

* Of the 512 combinations of three independent delays from zero to seven
  cycles, 224 exposed idle with a row still queued. In 456 cases the
  destination was still pending at the first idle sample. These counts
  describe the chosen inputs. They are not probabilities.
* Four outstanding store requests kept busy asserted through the final
  response for all 24 response permutations.
* The archived FP8 load prefix after setup names 128 commands and 2,048
  rows in bank zero. Every injected marker arrived in order. Holding the
  final grant for eight cycles exposed idle with row 2,047 still queued.
  The observed trace failed immediate reuse and passed delayed use.

The 21 FP8 and 33 FP4 batch allocation checks still assume completion
between batches. Establishing it on an integrated instance needs actual
bus and SRAM observations for those executions. Fixed delays from this
probe cannot supply that evidence.

Next: [Check memory shared between hardware threads](check-memory-shared-between-hardware-threads.md)
