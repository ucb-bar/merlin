# Check when written data becomes readable

A bank can accept the last row while a reader still sees old data.
Declare each bank's **write queue** in [sys.py](../../examples/designs/radiance/spec/sys.py).

```python
shared_store="scratchpad",
posted_writes=PostedRows(depth=2),
```

`merlin design system examples/designs/radiance/spec --qualify` generates
a synthetic queue trace from this geometry. It checks an early consumer
and a consumer at the first sample where every row is visible.

## Check a supplied trace

Use two archived packets with invented timing for
one 16-row load.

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

The checker requires disjoint full rows and one observation per row
in a write-only batch. Banks proceed independently. A full queue cannot
accept a row on its dequeue edge. The batch digest binds observations to
the system, receiver and packets. Verify values and
any cache effects.

## What the pinned hardware shows

In receiver `266c593`, `Scratchpad.scala` lines 278–289 queue writes
outside the busy calculation at lines 761–762. In cluster `ff85626`,
`GemminiTile.scala` lines 334–361 expose busy at offset `0x20` and a
running loop count at `0x28`. Neither guarantees that a row reached SRAM.

With the [mailbox build environment](check-commands-against-a-system.md#row-guards-on-isolated-rtl),
run `pytest -q tests/integration/contracts/test_mailbox_completion.py`.
This [fixture](../../tests/integration/contracts/test_mailbox_completion.py)
uses isolated queue, tracker and SRAM logic with a single routing stage.
Of 512 delay combinations, 224 exposed idle with a row still queued.
Four outstanding store requests kept busy asserted through all 24
response orders.

A separate Verilator run connected the generated receiver to
`RadianceSharedMem` in `RadianceSingleClusterConfig`. It supplied DMA
responses and sampled receiver idle directly. Across 96 loads in four
banks the last row reached SRAM two cycles after idle plus any injected
delay on the final grant. With a second client delaying write responses,
individual rows took 3–54 cycles from issue to SRAM.

Of 320 reads on a Muon port, 128 returned old data under injected
stalls. Another 64 collided with writes. Treat those values as
unspecified. These experiments bypass software polling. Measure the
actual handoff before relying on any delay.

[Check memory shared between hardware threads](check-memory-shared-between-hardware-threads.md)
