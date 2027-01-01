# Check row issue order

The [four example packets](check-memory-ranges-of-a-sequencer.md)
put a result on top of a live input. The [controller replay](replay-resident-products.md)
compares **issue order** with and without a stall.

## An overlap the controller misses

The control at `LoopMatmul.scala` lines 1667–1680 estimates the
BF16 span as 2 × 4 × 4 × 16 = 512 rows. Packing doubles each output
axis. The stores cover [512, 2560), four times that span.

| Input start | Controller sees overlap | Stores issued early under stall | Rows also needed later |
| ---: | --- | ---: | ---: |
| 1008 | yes | 0 | 0 |
| 1024 | no | 2 | 16 |
| 2560 | no | 2 | 0 |

The stall holds execute full for 20 cycles from (k, j, i) =
(7, 0, 2) while the store port stays ready. Otherwise execute has
priority. For input start 1024, the second early store covers four
rows at each of 1136, 1264, 1392 and 1520.

The reservation station checks the older store against each later
compute in isolation. Lines 325–337 of `ReservationStation.scala`
produce [1024, 1512). Lines 443–453 make the first three readers depend
on that store. The fourth has no dependency. Neither outcome enforces
the desired read-before-overwrite ordering. A schedule can avoid this
hazard by keeping the live input disjoint from the complete output span.

This synthetic overlap is separate from the archived placements.
The probe models queue pressure, format and accepted transfers.
It omits the mesh, physical data, other clients and full queue timing.

## Check a trace with the CLI

Set `RowUse.visits` for uniform ports. Activation rows are read once
per output column tile, weights once and result rows written once.
Without visit counts the checker reports ranges only.

Use `gateway.launch_rows.batch_sha256` from the four packets. It
identifies the system, receiver, packet stream and projected uses.
Supply a JSON object with these fields.

| Field | Meaning |
| --- | --- |
| `batch_sha256` | Digest from the matching run |
| `launch` | Zero-based packet index, here 3 |
| `point` | `issue` for accepted commands or `access` for actual reads and overwrites |
| `events` | All observed ranges in cycle order, each like `{"operand":"lhs","rows":[1024,1040],"cycle":2}` |

```sh
merlin design system examples/designs/radiance/spec \
  --gateway-packets "$OUT/reuse.json" --gateway-order "$OUT/events.json" \
  | jq '.gateway.launch_rows.order'
```

The [test](../../tests/integration/contracts/test_resident_panels.py)
constructs two complete traces from **RTL** issue. Both have 672 events
and 512 overlapping rows. Continuous execution gives `read_before_write`.
With the stall, 16 rows give `write_before_final_read`. For example,
row 1136 is in a store issued at cycle 230 and a read issued at cycle 270.

Missing visits, unexpected rows and duplicate observations of one
operand row in a cycle invalidate the trace. Simultaneous reads and
overwrites remain unresolved. Verify the trace source separately.
Issue order alone establishes neither physical visibility nor
full-chip numerical corruption.

Next → [Check operands held in vector registers](check-operands-held-in-vector-registers.md)
