# Check memory ranges of a sequencer

A legal base row can still put an operand outside storage. It can also
place the result on top of an input. For example, these four packets
configure a packed product and deliberately put the output on top of
one operand.

```sh
printf '%s\n' '[[2142331,124932,281474976710656],[304132219,0,34360000516],[807448699,1024,4096],[270577787,0,2199023256120]]' > "$OUT/reuse.json"
merlin design system examples/designs/radiance/spec --gateway-packets "$OUT/reuse.json" \
  | jq '.gateway | {status, launch_rows}'
```

All three spans fit. The left operand occupies rows [1024, 1536), the
right [3584, 4096) and the result [512, 2560). The report records the
intersection in `reused_rows`. The output producer needs evidence that
each affected input row has been consumed before reuse. No input moves
were supplied, so both reads show 512 missing rows. The status stays
`partial`.

## Author the equations once

The [matrix controller](../../examples/designs/mx_gemmini/spec/sw.py)
uses one traversal for issue counts and local reads.

```python
domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=OFFSET_LIMIT)
resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)
```

The two addresses come from the same **setup command**.

```python
**self.resident.bind(loop.local.a, loop.local.b),
```

Both reads share the direct product guard.

```python
*resident.reads(requires=local_product),
```

The left operand spans I and K and streams past each of J weight groups.
The right operand spans K and J. It is loaded once and held across I.
Its base is the exclusive end minus the projected row count. The result
can have a different row count per tile. These declarations produce the
same `RowUse` records as an explicit range. A false `when` means an inactive port. An unknown guard,
an unproved `requires` or an unresolved address prevents a range claim.
The checker preserves negative and oversized ranges before any hardware
truncation. CCA records the same equations in the lifted loop's
`local_rows`. System assembly captures the ordered equations from the same import as
the design. The gateway checks the source hashes and design identity
before using that immutable data. It needs no second spec import or
physical decoder catalog. A flat snapshot without this binding leaves
the projection unavailable.

## What the checks establish

The [gateway test](../../tests/integration/contracts/test_system_issuer.py)
uses separate archived programs with synthetic host addresses. Each of
four FP8 launches has 128 preceding full-row moves per input. Each of
eight FP4 launches has 32. Each covers the requested input rows exactly
once. All 12 right operands exceed the selected instance. Subtracting
8,192 from both the high move destinations and the corresponding right
endpoints brings every range into bounds. Four unavailable vector
commands remain in each program.

The projection describes the requested program on the full receiver,
including configuration retained across commands excluded on the
instance. Those exclusions still fail admission. Move coverage counts
destinations since the preceding projected launch, without certifying
data contents, residency or completion. The report separates launch
violations from direct command violations and retains at most eight
example launches. A controller with other unchecked effects still
appears in `unresolved`. Results cover full dense panels, with BF16
output for the declared complete groups.

```sh
pytest -q tests/unit/contracts/test_launch_rows.py tests/unit/tools/cca/test_plane_layouts.py
MERLIN_TEST_ISSUER_SRC="$ISSUER" pytest -q -rs \
  tests/integration/contracts/test_system_issuer.py -k physical_gateway_program
```

## Replay the issue engines

Use the [Chisel environment](check-commands-against-a-system.md) and the pinned
receiver at `266c593`. The [fixture](../../tests/integration/contracts/test_resident_panels.py)
runs the extracted execute engine, scratchpad store engine, arbiter,
store row expander and reservation-station dependency predicate.

```sh
MERLIN_TEST_MAILBOX_MATRIX="$CLUSTER_MATRIX_REPO" MERLIN_TEST_ISSUER_SRC="$ISSUER" \
pytest -q -rs tests/integration/contracts/test_resident_panels.py
```

The test injects the bounds, addresses, launch words and the matching
throughput flags with operands resident and accumulator offset zero.
It varies acceptance and repeats each launch with the original addresses
at two capacities, then with rebased addresses on the smaller instance.
The 12 launches in each pass issue 10,240 preload and compute commands
plus 192 stores. The test checks the tile visits, addresses, accumulation
bits, store chunks and the exact result rows. The 256 physical accumulator
rows are all used. Each of eight output tiles produces 2,048 rows once.
The smaller instance drops high address bits on every right operand.
Rebasing fixes the requested range while preserving those physical reads.

### An overlap the controller misses

The four example packets above are a counterexample at a legal row
address. The control at `LoopMatmul.scala` lines 1667–1680 estimates the
BF16 span as 2 × 4 × 4 × 16 = 512 rows. Packing doubles each output
axis. The stores cover [512, 2560), four times that span.

| Input start | Controller sees overlap | Stores issued early under stall | Rows also needed later |
| ---: | --- | ---: | ---: |
| 1008 | yes | 0 | 0 |
| 1024 | no | 2 | 16 |
| 2560 | no | 2 | 0 |

The supplied stall holds execute full for 20 cycles from (k, j, i) =
(7, 0, 2), with the store port ready. Without the stall the arbiter
gives execute priority and all stores issue after execute goes idle.
The second early store at input start 1024 covers four rows at each of
1136, 1264, 1392 and 1520 that later compute commands read.

The reservation station checks the older store against each later
compute in isolation. Lines 325–337 of `ReservationStation.scala`
produce [1024, 1512). Lines 443–453 make the first three readers depend
on that store. The fourth has no dependency. Neither outcome enforces
the desired read-before-overwrite ordering. A schedule can avoid this
hazard by keeping the live input disjoint from the complete output span.

This is a synthetic alias, separate from the archived placements. The
probe supplies queue pressure, format selection and accepted transfers.
It omits the mesh, physical row data, other arbiter clients and timing of
the complete queue. The counterexample establishes a possible reversal
at issue under the supplied signals. It does not demonstrate a wrong
numerical result on an integrated system.

### Check a trace with the CLI

For a port with a uniform number of visits, set `visits` on its
`RowUse`. This example reads each activation row once per output column
tile. Each weight row is preloaded once and each result row is written
once. An unknown visit count leaves the range visible but prevents
an order verdict.

Run the four-packet example above and take `gateway.launch_rows.batch_sha256`
from the result. The digest covers the system, receiver, complete packet
stream and projected uses. Supply a JSON object with these fields.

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
constructs two complete traces from RTL issue. Both have 672 events
and 512 overlapping rows. Continuous execution gives `read_before_write`.
With the stall, 16 rows give `write_before_final_read`. For example,
row 1136 is in a store issued at cycle 230 and a read issued at cycle 270.

The checker rejects missing visits, unexpected rows and duplicate
observations of the same operand row in one cycle. A read and overwrite
in the same cycle remain unresolved. The digest binds the trace to a
question. The caller still has to establish the observation source.
An issue trace provides no guarantee of completion or physical visibility.

Next: [Check operands held in vector registers](check-operands-held-in-vector-registers.md)
