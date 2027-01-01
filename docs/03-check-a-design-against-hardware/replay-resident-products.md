# Replay resident products

A program that covers the requested input rows can still ask for rows
outside the physical **scratchpad**. The [row projection](check-memory-ranges-of-a-sequencer.md)
lets you check these two properties separately.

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

Next → [Check row issue order](check-row-issue-order.md)
