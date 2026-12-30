# Check consecutive starts of a sequencer

A **configuration slot** selects latched parameters. A stage can have a separate
position in a row store. To check operand retention across launches, inspect
both. Two different configuration slots can select the same rows.

## Declare the transition once

In [the matrix sequencer](../../examples/designs/gemmini/spec/isa.py), the author
supplies the condition for starting the controller and the condition under
which each stage advances. The physical store supplies the number of rows.

```python
rotation=rotate(
    "accumulator", rows=cfg.accumulator.rows,
    seed=all_of(negate(flags.skip_load_d), host_output),
    product=all_of(negate(flags.skip_execute), next_output),
    store=all_of(negate(flags.skip_store), next_output),
)
```

Each position starts at zero. For a controller with `S` slots and `R`
rows, a stage at position `i` sees base row `i * R / S`. Its next position is
`(i + advance) % S`. A refused launch changes neither the selected
slot nor the stage positions. A missing operand can make a subsequent base
unknown. The checker requires a row-addressed store of the declared capacity
and an integral partition size.

The [ISA replay](../../src/merlin/contracts/isa/transitions.py) and
[CCA lift](../../src/merlin/tools/cca/lifting.py) report the base before each
launch. In CCA, look at `hardware_loop_launches[].rotation`. The report
describes positions conditional on execution from reset. A base for an
inactive stage does not establish a **transfer**. Equal bases alone establish
neither a shared value nor completion.

## Exercise it

```sh
python -m pytest -q tests/unit/contracts/test_isa_transitions.py
export MERLIN_CIRCT_FACTS=/path/to/checked-facts
export MERLIN_TEST_CONTROLLER_RTL=/path/to/GemminiRocketConfig/gen-collateral
python -m pytest -q -rs tests/integration/contracts/test_controller_service.py \
  -k 'guard or independent_stage'
MERLIN_TEST_LOOP_BANKS=1 python -m pytest -q -rs \
  tests/integration/contracts/test_controller_banks.py
```

The first test uses an independent ten-row machine. The simulator tests
need the matching generated RTL or the two pinned engines, respectively.
The facts directory contains a `gemmini/` child. The bank test writes
`outputs.json` next to the per-case ELFs in its pytest directory, including
the engine identities and ELF hashes.

* The five skip bits give 32 masks. Only the all-skipped launch remains
  busy through cycle 1023 under both service conditions. The test confines
  this case to the isolated controller.
* The generator varies the 31 progressing masks, four scratchpad and
  increment settings, and three samples of the 64-bit output address.
  Both service conditions matched all 372 predictions against the second
  launch's LOAD3, PRELOAD and STORE row fields. The isolated harness
  consumes command words without accessing memory at the probe addresses.
* The [bare-metal test](../../tests/integration/contracts/row_reference/BankPair.c)
  checks both accumulator partitions and both host outputs. It uses
  ordinary host output, all progressing masks and a null-A control.
  The GSIM path matched the independent two-row calculation in all 32 cases.
  The pinned Spike extension disagreed on 30 first outputs and 24 second
  outputs. In those 24 cases the second launch started with split bases.

| First launch | Second seed, product, store rows | Second GSIM output | Second Spike output |
|---|---|---:|---:|
| All stages enabled | 512, 512, 512 | 58 | 58 |
| Skip seed | 0, 512, 512 | 52 | 58 |
| Skip execution | 512, 0, 512 | 23 | 58 |
| Skip store | 512, 512, 0 | 46 | 58 |

For the skipped seed, the second product adds 5 × 7 to the
previously initialized 17 at row 512. Its new seed of 23 went to row 0.
A test that only checked an isolated product would miss this failure.
Keep the disagreement visible when selecting a functional oracle.
These witnesses cover one-tile products and the pinned configurations.
They establish no timing advantage or general safety of skipping a stage.

Next: [Check the timing of memory loads](check-the-timing-of-memory-loads.md)
