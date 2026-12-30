# Inspect the commands of a sequencer

A hardware loop is a controller inside the device that expands one host command into many **device instructions**. A lift sees only the one command. After this page you can replay the controller's RTL to see the rest.

## Replay the controller

The example uses the fixture [matrix.S](../../tests/fixtures/cca/gemmini/matrix.S) of the Gemmini example design, linked to `matrix.elf` with the entry `kernel`. It needs the FIRRTL of the design, `firtool` and Verilator.

```sh
merlin circt controller --module LoopMatmul --entry kernel --target "$SPEC" \
  --facts "$FACTS" --fir "$MERLIN_GEMMINI_FIR" --elf "$OUT/matrix.elf" --out "$OUT/controller"
```

Merlin simulates the controller module alone and records every instruction it emits.

## Check the order

Compare what the controller issued with what the design says a **matrix product** needs:

```sh
python -m merlin.testgen.qualification.controller_order "$SPEC" --facts "$FACTS" \
  --elf "$OUT/matrix.elf" --out "$OUT/order.json" "$OUT/controller"
```

The check compares the product sequence, the DMA footprint and the local dependencies. Read `local_dependencies.unresolved_reads` in `order.json` before you call a transfer redundant: a sequence can match and still consume a value produced before the captured launch.

The ticks of the replay describe its harness, not the device. The [replay test](../../tests/integration/tools/circt/test_controller_replay.py) runs both steps.

## Unequal reuse within a launch

A controller does not always use every group of operands equally often. A design states this with one `VisitAxis` per loop axis, outermost first: an extent and a short pattern of use counts that repeats along the axis. The convolution controller of the contracts declares four ([stencil.py](../../src/merlin/contracts/isa/stencil.py)):

```python
return (
    VisitAxis(ceil_div(v.channels, lanes), (batches,)),
    VisitAxis(v.tap_rows, y.visits(s.expand, h)),
    VisitAxis(ceil_div(v.tap_columns, self.taps_per_issue), x.visits(s.expand, columns, lanes)),
    VisitAxis(ceil_div(v.depth, lanes), (Formula.constant(1),)),
)
```

A group executes the product of the counts along its path, and a zero skips it. Take an outer axis of two positions with the pattern (1, 3) and an inner axis of three positions with the pattern (1, 0): the active groups run 1, 1, 3 and 3 products. Two products per group would give the same total of eight, which is why the order check compares group by group. The command binding of a design stores the patterns as `visit_axes`. An order that depends on data needs evidence of its own.

Next: [Close a gap to expert code](close-a-gap-to-expert-code.md)
