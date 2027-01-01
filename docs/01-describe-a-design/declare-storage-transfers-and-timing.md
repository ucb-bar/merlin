# Declare storage, transfers and timing

Choose the [architecture](../../src/merlin/contracts/architecture.py)
that matches the software interface. Each method sees the same
configuration and instruction catalog.

## Storage

Use `SystolicArchitecture` for an array with a **scratchpad**, a separate
accumulator and symmetric DMA with greedy reads. The configuration
provides both physical memories and the bus. Each format pairs the
software view name with an arithmetic element or a raw container width
in bits. Specify a bank mapping only when the hardware establishes it.

[Gemmini](../../examples/designs/gemmini/spec/sw.py) reads signed elements
and needs a mover wide enough for its widest local row.

```python
scratchpad_format = "operand", Element
accumulator_format = "accumulator", Accumulator
scratchpad_mapping = "contiguous_rows"
dma_unordered = ("load", "store")
whole_rows = True
```

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) interprets each
byte according to the active format. It adds a managed scale store and
keeps the DMA limit at the bus width.

```python
scratchpad_format = "packed_byte", 8
scratchpad_mapping = "contiguous_rows"
accumulator_format = "bf16", BF16
auxiliary = ("scale_memory",)
dma_unordered = ("load", "store")
```

The name in `auxiliary` selects the banks declared in
[the configuration](../../examples/designs/mx_gemmini/spec/config.py).
The controller manages the scale store. A program cannot address it as
another operand scratchpad.

## Transfers

For this array family, `dma_unordered` explicitly names the directions
without a host ordering guarantee. The default `whole_rows=False` leaves
the row limit at the DMA limit. Enabling it widens the row bound when
necessary. Physical packet sizes still come from the bus. Other memory
organizations can supply their own `transfers()` on `Architecture`.

When an instruction itself touches host memory, describe the bytes with a typed **`Transfer`**, as [a design with one transfer](example-design-with-one-transfer.md#swpy) does. Addresses, byte counts and row counts are different types, so mixing them fails when the design loads.

## Completion and timing

`execution()` says when the effect of a command becomes visible and which resources it holds.

```python
def execution(self) -> hw.Execution:
    return hw.Execution.reserved(
        rows=self.rows.transfer(flush="FLUSH", repeat="pixel_repeats"), ingress="rocc_ready_valid",
        load=hw.RowEvent.WRITTEN, store=hw.RowEvent.DISPATCHED, extensions=("zba", "zbb", "zbs"),
        visibility="Bind the final host memory write and its visibility to the software completion event.",
    )
```

A load counts once its rows are written, a store once it is dispatched. The `visibility` field records which guarantee still needs evidence. For a fixed latency use `IssueTiming`, as the bundled Atlas design does in its [`sw.py`](../../examples/designs/atlas/spec/sw.py).

Next → [Choose a software interface](choose-a-software-interface.md)
