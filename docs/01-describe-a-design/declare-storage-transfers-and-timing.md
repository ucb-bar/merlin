# Declare storage, transfers and timing

Gemmini can issue a store before the host can read its result. To describe that gap, follow one tile from the array through local memory to the host.

[Gemmini’s `sw.py`](../../examples/designs/gemmini/spec/sw.py) binds the selected build (`self.cfg`) to its instructions (`self.isa`). Its [`Architecture`](../../src/merlin/contracts/architecture.py) class places six methods after `name` and `unresolved`, with helpers at the end.

| Method | Question it answers |
| --- | --- |
| `storage()` | How many elements fit in a physical row? |
| `compute()` | Which instructions implement a product? |
| `dataflow()` | [Which engine can use its result?](declare-engines-and-paths.md) |
| `transfers()` | Which paths move rows between host and device? |
| `execution()` | When can another operation use those rows? |
| `interface()` | Which ports and commands carry the transfers? |

Merlin derives the software target and command traffic from these declarations. A transfer-only design can return `None` from `dataflow()`.

## Storage

Gemmini gives its scratchpad and accumulator different element widths.

```python
spad = Memory.view("scratchpad", cfg.scratchpad, format="operand", bits=OPERAND_BITS,
                   bank_mapping="contiguous_rows")
sums = Memory.view("accumulator", cfg.accumulator, format="accumulator", bits=ACCUMULATOR_BITS)
```

On the 16-wide build, a row of 8-bit operands occupies 16 bytes. A row of 32-bit sums occupies 64 bytes. Each view refers to the physical memory in [`config.py`](../../examples/designs/gemmini/spec/config.py). Capacity alone cannot tell you which bank holds a row. Leave `bank_mapping` open until you know the layout.

## Mappings

A mapping ties an equation to the storage and instructions that implement it. Gemmini’s `matmul` mapping reads the scratchpad and writes the accumulator. A store can return the full accumulator value or a [scaled result](declare-arithmetic.md#reading-the-result). The [instruction](declare-instructions.md#a-command) selects which one reaches the host.

## Transfers

Consider a store of three 16-byte rows starting at address `0x1000` with a 64-byte host stride.

| Row | First byte | Last byte |
| --- | --- | --- |
| 0 | `0x1000` | `0x100f` |
| 1 | `0x1040` | `0x104f` |
| 2 | `0x1080` | `0x108f` |

The store writes 48 bytes. Each 48-byte gap between rows stays untouched. A single continuous range would incorrectly report a conflict with a buffer in one of those gaps.

For a direct transfer, [the one-transfer example](example-design-with-one-transfer.md#swpy) shows how to express addresses, byte counts and row counts. For a [sequencer](declare-a-sequencer.md), the loop bounds and stride settings also determine which requests occur.

## Completion and timing

Gemmini’s `execution()` names the event that counts for each direction.

| Declaration | What software can infer |
| --- | --- |
| `load=RowEvent.WRITTEN` | The load has written its local rows. |
| `store=RowEvent.DISPATCHED` | The store has been dispatched. The final host write may still be pending. |

Before a host program can rely on the 48 bytes above, the platform must establish [when the writes become visible](../03-check-a-design-against-hardware/check-when-written-data-becomes-readable.md). For an engine with a fixed latency, see how [Atlas](../../examples/designs/atlas/spec/sw.py) uses `IssueTiming`.

Next → [Declare engines and paths](declare-engines-and-paths.md)
