# Describe a design

Pick an instruction you know. For Gemmini’s `MVOUT`, you might want to know which rows it reads, whether it scales the values, or when the host can use them. Each question takes you to a different part of the design.

## The six files

A component has six core files under `spec/`. Here is how to follow a store through [Gemmini](../../examples/designs/gemmini/README.md).

| File | What to look for |
| --- | --- |
| [`config.py`](declare-sizes-memories-and-ports.md) | How wide is a row in this build? |
| [`isa_encoding.py`](declare-instruction-encodings.md) | Which bits select the source row and the full-width readout? |
| [`isa.py`](declare-instructions.md) | Where does `MVOUT` get its host address and row stride? |
| [`nums.py`](declare-arithmetic.md) | How does a 32-bit sum become an 8-bit result? |
| [`sw.py`](declare-storage-transfers-and-timing.md) | Which bytes does the store write? What does dispatch tell the host? |
| [`app.py`](declare-applications.md) | Which outputs does the application check, and with what tolerance? |

For a new component, try the [one-transfer example](example-design-with-one-transfer.md) and look up the [names Merlin expects](design-declarations-by-hardware-fact.md#names-merlin-looks-for). If the hardware combines existing components, a [system](describe-a-system.md) can describe the whole arrangement in `sys.py` alone.

## What a design leaves open

The hardware sets the limits. Within those limits the compiler chooses a schedule.

| Constraint in the design | Decision left to the compiler author |
| --- | --- |
| Rounding after each ordered update | Which loops can move without changing a result |
| Two physical weight slots | Whether to alternate slots and how early to prefetch |
| The application returns an intermediate | Which fused regions preserve that result |

To see how other accelerators express these choices, browse the [bundled designs](../../examples/designs/README.md).

## Pages in reading order

1. [Example design with one transfer](example-design-with-one-transfer.md)
2. [Example design with one computation](example-design-with-one-computation.md)
3. [Load and export a design](load-and-export-a-design.md)
4. [Lint and inspect a design](lint-and-inspect-a-design.md)
5. [Design declarations by hardware fact](design-declarations-by-hardware-fact.md)
6. [Declare sizes, memories and ports](declare-sizes-memories-and-ports.md)
7. [Declare instruction encodings](declare-instruction-encodings.md)
8. [Declare instructions](declare-instructions.md)
9. [Declare a sequencer](declare-a-sequencer.md)
10. [Declare arithmetic](declare-arithmetic.md)
11. [Declare elementwise mappings](declare-elementwise-mappings.md)
12. [Declare storage, transfers and timing](declare-storage-transfers-and-timing.md)
13. [Declare engines and paths](declare-engines-and-paths.md)
14. [Declare vector lanes and thread groups](declare-vector-lanes-and-thread-groups.md)
15. [Declare lane arithmetic and mask updates](declare-lane-arithmetic-and-mask-updates.md)
16. [Declare applications](declare-applications.md)
17. [Describe a system](describe-a-system.md)
18. [Check memory fit and schedule feasibility](check-memory-fit-and-schedule-feasibility.md)

Next → [Example design with one transfer](example-design-with-one-transfer.md)
