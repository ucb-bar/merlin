# Describe a design

Pick an instruction you know. For Gemmini’s `MVOUT`, you might want to know which rows it reads, whether it scales the values, or when the host can use them. Each question takes you to a different part of the design.

[![The six design files feed validation, which supplies the target dialect, tests, scheduling and CCA.](../assets/figures/design.svg)](../assets/figures/design.svg)

*Follow a hardware fact from its source file through validation to the compiler tools that use it.*

## The six files

A component has six core files under **`spec/`**. Here is how to follow a store through [Gemmini](../../examples/designs/gemmini/README.md).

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
8. [Extend an instruction layout](extend-an-instruction-layout.md)
9. [Reuse vector encodings](reuse-vector-encodings.md)
10. [Declare instructions](declare-instructions.md)
11. [Declare vector instructions](declare-vector-instructions.md)
12. [Declare tile instructions](declare-tile-instructions.md)
13. [Declare a sequencer](declare-a-sequencer.md)
14. [Follow matrix panels through a launch](follow-matrix-panels.md)
15. [Bind scale and codebook transfers](bind-scale-transfers.md)
16. [Declare arithmetic](declare-arithmetic.md)
17. [Declare mixed precision](declare-mixed-precision.md)
18. [Share lookup tables between designs](share-lookup-tables.md)
19. [Declare elementwise mappings](declare-elementwise-mappings.md)
20. [Declare storage, transfers and timing](declare-storage-transfers-and-timing.md)
21. [Choose a software interface](choose-a-software-interface.md)
22. [Bind an array to its instructions](bind-an-array-to-its-instructions.md)
23. [Declare engines and paths](declare-engines-and-paths.md)
24. [Declare vector lanes and thread groups](declare-vector-lanes-and-thread-groups.md)
25. [Declare lane arithmetic and mask updates](declare-lane-arithmetic-and-mask-updates.md)
26. [Declare applications](declare-applications.md)
27. [Describe a system](describe-a-system.md)
28. [Check memory fit and schedule feasibility](check-memory-fit-and-schedule-feasibility.md)

Next → [Example design with one transfer](example-design-with-one-transfer.md)
