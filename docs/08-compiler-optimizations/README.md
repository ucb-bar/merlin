# Compiler optimizations

An optimization changes how an [OOT compiler](../07-out-of-tree-compilers/README.md) executes a dispatch: which data it loads, in which order, and what it keeps on the device. After this page you know the three questions that establish such a change as correct and faster.

## Three questions

Compare two builds of the same source on the same inputs and engine, and answer in this order:

1. Is every output still exact?
2. Did the executable do less of the work the optimization targets?
3. Did the whole program finish in fewer cycles?

Take two products that share a weight `W`. The optimization loads `W` once.

```text
load W → A × W → Y           ┌→ A × W → Y
                         load W
load W → B × W → Z           └→ B × W → Z
```

Both `Y` and `Z` must survive, and the executed commands must show fewer loads of `W`. A compiler can save loads and still lose cycles, for example by waiting after every **partial sum**, so count the cycles of the whole program too.

The first question needs two checks: a numerical replay on your inputs, and a rebuilt schedule, which catches reordered effects and swapped results of equal shape.

## The levels of a schedule

| Level | Decides | Checked with |
|---|---|---|
| [Program](optimize-across-dispatches.md) | Order of host steps and dispatches | `merlin schedule program` |
| Plan | Tile geometry, storage and issue order of one dispatch | `merlin schedule verify` |
| [Commands](optimize-the-commands-of-one-dispatch.md) | Every load, product, store and [wait](check-the-waits-of-a-schedule.md) of one dispatch | `merlin schedule commands`, `products` |
| Execution | The commands issued and the cycles | [Replay](../10-run-programs/run-one-binary-on-several-simulators.md) |

[![The device compiler emits code for a checked dispatch. The linker joins it to the host program before execution.](../assets/figures/scheduling.svg)](../assets/figures/scheduling.svg)

*Follow the dispatch down the left side. The host keeps its call sites and buffer arguments until link time.*

## Evidence to require

For one region, test shapes around storage and **transfer** boundaries and pair the cycles. For a connected group, check every live result and time the complete group. A rule that prefers one schedule for a class of shapes needs paired trials on at least two shapes that differ in a physical extent ([frozen preferences](turn-measurements-into-a-compiler-rule.md)). Whatever the scope, bind the executable, the engine pin, the input and the counter window to the same result.

## Pages in reading order

1. [Count the transfers of a dispatch](count-the-transfers-of-a-dispatch.md)
2. [Optimize across dispatches](optimize-across-dispatches.md)
3. [Optimize the commands of one dispatch](optimize-the-commands-of-one-dispatch.md)
4. [Check the waits of a schedule](check-the-waits-of-a-schedule.md)
5. [Turn measurements into a compiler rule](turn-measurements-into-a-compiler-rule.md)
6. [Library of reusable compiler parts](library-of-reusable-compiler-parts.md)
7. [Model of device storage and instructions](model-of-device-storage-and-instructions.md)

Next: [Count the transfers of a dispatch](count-the-transfers-of-a-dispatch.md)
