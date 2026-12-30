# Optimize the commands of one dispatch

On the `commands` level an OOT compiler holds every load, product, store and wait of one dispatch. After this page you can inspect them and find a library strategy that rewrites them.

## Look at the commands

Take `5-commands.mlir` from the [transfer example](count-the-transfers-of-a-dispatch.md) and list the commands of its third routine:

```console
$ merlin schedule commands out/build/ir/5-commands.mlir --effects --dispatch 2
"commands": [{"operation": 22, "instruction": "lhs_load", "awaits": [], ...},
             {"operation": 50, "instruction": "weight_load", ...},
             {"operation": 73, "instruction": "preload", ...},
             {"operation": 79, "instruction": "compute", ...},
             {"operation": 98, "instruction": "store", ...}]
```

A small product is five commands: load both operands, preload the accumulator, compute, store. `awaits` lists the commands each one depends on ([waits and completion](check-the-waits-of-a-schedule.md)).

## What a pass must preserve

A pass may reorder, widen or remove commands, but must keep the dependency of every consumer on the load that feeds it, every contribution along the reduction axis, the stores of the output, and the typed buffers the host passes in. Merlin refuses a rewrite that breaks one of these ([unchanged passes](count-the-transfers-of-a-dispatch.md#when-nothing-changes)).

## Find a strategy

A strategy is an entry point of the [library](library-of-reusable-compiler-parts.md) that decides whether a transformation fits a program. List the ones a design admits:

```sh
merlin lib transforms examples/designs/gemmini/spec --strategies systolic
```

[windows.py](../../lib/transformations/target/systolic/dense/windows.py) plans **matrix products** and whole convolutions. [shared_rhs.py](../../lib/transformations/target/systolic/shared_operands/shared_rhs.py) handles products that share a weight. [sums.py](../../lib/transformations/target/systolic/elementwise/sums.py) and [pools.py](../../lib/transformations/target/systolic/elementwise/pools.py) move residual addition and pooling to the unit.

The window planner picks its block size by an estimate measured on one machine. Elsewhere it may select a slower block, never a wrong one.

Next: [Check the waits of a schedule](check-the-waits-of-a-schedule.md)
