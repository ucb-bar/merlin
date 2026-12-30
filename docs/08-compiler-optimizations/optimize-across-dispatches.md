# Optimize across dispatches

Some optimizations involve more than one dispatch: they **keep a value on the device** between two dispatches, or place a dispatch inside a loop. After this page you can find out where that is possible.

## Connected groups

A connected group is a run of adjacent dispatches of one unit, joined by a path from producer to consumer. A host step between two dispatches closes the group. Ask which groups a [placed program](../05-lower-a-program/README.md) has:

```console
$ merlin schedule program out/placed/forward/interface.mlir --group-candidates
  "group_candidates": {"groups": [], "limit_reached": false, "max_members": 8}
```

The lowering example has none: host operations separate its three dispatches. When a program has groups, look at the ports of one:

```sh
merlin schedule program PLACED --group 0 --group 1 --group-ports
```

The output says which results of the group go to the host and which stay private. Only a private result may live on the device alone, and the OOT compiler must prove its storage lifetime.

Independent products that share a weight form no group. They need a strategy on the [command level](optimize-the-commands-of-one-dispatch.md).

## Branches and loops

By default a product inside an `scf.if` or `scf.for` stays on the host. Three keys of a [plan](../05-lower-a-program/steer-lowering-with-a-plan.md) place such products:

```json
{"schema": "merlin.plan",
 "placement": {"conditional": true, "loops": true, "tensor_loops": true}}
```

`conditional` covers an `scf.if`. `loops` covers a product in an `scf.for` whose matrices the loop does not change, and `tensor_loops` one whose input the loop carries from one iteration to the next.

One call in the program text can then execute zero or many times, so replay the exact inputs of your test and check every executed call. For a branch, check both values of the predicate, and watch the dispatches of the branch not taken as well.

A plan that sets one of these keys together with `automatic` is refused, and [tile reuse](../06-select-dispatches/keep-an-operand-on-the-device.md) needs a schedule without branches and loops.

Next: [Optimize the commands of one dispatch](optimize-the-commands-of-one-dispatch.md)
