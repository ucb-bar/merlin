# Derive a team from a design

In a team study several authors work on one compiler: a lead keeps it correct and each specialist tunes one family of programs. After this page you can let Merlin derive the specialists from a design and its **public tests**, and say how many of them write at once.

## What the planner reads

```console
$ merlin agent workflow examples/designs/gemmini/spec
  "mappings": {
    "matmul": {"operation": "matmul", "tile": [16, 16, 16], "reduction": "raw_i8",
               "retained_inputs": ["rhs"], "readouts": ["raw", "scaled"], "operand": "operand"}},
  "elementwise": ["byte_pool", "byte_sum"]
```

This is what the design declares (output shortened). Preparation adds the public tests: which programs exist per family, their operand formats and shapes, and how often each occurs in the applications. With **RTL** facts it also records where the geometry of the compute array matches. A matching shape says nothing about throughput.

```text
design + public tests + RTL facts
  └─ merlin agent prepare → prep.json and workflow.json
       ├─ shared checks and the checks of each family
       │    ├─ failure → the lead repairs
       │    └─ family verified → one specialist tunes it
       ├─ each proposal is merged and graded again
       └─ application checks → the qualified compiler
```

## One specialist per family

The team stage of the protocol says `specialists: auto`. Every family with prepared timing tests then gets:

- an owner of `dialect/transforms/passes/<family>/` and `tests/<family>/`,
- a goal, taken from the operators the public tests exercise,
- the gates it must pass before tuning starts (`readiness` in `workflow.json`),
- one measure tier, `<family>-speed`.

A family without a gate of its own gets `<family>-ready`, a replay of its public tests. A protocol can name the specialists itself instead of `auto`:

```yaml
specialists:
  readout:
    goal: Shorten the readout of products.
    measures: [int8-readout-speed]
    requires: {readouts: [scaled]}
```

`requires` may list `mappings`, `formats`, `readouts` or `reductions`, and the configuration is refused when the design does not declare them. The first author of a team is the lead and looks after the interfaces the others share.

 `release_gates` in `workflow.json` lists every gate the combined compiler must pass. Ownership is guidance: the [merge](merge-parallel-compiler-changes.md) still checks every edit.

## How many authors write at once

The number of authors is the smallest of the assignments, the size of the CPU pool, `max_concurrent_authors` of the stage and `--parallel`. The lead counts as an author. With more authors than slots, the authoring time of the stage is divided by the number of waves.

When a slot frees up, the next specialist is chosen by a score from the public gates of the accepted compiler: the mean gap between measured cycles and the largest service demand of a program, times the number of occurrences of the family in the applications (at least one). A family without a profile goes first, and a waiting lead goes before any specialist. An author that is already running keeps its assignment. The score orders a queue. It does not predict savings.

A team study chooses between this and the declared order:

```yaml
experiment: team
allocation: adaptive    # or fixed
```

[el3-fixed-allocation.yaml](../../examples/experiments/full/el3-fixed-allocation.yaml) and [el3-adaptive-allocation.yaml](../../examples/experiments/full/el3-adaptive-allocation.yaml) differ in this key only. Both run at most three authors at once. Compare their plans, input digests and pins before you compare their accepted changes, and repeat a comparison with further seeds before you trust it.

Next: [Start tuning before all checks pass](start-tuning-before-all-checks-pass.md)
