# Check transfer sizes before scoring

A field of a **transfer** command can encode a row that is longer than the hardware moves in one command. Outputs can still look right on the shapes that were tested. After this page you can add a gate that runs the shapes where such a transfer shows, before any speed is scored.

## The gate

The packaged protocol [full.yaml](../../src/merlin/agent/experiments/defaults/full.yaml) declares it as one tier of the **correctness** group:

```yaml
transfer-boundaries:
  gate_group: correctness
  timeout_s: 600
  argv: ["{python}", -m, merlin.oot, grade-panel, --kind, dense,
         --transfer-probes, --runtime-evidence, --fidelity, cycle-approx, --timeout, "90", --verdict]
```

## Which shapes it runs

The shapes come from the prepared panel of **matrix products**, and the limit comes from the design the compiler holds at that moment: the bits of an operand element and `max_row_bytes` of the mover's `load`. For each mapping the selector looks at the two operands separately, the rows of A along K and the rows of B along N, and picks:

| Case | Shape picked |
|---|---|
| A row just over the limit | The shape whose row exceeds the limit by the least. It is marked `tail` when the row is not a whole number of full loads, otherwise `aligned` |
| A long single row | Among shapes with M = 1, the longest row |

Ties go to the shape with less work. The tier fails when no shape of the panel crosses the limit.

## What it checks

The checker reads the commands that retired inside the timed window of the run. It decodes each transfer with the state that earlier configuration commands set up, and compares format, row bytes and alignment with what the design allows. The verdict records the number of commands and the largest row per direction, and under `metrics` the digests of both designs, `transfer_design_sha256` and `panel_design_sha256`.

## Limits

The check needs a design that declares one mover. A pass covers the traces that ran, not every shape. Replays on **RTL** stay a separate tier.

Next: [Compare coordination strategies](compare-coordination-strategies.md)
