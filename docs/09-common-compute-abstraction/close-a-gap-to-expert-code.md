# Close a gap to expert code

A [CCA](README.md) finding is a **hypothesis**: the expert does less of something than your compiler. After this page you can turn one into a pass and check the gain.

## Find the pass

A finding names passes of the [catalog](../../lib/transformations/catalog.json). Each pass declares the effect you should see when it worked:

```console
$ merlin cca contracts --entry dense.stage_weights
  "precondition": "Independent K slots, one M tile, matching producers and readers, no explicit completion edges",
  "expected_effect": "more weight bank switches at equal requests, bytes and product order",
  "possible_cost": "larger issue prefix, paired loop body and more live rows",
  "observation": {"metric": "weight_staging.band_sequence.changes", "direction": "increase", ...}
```

The precondition tells you whether the pass applies, and `observation` names the metric that must move. Add the pass to the [pipeline of your compiler](../07-out-of-tree-compilers/add-an-oot-compiler-pass.md).

## Compare the variants

Build the compiler with and without the pass and [lift](compare-a-binary-with-expert-code.md) both. On the same inputs and harness, compare the load requests per operand, the bytes loaded before the first product, and the cycles.

Equal request counts can hide a change. The pass above keeps requests and bytes and changes only how often the device switches between storage bands, which is why the contract names its own metric.

One shape does not qualify a pass: `merlin cca screen-panel` screens a rewrite over a panel of shapes. Timing stays unmeasured until the program runs. From two such panels you can [calibrate a static estimate](decide-when-to-measure-a-rewrite.md) that picks the shapes worth a trial.

An expert program written for a different workload supports a hypothesis only.

## Check what an author used

At [experiment level](../11-run-experiments/README.md#experiment-levels) EL4 an author may query expert programs through CCA. As the evaluator, keep three records apart. A grant establishes access. A broker call records that the author observed something. A verified change needs its own grade and a check of the emitted program.

```sh
merlin cca verify-citation "$ANALYSIS_JSON" --broker-log "$AUTHOR_LOG" --citation "$CITATION"
```

This binds a hint to the evaluator's broker log. `merlin cca qualify` then rechecks the cited change on two grades you kept. Even a change that matches an expert program cannot establish why the author chose it.

Next: [Decide when to measure a rewrite](decide-when-to-measure-a-rewrite.md)
