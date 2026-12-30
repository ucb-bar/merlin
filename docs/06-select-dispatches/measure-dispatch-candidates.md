# Measure dispatch candidates

Legality tells you which candidates are allowed, not which is faster. After this page you can run the measurements that decide and plug in your own runner.

## Run the built-in runner

The runner compiles each candidate with an OOT compiler and times a full call of `forward` on an engine, **host work** included:

```sh
merlin lower BUNDLE --design SPEC --dispatch-rv64 --dispatch-oot OOT --dispatch-engine ENGINE \
  --dispatch-invocation first --dispatch-budget 16 --dispatch-repeats 3 --out out/dispatch-study
```

`--dispatch-invocation` selects the [first or the warm call](../10-run-programs/README.md#first-and-warm-calls). The two can rank candidates differently.

Merlin transfers a winning option to equivalent sites and measures the combined program again. A tie or a regression keeps the incumbent. The search tries one change at a time and can miss options that only improve together.

## Steer the search

Keys under `placement.automatic` in a [plan](../05-lower-a-program/steer-lowering-with-a-plan.md) change what is tried:

```json
{"schema": "merlin.plan",
 "placement": {"automatic": {"priority": "device_first", "unmatched": "default"}}}
```

`priority` orders the trials: the default `round_robin` gives each candidate one trial before later choices, and `device_first` prefers the greatest gain in device operations. `unmatched` says what happens to a program without a pinned selection: an error by default, the general policy with `default`. A third key, `cost_models`, prunes the search with cycle intervals you supply ([bounded_plan](../../src/merlin/compiler/placement/bounds.py)).

## Use your own runner

`--dispatch-runner` substitutes a program of yours. It receives the path of a `merlin.dispatch_trial.v1` request and prints one object:

```json
{"schema": "merlin.dispatch_measurement.v1", "trial_sha256": "…", "context_sha256": "…",
 "cycles": 1000, "exact": true}
```

`context_sha256` must be stable for one compiler, hardware and protocol, because Merlin compares only measurements with the same context. Set `exact` only after your runner checked the outputs.

`merlin oot dispatch` keeps the candidates of a capture in an OOT repository ([notebook 02b](../../examples/tutorials/02b-dispatch-and-native-validation.ipynb)). The ids in such a catalog belong to one capture. What you carry over to other programs are passes and `placement.automatic.fusion` rules, never ids.

Bound tiles have a search of their own: [keeping an operand on the device](keep-an-operand-on-the-device.md).

Next: [Keep an operand on the device](keep-an-operand-on-the-device.md)
