# Match a program against indexed equations

After this page you can run the indexed search on a PyTorch program and read which instructions match where.

You need PyTorch, model2MLIR and xDSL. The [example](../../tests/integration/contracts/test_math_machine.py) builds four small machines and checks three programs against a snapshot of each.

```sh
out=out/tools/testgen/indexed-example
python -m tests.integration.contracts.test_math_machine "$out"
spec="$out/filter-vector/spec"
merlin design match "$spec" "$out/block.pt2" --out "$out/matches.json" --egraph "$out/egraph.mlir"
```

`block.pt2` is a **convolution** followed by ReLU that returns both results. The summary shows what each machine found in it:

```sh
$ jq -c 'map_values(.matches.block)' "$out/summary.json"
{"array":[],"filter":["window"],"filter-vector":["window","rectify"],"vector":["rectify"]}
```

The vector machine alone still matches the ReLU, taking its input from the host.

## One match

```sh
$ jq -c '.matches[0] | {mapping, instruction, site, source, inputs}' "$out/matches.json"
{"mapping":"window","instruction":"FILTER","site":"v4","source":"aten.conv2d.default","inputs":["v0","v1"]}
```

`site` is the value the instruction would produce and `source` the operator it came from. The match is mathematical: `device_execution` in the same report stays `unverified`.

## Handoffs

Where the design declares a path, `fusion_candidates` lists the handoffs along it:

```sh
$ jq -c '.fusion_candidates[0] | {mappings, handoffs, outputs}' "$out/matches.json"
{"mappings":["window","rectify"],"handoffs":[{"consumer":"v5","port":0,"producer":"v4","storage":"words"}],"outputs":["v4","v5"]}
```

Both `v4` and `v5` are outputs, because the program returns the raw convolution too. `refusals` lists what did not match and why. A kernel without an engine still matches, and extraction then reports `missing_dataflow`.

To check the equations themselves, regenerate their tests and run them:

```sh
merlin design support "$spec" --out "$out/recheck"
MERLIN_DESIGN_SPEC="$spec" python -m pytest -q "$out/recheck/tests/test_support.py"
```

Each case agrees between eager PyTorch, the exported program and interpreted MLIR.

Next: [Choose among instruction matches](choose-among-instruction-matches.md)
