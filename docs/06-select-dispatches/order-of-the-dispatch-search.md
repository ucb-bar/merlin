# Order of the dispatch search

[Automatic selection](README.md) cannot measure every combination of candidates, so it samples them in a fixed order. After this page you can tell what a search covered, limit what it tries and say what a trial request contains.

## Components and covers

Candidates that compete for the same sites form a component. A cover assigns every site of a component to a candidate or to the host. The search record of the [worked example](README.md#read-the-search-record) has three components, the first being:

```json
{"sites": ["matmul_0"], "baseline": "b0a00aed…",
 "options": {"b0a00aed…": ["22a744af…"], "a02db0ab…": ["36a058f5…"], "a7012334…": ["d0e6c6a4…"]},
 "total_covers": 3, "complete_for_candidates": true}
```

All three covers of this site are listed. A component lists at most `placement.automatic.limit` options, 64 by default. Past that the list is a sample. `total_covers` still gives the exact number when the candidates are contiguous runs of sites, and `null` otherwise.

## The order of sampling

The baseline comes first. Then the search takes one cover per fusion strategy, such as `direct_convolution` or `row_stack`, with groups as wide as possible. Next it halves the group width of each strategy down to two, which compares one large group against several smaller ones. Single substitutions and a plain enumeration fill what is left of the limit.

A wide group can cost more than it saves, because stacking operands means copying them on the host. `concat_bytes` of a trial counts those bytes. Bound them and the group sizes in a [plan](../05-lower-a-program/steer-lowering-with-a-plan.md):

```json
{"schema": "merlin.plan", "placement": {"automatic": {
  "fusion": {"prefer": ["row_stack"], "min_products": 2, "max_products": 8, "max_concat_bytes": 65536}}}}
```

[policy.py](../../src/merlin/compiler/placement/policy.py) lists the strategies and checks these keys.

## A trial request

A runner receives one request per trial ([experiment.py](../../src/merlin/compiler/placement/experiment.py)):

```python
"schema": "merlin.dispatch_trial.v1",
"scope": "whole_program",
"designs": units,
"bundle_sha256": sha256_file(bundle / "bundle.json"),
"program": program,
"interface": str(interface),
"interface_sha256": pin,
"regions": selected,
```

`interface` is the path of the placed program to compile, and `regions` names the unit and sites of each dispatch. `trial_sha256` is a digest of the request without its file paths, so a trial keeps its identity on another machine.

## What to keep with a result

Keep the runner, the ELF, the engine and its fidelity with every cycle count, and whether the first or the warm call was measured. Without `--dispatch-invocation`, the built-in runner measures the warm call on `cycle-approx` engines and the **first call** on the others.

Next: [Measure dispatch candidates](measure-dispatch-candidates.md)
