# Keep an operand on the device

Two tiles that follow each other often share a weight, or the second continues the sum of the first. **Tile reuse** asks the device to keep that value instead of loading it again. After this page you can list the legal reuse edges of a program and select some.

## Where it applies

Reuse works on bound tiles: products that a capture ties to a mapping of the design ([tiles with their own arithmetic](../05-lower-a-program/conversion-of-regions-into-dispatches.md#tiles-with-their-own-arithmetic)). Merlin finds two kinds of edge between a tile and a later one ([tiles.py](../../src/merlin/compiler/interface/tiles.py)):

```python
REUSE_KINDS = ("retain_weight", "retain_rounded_partial")
```

`retain_weight` keeps the weight both tiles read. `retain_rounded_partial` keeps the rounded **partial sum** that the second tile continues, and is legal only when nothing else reads that sum.

## List and select

`placement.json` lists every legal edge under `tile_reuse_candidates`, each with an `id` tied to this exact program. Select edges in a [plan](../05-lower-a-program/steer-lowering-with-a-plan.md) in one of two ways. A preference by kind carries over to other programs, as in [test_bound_tile.py](../../tests/unit/compiler/pipeline/test_bound_tile.py) on the Atlas example design:

```python
plan = {"schema": "merlin.plan", "placement": {
    "automatic": {"residency": ["retain_rounded_partial", "retain_weight"]},
}}
```

For each pair of tiles Merlin takes the first kind of the list that is legal. The other way pins ids: `placement.automatic.tile_reuse` maps a program key to a list of candidate ids and replays one selection exactly.

## What gets recorded

A selected edge becomes a request in the module attribute `merlin.tile_reuse` and in the program schedule. The same test reads it back:

```python
request, = lowered.program_schedule.record()["residency_requests"]
assert request["kind"] == "retain_rounded_partial"
assert request["producer_operation"] == 0 and request["consumer_operation"] == 1
assert request["fallback"] == "host"
```

A request changes no arithmetic and no output. It tells the OOT compiler that keeping the value is legal here, and the compiler must still prove that its storage lives long enough.

With a [runner](measure-dispatch-candidates.md), Merlin compares each edge against separate tiles and then confirms the combined requests in one more run. `tile_reuse_search` in the search record holds the outcome.

Requests need a program whose dispatches all run unconditionally. With a dispatch inside a branch or a loop, building the schedule fails.

Next: [Out-of-tree (OOT) compilers](../07-out-of-tree-compilers/README.md)
