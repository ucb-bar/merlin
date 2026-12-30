# Limits of indexed equation matching

After this page you can tell whether a missing match means "not equal" or "not searched".

## Two readers

Merlin reads the program twice. One reader recognizes selected ATen operators in the functional export. The other reads the lowered MLIR and decides from index maps and scalar operations alone. A case counts only when both agree. Mutation, dynamic shapes and grouped windows appear as gaps under `refusals`.

## Rewrites

The search keeps **equivalent forms** of an expression in one class, as [equality saturation](../04-derive-tests-and-proofs/find-equivalent-forms-by-equality-saturation.md) explains. It removes an identity, swaps the operands of an integer product or sum, collapses a repeated ReLU and composes an exact widened byte product into the reduction that consumes it. A product that wraps at byte width is not composed.

It also tries the reduction orders the machine asks for, because for exact integers the order of axes does not change the sum. [`test_indexed_eqsat.py`](../../tests/unit/compiler/test_indexed_eqsat.py) checks that the merge is recorded:

```python
    assert [p["rule"] for p in report["equalities"]] == ["exact_integer_reduction_order"]
```

Floating-point and quantized reductions keep their original order.

## Budget

The search stops at the first bound it reaches. Every report shows the bounds and whether one was hit:

```sh
$ jq -c '.budget, .complete, .limit' "$out/matches.json"
{"checks":16384,"iterations":12,"milliseconds":1000,"nodes":2048}
true
null
```

`complete` means the search finished, not that every site matched. When a bound cuts it short, `limit` names it and the command exits nonzero. Raise it with `--nodes`, `--iterations`, `--checks` or `--milliseconds` of `merlin design match`.

Next: [Check floating-point equations](check-floating-point-equations.md)
